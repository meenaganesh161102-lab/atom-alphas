"""Application state & composition root for ATOM Alphas."""

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import select

from alpha_harness.account import COOKIE_CONTEXT, PASSWORD_CONTEXT, AuthService, PlatformMetadata
from alpha_harness.brain.client import BrainClient
from alpha_harness.brain.connection import Connection, Link
from alpha_harness.brain.endpoints import BrainEndpoints
from alpha_harness.brain.errors import BrainError
from alpha_harness.brain.platform import API_BASE, INSTRUMENT_TYPE, REGION_AGNOSTIC_REGION
from alpha_harness.brain.settings_schema import valid_values
from alpha_harness.catalog.queries import CatalogQueries
from alpha_harness.catalog.sync import CatalogSync, SyncTarget
from alpha_harness.db.duck import Catalog
from datetime import datetime, UTC
from alpha_harness.db.models import (
    ApiKey,
    BrainSessionRow,
    Credential,
    LLMModel,
    MetadataCache,
    SimStatus,
    SimulationRecord,
    utcnow,
)
from alpha_harness.db.sqlite import Database
from alpha_harness.engine.slots import BatchEngine
from alpha_harness.engine.tracker import SimulationTracker
from alpha_harness.llm.keys import KEY_CONTEXT
from alpha_harness.llm.registry import ModelRegistry
from alpha_harness.llm.service import LLMService
from alpha_harness.realtime import (
    TOPIC_SESSION,
    TOPIC_SIMULATIONS,
    TOPIC_STUDIES,
    TOPIC_SYNC,
    TOPIC_TASKS,
    Hub,
)
from alpha_harness.sealing import Sealer
from alpha_harness.tasks import TaskRegistry, cancel_background, spawn

from .config import AtomSettings
from .runner import AtomRunner

log = structlog.get_logger(__name__)


class AtomState:
    """Isolated runtime state for ATOM Alphas."""

    def __init__(self, settings: AtomSettings | None = None) -> None:
        self.settings = settings or AtomSettings()
        self.settings.ensure_data_dir()

        self.hub = Hub()
        self.tasks = TaskRegistry(
            on_change=lambda payload: self.hub.broadcast(TOPIC_TASKS, payload)
        )
        self.sealer = Sealer(self.settings.key_path)
        self.db = Database(self.settings.sqlite_path)
        self.catalog = Catalog(self.settings.duckdb_path)

        self.client = BrainClient(API_BASE)
        self.endpoints = BrainEndpoints(self.client)
        self.metadata = PlatformMetadata(self.db, self.endpoints)
        self.auth = AuthService(self.db, self.sealer, self.endpoints, metadata=self.metadata)

        self.tracker = SimulationTracker(
            self.db,
            self.endpoints,
            on_change=lambda payload: self.hub.broadcast(TOPIC_SIMULATIONS, payload),
            on_unauthorized=self.renew_session,
            on_alpha=self.on_alpha_landed,
        )
        self.engine = BatchEngine(
            self.db, self.endpoints, self.tracker, on_unauthorized=self.renew_session
        )
        self.sync = CatalogSync(
            self.db,
            self.catalog,
            self.endpoints,
            tasks=self.tasks,
            on_progress=lambda payload: self.hub.broadcast(TOPIC_SYNC, payload),
        )
        self.queries = CatalogQueries(self.catalog)
        self.models = ModelRegistry(self.db)
        self.llm = LLMService(self.db, self.sealer, self.models)
        self.runner = AtomRunner(self)
        self._renew_lock = asyncio.Lock()

    async def startup(self) -> None:
        await self.catalog.open()
        await self.db.create_all()
        await self.maybe_seed_from_harness()
        await self.models.load()

        try:
            session = await self.auth.restore()
            if session.authenticated:
                self.engine.configure_from_permissions(session.permissions)
                log.info("atom.session_restored", user_id=session.user_id)
        except Exception:
            log.warning("atom.session_restore_failed", exc_info=True)

        await self.tracker.reconcile()
        await self.tracker.start()
        await self.engine.start()
        await self.runner.start()

        if self.auth.session.authenticated:
            spawn(self._warm_metadata(), name="atom-warm-metadata")

    async def shutdown(self) -> None:
        await self.runner.stop()
        await self.engine.stop()
        await self.tracker.stop()
        await self.llm.aclose()
        await cancel_background()
        await self.client.aclose()
        await self.catalog.close()
        await self.db.dispose()

    async def _warm_metadata(self) -> None:
        try:
            if not await self.metadata.cached_operators():
                await self.metadata.refresh_operators()
            if not await self.metadata.cached_settings_schema():
                await self.metadata.refresh_metadata()
        except Exception:
            log.warning("atom.warm_metadata_failed", exc_info=True)

    async def on_alpha_landed(self, alpha_id: str) -> None:
        log.debug("atom.alpha_landed", alpha_id=alpha_id)

    async def notify(self, topic: str = "tasks") -> None:
        if topic == "tasks":
            self.hub.broadcast(TOPIC_STUDIES, {"changed": True})
        elif topic == "alphas":
            self.hub.broadcast(TOPIC_SIMULATIONS, {"changed": True}, replay=False)

    async def renew_session(self) -> bool:
        async with self._renew_lock:
            if self.client.connection.state == Link.VERIFYING:
                return False
            try:
                session = await self.auth.refresh_or_relogin()
            except Exception as exc:
                self.client.connection.transition(Link.SIGNED_OUT, detail=str(exc))
                self.hub.broadcast(TOPIC_SESSION, self.auth.session.to_dict())
                return False
            if session.authenticated:
                self.engine.configure_from_permissions(session.permissions)
                self.client.connection.transition(Link.CONNECTED)
                self.hub.broadcast(TOPIC_SESSION, session.to_dict())
                return True
            return False

    async def maybe_seed_from_harness(self) -> dict[str, int]:
        """Auto-seed once if ATOM Alphas DB has no BRAIN credentials yet."""
        async with self.db.session() as session:
            has_cred = await session.scalar(select(Credential.id).limit(1))
        if has_cred is not None:
            return {"credentials": 0, "keys": 0, "models": 0}
        return await self.import_from_alpha_harness()

    async def import_from_alpha_harness(self) -> dict[str, int]:
        """Import BRAIN credentials, session cookies, and LLM keys/models read-only from Alpha Harness."""
        harness_db = self.settings.harness_dir / "harness.db"
        harness_key = self.settings.harness_dir / "key"
        counts = {"credentials": 0, "keys": 0, "models": 0}
        if not harness_db.exists() or not harness_key.exists():
            return counts

        src_sealer = Sealer(harness_key)
        conn = sqlite3.connect(f"file:{harness_db}?mode=ro", uri=True)
        try:
            cred_rows = conn.execute(
                "SELECT id, email, password_sealed, last_login_at FROM credential ORDER BY id"
            ).fetchall()
            sess_rows = conn.execute(
                "SELECT credential_id, cookies_sealed, permissions FROM brain_session ORDER BY updated_at DESC LIMIT 1"
            ).fetchall()
            key_rows = conn.execute(
                "SELECT label, provider, key_sealed, hint, fingerprint, enabled, daily_limit "
                "FROM api_key WHERE enabled = 1 AND (last_error IS NULL OR last_error = '') ORDER BY id"
            ).fetchall()
            model_rows = conn.execute(
                "SELECT provider, model, requests_per_minute, requests_per_day, reset_timezone, max_prompt_tokens "
                "FROM llm_model ORDER BY id"
            ).fetchall()
            meta_rows = conn.execute(
                "SELECT key, value, fetched_at FROM metadata_cache"
            ).fetchall()
        finally:
            conn.close()

        async with self.db.session() as session:
            cred_map: dict[int, int] = {}
            for old_id, email, pw_sealed, last_login in cred_rows:
                parsed_login = (
                    datetime.fromisoformat(last_login).replace(tzinfo=UTC)
                    if isinstance(last_login, str) and last_login
                    else None
                )
                existing = await session.scalar(select(Credential).where(Credential.email == email))
                if existing is None:
                    pw = src_sealer.open(bytes(pw_sealed), context=PASSWORD_CONTEXT)
                    row = Credential(
                        email=email,
                        password_sealed=self.sealer.seal(pw, context=PASSWORD_CONTEXT),
                        last_login_at=parsed_login,
                    )
                    session.add(row)
                    await session.flush()
                    cred_map[int(old_id)] = row.id
                    counts["credentials"] += 1
                else:
                    if parsed_login is not None:
                        existing.last_login_at = parsed_login
                    cred_map[int(old_id)] = existing.id

            if sess_rows:
                old_cid, ck_sealed, perms_raw = sess_rows[0]
                if int(old_cid) in cred_map:
                    target_cid = cred_map[int(old_cid)]
                    ck_json = src_sealer.open(bytes(ck_sealed), context=COOKIE_CONTEXT)
                    perms = json.loads(perms_raw) if isinstance(perms_raw, str) else (perms_raw or [])
                    existing_sess = await session.scalar(
                        select(BrainSessionRow).where(BrainSessionRow.credential_id == target_cid)
                    )
                    if existing_sess is None:
                        session.add(
                            BrainSessionRow(
                                credential_id=target_cid,
                                cookies_sealed=self.sealer.seal(ck_json, context=COOKIE_CONTEXT),
                                permissions=perms,
                            )
                        )
                    else:
                        existing_sess.cookies_sealed = self.sealer.seal(ck_json, context=COOKIE_CONTEXT)
                        existing_sess.permissions = perms

            for label, provider, k_sealed, hint, fp, enabled, daily_lim in key_rows:
                exists = await session.scalar(select(ApiKey.id).where(ApiKey.fingerprint == fp))
                if exists is None:
                    raw_key = src_sealer.open(bytes(k_sealed), context=KEY_CONTEXT)
                    session.add(
                        ApiKey(
                            label=label,
                            provider=provider,
                            key_sealed=self.sealer.seal(raw_key, context=KEY_CONTEXT),
                            hint=hint,
                            fingerprint=fp,
                            enabled=bool(enabled),
                            daily_limit=daily_lim,
                        )
                    )
                    counts["keys"] += 1

            for prov, mdl, rpm, rpd, tz, max_pt in model_rows:
                exists = await session.scalar(
                    select(LLMModel.id).where(LLMModel.provider == prov, LLMModel.model == mdl)
                )
                if exists is None:
                    session.add(
                        LLMModel(
                            provider=prov,
                            model=mdl,
                            requests_per_minute=rpm,
                            requests_per_day=rpd,
                            reset_timezone=tz,
                            max_prompt_tokens=max_pt,
                        )
                    )
                    counts["models"] += 1

            for m_key, m_val, m_fetched in meta_rows:
                exists_m = await session.scalar(
                    select(MetadataCache).where(MetadataCache.key == m_key)
                )
                if exists_m is None:
                    val_obj = json.loads(m_val) if isinstance(m_val, str) else m_val
                    session.add(
                        MetadataCache(
                            key=m_key,
                            value=val_obj,
                        )
                    )

            await session.commit()

        await self.models.load()
        return counts
