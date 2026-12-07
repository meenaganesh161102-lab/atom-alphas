"""Read-only credential, session, LLM key, model, and metadata import from Alpha Harness."""

import asyncio
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import select

from .account import COOKIE_CONTEXT, PASSWORD_CONTEXT
from .db.models import ApiKey, BrainSessionRow, Credential, LLMModel, MetadataCache, utcnow
from .db.sqlite import Database
from .llm.keys import KEY_CONTEXT
from .sealing import Sealer

log = structlog.get_logger(__name__)


def _parse_dt(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=UTC) if raw.tzinfo is None else raw.astimezone(UTC)
    if isinstance(raw, str) and raw.strip():
        text = raw.strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return None


def _read_source_records(src_dir: Path) -> dict[str, Any]:
    db_path = src_dir / "harness.db"
    key_path = src_dir / "key"
    if not db_path.exists() or not key_path.exists():
        return {}

    src_sealer = Sealer(key_path)
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        creds: list[dict[str, Any]] = []
        cred_id_to_email: dict[int, str] = {}
        for row in conn.execute(
            "SELECT id, email, password_sealed, last_login_at, silent_off_at FROM credential"
        ):
            email = str(row["email"])
            cred_id_to_email[int(row["id"])] = email
            password = src_sealer.open(bytes(row["password_sealed"]), context=PASSWORD_CONTEXT)
            creds.append(
                {
                    "email": email,
                    "password": password,
                    "last_login_at": _parse_dt(row["last_login_at"]),
                    "silent_off_at": _parse_dt(row["silent_off_at"]),
                }
            )

        sessions: list[dict[str, Any]] = []
        for row in conn.execute(
            "SELECT credential_id, cookies_sealed, permissions FROM brain_session"
        ):
            email = cred_id_to_email.get(int(row["credential_id"]))
            if not email:
                continue
            cookies_json = src_sealer.open(bytes(row["cookies_sealed"]), context=COOKIE_CONTEXT)
            perms_raw = row["permissions"]
            perms = json.loads(perms_raw) if isinstance(perms_raw, str) else (perms_raw or [])
            sessions.append({"email": email, "cookies_json": cookies_json, "permissions": perms})

        keys: list[dict[str, Any]] = []
        for row in conn.execute(
            "SELECT label, provider, key_sealed, hint, fingerprint, daily_limit, last_ok_at "
            "FROM api_key WHERE enabled = 1 AND (last_error IS NULL OR last_error = '')"
        ):
            secret = src_sealer.open(bytes(row["key_sealed"]), context=KEY_CONTEXT)
            keys.append(
                {
                    "label": str(row["label"]),
                    "provider": str(row["provider"] or "google"),
                    "secret": secret,
                    "hint": str(row["hint"]),
                    "fingerprint": str(row["fingerprint"]),
                    "daily_limit": row["daily_limit"],
                    "last_ok_at": _parse_dt(row["last_ok_at"]),
                }
            )

        models: list[dict[str, Any]] = []
        for row in conn.execute(
            "SELECT provider, model, requests_per_minute, requests_per_day, "
            "reset_timezone, max_prompt_tokens FROM llm_model"
        ):
            models.append(
                {
                    "provider": str(row["provider"]),
                    "model": str(row["model"]),
                    "requests_per_minute": int(row["requests_per_minute"]),
                    "requests_per_day": int(row["requests_per_day"]),
                    "reset_timezone": str(row["reset_timezone"] or "America/Los_Angeles"),
                    "max_prompt_tokens": row["max_prompt_tokens"],
                }
            )

        metadata: list[dict[str, Any]] = []
        for row in conn.execute("SELECT key, value FROM metadata_cache"):
            val_raw = row["value"]
            val = json.loads(val_raw) if isinstance(val_raw, str) else val_raw
            if isinstance(val, dict):
                metadata.append({"key": str(row["key"]), "value": val})

        return {
            "credentials": creds,
            "sessions": sessions,
            "keys": keys,
            "models": models,
            "metadata": metadata,
        }
    finally:
        conn.close()


async def import_from_harness(
    src_dir: Path,
    db: Database,
    sealer: Sealer,
) -> dict[str, int]:
    """Copy BRAIN account, session cookies, healthy LLM keys/models, and metadata cache
    from an existing Alpha Harness installation into ATOM Alphas without touching the source."""
    counts = {"credentials": 0, "sessions": 0, "keys": 0, "models": 0, "metadata": 0}
    try:
        data = await asyncio.to_thread(_read_source_records, src_dir)
    except Exception:
        log.warning("harness_import.read_failed", src_dir=str(src_dir), exc_info=True)
        return counts
    if not data:
        return counts

    async with db.session() as session:
        existing_creds = {
            c.email: c for c in (await session.scalars(select(Credential))).all()
        }
        for c in data["credentials"]:
            if c["email"] in existing_creds:
                continue
            row = Credential(
                email=c["email"],
                password_sealed=sealer.seal(c["password"], context=PASSWORD_CONTEXT),
                last_login_at=c["last_login_at"],
                silent_off_at=c["silent_off_at"],
            )
            session.add(row)
            await session.flush()
            existing_creds[c["email"]] = row
            counts["credentials"] += 1

        existing_sess_creds = set(
            (await session.scalars(select(BrainSessionRow.credential_id))).all()
        )
        for s in data["sessions"]:
            cred = existing_creds.get(s["email"])
            if cred is None or cred.id in existing_sess_creds:
                continue
            session.add(
                BrainSessionRow(
                    credential_id=cred.id,
                    cookies_sealed=sealer.seal(s["cookies_json"], context=COOKIE_CONTEXT),
                    permissions=s["permissions"],
                )
            )
            existing_sess_creds.add(cred.id)
            counts["sessions"] += 1

        existing_fps = set((await session.scalars(select(ApiKey.fingerprint))).all())
        for k in data["keys"]:
            if k["fingerprint"] in existing_fps:
                continue
            session.add(
                ApiKey(
                    label=k["label"],
                    provider=k["provider"],
                    key_sealed=sealer.seal(k["secret"], context=KEY_CONTEXT),
                    hint=k["hint"],
                    fingerprint=k["fingerprint"],
                    enabled=True,
                    daily_limit=k["daily_limit"],
                    last_ok_at=k["last_ok_at"],
                )
            )
            existing_fps.add(k["fingerprint"])
            counts["keys"] += 1

        existing_models = {
            (m.provider, m.model) for m in (await session.scalars(select(LLMModel))).all()
        }
        for m in data["models"]:
            pair = (m["provider"], m["model"])
            if pair in existing_models:
                continue
            session.add(LLMModel(**m))
            existing_models.add(pair)
            counts["models"] += 1

        existing_meta = set((await session.scalars(select(MetadataCache.key))).all())
        for md in data["metadata"]:
            if md["key"] in existing_meta:
                continue
            session.add(MetadataCache(key=md["key"], value=md["value"], fetched_at=utcnow()))
            existing_meta.add(md["key"])
            counts["metadata"] += 1

        await session.commit()

    if any(counts.values()):
        log.info("harness_import.complete", **counts)
    return counts
