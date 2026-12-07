"""FastAPI server, REST endpoints, WebSocket hub, and UI hosting for ATOM Alphas."""

import asyncio
import contextlib
import csv
import io
import itertools
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import structlog
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select, update

from alpha_harness.brain.errors import BrainError, BrainVerificationRequired
from alpha_harness.brain.platform import (
    GROUPING_FIELDS,
    INSTRUMENT_TYPE,
    MULTI_SIMULATION_SIZE,
    REGION_AGNOSTIC_REGION,
    SIMULATION_SLOTS,
)
from alpha_harness.brain.schemas import FULL_MODE, SimulationSettings
from alpha_harness.brain.settings_schema import valid_values
from alpha_harness.catalog.sync import STARTER, SyncTarget, offered_markets
from alpha_harness.db.models import ACTIVE, ApiKey, LLMModel, SimStatus, SimulationRecord, utcnow
from alpha_harness.labs.fastexpr import operator_table
from alpha_harness.labs.power_pool import Rejected
from alpha_harness.llm import providers
from alpha_harness.llm.keys import LLMError
from alpha_harness.llm.registry import ModelInfo

from . import __version__
from .atom_rules import validate_atom_expression
from .db_models import AtomTask, AtomTrial
from .generator import build_atom_context, draw_atom_settings
from .state import AtomState

log = structlog.get_logger(__name__)
UI_DIR = Path(__file__).resolve().parent / "ui"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    state = AtomState()
    app.state.atom = state
    await state.startup()
    try:
        yield
    finally:
        await state.shutdown()


def create_app() -> FastAPI:
    app = FastAPI(title="ATOM Alphas", version=__version__, lifespan=lifespan)

    def S(request: Request) -> AtomState:
        return request.app.state.atom

    # -- health & engine -------------------------------------------------

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        st = S(request)
        active = len(await st.tracker.active())
        async with st.db.session() as session:
            passed_cnt = int(
                (await session.scalar(select(func.count()).where(AtomTrial.verdict_tier == "PASSED"))) or 0
            )
            checking_cnt = int(
                (await session.scalar(select(func.count()).where(AtomTrial.verdict_tier == "CHECKING"))) or 0
            )
            running_tasks = int(
                (await session.scalar(select(func.count()).where(AtomTask.status == "RUNNING"))) or 0
            )
        return {
            "ok": True,
            "app": "ATOM Alphas",
            "version": __version__,
            "dataDir": str(st.settings.data_dir),
            "session": st.auth.session.to_dict(),
            "activeSimulations": active,
            "runningTasks": running_tasks,
            "passedAlphas": passed_cnt,
            "checkingAlphas": checking_cnt,
            "connection": st.client.connection.to_dict(),
        }

    @app.get("/api/simulations/engine")
    async def engine_status(request: Request) -> dict[str, Any]:
        st = S(request)
        return await st.engine.status()

    # -- auth & Alpha Harness import -------------------------------------

    @app.get("/api/auth/status")
    async def auth_status(request: Request) -> dict[str, Any]:
        st = S(request)
        return {
            "session": st.auth.session.to_dict(),
            "connection": st.client.connection.to_dict(),
            "email": await st.auth.stored_email(),
        }

    class LoginBody(BaseModel):
        email: str | None = None
        password: str | None = None

    @app.post("/api/auth/login")
    async def login(body: LoginBody, request: Request) -> dict[str, Any]:
        st = S(request)
        try:
            sess = await st.auth.login(body.email, body.password)
        except BrainVerificationRequired as exc:
            raise HTTPException(
                status_code=401,
                detail={"code": "verification_required", "message": str(exc), "url": exc.verification_url},
            ) from exc
        except BrainError as exc:
            raise HTTPException(status_code=401, detail={"code": "auth_failed", "message": str(exc)}) from exc
        if sess.authenticated:
            st.engine.configure_from_permissions(sess.permissions)
            await st._warm_metadata()
        return {"session": sess.to_dict()}

    @app.post("/api/auth/logout")
    async def logout(request: Request) -> dict[str, Any]:
        await S(request).auth.logout()
        return {"ok": True}

    @app.post("/api/auth/import-harness")
    async def import_harness(request: Request) -> dict[str, Any]:
        st = S(request)
        counts = await st.import_from_alpha_harness()
        try:
            sess = await st.auth.restore()
            if sess.authenticated:
                st.engine.configure_from_permissions(sess.permissions)
                await st._warm_metadata()
        except Exception:
            pass
        return {"imported": counts, "session": st.auth.session.to_dict()}

    @app.get("/api/auth/markets")
    async def markets(request: Request) -> dict[str, Any]:
        """Return every equity market region, delay, universe, and neutralization offered by BRAIN."""
        st = S(request)
        schema = await st.metadata.cached_settings_schema()
        if schema is None and st.auth.session.authenticated:
            with contextlib.suppress(Exception):
                schema = await st.metadata.refresh_metadata()
        if not schema:
            # Sensible fallback list covering all BRAIN regions until metadata is warmed.
            return {
                "regions": ["USA", "ASI", "EUR", "GLB", "IND", "KOR", "TWN", "JPN", "HKG", "CHN", "AMR"],
                "byRegion": {},
                "schemaReady": False,
            }
        base = {"instrumentType": INSTRUMENT_TYPE}
        all_regions = [
            r for r in valid_values(schema, "region", base) if r != REGION_AGNOSTIC_REGION
        ]
        by_region: dict[str, Any] = {}
        for region in all_regions:
            delays = [int(d) for d in valid_values(schema, "delay", {**base, "region": region})]
            by_delay: dict[str, Any] = {}
            for d in delays:
                ctx_map = {**base, "region": region, "delay": d}
                univs = list(valid_values(schema, "universe", ctx_map))
                neuts = list(valid_values(schema, "neutralization", {**ctx_map, "universe": univs[0]} if univs else ctx_map))
                by_delay[str(d)] = {"universes": univs, "neutralizations": neuts}
            by_region[region] = {"delays": delays, "byDelay": by_delay}
        return {"regions": all_regions, "byRegion": by_region, "schemaReady": True}

    # -- catalog & sync --------------------------------------------------

    @app.get("/api/catalog/scopes")
    async def catalog_scopes(request: Request) -> dict[str, Any]:
        st = S(request)
        rows = await st.catalog.query(
            """
            SELECT region, delay, universe, COUNT(*) AS fields, COUNT(DISTINCT dataset_id) AS datasets
            FROM data_field
            WHERE instrument_type = 'EQUITY'
            GROUP BY region, delay, universe
            ORDER BY region, delay, universe
            """
        )
        runs = await st.sync.runs(limit=5)
        return {
            "scopes": rows,
            "recentSyncs": [
                {
                    "id": r.id,
                    "region": r.region,
                    "status": str(r.status),
                    "fields": r.fields_count,
                    "error": r.error,
                }
                for r in runs
            ],
        }

    class SyncBody(BaseModel):
        region: str | None = None
        delay: int | None = None
        universe: str | None = None

    @app.post("/api/catalog/sync")
    async def sync_catalog(body: SyncBody, request: Request) -> dict[str, Any]:
        st = S(request)
        if not st.auth.session.authenticated:
            raise HTTPException(409, "Sign in to BRAIN first (or import session from Alpha Harness).")
        schema = await st.metadata.cached_settings_schema() or await st.metadata.refresh_metadata()
        all_targets = [t for t in offered_markets(schema) if t.region != REGION_AGNOSTIC_REGION]
        if body.region:
            targets = [
                t
                for t in all_targets
                if t.region == body.region
                and (body.delay is None or t.delay == body.delay)
                and (body.universe is None or t.universe == body.universe)
            ]
        else:
            targets = all_targets
        if not targets:
            raise HTTPException(400, "No matching markets found in your BRAIN account schema.")
        first = STARTER if STARTER in targets else targets[0]
        return await st.sync.start_all(targets, first=first)

    @app.get("/api/catalog/datasets")
    async def list_datasets(
        request: Request,
        region: str,
        delay: int = 1,
        universe: str | None = None,
        q: str = "",
    ) -> dict[str, Any]:
        st = S(request)
        params: list[Any] = [region, delay]
        univ_clause = ""
        if universe:
            univ_clause = "AND df.universe = ?"
            params.append(universe)
        search_clause = ""
        if q.strip():
            like = f"%{q.strip().lower()}%"
            search_clause = "AND (lower(df.dataset_id) LIKE ? OR lower(coalesce(ds.name,'')) LIKE ? OR lower(coalesce(ds.category_name,'')) LIKE ?)"
            params.extend([like, like, like])
        rows = await st.catalog.query(
            f"""
            SELECT df.dataset_id AS id,
                   COALESCE(ANY_VALUE(ds.name), df.dataset_id) AS name,
                   COALESCE(ANY_VALUE(ds.category_name), '') AS category,
                   COUNT(DISTINCT df.field_id) AS fieldCount,
                   MAX(df.coverage) AS maxCoverage
            FROM data_field df
            LEFT JOIN data_set ds
              ON ds.region = df.region AND ds.delay = df.delay AND ds.dataset_id = df.dataset_id
            WHERE df.instrument_type = 'EQUITY'
              AND df.region = ?
              AND df.delay = ?
              AND df.field_type IN ('MATRIX', 'VECTOR')
              {univ_clause}
              {search_clause}
            GROUP BY df.dataset_id
            ORDER BY fieldCount DESC, df.dataset_id
            LIMIT 250
            """,  # noqa: S608
            params,
        )
        return {"datasets": rows}

    @app.get("/api/catalog/fields")
    async def list_fields(
        request: Request,
        region: str,
        delay: int,
        universe: str,
        dataset_id: str,
    ) -> dict[str, Any]:
        rows = await S(request).catalog.query(
            """
            SELECT field_id AS id, field_type AS type, coverage, description
            FROM data_field
            WHERE instrument_type = 'EQUITY' AND region = ? AND delay = ? AND universe = ? AND dataset_id = ?
              AND field_type IN ('MATRIX', 'VECTOR', 'GROUP')
            ORDER BY coverage DESC NULLS LAST, field_id
            LIMIT 400
            """,
            [region, delay, universe, dataset_id],
        )
        return {"fields": rows}

    # -- LLM models & keys -----------------------------------------------

    @app.get("/api/llm/status")
    async def llm_status(request: Request) -> dict[str, Any]:
        st = S(request)
        key_status = await st.llm.keys.status(st.models)
        runnable = await st.llm.runnable()
        return {
            **key_status,
            "runnable": runnable,
            "providers": [
                {"id": p.id, "label": p.label, "keyHint": p.key_hint, "paid": p.paid}
                for p in providers.PROVIDERS.values()
            ],
        }

    class AddKeyBody(BaseModel):
        provider: str
        secret: str
        label: str = ""
        daily_limit: int | None = None

    @app.post("/api/llm/keys")
    async def add_key(body: AddKeyBody, request: Request) -> dict[str, Any]:
        try:
            row = await S(request).llm.keys.add(
                body.provider, body.secret, label=body.label, daily_limit=body.daily_limit
            )
            return {"id": row.id, "label": row.label, "provider": row.provider, "hint": row.hint}
        except LLMError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/llm/keys/{key_id}")
    async def remove_key(key_id: int, request: Request) -> dict[str, Any]:
        try:
            await S(request).llm.keys.remove(key_id)
            return {"ok": True}
        except LLMError as exc:
            raise HTTPException(404, str(exc)) from exc

    class AddModelBody(BaseModel):
        provider: str
        model: str
        rpm: int = 30
        rpd: int = 1000
        reset_timezone: str = "UTC"
        max_prompt_tokens: int | None = None

    @app.post("/api/llm/models")
    async def add_model(body: AddModelBody, request: Request) -> dict[str, Any]:
        st = S(request)
        try:
            info = await st.models.add(
                ModelInfo(
                    id=body.model.strip(),
                    provider=body.provider.strip(),
                    rpm=body.rpm,
                    rpd=body.rpd,
                    reset_timezone=body.reset_timezone,
                    max_prompt_tokens=body.max_prompt_tokens,
                )
            )
            return {"ref": info.ref}
        except LLMError as exc:
            raise HTTPException(400, str(exc)) from exc

    # -- Atom tasks CRUD -------------------------------------------------

    class CreateAtomTaskBody(BaseModel):
        name: str = ""
        mode: Literal["ai", "sweep", "manual"] = "ai"
        region: str
        delay: int = Field(default=1, ge=0, le=1)
        universes: list[str] = Field(min_length=1)
        neutralizations: list[str] = Field(min_length=1)
        dataset_ids: list[str] = Field(min_length=1)
        cores: int = Field(default=8, ge=1, le=SIMULATION_SLOTS)
        max_simulations: int = Field(default=500, ge=1, le=20000)
        truncation: float = Field(default=0.08, ge=0.01, le=0.5)
        max_trade: bool = False
        # AI mode fields
        model: str = ""
        only_model: bool = False
        hypothesis: str = ""
        # Sweep / Manual fields
        templates: list[str] = Field(default_factory=list)
        expressions: list[str] = Field(default_factory=list)
        decays: list[int] = Field(default_factory=lambda: [0, 4, 8])

    @app.get("/api/atom-tasks")
    async def list_tasks(request: Request) -> dict[str, Any]:
        st = S(request)
        async with st.db.session() as session:
            tasks = list(
                (await session.scalars(select(AtomTask).order_by(AtomTask.id.desc()))).all()
            )
            counts_rows = (
                await session.execute(
                    select(
                        AtomTrial.task_id,
                        func.count().filter(AtomTrial.state == "COMPLETE"),
                        func.count().filter(AtomTrial.state == "IN_ENGINE"),
                        func.count().filter(AtomTrial.state == "FAIL"),
                        func.count().filter(AtomTrial.state == "REJECTED_OFFLINE"),
                        func.count().filter(AtomTrial.verdict_tier == "PASSED"),
                        func.count().filter(AtomTrial.verdict_tier == "CHECKING"),
                    ).group_by(AtomTrial.task_id)
                )
            ).all()
        by_id = {
            tid: {
                "completed": int(comp or 0),
                "inFlight": int(infl or 0),
                "failed": int(fail or 0),
                "rejected": int(rej or 0),
                "passed": int(pas or 0),
                "checking": int(chk or 0),
            }
            for tid, comp, infl, fail, rej, pas, chk in counts_rows
        }
        return {
            "tasks": [
                {
                    "id": t.id,
                    "name": t.name,
                    "taskKey": t.task_key,
                    "mode": t.mode,
                    "status": t.status,
                    "region": t.region,
                    "delay": t.delay,
                    "cores": t.cores,
                    "maxSimulations": t.max_simulations,
                    "datasets": (t.params or {}).get("datasetIds") or [],
                    "universes": (t.params or {}).get("universes") or [],
                    "message": t.message,
                    "createdAt": t.created_at.isoformat() if t.created_at else None,
                    "finishedAt": t.finished_at.isoformat() if t.finished_at else None,
                    "counts": by_id.get(
                        t.id,
                        {"completed": 0, "inFlight": 0, "failed": 0, "rejected": 0, "passed": 0, "checking": 0},
                    ),
                }
                for t in tasks
            ]
        }

    @app.get("/api/atom-tasks/{task_id}")
    async def get_task(task_id: int, request: Request) -> dict[str, Any]:
        st = S(request)
        async with st.db.session() as session:
            t = await session.get(AtomTask, task_id)
            if t is None:
                raise HTTPException(404, "Task not found.")
            trials = list(
                (
                    await session.scalars(
                        select(AtomTrial)
                        .where(AtomTrial.task_id == task_id)
                        .order_by(AtomTrial.number.desc())
                        .limit(200)
                    )
                ).all()
            )
        return {
            "task": {
                "id": t.id,
                "name": t.name,
                "mode": t.mode,
                "status": t.status,
                "region": t.region,
                "delay": t.delay,
                "cores": t.cores,
                "maxSimulations": t.max_simulations,
                "params": t.params,
                "llmState": t.llm_state,
                "calls": t.calls,
                "message": t.message,
            },
            "recentTrials": [_serialise_trial(tr) for tr in trials],
        }

    @app.post("/api/atom-tasks")
    async def create_task(body: CreateAtomTaskBody, request: Request) -> dict[str, Any]:
        st = S(request)
        if body.region == REGION_AGNOSTIC_REGION:
            raise HTTPException(400, "Choose a market region (e.g. USA, ASI, EUR, GLB, IND...).")
        operators = await st.metadata.cached_operators() or []
        if not operators:
            if st.auth.session.authenticated:
                operators = await st.metadata.refresh_operators()
            else:
                raise HTTPException(409, "Sign in to BRAIN and load operators before starting a task.")
        table = operator_table(operators)

        if body.mode == "ai":
            if not body.model:
                runnable = await st.llm.runnable()
                if not runnable:
                    raise HTTPException(400, "No LLM model/key configured. Add or import one in Settings.")
                body.model = str(runnable[0]["ref"])
            # Ensure target datasets exist in catalog for chosen scope
            found_any = False
            for ds in body.dataset_ids:
                ctx, _ = await build_atom_context(st.catalog, body.region, body.delay, body.universes, ds)
                if ctx is not None and ctx.fields:
                    found_any = True
                    break
            if not found_any:
                raise HTTPException(
                    400,
                    f"No fields found in catalog for {body.region} D{body.delay} ({', '.join(body.dataset_ids)}). Sync this market in Settings first.",
                )
            initial_trials: list[tuple[str, str, dict[str, Any], str | None]] = []
            rejected_trials: list[tuple[str, str, str]] = []
        elif body.mode == "manual":
            if not body.expressions:
                raise HTTPException(400, "Provide at least one Fast Expression in Manual mode.")
            if len(body.dataset_ids) != 1:
                raise HTTPException(400, "Manual mode checks against exactly 1 target single dataset.")
            ds = body.dataset_ids[0]
            ctx, foreign = await build_atom_context(st.catalog, body.region, body.delay, body.universes, ds)
            if ctx is None:
                raise HTTPException(400, f"Dataset '{ds}' is not synced for {body.region} D{body.delay}.")
            initial_trials = []
            rejected_trials = []
            for raw_expr in body.expressions:
                try:
                    canon, used, _ = validate_atom_expression(
                        raw_expr,
                        dataset_id=ds,
                        ctx=ctx,
                        table=table,
                        known_foreign_fields=foreign,
                    )
                    for univ in body.universes:
                        if not all(univ in ctx.held.get(f, ()) for f in used):
                            continue
                        for neut in body.neutralizations:
                            for dec in body.decays:
                                cfg = SimulationSettings.model_validate(
                                    {
                                        "region": body.region,
                                        "delay": body.delay,
                                        "universe": univ,
                                        "neutralization": neut,
                                        "decay": dec,
                                        "truncation": body.truncation,
                                        "simulationMode": FULL_MODE,
                                        **({"maxTrade": "ON"} if body.max_trade else {}),
                                    }
                                ).model_dump(by_alias=True, exclude_none=True)
                                initial_trials.append((ds, canon, cfg, None))
                except Rejected as exc:
                    rejected_trials.append((ds, raw_expr[:2000], str(exc)))
            if not initial_trials:
                msg = rejected_trials[0][2] if rejected_trials else "No valid Atom expressions matched chosen universes."
                raise HTTPException(422, f"Strict Atom validation rejected all expressions: {msg}")
        else:
            # Sweep mode: build field combinations for each $field slot template across single datasets
            if not body.templates:
                raise HTTPException(400, "Provide at least one template (e.g. 'rank(ts_backfill($f, 60))') for Sweep mode.")
            initial_trials = []
            rejected_trials = []
            seen_pairs: set[tuple[str, str, str, str, int]] = set()
            for ds in body.dataset_ids:
                ctx, foreign = await build_atom_context(st.catalog, body.region, body.delay, body.universes, ds)
                if ctx is None or not ctx.fields:
                    continue
                top_fields = [f.id for f in ctx.fields[:60]]
                for tmpl in body.templates:
                    clean_t = tmpl.strip()
                    if "$f" in clean_t:
                        cands = [clean_t.replace("$f", fid) for fid in top_fields]
                    else:
                        cands = [clean_t]
                    for expr in cands:
                        try:
                            canon, used, _ = validate_atom_expression(
                                expr,
                                dataset_id=ds,
                                ctx=ctx,
                                table=table,
                                known_foreign_fields=foreign,
                            )
                            for univ in body.universes:
                                if not all(univ in ctx.held.get(f, ()) for f in used):
                                    continue
                                for neut in body.neutralizations:
                                    for dec in body.decays:
                                        key = (ds, canon, univ, neut, dec)
                                        if key in seen_pairs:
                                            continue
                                        seen_pairs.add(key)
                                        cfg = SimulationSettings.model_validate(
                                            {
                                                "region": body.region,
                                                "delay": body.delay,
                                                "universe": univ,
                                                "neutralization": neut,
                                                "decay": dec,
                                                "truncation": body.truncation,
                                                "simulationMode": FULL_MODE,
                                                **({"maxTrade": "ON"} if body.max_trade else {}),
                                            }
                                        ).model_dump(by_alias=True, exclude_none=True)
                                        initial_trials.append((ds, canon, cfg, None))
                                        if len(initial_trials) >= body.max_simulations:
                                            break
                                    if len(initial_trials) >= body.max_simulations:
                                        break
                                if len(initial_trials) >= body.max_simulations:
                                    break
                        except Rejected as exc:
                            rejected_trials.append((ds, expr[:2000], str(exc)))
                        if len(initial_trials) >= body.max_simulations:
                            break
                    if len(initial_trials) >= body.max_simulations:
                        break
            if not initial_trials:
                msg = rejected_trials[0][2] if rejected_trials else "No valid Atom candidates generated."
                raise HTTPException(422, msg)

        task_key = f"atom-{int(time.time() * 1000)}"
        label = body.name.strip() or f"ATOM · {body.region} D{body.delay} · {', '.join(body.dataset_ids[:2])}"
        async with st.db.session() as session:
            task = AtomTask(
                name=label,
                task_key=task_key,
                mode=body.mode,
                status="RUNNING",
                region=body.region,
                delay=body.delay,
                cores=body.cores,
                max_simulations=min(body.max_simulations, len(initial_trials)) if body.mode != "ai" else body.max_simulations,
                params={
                    "datasetIds": body.dataset_ids,
                    "universes": body.universes,
                    "neutralizations": body.neutralizations,
                    "truncation": body.truncation,
                    "maxTrade": body.max_trade,
                    "model": body.model,
                    "onlyModel": body.only_model,
                    "hypothesis": body.hypothesis,
                },
                llm_state={},
                calls=[],
            )
            session.add(task)
            await session.flush()
            num = 0
            for ds, expr, cfg, mdl in initial_trials[: body.max_simulations]:
                session.add(
                    AtomTrial(
                        task_id=task.id,
                        number=num,
                        dataset_id=ds,
                        model_id=mdl,
                        expression=expr,
                        settings=cfg,
                        state="QUEUED_OFFLINE",
                        verdict_tier="PENDING",
                        region=body.region,
                        delay=body.delay,
                        universe=cfg.get("universe"),
                    )
                )
                num += 1
            for ds, bad_expr, reason in rejected_trials[:100]:
                session.add(
                    AtomTrial(
                        task_id=task.id,
                        number=num,
                        dataset_id=ds,
                        expression=bad_expr,
                        settings={},
                        state="REJECTED_OFFLINE",
                        verdict_tier="FAILED",
                        verdict_reason=reason[:500],
                        is_single_dataset=False,
                        region=body.region,
                        delay=body.delay,
                        finished_at=utcnow(),
                    )
                )
                num += 1
            await session.commit()
            task_id = task.id

        await st.engine.set_quota(task_key, body.cores)
        await st.notify("tasks")
        return {"id": task_id, "taskKey": task_key, "queued": len(initial_trials), "rejected": len(rejected_trials)}

    @app.post("/api/atom-tasks/{task_id}/pause")
    async def pause_task(task_id: int, request: Request) -> dict[str, Any]:
        st = S(request)
        async with st.runner.lock(task_id), st.db.session() as session:
            t = await session.get(AtomTask, task_id)
            if t is None:
                raise HTTPException(404, "Task not found.")
            t.status = "PAUSED"
            task_key = t.task_key
            await session.execute(
                update(AtomTrial)
                .where(AtomTrial.task_id == task_id, AtomTrial.state == "IN_ENGINE")
                .values(state="QUEUED_OFFLINE", simulation_record_id=None)
            )
            await session.commit()
        await st.engine.drop_queued(task_key)
        await st.engine.set_quota(task_key, 0)
        await st.notify("tasks")
        return {"ok": True}

    @app.post("/api/atom-tasks/{task_id}/resume")
    async def resume_task(task_id: int, request: Request) -> dict[str, Any]:
        st = S(request)
        async with st.runner.lock(task_id), st.db.session() as session:
            t = await session.get(AtomTask, task_id)
            if t is None:
                raise HTTPException(404, "Task not found.")
            t.status = "RUNNING"
            t.message = None
            task_key = t.task_key
            cores = t.cores
            await session.commit()
        await st.engine.set_quota(task_key, cores)
        await st.notify("tasks")
        return {"ok": True}

    class ResizeBody(BaseModel):
        cores: int = Field(ge=1, le=SIMULATION_SLOTS)

    @app.patch("/api/atom-tasks/{task_id}")
    async def resize_task(task_id: int, body: ResizeBody, request: Request) -> dict[str, Any]:
        st = S(request)
        async with st.runner.lock(task_id), st.db.session() as session:
            t = await session.get(AtomTask, task_id)
            if t is None:
                raise HTTPException(404, "Task not found.")
            t.cores = body.cores
            task_key = t.task_key
            await session.commit()
        await st.engine.set_quota(task_key, body.cores)
        await st.notify("tasks")
        return {"ok": True, "cores": body.cores}

    @app.delete("/api/atom-tasks/{task_id}")
    async def delete_task(task_id: int, request: Request) -> dict[str, Any]:
        st = S(request)
        async with st.runner.lock(task_id), st.db.session() as session:
            t = await session.get(AtomTask, task_id)
            if t is None:
                raise HTTPException(404, "Task not found.")
            task_key = t.task_key
            await session.delete(t)
            await session.commit()
        await st.engine.drop_queued(task_key)
        await st.engine.set_quota(task_key, 0, enabled=False)
        await st.notify("tasks")
        return {"ok": True}

    # -- Passed Atom Alphas (Strict ALL Metrics Gate) --------------------

    @app.get("/api/passed-alphas")
    async def passed_alphas(
        request: Request,
        verdict: Literal["PASSED", "CHECKING", "FAILED", "ALL"] = "PASSED",
        region: str = "",
        delay: int | None = None,
        dataset: str = "",
        q: str = "",
        limit: int = Query(default=200, ge=1, le=2000),
    ) -> dict[str, Any]:
        st = S(request)
        stmt = select(AtomTrial).where(AtomTrial.state == "COMPLETE")
        if verdict != "ALL":
            stmt = stmt.where(AtomTrial.verdict_tier == verdict)
        if region:
            stmt = stmt.where(AtomTrial.region == region)
        if delay is not None:
            stmt = stmt.where(AtomTrial.delay == delay)
        if dataset:
            stmt = stmt.where(AtomTrial.dataset_id == dataset)
        if q.strip():
            like = f"%{q.strip()}%"
            stmt = stmt.where(
                AtomTrial.expression.ilike(like)
                | AtomTrial.alpha_id.ilike(like)
                | AtomTrial.dataset_id.ilike(like)
            )
        stmt = stmt.order_by(AtomTrial.sharpe.desc().nullslast(), AtomTrial.id.desc()).limit(limit)

        async with st.db.session() as session:
            rows = list((await session.scalars(stmt)).all())
            counts = (
                await session.execute(
                    select(AtomTrial.verdict_tier, func.count()).group_by(AtomTrial.verdict_tier)
                )
            ).all()
        tier_counts = {str(k): int(v) for k, v in counts}
        return {
            "alphas": [_serialise_trial(r) for r in rows],
            "counts": {
                "PASSED": tier_counts.get("PASSED", 0),
                "CHECKING": tier_counts.get("CHECKING", 0),
                "FAILED": tier_counts.get("FAILED", 0),
            },
        }

    @app.post("/api/passed-alphas/{trial_id}/check")
    async def recheck_alpha(trial_id: int, request: Request) -> dict[str, Any]:
        return await S(request).runner.verify_alpha(trial_id)

    @app.get("/api/passed-alphas/{trial_id}/pnl")
    async def alpha_pnl(trial_id: int, request: Request) -> dict[str, Any]:
        st = S(request)
        async with st.db.session() as session:
            row = await session.get(AtomTrial, trial_id)
            if row is None or not row.alpha_id:
                raise HTTPException(404, "Alpha not found.")
            aid = row.alpha_id
        rs = await st.endpoints.recordset_body(aid, "pnl")
        return {"alphaId": aid, "records": rs.get("records") or []}

    @app.get("/api/passed-alphas/export.csv")
    async def export_passed_csv(request: Request, region: str = "") -> Response:
        st = S(request)
        stmt = select(AtomTrial).where(AtomTrial.verdict_tier == "PASSED")
        if region:
            stmt = stmt.where(AtomTrial.region == region)
        stmt = stmt.order_by(AtomTrial.sharpe.desc().nullslast())
        async with st.db.session() as session:
            rows = list((await session.scalars(stmt)).all())

        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(
            [
                "alpha_id",
                "region",
                "delay",
                "universe",
                "dataset_id",
                "sharpe",
                "sharpe_2y",
                "fitness",
                "turnover",
                "returns",
                "drawdown",
                "max_weight",
                "self_corr",
                "prod_corr",
                "single_dataset_verified",
                "expression",
                "settings_json",
                "brain_url",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r.alpha_id,
                    r.region,
                    r.delay,
                    r.universe,
                    r.dataset_id,
                    r.sharpe,
                    r.sharpe_2y,
                    r.fitness,
                    r.turnover,
                    r.returns,
                    r.drawdown,
                    r.max_weight,
                    r.self_corr,
                    r.prod_corr,
                    r.is_single_dataset,
                    r.expression,
                    r.settings,
                    f"https://platform.worldquantbrain.com/alpha/{r.alpha_id}" if r.alpha_id else "",
                ]
            )
        return Response(
            buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="atom-passed-alphas.csv"'},
        )

    # -- WebSocket & static UI -------------------------------------------

    @app.websocket("/ws")
    async def ws_feed(websocket: WebSocket) -> None:
        st = app.state.atom
        await websocket.accept()
        queue = st.hub.subscribe()
        try:
            while True:
                msg = await queue.get()
                await websocket.send_json(msg)
        except WebSocketDisconnect:
            pass
        finally:
            st.hub.unsubscribe(queue)

    app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

    @app.get("/{full_path:path}")
    async def spa(full_path: str) -> FileResponse:
        if full_path.startswith("api"):
            raise HTTPException(404)
        return FileResponse(UI_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def _serialise_trial(t: AtomTrial) -> dict[str, Any]:
    return {
        "id": t.id,
        "taskId": t.task_id,
        "number": t.number,
        "datasetId": t.dataset_id,
        "modelId": t.model_id,
        "expression": t.expression,
        "settings": t.settings,
        "state": t.state,
        "verdictTier": t.verdict_tier,
        "verdictReason": t.verdict_reason,
        "isSingleDataset": t.is_single_dataset,
        "alphaId": t.alpha_id,
        "region": t.region,
        "delay": t.delay,
        "universe": t.universe,
        "sharpe": t.sharpe,
        "sharpe2y": t.sharpe_2y,
        "fitness": t.fitness,
        "turnover": t.turnover,
        "returns": t.returns,
        "drawdown": t.drawdown,
        "maxWeight": t.max_weight,
        "selfCorr": t.self_corr,
        "prodCorr": t.prod_corr,
        "checks": t.checks,
        "classifications": t.classifications,
        "submitted": t.submitted,
        "createdAt": t.created_at.isoformat() if t.created_at else None,
        "finishedAt": t.finished_at.isoformat() if t.finished_at else None,
        "brainUrl": f"https://platform.worldquantbrain.com/alpha/{t.alpha_id}" if t.alpha_id else None,
    }


app = create_app()
