"""Background runner for ATOM Alpha discovery, batching, harvesting, and strict checking."""

import asyncio
import contextlib
import random
import time
from typing import Any

import structlog
from sqlalchemy import func, select

from alpha_harness.brain.platform import MULTI_SIMULATION_SIZE
from alpha_harness.brain.schemas import SimulationRequest, SimulationSettings
from alpha_harness.db.models import ACTIVE, SimStatus, SimulationRecord, utcnow
from alpha_harness.labs.fastexpr import operator_table
from alpha_harness.labs.power_pool import (
    FIELDS_PER_CALL,
    PER_CALL,
    SCHEMA,
    Rejected,
    _brain_blocked,
    next_offset,
    parse_alphas,
)
from alpha_harness.llm.keys import BudgetExhaustedError, LLMError, LLMUnavailable

from .atom_rules import is_single_dataset_body, judge_atom_alpha, validate_atom_expression
from .db_models import AtomTask, AtomTrial
from .generator import (
    ATOM_SYSTEM_PROMPT,
    atom_memory_of,
    atom_user_prompt,
    build_atom_context,
    draw_atom_settings,
    pick_atom_dataset,
)

log = structlog.get_logger(__name__)

POLL_INTERVAL = 2.0
MAX_PARALLEL_LLM = 4
CHECK_INTERVAL = 2.0


def _extract_metrics_from_alpha(body: dict[str, Any]) -> dict[str, Any]:
    is_block = body.get("is") if isinstance(body.get("is"), dict) else {}
    checks = is_block.get("checks") if isinstance(is_block.get("checks"), list) else []
    settings = body.get("settings") if isinstance(body.get("settings"), dict) else {}

    sharpe_2y: float | None = None
    max_weight: float | None = None
    self_corr: float | None = None
    prod_corr: float | None = None

    for ch in checks:
        if not isinstance(ch, dict):
            continue
        name = str(ch.get("name") or "").upper()
        val = ch.get("value")
        if name in ("LOW_2Y_SHARPE", "IS_LADDER_SHARPE") and isinstance(val, (int, float)):
            sharpe_2y = float(val)
        elif name == "CONCENTRATED_WEIGHT" and isinstance(val, (int, float)):
            max_weight = float(val)
        elif name == "SELF_CORRELATION" and isinstance(val, (int, float)):
            self_corr = float(val)
        elif name == "PROD_CORRELATION" and isinstance(val, (int, float)):
            prod_corr = float(val)

    return {
        "sharpe": is_block.get("sharpe"),
        "fitness": is_block.get("fitness"),
        "turnover": is_block.get("turnover"),
        "returns": is_block.get("returns"),
        "drawdown": is_block.get("drawdown"),
        "sharpe_2y": sharpe_2y,
        "max_weight": max_weight,
        "self_corr": self_corr,
        "prod_corr": prod_corr,
        "checks": checks,
        "classifications": body.get("classifications") if isinstance(body.get("classifications"), list) else [],
        "simulation_mode": settings.get("simulationMode"),
        "universe": settings.get("universe"),
        "submitted": str(body.get("stage") or "").upper() == "OS" or str(body.get("status") or "").upper() == "ACTIVE",
    }


class AtomRunner:
    """Drives all running AtomTasks, LLM parallel generation, harvest, and correlation verification."""

    def __init__(self, state: Any) -> None:
        self.state = state
        self._loop_task: asyncio.Task[None] | None = None
        self._check_task: asyncio.Task[None] | None = None
        self._locks: dict[int, asyncio.Lock] = {}
        self._calls: dict[int, dict[asyncio.Task[None], str]] = {}
        self._retry: dict[int, float] = {}

    def lock(self, task_id: int) -> asyncio.Lock:
        return self._locks.setdefault(task_id, asyncio.Lock())

    async def start(self) -> None:
        if self._loop_task is None:
            self._loop_task = asyncio.create_task(self._run_loop(), name="atom-runner")
        if self._check_task is None:
            self._check_task = asyncio.create_task(self._check_loop(), name="atom-corr-checker")

    async def stop(self) -> None:
        for task_id, calls in list(self._calls.items()):
            for t in list(calls):
                t.cancel()
        self._calls.clear()
        for t in (self._loop_task, self._check_task):
            if t is not None:
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await t
        self._loop_task = None
        self._check_task = None

    def _active_calls(self, task_id: int) -> dict[asyncio.Task[None], str]:
        calls = self._calls.get(task_id)
        if not calls:
            return {}
        live = {t: ds for t, ds in calls.items() if not t.done()}
        if live:
            self._calls[task_id] = live
        else:
            self._calls.pop(task_id, None)
        return dict(live)

    def _track_call(self, task_id: int, task: asyncio.Task[None], dataset_id: str) -> None:
        self._calls.setdefault(task_id, {})[task] = dataset_id

        def _done(done_t: asyncio.Task[None]) -> None:
            bucket = self._calls.get(task_id)
            if bucket is not None:
                bucket.pop(done_t, None)
                if not bucket:
                    self._calls.pop(task_id, None)

        task.add_done_callback(_done)

    async def _run_loop(self) -> None:
        while True:
            try:
                async with self.state.db.session() as session:
                    running = list(
                        (
                            await session.scalars(
                                select(AtomTask).where(AtomTask.status == "RUNNING").order_by(AtomTask.id)
                            )
                        ).all()
                    )
                for row in running:
                    await self._advance_task(row.id)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("atom_runner.loop_error")
            await asyncio.sleep(POLL_INTERVAL)

    async def _advance_task(self, task_id: int) -> None:
        async with self.lock(task_id):
            async with self.state.db.session() as session:
                task = await session.get(AtomTask, task_id)
                if task is None or task.status != "RUNNING":
                    return

            await self._harvest(task_id)

            async with self.state.db.session() as session:
                task = await session.get(AtomTask, task_id)
                if task is None or task.status != "RUNNING":
                    return
                committed = int(
                    (
                        await session.scalar(
                            select(func.count()).where(
                                AtomTrial.task_id == task_id,
                                AtomTrial.state.in_(["IN_ENGINE", "COMPLETE", "FAIL"]),
                            )
                        )
                    )
                    or 0
                )
                in_flight = int(
                    (
                        await session.scalar(
                            select(func.count()).where(
                                AtomTrial.task_id == task_id,
                                AtomTrial.state == "IN_ENGINE",
                            )
                        )
                    )
                    or 0
                )
                parked = list(
                    (
                        await session.scalars(
                            select(AtomTrial)
                            .where(
                                AtomTrial.task_id == task_id,
                                AtomTrial.state == "QUEUED_OFFLINE",
                            )
                            .order_by(AtomTrial.number)
                        )
                    ).all()
                )

            batch_size = max(1, task.cores) * MULTI_SIMULATION_SIZE
            prefetch = MULTI_SIMULATION_SIZE if batch_size >= 2 * MULTI_SIMULATION_SIZE else 0
            remaining = max(0, task.max_simulations - committed)
            want = max(0, min(batch_size + prefetch - in_flight, remaining))

            sent = 0
            if want > 0 and parked:
                to_send = parked[:want]
                reqs = [
                    SimulationRequest(
                        settings=SimulationSettings.model_validate(t.settings),
                        regular=t.expression,
                    )
                    for t in to_send
                ]
                res = await self.state.engine.enqueue(reqs, task=task.task_key)
                outcomes = res.get("outcomes") or []
                async with self.state.db.session() as session:
                    for trial_row, out in zip(to_send, outcomes, strict=False):
                        db_trial = await session.get(AtomTrial, trial_row.id)
                        if db_trial is None:
                            continue
                        status = str(out.get("status") or "")
                        db_trial.simulation_record_id = out.get("recordId")
                        if out.get("alphaId"):
                            db_trial.alpha_id = str(out["alphaId"])
                        if status == "SKIPPED" and db_trial.alpha_id:
                            db_trial.state = "IN_ENGINE"  # Harvested on next pass cleanly
                        elif status in ("QUEUED", "PENDING", "RUNNING"):
                            db_trial.state = "IN_ENGINE"
                        else:
                            db_trial.state = "IN_ENGINE"
                    await session.commit()
                sent = len(to_send)

            left = len(parked) - sent
            remaining_after = max(0, remaining - sent)

            if task.mode == "ai":
                await self._maybe_generate_ai(task, left, remaining_after, in_flight + sent)
            else:
                # Sweep / Manual tasks finish once all offline-queued items are sent & settled.
                active_calls = self._active_calls(task.id)
                if not active_calls and left == 0 and (in_flight + sent) == 0:
                    await self._finish_task(task.id, "COMPLETE", "Completed all Atom simulations.")

            await self.state.notify("tasks")

    async def _finish_task(self, task_id: int, status: str, message: str | None) -> None:
        async with self.state.db.session() as session:
            task = await session.get(AtomTask, task_id)
            if task is None:
                return
            task.status = status
            if message:
                task.message = message
            task.finished_at = utcnow()
            task_key = task.task_key
            await session.commit()
        await self.state.engine.drop_queued(task_key)
        await self.state.engine.set_quota(task_key, 0)
        await self.state.notify("tasks")

    async def _harvest(self, task_id: int) -> None:
        async with self.state.db.session() as session:
            open_trials = list(
                (
                    await session.scalars(
                        select(AtomTrial).where(
                            AtomTrial.task_id == task_id,
                            AtomTrial.state == "IN_ENGINE",
                            AtomTrial.simulation_record_id.is_not(None),
                        )
                    )
                ).all()
            )
            if not open_trials:
                return
            rec_ids = [t.simulation_record_id for t in open_trials if t.simulation_record_id is not None]
            recs = {
                r.id: r
                for r in (
                    await session.scalars(
                        select(SimulationRecord).where(SimulationRecord.id.in_(rec_ids))
                    )
                ).all()
            }

        sem = asyncio.Semaphore(4)
        body_cache: dict[str, dict[str, Any]] = {}

        async def _load_body(alpha_id: str) -> dict[str, Any] | None:
            if alpha_id in body_cache:
                return body_cache[alpha_id]
            async with sem:
                try:
                    body = await self.state.endpoints.alpha_body(alpha_id)
                    body_cache[alpha_id] = body
                    return body
                except Exception:
                    log.warning("atom_runner.alpha_fetch_failed", alpha_id=alpha_id, exc_info=True)
                    return None

        updates: list[tuple[int, str, str | None, dict[str, Any] | None, str | None]] = []
        for t in open_trials:
            rec = recs.get(t.simulation_record_id or -1)
            if rec is None:
                updates.append((t.id, "FAIL", None, None, "Simulation record missing."))
                continue
            st = SimStatus(rec.status)
            if st in ACTIVE:
                continue
            if st in (SimStatus.COMPLETE, SimStatus.SKIPPED) and rec.alpha_id:
                body = await _load_body(rec.alpha_id)
                updates.append((t.id, "COMPLETE", rec.alpha_id, body, None))
            else:
                updates.append((t.id, "FAIL", rec.alpha_id, None, rec.message or f"Simulation {st.value}"))

        if not updates:
            return

        async with self.state.db.session() as session:
            for tid, new_state, aid, body, err_msg in updates:
                row = await session.get(AtomTrial, tid)
                if row is None:
                    continue
                row.state = new_state
                if aid:
                    row.alpha_id = aid
                row.finished_at = utcnow()
                if new_state == "FAIL" or body is None:
                    row.verdict_tier = "FAILED"
                    row.verdict_reason = err_msg or "No Alpha returned by BRAIN."
                    continue

                metrics = _extract_metrics_from_alpha(body)
                cls_atom = is_single_dataset_body(body)
                verdict = judge_atom_alpha(
                    metrics["checks"],
                    sharpe=metrics["sharpe"],
                    simulation_mode=metrics["simulation_mode"],
                    classifications_atom=cls_atom,
                    expression_is_atom=True,
                )
                row.sharpe = metrics["sharpe"]
                row.fitness = metrics["fitness"]
                row.turnover = metrics["turnover"]
                row.returns = metrics["returns"]
                row.drawdown = metrics["drawdown"]
                row.sharpe_2y = metrics["sharpe_2y"]
                row.max_weight = metrics["max_weight"]
                row.self_corr = metrics["self_corr"]
                row.prod_corr = metrics["prod_corr"]
                row.checks = metrics["checks"]
                row.classifications = metrics["classifications"]
                row.submitted = bool(metrics["submitted"])
                row.is_single_dataset = cls_atom
                row.verdict_tier = verdict.tier
                row.verdict_reason = verdict.reason
            await session.commit()

    async def _maybe_generate_ai(
        self, task: AtomTask, left: int, remaining: int, active_sims: int
    ) -> None:
        llm = dict(task.llm_state or {})
        calls = int(llm.get("calls") or 0)
        cap = max(4, 2 * -(-task.max_simulations // PER_CALL))
        stop = (
            "The last 3 LLM calls produced no valid Atom expressions."
            if int(llm.get("empty") or 0) >= 3
            else (f"Reached LLM call cap ({cap})." if calls >= cap else None)
        )
        active = self._active_calls(task.id)
        target_buffer = min(max(1, task.cores) * MULTI_SIMULATION_SIZE + PER_CALL, remaining)
        if stop:
            if not active and left == 0 and active_sims == 0:
                await self._finish_task(task.id, "COMPLETE", f"Stopped: {stop}")
            return
        if _brain_blocked(self.state) or left >= target_buffer or time.monotonic() < self._retry.get(task.id, 0.0):
            return

        dataset_ids: list[str] = list((task.params or {}).get("datasetIds") or [])
        if not dataset_ids:
            return
        deficit = max(0, target_buffer - left)
        needed = -(-deficit // PER_CALL)
        batch_slots = max(1, -(-(max(1, task.cores) * MULTI_SIMULATION_SIZE) // PER_CALL))
        if int(llm.get("empty") or 0) > 0 or left >= min(max(1, task.cores) * MULTI_SIMULATION_SIZE, remaining):
            max_parallel = 1
        elif len(dataset_ids) > 1:
            max_parallel = min(MAX_PARALLEL_LLM, len(dataset_ids), batch_slots)
        elif task.cores >= 4:
            max_parallel = 2
        else:
            max_parallel = 1

        desired = min(max_parallel, max(0, cap - calls), needed)
        to_spawn = max(0, desired - len(active))
        by = dict(llm.get("byDataset") or {})
        in_flight_ds = list(active.values())

        for _ in range(to_spawn):
            dataset = await pick_atom_dataset(self.state.db, task.id, dataset_ids, by, in_flight_ds)
            same_ds = sum(1 for d in in_flight_ds if d == dataset)
            t = asyncio.create_task(
                self._write_ai_batch(task.id, dataset_id=dataset, offset_shift=same_ds * FIELDS_PER_CALL),
                name=f"atom-llm-{task.id}-{dataset}",
            )
            self._track_call(task.id, t, dataset)
            in_flight_ds.append(dataset)

    async def _write_ai_batch(
        self, task_id: int, *, dataset_id: str, offset_shift: int = 0
    ) -> None:
        try:
            async with self.state.db.session() as session:
                task = await session.get(AtomTask, task_id)
                if task is None or task.status != "RUNNING":
                    return
                params = dict(task.params or {})
                llm = dict(task.llm_state or {})
                region = task.region
                delay = task.delay
                universes = list(params.get("universes") or [])
                neutralizations = list(params.get("neutralizations") or [])
                hypothesis = str(params.get("hypothesis") or "")
                model_ref = str(params.get("model") or "")
                only_model = bool(params.get("onlyModel"))
                truncation = float(params.get("truncation") or 0.08)
                max_trade = bool(params.get("maxTrade"))

            refs = [model_ref] if model_ref else []
            if not only_model:
                refs += [str(m["ref"]) for m in await self.state.llm.runnable()]
            models = [m for ref in dict.fromkeys(refs) if (m := self.state.llm.registry.get(ref))]
            operators = await self.state.metadata.cached_operators() or []
            if not models or not operators:
                return

            ctx, foreign_fields = await build_atom_context(
                self.state.catalog, region, delay, universes, dataset_id
            )
            if ctx is None:
                return

            memory = await atom_memory_of(self.state.db, task_id, dataset_id)
            by = dict(llm.get("byDataset") or {})
            base_offset = int(by.get(dataset_id, {}).get("offset", 0))
            n_fields = len(ctx.fields)
            offset = (
                (base_offset + offset_shift) % n_fields
                if offset_shift and n_fields > FIELDS_PER_CALL
                else base_offset
            )

            items: list[dict[str, Any]] = []
            answered = False
            failed_err = False
            spent: list[BudgetExhaustedError] = []
            down: LLMUnavailable | None = None
            entry: dict[str, Any] = {}
            model = models[0]
            shown = 0
            for model in models:
                user, shown = atom_user_prompt(
                    ctx, operators, region, delay, universes, hypothesis, memory, offset, model.prompt_tokens
                )
                entry = {"at": utcnow().isoformat(), "dataset": dataset_id, "model": model.id, "fields": shown}
                try:
                    answer = await self.state.llm.generate(
                        system=ATOM_SYSTEM_PROMPT,
                        user=user,
                        model_ref=model.ref,
                        response_schema=SCHEMA,
                        temperature=1.0,
                    )
                except BudgetExhaustedError as exc:
                    spent.append(exc)
                    continue
                except LLMUnavailable as exc:
                    down = exc
                    continue
                except LLMError as exc:
                    self._retry[task_id] = max(self._retry.get(task_id, 0.0), time.monotonic() + 60.0)
                    entry["error"] = str(exc)[:300]
                    failed_err = True
                    break
                answered = True
                items = parse_alphas(answer.text)[:40]
                entry["tokens"] = answer.total_tokens
                if not items:
                    entry["error"] = "Answer was not valid Alpha JSON: " + answer.text[:200]
                break
            else:
                if down is None and spent:
                    delay_s = max(5.0, min(e.retry_after for e in spent))
                    self._retry[task_id] = max(self._retry.get(task_id, 0.0), time.monotonic() + delay_s)
                    return
                self._retry[task_id] = max(self._retry.get(task_id, 0.0), time.monotonic() + 60.0)
                if down is not None:
                    entry["error"] = str(down)[:300]

            table = operator_table(operators)
            rng = random.Random()
            async with self.lock(task_id), self.state.db.session() as session:
                stored = await session.get(AtomTask, task_id)
                if stored is None:
                    return
                seen = set(
                    (
                        await session.scalars(
                            select(AtomTrial.expression).where(AtomTrial.task_id == task_id)
                        )
                    ).all()
                )
                last = await session.scalar(
                    select(func.max(AtomTrial.number)).where(AtomTrial.task_id == task_id)
                )
                number = -1 if last is None else int(last)
                valid = rejected = 0
                for item in items:
                    raw_expr = str(item.get("expression") or "").strip()
                    number += 1
                    try:
                        canon, used, _ = validate_atom_expression(
                            raw_expr,
                            dataset_id=dataset_id,
                            ctx=ctx,
                            table=table,
                            known_foreign_fields=foreign_fields,
                        )
                        if canon in seen:
                            raise Rejected("Duplicate expression in this task.")
                        settings = draw_atom_settings(
                            rng,
                            used,
                            ctx,
                            region,
                            delay,
                            universes,
                            neutralizations,
                            truncation=truncation,
                            max_trade=max_trade,
                        )
                        seen.add(canon)
                        valid += 1
                        session.add(
                            AtomTrial(
                                task_id=task_id,
                                number=number,
                                dataset_id=dataset_id,
                                model_id=model.id,
                                expression=canon,
                                settings=settings,
                                state="QUEUED_OFFLINE",
                                verdict_tier="PENDING",
                                region=region,
                                delay=delay,
                                universe=settings.get("universe"),
                            )
                        )
                    except Rejected as exc:
                        rejected += 1
                        session.add(
                            AtomTrial(
                                task_id=task_id,
                                number=number,
                                dataset_id=dataset_id,
                                model_id=model.id,
                                expression=raw_expr[:2000],
                                settings={},
                                state="REJECTED_OFFLINE",
                                verdict_tier="FAILED",
                                verdict_reason=str(exc)[:500],
                                is_single_dataset=False,
                                region=region,
                                delay=delay,
                                finished_at=utcnow(),
                            )
                        )
                llm_s = dict(stored.llm_state or {})
                if items:
                    llm_s["failed"] = 0
                elif failed_err:
                    llm_s["failed"] = int(llm_s.get("failed") or 0) + 1
                    if llm_s["failed"] >= 3:
                        llm_s["failed"] = 0
                        stored.status = "PAUSED"
                        stored.message = f"Paused after 3 LLM errors: {entry.get('error', '')}"
                if answered:
                    llm_s["calls"] = int(llm_s.get("calls") or 0) + 1
                    llm_s["empty"] = 0 if valid else int(llm_s.get("empty") or 0) + 1
                    by_ds = dict(llm_s.get("byDataset") or {})
                    mine = dict(by_ds.get(dataset_id) or {})
                    mine["calls"] = int(mine.get("calls") or 0) + 1
                    mine["offset"] = next_offset(int(mine.get("offset", 0)), shown, len(ctx.fields))
                    by_ds[dataset_id] = mine
                    llm_s["byDataset"] = by_ds
                    tally = dict(llm_s.get("byModel") or {})
                    tally[model.id] = int(tally.get(model.id) or 0) + 1
                    llm_s["byModel"] = tally
                entry |= {"valid": valid, "rejected": rejected}
                stored.llm_state = llm_s
                stored.calls = [*list(stored.calls or []), entry][-100:]
                await session.commit()
            await self.state.notify("tasks")
        except Exception:
            log.exception("atom_runner.write_failed", task_id=task_id, dataset=dataset_id)
            self._retry[task_id] = max(self._retry.get(task_id, 0.0), time.monotonic() + 60.0)

    async def _check_loop(self) -> None:
        """Automatically run BRAIN /alphas/{id}/check on IS-passing Atom Alphas to verify correlations & SINGLE_DATA_SET."""
        while True:
            try:
                if _brain_blocked(self.state):
                    await asyncio.sleep(5.0)
                    continue
                async with self.state.db.session() as session:
                    pending = await session.scalar(
                        select(AtomTrial)
                        .where(AtomTrial.verdict_tier == "CHECKING", AtomTrial.alpha_id.is_not(None))
                        .order_by(AtomTrial.id)
                        .limit(1)
                    )
                if pending is not None and pending.alpha_id:
                    await self.verify_alpha(pending.id)
                    await asyncio.sleep(CHECK_INTERVAL)
                else:
                    await asyncio.sleep(3.0)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.warning("atom_runner.check_loop_error", exc_info=True)
                await asyncio.sleep(5.0)

    async def verify_alpha(self, trial_id: int) -> dict[str, Any]:
        """Run BRAIN submission check (/alphas/{id}/check) + reload alpha classifications cleanly."""
        async with self.state.db.session() as session:
            trial = await session.get(AtomTrial, trial_id)
            if trial is None or not trial.alpha_id:
                return {}
            alpha_id = trial.alpha_id

        check_body = await self.state.endpoints.check_alpha(alpha_id)
        full_body = await self.state.endpoints.alpha_body(alpha_id)
        # Prefer freshly resolved checks from check_alpha if present.
        merged_checks = ((check_body.get("is") or {}).get("checks")) or ((full_body.get("is") or {}).get("checks")) or []
        if merged_checks:
            full_body.setdefault("is", {})["checks"] = merged_checks

        metrics = _extract_metrics_from_alpha(full_body)
        cls_atom = is_single_dataset_body(full_body)
        verdict = judge_atom_alpha(
            metrics["checks"],
            sharpe=metrics["sharpe"],
            simulation_mode=metrics["simulation_mode"],
            classifications_atom=cls_atom,
            expression_is_atom=True,
        )

        async with self.state.db.session() as session:
            row = await session.get(AtomTrial, trial_id)
            if row is not None:
                row.sharpe = metrics["sharpe"]
                row.fitness = metrics["fitness"]
                row.turnover = metrics["turnover"]
                row.returns = metrics["returns"]
                row.drawdown = metrics["drawdown"]
                row.sharpe_2y = metrics["sharpe_2y"]
                row.max_weight = metrics["max_weight"]
                row.self_corr = metrics["self_corr"]
                row.prod_corr = metrics["prod_corr"]
                row.checks = metrics["checks"]
                row.classifications = metrics["classifications"]
                row.submitted = bool(metrics["submitted"])
                row.is_single_dataset = cls_atom
                row.verdict_tier = verdict.tier
                row.verdict_reason = verdict.reason
                await session.commit()
        await self.state.notify("alphas")
        return {"verdict": verdict.tier, "reason": verdict.reason, "alphaId": alpha_id}
