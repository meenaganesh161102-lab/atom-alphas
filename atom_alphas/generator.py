"""Atom (Single-Dataset) prompt builder, expression generator, and near-miss polisher."""

import math
import random
import time
from typing import Any

import structlog
from sqlalchemy import func, or_, select

from alpha_harness.brain.platform import (
    GROUPING_FIELDS,
    MULTI_COUNTRY_REGIONS,
    MULTI_SIMULATION_SIZE,
    REGION_AGNOSTIC_REGION,
)
from alpha_harness.brain.schemas import FULL_MODE, SimulationSettings
from alpha_harness.catalog.queries import CatalogQueries, FieldFilter, Tuple4
from alpha_harness.llm.keys import BudgetExhaustedError, LLMError, LLMUnavailable
from alpha_harness.labs.fastexpr import operator_table
from alpha_harness.labs.power_pool import (
    FIELDS_PER_CALL,
    PER_CALL,
    SCHEMA,
    Context,
    Field,
    Rejected,
    _pick_weighted,
    _wrap_signal_expr,
    next_offset,
    operators_text,
    parse_alphas,
)
from alpha_harness.labs import search

from .atom_rules import GROUPING_SET, judge_atom_alpha, validate_atom_expression
from .db_models import AtomTask, AtomTrial

log = structlog.get_logger(__name__)

ATOM_SYSTEM_PROMPT = """\
You write Quantitative Trading Alphas for WorldQuant BRAIN in Fast Expression, and EVERY Alpha MUST be a strict ATOM (Single-Dataset) Regular Alpha.

STRICT ATOM RULES (NON-NEGOTIABLE)
1. ONE DATASET ONLY: Use data fields ONLY from the target dataset shown in the prompt. NEVER use close, open, high, low, vwap, volume, adv20, returns, cap, or any field from another dataset (unless the target dataset itself is pv1).
2. NEVER call PV1-only operators (inst_pnl, convert) unless the target dataset is pv1.
3. GROUPING FIELDS allowed without breaking Atom status: country, industry, subindustry, sector, market, currency, exchange, split, adjfactor. Pass GROUP fields and bucket(), group_cartesian_product(), or densify() ONLY as the group argument of group_rank, group_zscore, group_scale, group_neutralize, group_mean, group_extra, group_backfill, or group_cartesian_product — never at the end of the expression and never inside +, -, *, /, or ts_*.
4. VECTOR fields MUST sit straight inside a vec_* operator (e.g. vec_avg(f), vec_sum(f), vec_stddev(f)). Wrap outside: ts_backfill(vec_avg(f), 60).
5. Lookbacks in ts_* operators must be integers >= 1 (e.g. 5, 20, 60, 120, 252). Always write k by name in kth_element(x, d, k=1), range/buckets by name in bucket(rank(x), range="0, 1, 0.2"), and an integer literal in ts_step(1).
6. NO arbitrary 8-operator or 3-field Power Pool limits here — write clean, expressive multi-operator formulas combining multiple strong fields from this single dataset!

HOW TO PASS ALL BRAIN METRICS (SHARPE, FITNESS, TURNOVER, CONCENTRATION, 2Y/LADDER, SUB-UNIVERSE)
- Low/sparse coverage fields (fundamental, news, sentiment, analyst, model): wrap with ts_backfill(f, 60) or ts_backfill(f, 120) so stocks don't go NaN and weight doesn't concentrate (> 10% breaks CONCENTRATED_WEIGHT).
- Cross-sectional balance: normalize signals with rank(...), winsorize(..., std=4), zscore(...), or group_rank(..., industry/sector/country) before combining fields of different units/scales.
- Multi-country regions (GLB, EUR, ASI, AMR): neutralize or rank within country/industry/sector so single-country bias doesn't fail robustness or regional checks.
- Healthy turnover (1% to 70%, ideally ~5%–45% for high Fitness): avoid over-smoothing (< 1% fails LOW_TURNOVER) and smooth noisy daily ratios with ts_decay_linear(..., 5..15) or ts_mean(..., 5..20) to keep Fitness >= 1.0 (Delay-1) or >= 1.5 (Delay-0).
- Sub-universe & 2-Year IS stability: pair slow structural drivers (60/120/252 days) with shorter dynamics (5/20 days) so Sharpe holds up across sub-universes and the most recent 2 years.
"""


async def build_atom_context(
    catalog: Any,
    region: str,
    delay: int,
    universes: list[str],
    dataset_id: str,
) -> tuple[Context | None, frozenset[str]]:
    """Build single-dataset Context (NO PV basics added unless dataset_id == 'pv1')
    plus the set of foreign field names in the same market for clear error diagnostics.
    """
    marks = ", ".join("?" for _ in universes)
    rows = await catalog.query(
        f"""
        SELECT field_id, dataset_id, field_type, universe, coverage, description,
               region_coverage FROM data_field
        WHERE instrument_type = 'EQUITY' AND region = ? AND delay = ? AND universe IN ({marks})
          AND field_type IN ('MATRIX', 'VECTOR', 'GROUP')
          AND (dataset_id = ? OR field_id IN ({", ".join("?" for _ in GROUPING_FIELDS)}))
        """,  # noqa: S608
        [region, delay, *universes, dataset_id, *GROUPING_FIELDS],
    )
    if not any(r["dataset_id"] == dataset_id for r in rows):
        return None, frozenset()

    foreign_rows = await catalog.query(
        f"""
        SELECT DISTINCT field_id FROM data_field
        WHERE instrument_type = 'EQUITY' AND region = ? AND delay = ? AND universe IN ({marks})
          AND dataset_id != ?
          AND field_id NOT IN ({", ".join("?" for _ in GROUPING_FIELDS)})
        LIMIT 25000
        """,  # noqa: S608
        [region, delay, *universes, dataset_id, *GROUPING_FIELDS],
    )
    foreign_names = frozenset(str(r["field_id"]) for r in foreign_rows)

    meta = await catalog.query(
        "SELECT name, description, category_name, subcategory_name FROM data_set "
        "WHERE region = ? AND delay = ? AND dataset_id = ? LIMIT 1",
        [region, delay, dataset_id],
    )
    held: dict[str, set[str]] = {}
    info: dict[str, dict[str, Any]] = {}
    rank = {u: i for i, u in enumerate(universes)}
    for r in rows:
        fid = str(r["field_id"])
        held.setdefault(fid, set()).add(str(r["universe"]))
        best = info.get(fid)
        if best is None or rank[str(r["universe"])] < rank[str(best["universe"])]:
            info[fid] = r

    own = {f for f, r in info.items() if r["dataset_id"] == dataset_id}

    def mk_field(f: str) -> Field:
        r = info[f]
        return Field(
            f,
            str(r["field_type"]),
            r["coverage"],
            str(r["description"] or "")[:160],
            r["region_coverage"],
        )

    fields = tuple(
        sorted(
            (mk_field(f) for f in own if f not in GROUPING_FIELDS),
            key=lambda x: (-(x.coverage or 0), x.id),
        )
    )
    m = meta[0] if meta else {}
    ctx = Context(
        id=dataset_id,
        name=str(m.get("name") or dataset_id),
        category=" › ".join(str(c) for c in (m.get("category_name"), m.get("subcategory_name")) if c),
        description=str(m.get("description") or "")[:800],
        fields=fields,
        basics=(),  # Strictly NO foreign PV fields in Atom prompts!
        groups=tuple(g for g in GROUPING_FIELDS if g in info),
        types={f: str(r["field_type"]) for f, r in info.items()},
        own=frozenset(own),
        names=frozenset(info),
        held={f: frozenset(u) for f, u in held.items()},
    )
    return ctx, foreign_names


def draw_atom_settings(
    rng: random.Random,
    used: frozenset[str],
    ctx: Context,
    region: str,
    delay: int,
    universes: list[str],
    neutralizations: list[str],
    decays: list[int] | None = None,
    truncation: float = 0.08,
    max_trade: bool = False,
) -> dict[str, Any]:
    """Sample FULL-mode settings compatible with the fields' universe coverage."""
    fit = [u for u in universes if all(u in ctx.held.get(f, ()) for f in used)]
    if not fit:
        raise Rejected(f"No chosen universe has all of {', '.join(sorted(used))}.")
    decay_pool = decays or list(search.DECAYS)
    data: dict[str, Any] = {
        "region": region,
        "delay": delay,
        "universe": rng.choice(fit),
        "neutralization": rng.choice(neutralizations),
        "decay": rng.choice(decay_pool),
        "truncation": truncation,
        "simulationMode": FULL_MODE,
    }
    if max_trade:
        data["maxTrade"] = "ON"
    return SimulationSettings.model_validate(data).model_dump(by_alias=True, exclude_none=True)


async def pick_atom_dataset(
    db: Any, task_id: int, dataset_ids: list[str], by: dict[str, Any], exclude: list[str]
) -> str:
    """Explore every chosen dataset at least twice, then UCB-favor datasets yielding passing metrics."""
    ids = [d for d in dataset_ids if d not in exclude] or list(dataset_ids)
    if len(ids) <= 1:
        return ids[0]
    unexplored = [d for d in ids if int(by.get(d, {}).get("calls") or 0) < 2]
    if unexplored:
        return min(unexplored, key=lambda d: (int(by.get(d, {}).get("calls") or 0), ids.index(d)))

    async with db.session() as session:
        rows = (
            await session.execute(
                select(
                    AtomTrial.dataset_id,
                    func.count().filter(AtomTrial.state == "COMPLETE"),
                    func.count().filter(AtomTrial.state == "FAIL"),
                    func.count().filter(
                        AtomTrial.verdict_tier.in_(["PASSED", "CHECKING"])
                    ),
                    func.count().filter(AtomTrial.verdict_tier == "PASSED"),
                )
                .where(AtomTrial.task_id == task_id, AtomTrial.dataset_id.in_(ids))
                .group_by(AtomTrial.dataset_id)
            )
        ).all()
    stats = {str(d): (int(c or 0), int(f or 0), int(g or 0), int(p or 0)) for d, c, f, g, p in rows}
    total_calls = sum(int(by.get(d, {}).get("calls") or 0) for d in ids)

    def ucb(d: str) -> tuple[float, int]:
        calls = int(by.get(d, {}).get("calls") or 0)
        comp, fail, good, passed = stats.get(d, (0, 0, 0, 0))
        reliability = (comp + 2.0) / (comp + fail + 2.0)
        yield_rate = (good + 4.0 * passed + 1.0) / (comp + 5.0)
        explore = 0.35 * math.sqrt(math.log(total_calls + 2.0) / (calls + 1.0))
        return (reliability * (yield_rate + explore), -ids.index(d))

    return max(ids, key=ucb)


async def atom_memory_of(db: Any, task_id: int, dataset_id: str) -> str:
    """Summarize passing, near-miss, queued, and rejected Atom trials for this dataset."""
    async with db.session() as session:
        done = list(
            (
                await session.scalars(
                    select(AtomTrial)
                    .where(
                        AtomTrial.task_id == task_id,
                        AtomTrial.dataset_id == dataset_id,
                        AtomTrial.state == "COMPLETE",
                        AtomTrial.sharpe.is_not(None),
                    )
                    .order_by(AtomTrial.sharpe.desc(), AtomTrial.number)
                    .limit(20)
                )
            ).all()
        )
        waiting = list(
            (
                await session.scalars(
                    select(AtomTrial)
                    .where(
                        AtomTrial.task_id == task_id,
                        AtomTrial.dataset_id == dataset_id,
                        AtomTrial.state.in_(["QUEUED_OFFLINE", "IN_ENGINE"]),
                    )
                    .order_by(AtomTrial.number.desc())
                    .limit(12)
                )
            ).all()
        )[::-1]
        rejected = list(
            (
                await session.scalars(
                    select(AtomTrial)
                    .where(
                        AtomTrial.task_id == task_id,
                        AtomTrial.dataset_id == dataset_id,
                        AtomTrial.state == "REJECTED_OFFLINE",
                    )
                    .order_by(AtomTrial.number.desc())
                    .limit(4)
                )
            ).all()
        )[::-1]

    parts: list[str] = []
    if done:
        lines = []
        for t in done:
            tag = (
                "PASSED ALL"
                if t.verdict_tier == "PASSED"
                else ("CHECKING" if t.verdict_tier == "CHECKING" else f"FAIL: {(t.verdict_reason or '')[:70]}")
            )
            fit_s = f"fit={t.fitness:.2f}" if t.fitness is not None else "fit=?"
            tvr_s = f"tvr={t.turnover * 100:.1f}%" if t.turnover is not None else "tvr=?"
            lines.append(
                f"Sh={t.sharpe:.2f} {fit_s} {tvr_s} [{tag}] | {(t.expression or '')[:260]}"
            )
        parts.append("Simulated on this dataset (Sharpe/Fitness/Turnover/Verdict):\n" + "\n".join(lines))
    if waiting:
        parts.append("Already queued (do not repeat):\n" + "\n".join((t.expression or "")[:240] for t in waiting))
    if rejected:
        parts.append(
            "Rejected offline (fix these mistakes):\n"
            + "\n".join(f"{(t.expression or '')[:200]} -> {(t.verdict_reason or '')[:100]}" for t in rejected)
        )
    return "\n\n".join(parts) or "None yet."


def atom_user_prompt(
    ctx: Context,
    operators: list[dict[str, Any]],
    region: str,
    delay: int,
    universes: list[str],
    hypothesis: str,
    memory: str,
    offset: int,
    budget: int,
) -> tuple[str, int]:
    """Prompt laid out in provider cache order: invariant rules/operators first, dataset slice, then memory."""
    d_rule = "Sharpe >= 2.69, Fitness >= 1.5, 2Y Sharpe >= 2.69" if delay == 0 else "Sharpe >= 1.58, Fitness >= 1.0, 2Y/Ladder Sharpe >= 1.58"
    head = "\n\n".join(
        [
            f"MARKET & TARGET\nRegion {region} · Delay {delay} · Universes {', '.join(universes)}\n"
            f"Mode: FULL Simulation · Atom Target: SINGLE DATASET ONLY ({ctx.id})\n"
            f"Goal: PASS ALL metrics ({d_rule}, Turnover 1%-70%, Max Weight < 10%, Sub-Universe Sharpe PASS).",
            "OPERATORS\n" + operators_text(operators),
            "GROUPING FIELDS (only cross-dataset fields allowed)\n" + ", ".join(ctx.groups),
            f"TARGET DATASET (USE FIELDS ONLY FROM THIS DATASET)\n{ctx.id} · {ctx.name} · {ctx.category}\n{ctx.description}",
        ]
    )
    tail = "\n\n".join(
        [
            f"YOUR EARLIER ATOM ALPHAS ON {ctx.id}\n{memory}",
            (
                f"HYPOTHESIS TO TEST\n{hypothesis}\n"
                f"Write {PER_CALL} new ATOM Regular Alphas using ONLY fields from {ctx.id} (plus grouping fields)."
                if hypothesis
                else f"Write {PER_CALL} new ATOM Regular Alphas using ONLY fields from {ctx.id} (plus grouping fields). Focus on high Fitness, balanced weight, and passing all sub-period checks."
            ),
        ]
    )
    room = budget * 4 - len(ATOM_SYSTEM_PROMPT) - len(head) - len(tail) - 200
    total = len(ctx.fields)
    start = offset % total if total else 0
    ordered = ctx.fields[start:] + ctx.fields[:start]
    lines: list[str] = []
    for f in ordered[:FIELDS_PER_CALL]:
        cov = "?" if f.coverage is None else f"{f.coverage * 100:.0f}%"
        line = f"{f.id} · {f.type} · {cov} · {f.description}"
        if room - len(line) < 0:
            break
        room -= len(line) + 1
        lines.append(line)
    title = f"FIELDS OF {ctx.id} · {start + 1}-{start + len(lines)} of {total:,}, highest coverage first"
    return f"{head}\n\n{title}\n" + "\n".join(lines) + f"\n\n{tail}", len(lines)
