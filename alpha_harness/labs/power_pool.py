"""LLM Power Pool Lab: an LLM writes Power Pool Alphas for one dataset at a time.

While a task runs, a background call asks the chosen model for 20 expressions. Each is
checked offline (operators, fields, at most 8 operators and 3 data fields, counted the way
BRAIN counts them), given a random universe, neutralization and decay, and kept as a
waiting trial until cores are free. Calls never happen inside ``advance``.
"""

import json
import math
import random
import time
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import structlog
from sqlalchemy import func, or_, select

from ..vault.yields import ADVISORY_WARNING_CHECKS
from ..brain.platform import IGNORED_CHECKS, GROUPING_FIELDS, MAX_TRADE_REGIONS, MULTI_COUNTRY_REGIONS, POWER_POOL_MAX_OPERATORS, PV1_OPERATORS, REGION_AGNOSTIC_REGION, UNCOUNTED_OPERATORS
from ..brain.schemas import SimulationSettings
from ..catalog.queries import CatalogQueries, FieldFilter, Tuple4
from ..db.models import Study, StudyStatus, Trial, TrialState, utcnow
from ..llm.keys import BudgetExhaustedError, LLMError, LLMUnavailable
from ..llm.prompts import POWER_POOL_LAB
from ..llm.text import FENCE
from ..tasks import spawn
from . import scheduler, search
from .fastexpr import (
    Node,
    ParseError,
    data_fields,
    explicit,
    operator_count,
    operator_table,
    parse,
    render,
    validate,
    walk_with_parents,
)
from .objectives import FAILURE
from .params import PowerPoolParams, params_of

if TYPE_CHECKING:  # pragma: no cover
    import asyncio

    from ..db.duck import Catalog
    from .study import Optimizer

log = structlog.get_logger(__name__)

PER_CALL = 20
FIELDS_PER_CALL = 200
MAX_PARALLEL_CALLS = 4
#: Price and volume basics every market has, offered beside the chosen datasets' own fields.
DATA_FIELDS = ("close", "open", "high", "low", "vwap", "volume", "adv20", "returns", "cap")
PROPOSED = "Written by the LLM; waiting for cores."
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "alphas": {
            "type": "array",
            "minItems": PER_CALL,
            "maxItems": PER_CALL,
            "items": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["alphas"],
    "additionalProperties": False,
}

#: In memory, so a restart loses at most the in-flight LLM requests per task.
_calls: dict[int, dict[asyncio.Task[None], str]] = {}
_retry: dict[int, float] = {}


def _active_calls(study_id: int) -> dict[asyncio.Task[None], str]:
    tasks = _calls.get(study_id)
    if not tasks:
        return {}
    live = {t: ds for t, ds in tasks.items() if not t.done()}
    if live:
        _calls[study_id] = live
    else:
        _calls.pop(study_id, None)
    return dict(live)


def _track_call(study_id: int, task: asyncio.Task[None], dataset: str) -> None:
    _calls.setdefault(study_id, {})[task] = dataset

    def _drop(done_task: asyncio.Task[None]) -> None:
        tasks = _calls.get(study_id)
        if tasks is not None:
            tasks.pop(done_task, None)
            if not tasks:
                _calls.pop(study_id, None)

    task.add_done_callback(_drop)


class Rejected(ValueError):
    """Why an expression is thrown away before it is simulated."""


@dataclass(frozen=True, slots=True)
class Field:
    id: str
    type: str
    coverage: float | None
    description: str
    #: How many regions carry it, in the region-agnostic market; null in every other.
    regions: int | None


@dataclass(frozen=True, slots=True)
class Context:
    id: str
    name: str
    category: str
    description: str
    fields: tuple[Field, ...]  # the dataset's own, most complete first
    basics: tuple[Field, ...]
    groups: tuple[str, ...]
    types: dict[str, str]
    own: frozenset[str]
    names: frozenset[str]
    held: dict[str, frozenset[str]]


async def context_for(
    catalog: Catalog,
    region: str,
    delay: int,
    universes: list[str],
    dataset: str,
    narrow: FieldFilter | None = None,
) -> Context | None:
    marks = ", ".join("?" for _ in universes)
    extra = (*DATA_FIELDS, *GROUPING_FIELDS)
    rows = await catalog.query(
        f"""
        SELECT field_id, dataset_id, field_type, universe, coverage, description,
               region_coverage FROM data_field
        WHERE instrument_type = 'EQUITY' AND region = ? AND delay = ? AND universe IN ({marks})
          AND field_type IN ('MATRIX', 'VECTOR', 'GROUP')
          AND (dataset_id = ? OR field_id IN ({", ".join("?" for _ in extra)}))
        """,  # noqa: S608
        [region, delay, *universes, dataset, *extra],
    )
    if not any(r["dataset_id"] == dataset for r in rows):
        return None
    meta = await catalog.query(
        "SELECT name, description, category_name, subcategory_name FROM data_set "
        "WHERE region = ? AND delay = ? AND dataset_id = ? LIMIT 1",
        [region, delay, dataset],
    )
    held: dict[str, set[str]] = {}
    info: dict[str, dict[str, Any]] = {}
    rank = {u: i for i, u in enumerate(universes)}
    for r in rows:
        field_id = str(r["field_id"])
        held.setdefault(field_id, set()).add(str(r["universe"]))
        best = info.get(field_id)
        if best is None or rank[str(r["universe"])] < rank[str(best["universe"])]:
            info[field_id] = r
    own = {f for f, r in info.items() if r["dataset_id"] == dataset}
    if narrow is not None:
        # Only what the Data Explorer showed when the dataset was chosen, read through its query.
        queries = CatalogQueries(catalog)
        shown: set[str] = set()
        for universe in universes:
            page = await queries.fields(
                Tuple4(region=region, delay=delay, universe=universe),
                narrow.model_copy(
                    update={"dataset_ids": [dataset], "limit": search.POOL_LIMIT, "offset": 0}
                ),
            )
            shown.update(str(r["field_id"]) for r in page.get("results") or [])
        own &= shown

    def field(f: str) -> Field:
        r = info[f]
        return Field(
            f,
            str(r["field_type"]),
            r["coverage"],
            str(r["description"] or "")[:160],
            r["region_coverage"],
        )

    # Ties broken by name: a set's order changes between calls and restarts, which would move
    # fields between the slices ``offset`` walks and break the prompt's cached prefix.
    fields = sorted(
        (field(f) for f in own if f not in GROUPING_FIELDS),
        key=lambda x: (-(x.coverage or 0), x.id),
    )
    m = meta[0] if meta else {}
    basics = (
        tuple(field(f) for f in DATA_FIELDS if f in info and f not in own)
        if dataset == "pv1"
        else ()
    )
    allowed_names = (
        set(own)
        | {g for g in GROUPING_FIELDS if g in info}
        | (set(DATA_FIELDS) & set(info) if dataset == "pv1" else set())
    )
    return Context(
        id=dataset,
        name=str(m.get("name") or dataset),
        category=" › ".join(
            str(c) for c in (m.get("category_name"), m.get("subcategory_name")) if c
        ),
        description=str(m.get("description") or "")[:800],
        fields=tuple(fields),
        basics=basics,
        groups=tuple(g for g in GROUPING_FIELDS if g in info),
        types={f: str(info[f]["field_type"]) for f in allowed_names if f in info},
        own=frozenset(own),
        names=frozenset(allowed_names),
        held={f: frozenset(u) for f, u in held.items()},
    )


_GROUP_UNIT_FIELDS = frozenset(GROUPING_FIELDS) - {"split", "adjfactor"}
_GROUP_ARG_SLOTS: dict[str, tuple[int, ...]] = {
    "group_rank": (1,),
    "group_scale": (1,),
    "group_zscore": (1,),
    "group_neutralize": (1,),
    "group_mean": (2,),
    "group_extra": (2,),
    "group_backfill": (1,),
    "group_cartesian_product": (0, 1),
    "densify": (0,),
}
_GROUP_RETURN_OPS = frozenset({"bucket", "group_cartesian_product", "densify"})


def _check_node_types(
    node: Any, ctx: Context | None, group_vars: set[str], defined_vars: set[str]
) -> bool:
    """Validate vec_* / GROUP placement rules; return whether ``node`` yields a GROUP unit."""
    kind = node.kind
    if kind == "seq":
        gvars = set(group_vars)
        dvars = set(defined_vars)
        last_idx = len(node.args) - 1
        for i, stmt in enumerate(node.args):
            if stmt.kind == "assign":
                rhs_group = _check_node_types(stmt.args[0], ctx, gvars, dvars)
                if i == last_idx:
                    raise Rejected("The expression ends in an assignment, so it produces no alpha signal.")
                dvars.add(stmt.value)
                if rhs_group:
                    gvars.add(stmt.value)
                else:
                    gvars.discard(stmt.value)
            else:
                is_group = _check_node_types(stmt, ctx, gvars, dvars)
                if i == last_idx:
                    return is_group
        return False
    if kind == "assign":
        _check_node_types(node.args[0], ctx, group_vars, defined_vars)
        raise Rejected("The expression ends in an assignment, so it produces no alpha signal.")
    if kind == "name":
        if (
            ctx is not None
            and node.value not in ctx.names
            and node.value not in defined_vars
            and node.value.lower() not in ("true", "false", "nan")
        ):
            raise Rejected(f"{node.value} must be defined before it is used.")
        return (
            node.value in group_vars
            or node.value in _GROUP_UNIT_FIELDS
            or (ctx is not None and ctx.types.get(node.value) == "GROUP")
        )
    if kind in ("num", "str"):
        return False
    if kind in ("unary", "binary", "ternary"):
        for arg in node.args:
            if _check_node_types(arg, ctx, group_vars, defined_vars):
                op = node.value or "ternary"
                raise Rejected(
                    f"Group value cannot be used inside '{op}'. Pass it only as the group argument of group_* operators."
                )
        return False
    if kind == "call":
        if node.value.startswith("vec_"):
            bad_arg = not node.args or node.args[0].kind != "name"
            if not bad_arg and ctx is not None:
                bad_arg = ctx.types.get(node.args[0].value) != "VECTOR"
            elif not bad_arg:
                bad_arg = node.args[0].value in DATA_FIELDS or node.args[0].value in _GROUP_UNIT_FIELDS
            if bad_arg:
                raise Rejected(
                    f"{node.value}(...) must take a raw VECTOR data field directly, not a MATRIX field or expression."
                )
        group_slots = _GROUP_ARG_SLOTS.get(node.value, ())
        for i, arg in enumerate(node.args):
            expects_group = i in group_slots
            arg_is_group = _check_node_types(arg, ctx, group_vars, defined_vars)
            if arg_is_group and not expects_group:
                raise Rejected(
                    f"Group value cannot be passed to {node.value}() at position {i}; use it only as the group argument of group_* operators."
                )
            if expects_group:
                if arg.kind in ("num", "str", "unary", "binary", "ternary") or (
                    arg.kind == "call" and not arg_is_group
                ):
                    raise Rejected(
                        f"{node.value}() expects a grouping field, bucket(...), densify(...), or group_cartesian_product(...) as its group argument."
                    )
                if arg.kind == "name" and ctx is not None and ctx.types.get(arg.value) == "VECTOR":
                    raise Rejected(f"{arg.value} is a VECTOR field and cannot be used as a group.")
        for _, kw_val in node.kwargs:
            if kw_val.kind not in ("num", "str", "name"):
                if _check_node_types(kw_val, ctx, group_vars, defined_vars):
                    raise Rejected(f"Group value cannot be passed as a keyword option to {node.value}().")
        return node.value in _GROUP_RETURN_OPS
    return False


def check(text: str, ctx: Context, table: dict[str, Any]) -> tuple[str, frozenset[str]]:
    """The canonical ATOM Single-Dataset expression and the fields it uses, or :class:`Rejected`."""
    try:
        tree = parse(text)
    except ParseError as exc:
        raise Rejected(f"Could not be read: {exc}") from exc
    if problems := validate(tree, table, set(ctx.names)):
        raise Rejected(problems[0])
    used = frozenset(f for f in data_fields(tree, grouping=True) if f in ctx.names)
    data = sorted(used - set(GROUPING_FIELDS))
    foreign = [f for f in data if f not in ctx.own]
    if foreign:
        raise Rejected(f"{foreign[0]} is outside {ctx.id}; ATOM Alphas use only one dataset.")
    if not used & (ctx.own - set(GROUPING_FIELDS)):
        raise Rejected(f"Uses no field of {ctx.id}.")
    if ctx.id != "pv1":
        for _, node, _ in walk_with_parents(tree):
            if node.kind == "call" and node.value in PV1_OPERATORS:
                raise Rejected(
                    f"{node.value}() reads pv1 alongside {ctx.id}; ATOM Alphas use only {ctx.id}."
                )
    vectors_wrapped(tree, ctx.types)
    if _check_node_types(tree, ctx, set(), set()):
        raise Rejected(
            "Expression ends with a group value (wrap it in group_rank, group_zscore, group_neutralize, or group_mean)."
        )
    return render(explicit(tree, table)), used


def vectors_wrapped(tree: Node, types: dict[str, str]) -> None:
    """:class:`Rejected` unless every VECTOR field sits straight inside a vec_ operator."""
    for _, node, parent in walk_with_parents(tree):
        if (
            node.kind == "name"
            and types.get(node.value) == "VECTOR"
            and (parent is None or parent.kind != "call" or not parent.value.startswith("vec_"))
        ):
            raise Rejected(
                f"{node.value} is a VECTOR field: put it straight inside a vec_ operator."
            )


_PREFERRED_NEUT_ORDER = (
    "STATISTICAL",
    "FAST",
    "COUNTRY",
    "REVERSION_AND_MOMENTUM",
    "CROWDING",
    "SUBINDUSTRY",
    "SECTOR",
)


def _pick_weighted(
    rng: random.Random,
    options: list[Any],
    weights: dict[Any, float] | None,
    *,
    explore: float = 0.25,
) -> Any:
    if len(options) <= 1 or not weights or rng.random() < explore:
        return rng.choice(options)
    scores = [max(0.05, float(weights.get(opt, 0.2))) for opt in options]
    return rng.choices(options, weights=scores, k=1)[0]


def draw(
    rng: random.Random,
    used: frozenset[str],
    ctx: Context,
    run: PowerPoolParams,
    profile: dict[str, dict[Any, float]] | None = None,
) -> dict[str, Any]:
    fit = [u for u in run.universes if all(u in ctx.held.get(f, ()) for f in used)]
    if not fit:
        raise Rejected(f"No downloaded universe has all of {', '.join(sorted(used))}.")
    prof = profile or {}
    universe = _pick_weighted(rng, fit, prof.get("universe"))
    neutralization = _pick_weighted(rng, run.neutralizations, prof.get("neutralization"))
    decay = int(_pick_weighted(rng, list(search.DECAYS), prof.get("decay")))
    extra: dict[str, str] = {}
    if run.region in MAX_TRADE_REGIONS:
        mt_weights = prof.get("maxTrade") or {"OFF": 0.78, "ON": 0.22}
        if _pick_weighted(rng, ["OFF", "ON"], mt_weights, explore=0.15) == "ON":
            extra = {"max_trade": "ON", "max_position": "OFF"}
    return SimulationSettings(
        region=run.region,
        delay=run.delay,
        universe=universe,
        neutralization=neutralization,
        decay=decay,
        truncation=search.TRUNCATION,
        **extra,
    ).model_dump(by_alias=True, exclude_none=True)


def operators_text(operators: list[dict[str, Any]]) -> str:
    table = operator_table(operators)
    by: dict[str, list[str]] = {}
    for o in operators:
        name = o.get("name")
        if name in table:
            line = f"{name}: {o.get('definition')} | {str(o.get('description') or '')[:160]}"
            by.setdefault(str(o.get("category") or "Other"), []).append(line)
    return "\n".join(f"## {c}\n" + "\n".join(lines) for c, lines in sorted(by.items()))


def _line(f: Field) -> str:
    coverage = "?" if f.coverage is None else f"{f.coverage * 100:.0f}%"
    # The region count only exists in the region-agnostic market, and there it decides
    # whether two fields can appear in one expression at all.
    regions = f" · {f.regions}/4 regions" if f.regions is not None else ""
    return f"{f.id} · {f.type} · {coverage}{regions} · {f.description}"


def _trial_metrics(trial: Any) -> tuple[float, float, float, list[str], bool]:
    res = getattr(trial, "result", None) or {}
    stats = res.get("stats") or {}
    values = getattr(trial, "values", None)
    sharpe = float(
        stats["sharpe"]
        if stats.get("sharpe") is not None
        else (values[0] if values else 0.0)
    )
    fitness = float(stats.get("fitness") or 0.0)
    turnover = float(stats.get("turnover") or 0.0)
    failed = [str(x) for x in (res.get("failedChecks") or [])]
    quick = bool(res.get("quick"))
    return sharpe, fitness, turnover, failed, quick


def _trial_issues(trial: Any) -> tuple[float, float, float, list[str], list[str], bool]:
    sharpe, fitness, turnover, failed, quick = _trial_metrics(trial)
    res = getattr(trial, "result", None) or {}
    warns = [str(x) for x in (res.get("warningChecks") or [])]
    if not warns and res.get("checks"):
        warns = [
            str(c.get("name"))
            for c in res["checks"]
            if str(c.get("result", "")).upper() == "WARNING"
            and (n := str(c.get("name", "")).upper()) not in IGNORED_CHECKS
            and n not in ADVISORY_WARNING_CHECKS
        ]
    issues = [*failed, *[w for w in warns if w not in failed]]
    return sharpe, fitness, turnover, failed, issues, quick


def _is_trap(sharpe: float, failed: list[str]) -> bool:
    """High-Sharpe concentrated/sparse failures that mislead LLMs if ranked on top."""
    return len(failed) >= 6 or (abs(sharpe) > 6.5 and len(failed) >= 2)


def _sharpe_2y(checks: list[dict[str, Any]]) -> float | None:
    for c in checks:
        if str(c.get("name", "")).upper() == "LOW_2Y_SHARPE" and isinstance(
            v := c.get("value"), int | float
        ):
            return float(v)
    return None


def _memory_rank_key(trial: Any) -> tuple[int, int, float, int]:
    sharpe, fitness, _, failed, issues, quick = _trial_issues(trial)
    res = getattr(trial, "result", None) or {}
    s2y = _sharpe_2y(res.get("checks") or [])
    trap = _is_trap(sharpe, failed)
    if not issues and not quick:
        tier = 4
    elif not failed and not quick:
        tier = 3
    elif not trap and len(issues) <= 2 and fitness >= 0.45 and abs(sharpe) >= 1.0 and "CONCENTRATED_WEIGHT" not in failed:
        tier = 2
    elif not trap:
        tier = 1
    else:
        tier = 0
    bonus_2y = 0.35 if (s2y is not None and s2y >= 1.58) else (-0.4 if (s2y is not None and s2y < 0.8) else 0.0)
    adjusted = sharpe + min(max(fitness, 0.0), 2.0) * 0.35 + bonus_2y - len(issues) * 0.4
    return (tier, -len(issues), adjusted, -int(getattr(trial, "number", 0) or 0))


def _expr_skeleton(expr: str) -> tuple[set[str], list[str]]:
    """Return non-grouping fields and top operator names used inside ``expr``."""
    try:
        tree = parse(expr)
    except ParseError:
        return set(), []
    fields = set(data_fields(tree, grouping=True)) - set(GROUPING_FIELDS)
    ops = [
        n.value
        for _, n, _ in walk_with_parents(tree)
        if n.kind == "call" and n.value not in UNCOUNTED_OPERATORS
    ]
    return fields, ops


async def memory_of(
    optimizer: Optimizer,
    study_id: int,
    dataset: str,
    *,
    ctx: Context | None = None,
    run: PowerPoolParams | None = None,
) -> str:
    """What the task already wrote for ``dataset``, ranked by submittability and novelty."""
    score = Trial.score
    mine = (Trial.study_id == study_id, func.json_extract(Trial.params, "$.dataset") == dataset)
    fails_expr = func.json_array_length(
        func.coalesce(func.json_extract(Trial.result, "$.failedChecks"), "[]")
    )
    async with optimizer.db.session() as session:
        clean_pool = (
            await session.scalars(
                select(Trial)
                .where(
                    *mine,
                    Trial.state == TrialState.COMPLETE,
                    Trial.implausible.is_not(True),
                    Trial.penalty == 0,
                    score > FAILURE,
                )
                .order_by(score.desc(), Trial.number)
                .limit(60)
            )
        ).all()
        broad_pool = (
            await session.scalars(
                select(Trial)
                .where(
                    *mine,
                    Trial.state == TrialState.COMPLETE,
                    Trial.implausible.is_not(True),
                    score > FAILURE,
                )
                .order_by(score.desc(), Trial.number)
                .limit(60)
            )
        ).all()
        by_id: dict[int, Trial] = {}
        for row in [*clean_pool, *broad_pool]:
            by_id.setdefault(row.id, row)
        ranked = sorted(by_id.values(), key=_memory_rank_key, reverse=True)
        viable = [t for t in ranked if _memory_rank_key(t)[0] >= 1]
        traps = [t for t in ranked if _memory_rank_key(t)[0] == 0]
        done = viable[:18] + traps[:2]
        if len(done) < 20:
            used_ids = {t.id for t in done}
            done.extend([t for t in ranked if t.id not in used_ids][: 20 - len(done)])
        done = done[:20]

        waiting = (
            await session.scalars(
                select(Trial)
                .where(
                    *mine,
                    or_(
                        Trial.state.in_([TrialState.QUEUED, TrialState.RUNNING]),
                        Trial.message == PROPOSED,
                    ),
                )
                .order_by(Trial.number.desc())
                .limit(15)
            )
        ).all()[::-1]
        rejected_rows = (
            await session.scalars(
                select(Trial)
                .where(*mine, func.json_extract(Trial.params, "$.rejected") == 1)
                .order_by(Trial.number.desc())
                .limit(4)
            )
        ).all()[::-1]
        brain_err_rows = (
            await session.scalars(
                select(Trial)
                .where(
                    *mine,
                    Trial.state == TrialState.FAIL,
                    Trial.message.is_not(None),
                    ~Trial.message.contains("submission order"),
                    ~Trial.message.contains("experiencing some difficulties"),
                    ~Trial.message.contains("CANCELLED"),
                )
                .order_by(Trial.number.desc())
                .limit(4)
            )
        ).all()[::-1]
        recent_exprs = list(
            (
                await session.scalars(
                    select(Trial.expression)
                    .where(
                        *mine,
                        Trial.expression.is_not(None),
                        func.json_extract(Trial.params, "$.rejected").is_(None),
                    )
                    .order_by(Trial.number.desc())
                    .limit(250)
                )
            ).all()
        )
        study_passing_exprs = list(
            (
                await session.scalars(
                    select(Trial.expression)
                    .where(
                        Trial.study_id == study_id,
                        Trial.state == TrialState.COMPLETE,
                        Trial.implausible.is_not(True),
                        Trial.penalty == 0,
                        Trial.score > FAILURE,
                        fails_expr == 0,
                    )
                    .order_by(Trial.number.desc())
                    .limit(50)
                )
            ).all()
        )

    seen_err: set[str] = set()
    thrown: list[Any] = []
    for row in [*rejected_rows, *brain_err_rows]:
        key = (row.expression or "")[:120]
        if key not in seen_err:
            seen_err.add(key)
            thrown.append(row)

    # Summarize already-tried field/operator pairs and recent expressions to curb duplicates.
    field_uses: Counter[str] = Counter()
    field_ops: dict[str, list[str]] = {}
    shown_exprs = {t.expression for t in [*done, *waiting] if t.expression}
    recent_other: list[str] = []
    for expr in recent_exprs:
        if not expr:
            continue
        fset, ops = _expr_skeleton(expr)
        for f in fset:
            field_uses[f] += 1
            bucket = field_ops.setdefault(f, [])
            for op in ops:
                if op not in bucket and len(bucket) < 5:
                    bucket.append(op)
        if expr not in shown_exprs and expr not in recent_other and len(recent_other) < 10:
            recent_other.append(expr[:220])

    # Identify empirical multi-check trap fields vs clean passing fields.
    trap_counts: Counter[str] = Counter()
    pass_fields: set[str] = set()
    for t in ranked:
        if not t.expression:
            continue
        fset, _ = _expr_skeleton(t.expression)
        tier = _memory_rank_key(t)[0]
        if tier >= 3:
            pass_fields.update(fset)
        elif tier == 0:
            for f in fset:
                trap_counts[f] += 1
    for expr in study_passing_exprs:
        if expr:
            fset, _ = _expr_skeleton(expr)
            pass_fields.update(fset)

    catalog = getattr(getattr(optimizer, "alphas", None), "catalog", None)
    if catalog is not None and run is not None:
        try:
            qrows = await catalog.query(
                "SELECT expression FROM alpha WHERE region = ? AND delay = ? "
                "AND date_submitted IS NOT NULL AND expression IS NOT NULL "
                "ORDER BY date_created DESC LIMIT 40",
                [run.region, run.delay],
            )
            for qr in qrows:
                expr_val = qr.get("expression")
                if expr_val:
                    fset, _ = _expr_skeleton(str(expr_val))
                    pass_fields.update(fset)
        except Exception:  # noqa: BLE001 - optional orthogonality hint from vault
            pass

    trap_fields = [
        f for f, cnt in trap_counts.most_common(12) if cnt >= 2 and f not in pass_fields
    ]
    extra: list[str] = []
    if field_ops:
        top_pairs = [
            f"{f}: {', '.join(field_ops[f])}"
            for f, _ in field_uses.most_common(8)
            if field_ops.get(f)
        ]
        if top_pairs:
            extra.append("Patterns already tried (pick different fields/ops):\n" + "; ".join(top_pairs))
    if recent_other:
        extra.append("Also recently simulated (do NOT repeat):\n" + "\n".join(recent_other))
    if trap_fields:
        extra.append(
            "High-failure/sparse trap fields on this dataset (avoid relying on these alone):\n"
            + ", ".join(trap_fields[:10])
        )
    if ctx is not None:
        own_pass = sorted(pass_fields & set(ctx.own))
        if own_pass:
            extra.append(
                "Fields already in passing/submitted alphas (combine differently or pick other fields for Self Correlation < 0.7):\n"
                + ", ".join(own_pass[:12])
            )
        fresh_fields = [
            f.id
            for f in ctx.fields
            if f.id not in trap_fields and f.id not in pass_fields
        ]
        fresh_fields.sort(key=lambda fid: (field_uses.get(fid, 0), fid))
        if fresh_fields:
            extra.append("Under-explored fields to try next:\n" + ", ".join(fresh_fields[:12]))

    return memory_text(list(done), list(waiting), thrown[:6], extra_sections=extra)


def _format_done_line(t: Any) -> str:
    sharpe, fitness, turnover, failed, issues, _ = _trial_issues(t)
    expr = (t.expression or "")[:300]
    s = getattr(t, "settings", None) or {}
    if not getattr(t, "result", None):
        return f"{sharpe:.2f} | {expr}"
    warns = [w for w in issues if w not in failed]
    if not failed and not warns:
        tag = "PASS"
    elif _is_trap(sharpe, failed):
        tag = f"AVOID({','.join(failed[:2])})"
    elif failed:
        tag = f"FAIL({','.join(failed[:3])})"
    else:
        tag = f"WARN({','.join(warns[:3])})"
    cfg_parts = [str(s[k]) for k in ("universe", "neutralization") if s.get(k)]
    if s.get("decay") is not None:
        cfg_parts.append(f"d={s['decay']}")
    if s.get("maxTrade") == "ON":
        cfg_parts.append("maxTrade")
    cfg = " ".join(cfg_parts)
    s2y = _sharpe_2y((getattr(t, "result", None) or {}).get("checks") or [])
    y2_part = f" 2y={s2y:.2f}" if s2y is not None else ""
    metrics = f"sh={sharpe:.2f} fit={fitness:.2f} tvr={turnover:.2f}{y2_part}"
    return f"{tag} | {metrics}" + (f" | {cfg}" if cfg else "") + f" | {expr}"


def memory_text(
    done: list[Any],
    waiting: list[Any],
    thrown: list[Any],
    *,
    extra_sections: list[str] | None = None,
) -> str:
    parts = []
    if done:
        parts.append(
            "Simulated, best submission-ready first:\n"
            + "\n".join(_format_done_line(t) for t in done)
        )
    if waiting:
        parts.append(
            "Not simulated yet:\n" + "\n".join((t.expression or "")[:300] for t in waiting)
        )
    if thrown:
        parts.append(
            "Errors to avoid:\n"
            + "\n".join(f"{(t.expression or '')[:300]} | {(t.message or '')[:120]}" for t in thrown)
        )
    if extra_sections:
        parts.extend(extra_sections)
    return "\n".join(parts) or "None yet."


#: What a model cannot infer from the market line when the region is ALL. The warning about
#: cross-sectional comparison is BRAIN's own: one expression is translated into four
#: markets whose currencies, market caps and face values are not on one scale.
REGION_AGNOSTIC_BRIEF = """
This expression runs in USA, Europe, Asia and Global at once, and the alpha is submittable
where two or more of them hold up. Two fields combine only where their regions overlap, so
prefer fields carried by all four, and stay inside one dataset. Comparing raw values across
stocks is unsafe here — currencies, market caps and face values differ by region — so
normalise by scale, or compare a stock against its own history with time-series operators.
""".rstrip()

MULTI_COUNTRY_BRIEF = """
This market spans several countries. Avoid narrow single-country fraction fields and raw
vec_stddev() of sparse regional ratios (they cause concentrated-weight and sub-universe failures).
Prefer cross-market signals normalized with rank() or group_rank(..., country/industry).
""".rstrip()


def user_prompt(
    ctx: Context,
    operators: list[dict[str, Any]],
    run: PowerPoolParams,
    memory: str,
    offset: int,
    budget: int,
) -> tuple[str, int]:
    """The user turn, and how many field lines it shows.

    Laid out for the providers' prompt caches, which reuse the longest start a recent request
    shared: what every call of the task repeats comes first, then the dataset and its slice of
    fields, and what changes on every call last.
    """
    market_note = (
        REGION_AGNOSTIC_BRIEF
        if run.region == REGION_AGNOSTIC_REGION
        else (MULTI_COUNTRY_BRIEF if run.region in MULTI_COUNTRY_REGIONS else "")
    )
    head = "\n\n".join(
        [
            f"MARKET\n{run.region} · Delay {run.delay} · Universes {', '.join(run.universes)}"
            + market_note,
            "OPERATORS\n" + operators_text(operators),
            *(
                [
                    "OPERATORS NOT USED THIS QUARTER · use them where they fit the idea; a sound "
                    "Alpha comes first\n" + ", ".join(run.favour_operators)
                ]
                if run.favour_operators
                else []
            ),
            (
                "PRICE AND VOLUME FIELDS · count as data fields\n"
                + "\n".join(_line(f) for f in ctx.basics)
                if ctx.basics
                else "PRICE AND VOLUME FIELDS\nNone (ATOM Single-Dataset mode: use only fields of this dataset)."
            ),
            "GROUPING_FIELDS FIELDS · not counted\n" + ", ".join(ctx.groups),
            f"DATASET\n{ctx.id} · {ctx.name} · {ctx.category}\n{ctx.description}",
        ]
    )
    tail = "\n\n".join(
        [
            f"YOUR EARLIER ALPHAS ON {ctx.id}\n{memory}",
            *(
                [
                    "HYPOTHESIS TO TEST\n" + run.hypothesis,
                    f"Write {PER_CALL} new ATOM Single-Dataset Alphas that use {ctx.id} to test this "
                    "hypothesis: each one a different way of measuring it with these fields, "
                    "or of trading on it. Where the dataset cannot express it, stay as close to "
                    "it as the fields allow.",
                ]
                if run.hypothesis
                else [f"Write {PER_CALL} new ATOM Single-Dataset Alphas that use {ctx.id}."]
            ),
        ]
    )
    room = budget * 4 - len(POWER_POOL_LAB) - len(head) - len(tail) - 200
    total = len(ctx.fields)
    start = offset % total if total else 0
    ordered = ctx.fields[start:] + ctx.fields[:start]
    lines: list[str] = []
    for f in ordered[:FIELDS_PER_CALL]:
        line = _line(f)
        if room - len(line) < 0:
            break
        room -= len(line) + 1
        lines.append(line)
    title = (
        f"FIELDS OF {ctx.id} · {start + 1}-{start + len(lines)} of {total:,}, most complete first"
    )
    return f"{head}\n\n{title}\n" + "\n".join(lines) + f"\n\n{tail}", len(lines)


def next_offset(offset: int, shown: int, total: int) -> int:
    """Where the next call's fields start: after this call's, or back at the first once the
    whole dataset has been shown. Every pass then splits it at the same places, so a slice
    that comes round again can still be in the provider's cache."""
    end = (offset % total if total else 0) + shown
    return end if end < total else 0


# --- the running task ----------------------------------------------------------


def _settings_sig(settings: dict[str, Any]) -> tuple[Any, ...]:
    return (
        settings.get("universe"),
        settings.get("neutralization"),
        int(settings.get("decay") or 0),
        settings.get("maxTrade") or "OFF",
    )


def _profile_from_rows(rows: list[Any], run: PowerPoolParams) -> dict[str, dict[Any, float]]:
    profile: dict[str, dict[Any, float]] = {
        "universe": {u: 0.25 for u in run.universes},
        "neutralization": {n: 0.25 for n in run.neutralizations},
        "decay": {d: 0.25 for d in search.DECAYS},
        "maxTrade": {"OFF": 0.78, "ON": 0.22},
    }
    for settings, result, score in rows:
        res = result or {}
        stats = res.get("stats") or {}
        failed = [str(x) for x in (res.get("failedChecks") or [])]
        sharpe = float(stats["sharpe"] if stats.get("sharpe") is not None else (score or 0.0))
        if _is_trap(sharpe, failed):
            continue
        if not failed:
            reward = 5.0
        elif len(failed) <= 2 and sharpe >= 0.9:
            reward = 2.0
        elif sharpe >= 0.8:
            reward = 0.5
        else:
            reward = 0.05
        st = settings or {}
        for key, bucket in (
            ("universe", "universe"),
            ("neutralization", "neutralization"),
            ("decay", "decay"),
        ):
            val = st.get(key)
            if val in profile[bucket]:
                profile[bucket][val] += reward
        mt = "ON" if st.get("maxTrade") == "ON" else "OFF"
        profile["maxTrade"][mt] += reward * 0.4
    return profile


async def _profile_in_session(
    session: Any, study_id: int, run: PowerPoolParams
) -> dict[str, dict[Any, float]]:
    clean = (
        await session.execute(
            select(Trial.id, Trial.settings, Trial.result, Trial.score)
            .where(
                Trial.study_id == study_id,
                Trial.state == TrialState.COMPLETE,
                Trial.implausible.is_not(True),
                Trial.penalty == 0,
                Trial.score > FAILURE,
            )
            .order_by(Trial.score.desc())
            .limit(100)
        )
    ).all()
    broad = (
        await session.execute(
            select(Trial.id, Trial.settings, Trial.result, Trial.score)
            .where(
                Trial.study_id == study_id,
                Trial.state == TrialState.COMPLETE,
                Trial.implausible.is_not(True),
                Trial.score > FAILURE,
            )
            .order_by(Trial.score.desc())
            .limit(100)
        )
    ).all()
    dedup = {tid: (st, res, sc) for tid, st, res, sc in [*clean, *broad]}
    return _profile_from_rows(list(dedup.values()), run)


def _polish_variants(
    src_settings: dict[str, Any],
    failed: list[str],
    run: PowerPoolParams,
    held_univs: list[str],
    ranked_neuts: list[str],
) -> list[dict[str, Any]]:
    base = {k: v for k, v in (src_settings or {}).items() if k != "simulationMode"}
    cur_u = base.get("universe")
    cur_n = base.get("neutralization")
    cur_d = int(base.get("decay") or 0)
    cur_mt = base.get("maxTrade") or "OFF"
    cands: list[dict[str, Any]] = []

    if (
        "LOW_INVESTABILITY_CONSTRAINED_SHARPE" in failed
        and run.region in MAX_TRADE_REGIONS
        and cur_mt != "ON"
    ):
        cands.append({**base, "maxTrade": "ON", "maxPosition": "OFF"})
        if "LOW_ASI_JPN_SHARPE" in failed:
            for alt_n in ranked_neuts:
                if alt_n != cur_n:
                    cands.append(
                        {**base, "neutralization": alt_n, "maxTrade": "ON", "maxPosition": "OFF"}
                    )
                    break

    if "HIGH_TURNOVER" in failed or "LOW_FITNESS" in failed:
        higher = sorted({d for d in (*search.DECAYS, 8, 12, 15, 20) if d > cur_d})
        for d in higher[:3]:
            cands.append({**base, "decay": d})

    if "LOW_TURNOVER" in failed and cur_d > 0:
        cands.append({**base, "decay": 0})
        if cur_d > 3 and 3 in search.DECAYS:
            cands.append({**base, "decay": 3})

    if any(
        chk in failed
        for chk in (
            "LOW_ASI_JPN_SHARPE",
            "LOW_SUB_UNIVERSE_SHARPE",
            "LOW_ROBUST_UNIVERSE_SHARPE.WITH_RATIO",
            "LOW_ROBUST_UNIVERSE_RETURNS",
            "CONCENTRATED_WEIGHT",
            "LOW_SHARPE",
            "LOW_2Y_SHARPE",
            "LOW_FITNESS",
        )
    ):
        alt_neuts = [n for n in ranked_neuts if n != cur_n]
        for n in alt_neuts[:4]:
            cands.append({**base, "neutralization": n})
        added_u = 0
        for u in held_univs:
            if u != cur_u:
                cands.append({**base, "universe": u})
                added_u += 1
                if added_u >= 3:
                    break

    return cands


def _field_sig(expr: str) -> frozenset[str]:
    """Non-grouping fields referenced by ``expr``."""
    try:
        return frozenset(data_fields(parse(expr), grouping=True)) - set(GROUPING_FIELDS)
    except ParseError:
        return frozenset()


def _wrap_signal_expr(
    expr: str, mode: str, table: dict[str, Any]
) -> str | None:
    """Wrap the terminal signal expression cleanly if within operator budget."""
    try:
        tree = parse(expr)
    except ParseError:
        return None
    if tree.kind == "seq":
        prefix = tree.args[:-1]
        last = tree.args[-1]
    else:
        prefix = ()
        last = tree
    if last.kind == "assign":
        return None
    inner = render(last)
    if mode in ("group_rank_country", "group_neutralize_country"):
        op_name = "group_rank" if mode == "group_rank_country" else "group_neutralize"
        if op_name not in table:
            return None
        if (
            last.kind == "call"
            and last.value in ("group_rank", "group_neutralize", "group_zscore")
            and len(last.args) >= 2
            and render(last.args[1]) == "country"
        ) or (last.kind == "call" and last.value == op_name):
            return None
        wrapped = f"{op_name}({inner}, country)"
    elif mode == "group_rank_industry":
        if "group_rank" not in table:
            return None
        if last.kind == "call" and last.value == "group_rank":
            return None
        wrapped = f"group_rank({inner}, industry)"
    elif mode == "group_rank_subindustry":
        if "group_rank" not in table:
            return None
        if last.kind == "call" and last.value == "group_rank":
            return None
        wrapped = f"group_rank({inner}, subindustry)"
    elif mode == "rank_only":
        if "rank" not in table or (last.kind == "call" and last.value == "rank"):
            return None
        wrapped = f"rank({inner})"
    elif mode == "winsorize":
        if "winsorize" not in table or (last.kind == "call" and last.value == "winsorize"):
            return None
        wrapped = f"winsorize({inner}, std=3)"
    elif mode == "rank_winsorize":
        if "rank" not in table or "winsorize" not in table:
            return None
        if last.kind == "call" and last.value == "winsorize":
            wrapped = f"rank({inner})"
        elif last.kind == "call" and last.value == "rank":
            return None
        else:
            wrapped = f"rank(winsorize({inner}, std=3))"
    elif mode == "ts_decay_5":
        if "ts_decay_linear" not in table or (last.kind == "call" and last.value == "ts_decay_linear"):
            return None
        wrapped = f"ts_decay_linear({inner}, 5)"
    elif mode == "ts_decay_10":
        if "ts_decay_linear" not in table or (last.kind == "call" and last.value == "ts_decay_linear"):
            return None
        wrapped = f"ts_decay_linear({inner}, 10)"
    elif mode == "ts_mean_5":
        if "ts_mean" not in table or (last.kind == "call" and last.value == "ts_mean"):
            return None
        wrapped = f"ts_mean({inner}, 5)"
    else:
        return None

    candidate = "; ".join([*(render(s) for s in prefix), wrapped]) if prefix else wrapped
    try:
        cand_tree = parse(candidate)
    except ParseError:
        return None
    names = set(data_fields(cand_tree, grouping=True))
    if validate(cand_tree, table, names | {"country", "industry", "subindustry"}):
        return None
    try:
        if _check_node_types(cand_tree, None, set(), set()):
            return None
    except Rejected:
        return None
    return render(explicit(cand_tree, table))


def _structural_variants(
    expr: str,
    src_settings: dict[str, Any],
    failed: list[str],
    run: PowerPoolParams,
    table: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    """Generate targeted AST fixes for geographic, sub-universe, concentration, fitness, and 2Y misses."""
    if not table:
        return []
    base = {k: v for k, v in (src_settings or {}).items() if k != "simulationMode"}
    modes: list[str] = []
    if run.region in MULTI_COUNTRY_REGIONS and any(
        chk in failed
        for chk in (
            "LOW_ASI_JPN_SHARPE",
            "LOW_SUB_UNIVERSE_SHARPE",
            "LOW_ROBUST_UNIVERSE_SHARPE.WITH_RATIO",
            "LOW_ROBUST_UNIVERSE_RETURNS",
        )
    ):
        modes.extend(["group_rank_country", "group_neutralize_country"])
    if "LOW_SUB_UNIVERSE_SHARPE" in failed:
        modes.extend(["rank_winsorize", "group_rank_subindustry", "group_rank_industry", "ts_decay_5"])
    if "CONCENTRATED_WEIGHT" in failed:
        modes.extend(["rank_winsorize", "winsorize", "rank_only"])
    if "HIGH_TURNOVER" in failed or "LOW_FITNESS" in failed:
        modes.extend(["ts_decay_10", "ts_decay_5", "ts_mean_5", "rank_winsorize"])
    if "LOW_2Y_SHARPE" in failed or "LOW_SHARPE" in failed:
        modes.extend(["ts_decay_5", "rank_winsorize", "group_rank_industry"])

    out: list[tuple[str, dict[str, Any]]] = []
    seen_expr: set[str] = set()
    for mode in modes:
        cand = _wrap_signal_expr(expr, mode, table)
        if cand and cand != expr and cand not in seen_expr:
            seen_expr.add(cand)
            out.append((cand, base))
    return out


async def _enqueue_polish(optimizer: Optimizer, row: Study) -> int:
    """Queue targeted settings & structural retries for strong near-miss Alphas (runs under optimizer lock)."""
    async with optimizer.db.session() as session:
        candidates = list(
            (
                await session.scalars(
                    select(Trial)
                    .where(
                        Trial.study_id == row.id,
                        Trial.state == TrialState.COMPLETE,
                        Trial.alpha_id.is_not(None),
                        Trial.implausible.is_not(True),
                        Trial.full_of.is_(None),
                        Trial.score >= 0.0,
                        func.json_extract(Trial.params, "$.polishOf").is_(None),
                        func.json_extract(Trial.params, "$.polishDone").is_(None),
                    )
                    .order_by(Trial.score.desc(), Trial.number)
                    .limit(8)
                )
            ).all()
        )
        if not candidates:
            return 0

        for cand in candidates:
            cand.params = {**(cand.params or {}), "polishDone": True}

        polish_budget = min(400, max(30, row.max_trials // 4))
        existing_polish_exprs = list(
            (
                await session.scalars(
                    select(Trial.expression).where(
                        Trial.study_id == row.id,
                        func.json_extract(Trial.params, "$.polishOf").is_not(None),
                    )
                )
            ).all()
        )
        polish_count = len(existing_polish_exprs)
        if polish_count >= polish_budget:
            await session.commit()
            return 0

        qualifying: list[tuple[Trial, list[str], float]] = []
        for c in candidates:
            sharpe, fitness, _, failed, issues, _ = _trial_issues(c)
            if (
                c.expression
                and 1 <= len(issues) <= 4
                and not _is_trap(sharpe, failed)
                and sharpe >= 1.0
                and fitness >= 0.35
            ):
                qualifying.append((c, issues, sharpe))
        if not qualifying:
            await session.commit()
            return 0

        run = params_of(row, PowerPoolParams)
        profile = await _profile_in_session(session, row.id, run)
        pref_rank = {n: i for i, n in enumerate(_PREFERRED_NEUT_ORDER)}
        ranked_neuts = sorted(
            run.neutralizations,
            key=lambda n: (-round(profile["neutralization"].get(n, 0.25), 3), pref_rank.get(n, 99)),
        )
        ranked_univs = sorted(
            run.universes,
            key=lambda u: (-profile["universe"].get(u, 0.25), run.universes.index(u)),
        )

        meta = getattr(optimizer, "metadata", None)
        operators = (await meta.cached_operators() or []) if meta is not None else []
        table = operator_table(operators) if operators else {}

        sig_counts: Counter[frozenset[str]] = Counter(
            fs for e in existing_polish_exprs if e and (fs := _field_sig(e))
        )

        exprs = list(dict.fromkeys(c.expression for c, _, _ in qualifying if c.expression))
        all_cand_exprs = set(exprs)
        struct_cache: dict[int, list[tuple[str, dict[str, Any]]]] = {}
        for src, failed, _ in qualifying:
            if src.expression:
                sv = _structural_variants(src.expression, src.settings or {}, failed, run, table)
                struct_cache[src.id] = sv
                all_cand_exprs.update(ce for ce, _ in sv)

        existing_rows = (
            await session.execute(
                select(Trial.expression, Trial.settings, Trial.params).where(
                    Trial.study_id == row.id,
                    Trial.expression.in_(list(all_cand_exprs)),
                )
            )
        ).all()
        already_polished = {
            e for e, _, p in existing_rows if (p or {}).get("polishOf") is not None
        }
        seen_pairs = {(e, _settings_sig(st or {})) for e, st, _ in existing_rows}

        fields_by_expr: dict[str, set[str]] = {}
        all_fields: set[str] = set()
        for expr in exprs:
            try:
                used = set(data_fields(parse(expr), grouping=True))
            except ParseError:
                used = set()
            fields_by_expr[expr] = used
            all_fields.update(used)

        held_map: dict[str, set[str]] = {}
        catalog = getattr(getattr(optimizer, "alphas", None), "catalog", None)
        if catalog is not None and len(run.universes) > 1 and all_fields:
            u_marks = ", ".join("?" for _ in run.universes)
            f_list = sorted(all_fields)
            f_marks = ", ".join("?" for _ in f_list)
            qrows = await catalog.query(
                f"SELECT field_id, universe FROM data_field "
                f"WHERE instrument_type = 'EQUITY' AND region = ? AND delay = ? "
                f"AND universe IN ({u_marks}) AND field_id IN ({f_marks})",  # noqa: S608
                [run.region, run.delay, *run.universes, *f_list],
            )
            for r in qrows:
                held_map.setdefault(str(r["field_id"]), set()).add(str(r["universe"]))

        last_num = await session.scalar(
            select(func.max(Trial.number)).where(Trial.study_id == row.id)
        )
        next_num = int(last_num or 0) + 1
        added = 0
        for src, failed, sharpe in qualifying:
            if polish_count + added >= polish_budget:
                break
            expr = src.expression
            if not expr or expr in already_polished:
                continue
            fsig = _field_sig(expr)
            max_per_sig = 4 if (len(failed) <= 1 and sharpe >= 1.25) else 3
            if fsig and sig_counts[fsig] >= max_per_sig:
                continue
            already_polished.add(expr)
            src_u = str((src.settings or {}).get("universe") or run.universes[0])
            used_fields = fields_by_expr.get(expr, set())
            if held_map and used_fields:
                held_univs = [
                    u
                    for u in ranked_univs
                    if all(u in held_map.get(f, ()) for f in used_fields if f in held_map)
                ] or [src_u]
            else:
                held_univs = [src_u]

            setting_pairs = [
                (expr, s)
                for s in _polish_variants(src.settings or {}, failed, run, held_univs, ranked_neuts)
            ]
            struct_pairs = struct_cache.get(src.id, [])
            # Blend up to 3 settings retries + up to 2 structural transforms (max 5 total).
            blended = setting_pairs[:3] + struct_pairs[:2] + setting_pairs[3:]

            ds = (src.params or {}).get("dataset")
            src_count = 0
            for cand_expr, cand_settings in blended:
                if src_count >= 6 or polish_count + added >= polish_budget:
                    break
                sig = (cand_expr, _settings_sig(cand_settings))
                if sig in seen_pairs:
                    continue
                seen_pairs.add(sig)
                session.add(
                    Trial(
                        study_id=row.id,
                        number=next_num,
                        params={
                            **({"dataset": ds} if ds else {}),
                            "polishOf": src.number,
                        },
                        distributions={},
                        expression=cand_expr,
                        settings=cand_settings,
                        state=TrialState.PRUNED,
                        message=PROPOSED,
                    )
                )
                next_num += 1
                src_count += 1
                added += 1
            if src_count and fsig:
                sig_counts[fsig] += 1

        await session.commit()
        if added:
            log.info("power_pool.polish_queued", study_id=row.id, count=added)
        return added


async def _pick_dataset(
    optimizer: Optimizer,
    study_id: int,
    run: PowerPoolParams,
    by: dict[str, Any],
    *,
    exclude: Collection[str] = (),
) -> str:
    ids = [d for d in run.dataset_ids if d not in exclude] or list(run.dataset_ids)
    if len(ids) <= 1:
        return ids[0]
    unexplored = [d for d in ids if int(by.get(d, {}).get("calls") or 0) < 2]
    if unexplored:
        return min(unexplored, key=lambda d: (int(by.get(d, {}).get("calls") or 0), ids.index(d)))

    ds_expr = func.json_extract(Trial.params, "$.dataset")
    fails_expr = func.json_array_length(
        func.coalesce(func.json_extract(Trial.result, "$.failedChecks"), "[]")
    )
    async with optimizer.db.session() as session:
        rows = (
            await session.execute(
                select(
                    ds_expr,
                    func.count().filter(
                        Trial.state == TrialState.COMPLETE,
                        Trial.implausible.is_not(True),
                        Trial.score > FAILURE,
                    ),
                    func.count().filter(Trial.state == TrialState.FAIL),
                    func.count().filter(
                        Trial.state == TrialState.COMPLETE,
                        Trial.implausible.is_not(True),
                        Trial.score > 0.0,
                        fails_expr <= 2,
                    ),
                    func.count().filter(
                        Trial.state == TrialState.COMPLETE,
                        Trial.implausible.is_not(True),
                        fails_expr == 0,
                    ),
                )
                .where(
                    Trial.study_id == study_id,
                    Trial.state.in_([TrialState.COMPLETE, TrialState.FAIL]),
                    ds_expr.in_(ids),
                )
                .group_by(ds_expr)
            )
        ).all()

    stats = {str(d): (int(c or 0), int(f or 0), int(g or 0), int(s or 0)) for d, c, f, g, s in rows}
    total_calls = sum(int(by.get(d, {}).get("calls") or 0) for d in ids)

    def ucb(d: str) -> tuple[float, int]:
        calls = int(by.get(d, {}).get("calls") or 0)
        comp, fail, good, sub = stats.get(d, (0, 0, 0, 0))
        reliability = (comp + 2.0) / (comp + fail + 2.0)
        yield_rate = (good + 3.0 * sub + 1.0) / (comp + 5.0)
        explore = 0.35 * math.sqrt(math.log(total_calls + 2.0) / (calls + 1.0))
        return (reliability * (yield_rate + explore), -ids.index(d))

    return max(ids, key=ucb)


_SANITARY_TOKENS = ("kth_element", "bucket", "group_cartesian_product", "densify", "vec_")


async def _sanitize_parked(
    optimizer: Optimizer, session: Any, ready: list[Trial]
) -> list[Trial]:
    """Repair or prune legacy parked Alphas before they can poison a batch."""
    if not any(
        tok in (t.expression or "") for t in ready for tok in _SANITARY_TOKENS
    ):
        return ready
    meta = getattr(optimizer, "metadata", None)
    operators = (await meta.cached_operators() or []) if meta is not None else []
    table = operator_table(operators) if operators else {}
    clean: list[Trial] = []
    dirty = False
    for t in ready:
        expr = t.expression or ""
        if not any(tok in expr for tok in _SANITARY_TOKENS):
            clean.append(t)
            continue
        try:
            tree = parse(expr)
            if _check_node_types(tree, None, set(), set()):
                raise Rejected(
                    "Expression ends with a group value (wrap it in group_rank, group_zscore, group_neutralize, or group_mean)."
                )
            if table:
                canon = render(explicit(tree, table))
                if canon != expr:
                    t.expression = canon
                    dirty = True
            clean.append(t)
        except (ParseError, Rejected) as exc:
            t.params = {**(t.params or {}), "rejected": True}
            t.message = str(exc)[:500]
            t.finished_at = utcnow()
            dirty = True
    if dirty:
        await session.commit()
    return clean


def _brain_blocked(optimizer: Optimizer) -> bool:
    """True while BRAIN cannot accept simulations (unverified session, signed out, or daily limit)."""
    engine = getattr(optimizer, "engine", None)
    if engine is None:
        return False
    conn = getattr(getattr(getattr(engine, "endpoints", None), "client", None), "connection", None)
    return bool(
        getattr(engine, "_daily_limit_hit", False)
        or getattr(engine, "_session_lost", False)
        or (conn is not None and not conn.open)
    )


async def refill(optimizer: Optimizer, row: Study, want: int, waiting: bool) -> int:
    await _enqueue_polish(optimizer, row)
    # What repeats a setting BRAIN refused in its market is failed, never sent.
    await scheduler.close_refused(optimizer, row.id, PROPOSED)
    async with optimizer.db.session() as session:
        committed = (
            await session.scalar(
                select(func.count()).where(Trial.study_id == row.id, scheduler.spending())
            )
        ) or 0
        # Only the written Alphas still waiting to be sent, not the whole task.
        ready = list(
            (
                await session.scalars(
                    select(Trial)
                    .where(
                        Trial.study_id == row.id,
                        Trial.state == TrialState.PRUNED,
                        Trial.message == PROPOSED,
                    )
                    .order_by(Trial.number)
                )
            ).all()
        )
        ready = await _sanitize_parked(optimizer, session, ready)
        batch = ready[:want] if want > 0 else []
        sent = await scheduler.send_parked(optimizer, row, batch) if batch else 0
    left = len(ready) - sent
    remaining = max(0, row.max_trials - int(committed))
    target_buffer = min(row.batch_size + PER_CALL, remaining)
    run = params_of(row, PowerPoolParams)
    llm = run.llm
    by = dict(llm.get("byDataset") or {})
    calls = int(llm.get("calls") or 0)
    cap = max(3, 2 * -(-row.max_trials // PER_CALL))
    stop = (
        "the last 3 LLM calls wrote no new valid Alpha"
        if int(llm.get("empty") or 0) >= 3
        else (f"it reached {cap} LLM calls" if calls >= cap else None)
    )
    active = _active_calls(row.id)
    busy = bool(active)
    if (
        not stop
        and not _brain_blocked(optimizer)
        and left < target_buffer
        and time.monotonic() >= _retry.get(row.id, 0.0)
    ):
        deficit = target_buffer - left
        needed_calls = -(-deficit // PER_CALL)
        calls_left = max(0, cap - calls)
        dataset_count = len(run.dataset_ids)
        batch_slots = max(1, -(-row.batch_size // PER_CALL))
        if int(llm.get("empty") or 0) > 0 or left >= min(row.batch_size, remaining):
            max_parallel = 1
        elif dataset_count > 1:
            max_parallel = min(MAX_PARALLEL_CALLS, dataset_count, batch_slots)
        elif run.cores >= 4:
            max_parallel = 2
        else:
            max_parallel = 1

        reg = getattr(getattr(optimizer, "llm", None), "registry", None)
        model_info = reg.get(run.model) if reg is not None else None
        if model_info is not None and model_info.rpm > 0 and run.only_model:
            max_parallel = min(max_parallel, max(1, model_info.rpm // 2 if model_info.rpm >= 4 else 1))

        desired = min(max_parallel, calls_left, needed_calls)
        to_spawn = max(0, desired - len(active))
        in_flight_datasets = list(active.values())
        for _ in range(to_spawn):
            dataset = (
                await _pick_dataset(optimizer, row.id, run, by, exclude=in_flight_datasets)
                if dataset_count
                else ""
            )
            if not dataset:
                break
            same_ds = sum(1 for d in in_flight_datasets if d == dataset)
            task = spawn(
                _write(optimizer, row.id, dataset=dataset, offset_shift=same_ds * FIELDS_PER_CALL),
                name=f"power-pool-{row.id}",
            )
            _track_call(row.id, task, dataset)
            in_flight_datasets.append(dataset)
    elif stop and not busy and not (waiting or sent or left):
        await scheduler.finish(optimizer, row.id, StudyStatus.COMPLETE, f"Stopped: {stop}.")
    return sent


async def _pause(optimizer: Optimizer, study_id: int, message: str) -> None:
    async with optimizer.lock(study_id):
        row = await optimizer.get(study_id)
        if row is None:
            return
        await scheduler.finish(optimizer, study_id, StudyStatus.PAUSED, message)
        await optimizer.engine.drop_queued(row.task)
        await scheduler.prune_unsent(optimizer, study_id)


async def _write(
    optimizer: Optimizer,
    study_id: int,
    *,
    dataset: str | None = None,
    offset_shift: int = 0,
) -> None:
    try:
        if _brain_blocked(optimizer):
            return None
        row = await optimizer.get(study_id)
        if row is None or row.status != StudyStatus.RUNNING:
            return None
        run = params_of(row, PowerPoolParams)
        llm = dict(run.llm)
        by = dict(llm.get("byDataset") or {})
        if dataset is None:
            dataset = await _pick_dataset(optimizer, study_id, run, by)
        async with optimizer.db.session() as session:
            profile = await _profile_in_session(session, study_id, run)
        # The task's model first; with it out of budget or its provider down, the next one a
        # Key can run, most requests left first, so the run never sits waiting for a reset.
        refs = [run.model]
        if not run.only_model:
            refs += [str(m["ref"]) for m in await optimizer.llm.runnable()]
        models = [m for ref in dict.fromkeys(refs) if (m := optimizer.llm.registry.get(ref))]
        operators = await optimizer.metadata.cached_operators() or []
        ctx = await context_for(
            optimizer.alphas.catalog,
            run.region,
            run.delay,
            run.universes,
            dataset,
            FieldFilter.model_validate(run.field_filter) if run.field_filter else None,
        )
        if not models:
            return await _pause(
                optimizer,
                study_id,
                f"{run.model} is no longer set up. Set it up again under LLM Integration › "
                "Models, then resume.",
            )
        if not operators:
            return await _pause(
                optimizer,
                study_id,
                "Your BRAIN operators could not be read. Sign in again, then resume.",
            )
        if ctx is None:
            return await _pause(
                optimizer,
                study_id,
                f"{dataset} is not in the downloaded catalog. Sync it, then resume.",
            )

        memory = await memory_of(optimizer, study_id, dataset, ctx=ctx, run=run)
        base_offset = int(by.get(dataset, {}).get("offset", 0))
        n_fields = len(ctx.fields)
        offset = (
            (base_offset + offset_shift) % n_fields
            if offset_shift and n_fields > FIELDS_PER_CALL
            else base_offset
        )
        items: list[dict[str, Any]] = []
        answered = False
        failed_error = False
        failing: str | None = None
        spent: list[BudgetExhaustedError] = []
        down: LLMUnavailable | None = None
        entry: dict[str, Any] = {}
        model = models[0]
        shown = 0
        for model in models:
            user, shown = user_prompt(ctx, operators, run, memory, offset, model.prompt_tokens)
            entry = {
                "at": utcnow().isoformat(),
                "dataset": dataset,
                "model": model.id,
                "fields": shown,
            }
            try:
                answer = await optimizer.llm.generate(
                    system=POWER_POOL_LAB,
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
                _retry[study_id] = max(_retry.get(study_id, 0.0), time.monotonic() + 60.0)
                entry["error"] = str(exc)[:300]
                failed_error = True
                break
            answered = True
            items = parse_alphas(answer.text)[:40]
            entry["tokens"] = answer.total_tokens
            if not items:
                entry["error"] = "The answer was not the JSON asked for: " + answer.text[:200]
            break
        else:
            if down is None:
                # Every model is out of budget: wait for the soonest to come back.
                delay = max(5.0, min(e.retry_after for e in spent))
                _retry[study_id] = max(_retry.get(study_id, 0.0), time.monotonic() + delay)
                if any(e.daily for e in spent):
                    reason = (
                        str(spent[0])
                        if len(spent) == 1
                        else f"all {len(spent)} models a Key can run have used their daily "
                        "allowance. The task carries on when the first one resets."
                    )
                    await _note(optimizer, study_id, f"Waiting for LLM budget: {reason}")
                return None
            # A busy provider passes: tried again in a minute, never counted toward a pause.
            _retry[study_id] = max(_retry.get(study_id, 0.0), time.monotonic() + 60.0)
            entry["error"] = str(down)[:300]

        table = operator_table(operators)
        rng = random.Random()
        async with optimizer.lock(study_id), optimizer.db.session() as session:
            stored = await session.get(Study, study_id)
            if stored is None:
                return None
            # The two columns alone: whole rows carry each trial's JSON, and a long task has
            # thousands of them.
            seen = set(
                (
                    await session.scalars(
                        select(Trial.expression).where(Trial.study_id == study_id)
                    )
                ).all()
            )
            last = await session.scalar(
                select(func.max(Trial.number)).where(Trial.study_id == study_id)
            )
            number = -1 if last is None else last
            valid = rejected = 0
            for item in items:
                text = str(item.get("expression") or "").strip()
                number += 1
                try:
                    expression, used = check(text, ctx, table)
                    if expression in seen:
                        raise Rejected("Already written in this task.")
                    settings = draw(rng, used, ctx, run, profile)
                    seen.add(expression)
                    valid += 1
                    session.add(
                        Trial(
                            study_id=study_id,
                            number=number,
                            params={"dataset": dataset, "model": model.id},
                            distributions={},
                            expression=expression,
                            settings=settings,
                            state=TrialState.PRUNED,
                            message=PROPOSED,
                        )
                    )
                except Rejected as exc:
                    rejected += 1
                    session.add(
                        Trial(
                            study_id=study_id,
                            number=number,
                            params={"dataset": dataset, "model": model.id, "rejected": True},
                            distributions={},
                            expression=text[:2000],
                            settings={},
                            state=TrialState.PRUNED,
                            message=str(exc)[:500],
                            finished_at=utcnow(),
                        )
                    )
            params = params_of(stored, PowerPoolParams)
            llm = dict(params.llm)
            if items:
                llm["failed"] = 0
            elif failed_error:
                llm["failed"] = int(llm.get("failed") or 0) + 1
                if llm["failed"] >= 3:
                    # Saved as none, so a resumed task counts its failures afresh.
                    llm["failed"] = 0
                    failing = f"The LLM failed 3 times in a row: {entry['error']}"
            # A call that failed showed the model nothing: the same fields go out again next
            # time, and it counts toward neither the call nor the empty-answer stops.
            if answered:
                llm["calls"] = int(llm.get("calls") or 0) + 1
                llm["empty"] = 0 if valid else int(llm.get("empty") or 0) + 1
                by = dict(llm.get("byDataset") or {})
                mine = dict(by.get(dataset) or {})
                mine["calls"] = int(mine.get("calls") or 0) + 1
                mine["offset"] = next_offset(int(mine.get("offset", 0)), shown, len(ctx.fields))
                by[dataset] = mine
                llm["byDataset"] = by
                tally = dict(llm.get("byModel") or {})
                tally[model.id] = int(tally.get(model.id) or 0) + 1
                llm["byModel"] = tally
            entry |= {"valid": valid, "rejected": rejected}
            params.llm = llm
            params.calls = [*params.calls, entry][-100:]
            stored.sampler_params = params.dump()
            if valid and stored.message and stored.message.startswith("Waiting for LLM budget"):
                stored.message = None
        await optimizer.notify()
        if failing:
            await _pause(optimizer, study_id, failing)
    except Exception:
        log.exception("power_pool.write_failed", study_id=study_id)
        _retry[study_id] = max(_retry.get(study_id, 0.0), time.monotonic() + 60.0)


async def _note(optimizer: Optimizer, study_id: int, message: str) -> None:
    async with optimizer.db.session() as session:
        stored = await session.get(Study, study_id)
        if stored is not None:
            stored.message = message
    await optimizer.notify()


note = _note
pause = _pause


def parse_alphas(text: str) -> list[dict[str, Any]]:
    """Pull the candidate list out of a response.

    A batch that cannot be parsed is a whole request wasted, so a fenced block is tried next
    and an empty list is returned rather than raising.
    """
    for candidate in (text, *(m.group(1) for m in FENCE.finditer(text))):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError, TypeError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("alphas"), list):
            return [a for a in payload["alphas"] if isinstance(a, dict) and a.get("expression")]
        if isinstance(payload, list):
            return [a for a in payload if isinstance(a, dict) and a.get("expression")]
    return []


if __name__ == "__main__":
    import re
    import sys

    def made(i: int) -> Field:
        return Field(f"f{i:03}", "MATRIX", 1 - i / 1000, f"field {i}", None)

    def dataset(name: str, size: int) -> Context:
        own = tuple(made(i) for i in range(size))
        return Context(
            id=name,
            name=name.title(),
            category="Fundamental › Ratios",
            description="What it holds.",
            fields=own,
            basics=(Field("close", "MATRIX", 1.0, "Close price", None),),
            groups=("industry", "sector"),
            types={f.id: f.type for f in own},
            own=frozenset(f.id for f in own),
            names=frozenset(f.id for f in own) | {"close", "industry", "sector"},
            held={},
        )

    operators = [
        {"name": "rank", "definition": "rank(x)", "category": "Cross Sectional"},
        {"name": "ts_delta", "definition": "ts_delta(x, d)", "category": "Time Series"},
    ]
    run = PowerPoolParams(
        region="USA",
        delay=1,
        universes=["TOP3000"],
        neutralizations=["MARKET"],
        hypothesis="Quiet firms drift.",
        favour_operators=["ts_delta"],
    )
    big, small = dataset("big", 450), dataset("small", 150)

    def ask(ctx: Context, memory: str = "None yet.", offset: int = 0) -> tuple[str, int]:
        return user_prompt(ctx, operators, run, memory, offset, 40_000)

    def shared(a: str, b: str) -> int:
        return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), len(a))

    def walk(ctx: Context, calls: int) -> tuple[list[int], set[str]]:
        """Where each call's fields started, and every field the calls showed."""
        starts, seen, offset = [], set[str](), 0
        for _ in range(calls):
            prompt, shown = ask(ctx, offset=offset)
            starts.append(offset)
            seen |= set(re.findall(r"^(f\d{3}) ·", prompt, re.MULTILINE))
            offset = next_offset(offset, shown, len(ctx.fields))
        return starts, seen

    prompt, _ = ask(big)
    order = [
        "MARKET\n",
        "OPERATORS\n",
        "OPERATORS NOT USED",
        "PRICE AND VOLUME",
        "GROUPING_FIELDS",
        "DATASET\n",
        "FIELDS OF big",
        "YOUR EARLIER ALPHAS",
        "HYPOTHESIS TO TEST",
        "Write 20 new",
    ]
    places = [prompt.find(heading) for heading in order]
    later, _ = ask(big, memory="Simulated, best Sharpe first:\n1.20 | rank(close)")
    starts, seen = walk(big, 6)
    fenced = '```json\n{"alphas": [{"expression": "rank(close)"}]}\n```'
    checks = {
        "sections in cache order, every one present": -1 not in places and places == sorted(places),
        "a new memory changes only the end": prompt.index("YOUR EARLIER")
        < shared(prompt, later)
        < prompt.index("HYPOTHESIS"),
        "another dataset shares all up to DATASET": shared(prompt, ask(small)[0])
        >= prompt.index("DATASET\n"),
        "each pass splits the dataset at the same places": starts == [0, 200, 400] * 2,
        "every field shown each pass": len(walk(big, 3)[1]) == 450 == len(seen),
        "a dataset that fits whole always starts at its first": walk(small, 3)[0] == [0, 0, 0],
        "an offset saved before this goes on, then starts over": next_offset(1050, 200, 450) == 350
        and next_offset(1250, 200, 450) == 0,
        "no fields, no offset": next_offset(7, 0, 0) == 0,
        "a strict answer parses": parse_alphas(json.dumps({"alphas": [{"expression": "a"}] * 2}))
        == [{"expression": "a"}] * 2,
        "a fenced or bare list still parses": parse_alphas(fenced)
        == parse_alphas('[{"expression": "rank(close)"}]')
        == [{"expression": "rank(close)"}],
        "prose is no Alphas": parse_alphas("Here are some ideas.") == [],
    }
    if failed := [name for name, ok in checks.items() if not ok]:
        raise SystemExit(f"power_pool self-check failed: {'; '.join(failed)}")
    sys.stdout.write(f"{len(checks)} cases as expected\n")
