"""ATOM Daily Hunter: dataset scorer, near-miss converter, and autonomous task planner.

Concentrates simulation quota onto the highest-signal Single-Dataset (ATOM) targets for a
market and turns high-Sharpe + high-2Y-Sharpe near-misses into all-PASS ATOM Alphas.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import structlog

from ..brain.platform import (
    GROUPING_FIELDS,
    IGNORED_CHECKS,
    INSTRUMENT_TYPE,
    PV1_OPERATORS,
)
from ..brain.schemas import SimulationRequest, SimulationSettings
from ..db.models import Trial, TrialState
from ..vault.yields import ADVISORY_WARNING_CHECKS, checks_of, is_atom_classification
from . import scheduler, search
from .fastexpr import (
    ParseError,
    data_fields,
    explicit,
    operator_table,
    parse,
    render,
    validate,
    walk_with_parents,
)

if TYPE_CHECKING:
    from ..db.duck import Catalog

log = structlog.get_logger(__name__)

DEFAULT_UNIVERSES = ("TOP3000", "TOP2000", "TOP1000", "TOP500", "TOPSP500")
DEFAULT_NEUTRALIZATIONS = (
    "SUBINDUSTRY",
    "INDUSTRY",
    "SECTOR",
    "STATISTICAL",
    "FAST",
    "SLOW",
    "MARKET",
)


def _sharpe_2y(checks: list[dict[str, Any]]) -> float | None:
    for c in checks:
        if str(c.get("name", "")).upper() == "LOW_2Y_SHARPE" and isinstance(
            v := c.get("value"), int | float
        ):
            return float(v)
    return None


async def rank_atom_datasets(
    catalog: Catalog,
    region: str,
    delay: int,
    *,
    open_candidates: list[str] = (),
    limit: int = 6,
) -> list[str]:
    """Select the top Single-Dataset targets in ``(region, delay)`` using catalog richness,
    open pyramids, and empirical Vault 2Y-Sharpe/Sharpe performance."""
    ds_rows = await catalog.query(
        """
        SELECT df.dataset_id,
               COUNT(DISTINCT df.field_id) AS n_fields,
               AVG(coalesce(df.coverage, 0.0)) AS avg_cov,
               MAX(coalesce(ds.value_score, 0.0)) AS val_score,
               MAX(coalesce(ds.pyramid_multiplier, 1.0)) AS pyr_mult
        FROM data_field df
        LEFT JOIN data_set ds
          ON ds.dataset_id = df.dataset_id
         AND ds.instrument_type = df.instrument_type
         AND ds.region = df.region
         AND ds.delay = df.delay
         AND ds.universe = df.universe
        WHERE df.instrument_type = ? AND df.region = ? AND df.delay = ?
          AND df.field_type IN ('MATRIX', 'VECTOR')
          AND df.dataset_id IS NOT NULL
        GROUP BY df.dataset_id
        HAVING COUNT(DISTINCT df.field_id) >= 3
        """,
        [INSTRUMENT_TYPE, region, delay],
    )
    if not ds_rows:
        return list(dict.fromkeys(open_candidates))[:limit]

    # Measure empirical dataset traction from strong existing Vault alphas in this market
    vault_rows = await catalog.query(
        """
        SELECT expression, sharpe, fitness, checks, classifications
        FROM alpha
        WHERE coalesce(instrument_type, 'EQUITY') = 'EQUITY'
          AND region = ? AND delay = ? AND sharpe >= 1.25 AND expression IS NOT NULL
          AND checks IS NOT NULL
        ORDER BY sharpe DESC
        LIMIT 250
        """,
        [region, delay],
    )
    field_candidates: set[str] = set()
    parsed_vault: list[tuple[list[str], float, float | None]] = []
    for r in vault_rows:
        if not is_atom_classification(r.get("classifications")):
            continue
        expr = str(r.get("expression") or "")
        try:
            used = [f for f in data_fields(parse(expr), grouping=True) if f not in GROUPING_FIELDS]
        except ParseError:
            continue
        if not used:
            continue
        checks = checks_of(r.get("checks"))
        s2y = _sharpe_2y(checks)
        parsed_vault.append((used, float(r.get("sharpe") or 0.0), s2y))
        field_candidates.update(used)

    field_to_ds: dict[str, str] = {}
    if field_candidates:
        f_list = sorted(field_candidates)
        marks = ", ".join("?" for _ in f_list)
        map_rows = await catalog.query(
            f"SELECT field_id, dataset_id FROM data_field WHERE instrument_type = ? "  # noqa: S608
            f"AND region = ? AND delay = ? AND field_id IN ({marks}) AND dataset_id IS NOT NULL",
            [INSTRUMENT_TYPE, region, delay, *f_list],
        )
        field_to_ds = {str(r["field_id"]): str(r["dataset_id"]) for r in map_rows}

    ds_vault_bonus: dict[str, float] = {}
    for used, sharpe, s2y in parsed_vault:
        ds_set = {field_to_ds[f] for f in used if f in field_to_ds}
        if len(ds_set) != 1:
            continue
        ds_id = next(iter(ds_set))
        hit = min(sharpe, 3.0) + (1.5 if s2y is not None and s2y >= 1.3 else 0.0)
        ds_vault_bonus[ds_id] = max(ds_vault_bonus.get(ds_id, 0.0), hit)

    open_rank = {d: i for i, d in enumerate(open_candidates)}
    scored: list[tuple[float, str]] = []
    for r in ds_rows:
        ds_id = str(r["dataset_id"])
        if ds_id == "pv1" and len(ds_rows) > 3:
            continue
        cov = float(r.get("avg_cov") or 0.0)
        n_fields = min(int(r.get("n_fields") or 0), 80)
        val_score = float(r.get("val_score") or 0.0)
        pyr_mult = float(r.get("pyr_mult") or 1.0)
        pyr_bonus = 1.5 if ds_id in open_rank else 0.0
        v_bonus = ds_vault_bonus.get(ds_id, 0.0)
        score = v_bonus * 2.0 + pyr_mult * 1.2 + pyr_bonus + val_score * 0.4 + cov * 1.5 + n_fields * 0.03
        scored.append((score, ds_id))

    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [ds_id for _, ds_id in scored[:limit]]


async def vault_rescue_requests(
    catalog: Catalog,
    operators: list[dict[str, Any]],
    region: str,
    delay: int,
    offered_universes: list[str],
    offered_neuts: list[str],
    *,
    limit: int = 40,
) -> list[SimulationRequest]:
    """Build Single-Dataset rescue requests from strong unsubmitted ATOM near-misses in Vault."""
    rows = await catalog.query(
        """
        SELECT alpha_id, universe, neutralization, decay, truncation, sharpe, fitness,
               checks, classifications, expression
        FROM alpha
        WHERE coalesce(instrument_type, 'EQUITY') = 'EQUITY'
          AND region = ? AND delay = ?
          AND (status IS NULL OR status = 'UNSUBMITTED')
          AND sharpe >= 1.45 AND expression IS NOT NULL AND checks IS NOT NULL
        ORDER BY sharpe DESC
        LIMIT 80
        """,
        [region, delay],
    )
    if not rows:
        return []

    table = operator_table(operators) if operators else {}
    pref_univs = [u for u in DEFAULT_UNIVERSES if u in offered_universes] or offered_universes
    pref_neuts = [n for n in DEFAULT_NEUTRALIZATIONS if n in offered_neuts] or [
        n for n in offered_neuts if n != "NONE"
    ]

    all_fields: set[str] = set()
    parsed: list[tuple[dict[str, Any], list[str], list[str]]] = []
    for row in rows:
        if not is_atom_classification(row.get("classifications")):
            continue
        checks = checks_of(row.get("checks"))
        s2y = _sharpe_2y(checks)
        if s2y is not None and s2y < 1.25:
            continue
        bad = [
            str(c.get("name", "")).upper()
            for c in checks
            if str(c.get("name", "")).upper() not in IGNORED_CHECKS
            and (
                str(c.get("result", "")).upper() in ("FAIL", "ERROR")
                or (
                    str(c.get("result", "")).upper() == "WARNING"
                    and str(c.get("name", "")).upper() not in ADVISORY_WARNING_CHECKS
                )
            )
        ]
        if not (1 <= len(bad) <= 3):
            continue
        expr = str(row["expression"])
        try:
            tree = parse(expr)
        except ParseError:
            continue
        used = [f for f in data_fields(tree, grouping=True) if f not in GROUPING_FIELDS]
        if not used:
            continue
        all_fields.update(used)
        parsed.append((row, used, bad))
        if len(parsed) >= 12:
            break

    if not parsed:
        return []

    marks = ", ".join("?" for _ in sorted(all_fields))
    avail_rows = await catalog.query(
        f"SELECT field_id, universe, dataset_id FROM data_field WHERE instrument_type = ? "  # noqa: S608
        f"AND region = ? AND delay = ? AND field_id IN ({marks})",
        [INSTRUMENT_TYPE, region, delay, *sorted(all_fields)],
    )
    field_univs: dict[str, set[str]] = {}
    field_ds: dict[str, set[str]] = {}
    for ar in avail_rows:
        fid = str(ar["field_id"])
        field_univs.setdefault(fid, set()).add(str(ar["universe"]))
        if ar.get("dataset_id"):
            field_ds.setdefault(fid, set()).add(str(ar["dataset_id"]))

    requests: list[SimulationRequest] = []
    seen: set[tuple[str, str, int, str, float]] = set()
    for row, used, bad in parsed:
        ds_ids = {d for f in used for d in field_ds.get(f, ())}
        if len(ds_ids) != 1:
            continue
        cur_u = str(row.get("universe") or pref_univs[0])
        cur_n = str(row.get("neutralization") or pref_neuts[0])
        cur_d = int(row.get("decay") if row.get("decay") is not None else 5)
        trunc = float(row.get("truncation") or 0.08)
        expr = str(row["expression"])

        valid_univs = [
            u for u in pref_univs if all(u in field_univs.get(f, ()) for f in used)
        ] or [cur_u]

        cands: list[tuple[str, str, str, int]] = []
        if "LOW_SUB_UNIVERSE_SHARPE" in bad or "CONCENTRATED_WEIGHT" in bad:
            for u in valid_univs:
                if u != cur_u:
                    cands.append((expr, u, cur_n, cur_d))
            for n in pref_neuts[:3]:
                if n != cur_n:
                    cands.append((expr, cur_u, n, cur_d))
        if "LOW_FITNESS" in bad or "HIGH_TURNOVER" in bad:
            for d in (5, 10, 15):
                if d != cur_d:
                    cands.append((expr, valid_univs[0], cur_n, d))
        if table:
            wraps: list[str] = []
            if "CONCENTRATED_WEIGHT" in bad or "LOW_SUB_UNIVERSE_SHARPE" in bad:
                wraps.append(f"rank(winsorize({expr}, std=3))")
                if "subindustry" not in expr:
                    wraps.append(f"group_rank({expr}, subindustry)")
            if "LOW_FITNESS" in bad or "HIGH_TURNOVER" in bad or "LOW_2Y_SHARPE" in bad:
                wraps.append(f"ts_decay_linear({expr}, 5)")
                wraps.append(f"ts_decay_linear({expr}, 10)")
            if "ts_backfill" not in expr:
                wraps.append(f"ts_backfill({expr}, 60)")
            for w in wraps:
                try:
                    t = parse(w)
                except ParseError:
                    continue
                if "pv1" not in ds_ids and any(
                    node.kind == "call" and node.value in PV1_OPERATORS
                    for _, node, _ in walk_with_parents(t)
                ):
                    continue
                w_names = set(data_fields(t, grouping=True))
                if not validate(t, table, w_names | {"industry", "subindustry"}):
                    cands.append((render(explicit(t, table)), valid_univs[0], cur_n, max(cur_d, 5)))

        for c_expr, c_u, c_n, c_d in cands:
            key = (c_expr, c_u, c_d, c_n, trunc)
            if key in seen:
                continue
            seen.add(key)
            requests.append(
                SimulationRequest(
                    settings=SimulationSettings(
                        region=region,
                        delay=delay,
                        universe=c_u,
                        neutralization=c_n,
                        decay=c_d,
                        truncation=trunc,
                    ),
                    regular=c_expr,
                )
            )
            if len(requests) >= limit:
                return requests
    return requests


def rescue_trials(requests: list[SimulationRequest]) -> Any:
    """Build initial ``Trial`` rows for rescue requests so scheduler sends them first."""

    def build(study_id: int) -> list[Trial]:
        return [
            Trial(
                study_id=study_id,
                number=idx,
                params={"rescue": True},
                distributions={},
                expression=req.regular,
                settings=req.settings.model_dump(by_alias=True, exclude_none=True),
                state=TrialState.PRUNED,
                message=scheduler.PENDING_SEND,
            )
            for idx, req in enumerate(requests)
        ]

    return build
