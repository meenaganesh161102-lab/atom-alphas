"""Strict Single-Dataset (Atom) offline expression rules and ALL-metrics pass verdict."""

from dataclasses import dataclass
from typing import Any

from alpha_harness.brain.platform import (
    GROUPING_FIELDS,
    IMPLAUSIBLE_SHARPE,
    PV1_OPERATORS,
    QUOTA_CHECKS,
    SINGLE_DATASET_CLASS,
)
from alpha_harness.brain.schemas import QUICK_MODE
from alpha_harness.labs.fastexpr import (
    OperatorInfo,
    ParseError,
    data_fields,
    explicit,
    operator_count,
    parse,
    render,
    validate,
)
from alpha_harness.labs.power_pool import Context, Rejected, _check_node_types, vectors_wrapped

MAX_ATOM_OPERATORS = 64

#: Advisory/non-gating BRAIN checks that do not fail a strict metric pass.
ADVISORY_CHECKS = frozenset(
    {
        "MATCHES_COMPETITION",
        "MATCHES_PYRAMID",
        "MATCHES_THEMES",
        "OSMOSIS_ALLOCATION",
        "REVERSION_COMPONENT",
        "POWER_POOL_CORRELATION",
        "POWER_POOL_DESCRIPTION_LENGTH",
        "POWER_POOL_DESCRIPTION_FORMAT",
    }
)

GROUPING_SET = frozenset(GROUPING_FIELDS)


def validate_atom_expression(
    text: str,
    *,
    dataset_id: str,
    ctx: Context,
    table: dict[str, OperatorInfo],
    known_foreign_fields: frozenset[str] = frozenset(),
) -> tuple[str, frozenset[str], int]:
    """Validate one candidate Atom (Single-Dataset) Regular Alpha expression.

    Enforces:
    1. Valid Fast Expression syntax & operator signatures (including lookbacks & GROUP/vec_* types).
    2. Uses at least 1 field from ``dataset_id`` (outside grouping fields).
    3. Uses zero fields belonging to any other dataset (including PV basics like close/returns
       when ``dataset_id != 'pv1'``).
    4. Uses zero ``PV1_OPERATORS`` (``inst_pnl``, ``convert``) when ``dataset_id != 'pv1'``.

    Returns ``(canonical_expression, used_dataset_and_group_fields, op_count)``.
    """
    clean = str(text or "").strip()
    if not clean:
        raise Rejected("Empty expression.")
    try:
        tree = parse(clean)
    except ParseError as exc:
        raise Rejected(f"Could not be read: {exc}") from exc

    allowed_names = set(ctx.names)
    if problems := validate(tree, table, allowed_names):
        # Surface clearer foreign-field error when an identifier belongs to another dataset.
        for prob in problems:
            first_tok = prob.split(" ", 1)[0]
            if first_tok in known_foreign_fields and first_tok not in ctx.own:
                raise Rejected(
                    f"Atom rule broken: '{first_tok}' is from another dataset, not '{dataset_id}'."
                )
        raise Rejected(problems[0])

    op_count = operator_count(tree)
    if op_count > MAX_ATOM_OPERATORS:
        raise Rejected(f"{op_count} operators exceeds safety cap ({MAX_ATOM_OPERATORS}).")

    used = frozenset(f for f in data_fields(tree, grouping=True) if f in ctx.names)
    non_group = used - GROUPING_SET
    foreign = sorted(f for f in non_group if f not in ctx.own)
    if foreign:
        raise Rejected(
            f"Atom rule broken: {', '.join(foreign)} is outside single dataset '{dataset_id}'."
        )
    if not (non_group & ctx.own):
        raise Rejected(f"Uses no field of '{dataset_id}'.")

    if dataset_id != "pv1":
        from alpha_harness.labs.fastexpr import walk

        for _, node in walk(tree):
            if node.kind == "call" and node.value in PV1_OPERATORS:
                raise Rejected(
                    f"Operator '{node.value}' reads PV1 implicitly and cannot be used in '{dataset_id}' Atom Alphas."
                )

    vectors_wrapped(tree, ctx.types)
    if _check_node_types(tree, ctx, set(), set()):
        raise Rejected(
            "Expression ends with a group value (wrap it in group_rank, group_zscore, group_neutralize, or group_mean)."
        )
    return render(explicit(tree, table)), used, op_count


@dataclass(frozen=True, slots=True)
class AtomVerdict:
    """Strict ALL-metrics & Single-Dataset verdict for a completed Atom Alpha."""

    tier: str  # "PASSED" | "CHECKING" | "FAILED"
    is_atom: bool
    reason: str
    failed_checks: tuple[str, ...]
    warning_checks: tuple[str, ...]
    pending_checks: tuple[str, ...]
    passed_count: int
    total_metric_checks: int


def is_single_dataset_body(body: dict[str, Any] | None) -> bool | None:
    """Inspect BRAIN's ``classifications`` array on ``GET /alphas/{id}``.

    Returns True if ``DATA_USAGE:SINGLE_DATA_SET`` is present, False if classifications
    were returned without it, and None if classifications were absent/not fetched yet.
    """
    if not isinstance(body, dict):
        return None
    cls = body.get("classifications")
    if not isinstance(cls, list):
        return None
    for item in cls:
        if isinstance(item, dict) and item.get("id") == SINGLE_DATASET_CLASS:
            return True
        if isinstance(item, str) and ("SINGLE_DATA_SET" in item or "Single Data Set" in item):
            return True
    return False if cls else None


def judge_atom_alpha(
    checks: list[dict[str, Any]],
    *,
    sharpe: float | None,
    simulation_mode: str | None = None,
    classifications_atom: bool | None = None,
    expression_is_atom: bool = True,
    strict_cluster: bool = True,
) -> AtomVerdict:
    """Strictly decide if a simulated Alpha is an Atom Alpha that PASSES ALL metrics.

    Rules:
    - QUICK simulations are NEVER marked PASSED.
    - Non-single-dataset Alphas (offline AST check failed or BRAIN omitted ``SINGLE_DATA_SET``)
      are NEVER marked PASSED.
    - Every metric check (excluding quota labels and non-metric advisory tags) MUST be ``PASS``.
      Any ``FAIL``, ``ERROR``, or metric ``WARNING`` (e.g. LOW_FITNESS or IS_LADDER_SHARPE warning)
      places the Alpha in ``FAILED``.
    - If all IS metric checks are ``PASS`` and one or more gating checks (like
      ``SELF_CORRELATION``, ``PROD_CORRELATION``, ``DATA_DIVERSITY``) or BRAIN's single-dataset
      classification check are still ``PENDING``, the tier is ``CHECKING``.
    - Only when zero checks fail/warn/pend AND ``SINGLE_DATA_SET`` is verified does tier become ``PASSED``.
    """
    if not expression_is_atom:
        return AtomVerdict("FAILED", False, "Uses fields from multiple datasets.", (), (), (), 0, 0)
    if classifications_atom is False:
        return AtomVerdict(
            "FAILED", False, "BRAIN did not classify Alpha as Single Data Set (Atom).", (), (), (), 0, 0
        )
    if (simulation_mode or "").upper() == QUICK_MODE:
        return AtomVerdict("FAILED", False, "Quick mode simulation cannot be submitted.", (), (), (), 0, 0)
    if sharpe is None or abs(float(sharpe)) >= IMPLAUSIBLE_SHARPE:
        return AtomVerdict(
            "FAILED",
            bool(classifications_atom),
            "Missing or implausible IS Sharpe.",
            (),
            (),
            (),
            0,
            0,
        )

    advisory = ADVISORY_CHECKS if strict_cluster else (ADVISORY_CHECKS | {"CLUSTER_TEST"})
    relevant = [
        c
        for c in checks
        if isinstance(c, dict)
        and str(c.get("name") or "").upper() not in QUOTA_CHECKS
        and str(c.get("name") or "").upper() not in advisory
    ]
    if not relevant:
        return AtomVerdict("FAILED", bool(classifications_atom), "No metric checks returned.", (), (), (), 0, 0)

    failed: list[str] = []
    warned: list[str] = []
    pending: list[str] = []
    passed = 0
    for c in relevant:
        name = str(c.get("name") or "UNKNOWN").upper()
        res = str(c.get("result") or "").upper()
        if res == "PASS":
            passed += 1
        elif res in ("FAIL", "ERROR"):
            val = c.get("value")
            lim = c.get("limit")
            detail = f"{name} ({val} vs {lim})" if val is not None and lim is not None else name
            failed.append(detail)
        elif res == "WARNING":
            val = c.get("value")
            lim = c.get("limit")
            detail = f"{name}=WARN ({val} vs {lim})" if val is not None and lim is not None else f"{name}=WARN"
            warned.append(detail)
        elif res == "PENDING":
            pending.append(name)
        else:
            failed.append(f"{name}={res or 'EMPTY'}")

    if failed or warned:
        issues = failed + warned
        return AtomVerdict(
            "FAILED",
            classifications_atom is not False,
            "; ".join(issues[:4]),
            tuple(failed),
            tuple(warned),
            tuple(pending),
            passed,
            len(relevant),
        )
    if pending or classifications_atom is None:
        reasons = []
        if pending:
            reasons.append("Pending: " + ", ".join(pending[:3]))
        if classifications_atom is None:
            reasons.append("Verifying Single Data Set tag")
        return AtomVerdict(
            "CHECKING",
            bool(classifications_atom),
            "; ".join(reasons),
            (),
            (),
            tuple(pending),
            passed,
            len(relevant),
        )
    return AtomVerdict(
        "PASSED",
        True,
        f"All {passed}/{len(relevant)} metrics & Single Data Set passed.",
        (),
        (),
        (),
        passed,
        len(relevant),
    )
