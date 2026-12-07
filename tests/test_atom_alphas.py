"""Tests for ATOM Alphas strict single-dataset enforcement, ALL-metrics judgment, and FastAPI routes."""

import asyncio
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_harness.labs.fastexpr import operator_table
from alpha_harness.labs.power_pool import Context, Field, Rejected

from atom_alphas.atom_rules import is_single_dataset_body, judge_atom_alpha, validate_atom_expression
from atom_alphas.config import AtomSettings
from atom_alphas.db_models import AtomTask, AtomTrial
from atom_alphas.state import AtomState


def _ctx(dataset_id: str = "fundamental4") -> tuple[Context, frozenset[str], dict]:
    own = (
        Field("fnd4_pe", "MATRIX", 0.95, "P/E ratio", 4),
        Field("fnd4_roe", "MATRIX", 0.92, "Return on equity", 4),
        Field("fnd4_rev", "MATRIX", 0.90, "Revenue growth", 4),
        Field("fnd4_debt", "MATRIX", 0.88, "Debt to equity", 4),
        Field("fnd4_vec", "VECTOR", 0.80, "Analyst estimates", 4),
    )
    ops = operator_table(
        [
            {"name": "rank", "definition": "rank(x)"},
            {"name": "zscore", "definition": "zscore(x)"},
            {"name": "winsorize", "definition": "winsorize(x, std=4)"},
            {"name": "group_rank", "definition": "group_rank(x, group)"},
            {"name": "ts_backfill", "definition": "ts_backfill(x, d)"},
            {"name": "ts_mean", "definition": "ts_mean(x, d)"},
            {"name": "ts_delta", "definition": "ts_delta(x, d)"},
            {"name": "vec_avg", "definition": "vec_avg(x)"},
            {"name": "bucket", "definition": 'bucket(rank(x), range="0,1,0.2")'},
            {"name": "inst_pnl", "definition": "inst_pnl(x)"},
        ]
    )
    ctx = Context(
        id=dataset_id,
        name="Fundamental 4",
        category="Fundamental",
        description="Single dataset",
        fields=own,
        basics=(),
        groups=("industry", "sector", "country"),
        types={f.id: f.type for f in own} | {"industry": "GROUP", "sector": "GROUP", "country": "GROUP"},
        own=frozenset(f.id for f in own),
        names=frozenset(f.id for f in own) | {"industry", "sector", "country"},
        held={f.id: frozenset({"TOP3000", "MINVOL1M"}) for f in own}
        | {"industry": frozenset({"TOP3000", "MINVOL1M"}), "sector": frozenset({"TOP3000", "MINVOL1M"}), "country": frozenset({"TOP3000", "MINVOL1M"})},
    )
    foreign = frozenset({"close", "returns", "adv20", "nws85_sent"})
    return ctx, foreign, ops


def test_offline_single_dataset_validation() -> None:
    ctx, foreign, table = _ctx("fundamental4")

    # 1. Valid multi-field, >8-op Atom expression passes (NO Power Pool 8-op / 3-field limit)
    expr = (
        "group_rank("
        "rank(winsorize(ts_backfill(fnd4_pe, 60), std=4)) + "
        "rank(ts_mean(ts_backfill(fnd4_roe, 60), 20)) + "
        "rank(ts_delta(ts_backfill(fnd4_rev, 60), 10)) + "
        "rank(vec_avg(fnd4_vec)) - "
        "rank(ts_backfill(fnd4_debt, 60)), "
        "industry)"
    )
    canon, used, op_count = validate_atom_expression(
        expr, dataset_id="fundamental4", ctx=ctx, table=table, known_foreign_fields=foreign
    )
    assert op_count > 8 and len(used - {"industry"}) == 5, f"Unexpected {op_count=}, {used=}"
    assert "fnd4_pe" in canon

    # 2. Mixing PV basics ('close', 'returns') on non-pv1 dataset MUST fail
    for bad in (
        "group_rank(ts_backfill(fnd4_pe, 60) / close, industry)",
        "rank(fnd4_roe) + rank(returns)",
        "rank(nws85_sent) + rank(fnd4_pe)",
        "inst_pnl(fnd4_pe)",
        "bucket(rank(ts_backfill(fnd4_pe, 60)), range=\"0,1,0.2\")",
        "rank(fnd4_vec)",  # un-wrapped VECTOR field
    ):
        try:
            validate_atom_expression(
                bad, dataset_id="fundamental4", ctx=ctx, table=table, known_foreign_fields=foreign
            )
            raise AssertionError(f"Expected rejection for {bad!r}")
        except Rejected:
            pass
    print("[PASS] Atom single-dataset offline validation")


def test_strict_all_metrics_judge() -> None:
    all_pass_checks = [
        {"name": "LOW_SHARPE", "result": "PASS", "value": 2.1, "limit": 1.58},
        {"name": "LOW_FITNESS", "result": "PASS", "value": 1.4, "limit": 1.0},
        {"name": "LOW_TURNOVER", "result": "PASS", "value": 0.15, "limit": 0.01},
        {"name": "HIGH_TURNOVER", "result": "PASS", "value": 0.15, "limit": 0.7},
        {"name": "CONCENTRATED_WEIGHT", "result": "PASS", "value": 0.04, "limit": 0.1},
        {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS", "value": 1.2, "limit": 0.9},
        {"name": "LOW_2Y_SHARPE", "result": "PASS", "value": 2.0, "limit": 1.58},
        {"name": "CLUSTER_TEST", "result": "PASS", "value": 1.8, "limit": 1.58},
        {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.35, "limit": 0.7},
        {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.42, "limit": 0.7},
        {"name": "DATA_DIVERSITY", "result": "PASS"},
        {"name": "MATCHES_COMPETITION", "result": "WARNING"},  # advisory only
    ]
    v = judge_atom_alpha(all_pass_checks, sharpe=2.1, simulation_mode="FULL", classifications_atom=True)
    assert v.tier == "PASSED", f"Expected PASSED, got {v}"

    # Any metric WARNING (e.g. LOW_FITNESS = WARNING) must NOT pass!
    warn_fit = [dict(c, result="WARNING") if c["name"] == "LOW_FITNESS" else c for c in all_pass_checks]
    v_warn = judge_atom_alpha(warn_fit, sharpe=2.1, simulation_mode="FULL", classifications_atom=True)
    assert v_warn.tier == "FAILED", f"Metric warning must fail strict gate, got {v_warn}"

    # Pending correlation stays CHECKING, never PASSED
    pend_corr = [dict(c, result="PENDING") if c["name"] == "SELF_CORRELATION" else c for c in all_pass_checks]
    v_chk = judge_atom_alpha(pend_corr, sharpe=2.1, simulation_mode="FULL", classifications_atom=True)
    assert v_chk.tier == "CHECKING", f"Pending correlation should stay CHECKING, got {v_chk}"

    # Missing SINGLE_DATA_SET classification fails strictly
    assert is_single_dataset_body({"classifications": [{"id": "DATA_USAGE:SINGLE_DATA_SET", "name": "Single Data Set Alpha"}]}) is True
    assert is_single_dataset_body({"classifications": [{"id": "DATA_USAGE:MULTI_DATA_SET", "name": "Multi Data Set"}]}) is False
    v_non_atom = judge_atom_alpha(all_pass_checks, sharpe=2.1, simulation_mode="FULL", classifications_atom=False)
    assert v_non_atom.tier == "FAILED"

    # Quick mode always fails
    v_quick = judge_atom_alpha(all_pass_checks, sharpe=2.1, simulation_mode="QUICK", classifications_atom=True)
    assert v_quick.tier == "FAILED"
    print("[PASS] Strict ALL-metrics + Single Data Set judge")


def test_app_and_api_isolation() -> None:
    from atom_alphas.api import create_app

    with tempfile.TemporaryDirectory() as tmp:
        settings = AtomSettings(data_dir=Path(tmp) / "atom", harness_dir=Path(tmp) / "no_harness")

        async def _seed() -> None:
            st = AtomState(settings)
            await st.catalog.open()
            await st.db.create_all()
            async with st.db.session() as session:
                t = AtomTask(
                    name="Test USA Atom",
                    task_key="atom-test-1",
                    mode="manual",
                    status="COMPLETE",
                    region="USA",
                    delay=1,
                    cores=8,
                    max_simulations=2,
                    params={"datasetIds": ["fundamental4"], "universes": ["TOP3000"]},
                )
                session.add(t)
                await session.flush()
                session.add(
                    AtomTrial(
                        task_id=t.id,
                        number=0,
                        dataset_id="fundamental4",
                        expression="group_rank(ts_backfill(fnd4_pe, 60), industry)",
                        settings={"region": "USA", "delay": 1, "universe": "TOP3000"},
                        state="COMPLETE",
                        verdict_tier="PASSED",
                        verdict_reason="All 11/11 metrics & Single Data Set passed.",
                        is_single_dataset=True,
                        alpha_id="ATOM1234",
                        region="USA",
                        delay=1,
                        universe="TOP3000",
                        sharpe=2.25,
                        fitness=1.65,
                        turnover=0.22,
                    )
                )
                session.add(
                    AtomTrial(
                        task_id=t.id,
                        number=1,
                        dataset_id="fundamental4",
                        expression="rank(fnd4_rev)",
                        settings={"region": "USA", "delay": 1, "universe": "TOP3000"},
                        state="COMPLETE",
                        verdict_tier="FAILED",
                        verdict_reason="LOW_FITNESS (0.4 vs 1.0)",
                        is_single_dataset=True,
                        alpha_id="FAIL5678",
                        region="USA",
                        delay=1,
                        universe="TOP3000",
                        sharpe=1.2,
                        fitness=0.4,
                        turnover=0.1,
                    )
                )
                await session.commit()
            await st.catalog.close()
            await st.db.dispose()

        asyncio.run(_seed())

        # Verify TestClient serves UI & filters ONLY PASSED by default
        import atom_alphas.config as cfg

        orig_data_dir = cfg.DATA_DIR
        app = create_app()
        # Override settings inside AtomState if needed via AtomSettings patch
        import atom_alphas.api as api_mod

        orig_state_cls = api_mod.AtomState
        api_mod.AtomState = lambda: orig_state_cls(settings)  # type: ignore[assignment]
        try:
            with TestClient(app) as client:
                h = client.get("/api/health").json()
                assert h["ok"] is True and h["passedAlphas"] == 1
                passed = client.get("/api/passed-alphas").json()
                assert len(passed["alphas"]) == 1 and passed["alphas"][0]["alphaId"] == "ATOM1234"
                assert passed["counts"] == {"PASSED": 1, "CHECKING": 0, "FAILED": 1}
                mk = client.get("/api/auth/markets").json()
                assert "USA" in mk["regions"] and "ASI" in mk["regions"] and "EUR" in mk["regions"] and "IND" in mk["regions"]
                assert client.get("/").status_code == 200
                assert client.get("/static/app.js").status_code == 200
        finally:
            api_mod.AtomState = orig_state_cls
            cfg.DATA_DIR = orig_data_dir
    print("[PASS] End-to-end FastAPI, UI serving & strict PASSED filter")


if __name__ == "__main__":
    test_offline_single_dataset_validation()
    test_strict_all_metrics_judge()
    test_app_and_api_isolation()
    print("ALL ATOM ALPHAS TESTS PASSED")
