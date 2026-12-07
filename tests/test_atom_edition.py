"""End-to-end verification tests for ATOM Alphas (Single-Dataset Regular Edition)."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_harness import config, main, state as state_mod, updates
from alpha_harness.account import COOKIE_CONTEXT, PASSWORD_CONTEXT
from alpha_harness.brain.platform import IGNORED_CHECKS, PV1_OPERATORS
from alpha_harness.brain.schemas import QUICK_MODE
from alpha_harness.db.models import ApiKey, BrainSessionRow, Credential, LLMModel, MetadataCache
from alpha_harness.db.sqlite import Database
from alpha_harness.engine.slots import BatchEngine
from alpha_harness.harness_import import import_from_harness
from alpha_harness.labs import fastexpr, ga, objectives, power_pool, remix, search, study
from alpha_harness.labs.params import PowerPoolParams, SearchParams
from alpha_harness.llm.keys import KEY_CONTEXT
from alpha_harness.sealing import Sealer
from alpha_harness.vault.yields import (
    _JUDGED,
    _judge,
    is_atom_classification,
    stability_order,
    verdict,
)


class AtomEditionTests(unittest.TestCase):
    def test_strict_verdict_refuses_warning_quick_and_non_atom(self) -> None:
        all_pass = [
            {"name": "LOW_SHARPE", "result": "PASS"},
            {"name": "LOW_FITNESS", "result": "PASS"},
            {"name": "PROD_CORRELATION", "result": "PASS"},
            {"name": "SELF_CORRELATION", "result": "PASS"},
        ]
        self.assertEqual(verdict(all_pass), "submittable")
        self.assertEqual(verdict(all_pass, QUICK_MODE), "refused")
        self.assertEqual(verdict(all_pass, atom=False), "refused")

        with_warning = [*all_pass, {"name": "LOW_2Y_SHARPE", "result": "WARNING"}]
        self.assertEqual(verdict(with_warning), "refused")
        self.assertFalse(study.submittable({"quick": False, "checks": with_warning}))
        self.assertFalse(
            study.submittable(
                {"quick": False, "checks": [{"name": "LOW_SHARPE", "result": "PASS"}, {"name": "SELF_CORRELATION", "result": "PENDING"}]}
            )
        )
        self.assertTrue(study.submittable({"quick": False, "checks": all_pass}))

        advisory_cluster = [*all_pass, {"name": "CLUSTER_TEST", "result": "WARNING"}, {"name": "UNITS", "result": "WARNING"}]
        self.assertEqual(verdict(advisory_cluster), "submittable")

        cluster_fail = [*all_pass, {"name": "CLUSTER_TEST", "result": "FAIL"}]
        self.assertEqual(verdict(cluster_fail), "refused")

        # stability_order ranks higher test-sharpe clean alphas cleanly
        rows = [
            {"alpha_id": "clean_hi", "test_sharpe": 2.5, "checks": json.dumps(all_pass)},
            {"alpha_id": "clean_ok", "test_sharpe": 1.7, "checks": json.dumps(all_pass)},
        ]
        self.assertEqual(stability_order(rows)[0], "clean_hi")

        with_prod_fail = [*all_pass[:-2], {"name": "PROD_CORRELATION", "result": "FAIL"}]
        self.assertNotIn("PROD_CORRELATION", IGNORED_CHECKS)
        self.assertNotIn("CLUSTER_TEST", IGNORED_CHECKS)
        self.assertEqual(verdict(with_prod_fail), "refused")

    def test_judge_requires_atom_single_dataset_classification(self) -> None:
        passing = json.dumps([{"name": "LOW_SHARPE", "result": "PASS"}])
        _judge(
            [
                {
                    "alpha_id": "atom1",
                    "checks": passing,
                    "simulation_mode": "FULL",
                    "classifications": '["Single Data Set"]',
                    "h": 1,
                },
                {
                    "alpha_id": "multi1",
                    "checks": passing,
                    "simulation_mode": "FULL",
                    "classifications": '["Regular Alpha"]',
                    "h": 2,
                },
                {
                    "alpha_id": "warn1",
                    "checks": json.dumps([{"name": "LOW_SHARPE", "result": "WARNING"}]),
                    "simulation_mode": "FULL",
                    "classifications": '["Single Data Set"]',
                    "h": 3,
                },
                {
                    "alpha_id": "fail1",
                    "checks": json.dumps([{"name": "LOW_SHARPE", "result": "FAIL"}]),
                    "simulation_mode": "FULL",
                    "classifications": '["Single Data Set"]',
                    "h": 4,
                },
            ]
        )
        self.assertTrue(is_atom_classification('["Single Data Set"]'))
        self.assertFalse(is_atom_classification('["Regular Alpha"]'))
        self.assertEqual(_JUDGED["atom1"][1], "submittable")
        self.assertEqual(_JUDGED["multi1"][1], "refused")
        self.assertEqual(_JUDGED["warn1"][1], "refused")
        self.assertEqual(_JUDGED["fail1"][1], "refused")

    def test_objectives_and_polish_generators(self) -> None:
        from alpha_harness.brain.schemas import Alpha

        clean_alpha = Alpha.model_validate(
            {
                "id": "a1",
                "is": {
                    "sharpe": 2.0,
                    "checks": [
                        {"name": "LOW_SHARPE", "result": "PASS"},
                        {"name": "CLUSTER_TEST", "result": "WARNING"},
                    ],
                },
            }
        )
        warn_alpha = Alpha.model_validate(
            {
                "id": "a2",
                "is": {
                    "sharpe": 2.0,
                    "checks": [
                        {"name": "LOW_SHARPE", "result": "PASS"},
                        {"name": "LOW_2Y_SHARPE", "result": "WARNING"},
                    ],
                },
            }
        )
        s_clean = objectives.summarise(clean_alpha)
        s_warn = objectives.summarise(warn_alpha)
        self.assertLess(s_clean["penalty"], 0.0)
        self.assertGreater(s_warn["penalty"], 0.0)

        table = fastexpr.operator_table(
            [
                {"name": "ts_backfill", "definition": "ts_backfill(x, d)"},
                {"name": "rank", "definition": "rank(x)"},
                {"name": "winsorize", "definition": "winsorize(x, std=4)"},
                {"name": "ts_decay_linear", "definition": "ts_decay_linear(x, d)"},
                {"name": "ts_mean", "definition": "ts_mean(x, d)"},
                {"name": "group_rank", "definition": "group_rank(x, g)"},
            ]
        )
        pp_run = PowerPoolParams(
            region="USA", delay=1, universes=["TOP3000", "TOP1000"], neutralizations=["INDUSTRY"]
        )
        pp_vars = power_pool._structural_variants(
            "ts_backfill(eps, 20)",
            {"region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "SECTOR", "decay": 0},
            ["LOW_SUB_UNIVERSE_SHARPE", "LOW_FITNESS"],
            pp_run,
            table,
        )
        self.assertTrue(any("winsorize" in e or "group_rank" in e or "ts_decay_linear" in e for e, _ in pp_vars))

        sr_run = SearchParams(
            region="USA",
            delay=1,
            space={"universes": ["TOP3000", "TOP1000", "TOP500"], "neutralizations": ["SECTOR", "SUBINDUSTRY"]},
        )
        sr_vars = search._search_polish_candidates(
            "ts_backfill(eps, 21)",
            {"region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "SECTOR", "decay": 0},
            ["LOW_SUB_UNIVERSE_SHARPE", "LOW_FITNESS"],
            sr_run,
            table,
        )
        self.assertTrue(any(st.get("universe") == "TOP1000" for _, st in sr_vars))
        self.assertTrue(any(st.get("decay", 0) > 0 for _, st in sr_vars))

        combos = search._same_dataset_combo_candidates(
            {
                "fund1": [
                    ("eps", "rank(ts_backfill(eps, 21))", {"universe": "TOP1000"}),
                    ("sales", "rank(ts_backfill(sales, 21))", {"universe": "TOP1000"}),
                ]
            },
            sr_run,
            table,
        )
        self.assertTrue(any("eps" in e and "sales" in e for e, _ in combos))

    def test_quick_mode_and_updates_disabled(self) -> None:
        engine = BatchEngine(None, None, None, on_unauthorized=lambda: None)  # type: ignore[arg-type]
        engine.configure_from_permissions(["MULTI_SIMULATION", "QUICK_MODE"])
        self.assertEqual(engine.max_batch, 10)
        self.assertFalse(engine.quick_allowed)
        self.assertEqual(updates.check_hours, 0)
        self.assertFalse(updates.auto_install)
        self.assertIsNone(updates.launcher_home())

    def test_atom_ai_lab_single_dataset_without_power_pool_cap(self) -> None:
        fields = tuple(
            power_pool.Field(f"f{i}", "MATRIX", 1.0, f"field {i}", None) for i in range(5)
        )
        ctx = power_pool.Context(
            id="fundamental1",
            name="Fundamental 1",
            category="Fundamental",
            description="Test dataset",
            fields=fields,
            basics=(),
            groups=("industry",),
            types={f.id: f.type for f in fields} | {"industry": "GROUP"},
            own=frozenset(f.id for f in fields),
            names=frozenset(f.id for f in fields) | {"industry"},
            held={},
        )
        table = fastexpr.operator_table(
            [
                {"name": "rank", "definition": "rank(x)"},
                {"name": "ts_mean", "definition": "ts_mean(x, d)"},
                {"name": "group_rank", "definition": "group_rank(x, g)"},
                {"name": "add", "definition": "add(x, y)"},
                {"name": "inst_pnl", "definition": "inst_pnl(x)"},
            ]
        )
        rich_expr = (
            "group_rank(rank(ts_mean(f0, 5)) + rank(ts_mean(f1, 10)) "
            "+ rank(ts_mean(f2, 20)) + rank(ts_mean(f3, 60)), industry)"
        )
        canonical, used = power_pool.check(rich_expr, ctx, table)
        self.assertTrue(canonical)
        self.assertIn("f0", used)
        self.assertIn("f3", used)

        with self.assertRaises(power_pool.Rejected):
            power_pool.check("rank(close)", ctx, table)
        with self.assertRaises(power_pool.Rejected):
            power_pool.check("rank(inst_pnl(f0))", ctx, table)

    def test_search_ga_and_remix_enforce_single_dataset(self) -> None:
        self.assertLessEqual(PV1_OPERATORS, search.EXCLUDED)

        fields = [
            {"field_id": "eps", "dataset_id": "fund1", "field_type": "MATRIX"},
            {"field_id": "sentiment", "dataset_id": "news1", "field_type": "MATRIX"},
            {"field_id": "sales", "dataset_id": "fund1", "field_type": "MATRIX"},
        ]
        ops = [
            {"name": "rank", "definition": "rank(x)", "category": "Cross Sectional"},
            {"name": "inst_pnl", "definition": "inst_pnl(x)", "category": "Special"},
        ]
        market = ga.build_market(ops, fields, ["MARKET"])
        self.assertIsNone(ga.unreadable("rank(eps) + rank(sales)", market))
        self.assertIsNotNone(ga.unreadable("rank(eps) + rank(sentiment)", market))
        self.assertIsNotNone(ga.unreadable("rank(inst_pnl(eps))", market))

        class FakeCatalog:
            async def query(self, sql: str, params: list[object]) -> list[dict[str, object]]:
                return [
                    {
                        "field_id": "sales",
                        "dataset_id": "fund1",
                        "subcategory_id": "sub1",
                        "category_id": "cat1",
                        "field_type": "MATRIX",
                        "coverage": 0.9,
                        "description": "",
                    },
                    {
                        "field_id": "other_sub",
                        "dataset_id": "fund2",
                        "subcategory_id": "sub1",
                        "category_id": "cat1",
                        "field_type": "MATRIX",
                        "coverage": 0.9,
                        "description": "",
                    },
                ]

        parent = SimpleNamespace(
            fields=[SimpleNamespace(dataset="fund1", subcategory="sub1", category="cat1")]
        )
        node = remix.Origin(
            None,
            "rank(eps)",
            {"region": "USA", "delay": 1, "universe": "TOP3000"},
            None,
            None,
            0,
        )
        menu = asyncio.run(
            remix.field_menu(
                FakeCatalog(),  # type: ignore[arg-type]
                node.settings,
                parent,  # type: ignore[arg-type]
                node,
                ["dataset", "subcategory", "category"],
            )
        )
        self.assertEqual([m.id for m in menu], ["sales"])

    def test_web_app_routes_and_branding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with (
                patch.object(config, "DATA_DIR", tmp_path),
                patch.object(state_mod, "Settings", lambda: config.Settings(data_dir=tmp_path)),
                patch.object(state_mod, "HARNESS_DATA_DIR", tmp_path / "nonexistent-harness"),
            ):
                app = main.create_app()
                with TestClient(app, base_url="http://127.0.0.1:8010") as client:
                    r_health = client.get("/api/health")
                    self.assertEqual(r_health.status_code, 200)
                    self.assertTrue(r_health.json()["ok"])

                    r_ico = client.get("/atom-alphas.ico")
                    self.assertEqual(r_ico.status_code, 200)

                    r_html = client.get("/")
                    self.assertEqual(r_html.status_code, 200)
                    self.assertIn("<title>ATOM Alphas</title>", r_html.text)

                    r_super = client.post(
                        "/api/super-lab/tasks",
                        headers={"x-harness-client": "1"},
                        json={
                            "region": "USA",
                            "delay": 1,
                            "universe": "TOP3000",
                            "neutralization": "INDUSTRY",
                        },
                    )
                    self.assertEqual(r_super.status_code, 422)

    def test_harness_import_copies_only_healthy_keys_and_credentials(self) -> None:
        async def run_check() -> None:
            with tempfile.TemporaryDirectory() as src_tmp, tempfile.TemporaryDirectory() as dst_tmp:
                src_dir, dst_dir = Path(src_tmp), Path(dst_tmp)
                src_db = Database(src_dir / "harness.db")
                dst_db = Database(dst_dir / "harness.db")
                src_sealer = Sealer(src_dir / "key")
                dst_sealer = Sealer(dst_dir / "key")
                await src_db.create_all()
                await dst_db.create_all()
                try:
                    async with src_db.session() as s:
                        cred = Credential(
                            email="user@example.com",
                            password_sealed=src_sealer.seal("secret-pw", context=PASSWORD_CONTEXT),
                        )
                        s.add(cred)
                        await s.flush()
                        s.add(
                            BrainSessionRow(
                                credential_id=cred.id,
                                cookies_sealed=src_sealer.seal('[{"name":"sid","value":"abc"}]', context=COOKIE_CONTEXT),
                                permissions=["MULTI_SIMULATION"],
                            )
                        )
                        s.add(
                            ApiKey(
                                label="Good",
                                provider="google",
                                key_sealed=src_sealer.seal("good-key", context=KEY_CONTEXT),
                                hint="good...key",
                                fingerprint="fp-good",
                                enabled=True,
                                last_error=None,
                            )
                        )
                        s.add(
                            ApiKey(
                                label="Bad",
                                provider="google",
                                key_sealed=src_sealer.seal("bad-key", context=KEY_CONTEXT),
                                hint="bad...key",
                                fingerprint="fp-bad",
                                enabled=True,
                                last_error="HTTP 429 limit: 0",
                            )
                        )
                        s.add(
                            LLMModel(
                                provider="google",
                                model="gemini-2.5-flash",
                                requests_per_minute=10,
                                requests_per_day=250,
                            )
                        )
                        s.add(MetadataCache(key="settings_schema", value={"region": {"choices": []}}))
                        await s.commit()

                    counts = await import_from_harness(src_dir, dst_db, dst_sealer)
                    self.assertEqual(counts, {"credentials": 1, "sessions": 1, "keys": 1, "models": 1, "metadata": 1})
                    async with dst_db.session() as ds:
                        from sqlalchemy import select
                        k = (await ds.scalars(select(ApiKey))).all()
                        self.assertEqual([row.label for row in k], ["Good"])
                        self.assertEqual(dst_sealer.open(k[0].key_sealed, context=KEY_CONTEXT), "good-key")
                finally:
                    await src_db.dispose()
                    await dst_db.dispose()

        asyncio.run(run_check())


if __name__ == "__main__":
    unittest.main()
