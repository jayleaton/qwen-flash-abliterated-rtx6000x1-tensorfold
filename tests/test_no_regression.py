"""Tests for the no_regression gate in recipe bench (medians, per-arm spread noise band, outlier reporting)."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from recipe_kit import cli, manifest, regression
from stand_in import SINGLE, single_engine
from tensorfold_testkit import receipt


def _bench_doc(hw: str, means: dict[str, float], target: str = "default", samples: list[dict] | None = None) -> dict:
    return {
        "schema": 1,
        "kind": "bench",
        "testkit": "0.5.13",
        "kit": "a" * 40,
        "dev": False,
        "recipe": "example-single",
        "hardware": hw,
        "written": "2026-12-01T00:00:00Z",
        "arms": {target: {}},
        "order": [s["arm"] for s in samples] if samples else [target],
        "cells": list(means),
        "samples": samples or [],
        "verdict": {"a": target, "b": target, "verdict": "no difference", "means": {target: means}},
    }


def _fake_run_result(a: str, b: str, means: dict[str, float], samples: list[dict] | None = None) -> dict:
    return {
        "arms": {a: {"tp": 1, "pp": 1}, b: {"tp": 1, "pp": 1}},
        "order": [s["arm"] for s in samples] if samples else [a, b, b, a],
        "cells": list(means),
        "bar": 0.03,
        "samples": samples or [],
        "verdict": {
            "a": a,
            "b": b,
            "bar": 0.03,
            "verdict": "no difference",
            "quick": False,
            "primary": next(iter(means)),
            "means": {a: means, b: means},
            "change": {c: 0.0 for c in means},
            "control": None,
            "control_drift": {},
            "problems": [],
        },
        "seconds": 1.0,
    }


def _abba_doc(samples: list[dict], a: str = "main", b: str = "pr", bar: float = 0.03) -> dict:
    cells = list(dict.fromkeys(c for s in samples for c in s["metrics"]))
    means = {}
    for arm in (a, b):
        arm_samples = [s["metrics"] for s in samples if s["arm"] == arm]
        means[arm] = {c: sum(m[c] for m in arm_samples) / len(arm_samples) for c in cells}
    return {
        "hardware": "rtx6000x1",
        "arms": {a: {}, b: {}},
        "order": [s["arm"] for s in samples],
        "cells": cells,
        "bar": bar,
        "samples": samples,
        "verdict": {
            "a": a,
            "b": b,
            "bar": bar,
            "verdict": "worse",
            "means": means,
            "change": {c: means[b][c] / means[a][c] - 1.0 for c in cells},
        },
    }


class NoRegressionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_evaluate_passes_within_noise_band_and_fails_beyond(self):
        base_doc = _bench_doc("rtx6000x2", {"decode.code.x1": 250.0, "cold.8192": 14000.0})
        ok_res = _fake_run_result("base", "fast", {"decode.code.x1": 245.0, "cold.8192": 14500.0})
        gate_ok = regression.evaluate(ok_res, "fast", "rtx6000x2", 0.03, "origin/main", "receipt.json", base_doc)
        self.assertTrue(gate_ok["passed"])
        self.assertEqual(gate_ok["status"], "pass")
        self.assertEqual(gate_ok["statistic"], "median")
        self.assertIn("PASS", regression.summary(gate_ok))

        bad_res = _fake_run_result("base", "fast", {"decode.code.x1": 230.0, "cold.8192": 14500.0})
        gate_bad = regression.evaluate(bad_res, "fast", "rtx6000x2", 0.03, "origin/main", "receipt.json", base_doc)
        self.assertFalse(gate_bad["passed"])
        self.assertEqual(gate_bad["status"], "fail")
        self.assertEqual(len(gate_bad["regressions"]), 1)
        self.assertIn("decode.code.x1", gate_bad["regressions"][0])
        self.assertIn("FAIL", regression.summary(gate_bad))

    def test_single_host_outlier_uses_median_and_reports_excluded_cells(self):
        # Mirrors #49 ABBA host interference: cell 2 pr drops to 120 tok/s while other 3 pr cells are ~232.
        samples = [
            {
                "arm": "main",
                "salt": "s-01",
                "metrics": {"decode.code.x1": 232.2, "decode.chat.x16": 648.3, "cold.8192": 7745.0},
            },
            {
                "arm": "pr",
                "salt": "s-02",
                "metrics": {"decode.code.x1": 120.0, "decode.chat.x16": 980.8, "cold.8192": 5726.0},
            },
            {
                "arm": "pr",
                "salt": "s-03",
                "metrics": {"decode.code.x1": 231.6, "decode.chat.x16": 979.6, "cold.8192": 7861.0},
            },
            {
                "arm": "main",
                "salt": "s-04",
                "metrics": {"decode.code.x1": 232.9, "decode.chat.x16": 978.6, "cold.8192": 7866.0},
            },
            {
                "arm": "main",
                "salt": "s-05",
                "metrics": {"decode.code.x1": 231.6, "decode.chat.x16": 978.3, "cold.8192": 7862.0},
            },
            {
                "arm": "pr",
                "salt": "s-06",
                "metrics": {"decode.code.x1": 232.0, "decode.chat.x16": 979.5, "cold.8192": 7932.0},
            },
            {
                "arm": "pr",
                "salt": "s-07",
                "metrics": {"decode.code.x1": 231.8, "decode.chat.x16": 981.5, "cold.8192": 7903.0},
            },
            {
                "arm": "main",
                "salt": "s-08",
                "metrics": {"decode.code.x1": 231.8, "decode.chat.x16": 980.6, "cold.8192": 7863.0},
            },
        ]
        doc = _abba_doc(samples)
        # Means would have called decode.code.x1 -12.2% ("worse").
        self.assertLess(doc["verdict"]["change"]["decode.code.x1"], -0.10)
        gate = regression.evaluate_abba(doc, hardware_name="rtx6000x1")
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["status"], "pass")
        self.assertAlmostEqual(gate["cells"]["decode.code.x1"]["current"], 231.8, places=1)
        self.assertAlmostEqual(gate["cells"]["decode.code.x1"]["base"], 232.0, places=1)
        self.assertAlmostEqual(gate["cells"]["decode.chat.x16"]["base"], 978.6, places=1)
        self.assertAlmostEqual(gate["cells"]["cold.8192"]["current"], 7903.0, places=1)
        # Normal 1.5% jitter on main cold.8192 (7745 vs 7862.5) must NOT be falsely excluded.
        self.assertEqual(gate["cells"]["cold.8192"]["base_samples"], 4)
        # Outliers must be explicitly reported, never dropped silently.
        excluded = {(o["arm"], o["sample_index"], o["cell"]) for o in gate["excluded_outliers"]}
        self.assertEqual(
            excluded,
            {
                ("pr", 2, "decode.code.x1"),
                ("main", 1, "decode.chat.x16"),
                ("pr", 2, "cold.8192"),
            },
        )
        line = regression.summary(gate)
        self.assertIn("excluded 3 outlier(s)", line)
        self.assertIn("pr#2 decode.code.x1=120.0", line)
        self.assertIn("main#1 decode.chat.x16=648.3", line)

    def test_noise_band_widens_with_per_arm_spread_and_still_catches_real_regressions(self):
        # Moderate 4% spread on each arm -> noise band ~8%, so a -4.5% median dip stays inside noise.
        noisy_samples = [
            {"arm": "main", "metrics": {"decode.code.x1": 220.0}},
            {"arm": "pr", "metrics": {"decode.code.x1": 210.0}},
            {"arm": "pr", "metrics": {"decode.code.x1": 228.0}},
            {"arm": "main", "metrics": {"decode.code.x1": 240.0}},
        ]
        gate_noisy = regression.evaluate_abba(_abba_doc(noisy_samples), hardware_name="rtx6000x1")
        self.assertTrue(gate_noisy["passed"])
        self.assertGreater(gate_noisy["cells"]["decode.code.x1"]["noise_band"], 0.08)

        # Clean arms with a genuine -5.2% regression MUST fail even with medians.
        regressed_samples = [
            {"arm": "main", "metrics": {"decode.code.x1": 232.0}},
            {"arm": "pr", "metrics": {"decode.code.x1": 220.0}},
            {"arm": "pr", "metrics": {"decode.code.x1": 219.8}},
            {"arm": "main", "metrics": {"decode.code.x1": 232.2}},
            {"arm": "main", "metrics": {"decode.code.x1": 231.9}},
            {"arm": "pr", "metrics": {"decode.code.x1": 220.2}},
            {"arm": "pr", "metrics": {"decode.code.x1": 220.1}},
            {"arm": "main", "metrics": {"decode.code.x1": 232.1}},
        ]
        gate_fail = regression.evaluate_abba(_abba_doc(regressed_samples), hardware_name="rtx6000x1")
        self.assertFalse(gate_fail["passed"])
        self.assertEqual(gate_fail["status"], "fail")
        self.assertEqual(gate_fail["excluded_outliers"], [])
        self.assertAlmostEqual(gate_fail["cells"]["decode.code.x1"]["noise_band"], 0.03, places=4)

    def test_cross_receipt_comparison_uses_medians_and_reports_outliers(self):
        base_samples = [
            {"arm": "default", "salt": "b-1", "metrics": {"decode.code.x1": 232.0}},
            {"arm": "default", "salt": "b-2", "metrics": {"decode.code.x1": 232.4}},
            {"arm": "default", "salt": "b-3", "metrics": {"decode.code.x1": 231.8}},
            {"arm": "default", "salt": "b-4", "metrics": {"decode.code.x1": 232.2}},
        ]
        cur_samples = [
            {"arm": "default", "salt": "c-1", "metrics": {"decode.code.x1": 120.0}},
            {"arm": "default", "salt": "c-2", "metrics": {"decode.code.x1": 232.1}},
            {"arm": "default", "salt": "c-3", "metrics": {"decode.code.x1": 232.3}},
            {"arm": "default", "salt": "c-4", "metrics": {"decode.code.x1": 231.9}},
        ]
        base_doc = _bench_doc("rtx6000x1", {"decode.code.x1": 232.1}, samples=base_samples)
        cur_res = _fake_run_result("default", "default", {"decode.code.x1": 204.1}, samples=cur_samples)
        gate = regression.evaluate(cur_res, "default", "rtx6000x1", 0.03, "origin/main", "bench.json", base_doc)
        self.assertTrue(gate["passed"])
        self.assertEqual(len(gate["excluded_outliers"]), 1)
        self.assertEqual(gate["excluded_outliers"][0]["sample_index"], 1)
        self.assertEqual(gate["excluded_outliers"][0]["value"], 120.0)

    def test_discovers_base_branch_receipt_for_same_hardware_key(self):
        repo = self.base / "repo"
        shutil.copytree(SINGLE, repo / "recipe")
        rdir = repo / "recipe" / "receipts"
        (rdir / "gb10x1").mkdir(parents=True)
        (rdir / "rtx6000x2").mkdir(parents=True)
        (rdir / "gb10x1" / "bench-receipt.json").write_text(json.dumps(_bench_doc("gb10x1", {"decode.code.x1": 50.0})))
        (rdir / "rtx6000x2" / "bench-receipt.json").write_text(
            json.dumps(_bench_doc("rtx6000x2", {"decode.code.x1": 260.0, "cold.1024": 10000.0}))
        )
        git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
        git("init", "-b", "main")
        git("config", "user.name", "Test User")
        git("config", "user.email", "test@users.noreply.github.com")
        git("add", ".")
        git("commit", "-m", "base receipts")
        git("checkout", "-b", "topic")
        # Remove the working-tree receipt on topic so discovery must read it from the base branch.
        (rdir / "rtx6000x2" / "bench-receipt.json").unlink()

        recipe = manifest.load(repo / "recipe")
        ref, rel_path, doc = regression.find_base_receipt(recipe, "rtx6000x2")
        self.assertEqual(ref, "main")
        self.assertEqual(rel_path, "recipe/receipts/rtx6000x2/bench-receipt.json")
        self.assertEqual(doc["hardware"], "rtx6000x2")

        _, none_path, none_doc = regression.find_base_receipt(recipe, "r9700x1")
        self.assertIsNone(none_path)
        self.assertIsNone(none_doc)

    def test_cli_bench_exits_nonzero_on_regression_and_stamps_receipt(self):
        engine = single_engine(self.base)
        base_path = self.base / "base-bench.json"
        base_path.write_text(json.dumps(_bench_doc("rtx6000x2", {"decode.code.x1": 250.0, "cold.1024": 10000.0})))

        bad = _fake_run_result("base", "fast", {"decode.code.x1": 200.0, "cold.1024": 10500.0})
        out_dir = self.base / "out-bad"
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch("recipe_kit.bench.run", return_value=bad),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = cli.main(
                [
                    "bench",
                    "--recipe",
                    str(SINGLE),
                    "--kit-dev",
                    "base",
                    "fast",
                    str(engine),
                    "--mock",
                    "--base-receipt",
                    str(base_path),
                    "--out",
                    str(out_dir),
                ]
            )
        self.assertEqual(code, 1, err.getvalue())
        self.assertIn("no_regression: FAIL", out.getvalue())
        doc = receipt.verify(out_dir / "receipt.json")
        self.assertFalse(doc["no_regression"]["passed"])
        self.assertEqual(doc["no_regression"]["base_receipt"], "base-bench.json")

        good = _fake_run_result("base", "fast", {"decode.code.x1": 255.0, "cold.1024": 10500.0})
        out_good = self.base / "out-good"
        out2, err2 = io.StringIO(), io.StringIO()
        with (
            mock.patch("recipe_kit.bench.run", return_value=good),
            contextlib.redirect_stdout(out2),
            contextlib.redirect_stderr(err2),
        ):
            code2 = cli.main(
                [
                    "bench",
                    "--recipe",
                    str(SINGLE),
                    "--kit-dev",
                    "base",
                    "fast",
                    str(engine),
                    "--mock",
                    "--base-receipt",
                    str(base_path),
                    "--out",
                    str(out_good),
                ]
            )
        self.assertEqual(code2, 0, err2.getvalue())
        self.assertIn("no_regression: PASS", out2.getvalue())
        doc2 = receipt.verify(out_good / "receipt.json")
        self.assertTrue(doc2["no_regression"]["passed"])


if __name__ == "__main__":
    unittest.main()
