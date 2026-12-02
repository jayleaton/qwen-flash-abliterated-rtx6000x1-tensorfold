"""Tests for the fail-closed no_regression gate in recipe bench."""

from __future__ import annotations

import contextlib
import datetime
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

NOW = datetime.datetime.now(datetime.UTC)
RECENT = (NOW - datetime.timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
STALE = (NOW - datetime.timedelta(days=120)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _arm_cfg(context: int = 32768, parallel: int = 8, cache: str = "32", tp: int = 2, pp: int = 1) -> dict:
    return {
        "tp": tp,
        "pp": pp,
        "ranks": tp * pp,
        "args": ["--context", str(context), "--parallel", str(parallel)],
        "prompt_cache_gib": cache,
    }


def _bench_doc(
    hw: str,
    means: dict[str, float],
    target: str = "default",
    samples: list[dict] | None = None,
    *,
    dev: bool = False,
    mock_run: bool = False,
    written: str = RECENT,
    arm: dict | None = None,
    gpu_count: int | None = None,
) -> dict:
    cfg = arm or _arm_cfg()
    gpus = gpu_count if gpu_count is not None else cfg["ranks"]
    return {
        "schema": 1,
        "kind": "bench",
        "testkit": "0.5.13",
        "kit": "dev:local" if dev else "a" * 40,
        "dev": dev,
        "mock": mock_run,
        "recipe": "example-single",
        "hardware": hw,
        "machine": {
            "gpu_sku": "Example GPU",
            "gpu_count": gpus,
            "card_topology": "NODE",
            "tp": cfg["tp"],
            "pp": cfg["pp"],
        },
        "written": written,
        "arms": {target: cfg},
        "order": [s["arm"] for s in samples] if samples else [target],
        "cells": list(means),
        "samples": samples or [],
        "verdict": {"a": target, "b": target, "verdict": "no difference", "means": {target: means}},
    }


def _fake_run_result(
    a: str,
    b: str,
    means: dict[str, float],
    samples: list[dict] | None = None,
    *,
    arm_a: dict | None = None,
    arm_b: dict | None = None,
    gpu_count: int | None = None,
) -> dict:
    ca = arm_a or _arm_cfg()
    cb = arm_b or _arm_cfg()
    gpus = gpu_count if gpu_count is not None else max(ca["ranks"], cb["ranks"])
    return {
        "mock": False,
        "dev": False,
        "kit": "a" * 40,
        "machine": {
            "gpu_sku": "Example GPU",
            "gpu_count": gpus,
            "card_topology": "NODE",
            "tp": cb["tp"],
            "pp": cb["pp"],
        },
        "arms": {a: ca, b: cb},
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
            "primary": next(iter(means)) if means else None,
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
        "arms": {a: _arm_cfg(tp=1, pp=1), b: _arm_cfg(tp=1, pp=1)},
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

    def _run_cli(self, argv: list[str], run_result: dict, *, real_kit: bool = True) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        probe = {
            "gpu_sku": "Example GPU",
            "gpu_count": 2,
            "power_cap_w": 600.0,
            "card_topology": "NODE",
            "arch": "x86_64",
        }
        patches = [
            mock.patch("recipe_kit.bench.run", return_value=run_result),
            mock.patch("recipe_kit.bench.testkit_gpus.machine_info", return_value=probe),
            mock.patch("recipe_kit.cli._findings", return_value=[]),
        ]
        if real_kit:
            patches.append(mock.patch("recipe_kit.cli.revision.require", return_value="a" * 40))
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            stack.enter_context(contextlib.redirect_stdout(out))
            stack.enter_context(contextlib.redirect_stderr(err))
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_evaluate_passes_within_noise_band_and_fails_beyond(self):
        base_doc = _bench_doc("rtx6000x2", {"decode.code.x1": 250.0, "cold.8192": 14000.0})
        ok_res = _fake_run_result("base", "fast", {"decode.code.x1": 245.0, "cold.8192": 14500.0})
        gate_ok = regression.evaluate(
            ok_res, "fast", "rtx6000x2", 0.03, "origin/main", "receipt.json", base_doc, now=NOW
        )
        self.assertTrue(gate_ok["passed"])
        self.assertEqual(gate_ok["status"], "pass")
        self.assertEqual(gate_ok["statistic"], "median")
        self.assertIn("PASS", regression.summary(gate_ok))

        bad_res = _fake_run_result("base", "fast", {"decode.code.x1": 230.0, "cold.8192": 14500.0})
        gate_bad = regression.evaluate(
            bad_res, "fast", "rtx6000x2", 0.03, "origin/main", "receipt.json", base_doc, now=NOW
        )
        self.assertFalse(gate_bad["passed"])
        self.assertEqual(gate_bad["status"], "fail")
        self.assertEqual(len(gate_bad["regressions"]), 1)
        self.assertIn("decode.code.x1", gate_bad["regressions"][0])
        self.assertIn("FAIL", regression.summary(gate_bad))

    def test_fail_closed_on_missing_baseline_zero_overlap_and_quick_without_base(self):
        cur = _fake_run_result("base", "fast", {"decode.code.x1": 250.0})
        missing = regression.evaluate(cur, "fast", "rtx6000x2", 0.03, "origin/main", None, None, now=NOW)
        self.assertFalse(missing["passed"])
        self.assertEqual(missing["status"], "fail")
        self.assertIn("no base bench receipt", missing["reason"])

        empty_base = _bench_doc("rtx6000x2", {})
        no_overlap = regression.evaluate(cur, "fast", "rtx6000x2", 0.03, "origin/main", "b.json", empty_base, now=NOW)
        self.assertFalse(no_overlap["passed"])
        self.assertEqual(no_overlap["status"], "fail")
        self.assertIn("no overlapping", no_overlap["reason"])

        engine = single_engine(self.base)
        out_dir = self.base / "out-quick"
        code, stdout, stderr = self._run_cli(
            ["bench", "--recipe", str(SINGLE), "base", "fast", str(engine), "--quick", "--out", str(out_dir)],
            cur,
        )
        self.assertEqual(code, 1, stderr)
        self.assertIn("no_regression: FAIL", stdout)
        doc = receipt.verify(out_dir / "receipt.json")
        self.assertFalse(doc["no_regression"]["passed"])
        self.assertIn("--quick", doc["no_regression"]["reason"])

    def test_missing_baseline_cell_in_pr_fails(self):
        base_doc = _bench_doc("rtx6000x2", {"decode.code.x1": 250.0, "cold.8192": 14000.0})
        pr_res = _fake_run_result("base", "fast", {"decode.code.x1": 260.0})
        gate = regression.evaluate(pr_res, "fast", "rtx6000x2", 0.03, "origin/main", "base.json", base_doc, now=NOW)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["status"], "fail")
        self.assertTrue(gate["cells"]["cold.8192"]["missing"])
        self.assertTrue(any("cold.8192: missing" in r for r in gate["regressions"]))

    def test_rejects_mock_and_dev_receipts_on_base_and_current(self):
        base_ok = _bench_doc("rtx6000x2", {"decode.code.x1": 250.0})
        cur_ok = _fake_run_result("base", "fast", {"decode.code.x1": 255.0})

        base_mock = _bench_doc("rtx6000x2", {"decode.code.x1": 250.0}, mock_run=True)
        g_bm = regression.evaluate(cur_ok, "fast", "rtx6000x2", 0.03, None, "b.json", base_mock, now=NOW)
        self.assertFalse(g_bm["passed"])
        self.assertIn("mock", g_bm["reason"])

        base_dev = _bench_doc("rtx6000x2", {"decode.code.x1": 250.0}, dev=True)
        g_bd = regression.evaluate(cur_ok, "fast", "rtx6000x2", 0.03, None, "b.json", base_dev, now=NOW)
        self.assertFalse(g_bd["passed"])
        self.assertIn("dev", g_bd["reason"])

        engine = single_engine(self.base)
        base_path = self.base / "base.json"
        base_path.write_text(json.dumps(base_ok))
        for flag, tag in (("--mock", "mock"), ("--kit-dev", "dev")):
            out_dir = self.base / f"out-{tag}"
            argv = ["bench", "--recipe", str(SINGLE), "base", "fast", str(engine), "--base-receipt", str(base_path)]
            argv += ["--out", str(out_dir), flag]
            code, stdout, stderr = self._run_cli(argv, cur_ok, real_kit=flag != "--kit-dev")
            self.assertEqual(code, 1, stderr)
            self.assertIn("no_regression: FAIL", stdout)
            doc = receipt.verify(out_dir / "receipt.json")
            self.assertFalse(doc["no_regression"]["passed"])
            self.assertIn(tag, doc["no_regression"]["reason"])

    def test_rejects_config_mismatch_staleness_unequal_and_falsy_hardware(self):
        base_ok = _bench_doc("rtx6000x2", {"decode.code.x1": 250.0})
        cur_ok = _fake_run_result("base", "fast", {"decode.code.x1": 255.0})

        for label, bad_arm, bad_gpus in (
            ("context", _arm_cfg(context=16384), None),
            ("parallel", _arm_cfg(parallel=16), None),
            ("prompt_cache_gib", _arm_cfg(cache="16"), None),
            ("tp", _arm_cfg(tp=1, pp=2), None),
            ("pp", _arm_cfg(tp=2, pp=2), None),
            ("gpu_count", _arm_cfg(), 1),
        ):
            with self.subTest(config=label):
                cur_bad = _fake_run_result("base", "fast", {"decode.code.x1": 255.0}, arm_b=bad_arm, gpu_count=bad_gpus)
                gate = regression.evaluate(cur_bad, "fast", "rtx6000x2", 0.03, None, "b.json", base_ok, now=NOW)
                self.assertFalse(gate["passed"])
                self.assertIn(label, gate["reason"])

        stale_base = _bench_doc("rtx6000x2", {"decode.code.x1": 250.0}, written=STALE)
        g_stale = regression.evaluate(cur_ok, "fast", "rtx6000x2", 0.03, None, "b.json", stale_base, now=NOW)
        self.assertFalse(g_stale["passed"])
        self.assertIn("stale", g_stale["reason"])

        no_ts_base = {**base_ok, "written": ""}
        g_nots = regression.evaluate(cur_ok, "fast", "rtx6000x2", 0.03, None, "b.json", no_ts_base, now=NOW)
        self.assertFalse(g_nots["passed"])
        self.assertIn("written", g_nots["reason"])

        base_unequal = _bench_doc(
            "rtx6000x2",
            {"decode.code.x1": 250.0},
            samples=[{"arm": "default", "metrics": {"decode.code.x1": 250.0}, "unequal": 1}],
        )
        g_buneq = regression.evaluate(cur_ok, "fast", "rtx6000x2", 0.03, None, "b.json", base_unequal, now=NOW)
        self.assertFalse(g_buneq["passed"])
        self.assertIn("unequal=1", g_buneq["reason"])

        cur_unequal = _fake_run_result(
            "base",
            "fast",
            {"decode.code.x1": 255.0},
            samples=[{"arm": "fast", "metrics": {"decode.code.x1": 255.0}, "unequal": 2}],
        )
        g_uneq = regression.evaluate(cur_unequal, "fast", "rtx6000x2", 0.03, None, "b.json", base_ok, now=NOW)
        self.assertFalse(g_uneq["passed"])
        self.assertIn("unequal=2", g_uneq["reason"])

        for bad_hw in ("", None):
            falsy_base = {**base_ok, "hardware": bad_hw}
            with self.assertRaises(manifest.ManifestError):
                regression._require_bench_hw(falsy_base, "rtx6000x2", "base.json")
            g_hw = regression.evaluate(cur_ok, "fast", "rtx6000x2", 0.03, None, "b.json", falsy_base, now=NOW)
            self.assertFalse(g_hw["passed"])
            self.assertIn("hardware", g_hw["reason"])

        missing_cfg_base = _bench_doc("rtx6000x2", {"decode.code.x1": 250.0}, arm={"tp": 2, "pp": 1, "ranks": 2})
        g_mcfg = regression.evaluate(cur_ok, "fast", "rtx6000x2", 0.03, None, "b.json", missing_cfg_base, now=NOW)
        self.assertFalse(g_mcfg["passed"])
        self.assertIn("missing config field", g_mcfg["reason"])

    def test_hard_ceiling_on_bar_and_capped_noise_band(self):
        base_ok = _bench_doc("rtx6000x2", {"decode.code.x1": 250.0})
        cur_ok = _fake_run_result("base", "fast", {"decode.code.x1": 245.0})
        for bad_bar in (0.0, -0.01, 0.06, 0.25):
            gate = regression.evaluate(cur_ok, "fast", "rtx6000x2", bad_bar, None, "b.json", base_ok, now=NOW)
            self.assertFalse(gate["passed"])
            self.assertIn("bar", gate["reason"])

        # Wildly noisy current arm (40% spread) on a clean base must NOT widen noise band past MAX_ARM_SPREAD (5%).
        clean_base = [
            {"arm": "main", "metrics": {"decode.code.x1": 250.0}},
            {"arm": "main", "metrics": {"decode.code.x1": 250.0}},
            {"arm": "main", "metrics": {"decode.code.x1": 250.0}},
            {"arm": "main", "metrics": {"decode.code.x1": 250.0}},
        ]
        wild_pr = [
            {"arm": "pr", "metrics": {"decode.code.x1": 150.0}},
            {"arm": "pr", "metrics": {"decode.code.x1": 220.0}},
            {"arm": "pr", "metrics": {"decode.code.x1": 220.0}},
            {"arm": "pr", "metrics": {"decode.code.x1": 310.0}},
        ]
        gate_cap = regression.evaluate_abba(_abba_doc(clean_base + wild_pr), hardware_name="rtx6000x1")
        self.assertFalse(gate_cap["passed"])
        self.assertLessEqual(gate_cap["cells"]["decode.code.x1"]["noise_band"], regression.MAX_ARM_SPREAD)

    def test_gpu_count_computed_from_all_arms_not_only_arm_a(self):
        engine = single_engine(self.base)
        arm_1gpu = _arm_cfg(tp=1, pp=1)
        arm_2gpu = _arm_cfg(tp=2, pp=1)
        base_doc = _bench_doc("rtx6000x2", {"decode.code.x1": 250.0}, arm=arm_2gpu, gpu_count=2)
        base_path = self.base / "base-2gpu.json"
        base_path.write_text(json.dumps(base_doc))
        run_res = _fake_run_result("base", "fast", {"decode.code.x1": 255.0}, arm_a=arm_1gpu, arm_b=arm_2gpu)
        out_dir = self.base / "out-gpus"
        code, _, stderr = self._run_cli(
            [
                "bench",
                "--recipe",
                str(SINGLE),
                "base",
                "fast",
                str(engine),
                "--base-receipt",
                str(base_path),
                "--out",
                str(out_dir),
            ],
            run_res,
        )
        self.assertEqual(code, 0, stderr)
        doc = receipt.verify(out_dir / "receipt.json")
        self.assertEqual(doc["machine"]["gpu_count"], 2)
        self.assertTrue(doc["no_regression"]["passed"])

    def test_single_host_outlier_uses_median_and_reports_excluded_cells(self):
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
        self.assertLess(doc["verdict"]["change"]["decode.code.x1"], -0.10)
        gate = regression.evaluate_abba(doc, hardware_name="rtx6000x1")
        self.assertTrue(gate["passed"])
        self.assertAlmostEqual(gate["cells"]["decode.code.x1"]["current"], 231.8, places=1)
        self.assertAlmostEqual(gate["cells"]["decode.code.x1"]["base"], 232.0, places=1)
        self.assertEqual(gate["cells"]["cold.8192"]["base_samples"], 4)
        excluded = {(o["arm"], o["sample_index"], o["cell"]) for o in gate["excluded_outliers"]}
        self.assertEqual(
            excluded,
            {("pr", 2, "decode.code.x1"), ("main", 1, "decode.chat.x16"), ("pr", 2, "cold.8192")},
        )
        line = regression.summary(gate)
        self.assertIn("excluded 3 outlier(s)", line)
        self.assertIn("pr#2 decode.code.x1=120.0", line)

    def test_noise_band_widens_within_cap_and_catches_real_regressions(self):
        noisy = [
            {"arm": "main", "metrics": {"decode.code.x1": 220.0}},
            {"arm": "pr", "metrics": {"decode.code.x1": 210.0}},
            {"arm": "pr", "metrics": {"decode.code.x1": 228.0}},
            {"arm": "main", "metrics": {"decode.code.x1": 240.0}},
        ]
        gate_noisy = regression.evaluate_abba(_abba_doc(noisy), hardware_name="rtx6000x1")
        self.assertTrue(gate_noisy["passed"])
        self.assertGreater(gate_noisy["cells"]["decode.code.x1"]["noise_band"], 0.08)
        self.assertLessEqual(gate_noisy["cells"]["decode.code.x1"]["noise_band"], regression.MAX_NOISE_BAND)

        regressed = [
            {"arm": "main", "metrics": {"decode.code.x1": 232.0}},
            {"arm": "pr", "metrics": {"decode.code.x1": 220.0}},
            {"arm": "pr", "metrics": {"decode.code.x1": 219.8}},
            {"arm": "main", "metrics": {"decode.code.x1": 232.2}},
            {"arm": "main", "metrics": {"decode.code.x1": 231.9}},
            {"arm": "pr", "metrics": {"decode.code.x1": 220.2}},
            {"arm": "pr", "metrics": {"decode.code.x1": 220.1}},
            {"arm": "main", "metrics": {"decode.code.x1": 232.1}},
        ]
        gate_fail = regression.evaluate_abba(_abba_doc(regressed), hardware_name="rtx6000x1")
        self.assertFalse(gate_fail["passed"])
        self.assertAlmostEqual(gate_fail["cells"]["decode.code.x1"]["noise_band"], 0.03, places=4)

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
        (rdir / "rtx6000x2" / "bench-receipt.json").unlink()

        recipe = manifest.load(repo / "recipe")
        ref, rel_path, doc = regression.find_base_receipt(recipe, "rtx6000x2")
        self.assertEqual(ref, "main")
        self.assertEqual(rel_path, "recipe/receipts/rtx6000x2/bench-receipt.json")
        self.assertEqual(doc["hardware"], "rtx6000x2")

        _, none_path, none_doc = regression.find_base_receipt(recipe, "r9700x1")
        self.assertIsNone(none_path)
        self.assertIsNone(none_doc)

    def test_cli_bench_exits_nonzero_on_regression_and_zero_on_clean_non_dev_run(self):
        engine = single_engine(self.base)
        base_path = self.base / "base-bench.json"
        base_path.write_text(json.dumps(_bench_doc("rtx6000x2", {"decode.code.x1": 250.0, "cold.1024": 10000.0})))

        bad = _fake_run_result("base", "fast", {"decode.code.x1": 200.0, "cold.1024": 10500.0})
        out_bad = self.base / "out-bad"
        code, stdout, stderr = self._run_cli(
            [
                "bench",
                "--recipe",
                str(SINGLE),
                "base",
                "fast",
                str(engine),
                "--base-receipt",
                str(base_path),
                "--out",
                str(out_bad),
            ],
            bad,
        )
        self.assertEqual(code, 1, stderr)
        self.assertIn("no_regression: FAIL", stdout)
        self.assertFalse(receipt.verify(out_bad / "receipt.json")["no_regression"]["passed"])

        good = _fake_run_result("base", "fast", {"decode.code.x1": 255.0, "cold.1024": 10500.0})
        out_good = self.base / "out-good"
        code2, stdout2, stderr2 = self._run_cli(
            [
                "bench",
                "--recipe",
                str(SINGLE),
                "base",
                "fast",
                str(engine),
                "--base-receipt",
                str(base_path),
                "--out",
                str(out_good),
            ],
            good,
        )
        self.assertEqual(code2, 0, stderr2)
        self.assertIn("no_regression: PASS", stdout2)
        self.assertTrue(receipt.verify(out_good / "receipt.json")["no_regression"]["passed"])


if __name__ == "__main__":
    unittest.main()
