"""Tests for the no_regression gate in recipe bench."""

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


def _bench_doc(hw: str, means: dict[str, float], target: str = "default") -> dict:
    return {
        "schema": 1,
        "kind": "bench",
        "testkit": "0.5.12",
        "kit": "a" * 40,
        "dev": False,
        "recipe": "example-single",
        "hardware": hw,
        "written": "2026-12-01T00:00:00Z",
        "arms": {target: {}},
        "order": [target],
        "cells": list(means),
        "samples": [],
        "verdict": {"a": target, "b": target, "verdict": "no difference", "means": {target: means}},
    }


def _fake_run_result(a: str, b: str, means: dict[str, float]) -> dict:
    return {
        "arms": {a: {"tp": 1, "pp": 1}, b: {"tp": 1, "pp": 1}},
        "order": [a, b, b, a],
        "cells": list(means),
        "bar": 0.03,
        "samples": [],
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
        self.assertIn("PASS", regression.summary(gate_ok))

        bad_res = _fake_run_result("base", "fast", {"decode.code.x1": 230.0, "cold.8192": 14500.0})
        gate_bad = regression.evaluate(bad_res, "fast", "rtx6000x2", 0.03, "origin/main", "receipt.json", base_doc)
        self.assertFalse(gate_bad["passed"])
        self.assertEqual(gate_bad["status"], "fail")
        self.assertEqual(len(gate_bad["regressions"]), 1)
        self.assertIn("decode.code.x1", gate_bad["regressions"][0])
        self.assertIn("FAIL", regression.summary(gate_bad))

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
