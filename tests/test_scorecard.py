"""recipe scorecard: the shared sets scored on the stand-in, a bench receipt's speed, and the card in recipe results."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from recipe_kit import bench, cli, hardware, manifest
from stand_in import SINGLE
from tensorfold_testkit import receipt


class Scorecard(unittest.TestCase):
    def run_cli(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main(list(argv))
        return code, out.getvalue()

    def test_a_card_scores_the_shared_sets_with_the_benchs_speed_and_renders_in_results(self):
        recipe = manifest.load(SINGLE)
        head = bench.head(recipe, "a" * 40, recipe.engine(None), hardware.load(recipe.hardware), mock=True)
        means = {"base": {"decode.code.x1": 50.0, "cold.8192": 4096.0}, "fast": {"decode.code.x1": 55.0}}
        body = {"arms": {}, "order": [], "cells": list(means["base"]), "samples": []}
        body["verdict"] = {"a": "base", "b": "fast", "verdict": "better", "means": means}
        with tempfile.TemporaryDirectory() as tmp:
            bench_path = receipt.write(Path(tmp) / "bench.json", "bench", head, body)
            card_path, red_path = Path(tmp) / "cards" / "card.json", Path(tmp) / "red.json"
            card_path.parent.mkdir()
            argv = ["scorecard", "--recipe", str(SINGLE), "--kit-dev", "--mock", "--bench", str(bench_path)]
            code, out = self.run_cli(*argv, "--receipt", str(card_path))
            red, red_out = self.run_cli(*argv, "--fault", "fabricate", "--receipt", str(red_path))
            card = receipt.verify(card_path)
            _, table = self.run_cli("results", str(card_path.parent))
        self.assertEqual(code, 0, out)
        self.assertIn("grounded  right 17/17, fabricated 0/13, abstained 0/17", out)
        self.assertIn("tools     8/8 chains", out)
        self.assertIn("mmlu200   200/200 right", out)
        self.assertIn("decode.code.x1 50.0 tok/s, 20.0 ms/token", out)
        self.assertIn("cold.8192 4096.0 tok/s, time to first token 2.0 s", out)
        self.assertEqual((card["kind"], card["target"], card["quality"]["mmlu"]["right"]), ("scorecard", "base", 200))
        self.assertEqual(red, 1, red_out)
        self.assertIn("fabricated 13/13", red_out)
        self.assertIn(
            "| `base` (dev) | 17/17 | 0/13 | 0/17 | 8/8 | 200/200 | 50.0 | 20.0 | 4096.0 | 2.0 | - | - |", table
        )

    def test_a_seesabench_csv_joins_the_card_and_the_runner_needs_a_real_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seesa.csv"
            path.write_text("task,repeat,task_score,category,check,check_score\nt,1,1.0,finance,no-fabrication,1.0\n")
            argv = ["scorecard", "--recipe", str(SINGLE), "--kit-dev", "--mock"]
            code, out = self.run_cli(*argv, "--seesa-csv", str(path))
            refused, why = self.run_cli(*argv, "--seesa-runner", "runner {url} {model} {out}")
        self.assertEqual(code, 0, out)
        self.assertIn("seesa     strict 1.0, hallucination checks 1.0 (1), tool tasks None", out)
        self.assertNotEqual(refused, 0)
        self.assertIn("--seesa-runner runs SeesaBench against a real server, not the stand-in", why)

    def test_a_bench_without_the_target_is_refused(self):
        recipe = manifest.load(SINGLE)
        head = bench.head(recipe, "a" * 40, recipe.engine(None), mock=True)
        body = {"arms": {}, "order": [], "cells": [], "samples": []}
        body["verdict"] = {"a": "x", "b": "y", "verdict": "same", "means": {"x": {}, "y": {}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = receipt.write(Path(tmp) / "bench.json", "bench", head, body)
            code, out = self.run_cli("scorecard", "--recipe", str(SINGLE), "--kit-dev", "--mock", "--bench", str(path))
        self.assertNotEqual(code, 0)
        self.assertIn("the bench receipt has no arm base (it has x, y)", out)


if __name__ == "__main__":
    unittest.main()
