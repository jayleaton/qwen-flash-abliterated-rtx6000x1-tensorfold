"""recipe results: README results tables are generated strictly from verified receipts stamped with machine facts."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from recipe_kit import bench, cli, hardware, manifest, results
from stand_in import SINGLE
from tensorfold_testkit import receipt


class ResultsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.rdir = self.base / "receipts"
        self.rdir.mkdir()
        self.recipe = manifest.load(SINGLE)
        self.spec = self.recipe.engine(None)
        self.hw = hardware.load(self.recipe.hardware)

    def tearDown(self):
        self.tmp.cleanup()

    def write_receipts(self) -> tuple[Path, Path]:
        probe = lambda: {  # noqa: E731
            "gpu_sku": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "gpu_count": 2,
            "power_cap_w": 600.0,
            "card_topology": "NODE",
            "arch": "x86_64",
        }
        head = bench.head(self.recipe, "a" * 40, self.spec, self.hw, tp=2, pp=1, mock=False, probe=probe)
        b_path = receipt.write(
            self.rdir / "bench-tp2.json",
            "bench",
            head,
            {
                "arms": {"default": {}, "fast": {}},
                "order": ["default", "fast", "fast", "default"],
                "cells": ["decode.code.x1", "cold.8192"],
                "samples": [],
                "verdict": {
                    "a": "default",
                    "b": "fast",
                    "verdict": "better",
                    "means": {
                        "default": {"decode.code.x1": 250.0, "cold.8192": 14000.0},
                        "fast": {"decode.code.x1": 265.0, "cold.8192": 15820.0},
                    },
                },
            },
        )
        s_path = receipt.write(
            self.rdir / "soak-tp2.json",
            "soak",
            head,
            {
                "arm": {"target": "default"},
                "soak": {"requests": 100, "errors": 0},
                "verdict": {"verdict": "STABLE", "summary": "STABLE: 6 probes, 100 requests"},
            },
        )
        return b_path, s_path

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["results", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_generates_writes_and_checks_readme_from_stamped_receipts(self):
        self.write_receipts()
        readme = self.base / "README.md"
        readme.write_text(f"# Example\n\n{results.START}\nold\n{results.END}\n\nTail.\n")

        code, out, err = self.run_cli(str(self.rdir), "--write", str(readme))
        self.assertEqual(code, 0, err)
        self.assertIn("updated", out)
        text = readme.read_text()
        self.assertIn("2x NVIDIA RTX PRO 6000 Blackwell Server Edition", text)
        self.assertIn("600 W", text)
        self.assertIn("NODE", text)
        self.assertIn("TP=2 PP=1", text)
        self.assertIn("| % of roof |", text)
        self.assertIn("15820.0 (+13.0%)", text)
        self.assertIn("STABLE", text)
        self.assertIn("Tail.", text)

        code_ok, _, err_ok = self.run_cli(str(self.rdir), "--check", str(readme))
        self.assertEqual(code_ok, 0, err_ok)

        # Hand-editing a number without a matching receipt must fail --check
        readme.write_text(text.replace("15820.0", "19999.0"))
        code_bad, _, err_bad = self.run_cli(str(self.rdir), "--check", str(readme))
        self.assertEqual(code_bad, 1)
        self.assertIn("does not match", err_bad)

    def test_single_gpu_run_on_multi_gpu_host_records_one_gpu(self):
        probe = lambda: {  # noqa: E731
            "gpu_sku": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "gpu_count": 2,
            "power_cap_w": 600.0,
            "card_topology": "NODE",
            "arch": "x86_64",
        }
        head = bench.head(self.recipe, "a" * 40, self.spec, self.hw, tp=1, pp=1, mock=False, probe=probe)
        self.assertEqual(head["machine"]["gpu_count"], 1)
        self.assertEqual(head["machine"]["card_topology"], "single")

    def test_receipt_missing_machine_stamp_is_refused(self):
        path = self.rdir / "no-machine.json"
        doc = {
            "schema": 1,
            "kind": "gate",
            "testkit": "0.5.4",
            "kit": "a" * 40,
            "dev": False,
            "recipe": "r",
            "written": "2026-12-01T00:00:00Z",
            "results": [],
        }
        path.write_text(json.dumps(doc))
        code, _, err = self.run_cli(str(path))
        self.assertEqual(code, 2)
        self.assertIn("lacks a machine record", err)


if __name__ == "__main__":
    unittest.main()
