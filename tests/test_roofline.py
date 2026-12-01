"""Kit item 13: measured hardware roofline ceilings, roofline-probe, % of roof receipts, and README C13 check."""

import contextlib
import datetime
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from recipe_kit import bench, check, cli, hardware, manifest, model, profiles, results, roofline
from stand_in import SINGLE
from tensorfold_testkit import receipt


class RooflineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_hw(self, name: str, extra: str = "") -> Path:
        hw_dir = self.base / "hardware"
        hw_dir.mkdir(exist_ok=True)
        path = hw_dir / f"{name}.toml"
        path.write_text(
            "[chip]\narch = 120\ngpu = 'sm_120'\nranks = 1\nsku = 'Example GPU'\n\n"
            "[comm]\ntransport = 'none'\n\n"
            "[memory]\nfloor_gib = 4.0\n\n" + extra
        )
        return path

    def test_hardware_roofline_requires_measured_source_and_receipt(self):
        hw_dir = self.base / "hardware"
        self._write_hw(
            "measured-ok",
            '[roofline]\nsource = "measured"\nreceipt = "receipts/roofline.json"\n'
            "fp4_tflops = 2015.0\nfp8_tflops = 1007.0\nbf16_tflops = 504.0\ndram_gbps = 1790.0\nl2_gbps = 6200.0\n",
        )
        hw = hardware.load("measured-ok", hw_dir)
        self.assertEqual(hw.roofline["bf16_tflops"], 504.0)
        self.assertEqual(hw.roofline["dram_gbps"], 1790.0)

        # Spec-sheet numbers must be refused.
        self._write_hw("spec-bad", '[roofline]\nsource = "spec"\nreceipt = "none"\nbf16_tflops = 504.0\n')
        with self.assertRaisesRegex(manifest.ManifestError, 'source must be "measured"'):
            hardware.load("spec-bad", hw_dir)

        # Missing receipt reference must be refused.
        self._write_hw("no-receipt", '[roofline]\nsource = "measured"\nbf16_tflops = 504.0\n')
        with self.assertRaisesRegex(manifest.ManifestError, "receipt must name"):
            hardware.load("no-receipt", hw_dir)

    def test_roofline_probe_mock_writes_verified_receipt_and_updates_hardware_toml(self):
        hw_path = self._write_hw("probed-card")
        rpath = self.base / "receipts" / "roofline-probed-card.json"
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["roofline-probe", "--mock", "--receipt", str(rpath), "--write", str(hw_path)])
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("dram_gbps=1800.0", out.getvalue())

        doc = receipt.verify(rpath)
        self.assertEqual(doc["kind"], "roofline")
        self.assertEqual(doc["ceilings"]["fp4_tflops"], 2000.0)
        self.assertEqual(doc["ceilings"]["dram_gbps"], 1800.0)
        self.assertEqual(doc["ceilings"]["l2_gbps"], 6000.0)

        hw = hardware.load("probed-card", hw_path.parent)
        self.assertEqual(hw.roofline["source"], "measured")
        self.assertEqual(hw.roofline["receipt"], "receipts/roofline-probed-card.json")
        self.assertEqual(hw.roofline["bf16_tflops"], 500.0)

        # Re-running --write replaces [roofline] cleanly without duplicating the table.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code2 = cli.main(["roofline-probe", "--mock", "--receipt", str(rpath), "--write", str(hw_path)])
        self.assertEqual(code2, 0)
        self.assertEqual(hw_path.read_text().count("[roofline]"), 1)

    def test_run_level_and_per_family_roofline_formulas(self):
        # Measured ceilings and 6-family breakdown matching prefill3/ROOFLINE.md (roof/roofline.py).
        hw_roof = {
            "source": "measured",
            "receipt": "receipts/roofline-card.json",
            "fp4_tflops": 1863.1,
            "fp8_tflops": 931.6,
            "bf16_tflops": 465.6,
            "dram_gbps": 1537.7,
            "l2_gbps": 5577.0,
        }
        exacts = model.load(
            {
                "quant": "nvfp4",
                "roofline": {
                    "decode_active_bytes_gb": 10.3,
                    "families": {
                        "dense": {
                            "label": "dense + shared + PLE proj",
                            "flops_per_tok_gflop": 6.006,
                            "precision": "bf16",
                        },
                        "hc": {
                            "label": "hyper-connections",
                            "flops_per_tok_gflop": 1.257,
                            "bytes_per_tok_mb": 8.850,
                            "precision": "bf16",
                        },
                        "experts": {
                            "label": "routed experts",
                            "flops_per_tok_gflop": 4.724,
                            "bytes_per_tok_mb": 8.606,
                            "precision": "fp4",
                        },
                        "attention": {
                            "label": "attention + QSA",
                            "flops_per_tok_gflop": 0.537,
                            "precision": "bf16",
                        },
                        "gdn": {
                            "label": "GDN (chunked WY)",
                            "flops_per_tok_gflop": 0.281,
                            "bytes_per_tok_mb": 1.624,
                            "precision": "bf16",
                        },
                        "router": {
                            "label": "router",
                            "flops_per_tok_gflop": 0.122,
                            "precision": "bf16",
                        },
                    },
                },
            },
            "[model]",
        )
        # Raw families.py labels (dense tiles + shared expert combine into dense) plus router.
        nsys = {
            "dense tiles (qmmf/qmm)": 124.4,
            "shared expert": 20.0,
            "hyper-connection glue": 139.3,
            "routed experts": 79.2,
            "attention": 71.5,
            "GDN chain": 52.6,
            "router": 10.9,
        }
        ev = roofline.evaluate_target(
            {"cold.8192": 13800.0, "decode.code.x1": 95.0},
            hw_roof,
            exacts,
            ranks=1,
            nsys_families=nsys,
            prompt_tokens=8192,
        )
        # Sum of 6 family roofs = 218.9 ms per 8K pass -> at 13800 tok/s (593.6 ms) => 36.9%
        self.assertAlmostEqual(ev["prefill_pct_of_roof"], 36.9, places=1)
        # Decode x1: 95 * 10.3 / 1537.7 * 100 = 63.6%
        self.assertAlmostEqual(ev["decode_x1_pct_of_roof"], 63.6, places=1)

        by_fam = {row["family"]: row for row in ev["families"]}
        self.assertAlmostEqual(by_fam["dense"]["measured_ms"], 144.4, places=1)
        self.assertAlmostEqual(by_fam["dense"]["roof_ms"], 105.67, places=1)
        self.assertEqual(by_fam["dense"]["bound"], "BF16 compute")
        self.assertAlmostEqual(by_fam["dense"]["pct_of_roof"], 73.2, places=1)
        self.assertAlmostEqual(by_fam["hc"]["roof_ms"], 47.15, places=1)
        self.assertEqual(by_fam["hc"]["bound"], "DRAM BW")
        self.assertAlmostEqual(by_fam["hc"]["pct_of_roof"], 33.8, places=1)
        # Routed experts has both FP4 FLOPs (20.8 ms) and DRAM bytes (45.9 ms) -> max picks DRAM BW!
        self.assertAlmostEqual(by_fam["experts"]["roof_ms"], 45.85, places=1)
        self.assertEqual(by_fam["experts"]["bound"], "DRAM BW")
        self.assertAlmostEqual(by_fam["experts"]["pct_of_roof"], 57.9, places=1)
        self.assertAlmostEqual(by_fam["attention"]["roof_ms"], 9.45, places=1)
        self.assertAlmostEqual(by_fam["gdn"]["roof_ms"], 8.65, places=1)
        self.assertEqual(by_fam["gdn"]["bound"], "DRAM BW")
        self.assertAlmostEqual(by_fam["router"]["roof_ms"], 2.15, places=1)

        # Multi-card (ranks=2) halves roof_ms_per_tok / doubles available BW -> halves % of roof at same throughput.
        ev_tp2 = roofline.evaluate_target({"cold.8192": 13800.0, "decode.code.x1": 95.0}, hw_roof, exacts, ranks=2)
        self.assertAlmostEqual(ev_tp2["prefill_pct_of_roof"], 18.4, places=1)
        self.assertAlmostEqual(ev_tp2["decode_x1_pct_of_roof"], 31.8, places=1)

    def test_load_nsys_families_json_today_and_markdown(self):
        jpath = self.base / "nsys.json"
        jpath.write_text(json.dumps({"prompt_tokens": 8192, "target": "fast", "families": {"routed experts": 79.2}}))
        fams, toks, target = roofline.load_nsys_families(jpath)
        self.assertEqual((fams, toks, target), ({"routed experts": 79.2}, 8192, "fast"))

        tpath = self.base / "today.json"
        tpath.write_text(json.dumps({"Example Card": {"8k": {"dense": 144.4, "hc": 139.3, "experts": 79.2}}}))
        tfams, ttoks, _ = roofline.load_nsys_families(tpath)
        self.assertEqual((tfams, ttoks), ({"dense": 144.4, "hc": 139.3, "experts": 79.2}, 8192))

        mpath = self.base / "nsys.md"
        mpath.write_text(
            "# 8192 prefill\n"
            "| family | bound | roof ms | today ms |\n"
            "| --- | --- | ---: | ---: |\n"
            "| routed experts | DRAM | 45.9 | 79.2 |\n"
            "| GDN (chunked WY) | DRAM | 8.7 | 52.6 |\n"
        )
        mfams, mtoks, _ = roofline.load_nsys_families(mpath)
        self.assertEqual(mfams, {"routed experts": 79.2, "GDN (chunked WY)": 52.6})
        self.assertEqual(mtoks, 8192)

    def test_results_renders_pct_of_roof_and_family_table_and_checks_readme_c13(self):
        recipe = manifest.load(SINGLE)
        spec = recipe.engine(None)
        hw = hardware.load(recipe.hardware)
        rdir = self.base / "receipts"
        rdir.mkdir()
        probe = lambda: {  # noqa: E731
            "gpu_sku": "Example GPU",
            "gpu_count": 1,
            "power_cap_w": 600.0,
            "card_topology": "single",
            "arch": "x86_64",
        }
        head = bench.head(recipe, "a" * 40, spec, hw, tp=1, pp=1, mock=False, probe=probe)
        receipt.write(
            rdir / "bench.json",
            "bench",
            head,
            {
                "arms": {"default": {"ranks": 1}, "fast": {"ranks": 1}},
                "order": ["default", "fast"],
                "cells": ["decode.code.x1", "cold.8192"],
                "samples": [],
                "verdict": {
                    "a": "default",
                    "b": "fast",
                    "verdict": "better",
                    "means": {
                        "default": {"decode.code.x1": 250.0, "cold.8192": 14000.0},
                        "fast": {"decode.code.x1": 266.0, "cold.8192": 15820.0},
                    },
                },
                "roofline": {
                    "source": "measured",
                    "receipt": "receipts/roofline.json",
                    "ceilings": {"bf16_tflops": 504.0, "dram_gbps": 1790.0},
                    "targets": {
                        "default": {"prefill_pct_of_roof": 21.2, "decode_x1_pct_of_roof": 40.5},
                        "fast": {"prefill_pct_of_roof": 23.9, "decode_x1_pct_of_roof": 43.1},
                    },
                    "families_target": "fast",
                    "prompt_tokens": 8192,
                    "families": [
                        {
                            "family": "routed_experts",
                            "label": "routed experts",
                            "measured_ms": 79.3,
                            "roof_ms": 19.2,
                            "bound": "FP4 compute",
                            "pct_of_roof": 24.2,
                        }
                    ],
                },
            },
        )
        readme = self.base / "README.md"
        readme.write_text(f"# Recipe\n\n{results.START}\nold\n{results.END}\n")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["results", str(rdir), "--write", str(readme)])
        self.assertEqual(code, 0, err.getvalue())
        text = readme.read_text()
        self.assertIn("prefill 23.9% / decode 43.1%", text)
        self.assertIn("### Kernel family roofline", text)
        self.assertIn("| `fast` | routed experts | 79.30 | 19.20 | FP4 compute | 24.2% |", text)
        self.assertIsNone(results.check_readme_roofline(readme))

        # Strip `% of roof` from README table -> both recipe results --check and recipe check (C13) must fail.
        bad_readme = self.base / "BAD-README.md"
        bad_readme.write_text(
            f"# Recipe\n\n{results.START}\n"
            "### Benchmarks\n\n"
            "| Machine / SKU | Target | cold.8192 |\n"
            "| --- | --- | ---: |\n"
            "| 1x GPU | `default` | 14000.0 |\n"
            f"{results.END}\n"
        )
        self.assertIsNotNone(results.check_readme_roofline(bad_readme))
        err2 = io.StringIO()
        with contextlib.redirect_stderr(err2):
            code_bad = cli.main(["results", str(rdir), "--check", str(bad_readme)])
        self.assertEqual(code_bad, 1)
        self.assertIn("% of roof", err2.getvalue())

        # C13 inside recipe check: copy example-single, drop a bad README.md in it, expect C13 finding.
        copy_dir = self.base / "recipe-c13"
        shutil.copytree(SINGLE, copy_dir)
        (copy_dir / "README.md").write_text(
            "## Results\n\n| Target | decode.code.x1 |\n| --- | ---: |\n| `default` | 250.0 |\n"
        )
        rec = manifest.load(copy_dir)
        plan = profiles.load(rec)
        ctx = check.recipe_extras(rec)
        findings = check.check(plan, ctx["owned"], datetime.date(2026, 6, 1), **ctx["kwargs"])
        self.assertTrue(any(f.rule == "C13" for f in findings), findings)

        # Adding `% of roof` column clears C13.
        (copy_dir / "README.md").write_text(
            "## Results\n\n"
            "| Target | decode.code.x1 | % of roof |\n"
            "| --- | ---: | --- |\n"
            "| `default` | 250.0 | decode 40.5% |\n"
        )
        findings_ok = check.check(plan, ctx["owned"], datetime.date(2026, 6, 1), **ctx["kwargs"])
        self.assertFalse(any(f.rule == "C13" for f in findings_ok), findings_ok)

    def test_evaluate_bench_attaches_roofline_and_nsys_to_receipt(self):
        hw_path = self._write_hw("probed-bench")
        rpath = self.base / "receipts" / "roofline-probed-bench.json"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(
                cli.main(["roofline-probe", "--mock", "--receipt", str(rpath), "--write", str(hw_path)]), 0
            )
        hw = hardware.load("probed-bench", hw_path.parent)
        exacts = model.load(
            {
                "quant": "fp8",
                "roofline": {
                    "prefill_gflops_per_tok": 10.0,
                    "prefill_precision": "fp8",
                    "decode_active_bytes_gb": 3.6,
                    "families": {
                        "attention": {
                            "label": "attention",
                            "flops_per_tok_gflop": 1.0,
                            "precision": "bf16",
                        }
                    },
                },
            },
            "[model]",
        )
        nsys_path = self.base / "nsys.json"
        nsys_path.write_text(json.dumps({"prompt_tokens": 4096, "families": {"attention": 16.384}}))
        bench_res = {
            "arms": {"default": {"ranks": 1}, "fast": {"ranks": 1}},
            "verdict": {
                "a": "default",
                "b": "fast",
                "means": {
                    "default": {"cold.4096": 20000.0, "decode.code.x1": 250.0},
                    "fast": {"cold.4096": 25000.0, "decode.code.x1": 300.0},
                },
            },
        }
        roof = roofline.evaluate_bench(bench_res, hw, exacts, nsys_path)
        self.assertIsNotNone(roof)
        assert roof is not None
        # fp8=1000 TFLOP/s, 10 GFLOP/tok -> 0.01 ms/tok -> at 25000 tok/s (0.04 ms/tok) => 25.0%
        self.assertEqual(roof["targets"]["fast"]["prefill_pct_of_roof"], 25.0)
        # dram=1800 GB/s, 3.6 GB/tok -> at 300 tok/s (1080 GB/s) => 60.0%
        self.assertEqual(roof["targets"]["fast"]["decode_x1_pct_of_roof"], 60.0)
        # attention: 1.0 GFLOP/tok * 4096 / 500 TFLOP/s = 8.192 ms / 16.384 ms = 50.0%
        self.assertEqual(roof["families"][0]["pct_of_roof"], 50.0)


if __name__ == "__main__":
    unittest.main()
