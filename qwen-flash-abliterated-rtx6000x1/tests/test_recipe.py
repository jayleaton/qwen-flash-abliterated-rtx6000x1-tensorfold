"""The recipe's own tests, run with the kit and its testkit importable from the repository root:
PYTHONPATH=kit:testkit/src python3 -m unittest discover -s qwen-flash-abliterated-rtx6000x1/tests,
which make check also does for every recipe this repository hosts."""

import datetime
import json
import unittest
from pathlib import Path

from recipe_kit import hardware, manifest, profiles, results, roofline
from recipe_kit.check import check as rules
from tensorfold_testkit.gates import hashes

ROOT = Path(__file__).resolve().parents[1]
OLD_TP1_ARGS = ["--context", "16384", "--parallel", "16"]
# default's env on one card: every gated lever, host-kept prompt states, 8K solo passes and one shared page pool.
LEVERS = ["GDN_SPLIT", "ATTN_LANES", "ROLL_BATCH", "ROUTE_FUSED", "READOUT_DECODE", "HC_SLOT16", "GDN_WY", "QSA_TC"]
LEVERS += ["DENSE_TMA", "ATTN_SPLITKV", "MOE_FP4", "KV_PAGES_ALL"]
LEVERS += ["WINDOW_GRAPH_PARITY", "GRAPH_TAIL", "GATHER_EARLY", "TABLE_WARM"]
DEFAULT_ENV = {f"TF_FLASHNEXT_{name}": "1" for name in LEVERS}
DEFAULT_ENV |= {
    "TF_FLASHNEXT_KEPT": "host",
    "TF_FLASHNEXT_CHUNK_SOLO": "8192",
    "TF_FLASHNEXT_KV_PAGES": "256",
    "TF_QMMF_HALF_BN": "1",
}


def default_args(ram_gib: int) -> list[str]:
    """default's serve flags on one card whose RAM prompt cache is RAM_GIB."""
    window = ["--context", "262144", "--parallel", "16", "--prompt-cache-disk", "prompt-cache"]
    disk = ["--spill-gib", "128", "--learn-gib", "128", "--learn-min-free-gib", "32", "--learn-daily-gib", "512"]
    return [*window, "--prompt-cache-gib", str(ram_gib), *disk, "--precision", "checkpoint", "--vision"]


def plan() -> profiles.Plan:
    return profiles.load(manifest.load(ROOT))


class Gates(unittest.TestCase):
    def test_the_gate_files_load(self):
        table = hashes.load(ROOT / "gates" / "hashes.json")
        self.assertIn("*", table["expected"])
        self.assertEqual(table["prompts"]["vision-red-square"]["kind"], "image")
        self.assertTrue((ROOT / "gates" / "vision-probe.png").is_file())
        spark = hashes.load(ROOT / "gates" / "spark.hashes.json")
        for name, prompt in spark["prompts"].items():
            self.assertEqual(prompt, table["prompts"][name], name)
        self.assertEqual(set(spark["expected"]["*"]), set(spark["prompts"]))
        self.assertIsInstance(json.loads((ROOT / "gates" / "conformance.json").read_text())["prompts"], dict)

    def test_the_control_reference_holds_the_old_one_gpu_hashes(self):
        control = json.loads((ROOT / "gates" / "control.hashes.json").read_text())
        self.assertEqual(control["control"]["rev"], (ROOT / "config" / "control.rev").read_text().strip())
        self.assertEqual(control["control"]["serve"], OLD_TP1_ARGS)
        for cell, digest in control["greedy"].items():
            self.assertRegex(digest, r"^[0-9a-f]{64}$", cell)


class Weights(unittest.TestCase):
    def test_both_packs_are_fully_checksummed(self):
        for name, count in (("weights", 208), ("control", 13)):
            lines = (ROOT / "config" / f"{name}.sha256").read_text().splitlines()
            self.assertEqual(len(lines), count, name)
            self.assertTrue(all(len(line.split("  ")) == 2 for line in lines), name)


class Profiles_(unittest.TestCase):
    def test_default_is_the_one_profile_and_ships_alone(self):
        recipe, loaded = manifest.load(ROOT), plan()
        self.assertEqual(recipe.schema, 2)
        self.assertEqual(recipe.ships, ("default",))
        self.assertEqual(set(loaded.profiles), {"default"})
        self.assertEqual(loaded.arms, {})
        self.assertEqual(recipe.hardware_profiles, ("rtx6000x1", "gb10x1"))

    def test_default_on_rtx6000x1_serves_the_whole_window_with_every_lever(self):
        recipe = manifest.load(ROOT)
        rendered = profiles.render_for(recipe, plan(), "default", hardware.load("rtx6000x1"))
        self.assertEqual(rendered.args, default_args(32))
        self.assertEqual(rendered.env, DEFAULT_ENV)
        self.assertEqual((rendered.ranks, rendered.experiments), (1, {}))
        self.assertNotIn("TF_FLASHNEXT_MOE_RT4", rendered.env)  # runs only under --precision full
        self.assertNotIn("TENSORFOLD_MEMORY_RESERVE_GIB", rendered.env)  # the engine's own reserve
        nvme = profiles.render_for(recipe, plan(), "default", hardware.load("rtx6000x1"), nvme_path="/nvme/tf")
        self.assertEqual(nvme.args[nvme.args.index("--prompt-cache-disk") + 1], "/nvme/tf")

    def test_default_on_gb10x1_keeps_the_levers_with_a_16_gib_ram_cache(self):
        recipe, hw = manifest.load(ROOT), hardware.load("gb10x1")
        rendered = profiles.render_for(recipe, plan(), "default", hw)
        self.assertEqual(rendered.args, default_args(16))
        self.assertEqual(rendered.env, DEFAULT_ENV)
        wide = profiles.render_for(recipe, plan(), "default", hw, parallel=12)  # the hardware alone would size 12
        self.assertEqual(wide.args[:4], ["--context", "262144", "--parallel", "12"])
        self.assertEqual(wide.args[wide.args.index("--prompt-cache-gib") + 1], "16")

    def test_default_serves_vision_and_the_gate_table_is_defaults(self):
        recipe = manifest.load(ROOT)
        self.assertTrue(recipe.model_exacts.has_vision)
        self.assertEqual(recipe.model_exacts.max_context, 262144)
        self.assertEqual(recipe.model_exacts.rope_scaling, "default")
        self.assertEqual(recipe.model_exacts.long_context_probes, (262144,))
        table = hashes.load(ROOT / "gates" / "hashes.json")
        self.assertEqual(set(table["expected"]), {"*"})
        self.assertEqual(set(hashes.expected(table, "default")), set(table["prompts"]))
        self.assertEqual(set(table["cold"]), {"8192", "32768", "131072"})
        self.assertRegex(table["cold"]["8192"]["hash"], r"^2749236f[0-9a-f]{56}$")
        self.assertRegex(table["cold"]["32768"]["hash"], r"^4d1f74a6[0-9a-f]{56}$")
        self.assertRegex(table["cold"]["131072"]["hash"], r"^73cdf658[0-9a-f]{56}$")

    def test_every_switch_row_and_profile_passes_the_rules(self):
        recipe, today = manifest.load(ROOT), datetime.date(2026, 11, 27)
        found = rules(
            plan(), set(), today, hardware_profiles=set(recipe.hardware_profiles), ships=recipe.ships, schema=2
        )
        self.assertEqual(found, [])


class Roofline(unittest.TestCase):
    def test_model_roofline_matches_measured_6000_family_roofs_and_readme_has_column(self):
        recipe = manifest.load(ROOT)
        self.assertIsNotNone(recipe.model_exacts.roofline)
        measured_6000 = {
            "source": "measured",
            "receipt": "roofline-rtx6000.json",
            "bf16_tflops": 465.6,
            "fp8_tflops": 931.6,
            "fp4_tflops": 1863.1,
            "dram_gbps": 1537.7,
            "l2_gbps": 5577.0,
        }
        today_8k = {
            "dense": 144.4,
            "hc": 139.3,
            "experts": 79.2,
            "attention": 71.5,
            "gdn": 52.6,
            "router": 10.9,
        }
        ev = roofline.evaluate_target(
            {"cold.8192": 13800.0, "decode.code.x1": 95.0},
            measured_6000,
            recipe.model_exacts,
            ranks=1,
            nsys_families=today_8k,
            prompt_tokens=8192,
        )
        self.assertAlmostEqual(ev["prefill_pct_of_roof"], 36.9, places=1)
        by_fam = {r["family"]: r for r in ev["families"]}
        self.assertAlmostEqual(by_fam["dense"]["roof_ms"], 105.67, places=1)
        self.assertAlmostEqual(by_fam["hc"]["roof_ms"], 47.15, places=1)
        self.assertEqual(by_fam["experts"]["bound"], "DRAM BW")
        self.assertAlmostEqual(by_fam["experts"]["roof_ms"], 45.85, places=1)
        self.assertAlmostEqual(by_fam["attention"]["roof_ms"], 9.45, places=1)
        self.assertAlmostEqual(by_fam["gdn"]["roof_ms"], 8.65, places=1)
        self.assertAlmostEqual(by_fam["router"]["roof_ms"], 2.15, places=1)
        self.assertIsNone(results.check_readme_roofline(ROOT.parent / "README.md"))
        self.assertIsNone(results.check_readme_roofline(ROOT / "README.md"))


if __name__ == "__main__":
    unittest.main()
