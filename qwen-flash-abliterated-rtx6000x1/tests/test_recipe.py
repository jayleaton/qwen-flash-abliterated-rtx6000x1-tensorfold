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
    def test_the_default_profile_is_the_old_one_gpu_port(self):
        rendered = profiles.render(plan(), "default", hardware.load("rtx6000x1").env)
        self.assertEqual(rendered.args, OLD_TP1_ARGS)
        self.assertEqual(rendered.ranks, 1)
        self.assertEqual(rendered.env, {"TF_FLASHNEXT_KEPT": "device"})
        self.assertEqual(rendered.experiments, {})

    def test_the_agent_profile_serves_the_native_window_from_one_page_pool(self):
        rendered = profiles.render(plan(), "agent", {})
        self.assertEqual(rendered.args[:4], ["--context", "262144", "--parallel", "8"])
        self.assertIn("--prompt-cache-gib", rendered.args)
        self.assertEqual(rendered.args[rendered.args.index("--prompt-cache-disk") + 1], "prompt-cache")
        optimised = dict(profiles.render(plan(), "optimised", {}).env)
        del optimised["TF_FLASHNEXT_CHUNK_SOLO"]
        optimised |= {"TF_FLASHNEXT_KV_PAGES": "256", "TF_FLASHNEXT_KV_PAGES_ALL": "1"}
        self.assertEqual(rendered.env, optimised)

    def test_the_ship_profile_sets_every_expected_lever(self):
        rendered = profiles.render(plan(), "optimised", {})
        self.assertEqual(rendered.args[:4], ["--context", "16384", "--parallel", "12"])
        self.assertEqual(
            rendered.env,
            {
                "TF_FLASHNEXT_ATTN_LANES": "1",
                "TF_FLASHNEXT_CHUNK_SOLO": "8192",
                "TF_FLASHNEXT_GDN_SPLIT": "1",
                "TF_FLASHNEXT_KEPT": "host",
                "TF_FLASHNEXT_MOE_RT4": "1",
                "TF_FLASHNEXT_READOUT_DECODE": "1",
                "TF_FLASHNEXT_ROLL_BATCH": "1",
                "TF_FLASHNEXT_ROUTE_FUSED": "1",
            },
        )

    def test_the_w4a4_profile_is_optimised_in_the_packs_own_math_with_its_own_hashes(self):
        rendered = profiles.render(plan(), "w4a4", {})
        self.assertEqual(rendered.args, ["--context", "16384", "--parallel", "12", "--precision", "checkpoint"])
        self.assertEqual(rendered.env, profiles.render(plan(), "optimised", {}).env)
        self.assertNotIn("w4a4", manifest.load(ROOT).ships)
        table = hashes.load(ROOT / "gates" / "hashes.json")
        for name, row in hashes.expected(table, "w4a4").items():
            self.assertNotEqual(row["greedy"], table["expected"]["*"][name]["greedy"], name)

    def test_the_fast_profile_is_optimised_plus_its_token_changing_prefill_levers(self):
        rendered = profiles.render(plan(), "fast", {})
        levers = {
            "TF_FLASHNEXT_HC_SLOT16": "1",
            "TF_FLASHNEXT_GDN_WY": "1",
            "TF_FLASHNEXT_QSA_TC": "1",
            "TF_FLASHNEXT_DENSE_TMA": "1",
            "TF_FLASHNEXT_ATTN_SPLITKV": "1",
            "TENSORFOLD_MEMORY_RESERVE_GIB": "2.75",
        }
        self.assertEqual(rendered.env, profiles.render(plan(), "optimised", {}).env | levers)
        self.assertNotIn("fast", manifest.load(ROOT).ships)

    def test_the_moe_fp4_profile_is_fast_in_checkpoint_math_with_tma_moe(self):
        rendered = profiles.render(plan(), "moe-fp4", {})
        self.assertEqual(rendered.args, ["--context", "16384", "--parallel", "12", "--precision", "checkpoint"])
        fast = profiles.render(plan(), "fast", {}).env
        self.assertEqual(rendered.env, fast | {"TF_FLASHNEXT_MOE_FP4": "1"})
        self.assertEqual(fast["TENSORFOLD_MEMORY_RESERVE_GIB"], "2.75")
        self.assertNotIn("moe-fp4", manifest.load(ROOT).ships)

    def test_only_fast_and_moe_fp4_set_the_memory_reserve(self):
        for name in ("default", "optimised", "agent"):
            self.assertNotIn("TENSORFOLD_MEMORY_RESERVE_GIB", profiles.render(plan(), name, {}).env, name)

    def test_moe_fp4_on_gb10x1_uses_64k_x4_without_6000_reserve(self):
        recipe = manifest.load(ROOT)
        self.assertEqual(recipe.hardware_profiles, ("rtx6000x1", "gb10x1"))
        rendered = profiles.render(plan(), "moe-fp4", hardware.load("gb10x1").env, hw_name="gb10x1")
        self.assertEqual(rendered.args, ["--context", "65536", "--parallel", "4", "--precision", "checkpoint"])
        self.assertNotIn("TENSORFOLD_MEMORY_RESERVE_GIB", rendered.env)
        self.assertEqual(rendered.env["TF_FLASHNEXT_MOE_FP4"], "1")

    def test_default_serves_vision_automatically_and_beta_unifies_256k_nvme_offload(self):
        recipe = manifest.load(ROOT)
        self.assertTrue(recipe.model_exacts.has_vision)
        self.assertEqual(recipe.model_exacts.max_context, 262144)
        self.assertEqual(recipe.model_exacts.rope_scaling, "default")
        self.assertEqual(recipe.model_exacts.long_context_probes, (262144,))
        hw6000, hwgb10 = hardware.load("rtx6000x1"), hardware.load("gb10x1")
        default_r = profiles.render_for(recipe, plan(), "default", hw6000)
        self.assertIn("--vision", default_r.args)
        moe_6000 = profiles.render_for(recipe, plan(), "moe-fp4", hw6000)
        self.assertNotIn("--vision", moe_6000.args)
        moe_gb10 = profiles.render_for(recipe, plan(), "moe-fp4", hwgb10)
        self.assertIn("--vision", moe_gb10.args)

        beta_6000 = profiles.render_for(recipe, plan(), "beta", hw6000)
        self.assertEqual(beta_6000.args[:4], ["--context", "262144", "--parallel", "8"])
        self.assertIn("--vision", beta_6000.args)
        self.assertEqual(beta_6000.args[beta_6000.args.index("--prompt-cache-disk") + 1], "prompt-cache")
        self.assertEqual(beta_6000.args[beta_6000.args.index("--prompt-cache-gib") + 1], "32")
        self.assertEqual(beta_6000.env["TF_FLASHNEXT_KV_PAGES"], "256")
        self.assertEqual(beta_6000.env["TF_FLASHNEXT_KV_PAGES_ALL"], "1")
        self.assertEqual(beta_6000.env["TF_FLASHNEXT_KEPT"], "host")
        self.assertEqual(beta_6000.env["TF_FLASHNEXT_CHUNK_SOLO"], "8192")  # patches/solo-pages
        beta_nvme = profiles.render_for(recipe, plan(), "beta", hw6000, nvme_path="/nvme/tf")
        self.assertEqual(beta_nvme.args[beta_nvme.args.index("--prompt-cache-disk") + 1], "/nvme/tf")

        beta_gb10_p12 = profiles.render_for(recipe, plan(), "beta", hwgb10, parallel=12)
        self.assertEqual(beta_gb10_p12.args[:4], ["--context", "262144", "--parallel", "12"])
        self.assertIn("--vision", beta_gb10_p12.args)
        self.assertEqual(beta_gb10_p12.args[beta_gb10_p12.args.index("--prompt-cache-gib") + 1], "16")
        self.assertNotIn("beta", recipe.ships)

    def test_the_one_experiment_is_measured_by_its_own_arm(self):
        rendered = profiles.render(plan(), "drafts-greedy", {})
        self.assertEqual(rendered.experiments, {"TF_FLASHNEXT_DRAFTS_GREEDY": "12"})
        self.assertEqual(rendered.env, {**rendered.experiments, "TF_FLASHNEXT_KEPT": "device"})

    def test_every_switch_row_and_profile_passes_the_rules(self):
        today = datetime.date(2026, 11, 27)
        self.assertEqual(rules(plan(), set(), today), [])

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
