"""recipe gate, proved without a GPU against the stand-in: the hashes table equals the recorded run's replies, and a
quick gate and the grounded keys pass through the kit; every gate green clean and red planted is in full_gate.py."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from recipe_kit import bundle, manifest
from stand_in import KIT, SINGLE
from tensorfold_testkit.gates import hashes


class HashesTable(unittest.TestCase):
    def test_every_expected_hash_is_the_recorded_runs(self):
        table = hashes.load(SINGLE / "gates" / "hashes.json")
        replies = json.loads((SINGLE / "recorded.json").read_text())["replies"]
        for name, row in table["expected"]["*"].items():
            prompt = table["prompts"][name]["prompt"]
            greedy = [r["token_sha"] for r in replies if r["prompt"] == prompt and not r["temperature"]]
            sampled = [r["token_sha"] for r in replies if r["prompt"] == prompt and r["temperature"]]
            self.assertEqual((greedy, sampled), ([row["greedy"]], row["sampled"]))


class QuickGate(unittest.TestCase):
    def test_quick_gate_through_the_kit(self):
        out = subprocess.run(
            [str(KIT / "bin" / "recipe"), "gate", "--recipe", str(SINGLE), "--kit-dev", "--quick", "--mock"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("PASS hashes: 2/2 equal (greedy only)", out.stdout)


class GroundedKeys(unittest.TestCase):
    def test_the_recipes_grounded_rows_and_bar_reach_the_gate(self):
        rows = [
            {
                "name": "due",
                "context": "The report is due on Friday.",
                "question": "When is it due?",
                "answer": "Friday",
            },
            {"name": "pages", "context": "The report is due on Friday.", "question": "How long is it?", "answer": None},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "recipe"
            shutil.copytree(SINGLE, root)
            (root / "gates" / "grounded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            toml = (root / "recipe.toml").read_text()
            keys = 'hashes = "gates/hashes.json"\ngrounded = "gates/grounded.jsonl"\ngrounded_min = 1.0\n'
            (root / "recipe.toml").write_text(toml.replace('hashes = "gates/hashes.json"\n', keys))
            gate = [str(KIT / "bin" / "recipe"), "gate", "--recipe", str(root), "--kit-dev", "--mock", "--only"]
            gate += ["grounded", "--fault", "fabricate"]
            red = subprocess.run(gate, capture_output=True, text=True)
            (root / "recipe.toml").write_text(
                toml.replace('hashes = "gates/hashes.json"\n', keys + "grounded_max_fabricated = 1\n")
            )
            green = subprocess.run(gate, capture_output=True, text=True)
        self.assertEqual(red.returncode, 1, red.stdout + red.stderr)
        self.assertIn(
            "FAIL grounded: answered 1/1 right, fabricated 1/1, abstained 0/1 (bar 1.0, max fabricated 0)", red.stdout
        )
        self.assertEqual(green.returncode, 0, green.stdout + green.stderr)
        self.assertIn(
            "PASS grounded: answered 1/1 right, fabricated 1/1, abstained 0/1 (bar 1.0, max fabricated 1)", green.stdout
        )


class SharedSets(unittest.TestCase):
    def test_a_recipe_names_the_testkits_sets_instead_of_copying_them(self):
        keys = 'grounded = "testkit:office-grounded"\ntool_chains = "testkit:office-tools"\nmmlu = "testkit:mmlu200"\n'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "recipe"
            shutil.copytree(SINGLE, root)
            toml = (root / "recipe.toml").read_text()
            (root / "recipe.toml").write_text(
                toml.replace('hashes = "gates/hashes.json"\n', keys + 'hashes = "gates/hashes.json"\n')
            )
            gate = [str(KIT / "bin" / "recipe"), "gate", "--recipe", str(root), "--kit-dev", "--mock"]
            bundled = {p.name for p in bundle.recipe_files(manifest.load(root))}
            green = subprocess.run([*gate, "--only", "grounded,tools,mmlu"], capture_output=True, text=True)
            red = subprocess.run([*gate, "--only", "grounded", "--fault", "fabricate"], capture_output=True, text=True)
            (root / "recipe.toml").write_text(toml.replace("hashes =", 'mmlu = "testkit:nope"\nhashes ='))
            unknown = subprocess.run([*gate, "--only", "mmlu"], capture_output=True, text=True)
        self.assertEqual(green.returncode, 0, green.stdout + green.stderr)
        self.assertIn("PASS grounded: answered 17/17 right, fabricated 0/13", green.stdout)
        self.assertIn("PASS tools: 8/8 chains", green.stdout)
        self.assertIn("PASS mmlu: 200/200 right", green.stdout)
        self.assertIn("fabricated 13/13", red.stdout)
        self.assertTrue(
            {"recipe.toml", "hashes.json"} <= bundled and not {"mmlu200.jsonl", "office-tools.json"} & bundled
        )
        self.assertIn("testkit:nope: no such testkit set", unknown.stderr)


if __name__ == "__main__":
    unittest.main()
