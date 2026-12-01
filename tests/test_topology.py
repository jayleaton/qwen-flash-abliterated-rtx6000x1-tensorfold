"""TP/PP as runtime topology settings on one recipe, including uneven degrees such as TP=3."""

import contextlib
import datetime
import io
import json
import tempfile
import unittest
from pathlib import Path

from recipe_kit import cli, manifest, profiles
from recipe_kit.check import check
from stand_in import single_engine

MANIFEST = f"""
[recipe]
name = "example-tpx"
model = "org/Example-Model-FP8"
model_type = "example_moe"
format = "fp8-block128"
ships = ["default"]
served_name = "example"
port = 8090

[kit]
rev = "{"0" * 40}"
testkit = ">=0.1,<1"

[engine.cuda]
repo = "https://github.com/example/TensorFold.git"
rev = "{"a" * 40}"
tree = "{"b" * 40}"
series = []

[engine.cuda.build]
vars = {{ NVCC = "/usr/local/cuda/bin/nvcc", GPU = "sm_120" }}
executables = ["NVCC"]
steps = [["zig", "build", "-Dgpu={{GPU}}"]]
outputs = ["zig-out/native/bin/tensorfold-native"]

[weights]
rev = "{"c" * 40}"
sha256 = "config/weights.sha256"

[hardware]
profile = "rtx6000x2"

[topology]
tp = [1, 2, 3]
pp = [1, 2]

[profile.default]
topology = {{}}
context = 32768
parallel = 8
"""


class TopologyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "recipe"
        self.root.mkdir()
        (self.root / "recipe.toml").write_text(MANIFEST)

    def tearDown(self):
        self.tmp.cleanup()

    def test_one_profile_renders_tp1_tp2_tp3_pp2_and_hybrid(self):
        recipe = manifest.load(self.root)
        plan = profiles.load(recipe)
        self.assertEqual((recipe.topology.tp, recipe.topology.pp), ((1, 2, 3), (1, 2)))

        r1 = profiles.render(plan, "default", {}, tp=1, supported=recipe.topology)
        self.assertEqual((r1.tp, r1.pp, r1.ranks), (1, 1, 1))
        self.assertEqual(r1.args, ["--context", "32768", "--parallel", "8"])

        r2 = profiles.render(plan, "default", {}, tp=2, supported=recipe.topology)
        self.assertEqual((r2.tp, r2.pp, r2.ranks), (2, 1, 2))
        self.assertEqual(r2.args, ["--context", "32768", "--parallel", "8", "--tp", "2"])

        r3 = profiles.render(plan, "default", {}, tp=3, supported=recipe.topology)
        self.assertEqual((r3.tp, r3.pp, r3.ranks), (3, 1, 3))
        self.assertEqual(r3.args, ["--context", "32768", "--parallel", "8", "--tp", "3"])

        rp2 = profiles.render(plan, "default", {}, pp=2, supported=recipe.topology)
        self.assertEqual((rp2.tp, rp2.pp, rp2.ranks), (1, 2, 2))
        self.assertEqual(rp2.args, ["--context", "32768", "--parallel", "8", "--pp", "2"])

        rh = profiles.render(plan, "default", {}, tp=2, pp=2, supported=recipe.topology)
        self.assertEqual((rh.tp, rh.pp, rh.ranks), (2, 2, 4))
        self.assertEqual(rh.args, ["--context", "32768", "--parallel", "8", "--tp", "2", "--pp", "2"])

    def test_unsupported_runtime_degree_is_refused(self):
        recipe = manifest.load(self.root)
        plan = profiles.load(recipe)
        with self.assertRaises(manifest.ManifestError) as caught:
            profiles.render(plan, "default", {}, tp=4, supported=recipe.topology)
        self.assertIn("not supported by [topology]", str(caught.exception))
        with self.assertRaises(manifest.ManifestError):
            profiles.render(plan, "default", {}, pp=3, supported=recipe.topology)

    def test_check_catches_profile_topology_outside_supported_list(self):
        text = MANIFEST.replace("topology = {}", "topology = { tensor = 4 }")
        (self.root / "recipe.toml").write_text(text)
        recipe = manifest.load(self.root)
        findings = check(profiles.load(recipe), set(), datetime.date(2026, 12, 1), topology=recipe.topology)
        self.assertEqual([f.rule for f in findings], ["C6"])
        self.assertIn("outside [topology]", findings[0].message)

    def test_invalid_topology_table_is_refused(self):
        for bad in ("tp = [0, 1]", "tp = [1, 1]", "tp = []\npp = []"):
            with self.subTest(bad=bad):
                (self.root / "recipe.toml").write_text(MANIFEST.replace("tp = [1, 2, 3]\npp = [1, 2]", bad))
                with self.assertRaises(manifest.ManifestError):
                    manifest.load(self.root)

    def test_serve_dry_run_renders_tp1_and_tp3_from_one_recipe(self):
        engine_dir = single_engine(self.base)
        model = self.base / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")

        def dry(*extra: str) -> tuple[int, str, str]:
            out, err = io.StringIO(), io.StringIO()
            argv = [
                "serve",
                "--recipe",
                str(self.root),
                "--kit-dev",
                "--dry-run",
                "--no-addons",
                *extra,
                "default",
                str(engine_dir),
                str(model),
            ]
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                return cli.main(argv), out.getvalue(), err.getvalue()

        code1, out1, err1 = dry("--tp", "1")
        self.assertEqual(code1, 0, err1)
        ranks1 = json.loads(out1)
        self.assertEqual(len(ranks1), 1)
        self.assertNotIn("--tp", ranks1[0]["argv"])

        code3, out3, err3 = dry("--tp", "3")
        self.assertEqual(code3, 0, err3)
        ranks3 = json.loads(out3)
        self.assertEqual(len(ranks3), 3)
        self.assertIn("--tp", ranks3[0]["argv"])
        self.assertEqual([r["env"]["CUDA_VISIBLE_DEVICES"] for r in ranks3], ["0", "1", "2"])

        code4, _, err4 = dry("--tp", "4")
        self.assertEqual(code4, 2)
        self.assertIn("not supported by [topology]", err4)


if __name__ == "__main__":
    unittest.main()
