"""Profiles v2: default (the one shipped fastest gated profile), optional unshipped beta, and expiring arms."""

import contextlib
import datetime
import io
import tempfile
import unittest
from pathlib import Path

from recipe_kit import cli, manifest, profiles
from recipe_kit.check import check
from stand_in import single_engine

BASE = f"""
[recipe]
name = "example-v2"
model = "org/Example-Model-FP8"
model_type = "example_moe"
format = "fp8-block128"
ships = ["default"]
served_name = "example"
port = 8090

[kit]
rev = "{"0" * 40}"
testkit = ">=0.1,<1"
schema = 2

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
profile = "rtx6000x1"

[profile.default]
topology = {{}}
context = 32768
parallel = 8
"""


class ProfilesV2Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "recipe"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def check_toml(self, text: str) -> list:
        (self.root / "recipe.toml").write_text(text)
        recipe = manifest.load(self.root)
        return check(
            profiles.load(recipe),
            set(),
            datetime.date(2026, 12, 1),
            ships=recipe.ships,
            schema=recipe.schema,
        )

    def test_default_plus_beta_and_expiring_arm_is_clean(self):
        text = (
            BASE
            + """
[profile.beta]
inherits = "default"
context = 65536

[arm.cand]
base = "default"
experiments = { TF_EXAMPLE_CAND = "1" }

[[switch]]
name = "TF_EXAMPLE_CAND"
kind = "experiment"
owner = "recipe-maintainer"
decides = "ABBA vs default, bar 3%"
added = "2026-12-01"
expires = "2027-02-01"
"""
        )
        self.assertEqual(self.check_toml(text), [])

    def test_shipping_beta_is_refused(self):
        for schema in (1, 2):
            with self.subTest(schema=schema):
                text = (
                    BASE.replace("schema = 2", f"schema = {schema}").replace(
                        'ships = ["default"]', 'ships = ["default", "beta"]'
                    )
                    + '\n[profile.beta]\ninherits = "default"\n'
                )
                rules = {f.rule for f in self.check_toml(text)}
                self.assertIn("C10", rules)

    def test_profile_zoo_is_refused_in_v2(self):
        text = BASE + '\n[profile.fast]\ninherits = "default"\n'
        findings = self.check_toml(text)
        self.assertEqual([f.rule for f in findings], ["C10"])
        self.assertIn("profile.fast", findings[0].row)

    def test_missing_default_is_refused_in_v2(self):
        text = BASE.replace("[profile.default]", "[profile.beta]")
        findings = self.check_toml(text)
        self.assertTrue(any(f.rule == "C10" and "default" in f.message for f in findings))

    def test_serve_beta_warns_that_beta_is_unshipped(self):
        (self.root / "recipe.toml").write_text(BASE + '\n[profile.beta]\ninherits = "default"\n')
        eng = single_engine(self.base)
        model = self.base / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        out, err = io.StringIO(), io.StringIO()
        argv = [
            "serve",
            "--recipe",
            str(self.root),
            "--kit-dev",
            "--dry-run",
            "--no-addons",
            "beta",
            str(eng),
            str(model),
        ]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("beta is an unshipped profile", err.getvalue())


if __name__ == "__main__":
    unittest.main()
