"""Two core interfaces: multiple hardware targets with host/binary selection and [model] exacts sharding checks."""

import contextlib
import datetime
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from recipe_kit import cli, hardware, manifest, profiles
from recipe_kit.check import check
from stand_in import SINGLE, engine

MANIFEST = f"""
[recipe]
name = "example-two-if"
model = "org/Example-Model-NVFP4"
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

[model]
quant = "nvfp4"
params_b = 80.0
active_params_b = 3.0
layers = 48
hidden = 2560
q_heads = 24
kv_heads = 2
gdn_value_heads = 48
gdn_key_heads = 16
experts = 512
vocab = 248320

[model.sharding]
divisible_by = {{ q_heads = "tp", gdn_value_heads = "tp", layers = "pp" }}
replicate = ["kv_heads", "gdn_key_heads"]
uneven = ["experts"]
pad_multiple = {{ vocab = 128 }}

[weights]
rev = "{"c" * 40}"
sha256 = "config/weights.sha256"
blob = "config/weights.blob"

[hardware]
profiles = ["rtx6000x1", "gb10x1"]

[topology]
tp = [1, 2, 3]
pp = [1, 2, 3]

[profile.default]
topology = {{}}
context = 16384
parallel = 12

[profile.default.on.gb10x1]
context = 65536
parallel = 4
"""


class InterfacesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "recipe"
        self.root.mkdir()
        (self.root / "recipe.toml").write_text(MANIFEST)

    def tearDown(self):
        self.tmp.cleanup()

    def test_hardware_select_picks_from_host_probe_or_binary_caps(self):
        recipe = manifest.load(self.root)
        candidates = recipe.hardware_for(recipe.engine(None))
        self.assertEqual(candidates, ("rtx6000x1", "gb10x1"))

        spark = hardware.select(candidates, probe=lambda: {"backend": "cuda", "arches": [121], "count": 1})
        self.assertEqual((spark.name, spark.gpu), ("gb10x1", "spark"))

        rtx = hardware.select(candidates, probe=lambda: {"backend": "cuda", "arches": [120], "count": 1})
        self.assertEqual((rtx.name, rtx.gpu), ("rtx6000x1", "sm_120"))

        by_caps = hardware.select(candidates, probe=lambda: None, caps={"kernel_sms": [121]})
        self.assertEqual(by_caps.name, "gb10x1")

        explicit = hardware.select(candidates, requested="gb10x1", probe=lambda: None)
        self.assertEqual(explicit.name, "gb10x1")

        with self.assertRaises(manifest.ManifestError):
            hardware.select(candidates, requested="r9700x1")
        with self.assertRaises(manifest.ManifestError):
            hardware.select(candidates, probe=lambda: None)

    def test_serve_picks_matching_hardware_and_applies_per_hardware_overrides(self):
        caps_base = json.loads((SINGLE / "caps.json").read_text())
        model = self.base / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")

        for sm, want_ctx, want_par in ((120, "16384", "12"), (121, "65536", "4")):
            with self.subTest(sm=sm):
                eng = engine(self.base / f"eng-{sm}", {**caps_base, "kernel_sms": [sm]}, SINGLE / "engine")
                out, err = io.StringIO(), io.StringIO()
                argv = [
                    "serve",
                    "--recipe",
                    str(self.root),
                    "--kit-dev",
                    "--dry-run",
                    "--no-addons",
                    "default",
                    str(eng),
                    str(model),
                ]
                with (
                    mock.patch.object(hardware, "probe_host", return_value=None),
                    contextlib.redirect_stdout(out),
                    contextlib.redirect_stderr(err),
                ):
                    code = cli.main(argv)
                self.assertEqual(code, 0, err.getvalue())
                argv_out = json.loads(out.getvalue())[0]["argv"]
                self.assertEqual(argv_out[argv_out.index("--context") + 1], want_ctx)
                self.assertEqual(argv_out[argv_out.index("--parallel") + 1], want_par)

    def test_model_exacts_validate_sharding_against_topology(self):
        recipe = manifest.load(self.root)
        plan = profiles.load(recipe)
        self.assertEqual(recipe.model_exacts.quant, "nvfp4")
        self.assertEqual(recipe.model_exacts.shapes["q_heads"], 24)
        self.assertEqual(recipe.model_exacts.sharding.replicate, ("kv_heads", "gdn_key_heads"))
        self.assertEqual(recipe.model_exacts.sharding.uneven, ("experts",))
        all_hw = set(recipe.hardware_profiles)
        self.assertEqual(
            check(
                plan,
                set(),
                datetime.date(2026, 12, 1),
                topology=recipe.topology,
                hardware_profiles=all_hw,
                model_exacts=recipe.model_exacts,
            ),
            [],
        )

        # TP=5 violates q_heads=24 and gdn_value_heads=48 divisibility
        (self.root / "recipe.toml").write_text(MANIFEST.replace("tp = [1, 2, 3]", "tp = [1, 2, 5]"))
        bad = manifest.load(self.root)
        findings = check(
            profiles.load(bad),
            set(),
            datetime.date(2026, 12, 1),
            topology=bad.topology,
            hardware_profiles=set(bad.hardware_profiles),
            model_exacts=bad.model_exacts,
        )
        self.assertEqual([f.rule for f in findings], ["C6", "C6"])
        self.assertTrue(any("q_heads (24) is not divisible by tp=5" in f.message for f in findings))

    def test_unknown_hardware_in_profile_on_is_flagged(self):
        (self.root / "recipe.toml").write_text(
            MANIFEST.replace("[profile.default.on.gb10x1]", "[profile.default.on.r9700x1]")
        )
        recipe = manifest.load(self.root)
        findings = check(
            profiles.load(recipe),
            set(),
            datetime.date(2026, 12, 1),
            topology=recipe.topology,
            hardware_profiles=set(recipe.hardware_profiles),
            model_exacts=recipe.model_exacts,
        )
        self.assertEqual([f.rule for f in findings], ["C1"])
        self.assertIn("r9700x1", findings[0].message)

    def test_prepare_injects_selected_hardware_gpu_var(self):
        captured: dict[str, str] = {}

        def fake_build(spec, dest, environ, addons=True):
            captured.update(environ)
            out = dest / spec.outputs[0]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("#!/bin/sh\necho '{}'\n")
            return [out]

        dest = self.base / "eng"
        err = io.StringIO()
        with (
            mock.patch.object(hardware, "probe_host", return_value={"backend": "cuda", "arches": [121], "count": 1}),
            mock.patch("recipe_kit.engine.fetch", return_value="b" * 40),
            mock.patch("recipe_kit.compat.engine_names", return_value={}),
            mock.patch("recipe_kit.compat.capabilities", return_value={"schema": 1}),
            mock.patch("recipe_kit.build.build", side_effect=fake_build),
            mock.patch.dict("os.environ", {"GPU": ""}, clear=False),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(err),
        ):
            code = cli.main(["prepare", "--recipe", str(self.root), "--kit-dev", str(dest)])
        self.assertEqual(code, 0, err.getvalue())
        self.assertEqual(captured.get("GPU"), "spark")


if __name__ == "__main__":
    unittest.main()
