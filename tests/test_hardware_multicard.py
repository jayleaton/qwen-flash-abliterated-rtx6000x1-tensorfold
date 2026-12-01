"""Hardware profiles carry multi-card comm settings (such as NCCL_P2P_LEVEL=SYS) applied only when ranks > 1."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from recipe_kit import cli, hardware
from stand_in import single_engine

MANIFEST = f"""
[recipe]
name = "example-mc"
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
profile = "rtx6000"

[topology]
tp = [1, 2, 3]
pp = [1, 2]

[profile.default]
topology = {{}}
context = 32768
parallel = 8
"""


class HardwareMultiCardTest(unittest.TestCase):
    def test_comm_env_applies_multi_card_settings_only_above_one_rank(self):
        rtx = hardware.load("rtx6000")
        self.assertEqual(rtx.comm_env(1), {})
        self.assertEqual(rtx.comm_env(2), {"NCCL_P2P_LEVEL": "SYS"})
        self.assertEqual(rtx.comm_env(3), {"NCCL_P2P_LEVEL": "SYS"})
        self.assertEqual(rtx.numa, "same-node")

        gb10 = hardware.load("gb10")
        self.assertEqual(gb10.comm_env(1), {})
        self.assertIn("NCCL_IB_HCA", gb10.comm_env(2))

        x3 = hardware.load("rtx6000x3")
        self.assertEqual((x3.ranks, x3.env, x3.numa), (3, {"NCCL_P2P_LEVEL": "SYS"}, "same-node"))

    def test_serve_injects_nccl_p2p_level_at_tp2_and_tp3_but_not_tp1(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "recipe"
            root.mkdir()
            (root / "recipe.toml").write_text(MANIFEST)
            eng = single_engine(base)
            model = base / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")

            def dry(tp: int) -> list[dict]:
                out, err = io.StringIO(), io.StringIO()
                argv = [
                    "serve",
                    "--recipe",
                    str(root),
                    "--kit-dev",
                    "--dry-run",
                    "--no-addons",
                    "--tp",
                    str(tp),
                    "default",
                    str(eng),
                    str(model),
                ]
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    self.assertEqual(cli.main(argv), 0, err.getvalue())
                return json.loads(out.getvalue())

            r1 = dry(1)
            self.assertNotIn("NCCL_P2P_LEVEL", r1[0]["env"])

            for tp in (2, 3):
                ranks = dry(tp)
                self.assertEqual(len(ranks), tp)
                for r in ranks:
                    self.assertEqual(r["env"].get("NCCL_P2P_LEVEL"), "SYS")


if __name__ == "__main__":
    unittest.main()
