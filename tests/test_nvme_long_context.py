"""Item 12: 256K+/1M long context through hardware NVMe offload as a default, --parallel sizing, C12, and long probe."""

import datetime
import tempfile
import unittest
from pathlib import Path

from recipe_kit import hardware, manifest, profiles
from recipe_kit.check import check, recipe_extras
from tensorfold_testkit.client import Client
from tensorfold_testkit.gates import parity
from tensorfold_testkit.mock.server import Mock

TODAY = datetime.date(2026, 12, 1)


def _manifest(max_context: int = 262144, context: int = 262144, hw_profile: str = "rtx6000x1") -> str:
    return f"""[recipe]
name = "example-long"
model = "org/Example-Long"
model_type = "example_long"
format = "nvfp4"
ships = ["default"]

[kit]
rev = "self"
testkit = ">=0.1,<1"
schema = 2

[engine.cuda]
repo = "https://github.com/example/TensorFold.git"
rev = "{"a" * 40}"
tree = "{"b" * 40}"
series = []

[weights]
rev = "{"d" * 40}"
sha256 = "config/weights.sha256"

[hardware]
profiles = ["{hw_profile}", "gb10x1"]

[model]
quant = "nvfp4"
max_context = {max_context}
rope_scaling = "default"

[gates]
conformance = "gates/conformance.json"
hashes = "gates/hashes.json"

[profile.default]
topology = {{}}
context = {context}
parallel = 8
flags = {{ no-update-check = true }}
"""


class NvmeLongContextTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "recipe"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_hardware_nvme_interface_loads_and_renders_defaults(self):
        hw6000 = hardware.load("rtx6000x1")
        hwgb10 = hardware.load("gb10x1")
        self.assertEqual(hw6000.nvme["path"], "prompt-cache")
        self.assertEqual(hw6000.nvme["capacity_gib"], 128)
        self.assertEqual(hw6000.nvme["read_gbps"], 2.5)
        self.assertEqual(hwgb10.nvme["read_gbps"], 0.8)

        (self.root / "recipe.toml").write_text(_manifest(max_context=262144, context=262144))
        recipe = manifest.load(self.root)
        plan = profiles.load(recipe)
        rendered = profiles.render_for(recipe, plan, "default", hw6000)
        self.assertEqual(rendered.args[rendered.args.index("--context") + 1], "262144")
        self.assertEqual(rendered.args[rendered.args.index("--prompt-cache-disk") + 1], "prompt-cache")
        self.assertEqual(rendered.args[rendered.args.index("--spill-gib") + 1], "128")
        self.assertEqual(rendered.args[rendered.args.index("--learn-gib") + 1], "128")
        self.assertEqual(rendered.args[rendered.args.index("--prompt-cache-gib") + 1], "32")

        # --parallel N adjusts offload/RAM sizing on unified memory and NEVER shrinks context below 256K
        rendered_p16 = profiles.render_for(recipe, plan, "default", hwgb10, parallel=16, nvme_path="/nvme/cache")
        self.assertEqual(rendered_p16.args[rendered_p16.args.index("--context") + 1], "262144")
        self.assertEqual(rendered_p16.args[rendered_p16.args.index("--parallel") + 1], "16")
        self.assertEqual(rendered_p16.args[rendered_p16.args.index("--prompt-cache-disk") + 1], "/nvme/cache")
        self.assertEqual(rendered_p16.args[rendered_p16.args.index("--prompt-cache-gib") + 1], "8")

    def test_c12_enforces_256k_floor_1m_preference_and_nvme_offload(self):
        # Clean 256K with NVMe hardware passes
        (self.root / "recipe.toml").write_text(_manifest(max_context=262144, context=262144))
        r_ok = manifest.load(self.root)
        ctx_ok = recipe_extras(r_ok)
        self.assertEqual(check(profiles.load(r_ok), ctx_ok["owned"], TODAY, **ctx_ok["kwargs"]), [])
        self.assertEqual(r_ok.model_exacts.long_context_probes, (262144,))

        # 16K context on a 256K model fails C12
        (self.root / "recipe.toml").write_text(_manifest(max_context=262144, context=16384))
        r_short = manifest.load(self.root)
        ctx_short = recipe_extras(r_short)
        findings = check(profiles.load(r_short), ctx_short["owned"], TODAY, **ctx_short["kwargs"])
        self.assertEqual({f.rule for f in findings}, {"C12"})
        self.assertIn("262144", str(findings[0]))

        # 1M model prefers 1M (1048576) and probes both 256K and 1M
        (self.root / "recipe.toml").write_text(_manifest(max_context=1048576, context=262144))
        r_1m = manifest.load(self.root)
        self.assertEqual(r_1m.model_exacts.long_context_probes, (262144, 1048576))
        ctx_1m = recipe_extras(r_1m)
        findings_1m = check(profiles.load(r_1m), ctx_1m["owned"], TODAY, **ctx_1m["kwargs"])
        self.assertEqual({f.rule for f in findings_1m}, {"C12"})
        self.assertIn("1048576", str(findings_1m[0]))

        # Missing NVMe offload fails C12
        (self.root / "recipe.toml").write_text(_manifest(max_context=262144, context=262144, hw_profile="r9700x1"))
        r_nonvme = manifest.load(self.root)
        ctx_nn = recipe_extras(r_nonvme)
        findings_nn = check(
            profiles.load(r_nonvme), ctx_nn["owned"], TODAY, **{**ctx_nn["kwargs"], "nvme_hardware": set()}
        )
        self.assertEqual({f.rule for f in findings_nn}, {"C12"})
        self.assertIn("NVMe offload", str(findings_nn[0]))

    def test_long_context_probe_passes_clean_and_fails_on_fault(self):
        with Mock("m", cache_words=4000, context=2048) as mock:
            ok = parity.long_context_probe(Client(mock.url, "m"), sizes=(256, 512))
        self.assertTrue(ok.passed, ok.line)
        self.assertEqual(len(ok.rows), 2)

        with Mock("m", fault="long_context", cache_words=4000, context=2048) as bad_mock:
            bad = parity.long_context_probe(Client(bad_mock.url, "m"), sizes=(256,))
        self.assertFalse(bad.passed)
        self.assertIn("differs from fresh", bad.line)


if __name__ == "__main__":
    unittest.main()


class NvmePathAndProbeSizeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "recipe"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_an_explicit_nvme_path_wins_over_the_profiles_own_disk(self):
        text = _manifest().replace("no-update-check = true", 'no-update-check = true, prompt-cache-disk = "own-dir"')
        (self.root / "recipe.toml").write_text(text)
        recipe = manifest.load(self.root)
        plan = profiles.load(recipe)
        hw = hardware.load("rtx6000x1")
        own = profiles.render_for(recipe, plan, "default", hw)
        self.assertEqual(own.args[own.args.index("--prompt-cache-disk") + 1], "own-dir")
        moved = profiles.render_for(recipe, plan, "default", hw, nvme_path="/nvme/cache")
        self.assertEqual(moved.args[moved.args.index("--prompt-cache-disk") + 1], "/nvme/cache")

    def test_the_long_probe_is_sized_by_the_servers_token_count(self):
        class TwoTokensAWord:
            def json(self, path, body):
                return {"count": 2 * len(body["prompt"].split())} if path == "/tokenize" else None

        class NoTokenize:
            def json(self, path, body):
                return None

        words = parity._probe_words(TwoTokensAWord(), ("a", "b"), 262112)
        self.assertLessEqual(2 * words, 262112)
        self.assertGreater(2 * words, 262112 - 64)
        self.assertEqual(parity._probe_words(NoTokenize(), ("a", "b"), 1000), 1000)
