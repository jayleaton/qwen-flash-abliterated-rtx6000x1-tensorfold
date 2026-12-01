"""Item 11: image input on by default where [model] modalities includes 'image', C11 checks, and image hash gating."""

import base64
import datetime
import json
import tempfile
import unittest
from pathlib import Path

from recipe_kit import compat, hardware, manifest, profiles
from recipe_kit.check import check, recipe_extras
from tensorfold_testkit.cli import recorded
from tensorfold_testkit.client import Client
from tensorfold_testkit.gates import hashes
from tensorfold_testkit.mock.server import Mock

TODAY = datetime.date(2026, 12, 1)
# Minimal valid 1x1 white PNG (67 bytes)
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)

BASE_TOML = f"""[recipe]
name = "example-vl"
model = "org/Example-VL"
model_type = "example_vl"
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
profile = "rtx6000x1"

[model]
quant = "nvfp4"
modalities = ["text", "image"]

[gates]
conformance = "gates/conformance.json"
hashes = "gates/hashes.json"

[profile.default]
topology = {{}}
context = 16384
parallel = 8
flags = {{ no-update-check = true }}
"""


class VisionDefaultTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "recipe"
        (self.root / "gates").mkdir(parents=True)
        (self.root / "recipe.toml").write_text(BASE_TOML)
        (self.root / "gates" / "probe.png").write_bytes(TINY_PNG)
        self.hashes_doc = {
            "schema": 1,
            "tokens": 16,
            "greedy_seed": 1234,
            "seeds": [1234],
            "sampled": {"temperature": 0.7, "top_k": 20, "top_p": 0.95},
            "prompts": {
                "code": {"kind": "completion", "prompt": "def add(a, b):"},
                "vision-check": {
                    "kind": "image",
                    "prompt": "Describe this image.",
                    "image": "probe.png",
                    "thinking": False,
                },
            },
            "expected": {
                "*": {
                    "code": {"greedy": "111111111111", "sampled": ["222222222222"]},
                    "vision-check": {"greedy": "aaaaaaaaaaaa", "sampled": ["bbbbbbbbbbbb"]},
                }
            },
        }
        (self.root / "gates" / "hashes.json").write_text(json.dumps(self.hashes_doc))

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_emits_vision_flag_automatically_for_image_models(self):
        recipe = manifest.load(self.root)
        self.assertTrue(recipe.model_exacts.has_vision)
        plan = profiles.load(recipe)
        hw = hardware.load("rtx6000x1")
        rendered = profiles.render(plan, "default", hw.env, modalities=recipe.model_exacts.modalities)
        self.assertIn("--vision", rendered.args)

    def test_text_only_model_does_not_emit_vision_flag(self):
        (self.root / "recipe.toml").write_text(BASE_TOML.replace('["text", "image"]', '["text"]'))
        recipe = manifest.load(self.root)
        self.assertFalse(recipe.model_exacts.has_vision)
        rendered = profiles.render(profiles.load(recipe), "default", {}, modalities=recipe.model_exacts.modalities)
        self.assertNotIn("--vision", rendered.args)

    def test_vision_false_opt_out_survives_inheritance_and_hw_overrides(self):
        extra = """
[profile.parent]
inherits = "default"
flags = { vision = false }

[profile.child]
inherits = "parent"
parallel = 4

[profile.hwbase]
inherits = "default"

[profile.hwbase.on.rtx6000x1]
flags = { vision = false }

[profile.hwchild]
inherits = "hwbase"
parallel = 4

[profile.hwreenable]
inherits = "hwbase"
flags = { vision = true }
"""
        (self.root / "recipe.toml").write_text(BASE_TOML + extra)
        recipe = manifest.load(self.root)
        plan = profiles.load(recipe)
        mods = recipe.model_exacts.modalities
        # Parent sets vision = false -> child inherits the opt-out (does NOT re-add --vision).
        child = profiles.render(plan, "child", {}, modalities=mods)
        self.assertNotIn("--vision", child.args)
        # Parent.on.rtx6000x1 sets vision = false -> hwchild inherits opt-out on rtx6000x1, keeps --vision elsewhere.
        hwchild_6000 = profiles.render(plan, "hwchild", {}, hw_name="rtx6000x1", modalities=mods)
        self.assertNotIn("--vision", hwchild_6000.args)
        hwchild_gb10 = profiles.render(plan, "hwchild", {}, hw_name="gb10x1", modalities=mods)
        self.assertIn("--vision", hwchild_gb10.args)
        # Child explicitly setting vision = true re-enables --vision over parent.on.rtx6000x1.
        reenable = profiles.render(plan, "hwreenable", {}, hw_name="rtx6000x1", modalities=mods)
        self.assertIn("--vision", reenable.args)

    def test_c11_reports_missing_engine_vision_disabled_default_and_missing_image_prompt(self):
        recipe = manifest.load(self.root)
        plan = profiles.load(recipe)
        ctx = recipe_extras(recipe)
        # Clean with vision-capable engine and image prompt in hashes.json
        good_caps = {"cuda": {"serve": {"flags": {"--vision": {}, "--context": {}, "--parallel": {}}}}}
        self.assertEqual(check(plan, ctx["owned"], TODAY, **{**ctx["kwargs"], "capabilities": good_caps}), [])

        # Missing --vision in binary capabilities fails C11 clearly
        no_vis_caps = {"cuda": {"serve": {"flags": {"--context": {}, "--parallel": {}}}}}
        findings = check(plan, ctx["owned"], TODAY, **{**ctx["kwargs"], "capabilities": no_vis_caps})
        self.assertEqual({f.rule for f in findings}, {"C11"})
        self.assertIn("--vision", str(findings[0]))

        # Family excluded from vision_families fails C11 clearly
        other_fam = {"cuda": {"serve": {"flags": {"--vision": {}}}, "vision_families": ["other_model"]}}
        findings2 = check(plan, ctx["owned"], TODAY, **{**ctx["kwargs"], "capabilities": other_fam})
        self.assertEqual({f.rule for f in findings2}, {"C11"})
        self.assertIn("example_vl", str(findings2[0]))

        # compat.check also reports missing vision capability loudly
        hw = hardware.load("rtx6000x1")
        caps_bad = {
            "schema": 1,
            "families": {"example_vl": ["nvfp4"]},
            "backends": ["cuda"],
            "kernel_sms": [hw.arch],
            "serve": {"flags": {"--context": {}, "--parallel": {}, "--no-update-check": {}}},
        }
        problems = compat.check(caps_bad, recipe, recipe.engine(None), hw, None)
        self.assertTrue(any("--vision" in p for p in problems), problems)

        # Missing image prompt in gates/hashes.json fails C11
        no_img_prompts = {"code": {"kind": "completion", "prompt": "x"}}
        findings3 = check(plan, ctx["owned"], TODAY, **{**ctx["kwargs"], "hashes_prompts": no_img_prompts})
        self.assertEqual({f.rule for f in findings3}, {"C11"})
        self.assertIn("no image prompt", str(findings3[0]))

        # Explicit vision = false on default fails C11
        (self.root / "recipe.toml").write_text(
            BASE_TOML.replace("no-update-check = true", "no-update-check = true, vision = false")
        )
        r_dis = manifest.load(self.root)
        ctx_dis = recipe_extras(r_dis)
        findings4 = check(profiles.load(r_dis), ctx_dis["owned"], TODAY, **ctx_dis["kwargs"])
        self.assertEqual({f.rule for f in findings4}, {"C11"})

    def test_image_prompt_hash_gate_passes_clean_and_fails_on_fault(self):
        table = hashes.load(self.root / "gates" / "hashes.json")
        path, body = hashes.request(table, "vision-check", 1234, False)
        self.assertEqual(path, "/v1/chat/completions")
        parts = body["messages"][0]["content"]
        self.assertEqual(parts[0]["type"], "image_url")
        self.assertTrue(parts[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(parts[1], {"type": "text", "text": "Describe this image."})

        replies = recorded(table, "default")
        with Mock("example-vl", replies) as mock:
            res = hashes.hashes(Client(mock.url, "example-vl"), table, "default")
        self.assertTrue(res.passed, str(res))
        self.assertEqual(len(res.rows), 4)

        with Mock("example-vl", replies, fault="hashes") as bad_mock:
            bad = hashes.hashes(Client(bad_mock.url, "example-vl"), table, "default")
        self.assertFalse(bad.passed)


if __name__ == "__main__":
    unittest.main()
