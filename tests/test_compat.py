"""compat: a binary built for another HIP arch than the hardware profile's is refused, and one built for it is not."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from recipe_kit import compat, hardware, manifest
from stand_in import SINGLE

CAPS = '{"schema": 1, "backends": ["hip"], "families": {"%s": ["%s"]}}'


class HipArch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.recipe = manifest.load(SINGLE)
        self.spec = replace(self.recipe.engine(None), backend="hip")
        self.hw = replace(hardware.load(self.recipe.hardware), name="amd", arch="gfx1201")

    def tearDown(self):
        self.tmp.cleanup()

    def binary(self, *targets: str) -> Path:
        path = self.base / "server"
        caps = CAPS % (self.recipe.model_type, self.recipe.format_of(self.spec))
        embedded = b"\0junk\0".join(f"amdgcn-amd-amdhsa--{t}".encode() for t in targets)
        path.write_bytes(f"#!/bin/sh\necho '{caps}'\nexit 0\n".encode() + embedded)
        path.chmod(0o755)
        return path

    def problems(self, *targets: str) -> list[str]:
        caps = compat.capabilities(self.binary(*targets))
        return compat.check(caps, self.recipe, self.spec, self.hw, None)

    def test_the_targets_a_binary_embeds_are_read_with_their_features_dropped(self):
        path = self.binary("gfx1100", "gfx1201:sramecc+:xnack-", "gfx1100")
        self.assertEqual(compat.embedded_gfx(path), ["gfx1100", "gfx1201"])

    def test_a_binary_built_for_another_arch_is_refused(self):
        self.assertEqual(self.problems("gfx1201", "gfx1100"), [])
        (problem,) = self.problems("gfx1100")
        self.assertIn("gfx1201; the kernels are for ['gfx1100']", problem)

    def test_a_binary_with_no_code_objects_is_refused(self):
        (problem,) = self.problems()
        self.assertIn("embeds no AMD GPU code objects", problem)


if __name__ == "__main__":
    unittest.main()
