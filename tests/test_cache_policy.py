"""Gates, soak and bench refuse --prompt-cache-gib 0 and run with the shipped prompt-cache config."""

import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

from recipe_kit import cli
from stand_in import SINGLE


class PromptCachePolicyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "recipe"
        shutil.copytree(SINGLE, self.root, ignore=shutil.ignore_patterns("abba", "soak-sh"))
        toml = self.root / "recipe.toml"
        toml.write_text(
            toml.read_text().replace(
                'flags = { kv-cache = "fp8" }',
                'flags = { kv-cache = "fp8", prompt-cache-gib = 0 }',
                1,
            )
        )

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *argv: str) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, err.getvalue()

    def test_gate_soak_and_bench_refuse_prompt_cache_zero(self):
        eng = str(self.root / "engine")
        for sub, extra in (
            ("gate", ["base", "--mock", "--quick"]),
            ("soak", ["base", eng, "--mock", "--minutes", "0.01", "--out", str(self.base / "s")]),
            ("bench", ["base", "fast", eng, "--mock", "--quick", "--out", str(self.base / "b")]),
        ):
            with self.subTest(sub=sub):
                code, err = self.run_cli(sub, "--recipe", str(self.root), "--kit-dev", "--today", "2026-11-26", *extra)
                self.assertEqual(code, 2, err)
                self.assertIn("--prompt-cache-gib 0", err)


if __name__ == "__main__":
    unittest.main()
