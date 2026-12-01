"""recipe template-diff and recipe sync: track and apply kit updates in a recipe copy without touching recipe files."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from recipe_kit import cli, sync

KIT = Path(__file__).resolve().parents[1]


def _make_source(root: Path) -> Path:
    src = root / "kit-src"
    files = {
        "bin/recipe": ("#!/usr/bin/env bash\necho kit-v2\n", True),
        "kit/recipe_kit/__init__.py": ('__version__ = "0.2.11"\n', False),
        "testkit/pyproject.toml": ('name = "tensorfold-testkit"\n', False),
        "hardware/example.toml": ("[hardware]\narch = 120\n", False),
        "templates/recipe/README.md": ("# Template\n", False),
        "scripts/real_names.py": ("# scanner\n", False),
        "tests/test_smoke.py": ("# smoke\n", False),
        "Makefile": ("check:\n\t@true\n", False),
        "pyproject.toml": ('version = "0.2.11"\n', False),
        "CONTRIBUTING.md": ("# Contributing\n", False),
        "docs/SCHEMA.md": ("# Schema v2\n", False),
        "docs/switch-policy.md": ("# Policy\n", False),
        "README.md": (
            "# TensorFold recipe kit\n\n"
            "[hw](hardware/README.md) [tpl](templates/recipe/README.md) "
            "[schema](docs/SCHEMA.md#top) [policy](docs/switch-policy.md) "
            "[ext](https://example.com/a)\n",
            False,
        ),
    }
    for rel, (text, executable) in files.items():
        path = src / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        if executable:
            path.chmod(0o755)
    return src


def _make_copy(root: Path) -> Path:
    dst = root / "recipe-copy"
    files = {
        "README.md": "# My Custom Recipe README\n",
        "AGENTS.md": "# Recipe agents notes\n",
        ".gitignore": ".check-public.local\nprompt-cache/\n",
        "docs/CREDITS.md": "# Credits for this recipe\n",
        "docs/KIT.md": "# Old kit README\n",
        "docs/SCHEMA.md": "# Schema v1\n",
        "bin/recipe": "#!/usr/bin/env bash\necho kit-v1\n",
        "kit/recipe_kit/__init__.py": '__version__ = "0.2.4"\n',
        "kit/recipe_kit/stale.py": "# removed in v2\n",
        "example-model/recipe.toml": '[recipe]\nname = "example-model"\n',
        "example-model/README.md": "# Model notes\n",
    }
    for rel, text in files.items():
        path = dst / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (dst / "bin" / "recipe").chmod(0o755)
    return dst


def _run_cli(argv: list[str]) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = cli.main(argv)
    return code, out.getvalue()


class TemplateSyncTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.src = _make_source(self.base)
        self.dst = _make_copy(self.base)

    def tearDown(self):
        self.tmp.cleanup()

    def test_template_diff_reports_drift_and_patch(self):
        code, out = _run_cli(["template-diff", "--from", str(self.src), "--patch", str(self.dst)])
        self.assertEqual(code, 1)
        self.assertIn("M docs/SCHEMA.md", out)
        self.assertIn("M docs/KIT.md", out)
        self.assertIn("+ Makefile", out)
        self.assertIn("-# Schema v1", out)
        self.assertIn("+# Schema v2", out)

    def test_sync_dry_run_leaves_destination_untouched(self):
        before = (self.dst / "docs" / "SCHEMA.md").read_text()
        code, out = _run_cli(["sync", "--from", str(self.src), "--dry-run", str(self.dst)])
        self.assertEqual(code, 0)
        self.assertIn("sync --dry-run", out)
        self.assertEqual((self.dst / "docs" / "SCHEMA.md").read_text(), before)
        self.assertFalse((self.dst / sync.SYNC_RECORD).exists())

    def test_sync_updates_template_preserves_recipe_and_prunes_stale(self):
        code, _ = _run_cli(["sync", "--from", str(self.src), "--prune", str(self.dst)])
        self.assertEqual(code, 0)
        # Template files updated and mapped (with README.md relative links rewritten for docs/KIT.md)
        self.assertEqual((self.dst / "docs" / "SCHEMA.md").read_text(), "# Schema v2\n")
        kit_doc = (self.dst / "docs" / "KIT.md").read_text()
        self.assertIn("[hw](../hardware/README.md)", kit_doc)
        self.assertIn("[tpl](../templates/recipe/README.md)", kit_doc)
        self.assertIn("[schema](SCHEMA.md#top)", kit_doc)
        self.assertIn("[policy](switch-policy.md)", kit_doc)
        self.assertIn("[ext](https://example.com/a)", kit_doc)
        self.assertTrue(os.stat(self.dst / "bin" / "recipe").st_mode & 0o111)
        # Stale file under kit/ pruned
        self.assertFalse((self.dst / "kit" / "recipe_kit" / "stale.py").exists())
        # Recipe-owned files preserved untouched
        self.assertEqual((self.dst / "README.md").read_text(), "# My Custom Recipe README\n")
        self.assertEqual((self.dst / "AGENTS.md").read_text(), "# Recipe agents notes\n")
        self.assertEqual((self.dst / ".gitignore").read_text(), ".check-public.local\nprompt-cache/\n")
        self.assertEqual((self.dst / "docs" / "CREDITS.md").read_text(), "# Credits for this recipe\n")
        self.assertEqual((self.dst / "example-model" / "recipe.toml").read_text(), '[recipe]\nname = "example-model"\n')
        # Sync record written
        record = json.loads((self.dst / sync.SYNC_RECORD).read_text())
        self.assertIn("docs/KIT.md", record["files"])
        self.assertIn("kit/recipe_kit/__init__.py", record["files"])
        # Subsequent template-diff is clean (exit 0)
        code2, out2 = _run_cli(["template-diff", "--from", str(self.src), "--prune", str(self.dst)])
        self.assertEqual(code2, 0)
        self.assertIn("clean", out2)

    def test_sync_removes_file_deleted_upstream_via_sync_record(self):
        sync.apply_sync(self.src, self.dst)
        (self.src / "hardware" / "example.toml").unlink()
        diff = sync.diff_template(self.src, self.dst)
        self.assertEqual(diff.removed, ["hardware/example.toml"])
        sync.apply_sync(self.src, self.dst)
        self.assertFalse((self.dst / "hardware" / "example.toml").exists())
        self.assertTrue(sync.diff_template(self.src, self.dst).clean)

    def test_sync_refuses_same_directory(self):
        with self.assertRaises(ValueError):
            sync.apply_sync(self.src, self.src)


if __name__ == "__main__":
    unittest.main()
