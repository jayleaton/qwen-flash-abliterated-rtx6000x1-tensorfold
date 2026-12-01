"""kit revision checks: self-pin ancestor check and [kit] rev = "self"."""

import tempfile
import unittest
from pathlib import Path

from recipe_kit import manifest, revision
from test_engine import HEAD, git


def _recipe_toml(kit_rev: str) -> str:
    body = HEAD.replace('rev = "' + "c" * 40 + '"', f'rev = "{kit_rev}"')
    return (
        body
        + '[engine.cuda]\nrepo = "https://github.com/example/TensorFold.git"\n'
        + f'rev = "{"a" * 40}"\ntree = "{"b" * 40}"\n'
    )


class RevisionSelfPinTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "copy-repo"
        self.recipe_dir = self.repo / "hosted-recipe"
        for rel, text in (
            ("bin/recipe", "#!/usr/bin/env bash\n"),
            ("kit/recipe_kit/__init__.py", '__version__ = "0.2.12"\n'),
            ("testkit/pyproject.toml", 'name = "t"\n'),
            ("hardware/example.toml", "[hardware]\narch = 120\n"),
            ("templates/recipe/README.md", "# Template\n"),
        ):
            path = self.repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        git(self.repo, "init", "-q")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "kit import")
        self.commit_a = git(self.repo, "rev-parse", "HEAD")

    def tearDown(self):
        self.tmp.cleanup()

    def test_ancestor_pin_passes_when_only_recipe_files_change_and_fails_when_kit_changes(self):
        self.recipe_dir.mkdir(parents=True)
        (self.recipe_dir / "recipe.toml").write_text(_recipe_toml(self.commit_a))
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "add hosted recipe pinning commit A")
        commit_b = git(self.repo, "rev-parse", "HEAD")

        recipe = manifest.load(self.recipe_dir)
        self.assertEqual(revision.require(recipe, root=self.repo), commit_b)

        # Editing recipe docs still passes without --kit-dev
        (self.recipe_dir / "README.md").write_text("# Docs\n")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "update recipe docs")
        commit_c = git(self.repo, "rev-parse", "HEAD")
        self.assertEqual(revision.require(recipe, root=self.repo), commit_c)

        # Changing kit runtime files breaks the ancestor pin until re-pinned or --kit-dev
        (self.repo / "kit" / "recipe_kit" / "__init__.py").write_text('__version__ = "0.2.13"\n')
        git(self.repo, "commit", "-qam", "edit kit")
        with self.assertRaisesRegex(manifest.ManifestError, "pass --kit-dev"):
            revision.require(recipe, root=self.repo)
        self.assertTrue(revision.require(recipe, dev=True, root=self.repo).startswith("dev:"))

    def test_self_rev_accepts_clean_checkout_and_refuses_dirty(self):
        self.recipe_dir.mkdir(parents=True)
        (self.recipe_dir / "recipe.toml").write_text(_recipe_toml("self"))
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "add hosted recipe with self rev")
        head = git(self.repo, "rev-parse", "HEAD")

        recipe = manifest.load(self.recipe_dir)
        self.assertEqual(revision.require(recipe, root=self.repo), head)

        # Dirty working tree refuses without --kit-dev
        (self.repo / "kit" / "recipe_kit" / "__init__.py").write_text('__version__ = "dirty"\n')
        with self.assertRaisesRegex(manifest.ManifestError, 'rev is "self"'):
            revision.require(recipe, root=self.repo)
        self.assertEqual(revision.require(recipe, dev=True, root=self.repo), "dev:unknown")


if __name__ == "__main__":
    unittest.main()
