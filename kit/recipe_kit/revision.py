"""The kit revision this command runs from, and the refusal of a recipe written for another one."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .manifest import ManifestError, Recipe, in_range

KIT_ROOT = Path(__file__).resolve().parents[2]
KIT_RUNTIME_PARTS = ("bin", "kit", "testkit", "hardware", "templates")


def current(root: Path = KIT_ROOT) -> tuple[str | None, str]:
    """The clean checkout's HEAD, or None and why there is no single revision to name."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)

    if not (root / ".git").exists() and (root / "REVISION").is_file():  # a bundle's copy of the kit
        return (root / "REVISION").read_text().strip(), ""
    head = git("rev-parse", "--verify", "HEAD")
    if head.returncode != 0 or not (root / ".git").exists():
        return None, f"{root} is not a git checkout of the kit"
    if git("status", "--porcelain").stdout.strip():
        return None, f"the kit checkout {root} has uncommitted changes"
    return head.stdout.strip(), ""


def _kit_unchanged_since(pinned: str, head: str, root: Path = KIT_ROOT) -> bool:
    """True when PINNED is an ancestor of HEAD in ROOT and none of the kit runtime paths changed since PINNED."""
    if not (root / ".git").exists():
        return False
    anc = subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", pinned, head], capture_output=True)
    if anc.returncode != 0:
        return False
    diff = subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", pinned, head, "--", *KIT_RUNTIME_PARTS],
        capture_output=True,
    )
    return diff.returncode == 0


def require(recipe: Recipe, dev: bool = False, root: Path = KIT_ROOT) -> str:
    """The kit revision to stamp on what runs; refuse a recipe pinned to another revision unless DEV.

    A recipe hosted beside the kit in a copy repo may set `[kit] rev = "self"` (accepting any clean checkout of the
    host kit) or pin an ancestor commit whose kit runtime files have not changed since that commit."""
    try:
        import tensorfold_testkit
    except ImportError:
        raise ManifestError(f"tensorfold_testkit is not importable; run the kit from {KIT_ROOT}/bin/recipe") from None
    if not in_range(tensorfold_testkit.__version__, recipe.testkit):
        raise ManifestError(
            f"{recipe.path}: [kit] testkit {recipe.testkit!r} excludes testkit {tensorfold_testkit.__version__}"
        )
    rev, why = current(root)
    if recipe.kit_rev == "self":
        if rev:
            return rev
        if dev:
            return f"dev:{rev or 'unknown'}"
        raise ManifestError(f'{recipe.path}: [kit] rev is "self", but {why}; clean the kit checkout, or pass --kit-dev')
    if rev == recipe.kit_rev or (rev and _kit_unchanged_since(recipe.kit_rev, rev, root)):
        return rev
    if dev:
        return f"dev:{rev or 'unknown'}"
    found = f"this kit is {rev}" if rev else why
    raise ManifestError(
        f"{recipe.path}: [kit] rev is {recipe.kit_rev}, but {found}; check out that revision, or pass --kit-dev"
    )
