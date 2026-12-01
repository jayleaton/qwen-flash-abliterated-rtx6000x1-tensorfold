"""Sync template-owned kit files into a recipe copy repo, and diff drift between them."""

from __future__ import annotations

import argparse
import difflib
import json
import os
import posixpath
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__, revision

SYNC_DIRS = ("bin", "kit", "testkit", "hardware", "templates", "scripts", "tests")
SYNC_FILES = ("Makefile", "pyproject.toml", "CONTRIBUTING.md")
SYNC_DOCS_DIR = "docs"
SYNC_RECORD = ".kit-sync.json"
SKIP_PARTS = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
MD_LINK = re.compile(r"(\[[^\]]+\]\()([^)\s]+)(\))")


@dataclass
class Diff:
    """Differences between a kit source checkout and a destination recipe copy."""

    source: Path
    dest: Path
    kit_rev: str | None
    added: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    mapping: dict[str, Path] = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return not (self.added or self.modified or self.removed)


def _is_recipe_copy(dest: Path) -> bool:
    """A recipe copy hosts one or more <recipe>/recipe.toml directories or already carries docs/KIT.md."""
    if (dest / "docs" / "KIT.md").is_file():
        return True
    if not dest.is_dir():
        return False
    for child in dest.iterdir():
        if child.is_dir() and child.name not in ("tests", "templates", ".git") and (child / "recipe.toml").is_file():
            return True
    return False


def _list_source_paths(source: Path, prefixes: tuple[str, ...]) -> list[str]:
    """Repo-relative file paths under PREFIXES in SOURCE, using git when available."""
    if (source / ".git").exists():
        run = subprocess.run(
            ["git", "-C", str(source), "ls-files", "-z", "-co", "--exclude-standard", "--", *prefixes],
            capture_output=True,
            text=True,
        )
        if run.returncode == 0:
            return sorted(
                name
                for name in filter(None, run.stdout.split("\0"))
                if (source / name).is_file() and not (SKIP_PARTS & set(Path(name).parts)) and not name.endswith(".pyc")
            )
    found: list[str] = []
    for prefix in prefixes:
        target = source / prefix
        if target.is_file():
            found.append(prefix)
        elif target.is_dir():
            for path in target.rglob("*"):
                if not path.is_file():
                    continue
                rel = path.relative_to(source)
                if SKIP_PARTS & set(rel.parts) or rel.suffix == ".pyc":
                    continue
                found.append(rel.as_posix())
    return sorted(set(found))


def _expected_map(source: Path, dest: Path) -> dict[str, Path]:
    """Destination relative path -> source file path for every template-owned file."""
    prefixes = (*SYNC_DIRS, *SYNC_FILES, SYNC_DOCS_DIR)
    mapping = {rel: source / rel for rel in _list_source_paths(source, prefixes)}
    readme = source / "README.md"
    if readme.is_file():
        dest_readme = "docs/KIT.md" if _is_recipe_copy(dest) else "README.md"
        mapping[dest_readme] = readme
    return dict(sorted(mapping.items()))


def _rewrite_kit_doc_links(text: str) -> str:
    """Adjust repo-root relative Markdown links in README.md when synced to docs/KIT.md."""

    def repl(match: re.Match[str]) -> str:
        prefix, target, suffix = match.groups()
        if target.startswith(("http://", "https://", "mailto:", "#", "/", "../")):
            return match.group(0)
        path, sep, frag = target.partition("#")
        adjusted = posixpath.relpath(path, SYNC_DOCS_DIR)
        return f"{prefix}{adjusted}{sep}{frag}{suffix}"

    return MD_LINK.sub(repl, text)


def _expected_bytes(rel: str, src: Path) -> bytes:
    raw = src.read_bytes()
    if rel == f"{SYNC_DOCS_DIR}/KIT.md":
        return _rewrite_kit_doc_links(raw.decode("utf-8")).encode("utf-8")
    return raw


def _is_executable(path: Path) -> bool:
    return bool(os.stat(path).st_mode & 0o111)


def _same_file(rel: str, src: Path, dst: Path) -> bool:
    return _expected_bytes(rel, src) == dst.read_bytes() and _is_executable(src) == _is_executable(dst)


def _previously_synced(dest: Path) -> list[str]:
    record = dest / SYNC_RECORD
    if not record.is_file():
        return []
    try:
        data = json.loads(record.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    files = data.get("files", [])
    return [f for f in files if isinstance(f, str)] if isinstance(files, list) else []


def _kit_rev(source: Path) -> str | None:
    rev, _ = revision.current(source)
    if rev:
        return rev
    head = subprocess.run(["git", "-C", str(source), "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
    return head.stdout.strip() if head.returncode == 0 else None


def diff_template(source: Path, dest: Path, prune: bool = False) -> Diff:
    """Compare template-owned files in SOURCE against DEST."""
    source, dest = source.resolve(), dest.resolve()
    if not (source / "kit" / "recipe_kit").is_dir():
        raise ValueError(f"{source} is not a tensorfold-recipe-kit checkout")
    if not dest.is_dir():
        raise ValueError(f"{dest} is not a directory")
    mapping = _expected_map(source, dest)
    added, modified = [], []
    for rel, src in mapping.items():
        dst = dest / rel
        if not dst.is_file():
            added.append(rel)
        elif not _same_file(rel, src, dst):
            modified.append(rel)
    stale = {rel for rel in _previously_synced(dest) if rel not in mapping and (dest / rel).is_file()}
    if prune:
        for rel in _list_source_paths(dest, SYNC_DIRS):
            if rel not in mapping and (dest / rel).is_file():
                stale.add(rel)
    return Diff(source, dest, _kit_rev(source), sorted(added), sorted(modified), sorted(stale), mapping)


def format_patch(diff: Diff) -> str:
    """Unified diff across added, modified and removed text files."""
    chunks: list[str] = []
    for rel in sorted({*diff.added, *diff.modified, *diff.removed}):
        dst = diff.dest / rel
        src = diff.mapping.get(rel)
        old_bytes = dst.read_bytes() if dst.is_file() else b""
        new_bytes = _expected_bytes(rel, src) if src and src.is_file() else b""
        if b"\0" in old_bytes[:8192] or b"\0" in new_bytes[:8192]:
            chunks.append(f"Binary files a/{rel} and b/{rel} differ\n")
            continue
        old_lines = old_bytes.decode("utf-8", "replace").splitlines(keepends=True)
        new_lines = new_bytes.decode("utf-8", "replace").splitlines(keepends=True)
        lines = list(difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}"))
        if not lines and dst.is_file() and src and src.is_file() and _is_executable(src) != _is_executable(dst):
            lines = [f"# mode change on {rel}: executable {_is_executable(dst)} -> {_is_executable(src)}\n"]
        chunks.extend(lines)
    return "".join(chunks)


def apply_sync(source: Path, dest: Path, dry_run: bool = False, prune: bool = False) -> Diff:
    """Copy added/modified template files from SOURCE into DEST, remove stale synced files and write .kit-sync.json."""
    source, dest = source.resolve(), dest.resolve()
    if source == dest:
        raise ValueError("source and destination are the same directory")
    diff = diff_template(source, dest, prune=prune)
    if dry_run:
        return diff
    for rel in diff.added + diff.modified:
        src, dst = diff.mapping[rel], dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(_expected_bytes(rel, src))
        dst.chmod(0o755 if _is_executable(src) else 0o644)
    for rel in diff.removed:
        target = dest / rel
        if target.is_file():
            target.unlink()
            _prune_empty_parents(target.parent, dest)
    record = {"kit_rev": diff.kit_rev or "unknown", "kit_version": __version__, "files": sorted(diff.mapping)}
    (dest / SYNC_RECORD).write_text(json.dumps(record, indent=2) + "\n")
    return diff


def _prune_empty_parents(directory: Path, stop: Path) -> None:
    current = directory
    while current != stop and current.is_dir():
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def _summary_lines(diff: Diff, verb: str) -> list[str]:
    rev = (diff.kit_rev or "unknown")[:12]
    if diff.clean:
        return [f"recipe {verb}: clean against kit {rev} ({len(diff.mapping)} template files)"]
    lines = [
        f"recipe {verb}: {len(diff.added)} added, {len(diff.modified)} modified, "
        f"{len(diff.removed)} removed (kit {rev})"
    ]
    lines += [f"  + {rel}" for rel in diff.added]
    lines += [f"  M {rel}" for rel in diff.modified]
    lines += [f"  - {rel}" for rel in diff.removed]
    return lines


def run_diff(args: argparse.Namespace) -> int:
    diff = diff_template(args.source, args.dest, prune=args.prune)
    for line in _summary_lines(diff, "template-diff"):
        print(line)
    if args.patch and not diff.clean:
        print(format_patch(diff), end="")
    return 0 if diff.clean else 1


def run_sync(args: argparse.Namespace) -> int:
    diff = apply_sync(args.source, args.dest, dry_run=args.dry_run, prune=args.prune)
    tag = "sync --dry-run" if args.dry_run else "sync"
    for line in _summary_lines(diff, tag):
        print(line)
    return 0


def add_parser(commands: argparse._SubParsersAction) -> None:
    """Register `recipe template-diff` and `recipe sync` on the top-level parser."""
    td = commands.add_parser("template-diff", help="Diff template-owned kit files in a recipe copy against this kit.")
    td.set_defaults(run=run_diff)
    td.add_argument("dest", type=Path, nargs="?", default=Path("."), help="the recipe copy directory (default: .)")
    td.add_argument(
        "--from",
        dest="source",
        type=Path,
        default=revision.KIT_ROOT,
        help="source kit checkout (default: this kit)",
    )
    td.add_argument("--patch", action="store_true", help="print unified diffs for drifted files")
    td.add_argument("--prune", action="store_true", help="also report extra files under template-owned dirs")

    sy = commands.add_parser("sync", help="Update template-owned kit files in a recipe copy from this kit.")
    sy.set_defaults(run=run_sync)
    sy.add_argument("dest", type=Path, nargs="?", default=Path("."), help="the recipe copy directory (default: .)")
    sy.add_argument(
        "--from",
        dest="source",
        type=Path,
        default=revision.KIT_ROOT,
        help="source kit checkout (default: this kit)",
    )
    sy.add_argument("--dry-run", action="store_true", help="report changes without writing files")
    sy.add_argument("--prune", action="store_true", help="also remove extra files under template-owned dirs")
