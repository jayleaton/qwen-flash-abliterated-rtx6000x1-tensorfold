"""Shared gate inputs a recipe names as testkit:NAME instead of carrying a copy."""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "testkit:"
SETS = {"office-grounded": "office-grounded.jsonl", "office-tools": "office-tools.json", "mmlu200": "mmlu200.jsonl"}


def resolve(value: str | Path, root: Path | None = None) -> Path:
    """A testkit:NAME set's file, else the path itself (under root when given)."""
    text = str(value)
    if not text.startswith(PREFIX):
        return Path(text) if root is None else root / text
    name = text.removeprefix(PREFIX)
    if name not in SETS:
        raise ValueError(f"{text}: no such testkit set (known: {', '.join(SETS)})")
    return HERE / SETS[name]
