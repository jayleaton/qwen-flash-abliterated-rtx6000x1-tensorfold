"""no_regression gate: compare a bench run against the base branch's bench receipt for the same hardware key."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from tensorfold_testkit import receipt

from . import bench, roofline
from .manifest import Engine, ManifestError, Recipe

BASE_REFS = ("origin/main", "main", "origin/master", "master")


def add_bench_args(sub: argparse.ArgumentParser) -> None:
    """Register the no_regression gate CLI options on `recipe bench`."""
    sub.add_argument("--base-ref", help="git ref holding the base branch's bench receipt (default: origin/main)")
    sub.add_argument("--base-receipt", type=Path, help="explicit base bench receipt JSON to compare against")
    sub.add_argument("--no-base-check", action="store_true", help="skip comparing against the base branch receipt")


def finish_bench(recipe: Recipe, spec: Engine, hw, args, options: dict, out: Path, result: dict) -> dict:
    """Run no_regression, attach roofline, write the bench receipt, and return the no_regression gate result."""
    skip_base = args.no_base_check or (args.quick and args.base_receipt is None)
    reg = check_bench(recipe, result, args.b, hw.name, options["bar"], args.base_ref, args.base_receipt, skip_base)
    print(summary(reg))
    a_arm = result["arms"].get(args.a, {})
    head = bench.head(
        recipe,
        args.kit,
        spec,
        hw,
        tp=a_arm.get("tp", 1),
        pp=a_arm.get("pp", 1),
        mock=args.mock,
        gpus=options.get("gpus"),
    )
    roof = roofline.evaluate_bench(result, hw, recipe.model_exacts, args.nsys)
    body = {"mock": args.mock, **result, "no_regression": reg, **({"roofline": roof} if roof else {})}
    dest = args.receipt or out / "receipt.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    path = receipt.write(dest, "bench", head, body)
    print(f"receipt: {path}", file=sys.stderr)
    return reg


def check_bench(
    recipe: Recipe,
    result: dict,
    target: str,
    hardware_name: str,
    bar: float,
    base_ref: str | None = None,
    base_receipt: Path | None = None,
    skip: bool = False,
) -> dict:
    """Locate the base receipt for HARDWARE_NAME and evaluate TARGET's headline cells against it."""
    if skip:
        return _skipped(hardware_name, target, bar, "disabled by --no-base-check")
    ref, label, base_doc = find_base_receipt(recipe, hardware_name, base_ref=base_ref, base_receipt=base_receipt)
    return evaluate(result, target, hardware_name, bar, ref, label, base_doc)


def find_base_receipt(
    recipe: Recipe,
    hardware_name: str,
    base_ref: str | None = None,
    base_receipt: Path | None = None,
) -> tuple[str | None, str | None, dict | None]:
    """Return (ref, label, receipt_doc) for the base branch's bench receipt matching HARDWARE_NAME."""
    if base_receipt is not None:
        doc = _load_file(base_receipt)
        _require_bench_hw(doc, hardware_name, str(base_receipt))
        return None, base_receipt.name, doc
    repo = _git_root(recipe.root)
    if repo is None:
        if base_ref:
            raise ManifestError(f"--base-ref {base_ref}: {recipe.root} is not inside a git repository")
        return None, None, None
    ref = _resolve_ref(repo, base_ref)
    if ref is None:
        if base_ref:
            raise ManifestError(f"--base-ref {base_ref}: ref not found in {repo}")
        return None, None, None
    rel = recipe.root.resolve().relative_to(repo.resolve()).as_posix()
    prefix = "receipts" if rel == "." else f"{rel}/receipts"
    candidates = _list_candidates(repo, ref, prefix, hardware_name)
    for rel_path in candidates:
        doc = _git_json(repo, ref, rel_path)
        if not isinstance(doc, dict) or doc.get("kind") != "bench":
            continue
        if doc.get("hardware") != hardware_name:
            continue
        if not isinstance((doc.get("verdict") or {}).get("means"), dict):
            continue
        return ref, rel_path, doc
    return ref, None, None


def evaluate(
    result: dict,
    target: str,
    hardware_name: str,
    bar: float,
    base_ref: str | None,
    base_label: str | None,
    base_doc: dict | None,
) -> dict:
    """Compare TARGET's measured headline cells against BASE_DOC; fail if any cell falls below -BAR."""
    if base_doc is None:
        where = f" on {base_ref}" if base_ref else ""
        return _skipped(hardware_name, target, bar, f"no base bench receipt for hardware {hardware_name}{where}")
    base_verdict = base_doc.get("verdict") or {}
    base_means_by = base_verdict.get("means") or {}
    base_target = _pick_target(base_means_by, target, base_verdict)
    base_means = base_means_by.get(base_target, {}) if base_target else {}
    cur_means = (result.get("verdict") or {}).get("means", {}).get(target, {})
    cells: dict[str, dict] = {}
    regressions: list[str] = []
    for cell, cur_val in cur_means.items():
        base_val = base_means.get(cell)
        if not isinstance(cur_val, (int, float)) or not isinstance(base_val, (int, float)) or base_val <= 0:
            continue
        change = float(cur_val) / float(base_val) - 1.0
        regressed = change <= -bar
        cells[cell] = {
            "base": round(float(base_val), 3),
            "current": round(float(cur_val), 3),
            "change": round(change, 6),
            "regressed": regressed,
        }
        if regressed:
            regressions.append(
                f"{cell}: {cur_val:.1f} vs base {base_val:.1f} ({change * 100:+.1f}%, limit -{bar * 100:.1f}%)"
            )
    if not cells:
        return _skipped(hardware_name, target, bar, "no overlapping headline cells with base bench receipt")
    passed = not regressions
    return {
        "status": "pass" if passed else "fail",
        "passed": passed,
        "hardware": hardware_name,
        "target": target,
        "base_ref": base_ref,
        "base_receipt": base_label,
        "base_target": base_target,
        "bar": bar,
        "cells": cells,
        "regressions": regressions,
    }


def summary(gate: dict) -> str:
    """One-line human-readable summary of the no_regression gate outcome."""
    if gate.get("status") == "skipped":
        return f"no_regression: skipped ({gate.get('reason', 'no base receipt')})"
    src = f"{gate['base_ref']}:{gate['base_receipt']}" if gate.get("base_ref") else str(gate.get("base_receipt"))
    bar_pct = f"{gate['bar'] * 100:.1f}%"
    if gate.get("passed"):
        deltas = ", ".join(f"{c} {row['change'] * 100:+.1f}%" for c, row in gate.get("cells", {}).items())
        return f"no_regression: PASS vs {src} ({gate['hardware']}, bar {bar_pct}): {deltas}"
    details = "; ".join(gate.get("regressions", []))
    return f"no_regression: FAIL vs {src} ({gate['hardware']}, bar {bar_pct}): {details}"


def _skipped(hardware_name: str, target: str, bar: float, reason: str) -> dict:
    return {
        "status": "skipped",
        "passed": True,
        "hardware": hardware_name,
        "target": target,
        "bar": bar,
        "reason": reason,
        "cells": {},
        "regressions": [],
    }


def _pick_target(means_by: dict, target: str, verdict: dict) -> str | None:
    for cand in (target, "default", verdict.get("b"), verdict.get("a")):
        if cand and cand in means_by:
            return cand
    return next(iter(means_by), None)


def _load_file(path: Path) -> dict:
    if not path.is_file():
        raise ManifestError(f"--base-receipt {path}: file not found")
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise ManifestError(f"--base-receipt {path}: {err}") from None
    if not isinstance(doc, dict):
        raise ManifestError(f"--base-receipt {path}: expected JSON object")
    return doc


def _require_bench_hw(doc: dict, hardware_name: str, label: str) -> None:
    if doc.get("kind") != "bench":
        raise ManifestError(f"--base-receipt {label}: kind is {doc.get('kind')!r}, expected 'bench'")
    if doc.get("hardware") and doc.get("hardware") != hardware_name:
        raise ManifestError(f"--base-receipt {label}: hardware is {doc.get('hardware')!r}, expected {hardware_name!r}")


def _git_root(root: Path) -> Path | None:
    proc = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    return Path(proc.stdout.strip()) if proc.returncode == 0 and proc.stdout.strip() else None


def _resolve_ref(repo: Path, explicit: str | None) -> str | None:
    refs = (explicit,) if explicit else BASE_REFS
    for ref in refs:
        proc = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "-q", ref], capture_output=True)
        if proc.returncode == 0:
            return ref
    return None


def _list_candidates(repo: Path, ref: str, prefix: str, hardware_name: str) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", ref, "--", prefix],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return []
    paths = [line.strip() for line in proc.stdout.splitlines() if line.strip().endswith(".json")]
    hw_dir = f"{prefix}/{hardware_name}/"

    def rank(p: str) -> tuple[int, int, str]:
        in_hw = 0 if p.startswith(hw_dir) else 1
        name = Path(p).name
        is_bench = 0 if name == "bench-receipt.json" else (1 if "bench" in name else 2)
        return (in_hw, is_bench, p)

    return sorted(paths, key=rank)


def _git_json(repo: Path, ref: str, rel_path: str) -> dict | None:
    proc = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{rel_path}"], capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout)
    except ValueError:
        return None
