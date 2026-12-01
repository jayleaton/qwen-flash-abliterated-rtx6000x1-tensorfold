"""no_regression gate: median ABBA comparisons with per-arm spread noise band and explicit outlier reporting."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

from tensorfold_testkit import receipt

from . import bench, roofline
from .manifest import Engine, ManifestError, Recipe

BASE_REFS = ("origin/main", "main", "origin/master", "master")
MAD_SCALE = 1.4826  # consistent Gaussian scale factor for MAD
OUTLIER_Z = 3.5  # modified z-score threshold for host-interference outliers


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


def evaluate_abba(
    doc: dict,
    hardware_name: str | None = None,
    bar: float | None = None,
    label: str | None = None,
) -> dict:
    """Evaluate arm B against arm A inside one recorded ABBA result/receipt using medians, spread, and outliers."""
    verdict = doc.get("verdict") or {}
    arm_a = verdict.get("a")
    arm_b = verdict.get("b")
    hw = hardware_name or doc.get("hardware") or "unknown"
    eff_bar = float(bar if bar is not None else doc.get("bar", verdict.get("bar", 0.03)))
    if not arm_a or not arm_b:
        return _skipped(hw, str(arm_b or "unknown"), eff_bar, "ABBA result missing arm names")
    return evaluate(
        doc,
        arm_b,
        hw,
        eff_bar,
        None,
        label or str(arm_a),
        doc,
        base_target_override=arm_a,
    )


def evaluate(
    result: dict,
    target: str,
    hardware_name: str,
    bar: float,
    base_ref: str | None,
    base_label: str | None,
    base_doc: dict | None,
    base_target_override: str | None = None,
) -> dict:
    """Compare TARGET's per-cell medians against BASE_DOC using a noise band from per-arm spread; report outliers."""
    if base_doc is None:
        where = f" on {base_ref}" if base_ref else ""
        return _skipped(hardware_name, target, bar, f"no base bench receipt for hardware {hardware_name}{where}")
    base_verdict = base_doc.get("verdict") or {}
    base_means_by = base_verdict.get("means") or {}
    base_target = base_target_override or _pick_target(base_means_by, target, base_verdict)
    base_means = base_means_by.get(base_target, {}) if base_target else {}
    cur_means = (result.get("verdict") or {}).get("means", {}).get(target, {})
    base_series = _arm_series(base_doc, base_target) if base_target else {}
    cur_series = _arm_series(result, target)
    cell_names = list(dict.fromkeys([*cur_series, *cur_means]))
    cells: dict[str, dict] = {}
    regressions: list[str] = []
    excluded_all: list[dict] = []
    for cell in cell_names:
        cur_stat = _summarize_arm(cur_series.get(cell), cur_means.get(cell), "current", target, cell, bar)
        base_stat = _summarize_arm(base_series.get(cell), base_means.get(cell), "base", base_target or "", cell, bar)
        if cur_stat is None or base_stat is None or base_stat["median"] <= 0:
            continue
        cur_val = cur_stat["median"]
        base_val = base_stat["median"]
        change = cur_val / base_val - 1.0
        noise_band = max(bar, base_stat["spread"] + cur_stat["spread"])
        regressed = change <= -noise_band
        cell_outliers = [*base_stat["excluded"], *cur_stat["excluded"]]
        excluded_all.extend(cell_outliers)
        cells[cell] = {
            "base": round(base_val, 3),
            "current": round(cur_val, 3),
            "change": round(change, 6),
            "base_spread": round(base_stat["spread"], 6),
            "current_spread": round(cur_stat["spread"], 6),
            "noise_band": round(noise_band, 6),
            "base_samples": base_stat["kept"],
            "current_samples": cur_stat["kept"],
            "regressed": regressed,
            "excluded_outliers": cell_outliers,
        }
        if regressed:
            regressions.append(
                f"{cell}: {cur_val:.1f} vs base {base_val:.1f} "
                f"({change * 100:+.1f}%, noise band -{noise_band * 100:.1f}%)"
            )
    if not cells:
        return _skipped(hardware_name, target, bar, "no overlapping headline cells with base bench receipt")
    passed = not regressions
    return {
        "status": "pass" if passed else "fail",
        "passed": passed,
        "statistic": "median",
        "hardware": hardware_name,
        "target": target,
        "base_ref": base_ref,
        "base_receipt": base_label,
        "base_target": base_target,
        "bar": bar,
        "cells": cells,
        "regressions": regressions,
        "excluded_outliers": excluded_all,
    }


def summary(gate: dict) -> str:
    """One-line human-readable summary of the no_regression gate outcome, including any excluded outliers."""
    if gate.get("status") == "skipped":
        return f"no_regression: skipped ({gate.get('reason', 'no base receipt')})"
    src = f"{gate['base_ref']}:{gate['base_receipt']}" if gate.get("base_ref") else str(gate.get("base_receipt"))
    bar_pct = f"{gate['bar'] * 100:.1f}%"
    outliers = gate.get("excluded_outliers") or []
    outlier_note = ""
    if outliers:
        parts = [
            f"{o['arm']}#{o['sample_index']} {o['cell']}={o['value']:.1f} ({o['deviation'] * 100:+.1f}%)"
            for o in outliers
        ]
        outlier_note = f" | excluded {len(outliers)} outlier(s): " + ", ".join(parts)
    if gate.get("passed"):
        deltas = ", ".join(f"{c} {row['change'] * 100:+.1f}%" for c, row in gate.get("cells", {}).items())
        return f"no_regression: PASS vs {src} ({gate['hardware']}, bar {bar_pct}): {deltas}{outlier_note}"
    details = "; ".join(gate.get("regressions", []))
    return f"no_regression: FAIL vs {src} ({gate['hardware']}, bar {bar_pct}): {details}{outlier_note}"


def _arm_series(doc: dict, arm: str) -> dict[str, list[tuple[int, str, float]]]:
    """Collect (1-based sample index, salt, value) per metric for ARM from doc['samples']."""
    series: dict[str, list[tuple[int, str, float]]] = {}
    for idx, sample in enumerate(doc.get("samples") or [], 1):
        if not isinstance(sample, dict) or sample.get("arm") != arm:
            continue
        salt = str(sample.get("salt") or "")
        for cell, val in (sample.get("metrics") or {}).items():
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                series.setdefault(cell, []).append((idx, salt, float(val)))
    return series


def _summarize_arm(
    points: list[tuple[int, str, float]] | None,
    fallback: object,
    side: str,
    arm: str,
    cell: str,
    bar: float,
) -> dict | None:
    """Compute robust median, per-arm relative spread, and explicitly reported excluded outliers for one arm-cell."""
    if not points:
        if isinstance(fallback, (int, float)) and not isinstance(fallback, bool) and fallback > 0:
            return {"median": float(fallback), "spread": 0.0, "kept": 0, "excluded": []}
        return None
    kept, excluded = _filter_outliers(points, side, arm, cell, bar)
    vals = [v for _, _, v in kept]
    med = float(statistics.median(vals))
    spread = (max(vals) - min(vals)) / (2.0 * med) if len(vals) >= 2 and med > 0 else 0.0
    return {"median": med, "spread": spread, "kept": len(vals), "excluded": excluded}


def _filter_outliers(
    points: list[tuple[int, str, float]],
    side: str,
    arm: str,
    cell: str,
    bar: float,
) -> tuple[list[tuple[int, str, float]], list[dict]]:
    """Flag single-cell host-interference outliers (>3.5 MAD-sigma AND >bar from arm median); never drop >= half."""
    if len(points) < 3:
        return points, []
    vals = [v for _, _, v in points]
    med = float(statistics.median(vals))
    if med <= 0:
        return points, []
    mad = float(statistics.median(abs(v - med) for v in vals))
    cutoff = max(OUTLIER_Z * MAD_SCALE * mad, bar * med)
    flagged = [pt for pt in points if abs(pt[2] - med) > cutoff]
    if not flagged or 2 * len(flagged) >= len(points):
        return points, []
    flagged_ids = {id(pt) for pt in flagged}
    kept = [pt for pt in points if id(pt) not in flagged_ids]
    excluded = [
        {
            "side": side,
            "arm": arm,
            "cell": cell,
            "sample_index": idx,
            **({"salt": salt} if salt else {}),
            "value": round(val, 3),
            "arm_median": round(med, 3),
            "deviation": round(val / med - 1.0, 6),
        }
        for idx, salt, val in flagged
    ]
    return kept, excluded


def _skipped(hardware_name: str, target: str, bar: float, reason: str) -> dict:
    return {
        "status": "skipped",
        "passed": True,
        "statistic": "median",
        "hardware": hardware_name,
        "target": target,
        "bar": bar,
        "reason": reason,
        "cells": {},
        "regressions": [],
        "excluded_outliers": [],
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
