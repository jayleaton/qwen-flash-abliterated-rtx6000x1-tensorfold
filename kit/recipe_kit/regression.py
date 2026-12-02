"""Fail-closed no_regression gate: medians, capped noise band, config parity, staleness, and outlier reporting."""

from __future__ import annotations

import argparse
import datetime
import json
import math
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
MAX_BAR = 0.05  # hard ceiling on [bench] bar so manifests cannot waive regressions
MAX_ARM_SPREAD = 0.05  # per-arm spread contribution cap so a noisy arm cannot widen the band unboundedly
MAX_NOISE_BAND = 0.10  # hard cap on the combined spread noise band
MAX_BASE_AGE_DAYS = 90  # reject base receipts older than 90 days
CONFIG_KEYS = ("context", "parallel", "prompt_cache_gib", "tp", "pp", "gpu_count")


def add_bench_args(sub: argparse.ArgumentParser) -> None:
    """Register the no_regression gate CLI options on `recipe bench`."""
    sub.add_argument("--base-ref", help="git ref holding the base branch's bench receipt (default: origin/main)")
    sub.add_argument("--base-receipt", type=Path, help="explicit base bench receipt JSON to compare against")
    sub.add_argument("--no-base-check", action="store_true", help="skip comparing against the base branch receipt")


def finish_bench(recipe: Recipe, spec: Engine, hw, args, options: dict, out: Path, result: dict) -> dict:
    """Stamp machine facts from all arms, run fail-closed no_regression, attach roofline, and write the receipt."""
    max_ranks, lead_arm = _max_arm_ranks(result.get("arms") or {}, args.b)
    head = bench.head(
        recipe,
        args.kit,
        spec,
        hw,
        tp=int(lead_arm.get("tp") or 1),
        pp=int(lead_arm.get("pp") or 1),
        mock=args.mock,
        gpus=options.get("gpus"),
        ranks=max_ranks,
    )
    cur_doc = {**result, **head, "mock": args.mock}
    bar = options["bar"]
    if args.no_base_check:
        reg = _outcome("skipped", True, hw.name, args.b, bar, "disabled by --no-base-check")
    elif args.quick and args.base_receipt is None:
        reg = _outcome("fail", False, hw.name, args.b, bar, "--quick without --base-receipt cannot pass no_regression")
    else:
        reg = check_bench(recipe, cur_doc, args.b, hw.name, bar, args.base_ref, args.base_receipt)
    print(summary(reg))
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
    now: datetime.datetime | None = None,
) -> dict:
    """Locate the base receipt for HARDWARE_NAME and evaluate TARGET's headline cells against it."""
    if skip:
        return _outcome("skipped", True, hardware_name, target, bar, "disabled by --no-base-check")
    ref, label, base_doc = find_base_receipt(recipe, hardware_name, base_ref=base_ref, base_receipt=base_receipt)
    return evaluate(result, target, hardware_name, bar, ref, label, base_doc, now=now)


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
    if not isinstance(hardware_name, str) or not hardware_name.strip():
        return None, None, None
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
    fallback: tuple[str, dict] | None = None
    for rel_path in _list_candidates(repo, ref, prefix, hardware_name):
        doc = _git_json(repo, ref, rel_path)
        if not isinstance(doc, dict) or doc.get("kind") != "bench":
            continue
        if not isinstance(doc.get("hardware"), str) or doc["hardware"] != hardware_name:
            continue
        if not isinstance((doc.get("verdict") or {}).get("means"), dict):
            continue
        if not doc.get("mock") and doc.get("dev") is False:
            return ref, rel_path, doc
        fallback = fallback or (rel_path, doc)
    return (ref, fallback[0], fallback[1]) if fallback is not None else (ref, None, None)


def evaluate_abba(
    doc: dict,
    hardware_name: str | None = None,
    bar: float | None = None,
    label: str | None = None,
    now: datetime.datetime | None = None,
) -> dict:
    """Evaluate arm B against arm A inside one recorded ABBA result/receipt using medians, spread, and outliers."""
    verdict = doc.get("verdict") or {}
    arm_a, arm_b = verdict.get("a"), verdict.get("b")
    hw = hardware_name if hardware_name is not None else (doc.get("hardware") or "")
    eff_bar = float(bar if bar is not None else doc.get("bar", verdict.get("bar", 0.03)))
    if not arm_a or not arm_b:
        return _outcome("fail", False, str(hw), str(arm_b or "unknown"), eff_bar, "ABBA result missing arm names")
    return evaluate(doc, arm_b, hw, eff_bar, None, label or str(arm_a), doc, base_target_override=arm_a, now=now)


def evaluate(
    result: dict,
    target: str,
    hardware_name: str,
    bar: float,
    base_ref: str | None,
    base_label: str | None,
    base_doc: dict | None,
    base_target_override: str | None = None,
    now: datetime.datetime | None = None,
    max_age_days: int = MAX_BASE_AGE_DAYS,
) -> dict:
    """Compare TARGET medians against BASE_DOC fail-closed with config parity, staleness, and outlier reporting."""
    if not _valid_bar(bar):
        safe_bar = float(bar) if isinstance(bar, (int, float)) and not isinstance(bar, bool) else 0.0
        why = f"bar {bar!r} outside allowed range (0, {MAX_BAR}]"
        return _outcome("fail", False, str(hardware_name or ""), target, safe_bar, why, base_ref, base_label)
    if not isinstance(hardware_name, str) or not hardware_name.strip():
        return _outcome("fail", False, "", target, bar, "target hardware name is missing", base_ref, base_label)
    if base_doc is None:
        where = f" on {base_ref}" if base_ref else ""
        why = f"no base bench receipt for hardware {hardware_name}{where}"
        return _outcome("fail", False, hardware_name, target, bar, why, base_ref, base_label)
    same_doc = base_doc is result
    base_verdict = base_doc.get("verdict") or {}
    base_means_by = base_verdict.get("means") or {}
    base_target = base_target_override or _pick_target(base_means_by, target, base_verdict)
    problems = _validate_inputs(
        result, target, base_doc, base_target, hardware_name, same_doc=same_doc, now=now, max_age_days=max_age_days
    )
    if problems:
        return _outcome(
            "fail", False, hardware_name, target, bar, "; ".join(problems), base_ref, base_label, base_target, problems
        )
    cells, regressions, excluded_all, overlap = _compare_cells(result, target, base_doc, base_target or "", bar)
    if overlap == 0 and not regressions:
        why = "no overlapping headline cells with base bench receipt"
        return _outcome("fail", False, hardware_name, target, bar, why, base_ref, base_label, base_target)
    passed = not regressions and overlap > 0
    out = _outcome(
        "pass" if passed else "fail",
        passed,
        hardware_name,
        target,
        bar,
        "",
        base_ref,
        base_label,
        base_target,
        regressions,
    )
    out.pop("reason", None)
    out["cells"], out["excluded_outliers"] = cells, excluded_all
    return out


def summary(gate: dict) -> str:
    """One-line human-readable summary of the no_regression gate outcome, including any excluded outliers."""
    if gate.get("status") == "skipped":
        return f"no_regression: skipped ({gate.get('reason', 'disabled')})"
    if gate.get("base_ref") and gate.get("base_receipt"):
        src = f"{gate['base_ref']}:{gate['base_receipt']}"
    else:
        src = str(gate.get("base_receipt") or gate.get("base_ref") or "missing baseline")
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
        deltas = ", ".join(
            f"{c} {row['change'] * 100:+.1f}%"
            for c, row in gate.get("cells", {}).items()
            if row.get("change") is not None
        )
        return f"no_regression: PASS vs {src} ({gate['hardware']}, bar {bar_pct}): {deltas}{outlier_note}"
    details = "; ".join(gate.get("regressions") or [gate.get("reason", "failed")])
    return f"no_regression: FAIL vs {src} ({gate['hardware']}, bar {bar_pct}): {details}{outlier_note}"


def _compare_cells(
    result: dict, target: str, base_doc: dict, base_target: str, bar: float
) -> tuple[dict[str, dict], list[str], list[dict], int]:
    base_means = (base_doc.get("verdict") or {}).get("means", {}).get(base_target, {}) if base_target else {}
    cur_means = (result.get("verdict") or {}).get("means", {}).get(target, {})
    base_series = _arm_series(base_doc, base_target) if base_target else {}
    cur_series = _arm_series(result, target)
    base_cells = list(dict.fromkeys([*base_series, *base_means]))
    cur_cells = list(dict.fromkeys([*cur_series, *cur_means]))
    cells: dict[str, dict] = {}
    regressions: list[str] = []
    excluded_all: list[dict] = []
    overlap = 0
    for cell in list(dict.fromkeys([*base_cells, *cur_cells])):
        if cell not in base_cells:
            continue
        base_stat = _summarize_arm(base_series.get(cell), base_means.get(cell), "base", base_target, cell, bar)
        cur_stat = _summarize_arm(cur_series.get(cell), cur_means.get(cell), "current", target, cell, bar)
        if base_stat is None or base_stat["median"] <= 0:
            regressions.append(f"{cell}: invalid or non-positive base metric")
            cells[cell] = _missing_cell(None, cur_stat, bar)
            continue
        if cur_stat is None:
            excluded_all.extend(base_stat["excluded"])
            cells[cell] = _missing_cell(base_stat, None, bar)
            regressions.append(f"{cell}: missing from current run (base {base_stat['median']:.1f})")
            continue
        overlap += 1
        cur_val, base_val = cur_stat["median"], base_stat["median"]
        change = cur_val / base_val - 1.0
        spread_sum = min(base_stat["spread"], MAX_ARM_SPREAD) + min(cur_stat["spread"], MAX_ARM_SPREAD)
        noise_band = min(MAX_NOISE_BAND, max(bar, spread_sum))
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
    return cells, regressions, excluded_all, overlap


def _max_arm_ranks(arms: dict, preferred: str) -> tuple[int, dict]:
    """Return (max_ranks across all arms, lead arm dict for tp/pp)."""
    valid = [a for a in arms.values() if isinstance(a, dict)]
    if not valid:
        return 1, {}
    max_arm = max(valid, key=_arm_ranks)
    max_ranks = _arm_ranks(max_arm)
    pref = arms.get(preferred)
    return (max_ranks, pref) if isinstance(pref, dict) and _arm_ranks(pref) == max_ranks else (max_ranks, max_arm)


def _arm_ranks(arm: dict) -> int:
    ranks = _as_pos_int(arm.get("ranks"))
    return ranks if ranks is not None else (_as_pos_int(arm.get("tp")) or 1) * (_as_pos_int(arm.get("pp")) or 1)


def _valid_bar(bar: object) -> bool:
    return isinstance(bar, (int, float)) and not isinstance(bar, bool) and math.isfinite(bar) and 0 < bar <= MAX_BAR


def _validate_inputs(
    result: dict,
    target: str,
    base_doc: dict,
    base_target: str | None,
    hardware_name: str,
    *,
    same_doc: bool,
    now: datetime.datetime | None,
    max_age_days: int,
) -> list[str]:
    problems: list[str] = []
    base_hw = base_doc.get("hardware")
    if not isinstance(base_hw, str) or not base_hw.strip() or base_hw != hardware_name:
        problems.append(f"base receipt hardware is {base_hw!r}, expected {hardware_name!r}")
    if "hardware" in result and (not isinstance(result.get("hardware"), str) or result["hardware"] != hardware_name):
        problems.append(f"current receipt hardware is {result.get('hardware')!r}, expected {hardware_name!r}")
    for side_label, doc, arm_name in (("current run", result, target), ("base receipt", base_doc, base_target)):
        if _is_mock(doc, arm_name):
            problems.append(f"{side_label} is a mock receipt")
        if _is_dev(doc):
            problems.append(f"{side_label} is a dev receipt")
    if not same_doc and base_doc.get("dev") is not False:
        problems.append("base receipt must stamp dev: false")
    if not same_doc and (stale := _staleness_error(base_doc.get("written"), now, max_age_days)):
        problems.append(stale)
    cur_unequal = _sample_unequal(result, None if same_doc else target)
    if cur_unequal > 0:
        problems.append(f"current run has unequal={cur_unequal} token-hash mismatches")
    if not same_doc and (base_unequal := _sample_unequal(base_doc, base_target)) > 0:
        problems.append(f"base arm {base_target!r} has unequal={base_unequal} token-hash mismatches")
    problems.extend(_config_parity_errors(result, target, base_doc, base_target, require_all=not same_doc))
    return problems


def _is_dev(doc: dict) -> bool:
    return bool(doc.get("dev")) or str(doc.get("kit") or "").startswith("dev:")


def _is_mock(doc: dict, arm_name: str | None) -> bool:
    arm = (doc.get("arms") or {}).get(arm_name) if arm_name else None
    return bool(doc.get("mock")) or (isinstance(arm, dict) and bool(arm.get("mock")))


def _staleness_error(written: object, now: datetime.datetime | None, max_age_days: int) -> str | None:
    if not isinstance(written, str) or not written.strip():
        return "base receipt missing valid 'written' timestamp"
    text = written.strip()
    try:
        dt = datetime.datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    except ValueError:
        return "base receipt missing valid 'written' timestamp"
    dt = dt.replace(tzinfo=datetime.UTC) if dt.tzinfo is None else dt.astimezone(datetime.UTC)
    ref_now = now or datetime.datetime.now(datetime.UTC)
    ref_now = ref_now.replace(tzinfo=datetime.UTC) if ref_now.tzinfo is None else ref_now
    age_days = (ref_now - dt).total_seconds() / 86400.0
    if age_days > max_age_days:
        return f"base receipt is stale ({age_days:.1f} days old, max {max_age_days})"
    return f"base receipt timestamp {written!r} is in the future" if age_days < -1.0 else None


def _sample_unequal(doc: dict, arm: str | None) -> int:
    return sum(
        val
        for s in doc.get("samples") or []
        if isinstance(s, dict) and (arm is None or s.get("arm") == arm) and (val := _as_pos_int(s.get("unequal")))
    )


def _config_parity_errors(
    result: dict, target: str, base_doc: dict, base_target: str | None, *, require_all: bool
) -> list[str]:
    cur_cfg, base_cfg = _extract_config(result, target), _extract_config(base_doc, base_target)
    errors: list[str] = []
    for key in CONFIG_KEYS:
        cur_val, base_val = cur_cfg[key], base_cfg[key]
        if cur_val is None and base_val is None:
            if require_all:
                errors.append(f"missing config field {key} on current and base receipts")
        elif cur_val is None or base_val is None:
            errors.append(f"missing config field {key} (current={cur_val!r}, base={base_val!r})")
        elif cur_val != base_val:
            errors.append(f"config mismatch on {key}: current {cur_val!r} vs base {base_val!r}")
    return errors


def _extract_config(doc: dict, arm_name: str | None) -> dict[str, object]:
    arms = doc.get("arms") if isinstance(doc.get("arms"), dict) else {}
    arm = arms.get(arm_name) if arm_name and isinstance(arms.get(arm_name), dict) else {}
    args = arm.get("args") if isinstance(arm.get("args"), list) else []
    machine = doc.get("machine") if isinstance(doc.get("machine"), dict) else {}
    tp, pp = (
        _as_pos_int(arm.get("tp")) or _as_pos_int(machine.get("tp")),
        _as_pos_int(arm.get("pp")) or _as_pos_int(machine.get("pp")),
    )
    gpus = _as_pos_int(machine.get("gpu_count")) or _as_pos_int(arm.get("ranks")) or (tp * pp if tp and pp else None)
    return {
        "context": _flag_val(args, "--context") or _nonempty_str(arm.get("context")),
        "parallel": _flag_val(args, "--parallel") or _nonempty_str(arm.get("parallel")),
        "prompt_cache_gib": _nonempty_str(arm.get("prompt_cache_gib")) or _flag_val(args, "--prompt-cache-gib"),
        "tp": tp,
        "pp": pp,
        "gpu_count": gpus,
    }


def _flag_val(args: list, flag: str) -> str | None:
    return next((_nonempty_str(args[i + 1]) for i, x in enumerate(args[:-1]) if x == flag), None)


def _nonempty_str(val: object) -> str | None:
    return None if val is None or isinstance(val, bool) else (str(val).strip() or None)


def _as_pos_int(val: object) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None


def _missing_cell(base_stat: dict | None, cur_stat: dict | None, bar: float) -> dict:
    return {
        "base": round(base_stat["median"], 3) if base_stat else None,
        "current": round(cur_stat["median"], 3) if cur_stat else None,
        "change": None,
        "base_spread": round(base_stat["spread"], 6) if base_stat else None,
        "current_spread": round(cur_stat["spread"], 6) if cur_stat else None,
        "noise_band": round(bar, 6),
        "base_samples": base_stat["kept"] if base_stat else 0,
        "current_samples": cur_stat["kept"] if cur_stat else 0,
        "regressed": True,
        "missing": cur_stat is None,
        "excluded_outliers": base_stat["excluded"] if base_stat else [],
    }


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
    points: list[tuple[int, str, float]] | None, fallback: object, side: str, arm: str, cell: str, bar: float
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
    points: list[tuple[int, str, float]], side: str, arm: str, cell: str, bar: float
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


def _outcome(
    status: str,
    passed: bool,
    hardware_name: str,
    target: str,
    bar: float,
    reason: str,
    base_ref: str | None = None,
    base_receipt: str | None = None,
    base_target: str | None = None,
    regressions: list[str] | None = None,
) -> dict:
    regs = [] if passed else (list(regressions) if regressions is not None else [reason])
    return {
        "status": status,
        "passed": passed,
        "statistic": "median",
        "hardware": hardware_name,
        "target": target,
        "base_ref": base_ref,
        "base_receipt": base_receipt,
        "base_target": base_target,
        "bar": bar,
        "reason": reason,
        "cells": {},
        "regressions": regs,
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
    if not isinstance(hardware_name, str) or not hardware_name.strip():
        raise ManifestError(f"--base-receipt {label}: target hardware name is empty")
    if not isinstance(doc.get("hardware"), str) or not doc["hardware"].strip() or doc["hardware"] != hardware_name:
        raise ManifestError(f"--base-receipt {label}: hardware is {doc.get('hardware')!r}, expected {hardware_name!r}")


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def _git_root(root: Path) -> Path | None:
    proc = _git(root, "rev-parse", "--show-toplevel")
    return Path(proc.stdout.strip()) if proc.returncode == 0 and proc.stdout.strip() else None


def _resolve_ref(repo: Path, explicit: str | None) -> str | None:
    return next(
        (
            r
            for r in ((explicit,) if explicit else BASE_REFS)
            if _git(repo, "rev-parse", "--verify", "-q", r).returncode == 0
        ),
        None,
    )


def _list_candidates(repo: Path, ref: str, prefix: str, hardware_name: str) -> list[str]:
    proc = _git(repo, "ls-tree", "-r", "--name-only", ref, "--", prefix)
    if proc.returncode != 0:
        return []
    paths = [line.strip() for line in proc.stdout.splitlines() if line.strip().endswith(".json")]
    hw_dir = f"{prefix}/{hardware_name}/"
    return sorted(
        paths,
        key=lambda p: (
            0 if p.startswith(hw_dir) else 1,
            0 if Path(p).name == "bench-receipt.json" else (1 if "bench" in Path(p).name else 2),
            p,
        ),
    )


def _git_json(repo: Path, ref: str, rel_path: str) -> dict | None:
    proc = _git(repo, "show", f"{ref}:{rel_path}")
    try:
        return json.loads(proc.stdout) if proc.returncode == 0 else None
    except ValueError:
        return None
