"""Roofline ceiling evaluation, nsys family attribution, and `recipe roofline-probe` CLI."""

from __future__ import annotations

import argparse
import os
import platform
import re
import sys
from pathlib import Path

from tensorfold_testkit import gpus as testkit_gpus
from tensorfold_testkit import receipt

from . import __version__, hardware, roofline_probe
from .manifest import ManifestError
from .model import FamilySpec, ModelExacts

PRECISION_KEY = {"bf16": "bf16_tflops", "fp8": "fp8_tflops", "fp4": "fp4_tflops"}
# Canonical family alias groups matching prefill3/ROOFLINE.md, roof/roofline.py, today.json and families.py.
FAMILY_GROUPS = (
    (
        "dense",
        "dense_shared",
        "dense + shared + ple proj",
        "dense projections + shared expert",
        "dense tiles (qmmf/qmm)",
        "shared expert",
    ),
    ("hc", "hyper_connection", "hyper-connections", "hyper-connection", "hyper-connection glue"),
    ("experts", "routed_experts", "routed experts"),
    ("attention", "attention + qsa"),
    ("gdn", "gdn (chunked wy)", "gdn chain"),
    ("router",),
)
COLD_CELL = re.compile(r"^cold\.(\d+)$")
DECODE_X1 = re.compile(r"^decode\.[^.]+\.x1$")
SIZE_KEY = re.compile(r"^(\d+)([km])?$", re.IGNORECASE)


def evaluate_target(
    means: dict[str, float],
    hw_roofline: dict[str, object],
    model_exacts: ModelExacts | None,
    ranks: int = 1,
    nsys_families: dict[str, float] | None = None,
    prompt_tokens: int | None = None,
) -> dict:
    """Compute run-level prefill/decode % of roof and optional per-family % of roof for one target."""
    if not hw_roofline or model_exacts is None or model_exacts.roofline is None:
        return {}
    mr = model_exacts.roofline
    out: dict[str, object] = {}

    # Run-level prefill % of roof: explicit compute FLOPs when set, else sum of max(compute, BW) family roofs.
    roof_ms_per_tok = _prefill_roof_ms_per_tok(mr, hw_roofline, ranks)
    if roof_ms_per_tok is not None and roof_ms_per_tok > 0:
        prefill_cells: dict[str, float] = {}
        for cell, tok_s in means.items():
            if COLD_CELL.match(cell) and isinstance(tok_s, (int, float)) and tok_s > 0:
                prefill_cells[cell] = round(0.1 * float(tok_s) * roof_ms_per_tok, 1)
        if prefill_cells:
            out["prefill_cells"] = prefill_cells
            out["prefill_pct_of_roof"] = round(sum(prefill_cells.values()) / len(prefill_cells), 1)

    # Run-level decode x1 % of roof against measured DRAM bandwidth ceiling.
    dram = hw_roofline.get("dram_gbps")
    if mr.decode_active_bytes_gb is not None and isinstance(dram, (int, float)) and dram > 0:
        decode_cells: dict[str, float] = {}
        for cell, tok_s in means.items():
            if DECODE_X1.match(cell) and isinstance(tok_s, (int, float)) and tok_s > 0:
                achieved_gbps = float(tok_s) * mr.decode_active_bytes_gb
                decode_cells[cell] = round(100.0 * achieved_gbps / (float(dram) * ranks), 1)
        if decode_cells:
            out["decode_x1_cells"] = decode_cells
            out["decode_x1_pct_of_roof"] = round(sum(decode_cells.values()) / len(decode_cells), 1)

    # Optional nsys kernel-family roofline breakdown.
    if nsys_families and mr.families:
        tokens = prompt_tokens or _infer_prompt_tokens(means)
        if tokens is not None:
            rows = evaluate_families(nsys_families, hw_roofline, mr.families, tokens, ranks)
            if rows:
                out["prompt_tokens"] = tokens
                out["families"] = rows
    return out


def _prefill_roof_ms_per_tok(mr, hw_roofline: dict[str, object], ranks: int) -> float | None:
    explicit = {
        p: v
        for p, v in (
            ("bf16", mr.prefill_bf16_gflops_per_tok),
            ("fp8", mr.prefill_fp8_gflops_per_tok),
            ("fp4", mr.prefill_fp4_gflops_per_tok),
        )
        if v is not None
    }
    if explicit:
        if not all(isinstance(hw_roofline.get(PRECISION_KEY[p]), (int, float)) for p in explicit):
            return None
        return sum(g / (float(hw_roofline[PRECISION_KEY[p]]) * ranks) for p, g in explicit.items())
    if mr.families:
        total = 0.0
        for spec in mr.families.values():
            roof_ms, _ = _family_roof(spec, hw_roofline, prompt_tokens=1, ranks=ranks)
            if roof_ms is None:
                return None
            total += roof_ms
        return total
    return None


def evaluate_families(
    measured_ms: dict[str, float],
    hw_roofline: dict[str, object],
    specs: dict[str, FamilySpec],
    prompt_tokens: int,
    ranks: int = 1,
) -> list[dict]:
    """Compute per-family roof_ms = max(flops/peak, bytes/bw) and pct_of_roof = 100 * roof_ms / measured_ms."""
    grouped = _normalize_families(measured_ms, specs)
    rows: list[dict] = []
    for name, spec in specs.items():
        if name not in grouped or grouped[name] <= 0:
            continue
        ms = grouped[name]
        roof_ms, bound = _family_roof(spec, hw_roofline, prompt_tokens, ranks)
        row: dict[str, object] = {
            "family": name,
            "label": spec.label,
            "measured_ms": round(ms, 2),
            "roof_ms": round(roof_ms, 2) if roof_ms is not None else None,
            "bound": bound or "-",
            "pct_of_roof": round(100.0 * roof_ms / ms, 1) if roof_ms is not None else None,
        }
        rows.append(row)
    return rows


def evaluate_bench(
    result: dict,
    hw: hardware.Hardware,
    model_exacts: ModelExacts | None,
    nsys_path: Path | None = None,
) -> dict | None:
    """Attach run-level and optional nsys per-family roofline data to a bench receipt."""
    if not hw.roofline or model_exacts is None or model_exacts.roofline is None:
        return None
    nsys_families, nsys_tokens, nsys_target = load_nsys_families(nsys_path) if nsys_path else (None, None, None)
    verdict = result.get("verdict", {})
    means_by = verdict.get("means", {})
    arms = result.get("arms", {})
    targets_out: dict[str, dict] = {}
    default_nsys_target = nsys_target or verdict.get("b") or verdict.get("a")
    for target in dict.fromkeys(filter(None, (verdict.get("a"), verdict.get("b")))):
        if target not in means_by:
            continue
        arm_info = arms.get(target, {})
        ranks = int(arm_info.get("ranks") or (int(arm_info.get("tp", 1)) * int(arm_info.get("pp", 1))) or hw.ranks)
        attach = nsys_families if target == default_nsys_target else None
        ev = evaluate_target(means_by[target], hw.roofline, model_exacts, ranks, attach, nsys_tokens)
        if ev:
            targets_out[target] = ev
    if not targets_out:
        return None
    out: dict[str, object] = {
        "source": hw.roofline.get("source", "measured"),
        "receipt": hw.roofline.get("receipt"),
        "ceilings": {k: hw.roofline[k] for k in hardware.ROOFLINE_METRICS if k in hw.roofline},
        "targets": targets_out,
    }
    if default_nsys_target and "families" in targets_out.get(default_nsys_target, {}):
        out["families_target"] = default_nsys_target
        out["prompt_tokens"] = targets_out[default_nsys_target]["prompt_tokens"]
        out["families"] = targets_out[default_nsys_target]["families"]
    return out


def load_nsys_families(path: Path) -> tuple[dict[str, float], int | None, str | None]:
    """Load kernel family timings (ms) from JSON (flat, families, or today.json) or a Markdown table."""
    import json

    if not path.is_file():
        raise ManifestError(f"no nsys breakdown file {path}")
    text = path.read_text()
    try:
        doc = json.loads(text)
    except ValueError:
        return _parse_markdown_families(text, path)
    if not isinstance(doc, dict):
        raise ManifestError(f"{path}: expected JSON object")
    tokens = doc.get("prompt_tokens") if isinstance(doc.get("prompt_tokens"), int) else None
    target = doc.get("target") if isinstance(doc.get("target"), str) else None
    raw = doc["families"] if isinstance(doc.get("families"), dict) else doc
    families = {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    if not families:
        # Support today.json layout: {"<machine>": {"8k": {"dense": 144.4, ...}}}
        for inner in doc.values():
            if not isinstance(inner, dict):
                continue
            for size_key, table in inner.items():
                if not isinstance(table, dict):
                    continue
                parsed = {
                    str(k): float(v)
                    for k, v in table.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                if parsed:
                    families = parsed
                    if tokens is None:
                        tokens = _parse_size_key(str(size_key))
                    break
            if families:
                break
    if not families:
        raise ManifestError(f"{path}: no numeric family timings found")
    return families, tokens, target


def _parse_size_key(text: str) -> int | None:
    m = SIZE_KEY.match(text.strip())
    if not m:
        return None
    n = int(m.group(1))
    unit = (m.group(2) or "").lower()
    return n * (1024 if unit == "k" else 1024 * 1024 if unit == "m" else 1)


def _parse_markdown_families(text: str, path: Path) -> tuple[dict[str, float], int | None, str | None]:
    tokens_match = re.search(r"prompt_tokens\s*[:=]\s*(\d+)|\b(8192|4096|16384|32768|65536|131072|262144)\b", text)
    tokens = int(tokens_match.group(1) or tokens_match.group(2)) if tokens_match else None
    families: dict[str, float] = {}
    val_col = 1
    for line in text.splitlines():
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2 or set(cells[0]) <= {"-", ":"}:
            continue
        if cells[0].lower() == "family":
            for idx, col in enumerate(cells[1:], start=1):
                if any(tag in col.lower() for tag in ("today", "measured", "time")):
                    val_col = idx
                    break
            continue
        if val_col < len(cells) and (num := re.match(r"^(\d+(?:\.\d+)?)\s*(?:ms)?$", cells[val_col])):
            families[cells[0]] = float(num.group(1))
    if not families:
        raise ManifestError(f"{path}: could not parse JSON or Markdown family timings")
    return families, tokens, None


def _normalize_families(measured_ms: dict[str, float], specs: dict[str, FamilySpec]) -> dict[str, float]:
    by_label = {spec.label.lower(): name for name, spec in specs.items()}
    by_name = {name.lower(): name for name in specs}
    grouped: dict[str, float] = {}
    for raw_key, ms in measured_ms.items():
        low = raw_key.strip().lower()
        key = by_name.get(low) or by_label.get(low)
        if key is None:
            for group in FAMILY_GROUPS:
                if low in group:
                    key = next(
                        (by_name.get(a) or by_label.get(a) for a in group if a in by_name or a in by_label), None
                    )
                    break
        if key is not None:
            grouped[key] = grouped.get(key, 0.0) + float(ms)
    return grouped


def _family_roof(
    spec: FamilySpec, hw_roofline: dict[str, object], prompt_tokens: int, ranks: int
) -> tuple[float | None, str | None]:
    compute_ms: float | None = None
    prec = spec.precision or "bf16"
    if spec.flops_per_tok_gflop is not None:
        peak = hw_roofline.get(PRECISION_KEY[prec])
        if isinstance(peak, (int, float)) and peak > 0:
            compute_ms = (spec.flops_per_tok_gflop * prompt_tokens) / (float(peak) * ranks)
    mem_ms: float | None = None
    bw_key = "l2_gbps" if spec.bound == "l2" else "dram_gbps"
    bw_label = "L2 BW" if spec.bound == "l2" else "DRAM BW"
    if spec.bytes_per_tok_mb is not None:
        bw = hw_roofline.get(bw_key)
        if isinstance(bw, (int, float)) and bw > 0:
            mem_ms = (spec.bytes_per_tok_mb * prompt_tokens) / (float(bw) * ranks)
    if compute_ms is not None and mem_ms is not None:
        return (compute_ms, f"{prec.upper()} compute") if compute_ms >= mem_ms else (mem_ms, bw_label)
    if compute_ms is not None:
        return compute_ms, f"{prec.upper()} compute"
    if mem_ms is not None:
        return mem_ms, bw_label
    return None, None


def _infer_prompt_tokens(means: dict[str, float]) -> int | None:
    sizes = [int(m.group(1)) for cell in means if (m := COLD_CELL.match(cell))]
    return max(sizes) if sizes else None


def add_parser(commands) -> None:
    sub = commands.add_parser(
        "roofline-probe",
        help="Measure GPU roofline ceilings (TFLOP/s, DRAM/L2 GB/s) and write a verified receipt.",
    )
    sub.set_defaults(run=run_cli)
    sub.add_argument("--backend", choices=("auto", "cuda", "hip"), default="auto", help="GPU backend (default: auto)")
    sub.add_argument("--device", type=int, default=0, help="GPU ordinal to probe (default: 0)")
    sub.add_argument("--receipt", type=Path, help="where to write the verified roofline receipt JSON")
    sub.add_argument("--write", type=Path, metavar="HARDWARE_TOML", help="update [roofline] in hardware/NAME.toml")
    sub.add_argument("--mock", action="store_true", help="run synthetic stand-in probe with no GPU")


def run_cli(args: argparse.Namespace) -> int:
    ceilings, probe_meta = (
        roofline_probe.probe_mock(args.device) if args.mock else roofline_probe.probe_gpu(args.backend, args.device)
    )
    info = {} if args.mock else testkit_gpus.machine_info()
    hw_name = args.write.stem if args.write else "host"
    machine = {
        "gpu_sku": probe_meta.get("gpu_sku") or info.get("gpu_sku") or ("mock-gpu" if args.mock else hw_name),
        "gpu_count": info.get("gpu_count") or 1,
        "power_cap_w": info.get("power_cap_w"),
        "card_topology": info.get("card_topology") or ("mock" if args.mock else "single"),
        "tp": 1,
        "pp": 1,
        "arch": info.get("arch") or platform.machine(),
    }
    receipt_path = (args.receipt or Path(f"roofline-{hw_name}.json")).resolve()
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    head = {
        "kit": f"recipe-kit-{__version__}",
        "dev": bool(args.mock),
        "recipe": hw_name,
        "hardware": hw_name,
        "machine": machine,
    }
    receipt.write(receipt_path, "roofline", head, {"mock": args.mock, "ceilings": ceilings, "probe": probe_meta})
    if args.write:
        hw_path = args.write.resolve()
        try:
            ref = Path(os.path.relpath(receipt_path, hw_path.parent.parent)).as_posix()
            if ref.startswith(".."):
                ref = receipt_path.name
        except ValueError:
            ref = receipt_path.name
        roofline_probe.write_hardware_roofline(hw_path, ceilings, ref)
        print(f"recipe roofline-probe: updated {args.write} from {receipt_path}", file=sys.stderr)
    summary = ", ".join(f"{k}={v:.1f}" for k, v in ceilings.items())
    print(f"roofline-probe ({probe_meta['backend']}): {summary}")
    print(f"receipt: {receipt_path}", file=sys.stderr)
    return 0
