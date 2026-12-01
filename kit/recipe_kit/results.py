"""recipe results: generate README results tables strictly from verified receipts."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from tensorfold_testkit import receipt

from .manifest import ManifestError

START = "<!-- recipe:results:start -->"
END = "<!-- recipe:results:end -->"


def discover(paths: list[Path]) -> list[Path]:
    """All JSON receipt files under PATHS (files or directories), sorted deterministically."""
    found: list[Path] = []
    for path in paths:
        if path.is_file():
            found.append(path)
        elif path.is_dir():
            found.extend(sorted(p for p in path.rglob("*.json") if p.is_file()))
        else:
            raise ManifestError(f"{path}: no such file or directory")
    return sorted(dict.fromkeys(found))


def load(paths: list[Path], base: Path | None = None, allow_dev: bool = True) -> list[tuple[str, dict]]:
    """Verify every receipt file, require a machine stamp, and return (display_path, doc) pairs."""
    out: list[tuple[str, dict]] = []
    for path in discover(paths):
        doc = receipt.verify(path)
        if not isinstance(doc.get("machine"), dict):
            raise ManifestError(f"{path}: receipt lacks a machine record (gpu_sku, power_cap_w, card_topology)")
        if not allow_dev and doc.get("dev"):
            continue
        label = _rel(path, base) if base else path.name
        out.append((label, doc))
    return out


def render(receipts: list[tuple[str, dict]]) -> str:
    """Markdown tables rendered strictly from verified bench, score card, gate, soak and roofline receipts."""
    if not receipts:
        return "_No verified receipts yet._\n"
    benches = [(label, doc) for label, doc in receipts if doc["kind"] == "bench"]
    checks = [(label, doc) for label, doc in receipts if doc["kind"] in ("gate", "soak")]
    probes = [(label, doc) for label, doc in receipts if doc["kind"] == "roofline"]
    cards = [(label, doc) for label, doc in receipts if doc["kind"] == "scorecard"]
    sections: list[str] = []
    if benches:
        sections.append(_bench_table(benches))
        if fam_table := _family_roofline_table(benches):
            sections.append(fam_table)
    if cards:
        sections.append(_scorecard_table(cards))
    if checks:
        sections.append(_check_table(checks))
    if probes:
        sections.append(_probe_table(probes))
    return "\n\n".join(sections) + "\n"


def check_readme_roofline(readme: Path) -> str | None:
    """Return an error if README contains a results/benchmarks table that omits the `% of roof` column."""
    if not readme.is_file():
        return None
    text = readme.read_text()
    region = _results_region(text)
    if region is None:
        return None
    tables = _markdown_table_headers(region)
    if not tables:
        return None
    if not any(any("% of roof" in cell.lower() for cell in header) for header in tables):
        return f"{readme.name} results table is missing the `% of roof` column (re-generate with `recipe results`)"
    return None


def _results_region(text: str) -> str | None:
    if START in text and END in text and text.index(START) < text.index(END):
        return text.split(START, 1)[1].split(END, 1)[0]
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().lower() in ("## results", "### results", "## benchmarks", "### benchmarks"):
            level = len(line.lstrip()) - len(line.lstrip("#"))
            body: list[str] = []
            for nxt in lines[i + 1 :]:
                stripped = nxt.lstrip()
                if stripped.startswith("#"):
                    nxt_level = len(stripped) - len(stripped.lstrip("#"))
                    if nxt_level <= level:
                        break
                body.append(nxt)
            return "\n".join(body)
    return None


def _markdown_table_headers(region: str) -> list[list[str]]:
    lines = region.splitlines()
    headers: list[list[str]] = []
    for i in range(len(lines) - 1):
        cur, nxt = lines[i].strip(), lines[i + 1].strip()
        if "|" in cur and "|" in nxt:
            sep_cells = [c.strip() for c in nxt.strip("|").split("|")]
            if sep_cells and all(c and set(c) <= {"-", ":"} and "-" in c for c in sep_cells):
                headers.append([c.strip() for c in cur.strip("|").split("|")])
    return headers


def update(readme: Path, body: str) -> str:
    """README text with the section between START and END replaced by BODY."""
    text = readme.read_text()
    if START not in text or END not in text or text.index(START) >= text.index(END):
        raise ManifestError(f"{readme}: missing {START} ... {END} markers")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    return f"{before}{START}\n{body.rstrip()}\n{END}{after}"


def add_parser(commands) -> None:
    sub = commands.add_parser(
        "results", help="Generate or check README results tables strictly from verified receipts."
    )
    sub.set_defaults(run=run_cli)
    sub.add_argument("paths", type=Path, nargs="+", help="receipt JSON files or directories containing them")
    sub.add_argument("--write", type=Path, metavar="README", help="replace the results markers in README")
    sub.add_argument("--check", type=Path, metavar="README", help="fail if README differs from the receipts' tables")
    sub.add_argument("--no-dev", action="store_true", help="skip receipts stamped dev:true")


def run_cli(args: argparse.Namespace) -> int:
    readme = args.write or args.check
    base = readme.resolve().parent if readme else None
    loaded = load([p.resolve() for p in args.paths], base=base, allow_dev=not args.no_dev)
    body = render(loaded)
    if args.write:
        args.write.write_text(update(args.write, body))
        print(f"recipe results: updated {args.write} from {len(loaded)} receipt(s)")
        return 0
    if args.check:
        if roof_err := check_readme_roofline(args.check):
            print(f"recipe results: {roof_err}", file=sys.stderr)
            return 1
        expected = update(args.check, body)
        if args.check.read_text() != expected:
            print(f"recipe results: {args.check} does not match the verified receipts", file=sys.stderr)
            return 1
        print(f"recipe results: {args.check} matches {len(loaded)} receipt(s)")
        return 0
    sys.stdout.write(body)
    return 0


def _bench_table(benches: list[tuple[str, dict]]) -> str:
    cells = list(dict.fromkeys(c for _, doc in benches for c in doc.get("cells", [])))
    head = ["Machine / SKU", "Power", "Topology", "TP/PP", "Target", *cells, "% of roof", "Verdict", "Receipt"]
    align = ["---", "---:", "---", "---", "---", *(("---:",) * len(cells)), "---", "---", "---"]
    lines = ["### Benchmarks", "", "| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"]
    for label, doc in benches:
        m = doc["machine"]
        verdict = doc["verdict"]
        means = verdict.get("means", {})
        roof_targets = (doc.get("roofline") or {}).get("targets", {})
        a, b = verdict.get("a"), verdict.get("b")
        targets = [t for t in dict.fromkeys([a, b]) if t and t in means]
        for target in targets:
            vals = [_cell_fmt(means[target].get(c), means.get(a, {}).get(c) if target == b else None) for c in cells]
            tag = f"{verdict['verdict']}" + (" (dev)" if doc.get("dev") else "")
            row = [
                _machine_label(m),
                _power_fmt(m.get("power_cap_w")),
                str(m.get("card_topology") or "-"),
                f"TP={m.get('tp', 1)} PP={m.get('pp', 1)}",
                f"`{target}`",
                *vals,
                _roof_fmt(roof_targets.get(target)),
                tag if target == b else "baseline",
                f"[{Path(label).name}]({label})",
            ]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _family_roofline_table(benches: list[tuple[str, dict]]) -> str | None:
    rows: list[list[str]] = []
    for label, doc in benches:
        roof = doc.get("roofline") or {}
        families = roof.get("families")
        if not isinstance(families, list) or not families:
            continue
        m = doc["machine"]
        target = roof.get("families_target") or doc["verdict"].get("b") or doc["verdict"].get("a") or "-"
        for fam in families:
            pct = fam.get("pct_of_roof")
            roof_ms = fam.get("roof_ms")
            rows.append(
                [
                    _machine_label(m),
                    f"`{target}`",
                    str(fam.get("label") or fam.get("family") or "-"),
                    f"{fam['measured_ms']:.2f}" if isinstance(fam.get("measured_ms"), (int, float)) else "-",
                    f"{roof_ms:.2f}" if isinstance(roof_ms, (int, float)) else "-",
                    str(fam.get("bound") or "-"),
                    f"{pct:.1f}%" if isinstance(pct, (int, float)) else "-",
                    f"[{Path(label).name}]({label})",
                ]
            )
    if not rows:
        return None
    head = ["Machine / SKU", "Target", "Family", "Measured (ms)", "Roof (ms)", "Bound", "% of roof", "Receipt"]
    align = ["---", "---", "---", "---:", "---:", "---", "---:", "---"]
    lines = ["### Kernel family roofline", "", "| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"]
    lines.extend("| " + " | ".join(r) + " |" for r in rows)
    return "\n".join(lines)


def _scorecard_table(cards: list[tuple[str, dict]]) -> str:
    head = ["Machine / SKU", "Target", "Grounded right", "Fabricated", "Abstained", "Tools", "MMLU-200"]
    head += ["Decode x1 (tok/s)", "ms/token", "Prefill (tok/s)", "TTFT (s)", "% of roof", "SeesaBench strict"]
    head += ["Receipt"]
    align = ["---", "---", *(("---:",) * 9), "---", "---:", "---"]
    lines = ["### Score card", "", "| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"]
    for label, doc in cards:
        q, cells = doc["quality"], doc["speed"].get("cells", {})
        decode = next((r for r in cells.values() if "ms_per_token" in r), {})
        prefill = next((r for r in cells.values() if "ttft_s" in r), {})
        row = [
            _machine_label(doc["machine"]),
            f"`{doc['target']}`" + (" (dev)" if doc.get("dev") else ""),
            _count(q.get("grounded"), "right", "answerable"),
            _count(q.get("grounded"), "fabricated", "unanswerable"),
            _count(q.get("grounded"), "abstained", "answerable"),
            _count(q.get("tools"), "passed", "chains"),
            _count(q.get("mmlu"), "right", "total"),
            *(str(r.get(k, "-")) for r, k in ((decode, "tok_s"), (decode, "ms_per_token"), (prefill, "tok_s"))),
            str(prefill.get("ttft_s", "-")),
            _roof_fmt(doc["speed"].get("roofline")),
            str((doc.get("seesa") or {}).get("strict_pass", "-")),
            f"[{Path(label).name}]({label})",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _count(row: dict | None, part: str, whole: str) -> str:
    return f"{row[part]}/{row[whole]}" if row and not row.get("skipped") else "-"


def _probe_table(probes: list[tuple[str, dict]]) -> str:
    head = [
        "Machine / SKU",
        "Backend",
        "FP4 (TFLOP/s)",
        "FP8 (TFLOP/s)",
        "BF16 (TFLOP/s)",
        "DRAM (GB/s)",
        "L2 (GB/s)",
        "Receipt",
    ]
    align = ["---", "---", "---:", "---:", "---:", "---:", "---:", "---"]
    lines = ["### Measured hardware ceilings", "", "| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"]
    for label, doc in probes:
        c = doc.get("ceilings", {})
        row = [
            _machine_label(doc["machine"]),
            str((doc.get("probe") or {}).get("backend") or "-"),
            *(_ceiling_fmt(c, k) for k in ("fp4_tflops", "fp8_tflops", "bf16_tflops", "dram_gbps", "l2_gbps")),
            f"[{Path(label).name}]({label})",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _ceiling_fmt(ceilings: dict, key: str) -> str:
    val = ceilings.get(key)
    return f"{val:.1f}" if isinstance(val, (int, float)) else "-"


def _roof_fmt(entry: dict | None) -> str:
    if not isinstance(entry, dict):
        return "-"
    parts: list[str] = []
    if isinstance(entry.get("prefill_pct_of_roof"), (int, float)):
        parts.append(f"prefill {entry['prefill_pct_of_roof']:.1f}%")
    if isinstance(entry.get("decode_x1_pct_of_roof"), (int, float)):
        parts.append(f"decode {entry['decode_x1_pct_of_roof']:.1f}%")
    return " / ".join(parts) if parts else "-"


def _check_table(checks: list[tuple[str, dict]]) -> str:
    head = ["Machine / SKU", "Power", "Topology", "TP/PP", "Target", "Kind", "Verdict", "Summary", "Receipt"]
    align = ["---", "---:", "---", "---", "---", "---", "---", "---", "---"]
    lines = ["### Gates and soak", "", "| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"]
    for label, doc in checks:
        m = doc["machine"]
        kind = doc["kind"]
        if kind == "soak":
            target = doc.get("arm", {}).get("target", "-")
            verdict = doc["verdict"]["verdict"]
            summary = doc["verdict"]["summary"]
        else:
            target = doc.get("target", "-")
            rows = doc.get("results", [])
            failed = [r["gate"] for r in rows if not r.get("passed")]
            ran = sum(not r.get("skipped") for r in rows)
            verdict = "FAIL" if failed else "PASS"
            summary = f"{ran - len(failed)}/{ran} passed" + (f" (failed: {', '.join(failed)})" if failed else "")
        if doc.get("dev"):
            verdict += " (dev)"
        row = [
            _machine_label(m),
            _power_fmt(m.get("power_cap_w")),
            str(m.get("card_topology") or "-"),
            f"TP={m.get('tp', 1)} PP={m.get('pp', 1)}",
            f"`{target}`",
            kind,
            verdict,
            summary.replace("|", "/"),
            f"[{Path(label).name}]({label})",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _machine_label(m: dict) -> str:
    count = m.get("gpu_count")
    sku = m.get("gpu_sku") or "unknown"
    return f"{count}x {sku}" if count else str(sku)


def _power_fmt(power) -> str:
    return f"{power:.0f} W" if isinstance(power, (int, float)) else "-"


def _cell_fmt(val, base) -> str:
    if val is None:
        return "-"
    if base:
        return f"{val:.1f} ({(val / base - 1) * 100:+.1f}%)"
    return f"{val:.1f}"


def _rel(path: Path, base: Path) -> str:
    return Path(os.path.relpath(path, base)).as_posix()
