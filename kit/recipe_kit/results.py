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
    """Deterministic Markdown tables rendered strictly from verified bench, gate and soak receipts."""
    if not receipts:
        return "_No verified receipts yet._\n"
    benches = [(label, doc) for label, doc in receipts if doc["kind"] == "bench"]
    checks = [(label, doc) for label, doc in receipts if doc["kind"] in ("gate", "soak")]
    sections: list[str] = []
    if benches:
        sections.append(_bench_table(benches))
    if checks:
        sections.append(_check_table(checks))
    return "\n\n".join(sections) + "\n"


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
    head = ["Machine / SKU", "Power", "Topology", "TP/PP", "Target", *cells, "Verdict", "Receipt"]
    align = ["---", "---:", "---", "---", "---", *(("---:",) * len(cells)), "---", "---"]
    lines = ["### Benchmarks", "", "| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"]
    for label, doc in benches:
        m = doc["machine"]
        verdict = doc["verdict"]
        means = verdict.get("means", {})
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
                tag if target == b else "baseline",
                f"[{Path(label).name}]({label})",
            ]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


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
