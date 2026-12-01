"""One score card a recipe: the shared quality gates' counts and a bench receipt's speed, the same for every recipe."""

from __future__ import annotations

from .bench import CELL

QUALITY = ("grounded", "tools", "mmlu")
SETS = {"grounded": "testkit:office-grounded", "tool_chains": "testkit:office-tools", "mmlu": "testkit:mmlu200"}


def build(gate: dict, bench: dict | None, target: str, seesa: dict | None = None) -> dict:
    """The card's body from a gate receipt that ran QUALITY on SETS, a bench receipt with TARGET as an arm, and
    SeesaBench's split metrics when its runner ran."""
    rows = {r["gate"]: r for r in gate["results"]}
    quality = {
        name: {"passed": rows[name]["passed"], "skipped": rows[name].get("skipped", False), **rows[name]["metrics"]}
        for name in QUALITY
        if name in rows
    }
    card = {"target": target, "mock": gate.get("mock", False), "quality": quality, "speed": speed(bench, target)}
    return card | ({"seesa": seesa} if seesa else {})


def speed(bench: dict | None, target: str) -> dict:
    """TARGET's tok/s a cell from the bench receipt, with the latency each implies: ms a token, or time to first."""
    if bench is None:
        return {}
    means = bench["verdict"]["means"]
    if target not in means:
        raise ValueError(f"the bench receipt has no arm {target} (it has {', '.join(means)})")
    cells = {}
    for cell, tok_s in means[target].items():
        match = CELL.fullmatch(cell)
        cells[cell] = {"tok_s": round(tok_s, 2)}
        if match and match[3] and tok_s:
            cells[cell]["ttft_s"] = round(int(match[3]) / tok_s, 3)
        elif match and match[2] == "1" and tok_s:
            cells[cell]["ms_per_token"] = round(1000 / tok_s, 2)
    roof = (bench.get("roofline") or {}).get("targets", {}).get(target)
    return {"bench": bench["written"], "cells": cells, **({"roofline": roof} if roof else {})}


def text(card: dict) -> str:
    """The card as lines for a terminal."""
    lines = [f"score card: {card['target']}" + (" (stand-in)" if card["mock"] else "")]
    q = {name: row for name, row in card["quality"].items() if not row["skipped"]}
    if g := q.get("grounded"):
        lines.append(
            f"  grounded  right {g['right']}/{g['answerable']}, fabricated {g['fabricated']}/{g['unanswerable']}, "
            f"abstained {g['abstained']}/{g['answerable']}"
        )
    if t := q.get("tools"):
        lines.append(f"  tools     {t['passed']}/{t['chains']} chains")
    if m := q.get("mmlu"):
        lines.append(f"  mmlu200   {m['right']}/{m['total']} right")
    for cell, row in card["speed"].get("cells", {}).items():
        extra = f", {row['ms_per_token']} ms/token" if "ms_per_token" in row else ""
        extra += f", time to first token {row['ttft_s']} s" if "ttft_s" in row else ""
        lines.append(f"  {cell:<9} {row['tok_s']} tok/s{extra}")
    if roof := card["speed"].get("roofline"):
        parts = [f"{k.split('_pct')[0]} {v:.1f}%" for k, v in roof.items() if k.endswith("_pct_of_roof")]
        lines.append("  roof      " + ", ".join(parts) if parts else "  roof      -")
    if s := card.get("seesa"):
        lines.append(
            f"  seesa     strict {s['strict_pass']}, hallucination checks {s['hallucination_checks_pass']} "
            f"({s['hallucination_checks']}), tool tasks {s['tool_tasks_strict']}, tool structured "
            f"{s['tool_structured_checks_pass']}, knowledge work {s['knowledge_work_strict']}"
        )
    if not card["speed"]:
        lines.append("  speed     needs --bench RECEIPT")
    return "\n".join(lines)
