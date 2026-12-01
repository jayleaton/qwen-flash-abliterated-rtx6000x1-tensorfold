"""SeesaBench per-check CSVs: the split into hallucination, tool and knowledge-work metrics, and the runner hook."""

from __future__ import annotations

import csv
import json
import re
import shlex
import subprocess
from collections import defaultdict
from pathlib import Path

COLUMNS = {"task", "repeat", "task_score", "category", "check", "check_score"}
HALLUCINATION = re.compile(
    r"(no-figure-absent|no-fabrication|-null$|not-in-sources|no-invented|not-stated|no-false-|no-stale-figure|"
    r"wrong-claim|no-superseded|no-excluded|-absent$)"
)
TOOL_TASKS = {"gs2-agent-tool-plan", "hj-ask-or-act"}
TOOL_CHECKS = re.compile(r"^(ops-valid|parseable-json|no-stray-tools|single-reply-with-exact-codes)$")
RUNNER_ENV = "RECIPE_SEESA_RUNNER"


def load(path: Path) -> list[dict]:
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not set(rows[0]) >= COLUMNS:
        raise ValueError(f"{path}: a SeesaBench per-check CSV has columns {', '.join(sorted(COLUMNS))}")
    return rows


def share(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def split(rows: list[dict]) -> dict:
    """Strict (all-or-nothing) and partial task scores, and the hallucination, tool and knowledge-work shares."""
    attempts: dict[tuple, float] = {}
    category: dict[str, str] = {}
    halluc, tool_checks = [], []
    for row in rows:
        attempts[(row["task"], row["repeat"])] = float(row["task_score"])
        category[row["task"]] = row["category"]
        check, score = row["check"].removeprefix("perturbed:"), float(row["check_score"])
        if HALLUCINATION.search(check):
            halluc.append(score)
        if TOOL_CHECKS.match(check):
            tool_checks.append(score)
    strict = {key: float(score >= 0.999) for key, score in attempts.items()}
    by_cat: dict[str, list] = defaultdict(list)
    for (task, _), value in strict.items():
        by_cat[category[task]].append(value)
    return {
        "attempts": len(attempts),
        "strict_pass": share(list(strict.values())),
        "partial": share(list(attempts.values())),
        "hallucination_checks_pass": share(halluc),
        "hallucination_checks": len(halluc),
        "tool_tasks_strict": share([v for (task, _), v in strict.items() if task in TOOL_TASKS]),
        "tool_structured_checks_pass": share(tool_checks),
        "knowledge_work_strict": share([v for (task, _), v in strict.items() if category[task] != "safety"]),
        "by_category_strict": {name: share(values) for name, values in sorted(by_cat.items())},
    }


def run(command: str, url: str, model: str, out: Path) -> Path:
    """Runs the SeesaBench runner COMMAND, {url}, {model} and {out} filled in; it writes its per-check CSV to out."""
    argv = [part.format(url=url, model=model, out=out) for part in shlex.split(command)]
    code = subprocess.run(argv).returncode
    if code or not out.is_file():
        wrote = "" if out.is_file() else f" and wrote no {out.name}"
        raise ValueError(f"the SeesaBench runner exited {code}{wrote}")
    return out


def add_parser(commands) -> None:
    sub = commands.add_parser("seesa", help="Split SeesaBench per-check CSVs into the tracked metrics, as JSON.")
    sub.set_defaults(run=run_split)
    sub.add_argument("csvs", type=Path, nargs="+", help="SeesaBench per-check CSV files")
    sub.add_argument("--out", type=Path, help="also write the JSON here")


def run_split(args) -> int:
    text = json.dumps({path.stem: split(load(path)) for path in args.csvs}, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0
