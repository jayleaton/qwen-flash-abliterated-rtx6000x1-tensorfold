"""recipe scorecard: the same score card for every recipe, from the shared quality sets and a recipe bench receipt."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from tensorfold_testkit import receipt, scorecard, seesa, sets

BODY = ("schema", "kind", "testkit", "written", "mock", "results")


def add_parser(commands, recipe_args) -> None:
    sub = commands.add_parser(
        "scorecard", help="Score a running server on the shared grounded, tools and MMLU sets, with a bench's speed."
    )
    sub.set_defaults(run=run)
    recipe_args(sub)
    sub.add_argument("target", nargs="?", help="the profile or arm the server runs (default: the first shipped)")
    sub.add_argument("--url", help="the server (default: http://127.0.0.1:[recipe] port)")
    sub.add_argument("--bench", type=Path, help="a recipe bench receipt with TARGET as an arm, for tok/s and latency")
    sub.add_argument("--receipt", type=Path, help="write the score card's receipt")
    sub.add_argument("--seesa-csv", type=Path, help="a SeesaBench per-check CSV of this server, for the card")
    sub.add_argument(
        "--seesa-runner",
        default=os.environ.get(seesa.RUNNER_ENV),
        help=f"the SeesaBench runner's command, {{url}} {{model}} {{out}} filled in (default ${seesa.RUNNER_ENV})",
    )
    sub.add_argument("--mock", action="store_true", help="score the stand-in server")
    sub.add_argument("--fault", help="with --mock: the fault to plant in the stand-in")
    sub.add_argument("--hardware", help="hardware/NAME.toml the server runs on (default: auto-detect)")
    sub.add_argument("--tp", type=int, help="tensor-parallel degree")
    sub.add_argument("--pp", type=int, help="pipeline-parallel degree")
    sub.add_argument("--engine", help="the [engine.NAME] the server runs, for the receipt, when there are several")


def run(args: argparse.Namespace) -> int:
    from tensorfold_testkit import cli as testkit

    from . import cli, manifest

    bench = receipt.verify(args.bench) if args.bench else None
    if bench and bench["kind"] != "bench":
        raise ValueError(f"{args.bench}: a {bench['kind']} receipt, not a bench receipt")
    recipe = manifest.load(args.recipe.resolve())
    target = args.target or recipe.ships[0]
    if args.seesa_runner and args.mock:
        raise ValueError("--seesa-runner runs SeesaBench against a real server, not the stand-in")
    scorecard.speed(bench, target)  # refuse a bench without the target before the gates run
    shared = {key: sets.resolve(name) for key, name in scorecard.SETS.items()}
    with tempfile.TemporaryDirectory() as tmp:
        gate = argparse.Namespace(**vars(args), **shared, fresh_url=None, tree=None, quick=False, skip="", output=None)
        gate.only, gate.receipt = ",".join(scorecard.QUALITY), Path(tmp) / "gate.json"
        code = testkit.main(cli.gate_argv(gate))
        doc = receipt.verify(gate.receipt)
        csv = args.seesa_csv
        if args.seesa_runner and not csv:
            url = args.url or f"http://127.0.0.1:{recipe.port}"
            csv = seesa.run(args.seesa_runner, url, recipe.served_name, Path(tmp) / "seesa.csv")
        card = scorecard.build(doc, bench, doc["target"], seesa.split(seesa.load(csv)) if csv else None)
    print(scorecard.text(card))
    if args.receipt:
        receipt.write(args.receipt, "scorecard", {k: v for k, v in doc.items() if k not in BODY}, card)
        print(f"recipe scorecard: wrote {args.receipt}", file=sys.stderr)
    return code
