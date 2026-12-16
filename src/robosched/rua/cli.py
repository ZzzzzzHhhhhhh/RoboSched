"""RUA evaluation with HexaShell's unmodified episode implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audit import audit
from .plan import ORDERS, manifest
from .pool import add_run_arguments, run


def main(argv=None):
    parser = argparse.ArgumentParser(prog="robosched rua", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan", help="Validate and order a LIBERO-PRO list without model calls")
    plan.add_argument("todo", type=Path)
    plan.add_argument("out", type=Path)
    plan.add_argument("--order", choices=ORDERS, default="spread")
    add_run_arguments(sub.add_parser("run", help="Start the native pool and configured model on Linux"))
    check = sub.add_parser("compare", help="Audit paired original records offline")
    check.add_argument("runs", nargs="+", type=Path)
    check.add_argument("--out", type=Path, required=True)
    check.add_argument(
        "--diagnostic", action="store_true", help="Include gateway interruptions as unscored"
    )
    check.add_argument(
        "--strict", action="store_true", help="Exit nonzero on trajectory or image differences"
    )
    args = parser.parse_args(argv)
    try:
        if args.action == "run":
            run(args)
        elif args.action == "plan":
            queue = manifest(args.todo.read_text().splitlines(), args.order)
            with args.out.open("x") as f:
                print(*queue, sep="\n", file=f)
            print(f"Wrote {len(queue)} episodes to {args.out}")
        else:
            result = audit(args.runs, diagnostic=args.diagnostic)
            with args.out.open("x") as f:
                print(json.dumps(result, indent=2), file=f)
            for name, data in result["runs"].items():
                print(name, json.dumps(data["totals"]))
            changed = sum(
                bool(row["changed"]) for pairs in result["comparisons"].values() for row in pairs.values()
            )
            if any(
                not all(e["completed"] for e in r["episodes"].values()) for r in result["runs"].values()
            ):
                raise SystemExit("Incomplete comparison. Saved diagnostics only.")
            if changed:
                print(
                    f"Detected {changed} differing pairs. Inspect the report before interpreting timings."
                )
                if args.strict:
                    raise SystemExit(1)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
