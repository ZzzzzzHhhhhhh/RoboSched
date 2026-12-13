"""Paired LIBERO diagnostic. Change only the width used for one Pi0.5 action chunk.

Both arms run the singleton and the padded alternative at the chosen step. The
only intended difference is which actions reach LIBERO. No speed claims here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import uuid
from pathlib import Path


def digest(value):
    import numpy as np

    a = np.asarray(value)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


class OneChunk:
    def __init__(self, inner, arm, step, width, log):
        if os.environ.get("PI05_STOCHASTIC_NOISE") == "1":
            raise ValueError("Requires deterministic per-observation noise")
        if arm not in ("reference", "intervene") or width < 2 or step < 0 or step % 5:
            raise ValueError(
                "Use reference/intervene, width >=2 and a nonnegative multiple of five"
            )
        self.inner = inner
        self.arm = arm
        self.step = step
        self.width = width
        self.log = log

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def act_batch(self, observations):
        return tuple(self.act(o) for o in observations)

    def act(self, observation):
        import numpy as np

        f = observation.features
        row = {
            "arm": self.arm,
            "target": self.step,
            "width": self.width,
            "episode": observation.episode_id,
            "t": observation.step,
            "inputs": [
                digest(f[key])
                for key in (
                    "images.primary",
                    "images.wrist",
                    "state.proprioception",
                    "language.instruction",
                )
            ],
        }
        chosen = self.inner.act(observation)
        base = chosen.actions.copy()
        if (
            base.shape != (5, 7)
            or base.dtype != np.float32
            or not np.isfinite(base).all()
        ):
            raise ValueError("Expected five finite float32 LIBERO actions")
        if observation.step == self.step:
            # This adapter is stateless. Duplicates have the exact same keyed noise
            # and do not appear as independent episodes on the Kit server.
            batch = self.inner.act_batch((observation,) * self.width)
            if len(batch) != self.width:
                raise ValueError("batch size changed")
            alt = batch[0].actions.copy()
            if (
                alt.shape != base.shape
                or alt.dtype != base.dtype
                or not np.isfinite(alt).all()
            ):
                raise ValueError("Invalid counterfactual actions")
            if digest(self.inner.act(observation).actions) != digest(base):
                raise ValueError("Singleton self-repeat disagrees at intervention")
            row.update(
                single=digest(base),
                padded=digest(alt),
                max_abs=float(np.abs(base - alt).max()),
                slot_disagreement=any(
                    digest(a.actions) != digest(alt) for a in batch[1:]
                ),
            )
            if self.arm == "intervene":
                chosen = batch[0]
        row["actions"] = [digest(a) for a in chosen.actions]
        row["sent"] = digest(chosen.actions)
        print(json.dumps(row), file=self.log, flush=True)
        return chosen


def read_arm(directory, expected):
    summary = json.loads((directory / "summary.json").read_text())
    if not summary["integrity"]["coverage_verified"] or any(
        summary[k] for k in ("pruned_items", "speculative_launches", "resumed_items")
    ):
        raise ValueError("Requires fresh full coverage")
    records = json.loads((directory / "records.json").read_text())
    outcomes = {r["record_id"]: (r["success"], r["steps"]) for r in records}
    if (
        not outcomes
        or len(outcomes) != len(records)
        or len(outcomes) != summary["total_episodes"]
    ):
        raise ValueError("Invalid episode identities")
    logs = {eid: {} for eid in outcomes}
    settings = set()
    for path in sorted((directory / "probe").glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                eid, t = row["episode"], row["t"]
                if row["arm"] != expected or t in logs[eid]:
                    raise ValueError("Repeated request or wrong arm")
                settings.add((row["target"], row["width"]))
                if (
                    t == row["target"]
                    and row["sent"]
                    != row["single" if expected == "reference" else "padded"]
                ):
                    raise ValueError("Wrong selected chunk")
                logs[eid][t] = {k: v for k, v in row.items() if k != "arm"}
    if len(settings) != 1:
        raise ValueError("Missing or mixed probe settings")
    for eid, (_, steps) in outcomes.items():
        if steps <= 0 or sorted(logs[eid]) != list(range(0, steps, 5)):
            raise ValueError(f"Incomplete action coverage for {eid}")
    return outcomes, logs, settings.pop()


def compare(root):
    base, x, config = read_arm(root / "reference", "reference")
    repeat, y, second = read_arm(root / "repeat", "reference")
    alt, z, third = read_arm(root / "intervene", "intervene")
    if not (base.keys() == repeat.keys() == alt.keys() and config == second == third):
        raise ValueError("Settings or manifests differ")
    t, width = config
    details = {}
    for eid, (ok, n) in base.items():
        ok2, n2 = alt[eid]
        a, b = x[eid], z[eid]
        stable = x[eid] == y[eid] and base[eid] == repeat[eid]
        common = min(n, n2)
        prefix = {j for j in a if j < t} == {j for j in b if j < t} and all(
            b.get(j) == r for j, r in a.items() if j < t
        )
        eligible = n > t
        if eligible:
            prefix = (
                prefix
                and t in b
                and all(a[t][k] == b[t][k] for k in ("inputs", "single", "padded"))
            )
        changed = bool(
            eligible
            and t in b
            and any(
                a[t]["actions"][j] != b[t]["actions"][j]
                for j in range(min(5, common - t))
            )
        )
        same = x[eid] == z[eid] and base[eid] == alt[eid]
        unexplained = not changed and (
            base[eid] != alt[eid]
            or any(
                j not in b
                or a[j]["inputs"] != b[j]["inputs"]
                or a[j]["actions"][: min(5, n - j)] != b[j]["actions"][: min(5, n - j)]
                for j in a
            )
        )
        details[eid] = {
            "stable": stable,
            "prefix": prefix,
            "eligible": eligible,
            "executed_action_changed": changed,
            "unexplained": unexplained,
            "identical": same,
            "lost": ok and not ok2,
            "gained": ok2 and not ok,
            "steps_changed": n != n2,
            "reference": base[eid],
            "intervention": alt[eid],
        }
    keys = (
        "stable",
        "prefix",
        "eligible",
        "executed_action_changed",
        "unexplained",
        "lost",
        "gained",
        "steps_changed",
    )
    counts = {k: sum(int(row[k]) for row in details.values()) for k in keys}
    valid = (
        counts["stable"] == counts["prefix"] == len(base) and not counts["unexplained"]
    )
    return {
        "valid": valid,
        "episodes": len(base),
        "target": t,
        "width": width,
        "counts": counts,
        "details": details,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--arm", choices=["reference", "intervene"], required=True)
    serve.add_argument("--log", type=Path, required=True)
    plan = sub.add_parser("run")
    plan.add_argument("--model", default="pi05", choices=["pi05"])
    for name in ("runtime", "checkpoint", "policy-python", "out"):
        plan.add_argument("--" + name, type=Path, required=True)
    plan.add_argument("--suite", default="libero_goal")
    plan.add_argument("--episodes", type=int, default=2)
    plan.add_argument("--gpus", type=int, nargs="+", default=[0])
    plan.add_argument("--execute", action="store_true")
    for cmd in (serve, plan):
        cmd.add_argument("--step", type=int, default=0)
        cmd.add_argument("--width", type=int, default=8)
    show = sub.add_parser("check")
    show.add_argument("out", type=Path)
    args = p.parse_args()
    if args.command != "check" and (args.step < 0 or args.step % 5 or args.width < 2):
        p.error("Expected step in 0,5,... and width >=2")
    if args.command == "serve":
        from pi05_libero_batched_policy import Pi05BatchedLiberoPolicy
        from roboscope_pipeline import make_server

        args.log.mkdir(parents=True, exist_ok=True)
        with (args.log / f"{uuid.uuid4().hex}.jsonl").open("x") as f:
            policy = OneChunk(
                Pi05BatchedLiberoPolicy(max_batch_size=args.width),
                args.arm,
                args.step,
                args.width,
                f,
            )
            make_server(
                policy, os.environ["ROBOSCOPE_INFERENCE_SOCKET"], args.width, 0, "fixed"
            ).serve()
        return
    if args.command == "run":
        if (
            not 1 <= args.episodes <= 50
            or len(set(args.gpus)) != len(args.gpus)
            or min(args.gpus) < 0
        ):
            p.error("Use distinct nonnegative GPU IDs and 1..50 trials")
        if os.environ.get("PI05_STOCHASTIC_NOISE") == "1":
            p.error("Disable stochastic noise for this diagnostic")
        sys.path.insert(0, str(Path(__file__).resolve().parent / "benchmarks"))
        from tune_libero import make_command

        if args.execute:
            args.out.mkdir(parents=True, exist_ok=False)
            (args.out / "settings.json").write_text(
                json.dumps(vars(args), default=str, indent=2)
            )
        for name in ("reference", "intervene", "repeat"):
            directory = args.out.absolute() / name
            env, cmd = make_command(args, directory, "wire", "central_fifo")
            service = [
                str(args.policy_python.absolute()),
                str(Path(__file__).resolve()),
                "serve",
                "--arm",
                "intervene" if name == "intervene" else "reference",
                "--log",
                str(directory / "probe"),
                "--step",
                str(args.step),
                "--width",
                str(args.width),
            ]
            cmd[cmd.index("--policy-cmd") + 1] = shlex.join(service)
            print(*(f"{k}={v}" for k, v in env.items()), shlex.join(cmd), flush=True)
            if args.execute:
                subprocess.run(cmd, env={**os.environ, **env}, check=True)
        if not args.execute:
            return
    result = compare(args.out)
    if args.command == "run":
        (args.out / "diagnostic.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
