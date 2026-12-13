"""Offline counterexample search on the two stateless LIBERO policy adapters.

Use a separate diagnostic job. A clean probe does not prove equivalence.
No captured observation will be sent to a remote service by this script.
"""

from __future__ import annotations

import argparse
import json
import math
import uuid
from pathlib import Path


class Capture:
    """Save one policy input per distinct episode, at most one batch per service."""

    def __init__(self, root: Path, capacity: int):
        self.path = root / f"inputs-{uuid.uuid4().hex}"
        self.path.mkdir(parents=True, mode=0o700)
        self.limit = capacity
        self.seen = set()

    def record(self, observations):
        import numpy as np

        for obs in observations:
            if len(self.seen) >= self.limit:
                return
            if obs.episode_id in self.seen:
                continue
            f = obs.features
            with (self.path / f"{len(self.seen):06d}.npz").open("xb") as out:
                np.savez(
                    out,
                    episode=obs.episode_id,
                    step=obs.step,
                    primary=f["images.primary"],
                    wrist=f["images.wrist"],
                    state=f["state.proprioception"],
                    instruction=f["language.instruction"],
                )
            self.seen.add(obs.episode_id)


def read_samples(directory):
    import numpy as np
    from roboscope_kit import Observation

    samples = []
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            samples.append(
                Observation(
                    str(z["episode"].item()),
                    int(z["step"].item()),
                    {
                        "images.primary": z["primary"],
                        "images.wrist": z["wrist"],
                        "state.proprioception": z["state"],
                        "language.instruction": str(z["instruction"].item()),
                    },
                )
            )
    if not samples or len({o.episode_id for o in samples}) != len(samples):
        raise ValueError("Provide one nonempty inputs-* directory with unique episodes")
    return tuple(samples)


def _copy(action):
    import numpy as np

    a = np.asarray(action)
    if a.dtype.kind != "f" or not a.size or not np.all(np.isfinite(a)):
        raise ValueError("Expected nonempty finite floating point actions")
    return a.copy()


def _diff(xs, ys):
    import numpy as np

    mismatches = 0
    maximum = 0.0
    for x, y in zip(xs, ys, strict=True):
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError("Action shape or dtype changed")
        if x.tobytes() != y.tobytes():
            mismatches += 1
            maximum = max(
                maximum,
                float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()),
            )
    if not math.isfinite(maximum):
        raise ValueError("Nonfinite action difference")
    return {"different": mismatches, "max_abs": maximum}


def audit(samples, one, batch, widths):
    """Callbacks return arrays, or a sequence of arrays, respectively.

    Rotate full-width batches to cover all inputs without padding or duplicates
    within a call. Compare by input identity even in reversed order.
    """
    samples = tuple(samples)
    widths = sorted(set(widths))
    n = len(samples)
    if not widths or min(widths) < 1 or max(widths) > n:
        raise ValueError("Widths must be positive and no larger than the sample count")

    def single():
        return [_copy(one(x)) for x in samples]

    def evaluate(width, order):
        results = []
        # The last group may reuse earlier peers to keep the requested shape.
        for start in range(0, n, width):
            ids = [order[(start + j) % n] for j in range(width)]
            outputs = batch(tuple(samples[i] for i in ids))
            for i, action in zip(ids, outputs, strict=True):
                results.append((i, _copy(action)))
        return results

    ref = single()
    rows = []
    normal = list(range(n))
    for b in widths:
        first = evaluate(b, normal)
        repeated = evaluate(b, normal)
        reverse = evaluate(b, normal[::-1])
        shifted = evaluate(b, normal[1:] + normal[:1])
        expected = [ref[i] for i, _ in first]
        primary = [v for _, v in first]

        # Use the first n natural-order predictions as the canonical row for each input.
        # Also check every wrapped peer, including those encountered a second time.
        def versus_first(pairs, primary=primary):
            return _diff([primary[i] for i, _ in pairs], [v for _, v in pairs])

        rows.append(
            {
                "width": b,
                "exposures": len(first),
                "vs_single": _diff(expected, primary),
                "repeat": _diff(primary, [v for _, v in repeated]),
                "reverse": versus_first(reverse),
                "shifted": versus_first(shifted),
            }
        )
    repeat = _diff(ref, single())
    unstable = repeat["different"] > 0 or any(r["repeat"]["different"] for r in rows)
    changed = any(
        r[k]["different"] for r in rows for k in ("vs_single", "reverse", "shifted")
    )
    status = (
        "unstable_repeats"
        if unstable
        else "difference_found"
        if changed
        else "no_difference_observed"
    )
    return {"n": n, "single_repeat": repeat, "widths": rows, "status": status}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--model", choices=("pi05", "groot"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--pi05-compile", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output path")
    from roboscope_kit import SessionContext
    from roboscope_kit.benchmark_specs import BenchmarkName, get_benchmark_spec

    samples = read_samples(args.inputs)
    cap = max(args.widths)
    if min(args.widths) < 1 or cap > len(samples):
        p.error("Select widths between 1 and the number of captured inputs")
    if args.model == "pi05":
        from pi05_libero_batched_policy import Pi05BatchedLiberoPolicy

        policy = Pi05BatchedLiberoPolicy(
            max_batch_size=cap, compile_full_batch=args.pi05_compile
        )
    else:
        if args.pi05_compile:
            p.error("--pi05-compile requires --model pi05")
        from groot_libero_batched_policy import GrootN17LiberoBatchedPolicy

        policy = GrootN17LiberoBatchedPolicy(max_batch_size=cap)
    spec = get_benchmark_spec(BenchmarkName("libero"), args.suite)
    policy.load(
        SessionContext("batch-probe", str(args.checkpoint), spec, eval_mode="fast")
    )
    try:
        result = audit(
            samples,
            lambda x: policy.act(x).actions,
            lambda xs: [y.actions for y in policy.act_batch(xs)],
            args.widths,
        )
        import torch

        result.update(
            model=args.model,
            checkpoint=str(args.checkpoint),
            suite=args.suite,
            torch=torch.__version__,
            device=torch.cuda.get_device_name(0),
            compile_full_batch=args.pi05_compile,
        )
    finally:
        policy.unload()
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["status"])
    return 0 if result["status"] == "no_difference_observed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
