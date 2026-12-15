"""Serve the unchanged LIBERO_PANDA SIPB adapter over local shared memory."""

from __future__ import annotations

import argparse
import json
import os
import signal
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from groot_libero_sipb_policy import GrootN17LiberoSIPBPolicy

from robosched.serving.microbatch import MicroBatchPolicyServer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--initial-checkpoint", type=Path, required=True)
    ap.add_argument("--sock", type=Path, required=True)
    ap.add_argument("--stats-out", type=Path, required=True)
    ap.add_argument("--canonical-b", type=int, default=8)
    ap.add_argument("--canonical-l", type=int, default=160)
    ap.add_argument("--base-seed", default="97")
    ap.add_argument("--wait-ms", type=float, default=15)
    ap.add_argument("--adaptive-wait", action="store_true")
    ap.add_argument("--service-wait", action="store_true")
    args = ap.parse_args()
    policy = GrootN17LiberoSIPBPolicy(
        mode="sipb_sync",
        canonical_b=args.canonical_b,
        canonical_l=args.canonical_l,
        base_seed=args.base_seed,
        stats_path=str(args.stats_out),
    )
    current = args.initial_checkpoint.resolve()
    policy.load(SimpleNamespace(checkpoint_path=current))

    def switch(path):
        if Path(path).resolve() != current:
            raise ValueError(
                "The native example serves one immutable checkpoint per run"
            )

    def infer(rows):
        batch = []
        for x in rows:
            state = np.asarray(
                x["state"][:3] + x["quat"] + x["state"][-2:], dtype=np.float32
            )
            batch.append(
                SimpleNamespace(
                    episode_id=x["episode_key"],
                    step=x["step"],
                    features={
                        "images.primary": x["frames"]["agentview"],
                        "images.wrist": x["frames"]["wrist"],
                        "state.proprioception": state,
                        "language.instruction": x["prompt"],
                    },
                )
            )
        return [chunk.actions.tolist() for chunk in policy.act_batch(tuple(batch))]

    server = MicroBatchPolicyServer(
        infer,
        socket_path=args.sock,
        max_batch_size=args.canonical_b,
        max_wait_ms=args.wait_ms,
        adaptive_wait=args.adaptive_wait,
        service_wait=args.service_wait,
        record_timing=True,
        initial_checkpoint=str(current),
        reload_fn=switch,
    )
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    server.start()
    try:
        stop.wait()
    finally:
        server.stop()
        policy.unload()
        engine = json.loads(args.stats_out.read_text())
        args.stats_out.write_text(
            json.dumps({"engine": engine, "server": server.stats(),
                        "cpus": sorted(os.sched_getaffinity(0))}, indent=2)
        )


if __name__ == "__main__":
    main()
