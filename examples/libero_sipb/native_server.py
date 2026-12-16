"""Serve the existing LIBERO_PANDA or pi0.5 adapter over local shared memory."""

from __future__ import annotations

import argparse
import json
import os
import signal
import threading
import time
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from robosched.serving.microbatch import MicroBatchPolicyServer


def policy_input(row, *, pi05_seed=None):
    # Both adapters consume the same first nine state coordinates as the
    # native Kit observation. Its extra arm joints are audited in the worker.
    state = np.asarray(row["state"][:3] + row["quat"] + row["state"][-2:], dtype=np.float32)
    key = row["episode_key"]
    if pi05_seed is not None:
        # The unmodified pi05 adapter hashes (episode_id, step) internally.
        key = f"{pi05_seed}/{key}"
    return SimpleNamespace(
        episode_id=key,
        step=row["step"],
        features={
            "images.primary": row["frames"]["agentview"],
            "images.wrist": row["frames"]["wrist"],
            "state.proprioception": state,
            "language.instruction": row["prompt"],
        },
    )


def pi05_summary(histogram, width, length, boot_s):
    calls = sum(histogram.values())
    n = sum(k * count for k, count in histogram.items())
    return dict(mode="pi05", real_queries=n, calls=calls,
                padded_slots=calls*width - n, real_b_hist=dict(histogram),
                canonical_b=width, canonical_l=length, avg_real_b=n/max(calls, 1), boot_s=boot_s)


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
    ap.add_argument("--input-stage", choices=("serial", "ahead"), default="serial")
    ap.add_argument("--input-layout", choices=("original", "dense", "direct", "isolated"), default="original")
    ap.add_argument("--audit-model-inputs", action="store_true")
    ap.add_argument("--tensor-readers", type=int, default=1)
    ap.add_argument("--batch-order", choices=("fifo", "remaining", "drain", "caps", "slots"), default="fifo")
    ap.add_argument("--order-workers", type=int, default=0)
    ap.add_argument("--episode-count", type=int, default=0)
    ap.add_argument("--service-wait", action="store_true")
    ap.add_argument("--cycle-wait-ms", type=float, default=0.0)
    ap.add_argument("--period-wait-ms", type=float, default=0.0)
    ap.add_argument("--sim-slots", type=int, default=0)
    ap.add_argument("--sim-order", default="fcfs")
    ap.add_argument("--pi05", action="store_true")
    ap.add_argument("--session", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    from input_layout import TensorReaders

    with closing(TensorReaders()) as readers, ExitStack() as resources:
        serve(args, readers, ap, resources)


def serve(args, readers, ap, resources):
    def select_readers(count):
        if not 1 <= count <= min(args.canonical_b, len(os.sched_getaffinity(0))):
            raise ValueError("Tensor readers exceed batch width or policy CPU mask")
        if count > 1 and not args.audit_model_inputs:
            raise ValueError("Tensor readers require canonical model input hashes")
        readers.select(count)

    select_readers(args.tensor_readers)
    t0 = time.monotonic()
    widths = Counter()
    if args.pi05:
        if args.input_layout != "original" or args.audit_model_inputs:
            ap.error("This adapter owns its input processing")
        if args.input_stage != "serial":
            ap.error("The pi05 adapter owns input processing")
        if args.canonical_l != 200 or os.environ.get("PI05_STOCHASTIC_NOISE", "0") != "0":
            ap.error("Inconsistent pi05 request protocol")
        from pi05_libero_batched_policy import Pi05BatchedLiberoPolicy

        policy = Pi05BatchedLiberoPolicy(
            execute_horizon=5, max_batch_size=args.canonical_b, num_steps=10,
            canonical_batch=True, compile_full_batch=False,
        )
    else:
        from groot_libero_sipb_policy import GrootN17LiberoSIPBPolicy

        policy = GrootN17LiberoSIPBPolicy(
            mode="sipb_sync",
            canonical_b=args.canonical_b,
            canonical_l=args.canonical_l,
            base_seed=args.base_seed,
            stats_path="" if args.session else str(args.stats_out),
        )
    current = args.initial_checkpoint.resolve()
    policy.load(SimpleNamespace(checkpoint_path=current))
    from cpu_input import Preparation
    from input_layout import model_inputs

    layout = None if args.pi05 else Preparation(policy, current, args.audit_model_inputs)
    if layout is not None:
        resources.callback(layout.close)
        layout.select(args.input_layout)
    audited = Counter()
    boot_s = time.monotonic() - t0

    def switch(path):
        if Path(path).resolve() != current:
            raise ValueError(
                "The native example serves one immutable checkpoint per run"
            )

    def infer(rows):
        if args.audit_model_inputs:
            return execute(prepare(rows))
        batch = tuple(policy_input(x, pi05_seed=args.base_seed if args.pi05 else None) for x in rows)
        widths[len(batch)] += 1
        return [chunk.actions.tolist() for chunk in policy.act_batch(batch)]

    def snapshot():
        if args.pi05:
            engine = pi05_summary(widths, args.canonical_b, args.canonical_l, boot_s)
            if (engine["real_queries"], engine["calls"]) != (policy._total_items, policy._batch_calls):
                raise RuntimeError("Disagreement with the pi05 model's service counters")
            return engine
        return dict(policy.summary(), boot_s=boot_s, model_readers=readers.count,
                    **layout.summary(), **audited)

    from robosched.serving.ahead import InputStages

    def prepare(rows):
        observations = tuple(policy_input(x) for x in rows)
        payload = layout.prepare(observations)
        if args.audit_model_inputs:
            start = time.monotonic()
            proofs = model_inputs(payload, args.canonical_b, executor=readers.executor)
            if len(proofs) != len(rows):
                raise RuntimeError("Missing CPU tensor row")
            for row, proof in zip(rows, proofs):
                row["_robosched_tensor_sha256"] = proof
            audited["model_rows"] += len(rows)
            audited["model_hash_s"] += time.monotonic() - start
        return payload

    def execute(payload):
        return [chunk.actions.tolist() for chunk in policy.run_gpu(*payload[:4])]

    stages = None if args.pi05 else InputStages(prepare, execute)
    if args.session:
        from session import serve_jobs

        try:
            serve_jobs(args, infer, snapshot, stages=stages, select_readers=select_readers,
                       select_layout=None if layout is None else layout.select)
        finally:
            policy.unload()
        return

    server = MicroBatchPolicyServer(
        infer,
        input_stages=stages if args.input_stage == "ahead" else None,
        batch_order=args.batch_order, episode_count=args.episode_count, order_workers=args.order_workers,
        socket_path=args.sock,
        max_batch_size=args.canonical_b,
        max_wait_ms=args.wait_ms,
        adaptive_wait=args.adaptive_wait,
        service_wait=args.service_wait,
        cycle_wait_ms=args.cycle_wait_ms,
        period_wait_ms=args.period_wait_ms,
        sim_slots=args.sim_slots, sim_order=args.sim_order,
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
        from session import policy_runtime

        runtime = policy_runtime()
        engine = snapshot()
        policy.unload()
        args.stats_out.write_text(
            json.dumps({"engine": engine, "server": server.stats(),
                        "device": os.environ.get("CUDA_VISIBLE_DEVICES"), "runtime": runtime,
                        "cpus": sorted(os.sched_getaffinity(0))}, indent=2)
        )


if __name__ == "__main__":
    main()
