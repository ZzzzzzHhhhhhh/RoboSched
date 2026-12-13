"""Exercise the real RoboScope Kit Unix transport with a synthetic service time.

No GPU, weights or simulator are used. Timings are for testing *queue behavior*.
Run from the source tree with PYTHONPATH=examples and roboscope-kit==0.13.0.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import multiprocessing as mp
import random
import socket
import statistics
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from roboscope_kit import (
    ActionChunk,
    EpisodeContext,
    Observation,
    Policy,
    PolicyCapabilities,
    PolicyClient,
    PolicyServer,
    SessionContext,
)
from roboscope_kit.benchmark_specs import BenchmarkName, get_benchmark_spec
from roboscope_pipeline import make_server, summarize

ROOT = Path(__file__).resolve().parents[2]
CURVES = json.loads((ROOT / "benchmarks/results_summary.json").read_text())[
    "microbatch_curves"
]


def latencies(model, scale):
    curve = CURVES[model]
    sizes = [r["batch_size"] for r in curve]
    latency = [r["latency_ms"] * scale / 1000 for r in curve]
    return np.interp(np.arange(9), sizes, latency)


class TimedPolicy(Policy):
    def __init__(self, delays, horizon):
        self.delays = delays
        self.h = horizon
        self.sizes = []

    def load(self, context):
        return PolicyCapabilities(
            supported_benchmarks=("libero",),
            required_features=(
                "images.primary",
                "images.wrist",
                "state.proprioception",
                "language.instruction",
            ),
            supported_action_chunk_sizes=(self.h,),
            action_representations={"libero": "libero.delta-eef-v1"},
            observation_strides={"libero": self.h},
            max_batch_size=8,
            coalesce_action_requests=True,
        )

    def act(self, observation):
        return self.act_batch((observation,))[0]

    def act_batch(self, observations):
        b = len(observations)
        if len({o.episode_id for o in observations}) != b or b > 8:
            raise AssertionError("invalid batch")
        self.sizes.append(b)
        if self.delays[b]:
            time.sleep(self.delays[b])
        data = []
        for obs in observations:
            result = np.zeros((self.h, 7), dtype=np.float32)
            result[:, 0] = obs.features["images.primary"][0, 0, 0] / 256
            result[:, 1] = obs.features["images.wrist"][0, 0, 0] / 256
            data.append(ActionChunk(result))
        return tuple(data)


def _worker(path, encoding, start, worker_id, jobs, chunks, k, h, think_ms):
    # LIBERO in Kit 0.13 opens a fresh socket on each action chunk.
    with PolicyClient(path, encoding=encoding) as client:
        client.health()
        if client.encoding != encoding:
            raise RuntimeError(f"Negotiation failed for {encoding}")
    camera = np.zeros((256, 256, 3), dtype=np.uint8)
    wrist = np.zeros_like(camera)
    state = np.zeros(16, dtype=np.float32)
    state[6] = 1
    start.wait()
    before = time.perf_counter()
    for job in range(worker_id, jobs, k):
        eid = f"rollout-{job}"
        with PolicyClient(path, encoding=encoding) as client:
            client.reset(EpisodeContext(eid, "task-0"))
        camera[0, 0, 0] = job
        for step in range(chunks):
            wrist[0, 0, 0] = step
            obs = Observation(
                eid,
                step * h,
                {
                    "images.primary": camera,
                    "images.wrist": wrist,
                    "state.proprioception": state,
                    "language.instruction": "test",
                },
            )
            with PolicyClient(path, encoding=encoding) as client:
                action = client.act(obs).actions
                if client.encoding != encoding:
                    raise RuntimeError(f"Wrong frame type for {encoding}")
            if (
                action.shape != (h, 7)
                or not np.all(action[:, 0] == job / 256)
                or not np.all(action[:, 1] == step / 256)
            ):
                raise AssertionError("wrong reply")
            # Identical work per (episode, chunk) for all queue settings.
            jitter = 0.8 + 0.04 * ((job * 7 + step * 3) % 11)
            if think_ms:
                time.sleep(think_ms * jitter / 1000)
        with PolicyClient(path, encoding=encoding) as client:
            client.end_episode(eid)
    return before, time.perf_counter()


def measure(
    pool,
    manager,
    model,
    scale,
    jobs,
    chunks,
    k,
    think_ms,
    mode,
    wait_ms,
    encoding,
    strict=False,
):
    if jobs % k or jobs > 256 or chunks > 256 or jobs < 1 or chunks < 1:
        raise ValueError("Use 1..256 jobs divisible by K and 1..256 chunks")
    h = 8 if model.startswith("groot") else 5
    policy = TimedPolicy(latencies(model, scale), h)
    trace = io.StringIO()
    with TemporaryDirectory(dir="/tmp") as d:
        path = Path(d) / "server.sock"
        if mode == "native":
            service = PolicyServer(policy, path)
        else:
            service = make_server(policy, path, 8, wait_ms, mode, trace)
        t = threading.Thread(target=service.serve, daemon=True)
        t.start()
        # The 0.13 client can leak sockets when connect() races the initial bind.
        deadline = time.monotonic() + 5
        while True:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                if probe.connect_ex(str(path)) == 0:
                    break
            if time.monotonic() >= deadline:
                raise TimeoutError("Kit policy server did not bind the socket")
            time.sleep(0.002)
        master = PolicyClient(path)
        master.wait_until_ready(timeout_s=5)
        spec = get_benchmark_spec(BenchmarkName("libero"), "libero_goal")
        master.load(
            SessionContext(
                "bench", "stub", spec, eval_mode="strict" if strict else "fast"
            )
        )
        start = manager.Barrier(k, timeout=30)
        try:
            futures = [
                pool.submit(
                    _worker, path, encoding, start, w, jobs, chunks, k, h, think_ms
                )
                for w in range(k)
            ]
            times = [f.result(timeout=120) for f in futures]
            elapsed = max(t[1] for t in times) - min(t[0] for t in times)
        finally:
            master.unload()
            master.close()
            t.join(timeout=5)
        if t.is_alive() or sum(policy.sizes) != jobs * chunks:
            raise AssertionError("incomplete shutdown or requests")
        if strict and max(policy.sizes) != 1:
            raise AssertionError("strict mode was batched")
        rows = [json.loads(line) for line in trace.getvalue().splitlines()]
        stats = summarize(rows) if rows else {}
        return {
            "seconds": elapsed,
            "requests": jobs * chunks,
            "mean_b": statistics.mean(policy.sizes),
            "calls": len(policy.sizes),
            "full_batches": policy.sizes.count(8),
            "policy_wall_fraction": stats.get("policy_wall_fraction"),
            "collection_fraction": stats.get("collection_fraction"),
            "return_p50_ms": stats.get("return_p50_ms"),
            "return_p95_ms": stats.get("return_p95_ms"),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--chunks", type=int, default=12)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument(
        "--k16-control",
        action="store_true",
        help="Compare fixed and adaptive waits at K=16",
    )
    selection.add_argument(
        "--ipc-only", action="store_true", help="Zero service and return delay"
    )
    args = p.parse_args()
    rng = random.Random(args.seed)
    ctx = mp.get_context("spawn")
    with (
        args.output.open("x", newline="") as out,
        ctx.Manager() as manager,
        ProcessPoolExecutor(16, mp_context=ctx) as pool,
    ):
        writer = None
        for trial in range(args.repeats):
            runs = [
                (model, scale, think_ms, k, mode, wait_ms)
                for model, scale in (("groot_rtx4090", 0.20), ("pi05_a100_80g", 0.05))
                for think_ms in (5, 45)
                for k, mode, wait_ms in (
                    (8, "native", 0),
                    (8, "fixed", 5),
                    (8, "fixed", 25),
                    (8, "adaptive", 25),
                    (16, "native", 0),
                    (16, "adaptive", 25),
                )
            ]
            runs = [(*r, "msgpack") for r in runs] + [
                (*r, "json") for r in runs if r[3] == 8 and r[4] == "native"
            ]
            if args.k16_control:
                runs = [
                    (model, scale, think, 16, mode, delay, "msgpack")
                    for model, scale in (
                        ("groot_rtx4090", 0.20),
                        ("pi05_a100_80g", 0.05),
                    )
                    for think in (5, 45)
                    for mode, delay in (("native", 0), ("fixed", 25), ("adaptive", 25))
                ]
            if args.ipc_only:
                runs = [
                    ("groot_rtx4090", 0, 0, k, "native", 0, enc)
                    for k in (1, 8)
                    for enc in ("json", "msgpack")
                ]
            rng.shuffle(runs)
            for model, scale, think_ms, k, mode, wait_ms, encoding in runs:
                result = measure(
                    pool,
                    manager,
                    model,
                    scale,
                    args.jobs,
                    args.chunks,
                    k,
                    think_ms,
                    mode,
                    wait_ms,
                    encoding,
                )
                row = {
                    "trial": trial,
                    "model": model,
                    "scale": scale,
                    "encoding": encoding,
                    "think_ms": think_ms,
                    "k": k,
                    "mode": mode,
                    "wait_ms": wait_ms,
                    **result,
                }
                if writer is None:
                    writer = csv.DictWriter(out, list(row))
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
                print(
                    trial,
                    model,
                    encoding,
                    think_ms,
                    k,
                    mode,
                    wait_ms,
                    round(result["seconds"], 3),
                    round(result["mean_b"], 2),
                    flush=True,
                )


if __name__ == "__main__":
    main()
