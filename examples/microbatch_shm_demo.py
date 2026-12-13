#!/usr/bin/env python3
"""Two-line native zero-copy SHM dynamic micro-batching demo (zero GPUs required).

Shows how any batched VLA inference function is exposed over Unix Domain Socket +
POSIX Shared Memory so K simulator workers automatically coalesce into GPU batches
without Docker, Ray, or third-party dependencies.

Run:
  PYTHONPATH=src python3 examples/microbatch_shm_demo.py
"""

from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from robosched.serving import MicroBatchPolicyClient, serve_policy


def main() -> None:
    ckpt_state = {"path": "ckpt_step_10k"}

    # Step 1: Define your batched VLA inference function (receives list[obs] with zero-copy frames).
    def mock_vla_act_batch(batch: list[dict[str, Any]]) -> list[list[float]]:
        # Sublinear batch latency simulating a real VLM+DiT forward pass:
        # B=1 takes 12ms, B=8 takes ~19ms (5x higher per-GPU throughput!).
        time.sleep(0.011 + 0.001 * len(batch))
        return [[0.1 * (i + 1), -0.05, 0.0, 1.0] for i in range(len(batch))]

    def reload_weights(new_ckpt: str) -> None:
        time.sleep(0.02)
        ckpt_state["path"] = new_ckpt

    with tempfile.TemporaryDirectory() as tmp:
        sock = Path(tmp) / "vla_policy.sock"
        # Step 2: Two lines to serve any policy with zero-copy SHM frame passing!
        # Optional `bucket_key_fn` enables Length-Exact SIPB (zero sequence padding across prompts).
        server = serve_policy(
            mock_vla_act_batch,
            socket_path=sock,
            max_batch_size=8,
            max_wait_ms=4.0,
            reload_fn=reload_weights,
            bucket_key_fn=lambda obs: len(str(obs.get("instruction", "")).split()),
            initial_checkpoint=ckpt_state["path"],
        )
        try:
            # Launch 8 concurrent simulator workers sending 192KB RGB frames via POSIX SHM.
            fake_rgb = bytes(256 * 256 * 3)
            seen_batches: list[int] = []
            lock = threading.Lock()

            def worker(wid: int) -> None:
                with MicroBatchPolicyClient(sock) as client:
                    for step in range(8):
                        resp = client.act(
                            {"worker_id": wid, "step": step, "instruction": "pick up mug"},
                            frames={"images.primary": fake_rgb},
                        )
                        with lock:
                            seen_batches.append(int(resp["batch_size"]))

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            t0 = time.monotonic()
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            dt = time.monotonic() - t0

            with MicroBatchPolicyClient(sock) as admin:
                reload_resp = admin.reload_checkpoint("ckpt_step_20k")
                st = admin.stats()

            print(f"Completed {st['requests']} batched RGB inferences across 8 workers in {dt:.3f}s")
            print(
                f"Coalesced batches={st['batches']}  avg_B={st['avg_batch_size']}  "
                f"max_B={st['max_batch_size_seen']}  hist={st['batch_histogram']}"
            )
            print(
                f"Hot checkpoint reload -> {reload_resp['checkpoint']} in "
                f"{reload_resp['reload_s']*1000:.1f}ms (sim workers stayed warm)"
            )
        finally:
            server.stop()


if __name__ == "__main__":
    main()
