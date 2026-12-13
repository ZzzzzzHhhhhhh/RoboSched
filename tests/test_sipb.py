"""Unit tests for Schedule-Invariant Pipelined Micro-Batching (SIPB)."""

from __future__ import annotations

import unittest
from collections.abc import Mapping

from robosched.serving.sipb import (
    PerItemRandnContext,
    SIPBProfilePoint,
    audit_schedule_invariance,
    pad_collated_batch,
    pad_sequence_tensors,
    plan_sipb_pipeline,
    query_seed,
)

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


class _DummyBatchFeature(Mapping):
    """Minimal HuggingFace BatchFeature-like Mapping (not a dict subclass)."""

    def __init__(self, data: dict):
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, val):
        self._data[key] = val

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


class TestSIPB(unittest.TestCase):
    def test_query_seed_deterministic_and_unique(self):
        s1 = query_seed(97, "task-0001-episode-0002", 16)
        s2 = query_seed("97", "task-0001-episode-0002", 16)
        s3 = query_seed(97, "task-0001-episode-0002", 24)
        s4 = query_seed(97, "task-0001-episode-0003", 16)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertNotEqual(s1, s4)
        self.assertTrue(0 <= s1 < (1 << 63))

    def test_littles_law_pipeline_planner_groot_and_pi05(self):
        # GR00T-N1.7 on RTX 4090-48GB: high CPU prep fraction (27%-36%) -> async_prep=True
        groot_profile = [
            SIPBProfilePoint(batch_size=1, prep_ms=12.7, gpu_ms=116.8, vram_gib=6.39),
            SIPBProfilePoint(batch_size=4, prep_ms=28.9, gpu_ms=117.3, vram_gib=6.39),
            SIPBProfilePoint(batch_size=8, prep_ms=54.2, gpu_ms=144.1, vram_gib=6.39),
            SIPBProfilePoint(batch_size=12, prep_ms=97.0, gpu_ms=173.0, vram_gib=6.65),
        ]
        plan_g = plan_sipb_pipeline(
            groot_profile,
            sim_chunk_ms=210.0,
            action_horizon=8,
            gpu_vram_gib=48.0,
            worker_vram_gib=0.45,
            max_workers=24,
            max_replicas=1,
            allow_async_prep=True,
        )
        self.assertTrue(plan_g.async_prep)
        self.assertGreaterEqual(plan_g.canonical_b, 8)
        self.assertGreater(plan_g.workers, plan_g.canonical_b)
        self.assertGreater(plan_g.predicted_steps_per_s, 300.0)

        plan_g_sync = plan_sipb_pipeline(
            groot_profile,
            sim_chunk_ms=210.0,
            action_horizon=8,
            gpu_vram_gib=48.0,
            worker_vram_gib=0.45,
            max_workers=24,
            max_replicas=1,
        )
        self.assertFalse(plan_g_sync.async_prep)
        self.assertGreaterEqual(plan_g_sync.canonical_b, 8)

        # Pi0.5 3.64B on A100-80GB: negligible CPU prep (0.2%) -> async_prep=False
        pi05_profile = [
            SIPBProfilePoint(batch_size=1, prep_ms=0.5, gpu_ms=810.5, vram_gib=7.23),
            SIPBProfilePoint(batch_size=4, prep_ms=1.0, gpu_ms=662.3, vram_gib=7.83),
            SIPBProfilePoint(batch_size=8, prep_ms=1.1, gpu_ms=712.8, vram_gib=8.63),
            SIPBProfilePoint(batch_size=12, prep_ms=1.6, gpu_ms=865.4, vram_gib=9.43),
            SIPBProfilePoint(batch_size=16, prep_ms=3.8, gpu_ms=1253.0, vram_gib=10.23),
        ]
        plan_p = plan_sipb_pipeline(
            pi05_profile,
            sim_chunk_ms=130.0,
            action_horizon=5,
            gpu_vram_gib=80.0,
            worker_vram_gib=0.45,
            max_workers=24,
            max_replicas=1,
        )
        self.assertFalse(plan_p.async_prep)
        self.assertEqual(plan_p.canonical_b, 12)
        self.assertGreaterEqual(plan_p.workers, 14)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_audit_schedule_invariance_detects_batch_drift(self):
        samples = [{"id": i, "x": float(i + 1)} for i in range(6)]

        # Invariant batched function
        def invariant_fn(batch):
            return [np.array([it["x"] * 2.0, it["x"] + 1.0], dtype=np.float32) for it in batch]

        ok = audit_schedule_invariance(invariant_fn, samples, canonical_b=4)
        self.assertTrue(all(v["bit_exact"] for v in ok.values()))
        self.assertTrue(all(v["max_abs_diff"] == 0.0 for v in ok.values()))

        # Non-invariant function whose output depends on batch size and neighbors
        def drifting_fn(batch):
            mean_x = sum(it["x"] for it in batch) / len(batch)
            return [np.array([it["x"] + 0.01 * mean_x], dtype=np.float32) for it in batch]

        bad = audit_schedule_invariance(drifting_fn, samples, canonical_b=4)
        self.assertFalse(bad["tail_clone_pad"]["bit_exact"])
        self.assertFalse(bad["heterogeneous_neighbors"]["bit_exact"])

    @unittest.skipIf(torch is None, "torch not installed")
    def test_pad_sequence_and_post_collation_batch_padding(self):
        # Nested BatchFeature-like Mapping (not a dict subclass!)
        bf = _DummyBatchFeature(
            {
                "inputs": _DummyBatchFeature(
                    {
                        "input_ids": torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.long),
                        "attention_mask": torch.tensor([[1, 1, 1], [0, 1, 1]], dtype=torch.long),
                        "pixel_values": torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(8, 3),
                        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2], [1, 3, 3], [1, 3, 3]]),
                    }
                )
            }
        )
        pad_sequence_tensors(bf, target_len=5, pad_token_id=99, pad_side="left")
        self.assertEqual(tuple(bf["inputs"]["input_ids"].shape), (2, 5))
        self.assertEqual(bf["inputs"]["input_ids"][0].tolist(), [99, 99, 10, 11, 12])
        self.assertEqual(bf["inputs"]["attention_mask"][0].tolist(), [0, 0, 1, 1, 1])

        # Exceeding L* must fail loudly
        with self.assertRaises(ValueError):
            pad_sequence_tensors(bf, target_len=4, pad_token_id=99, pad_side="left")

        padded = pad_collated_batch(bf, real_b=2, canonical_b=5)
        self.assertEqual(tuple(padded["inputs"]["input_ids"].shape), (5, 5))
        self.assertEqual(tuple(padded["inputs"]["pixel_values"].shape), (20, 3))
        self.assertEqual(tuple(padded["inputs"]["image_grid_thw"].shape), (10, 3))
        # Cloned slots must equal slot 0 bit-for-bit
        self.assertTrue(torch.equal(padded["inputs"]["input_ids"][2], padded["inputs"]["input_ids"][0]))
        self.assertTrue(torch.equal(padded["inputs"]["pixel_values"][8:12], padded["inputs"]["pixel_values"][0:4]))

    @unittest.skipIf(torch is None, "torch not installed")
    def test_per_item_randn_context_order_invariance(self):
        seeds = [query_seed(97, f"ep-{i}", 8) for i in range(4)]
        with PerItemRandnContext(seeds) as ctx1:
            a = torch.randn((4, 8, 7))
        self.assertEqual(ctx1.used, 1)
        with PerItemRandnContext(list(reversed(seeds))) as ctx2:
            b = torch.randn((4, 8, 7))
        self.assertEqual(ctx2.used, 1)
        self.assertTrue(torch.equal(a, torch.flip(b, dims=[0])))

    def test_microbatch_server_canonical_batch_padding(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from robosched.serving import MicroBatchPolicyClient, serve_policy

        seen_sizes: list[int] = []

        def act_batch(obs_list):
            seen_sizes.append(len(obs_list))
            return [{"v": o["id"] * 10} for o in obs_list]

        with TemporaryDirectory() as td:
            sock = Path(td) / "sipb.sock"
            srv = serve_policy(
                act_batch,
                socket_path=sock,
                max_batch_size=4,
                max_wait_ms=2.0,
                canonical_batch=True,
            )
            try:
                with MicroBatchPolicyClient(sock) as cli:
                    resp = cli.act({"id": 7})
                    self.assertEqual(resp["action"], {"v": 70})
                    self.assertEqual(resp["batch_size"], 1)
                    self.assertEqual(resp["canonical_batch_size"], 4)
                    st = cli.stats()
                    self.assertTrue(st["canonical_batch"])
                    self.assertEqual(st["padded_slots"], 3)
            finally:
                srv.stop()
        self.assertEqual(seen_sizes, [4])

    def test_microbatch_server_length_exact_bucketing(self):
        import concurrent.futures
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from robosched.serving import MicroBatchPolicyClient, MicroBatchPolicyServer

        seen_buckets: list[set[int]] = []

        def act_batch(obs_list):
            seen_buckets.append({int(o["L"]) for o in obs_list})
            return [{"id": o["id"], "L": o["L"]} for o in obs_list]

        with TemporaryDirectory() as td:
            sock = Path(td) / "bucket.sock"
            srv = MicroBatchPolicyServer(
                act_batch,
                socket_path=sock,
                max_batch_size=4,
                max_wait_ms=15.0,
                bucket_key_fn=lambda obs: int(obs["L"]),
            )
            srv.start()
            try:
                clients = [MicroBatchPolicyClient(sock) for _ in range(4)]
                try:
                    reqs = [{"id": 0, "L": 141}, {"id": 1, "L": 146}, {"id": 2, "L": 141}, {"id": 3, "L": 146}]
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                        futs = [pool.submit(c.act, r) for c, r in zip(clients, reqs)]
                        outs = [f.result()["action"] for f in futs]
                    self.assertEqual(outs, reqs)
                finally:
                    for c in clients:
                        c.close()
            finally:
                srv.stop()
        # Every executed batch must contain strictly one sequence-length bucket.
        self.assertTrue(len(seen_buckets) >= 2)
        for bset in seen_buckets:
            self.assertEqual(len(bset), 1, f"Mixed sequence lengths in one batch: {bset}")

    def test_heartbeat_does_not_regress_active_checkpoint(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from robosched.backends.persistent_cmd import PersistentCommandBackend
        from robosched.core.types import WorkItemSpec
        from robosched.runtime.coordinator import CoordinatorState

        items = [
            WorkItemSpec(item_id="ckA::t0-ep0", group_id="t0", checkpoint_id="ckA", ordinal=0, payload={"task": "t0", "episode": 0}),
            WorkItemSpec(item_id="ckB::t0-ep0", group_id="t0", checkpoint_id="ckB", ordinal=1, payload={"task": "t0", "episode": 0}),
        ]
        be = PersistentCommandBackend(cmd_template="true", items=items)
        with TemporaryDirectory() as td:
            st = CoordinatorState(
                items=items,
                output_dir=Path(td),
                policy="central_fifo",
                backend=be,
                expected_nodes=1,
                checkpoint_paths={"ckA": "/tmp/a.pt", "ckB": "/tmp/b.pt"},
            )
            st.register_node({"node_id": "n0", "gpu_device": "0", "concurrency": 2, "replicas": 1})
            st.mark_ready("n0")
            # Pull first item (ckA)
            p1 = st.pull_work("n0", want=1, block=False)
            self.assertEqual(p1["items"][0]["checkpoint_id"], "ckA")
            # Pull second item (ckB) -> transitions active_checkpoint to ckB
            p2 = st.pull_work("n0", want=1, block=False)
            self.assertEqual(p2["items"][0]["checkpoint_id"], "ckB")
            self.assertEqual(p2["switch_checkpoint"]["checkpoint_id"], "ckB")
            self.assertEqual(st.nodes["n0"].active_checkpoint, "ckB")
            # Stale async heartbeat reporting ckA must NOT regress active_checkpoint!
            st.heartbeat("n0", active_checkpoint="ckA")
            self.assertEqual(st.nodes["n0"].active_checkpoint, "ckB")
            st.close()

    def test_persistent_cmd_forwards_trajectory_metadata(self):
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from robosched.backends.persistent_cmd import PersistentCommandBackend
        from robosched.core.types import WorkItemSpec

        worker_code = (
            "from robosched.worker import run_worker_loop\n"
            "def ev(ctx):\n"
            "    rid = f'{ctx.item_id}-r0'\n"
            "    return {'record_id': rid, 'success': True, 'steps': 5, "
            "'metadata': {'robosched_trajectory_v1': {rid: {'inputs': 'a'*64, 'actions': 'b'*64, 'states': 'c'*64}}}}\n"
            "run_worker_loop(ev)\n"
        )
        with TemporaryDirectory() as td:
            wp = Path(td) / "w.py"
            wp.write_text(worker_code, encoding="utf-8")
            item = WorkItemSpec(item_id="t0-ep0", group_id="t0", ordinal=0, payload={"task": "t0", "episode": 0})
            be = PersistentCommandBackend(cmd_template=f"{sys.executable} {wp}", items=[item])
            be.setup_node(gpu_device="cpu", concurrency=1, scratch_dir=Path(td) / "scratch")
            try:
                res = be.execute_item(item, worker_id=0, gpu_device="cpu", scratch_dir=Path(td) / "scratch")
            finally:
                be.teardown_node()
            self.assertIn("metadata", res)
            self.assertIn("robosched_trajectory_v1", res["metadata"])
            self.assertIn("t0-ep0-r0", res["metadata"]["robosched_trajectory_v1"])

    def test_serve_policy_forwards_bucket_key_and_initial_checkpoint(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from robosched.serving import MicroBatchPolicyClient, serve_policy

        reloads: list[str] = []

        def act_batch(batch):
            return [[len(batch), len(obs.get("instruction", ""))] for obs in batch]

        def reload_fn(ck: str) -> None:
            reloads.append(ck)

        with TemporaryDirectory() as td:
            sock = Path(td) / "srv.sock"
            srv = serve_policy(
                act_batch,
                socket_path=sock,
                max_batch_size=4,
                max_wait_ms=10.0,
                reload_fn=reload_fn,
                bucket_key_fn=lambda obs: len(str(obs.get("instruction", ""))),
                initial_checkpoint="ckpt_v0",
            )
            try:
                with MicroBatchPolicyClient(sock) as cli:
                    r0 = cli.reload_checkpoint("ckpt_v0")
                    self.assertTrue(r0.get("ok"))
                    self.assertEqual(reloads, [], "Idempotent initial_checkpoint should not trigger reload_fn")
                    r1 = cli.reload_checkpoint("ckpt_v1")
                    self.assertTrue(r1.get("ok"))
                    self.assertEqual(reloads, ["ckpt_v1"])
                    out = cli.act({"instruction": "pick"}, expected_checkpoint="ckpt_v1")
                    self.assertEqual(out["action"], [1, 4])
            finally:
                srv.stop()

    def test_trajectory_digest_end_to_end_audit_pairs(self):
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from robosched.cli.main import main as cli_main
        from robosched.cli.pairs import audit_pairs
        from robosched.worker import TrajectoryDigest

        # Empty digest must fail closed.
        empty = TrajectoryDigest("x-r0")
        with self.assertRaises(ValueError):
            empty.digests()

        worker_code = (
            "from robosched import run_worker_loop\n"
            "def ev(ctx):\n"
            "    d = ctx.trajectory_digest()\n"
            "    for s in range(3):\n"
            "        d.record_input({'task': ctx.task, 'ep': ctx.episode, 's': s}, b'\\x01\\x02')\n"
            "        d.record_action([0.1 * s, float(ctx.policy_seed % 7)])\n"
            "        d.record_state(s + 1, s == 2)\n"
            "    return {'success': (ctx.episode % 2 == 0), 'steps': 3, 'metadata': d.to_metadata()}\n"
            "run_worker_loop(ev)\n"
        )
        with TemporaryDirectory() as td:
            wp = Path(td) / "generic_sim_worker.py"
            wp.write_text(worker_code, encoding="utf-8")
            cmd = f"{sys.executable} {wp}"
            out_a = Path(td) / "run_fifo"
            out_b = Path(td) / "run_car"
            for policy, out_dir in (("central_fifo", out_a), ("cost_aware_rebalance", out_b)):
                cli_main(
                    [
                        "run",
                        "--backend", "persistent-cmd",
                        "--benchmark", "custom_sim",
                        "--suite", "multi_task_demo",
                        "--tasks", "task_a,task_b",
                        "--episodes", "2",
                        "--cmd", cmd,
                        "--node", "node0:0:2:1",
                        "--policy", policy,
                        "--budget-mode", "exact",
                        "--start-mode", "barrier",
                        "--speculative-mode", "off",
                        "--protocol-id", "generic_sim_v1",
                        "--output-dir", str(out_dir),
                    ]
                )
            report = audit_pairs(out_a, out_b)
            self.assertTrue(report["trajectory_verified"], report)
            self.assertEqual(report["trajectory_pairs"], 4)
            self.assertEqual(report["paired"]["lost"], 0)
            self.assertEqual(report["paired"]["gained"], 0)
            self.assertEqual(report["paired"]["length_changes"], 0)


if __name__ == "__main__":
    unittest.main()
