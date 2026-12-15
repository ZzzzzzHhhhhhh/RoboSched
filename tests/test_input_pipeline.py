"""Adversarial arrival orders for a single full FIFO reservation."""
from __future__ import annotations

import copy
import importlib.util
import queue
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from robosched.serving.ahead import FullBatchAhead, InputStages
from robosched.serving.microbatch import MicroBatchPolicyClient, MicroBatchPolicyServer, _PendingRequest

HERE = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(HERE/"examples/libero_sipb"), *sys.path]):
    from compare import check_stages, check_batches
    from sequence import validate
    from session import split_command


class TestInputs(unittest.TestCase):
    def test_no_early_partial_or_extra_reservation(self):
        fifo = queue.Queue()
        seen = []
        next_batch = threading.Event()

        def prepare(rows):
            seen.append([x["n"] for x in rows])
            if len(seen) == 2:
                next_batch.set()
            return seen[-1]

        def item(i):
            return _PendingRequest(obs=dict(n=i), expected_checkpoint="p")

        def compute(data):
            if data == [0]:
                ahead.put(item(1))
                self.assertTrue(fifo.qsize() == 1 and len(seen) == 1)
                ahead.put(item(2))
                self.assertTrue(next_batch.wait(2))
                ahead.put(item(3))
                ahead.put(item(4))
                self.assertEqual(fifo.qsize(), 2)
                self.assertEqual(seen, [[0], [1, 2]])
            return data

        ahead = FullBatchAhead(InputStages(prepare, compute), fifo, 2, "p", record=True)
        try:
            self.assertEqual(ahead.run([item(0)], None), [0])
            self.assertEqual(ahead.run(*ahead.take()), [1, 2])
            self.assertEqual(ahead.run(*ahead.take()), [3, 4])
            self.assertIsNone(ahead.take())
            self.assertEqual(ahead.stats()["reserved"], 2)
        finally:
            ahead.close()

    def test_no_cross_checkpoint_preparation_or_stranded_waiter(self):
        fifo = queue.Queue()
        prepared = []
        bad = _PendingRequest(obs={}, expected_checkpoint="stale")
        unused = _PendingRequest(obs={})
        q = FullBatchAhead(InputStages(lambda data: prepared.extend(data), lambda _: [1]),
                           fifo, 1, "new")
        q.put(bad)
        q.put(unused)
        self.assertEqual(q.run([_PendingRequest(obs={"a":1})], None), [1])
        with self.assertRaisesRegex(RuntimeError, "Stale request"):
            q.run(*q.take())
        q.close()
        self.assertTrue(unused.event.is_set() and unused.error)
        late = _PendingRequest(obs={})
        q.put(late)
        self.assertTrue(late.event.is_set() and late.error)
        self.assertEqual(prepared, [{"a":1}])

    def test_bad_future_is_consumed_once_then_service_recovers(self):
        def prep(rows):
            if rows[0]["n"] == 2:
                raise ValueError("malformed")
            return [rows[0]["n"]]
        q = FullBatchAhead(InputStages(prep, lambda data: data), queue.Queue(), 1, "f")
        q.put(_PendingRequest(obs={"n":2}))
        try:
            self.assertEqual(q.run([_PendingRequest(obs={"n":1})], None), [1])
            with self.assertRaisesRegex(ValueError, "malformed"):
                q.run(*q.take())
            self.assertEqual(q.run([_PendingRequest(obs={"n":3})], None), [3])
        finally:
            q.close()

    def test_full_batch_starts_before_reply_and_audits_match(self):
        start = threading.Event()
        overlap = threading.Event()
        def prepare(rows):
            data = [r["n"] for r in rows]
            if 1 in data and 2 in data:
                overlap.set()
            return data
        def execute(data):
            if data == [0]:
                start.set()
                if not overlap.wait(4):
                    raise RuntimeError("no overlap")
            return [[n, n**2] for n in data]
        def forbidden(_):
            raise RuntimeError("serial callback ran")
        with tempfile.TemporaryDirectory() as tmp:
            sock = Path(tmp)/"s"
            srv = MicroBatchPolicyServer(forbidden, socket_path=sock, adaptive_wait=True,
                                         initial_checkpoint="f", max_batch_size=2, record_timing=True,
                                         input_stages=InputStages(prepare, execute))
            srv.start()
            try:
                def work(n):
                    with MicroBatchPolicyClient(sock, timeout_s=7) as c:
                        return c.act(dict(n=n), audit_exchange=True, expected_checkpoint="f")
                with ThreadPoolExecutor(max_workers=3) as pool:
                    first = pool.submit(work, 0)
                    self.assertTrue(start.wait(3))
                    others = [pool.submit(work, i) for i in (1, 2)]
                    answers = [r.result(7) for r in [first, *others]]
                self.assertEqual([r["action"] for r in answers], [[0,0], [1,1], [2,4]])
                self.assertEqual([r["batch_size"] for r in answers], [1,2,2])
                with MicroBatchPolicyClient(sock) as c:
                    self.assertTrue(c.reload_checkpoint("f")["skipped"])
                    with self.assertRaisesRegex(RuntimeError, "fixed checkpoint"):
                        c.reload_checkpoint("other")
                stats = srv.stats()
                args = dict(input_stage="ahead", adapter="native", checkpoints=["f"], batch=2)
                self.assertEqual(stats["input_stages"]["reserved"], 1)
                self.assertGreater(stats["input_stages"]["overlap_s"], 0)
                check_batches(stats, 2)
                check_stages(args, stats)
                for field, value in (("reserved",0), ("calls",3), ("overlap_s",5.),
                                     ("timing", [[0,0,0,0,False]])):
                    other = copy.deepcopy(stats)
                    other["input_stages"][field] = value
                    with self.assertRaises(ValueError):
                        check_stages(args, other)
                with self.assertRaises(ValueError):
                    check_stages({**args, "input_stage":"serial"}, stats)
            finally:
                srv.stop()

    def test_configuration(self):
        def identity(v):
            return v
        for kw in [dict(initial_checkpoint=None), dict(canonical_batch=True),
                   dict(bucket_key_fn=identity), dict(sim_slots=1)]:
            with self.assertRaises(ValueError):
                MicroBatchPolicyServer(identity, socket_path="/tmp/no-listener", input_stages=InputStages(
                    identity,identity), **{"initial_checkpoint":"x", **kw})
        cmd = ["program", "--sock", "s", "--stats-out", "o", "--wait-ms", "1"]
        state, job = split_command(cmd + ["--input-stage", "ahead"])
        self.assertEqual(state, split_command(cmd)[0])
        self.assertEqual(job["input_stage"], "ahead")
        validate([dict(name="job",episodes=1,input_stage="ahead")])
        with self.assertRaises(ValueError):
            validate([dict(name="job",episodes=1,input_stage="force")])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
    def test_cpu_input_thread_cannot_consume_policy_noise(self):
        import torch
        from robosched.serving.sipb import PerItemRandnContext
        with ThreadPoolExecutor(max_workers=1) as pool, PerItemRandnContext([0, 1]) as c:
            pool.submit(torch.randn, (2,4,7)).result()
            self.assertEqual(c.used, 0)
            torch.randn((2,4,7))
            self.assertEqual(c.used, 1)
