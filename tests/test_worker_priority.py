import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from robosched.serving.microbatch import MicroBatchPolicyClient, MicroBatchPolicyServer

HERE = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    from bench import background_workers
    from compare import check_batch_cpu, check_threads
    from recipes import normalize, rank
    from sequence import validate


class TestPriority(unittest.TestCase):
    def test_never_raise_a_worker_priority(self):
        self.assertEqual(background_workers(0, 0), [])
        self.assertEqual(background_workers(4, 6), ["nice", "-n", "6"])
        for first, step in [(20, 0), (-21, 5), (0, -1), (15, 5), (0, 1.0), (0, True)]:
            with self.assertRaises(ValueError):
                background_workers(first, step)
        with self.assertRaises(ValueError):
            validate([dict(name="job", episodes=3, worker_nice=-2)])

    def test_recipe_includes_optional_worker_weight(self):
        rules = [dict(name="base", simulation="cached", workers=6, scheduler="split"),
                 dict(name="lighter", simulation="cached", workers=6, scheduler="split", worker_nice=6)]
        self.assertEqual(normalize(rules)[0]["worker_nice"], 0)
        row = dict(seconds=10, cpu_s=9, exact=True)
        block = dict(base=row, lighter=dict(row, seconds=8))
        self.assertEqual(rank(rules, [block, block])["recommended_flags"][-2:], ["--worker-nice", "6"])

    def test_check_simulator_and_batch_thread_separately(self):
        args = dict(worker_nice=4, base_nice=3)
        result = dict(metadata=dict(robosched_worker_cpu=dict(nice=7, cpu_ns=1)))
        check_threads(args, {}, [result])
        current = result["metadata"]["robosched_worker_cpu"]
        for v in [3, 6, 7.0, True, None]:
            current["nice"] = v
            with self.assertRaises(ValueError):
                check_threads(args, {}, [result])
        cpu = dict(nice=3, calls=1, cpu_ns=40_000, voluntary=2, involuntary=1)
        srv = dict(batches=1, batch_timing=[[2, 2, 2, 2.1, 1]], batch_cpu=cpu)
        check_batch_cpu(args, srv)
        for change in [dict(nice=7), dict(calls=2), dict(voluntary=-1), dict(cpu_ns=200_000_000)]:
            with self.assertRaises(ValueError):
                check_batch_cpu(args, dict(srv, batch_cpu=cpu | change))
        stale = copy.deepcopy(srv)
        del stale["batch_cpu"]
        with self.assertRaises(ValueError):
            check_batch_cpu(args, stale)

    @unittest.skipUnless(os.name == "posix", "Unix socket")
    def test_actual_service_thread_cpu(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s"
            def fn(batch):
                return [sum(range(r["n"])) for r in batch]

            server = MicroBatchPolicyServer(fn, socket_path=path, record_timing=True)
            server.start()
            try:
                with MicroBatchPolicyClient(path) as client:
                    for _ in range(3):
                        client.act({"n": 5000})
            finally:
                server.stop()
            stats = server.stats()
            cpu = stats["batch_cpu"]
            self.assertEqual(cpu["calls"], 3)
            self.assertGreater(cpu["cpu_ns"], 0)
            if sys.platform == "linux":
                check_batch_cpu(dict(worker_nice=0, base_nice=os.getpriority(os.PRIO_PROCESS, 0)), stats)

