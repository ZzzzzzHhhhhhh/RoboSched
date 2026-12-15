import copy
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from robosched.serving.microbatch import MicroBatchPolicyServer
from robosched.serving.routing import Reservations, RoutedClient, next_lane, policy_devices

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
with patch.object(sys, "path", [str(EXAMPLES), *sys.path]):
    from compare import check_routing, check_runtime


class RoutingTest(unittest.TestCase):
    def test_policy_devices(self):
        self.assertEqual(policy_devices(None, 4, 2), [4, 4])
        self.assertEqual(policy_devices([4, 7], 4, None), [4, 7])
        self.assertEqual(policy_devices(None, 0, None), [0])
        for devices in ([], [2, 4], [4, 4], [4, -1], [4, True], [4]):
            with self.assertRaises(ValueError):
                policy_devices(devices, 4, 2)

    def test_pack_when_possible_and_use_the_faster_server_when_busy(self):
        def pick(queues, times):
            return next_lane(queues, times, [0, 0], {1, 0}, 2, 10., 1, .05)

        self.assertEqual(pick([[], []], [.1, .1]), 1)
        self.assertEqual(pick([[9.999], []], [.1, .1]), 0)
        self.assertEqual(pick([[9.999]*2, []], [.1, .1]), 1)
        self.assertEqual(pick([[9.999]*2, []], [.1, .4]), 0)
        self.assertEqual(pick([[9.96], []], [.1, .1]), 1)
        self.assertEqual(next_lane([[], []], [1., .1], [1., 10.], {0, 1}, 2, 10., 1, .05), 0)
        self.assertEqual(next_lane([[9.8], []], [1., .1], [1., 10.], {0, 1}, 2, 10., 1, .05), 1)

    def test_missing_and_duplicate_requests(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"routes"
            Reservations.create(path, 2, 3, 8)
            a, b = Reservations(path), Reservations(path)
            try:
                self.assertEqual(a.reserve(0, [1], .01), 1)
                with self.assertRaisesRegex(RuntimeError, "already holds"):
                    b.reserve(0, [0], .01)
                with self.assertRaisesRegex(RuntimeError, "Outstanding"):
                    b.summary()
                with self.assertRaisesRegex(RuntimeError, "Unmatched"):
                    b.release(0, 0, {})
                a.release(0, 1, None)
                with self.assertRaisesRegex(RuntimeError, "lost"):
                    b.summary()
            finally:
                a.close()
                b.close()

    def test_real_sockets_reconcile_every_reservation(self):
        with tempfile.TemporaryDirectory() as root, ExitStack() as stack:
            table = Path(root)/"routes"
            Reservations.create(table, 2, 8, 3)
            sockets = [Path(root)/"a", Path(root)/"b"]
            servers = []
            for sock in sockets:
                srv = MicroBatchPolicyServer(
                    lambda rows: [row["idx"] for row in rows], socket_path=sock,
                    max_batch_size=3, max_wait_ms=15, initial_checkpoint="p",
                )
                srv.start()
                stack.callback(srv.stop)
                servers.append(srv)
            barrier = Barrier(8, timeout=10)

            def exercise(worker):
                client = RoutedClient(table, sockets, worker, "p", .015, 5)
                routes = []
                try:
                    with self.assertRaises(ValueError):
                        client.reload_checkpoint("unknown")
                    for k in range(5):
                        barrier.wait()
                        i = worker * 5 + k
                        result = client.act({"idx": i}, expected_checkpoint="p", audit_exchange=True)
                        self.assertEqual(result["action"], i)
                        routes.append(result["replica"])
                finally:
                    client.close()
                return routes

            with ThreadPoolExecutor(max_workers=8) as pool:
                actual = sum(pool.map(exercise, range(8)), [])
            board = Reservations(table)
            stack.callback(board.close)
            entries = board.summary()
            for i, srv in enumerate(servers):
                self.assertEqual(entries[i]["requests"], actual.count(i))
                self.assertEqual(srv.stats()["requests"], actual.count(i))
                self.assertEqual(entries[i]["last_batch"], srv.stats()["batches"])
                self.assertGreater(entries[i]["requests"], 0)

    def test_readback_rejects_impossible_worker_paths(self):
        opts = dict(replicas=2, gpu=1, policy_devices=[1, 3], routing="finish",
                    workers=2, batch=4, length=160)
        engine = dict(calls=1, real_queries=1, padded_slots=3, canonical_b=4,
                      canonical_l=160, real_b_hist={"1": 1})
        stats = dict(batches=1, requests=1, batch_histogram={"1": 1}, active_clients=0)
        lanes = [dict(engine=engine, server=stats, device=x) for x in ("1", "3")]
        rec = dict(worker_id=0, metadata=dict(robosched_routes_v1=dict(requests=[1, 1], changes=1)),
                   records=[dict(metrics=dict(queries=2))])
        book = [dict(requests=1, last_batch=1, estimate_s=0.1)]*2
        check_routing(opts, [rec], lanes, book)
        for mode, changes, devices, ledger in [
                ("fixed", 1, [1, 3], None), ("finish", 0, [1, 3], book),
                ("finish", 1, [1, 2], book), ("finish", 1, [1, 3], [])]:
            bad = copy.deepcopy(rec)
            bad["metadata"]["robosched_routes_v1"]["changes"] = changes
            with self.assertRaises(ValueError):
                check_routing(dict(opts, routing=mode, policy_devices=devices), [bad], lanes, ledger)

    def test_detect_device_alias_and_rendering_version_drift(self):
        cfg = dict(args={}, protocol=dict(simulator_versions=dict(mujoco="3.2.3", numpy="2.0")))
        obs = dict(mujoco="3.2.3", numpy="2.0", GL_RENDERER="test", GL_VERSION="4", GL_VENDOR="Mesa")
        rows = [dict(metadata=dict(robosched_runtime=obs))]
        lanes = [dict(device=str(i), runtime=dict(python="3", uuid=str(i), devices=1)) for i in range(2)]
        check_runtime(cfg, rows, lanes)
        self.assertEqual(cfg["runtime"]["device_uuid"], ["0", "1"])
        lanes[0]["runtime"]["uuid"] = "1"
        with self.assertRaisesRegex(ValueError, "physical device"):
            check_runtime(cfg, rows, lanes)
        obs["mujoco"] = "3.3.2"
        with self.assertRaisesRegex(ValueError, "simulator installation"):
            check_runtime(cfg, rows, lanes)
