"""Policy service ranking and an independent replay of each online decision."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj

from robosched.serving.microbatch import MicroBatchPolicyClient, MicroBatchPolicyServer
from robosched.serving.remaining import RemainingQueue, audit_order


class TestOrder(unittest.TestCase):
    def test_median_ignores_live_and_future_episodes(self):
        q = RemainingQueue("remaining", 4)
        expected = {}

        def add(uid, n, k, group="A", cap=8):
            q.put(Obj(client=uid, progress=(group, n, cap, uid)))
            expected[uid] = group, cap, k

        add("first", 1, 1)
        self.assertEqual(q.get().client, "first")
        q.end("first")
        add("brief", 1, 2)
        add("long", 1, 1, "B")
        add("other", 1, 1, "B")
        self.assertEqual(q.get().client, "long")
        q.end("long")
        self.assertEqual(q.get().client, "other")
        q.end("other")
        self.assertEqual(q.get().client, "brief")
        add("brief", 2, 2)
        self.assertEqual(q.get().client, "brief")
        q.end("brief")
        data = q.stats()
        summary = audit_order(data, expected)
        self.assertEqual(summary, dict(episodes=4, decisions=5, contested=2, promoted=2,
                                      trained=1, absolute_error=22, under=1, peak=3))
        for field, idx, value in [("events", -1, 3), ("events", 7, -2), ("episodes", 3, ["other", "B", 8, 1, 1])]:
            bad = copy.deepcopy(data)
            bad[field][idx] = value
            with self.assertRaises(ValueError):
                audit_order(bad, expected)

    def test_drain_waits_for_final_first_request(self):
        q = RemainingQueue("drain", 3)
        expected = {}
        for i, n in enumerate((1, 2, 3)):
            name = str(i)
            q.put(Obj(client=i, progress=("A", 1, n, name)))
            expected[name] = "A", n, 1
            if i == 1:
                self.assertEqual(q.get().client, 0)
                q.end(0)
        for i in (2, 1):
            self.assertEqual(q.get().client, i)
            q.end(i)
        self.assertEqual(audit_order(q.stats(), expected)["promoted"], 1)

    def test_disconnection_and_bad_progress(self):
        q = RemainingQueue("remaining", 1)
        for v in [None, ("task", 0, 2, "a"), ("task", 2, 2, "a"), ("task", 1, True, "a")]:
            with self.assertRaises(ValueError):
                q.put(Obj(client=1, progress=v))
        q.put(Obj(client=1, progress=("A", 1, 4, "id")))
        self.assertEqual(q.get().client, 1)
        for v in [("A", 3, 4, "id"), ("B", 2, 4, "id"), ("A", 2, 5, "id")]:
            with self.assertRaises(ValueError):
                q.put(Obj(client=1, progress=v))
        q.end(1, disconnected=True)
        with self.assertRaises(ValueError):
            audit_order(q.stats(), {"id": ("A", 4, 1)})

    def test_ranked_rpc_excludes_control_metadata_from_adapter(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s"
            observed = []

            def act(items):
                observed.extend(items)
                return [1] * len(items)

            server = MicroBatchPolicyServer(act, socket_path=path, initial_checkpoint="p",
                                            batch_order="remaining", episode_count=1)
            server.start()
            try:
                with MicroBatchPolicyClient(path) as c:
                    for j in [1, 2]:
                        c.act({"x": j}, sim_turn=("A", j, 3, "episode"))
                    c.end_episode()
            finally:
                server.stop()
            self.assertEqual(observed, [{"x": 1}, {"x": 2}])
            stats = server.stats()["request_order"]
            self.assertEqual(audit_order(stats, {"episode": ("A", 3, 2)})["decisions"], 2)

    def test_unsupported_classes(self):
        for kwargs in [dict(batch_order="drain"), dict(batch_order="bad", episode_count=1),
                       dict(batch_order="remaining", episode_count=5, sim_slots=1),
                       dict(batch_order="remaining", episode_count=5, bucket_key_fn=str),
                       dict(batch_order="fifo", episode_count=1)]:
            with self.assertRaises(ValueError):
                MicroBatchPolicyServer(list, socket_path="s", initial_checkpoint="p", **kwargs)
