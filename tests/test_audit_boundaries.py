"""Negative controls for physical-state and full-table audit coverage."""
from __future__ import annotations

import importlib.util
import math
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj

from robosched.worker import TrajectoryDigest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TWIN = runpy.run_path(str(EXAMPLES / "robotwin_sapien_worker.py"))
AUDIT = runpy.run_path(str(EXAMPLES / "libero_sipb/compare.py"))


class RobotwinTest(unittest.TestCase):
    def snapshot(self, physics, poses):
        d = TrajectoryDigest("sample")
        d.record_input("obs")
        d.record_action(0.0)
        sc = Obj(physx_system=Obj(pack=lambda: physics), pack_poses=lambda: poses)
        TWIN["_record_physics"](d, Obj(scene=sc), 1, False)
        return d.digests()

    def test_velocity_or_pose_alone_changes_digest(self):
        initial = self.snapshot(b"rest", b"pose")
        self.assertEqual(initial, self.snapshot(b"rest", b"pose"))
        for state in [self.snapshot(b"motion", b"pose"), self.snapshot(b"rest", b"other")]:
            self.assertEqual([k for k in state if state[k] != initial[k]], ["states"])

    def test_no_fallback_to_step_and_success(self):
        for invalid in [None, b"", 0, "untyped"]:
            with self.assertRaises(ValueError):
                self.snapshot(invalid, b"poses")
            with self.assertRaises(ValueError):
                self.snapshot(b"x", invalid)
        with self.assertRaises(RuntimeError):
            TWIN["_record_physics"](None, Obj(scene=Obj()), 0, False)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_bad_chunk_cannot_spin_or_fabricate_joints(self):
        convert = TWIN["_action_chunk"]
        self.assertEqual(convert([1, 2], 2).shape, (1, 2))
        self.assertEqual(convert([[1], [2]], 1).shape, (2, 1))
        for action in [[], [[]], [[1]], [0, math.nan], [[1, 2, 3]], [[[]]]]:
            with self.assertRaises(ValueError):
                convert(action, 2)


class ProductTest(unittest.TestCase):
    def test_suite_can_be_derived_only_from_the_same_canonical_lease(self):
        key = "ck::libero_10/task-0001-ep-0001"
        spec = dict(item_id=key, checkpoint_id="ck", suite_id="libero_10",
                    group_id="libero_10/task-0001")
        legacy = {k: v for k, v in spec.items() if k != "suite_id"}
        check = AUDIT["check_identity"]
        def verify(*rows):
            return check(dict(items=[spec]), [dict(item_id=key, result=r) for r in rows])
        self.assertEqual(verify(legacy), verify(spec))
        for invalid in [(), (spec, legacy), (dict(legacy, suite_id="libero_goal"),),
                        (dict(legacy, item_id="other"),), (dict(legacy, group_id="task-0001"),)]:
            with self.assertRaises(ValueError):
                verify(*invalid)

    def test_shifted_repeated_or_missing_initial_state(self):
        data = dict(checkpoints=["a"], checkpoint_paths={"a": "/model"}, suite="s",
                    items=[dict(group_id="task-0000", checkpoint_id="a", expected_results=1,
                                payload=dict(task="task-0000", episode=i, seed=i), env_seed=i)
                           for i in (10, 11)], total_records=2)
        args = dict(episode_start=10, episodes=2, checkpoints=["/model"], tasks="0-0", seed=0)
        proto = dict(episode_start=10, suite="s", seed=0)
        check = AUDIT["check_items"]
        check(data, args, proto)
        for invalid in [dict(data, items=data["items"][:1]), dict(data, items=data["items"][:1]*2)]:
            with self.assertRaises(ValueError):
                check(invalid, args, proto)
        with self.assertRaises(ValueError):
            check(data, dict(args, episode_start=11), dict(proto, episode_start=11))
        data["items"][1]["env_seed"] = 0
        with self.assertRaises(ValueError):
            check(data, args, proto)

    def test_server_cannot_report_impossible_service_intervals(self):
        a, b = [1, 2, 3, 4, 1], [2, 4, 5, 6, 3]
        stats = dict(batch_timing=[a, b], batches=2, requests=4, batch_histogram={"1": 1, "3": 1})
        check = AUDIT["check_batches"]
        check(stats, 4)
        for trace in [[a], [a, a], [b, a], [a, [2, 3, 5, 6, 3]],
                      [a, [2, 4, 5, math.inf, 3]], [a, [2, 4, 6, 5, 3]]]:
            with self.assertRaises(ValueError):
                check(dict(stats, batch_timing=trace), 4)
        with self.assertRaises(ValueError):
            check(stats, 2)
