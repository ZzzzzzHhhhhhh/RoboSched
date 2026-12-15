"""Replay checks are independent of the policy server and require no LIBERO install."""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import math
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

EXAMPLES = Path(__file__).resolve().parents[1]/"examples/libero_sipb"
with patch.object(sys, "path", [str(EXAMPLES), *sys.path]):
    from compare import check_actions, decode_commands
    from replay import compare_rows, execute, observation


def command_record(step_count=3):
    buf = struct.pack("<7f", .1, .2, .3, .4, -.0, -.4, -1.) * step_count
    return buf, base64.b64encode(buf).decode(), hashlib.sha256(buf).hexdigest()


class RecordTest(unittest.TestCase):
    def test_shape_digest_nonfinite(self):
        raw, text, h = command_record()
        self.assertEqual(raw, decode_commands(text, 3, h))
        for x in (math.inf, -math.inf, math.nan):
            bad = struct.pack("<f", x) + raw[4:]
            with self.assertRaises(ValueError):
                decode_commands(base64.b64encode(bad).decode(), 3, hashlib.sha256(bad).hexdigest())
        for args in [(text, 4, h), (text[:-1]+"*", 3, h), (text, 3, "0"*64),
                     ("", 0, hashlib.sha256(b"").hexdigest()), (text, True, h)]:
            with self.assertRaises(ValueError):
                decode_commands(*args)

    def test_no_missing_or_hidden_recordings(self):
        _, text, h = command_record()
        args = dict(record_actions=True)
        proto = dict(action_record="float32-le-libero-v1")
        row = dict(records=[dict(steps=3, record_id="r")],
                   metadata=dict(robosched_commands_v1=text,
                                 robosched_trajectory_v1=dict(r=dict(actions=h))))
        check_actions(args, proto, [row])
        with self.assertRaises(ValueError):
            check_actions({}, {}, [row])
        with self.assertRaises(ValueError):
            check_actions(args, {}, [row])
        row["metadata"].pop("robosched_commands_v1")
        with self.assertRaises(ValueError):
            check_actions(args, proto, [row])
        check_actions({}, {}, [row])

    def test_strict_coverage_and_failing_fields(self):
        jobs = dict(one=dict(expected=dict(queries=1, steps=2, success=True, samples=13, states="correct")))
        record = dict(key="one", observed=jobs["one"]["expected"])
        self.assertEqual(compare_rows(jobs, [record])["matched"], 1)
        drift = dict(record, observed=dict(record["observed"], states="wrong", success=1))
        self.assertEqual(compare_rows(jobs, [drift])["differences"],
                         [dict(key="one", fields=["states", "success"])])
        for rows in [[], [record, record], [dict(key="bad")], [dict(record, observed={})]]:
            with self.assertRaises(ValueError):
                compare_rows(jobs, rows)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
    def test_socket_bytes_signed_zero_and_quaternion(self):
        import numpy as np
        from robosched.serving.microbatch import _request_digest

        a = np.arange(224*224*3, dtype=np.uint8).reshape(224, 224, 3)
        obs = dict(agentview_image=a, robot0_eye_in_hand_image=a[::-1],
                   robot0_eef_pos=np.array([.123, -.0, 1.2]), robot0_eef_quat=np.array([0., 0., 0., 1.]),
                   robot0_gripper_qpos=np.array([-.45, .45]), robot0_joint_pos=np.arange(7))
        stream, wire = hashlib.sha256(), hashlib.sha256()
        observation(stream, wire, obs, "抓取", "a", 8)
        st = np.asarray([.123, -.0, 1.2, 0., 0., 0., -.45, .45], np.float32)
        header = dict(state=st.tolist(), quat=[0., 0., 0., 1.], step=8, episode_key="a", prompt="抓取")
        target = _request_digest(header, dict(agentview=a[::-1, ::-1].copy(), wrist=a[:, ::-1].copy()))
        self.assertEqual(wire.hexdigest(), hashlib.sha256(bytes.fromhex(target)).hexdigest())

    def test_roll_to_terminal_and_hash_every_state(self):
        class Fixture:
            def __init__(self, change=0):
                self.env = SimpleNamespace(done=False)
                self.t = 0
                self.change = change

            def step(self, action):
                self.t += 1
                return {}, float(self.t == self.change), self.t == 19, {}

            def get_sim_state(self):
                return memoryview(bytes([self.t]))

        _, commands, h = command_record(9)
        job = dict(suite="libero_goal", task=0, episode=24, chunk=8, commands=commands,
                   expected=dict(steps=9, actions=h))
        with patch("replay.observation") as query:
            result = execute(Fixture(), "task", job, lambda: b"x")
            self.assertEqual([call.args[-1] for call in query.call_args_list], [0, 8])
            other = execute(Fixture(1), "task", job, lambda: b"x")
        self.assertEqual(result["steps"], 9)
        self.assertEqual(result["samples"], 20)
        self.assertTrue(result["success"])
        self.assertEqual(result["actions"], h)
        self.assertNotEqual(result["public"], other["public"])
        self.assertNotEqual(result["states"], other["states"])


if __name__ == "__main__":
    unittest.main()
