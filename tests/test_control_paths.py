"""Optional adapter parity checks. Core tests do not require numerical libraries."""

from __future__ import annotations

import io
import json
import os
import unittest
from dataclasses import dataclass
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from robosched.backends.libero_session import worker_options
from robosched.backends.roboscope import _libero_worker_spec


def installed(package, v):
    try:
        return metadata.version(package) == v
    except metadata.PackageNotFoundError:
        return False


class TestWorkerSpec(unittest.TestCase):
    def test_only_fast_libero(self):
        @dataclass(frozen=True)
        class Spec:
            command: tuple

        raw = Spec(
            (
                "python",
                "-m",
                "roboscope_kit.runtime.benchmarks.libero.worker",
                "--worker-id",
                "1",
            )
        )
        spec = SimpleNamespace(
            benchmark="libero",
            eval_mode="fast",
            observation_stride=5,
            step_observation_updates=False,
        )
        with patch.dict(
            os.environ,
            {
                "ROBOSCHED_LIBERO_SESSION": "1",
                "ROBOSCHED_LIBERO_RGB": "1",
                "ROBOSCHED_LIBERO_CHUNK_CAMERA": "1",
            },
        ):
            cmd = _libero_worker_spec(raw, spec).command
            self.assertTrue(Path(cmd[1]).is_file())
            self.assertEqual(
                cmd[2:], ("both", "--worker-id", "1", "--chunk-camera-rendering")
            )
            spec.eval_mode = "strict"
            self.assertIs(_libero_worker_spec(raw, spec), raw)
            spec.eval_mode = "fast"
            spec.benchmark = "robotwin"
            self.assertIs(_libero_worker_spec(raw, spec), raw)

    @unittest.skipUnless(installed("roboscope-kit", "0.13.0"), "Kit 0.13.0 required")
    def test_full_rgb_and_session_lifecycle(self):
        import numpy as np
        from roboscope_kit.runtime.benchmarks.libero import worker

        contexts = []

        class Client:
            encoding = "msgpack"

            def __init__(self, path):
                contexts.append(self)
                self.closed = 0
                self.messages = []

            def close(self):
                self.closed += 1

            def reset(self, ctx):
                self.messages.append(ctx.episode_id)

            def act(self, obs):
                if obs.step == 4:
                    raise RuntimeError("lost response")
                self.messages.append(obs)
                return SimpleNamespace(actions=np.ones((2, 7), dtype="f"))

            def end_episode(self, eid):
                self.messages.append(eid)

        a = np.arange(12 * 7 * 3, dtype="u1").reshape(12, 7, 3)
        raw = {
            "agentview_image": a[::-1],
            "robot0_eye_in_hand_image": a[:, ::2],
            "robot0_eef_pos": [1.0, 2.0, 3.0],
            "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
            "robot0_gripper_qpos": [0.0, 1.0],
            "robot0_joint_pos": [2.0] * 7,
        }
        saved = a.copy()
        truth = worker.build_observation("a", 0, raw, "foo")
        old = worker.PolicyActionQueue
        with (
            patch.object(worker, "PolicyClient", Client),
            worker_options(worker, reuse=True, rgb=True),
        ):
            q = worker.PolicyActionQueue("unused")
            for letter in "ab":
                q.reset(SimpleNamespace(episode_id=letter))
                for i in range(3):
                    q.step(raw, "foo", i)
                q.end_episode()
                q.end_episode()
                sess = contexts[-1]
                self.assertEqual(len(sess.messages), 4)
                self.assertEqual(sess.closed, 1)
                for key, value in truth.features.items():
                    actual = sess.messages[1].features[key]
                    if isinstance(value, str):
                        self.assertEqual(value, actual)
                    else:
                        np.testing.assert_array_equal(value, actual)
                        self.assertTrue(actual.flags.c_contiguous)
            q.reset(SimpleNamespace(episode_id="c"))
            with self.assertRaisesRegex(RuntimeError, "lost response"):
                q.step(raw, "foo", 4)
            self.assertEqual(contexts[-1].closed, 1)
            self.assertEqual(len(contexts), 3)
        np.testing.assert_array_equal(saved, a)
        self.assertIs(worker.PolicyActionQueue, old)


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class TestIntervention(unittest.TestCase):
    def test_only_executed_actions_and_unstable_reference(self):
        import numpy as np
        from pi05_one_chunk import OneChunk, compare

        class Model:
            offset = 4

            def act(self, obs):
                return SimpleNamespace(actions=np.zeros((5, 7), dtype="f"))

            def act_batch(self, x):
                a = self.act(x[0])
                a.actions[self.offset, 1] = 1.0
                return [a] * len(x)

        with (
            TemporaryDirectory() as d,
            patch.dict(os.environ, {"PI05_STOCHASTIC_NOISE": "0"}),
        ):
            root = Path(d)

            def write(name, first=False):
                log = io.StringIO()
                policy = OneChunk(
                    Model(),
                    "intervene" if name == "intervene" else "reference",
                    5,
                    8,
                    log,
                )
                for t in (0, 5):
                    state = np.ones(16, dtype="f")
                    obs = SimpleNamespace(
                        episode_id="ep",
                        step=t,
                        features={
                            "images.primary": state,
                            "images.wrist": state,
                            "state.proprioception": state,
                            "language.instruction": "text",
                        },
                    )
                    got = policy.act_batch((obs,))[0].actions
                    self.assertEqual(got.sum(), int(name == "intervene" and t == 5))
                folder = root / name
                (folder / "probe").mkdir(parents=True, exist_ok=True)
                (folder / "probe" / "trace.jsonl").write_text(log.getvalue())
                (folder / "summary.json").write_text(
                    json.dumps(
                        {
                            "integrity": {"coverage_verified": True},
                            "pruned_items": 0,
                            "resumed_items": 0,
                            "speculative_launches": 0,
                            "total_episodes": 1,
                        }
                    )
                )
                (folder / "records.json").write_text(
                    json.dumps([{"record_id": "ep", "success": not first, "steps": 7}])
                )

            for n in ("reference", "repeat", "intervene"):
                write(n)
            result = compare(root)
            self.assertTrue(result["valid"])
            self.assertEqual(result["counts"]["executed_action_changed"], 0)
            write("intervene", True)
            self.assertFalse(compare(root)["valid"])
            Model.offset = 1
            for n in ("reference", "repeat", "intervene"):
                write(n, n == "intervene")
            result = compare(root)
            self.assertTrue(result["valid"])
            self.assertEqual(result["counts"]["executed_action_changed"], 1)
            self.assertEqual(result["counts"]["lost"], 1)
            write("repeat", True)
            self.assertFalse(compare(root)["valid"])
            (root / "repeat" / "probe" / "trace.jsonl").write_text("")
            with self.assertRaises(ValueError):
                compare(root)

    @unittest.skipUnless(installed("roboscope-kit", "0.13.0"), "Kit required")
    def test_diagnostic_over_real_kit(self):
        import socket
        import threading
        import time

        import numpy as np
        from pi05_one_chunk import OneChunk
        from roboscope_kit.runtime.benchmarks.libero import worker
        from roboscope_pipeline import make_server

        from examples.benchmarks.bench_roboscope_pipeline import (
            ActionChunk,
            BenchmarkName,
            EpisodeContext,
            PolicyClient,
            SessionContext,
            TimedPolicy,
            get_benchmark_spec,
        )

        class WidthPolicy(TimedPolicy):
            def act_batch(self, observations):
                return tuple(
                    ActionChunk(np.full((5, 7), len(observations) / 16, dtype="f"))
                    for _ in observations
                )

        with (
            TemporaryDirectory(dir="/tmp") as tmp,
            patch.dict(
                os.environ,
                {"PI05_STOCHASTIC_NOISE": "0", "ROBOSCOPE_POLICY_ENCODING": "msgpack"},
            ),
        ):
            path = Path(tmp) / "service.sock"
            log = io.StringIO()
            server = make_server(
                OneChunk(WidthPolicy([0] * 9, 5), "intervene", 5, 8, log), path, 8
            )
            thread = threading.Thread(target=server.serve, daemon=True)
            thread.start()
            # Avoid Kit 0.13 opening a second socket while the worker is binding.
            deadline = time.monotonic() + 5
            while True:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    if probe.connect_ex(str(path)) == 0:
                        break
                if time.monotonic() >= deadline:
                    self.fail("Kit server startup timed out")
                time.sleep(0.002)
            client = PolicyClient(path)
            client.wait_until_ready(timeout_s=5)
            spec = get_benchmark_spec(BenchmarkName("libero"), "libero_goal")
            client.load(SessionContext("test", "stub", spec, eval_mode="fast"))
            frame = np.zeros((256, 256, 3), np.uint8)
            raw = {
                "agentview_image": frame,
                "robot0_eye_in_hand_image": frame,
                "robot0_eef_pos": [0.0] * 3,
                "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
                "robot0_gripper_qpos": [0.0] * 2,
                "robot0_joint_pos": [0.0] * 7,
            }
            try:
                with worker_options(worker, reuse=True, rgb=True):
                    q = worker.PolicyActionQueue(path)
                    q.reset(EpisodeContext("task-0000-episode-0000", "0"))
                    for t in range(13):
                        action = q.step(raw, "test", t)
                        self.assertEqual(action[0], 0.5 if 5 <= t < 10 else 1 / 16)
                    q.end_episode()
            finally:
                client.unload()
                client.close()
                thread.join(timeout=5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(
                [json.loads(v)["t"] for v in log.getvalue().splitlines()], [0, 5, 10]
            )

    def test_stochastic_noise_rejected(self):
        from pi05_one_chunk import OneChunk

        with (
            patch.dict(os.environ, {"PI05_STOCHASTIC_NOISE": "1"}),
            self.assertRaises(ValueError),
        ):
            OneChunk(None, "reference", 0, 8, None)


@unittest.skipUnless(
    installed("gymnasium", "1.2.3") and find_spec("mujoco"),
    "needs Gymnasium and MuJoCo",
)
class TestControl(unittest.TestCase):
    def test_native_sparse_step_and_partial_reset(self):
        import numpy as np
        from mujoco_control import TASKS, ControlSlots, make_items

        if find_spec("mujoco.batch") is None:
            self.skipTest("needs mujoco.batch")
        for task in TASKS:
            a = ControlSlots(task, 3, "gym", 1, True)
            b = ControlSlots(task, 3, "batch", 2, True)
            try:
                for ids, start in (([2, 0], 3), ([1, 2], 11)):
                    items = make_items(task, len(ids), start)
                    np.testing.assert_array_equal(
                        a.reset_slots(ids, items), b.reset_slots(ids, items)
                    )
                    rng = np.random.default_rng(start)
                    for active in (ids, ids[:1], ids[::-1]):
                        acts = rng.uniform(
                            -1, 1, size=(len(active), a.base.model.nu)
                        ).astype("f")
                        x = a.step_slots(active, acts)
                        y = b.step_slots(active, acts)
                        np.testing.assert_array_equal(x.observations, y.observations)
                        np.testing.assert_array_equal(x.dones, y.dones)
                        for i in active:
                            n = a.age[i]
                            np.testing.assert_array_equal(
                                a.rewards[i, :n], b.rewards[i, :n]
                            )
            finally:
                a.close()
                b.close()
