"""Opt-in LIBERO execution tests. The two Kit integration checks skip on core-only installs."""

from __future__ import annotations

import os
import threading
import time
import unittest
from dataclasses import dataclass, replace
from importlib import metadata
from types import SimpleNamespace
from unittest.mock import patch

from roboscope_pipeline import CollectionQueue, ReturnWindow, summarize

from robosched.backends.roboscope import _libero_worker_spec


def installed(name, version):
    try:
        return metadata.version(name) == version
    except metadata.PackageNotFoundError:
        return False


def request(eid):
    return ({"payload": {"observation": {"episode_id": eid}}}, object())


class TestQueue(unittest.TestCase):
    def test_pairing_rejects_missing_records_and_counts_drift(self):
        from examples.benchmarks.tune_libero import compare

        ref = {"a": (True, 10), "b": (False, 11)}
        cur = {"b": (True, 11), "a": (True, 9)}
        self.assertEqual(
            compare(ref, cur), {"different_success": 1, "different_length": 1}
        )
        with self.assertRaises(ValueError):
            compare(ref, {"a": (True, 10)})

    def test_deadlines(self):
        self.assertRaises(ValueError, ReturnWindow, float("inf"), "adaptive")
        self.assertRaises(ValueError, ReturnWindow, -1.0, "adaptive")
        w = ReturnWindow(0.03, "adaptive")
        self.assertAlmostEqual(w.until(0.00, 0.01), 0.03)
        w.replied(["a", "b"], 1.0)
        self.assertAlmostEqual(w.arrived("a", 1.01), 0.01)
        self.assertAlmostEqual(w.until(1.01, 1.01), 1.011)
        w.ended("b")
        self.assertEqual(w.until(1.01, 1.01), 1.01)
        w.replied(["a"], 2.0)
        w.arrived("a", 2.5)
        w.replied(["a"], 3.0)
        self.assertLessEqual(w.until(3.0, 3.01), 3.03)
        self.assertAlmostEqual(ReturnWindow(0.1, "fixed").until(0.8, 0.88), 0.9)

    def test_no_loss_and_stop(self):
        q = CollectionQueue(8, ReturnWindow(5.0, "fixed"))
        a = request("a")
        q.put(a)
        received = []
        t = threading.Thread(target=lambda: received.append(q.get()), daemon=True)
        t.start()
        deadline = time.monotonic() + 1
        while not q.empty() and time.monotonic() < deadline:
            time.sleep(0.001)
        q.put(None)
        t.join(timeout=1)
        self.assertFalse(t.is_alive())
        self.assertEqual(received, [a])
        self.assertIsNone(q.get_nowait())

    def test_order_and_summary(self):
        q = CollectionQueue(2, ReturnWindow(1.0, "fixed"))
        a, b = request("a"), request("b")
        q.put(a)
        q.put(b)
        self.assertIs(q.get(), a)
        self.assertIs(q.get_nowait(), b)
        rows = [
            {
                "b": 1,
                "cap": 2,
                "policy_ms": 10.0,
                "gate_ms": 4,
                "gap_ms": None,
                "returns_ms": [],
            },
            {
                "b": 2,
                "cap": 2,
                "policy_ms": 15.0,
                "gate_ms": 2,
                "gap_ms": 5.0,
                "returns_ms": [1, 3],
            },
        ]
        summary = summarize(rows)
        self.assertAlmostEqual(summary["request_s"], 100)
        self.assertAlmostEqual(summary["policy_wall_fraction"], 25 / 30)
        self.assertAlmostEqual(summary["collection_fraction"], 2 / 30)
        self.assertEqual(summary["return_p95_ms"], 3)

    def test_libero_only_opt_in(self):
        @dataclass(frozen=True)
        class Spec:
            command: tuple

        s = Spec(("python", "-m", "roboscope_kit.runtime.benchmarks.libero.worker"))
        c = {
            "benchmark": "libero",
            "eval_mode": "fast",
            "step_observation_updates": False,
            "observation_stride": 8,
        }
        with patch.dict(os.environ, {"ROBOSCHED_LIBERO_CHUNK_CAMERA": "0"}):
            self.assertIs(_libero_worker_spec(s, SimpleNamespace(**c)), s)
        with patch.dict(os.environ, {"ROBOSCHED_LIBERO_CHUNK_CAMERA": "1"}):
            new = _libero_worker_spec(s, SimpleNamespace(**c))
            self.assertEqual(new.command, (*s.command, "--chunk-camera-rendering"))
            self.assertIs(_libero_worker_spec(new, SimpleNamespace(**c)), new)
            for option in ("--trace-dir", "--video-dir"):
                logged = replace(s, command=(*s.command, option, "out"))
                self.assertIs(_libero_worker_spec(logged, SimpleNamespace(**c)), logged)
            for key, val in (
                ("eval_mode", "strict"),
                ("benchmark", "other"),
                ("observation_stride", 1),
                ("step_observation_updates", True),
            ):
                self.assertIs(
                    _libero_worker_spec(s, SimpleNamespace(**{**c, key: val})), s
                )


@unittest.skipUnless(
    installed("roboscope-kit", "0.13.0"), "requires roboscope-kit==0.13.0"
)
class TestRealKit(unittest.TestCase):
    def test_native_protocol(self):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        from examples.benchmarks.bench_roboscope_pipeline import measure

        ctx = mp.get_context("spawn")
        with ctx.Manager() as manager, ProcessPoolExecutor(4, mp_context=ctx) as pool:
            for strict in (False, True):
                run = measure(
                    pool,
                    manager,
                    "groot_rtx4090",
                    0.01,
                    4,
                    4,
                    4,
                    1,
                    "adaptive",
                    20,
                    "msgpack",
                    strict=strict,
                )
                self.assertEqual(run["requests"], 16)
                self.assertGreaterEqual(run["mean_b"], 1)
                if strict:
                    self.assertEqual(run["mean_b"], 1)
                    self.assertEqual(run["collection_fraction"], 0)

    @unittest.skipUnless(
        installed("robosuite", "1.4.0"), "Kit camera gate checks robosuite==1.4.0"
    )
    def test_camera_sampling_and_early_stop(self):
        import numpy as np
        from roboscope_kit.runtime.benchmarks.libero.camera import CAMERA_OBSERVATIONS
        from roboscope_kit.runtime.benchmarks.libero.worker import (
            TaskRuntime,
            run_episode,
        )

        class Env:
            def __init__(self):
                self.t = self.renders = 0
                self.actions = []
                self.env = SimpleNamespace(
                    done=False,
                    _observables={
                        name: SimpleNamespace(_sensor=self.camera)
                        for name in CAMERA_OBSERVATIONS
                    },
                )

            def reset(self):
                self.t = 0

            def set_init_state(self, state):
                return {
                    name: np.zeros((1, 1, 3), np.uint8) for name in CAMERA_OBSERVATIONS
                }

            def camera(self, cache):
                self.renders += 1
                return np.full((1, 1, 3), self.t, dtype=np.uint8)

            def step(self, action):
                self.actions.append(tuple(action))
                self.t += 1
                obs = {
                    name: cam._sensor({}) for name, cam in self.env._observables.items()
                }
                return obs, 0, self.t == 33, {}

        class Policy:
            def __init__(self, horizon):
                self.h = horizon
                self.seen = []

            def reset(self, ctx):
                self.actions = np.empty((0, 7))

            def step(self, obs, instruction, step):
                if not self.actions.size:
                    seen = tuple(int(obs[key][0, 0, 0]) for key in CAMERA_OBSERVATIONS)
                    self.seen.append((step, seen))
                    self.actions = np.full((self.h, 7), seen[0] / 256.0)
                one, self.actions = self.actions[0], self.actions[1:]
                return one

            def end_episode(self):
                pass

        def execute(h, gate):
            env, policy = Env(), Policy(h)
            runtime = TaskRuntime(0, "test", np.array([0]), env)
            outcome = run_episode(
                runtime,
                policy,
                0,
                max_steps=40,
                settle_steps=10,
                save_frames=False,
                chunk_camera_rendering=gate,
            )
            return outcome[:2], policy.seen, env.actions, env.renders

        for h in (5, 8):
            reference, gated = execute(h, False), execute(h, True)
            self.assertEqual(reference[:3], gated[:3])
            self.assertEqual(gated[0], (True, 23))
            self.assertEqual(reference[3], 66)
            self.assertEqual(gated[3], 2 * (1 + 23 // h))
