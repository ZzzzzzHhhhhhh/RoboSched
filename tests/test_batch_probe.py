"""Tests for the optional same-observation batch probe."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

from roboscope_batch_probe import Capture, audit, read_samples


@unittest.skipUnless(find_spec("numpy"), "probe requires numpy")
class TestBatchProbe(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.np = np
        self.x = tuple(np.array([float(i)], np.float32) for i in range(5))
        self.one = lambda x: x

    def test_ragged_and_order(self):
        s = audit(self.x, self.one, lambda b: b, [1, 2, 4])
        self.assertEqual(s["status"], "no_difference_observed")
        self.assertEqual(s["widths"][2]["exposures"], 8)
        s = audit(
            self.x, self.one, lambda b: tuple(x + i for i, x in enumerate(b)), [2]
        )
        self.assertEqual(s["status"], "difference_found")
        self.assertGreater(s["widths"][0]["reverse"]["different"], 0)

    def test_repeat_confounded(self):
        state = iter(range(50))
        r = audit(self.x, lambda x: x + next(state), lambda b: b, [2])
        self.assertEqual(r["status"], "unstable_repeats")

    def test_wrong_outputs(self):
        with self.assertRaises(ValueError):
            audit(self.x, self.one, lambda b: b[1:], [2])
        with self.assertRaises(ValueError):
            audit(self.x, self.one, lambda b: b, [9])
        with self.assertRaises(ValueError):
            audit(self.x, self.one, lambda b: [x * self.np.nan for x in b], [2])
        with self.assertRaises(ValueError):
            audit(self.x, self.one, lambda b: [x.astype("float64") for x in b], [2])

    def test_signed_zero(self):
        z = self.x[:1]
        r = audit(z, self.one, lambda b: [-b[0]], [1])
        self.assertEqual(r["status"], "difference_found")
        self.assertEqual(r["widths"][0]["vs_single"]["max_abs"], 0.0)

    @unittest.skipUnless(find_spec("roboscope_kit"), "requires Kit")
    def test_real_observation_capture(self):
        from roboscope_kit import ActionChunk, Observation
        from roboscope_pipeline import CollectionQueue, MeasuredPolicy, ReturnWindow

        np = self.np
        with tempfile.TemporaryDirectory() as d:
            cap = Capture(Path(d), 2)

            def sample(i):
                return Observation(
                    str(i),
                    i,
                    {
                        "images.primary": np.full((5, 5, 3), i, np.uint8),
                        "images.wrist": np.ones((5, 5, 3), np.uint8),
                        "state.proprioception": np.zeros(16, np.float32),
                        "language.instruction": "take cup",
                    },
                )

            a = ActionChunk(np.zeros((1, 7), np.float32))
            p = MeasuredPolicy(
                SimpleNamespace(
                    act=lambda x: a, act_batch=lambda xs: tuple(a for _ in xs)
                ),
                CollectionQueue(3, ReturnWindow(0.0, "fixed")),
                None,
                cap,
            )
            self.assertIs(p.act(sample(3)), a)
            self.assertEqual(len(p.act_batch((sample(3), sample(4), sample(5)))), 3)
            obs = read_samples(cap.path)
            self.assertEqual(
                [(x.episode_id, x.step) for x in obs], [("3", 3), ("4", 4)]
            )
            self.assertEqual(obs[1].features["language.instruction"], "take cup")
            np.testing.assert_array_equal(
                obs[0].features["images.primary"], sample(3).features["images.primary"]
            )
