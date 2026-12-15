"""Audit regressions for observations that have identical human-readable summaries."""

import importlib.util
import unittest

from robosched.worker import TrajectoryDigest


def state(value):
    d = TrajectoryDigest("audit")
    d.record_input("prompt")
    d.record_action(0.5)
    d.record_state(value)
    return d.digests()["states"]


class TestDigestValues(unittest.TestCase):
    def test_unknown_or_missing_payload_permanently_invalidates_audit(self):
        for value in [object(), {"array": [object()]}, {object(): "key"}]:
            d = TrajectoryDigest("audit")
            d.record_input("ok")
            d.record_action(1.0)
            d.record_state(3)
            with self.assertRaises(TypeError):
                d.record_state(value)
            with self.assertRaises(ValueError):
                d.record_action(2)
            with self.assertRaises(ValueError):
                d.to_metadata()
        with self.assertRaises(ValueError):
            TrajectoryDigest("empty").record_state()

    def test_key_types_and_views(self):
        self.assertNotEqual(state({1: 1}), state({"1": 1}))
        self.assertEqual(state({"a": 1, 2: "b"}), state({2: "b", "a": 1}))
        self.assertEqual(state(memoryview(b"0123")[::2]), state(b"02"))
        self.assertNotEqual(state(memoryview(b"1234").cast("h")), state(b"1234"))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_object_arrays_are_not_stable_bytes(self):
        import numpy as np

        with self.assertRaises(TypeError):
            state(np.array([object()], dtype=object))
        self.assertNotEqual(state(np.float64(1)), state(np.float32(1)))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_dense_tensors(self):
        import torch

        for dtype in (torch.float32, torch.bfloat16, torch.int64, torch.bool):
            x = torch.zeros(4096, dtype=dtype)
            y = x.clone()
            y[2048] = 1
            self.assertNotEqual(state({"q": x}), state({"q": y}))
            self.assertNotEqual(state(x), state(x.reshape(2, -1)))
            self.assertNotEqual(state(x), state(x.to(torch.float64)))
            self.assertEqual(state(y.reshape(4, -1).T), state(y.reshape(4, -1).T.contiguous()))
            self.assertEqual(state(x[::2][:1]), state(x[:1]))
            self.assertEqual(state(x[0]), state(x[1]))
            self.assertEqual(state(x[:0]), state(y[:0]))
        self.assertEqual(state(torch.zeros(8)), state(torch.zeros(8, requires_grad=True)))
        z = torch.tensor([complex(1, 2)])
        self.assertEqual(state(z.conj()), state(z.conj().resolve_conj()))
        with self.assertRaises(TypeError):
            state(torch.zeros(3, device="meta"))
        with self.assertRaises(TypeError):
            state(torch.zeros(3).to_sparse())
