"""Check the storage and lifecycle contracts of the optional CPU input process."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    import cpu_input
    from compare import check_layout

try:
    import torch
    import numpy as np
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Requires torch and numpy")
class StorageTest(unittest.TestCase):
    def test_independent_buffers_preserve_every_byte(self):
        arena = bytearray(1024)
        obj = (dict(rgb=np.arange(30, dtype=np.uint8).reshape(2, 3, 5)[:, :, ::-1],
                    pixels=torch.tensor([0., -0., float("nan"), -1.]).bfloat16(),
                    ids=torch.arange(10).reshape(2, 5).T,
                    state=np.array([0., -0., 2.], dtype=np.float32)),
               [2**63+3, "测试", True, None])
        data, used = cpu_input.write(arena, obj)
        self.assertEqual(used, 30+8+80+12)
        a = cpu_input.read(arena, data)
        b = cpu_input.read(arena, data)
        arena[:] = bytes(len(arena))
        self.assertTrue(cpu_input.identical(obj, a))
        self.assertTrue(cpu_input.identical(obj, b))
        a[0]["state"][1] = 0.
        self.assertFalse(cpu_input.identical(a, b))
        a[0]["pixels"][1] = 0.
        self.assertFalse(cpu_input.identical(a[0]["pixels"], b[0]["pixels"]))

    def test_bad_descriptors(self):
        mem = bytearray(12)
        for desc in (["tensor", "int32", [4]], ["array", "float64", [0]],
                     ["array", "object", [1]], ["array", "uint8", [True]],
                     ["tensor", "uint8", [12]*30], ["tuple", []]):
            with self.assertRaises(ValueError):
                cpu_input.read(mem, json.dumps([desc, 12]).encode())
        for value in (torch.zeros(32), np.array([None], dtype=object), torch.tensor([.1], requires_grad=True),
                      np.empty((0, 2)), np.empty(1, dtype=np.complex64)):
            with self.assertRaises(ValueError):
                cpu_input.write(mem, value)

    def test_keyword_order_keeps_all_leaves(self):
        a = {"inputs": {"pixels": torch.arange(4), "state": torch.arange(2)}}
        b = {"inputs": dict(reversed(list(a["inputs"].items())))}
        self.assertFalse(cpu_input.identical(a, b))
        order = cpu_input.key_order(a)
        self.assertTrue(cpu_input.identical(a, cpu_input.reorder(order, b)))
        with self.assertRaises(ValueError):
            cpu_input.reorder(order, {"inputs": {"pixels": torch.arange(4)}})

    def test_reject_wrong_first_batch_and_no_audit(self):
        baseline = (dict(x=torch.arange(4)), {}, [1]*4, 3, 1.)
        bad = (dict(x=torch.tensor([0, 1, 2, 4])), *baseline[1:])
        policy = SimpleNamespace(policy=None, canonical_b=4, padded_slots=0, prep_ms_sum=0.,
                                 prepare_batch=lambda x: baseline)
        with patch.object(sys, "path", [str(HERE), *sys.path]), patch.object(cpu_input, "Producer") as helper:
            no = cpu_input.Preparation(policy, None, False)
            with self.assertRaises(ValueError):
                no.select("isolated")
            helper.assert_not_called()
            prep = cpu_input.Preparation(policy, None, True)
            prep.select("isolated")
            helper.return_value.prepare.return_value = bad, {}, 0.7, 3, 4
            with self.assertRaises(ValueError):
                prep.prepare(range(3))
            self.assertEqual((policy.padded_slots, prep.checked), (0, {}))
            helper.return_value.prepare.return_value = baseline, {}, 1., 3, 4
            prep.prepare(range(3))
            self.assertEqual((policy.padded_slots, sorted(prep.checked)), (1, [3]))
            prep.select("isolated")
            self.assertFalse(prep.checked)
            prep.close()
            helper.return_value.close.assert_called_once()


class ChildMetadataTest(unittest.TestCase):
    def test_coverage(self):
        cfg = dict(input_layout="isolated", adapter="native", audit_model_inputs=True, batch=8)
        srv = dict(requests=9, batches=2, batch_histogram={"1": 1, "8": 1})
        meta = dict(cpu_s=.4, elapsed_s=.2, widths=[1, 8], calls=2, sent=100, received=200)
        engine = dict(model_rows=9, model_hash_s=.1, packed_batches=2, packed_images=18, interleaved_views=18,
                      pixel_binary_sha256="a"*64, checked_pixel_shapes=2, direct_images=18, processor_child=meta)
        check_layout(cfg, engine, srv)
        for key, bad in [("widths", [1]), ("elapsed_s", float("inf")), ("calls", 1), ("sent", False)]:
            with self.assertRaises(ValueError):
                check_layout(cfg, dict(engine, processor_child=dict(meta, **{key: bad})), srv)
        with self.assertRaises(ValueError):
            check_layout(dict(cfg, input_layout="direct"), engine, srv)
