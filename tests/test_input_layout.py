"""Tensor audits ignore neighboring requests while detecting single-row drift."""
from __future__ import annotations

import sys
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from robosched.cli.pairs import validate_exchange

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
with patch.object(sys, "path", [str(EXAMPLES), *sys.path]):
    from compare import check_layout
    from input_layout import PixelTable, TensorReaders, image_order, model_inputs, arrange
    from sequence import validate
    from session import difference, split_command

try:
    import torch
    import numpy as np
except ImportError:
    torch = None


class LayoutCase(unittest.TestCase):
    def test_layout_validation_and_job_scope(self):
        jobs = [dict(name="job", episodes=2, input_layout="dense")]
        self.assertEqual(validate(jobs), jobs)
        with self.assertRaises(ValueError):
            validate([dict(jobs[0], input_layout="other")])
        base = ["python","native_server.py","--sock","s","--stats-out","o","--wait-ms","70","--audit-model-inputs"]
        a, _ = split_command(base)
        b, job = split_command([*base, "--input-layout","dense"])
        self.assertEqual(a,b)
        self.assertEqual(job["input_layout"],"dense")
        self.assertIn("--audit-model-inputs",a)
        c, extra = split_command([*base, "--tensor-readers", "4"])
        self.assertEqual((a, extra["tensor_readers"]), (c, 4))
        for n in (0, 33, True, "2"):
            with self.assertRaises(ValueError):
                validate([dict(jobs[0], tensor_readers=n)])
            with self.assertRaises(ValueError):
                TensorReaders().select(n)

    def test_hashed_and_packed_are_independent(self):
        engine = dict(model_rows=9,model_hash_s=.1,packed_batches=2,packed_images=18,interleaved_views=18)
        srv = dict(requests=9,batches=2)
        cfg = dict(adapter="native",input_layout="dense",audit_model_inputs=True)
        check_layout(cfg,engine,srv)
        check_layout(dict(cfg, tensor_readers=3), dict(engine, model_readers=3), srv)
        for n in (0, 1, 2, 5, True):
            with self.assertRaises(ValueError):
                check_layout(dict(cfg, tensor_readers=3), dict(engine, model_readers=n), srv)
        check_layout(cfg,dict(engine,interleaved_views=0),srv)
        for k in engine:
            with self.assertRaises(ValueError):
                check_layout(cfg,dict(engine, **{k:-1}),srv)
        for opt in [dict(input_layout="original"),dict(audit_model_inputs=False),dict(adapter="pi05")]:
            with self.assertRaises(ValueError):
                check_layout(dict(cfg,**opt),engine,srv)
        old = dict(engine, calls=2,real_queries=9,real_b_hist={"1":1,"8":1},padded_slots=7,canonical_b=8)
        new = dict(old,calls=3,real_queries=10,real_b_hist={"1":2,"8":1},model_rows=10,
                   model_hash_s=.11,padded_slots=14)
        delta = difference(new,old)
        self.assertEqual(delta["model_rows"],1)
        self.assertEqual(delta["packed_batches"],0)
        self.assertEqual(delta["packed_images"],0)
        check_layout(dict(cfg,input_layout="original"),delta,dict(requests=1,batches=1))

    def test_exchange_rejects_missing_or_partial_proofs(self):
        proof = dict(requests=3, inputs="1"*64, chunks="3"*64, model_inputs="2"*64)
        row = dict(metrics=dict(queries=3))
        validate_exchange(proof, row, "abc")
        for item in [dict(proof,requests=2),dict(proof,model_inputs=None),dict(proof,other="a"),
                     dict(proof,model_inputs="abcd")]:
            with self.assertRaises(ValueError):
                validate_exchange(item, row, "abc")

    def test_direct_counts_match_request_histogram_per_job(self):
        job = dict(name="warm", input_layout="direct", episodes=1)
        self.assertEqual(validate([job]), [job])
        cfg = dict(adapter="native", input_layout="direct", audit_model_inputs=True)
        engine = dict(real_queries=5, model_rows=5, model_hash_s=.1, packed_batches=2, packed_images=10,
                      direct_images=10, pixel_binary_sha256="a"*64, checked_pixel_shapes=2)
        srv = dict(requests=5, batches=2, batch_histogram={"2":1, "3":1})
        check_layout(cfg, engine, srv)
        for key, bad in [("direct_images", 5), ("pixel_binary_sha256", ""), ("checked_pixel_shapes", 1)]:
            with self.assertRaises(ValueError):
                check_layout(cfg, dict(engine, **{key: bad}), srv)
        with self.assertRaises(ValueError):
            check_layout(dict(cfg, input_layout="dense"), engine, srv)


@unittest.skipIf(torch is None,"Optional tensor runtime")
class TensorCases(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc"), "Optional C compiler")
    def test_table_matches_every_byte_and_strided_tiles(self):
        table = PixelTable()

        def normalize(data):
            means = torch.tensor([.3, .1, .7]).view(1, 3, 1, 1)
            return (data.float() / 255 - means) / .125

        for p, m, t in [(1,1,1), (2,3,2), (16,2,2), (8,2,4)]:
            h, w = 2*p*m, 3*p*m
            source = torch.arange(2*3*h*w).to(torch.uint8).reshape(2,3,w,h).transpose(-1,-2)
            out, grid = table.apply(source, p, m, t, normalize)
            ref, shape = arrange(normalize(source), p, m, t)
            self.assertEqual(shape, grid)
            self.assertEqual(out.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(out.view(torch.int16), ref.bfloat16().view(torch.int16)))
        self.assertEqual(len(table.checked), 4)
        with self.assertRaises(ValueError):
            table.apply(source, 0, 1, 1, normalize)
        with self.assertRaises(ValueError):
            table.apply(source.float(), 1, 1, 1, normalize)
        with self.assertRaisesRegex(ValueError, "changed the model input"):
            table.apply(source, 1, 1, 1, lambda data: data.float()+data.shape[0])
        self.assertNotEqual(table.fn(None, 12, None, 1536, None, 24, 1, 2, 2, 1, 1, 1), 0)

    def test_pixel_order_for_known_values_and_strides(self):
        for p,m,t in [(1,1,1),(2,2,2),(1,3,2),(2,3,3)]:
            h,w = 2*p*m, 3*p*m
            values = torch.arange(2*3*h*w,dtype=torch.float32).reshape(2,3,w,h).transpose(-1,-2)
            flat,grid = arrange(values,p,m,t)
            expected = torch.stack([
                values[i,:,u:u+p,v:v+p].repeat_interleave(t,0).reshape(-1)
                for i in range(2)
                for r in range(0,h,m*p) for c in range(0,w,m*p)
                for u in range(r,r+m*p,p) for v in range(c,c+m*p,p)
            ])
            self.assertTrue(torch.equal(flat,expected))
            self.assertEqual(grid,(1,h//p,w//p))
            source = values.numpy().astype(np.uint8)
            dense = image_order(source)
            self.assertTrue(np.array_equal(source,dense))
            self.assertTrue(dense[0].transpose(1,2,0).flags.c_contiguous)
        with self.assertRaises(ValueError):
            arrange(values,13,2,2)
        with self.assertRaises(ValueError):
            image_order(source[0])

    def test_neighbor_independence_and_row_sensitivity(self):
        def rows(indices):
            t = torch.tensor(indices)
            return ({"inputs":{"video":t.repeat_interleave(3).view(-1,1).to(torch.bfloat16),
                                "ids":t[:,None]}},
                    {"xyz": np.array(indices[:2],dtype=np.float32)},indices,2)
        first = rows([2,3,2,2])
        second = rows([3,2,1,4])
        ref = model_inputs(first,4)
        self.assertEqual(ref[::-1],model_inputs(second,4))
        first[0]["inputs"]["video"][3] += 1
        result = model_inputs(first,4)
        self.assertEqual(result[0],ref[0])
        self.assertNotEqual(result[1],ref[1])
        for x in [[],torch.zeros(5),torch.zeros(4,0),torch.tensor(1)]:
            with self.assertRaises(ValueError):
                model_inputs(({"x":x},first[1],first[2],2),4)
        with self.assertRaises(ValueError):
            model_inputs(first,8)

    def test_concurrent_readers_and_restoring_serial_mode(self):
        pool = TensorReaders()
        self.addCleanup(pool.close)
        seed = list(range(8))
        clips = torch.arange(16*1241).reshape(16, 1241).to(torch.bfloat16)[:, ::2]
        for n in (4, 3, 1, 2, 1):
            pool.select(n)
            self.assertEqual(pool.executor is None, n == 1)
            for count in range(1, 9):
                state = np.arange(count*8, dtype=np.float32).reshape(count,8)[:, ::-1]
                val = ({"frames": clips, "nested": {"lang": torch.arange(8)}}, {"x": state}, seed, count)
                self.assertEqual(model_inputs(val, 8), model_inputs(val, 8, executor=pool.executor))
            bad = ({"x": clips[:, :0]}, {"x": state}, seed, count)
            with self.assertRaises(ValueError):
                model_inputs(bad, 8, executor=pool.executor)


if __name__ == "__main__":
    unittest.main()
