"""Check the experimental RGB atlas protocol without a GL device."""

import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj

try:
    import numpy as np
except ImportError:
    np = None
else:
    MOD = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/libero_sipb/render_batch.py"))


@unittest.skipUnless(np is not None, "optional simulation dependency")
class RenderBatchTest(unittest.TestCase):
    def test_one_read_preserves_view_order_orientation_and_slot_ownership(self):
        size = MOD["SIZE"]
        a = MOD["Atlas"].__new__(MOD["Atlas"])
        a.fb, a.width = 11, size * 2
        a.pixels = np.empty((size * 4, a.width, 3), dtype=np.uint8)
        calls = []

        def read(x, y, width, height, fmt, kind, dst):
            calls.append(("read", width, height))
            for i in range(3):
                for j in range(2):
                    dst[i*size:(i+1)*size, j*size:(j+1)*size] = i*2+j
                    dst[i*size, j*size, :] = 200+i*2+j

        a.gl = Obj(GL_READ_FRAMEBUFFER=42, GL_FRAMEBUFFER=43, GL_RGB=1, GL_UNSIGNED_BYTE=2,
                   glBindFramebuffer=lambda *args: calls.append(args), glReadPixels=read)
        slots = np.zeros(3, dtype=MOD["frame_type"]({}))
        slots["seq"] = [1, 3, 5]
        a.read(10, slots)
        self.assertEqual(calls, [(42, 11), ("read", size*2, size*3), (43, 10)])
        np.testing.assert_array_equal(slots["ack"], slots["seq"])
        for i, slot in enumerate(slots):
            for j in range(2):
                self.assertEqual(slot["rgb"][j, 0, 0, 2], 200 + 2*i + j)
                self.assertTrue((slot["rgb"][j, 1:] == 2*i + j).all())

    def test_invalid_paths_replay_and_partial_batch_rejected(self):
        req = dict(seq=1, key="a"*64, slot="pose_abc_12de")
        with tempfile.TemporaryDirectory() as d:
            engine = MOD["RenderBatch"](Path(d), 2)
            engine.dtype = MOD["frame_type"]({})
            for bad in [dict(key="../x"), dict(slot="../outside"), dict(seq=True), dict(seq=-1)]:
                with self.assertRaises(ValueError):
                    engine([{**req, **bad}])
            with self.assertRaises(RuntimeError):
                engine([req, req])
            with self.assertRaises(RuntimeError):
                engine([req, {**req, "key": "b"*64}])
            path = Path(d) / req["slot"]
            path.touch()
            with self.assertRaises(ValueError):
                engine._slot(req)
            slot = np.memmap(path, dtype=engine.dtype, mode="w+", shape=(1,))[0]
            slot["seq"] = 1
            slot["ack"] = 0
            engine._slot(req)["ack"] = 1
            with self.assertRaises(ValueError):
                engine._slot(req)

    def test_camera_cache_is_invalidated_on_any_pose_change(self):
        cls = MOD["RemoteContext"]
        ctx = cls.__new__(cls)
        ctx.cameras, ctx.fields = [14, 16], {"pose": np.array([0.0])}
        ctx.slot = np.zeros(1, dtype=MOD["frame_type"](ctx.fields))[0]
        ctx.seq, ctx.key, ctx.path, ctx.available = 0, "0"*64, Path("pose_abcdefgh"), set()

        def request(req):
            ctx.slot["rgb"][:] = req["seq"]
            ctx.slot["ack"] = req["seq"]
            return {"action": req["seq"]}

        ctx.client = Obj(act=request)
        ctx.render(224, 224, 14)
        first = ctx.read_pixels(224, 224)
        ctx.render(224, 224, 16)
        ctx.read_pixels(224, 224)
        self.assertEqual(ctx.seq, 1)
        ctx.render(224, 224, 14)
        ctx.read_pixels(224, 224)
        ctx.fields["pose"][0] = 1.
        ctx.render(224, 224, 16)
        last = ctx.read_pixels(224, 224)
        self.assertTrue((first == 1).all())
        self.assertTrue((last == 3).all())
        with self.assertRaises(ValueError):
            ctx.read_pixels(224, 224)
        with self.assertRaises(ValueError):
            ctx.render(224, 224, 12)
