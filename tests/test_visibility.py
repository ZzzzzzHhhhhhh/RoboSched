"""Check the direct and mirror paths separately, including edge geometry."""
import importlib.util
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
class VisibleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
        cls.vis = runpy.run_path(str(root / "visibility.py"))
        cls.audit = runpy.run_path(str(root / "sim_fast.py"))["StateAudit"]

    def test_behind_camera_in_mirror_and_on_boundary(self):
        import numpy as np

        cam = Obj(pos=np.array([0., 0., 1.]), up=np.array([0., 1., 0.]),
                  forward=np.array([0., 0., -1.]), frustum_top=1., frustum_near=1.,
                  frustum_bottom=-1., frustum_width=0., frustum_center=0., orthographic=False)
        viewport = Obj(width=224, height=224)
        direct = self.vis["camera_planes"](viewport, cam, cam)
        mirror = Obj(mat=np.eye(3), pos=np.array([0., 0., -0.05]), dataid=-1,
                     size=np.array([0.5, 0.5, 0.05]))
        reflected = self.vis["mirror_planes"](*direct, mirror, True)
        centers = np.array([[0.9, 0., 0.9], [0., 0., 2.], [1.2, 0., 0.9], [1.01, 0., 0.]])
        axes = np.tile(np.eye(3) * 0.005, (4, 1, 1))
        out = self.vis["outside"]
        self.assertEqual(out(centers, axes, *direct).tolist(), [True, True, True, False])
        self.assertEqual(out(centers, axes, *reflected).tolist(), [False, False, True, True])
        masks = self.vis["rejection_masks"]
        self.assertEqual(masks(centers, axes, [direct, reflected]).tolist(), [1, 1, 3, 2])
        self.assertEqual(masks(centers, axes, [direct]).tolist(), [3, 3, 3, 0])
        self.assertEqual(masks(centers, axes, [direct, reflected, direct]).tolist(), [1, 1, 3, 0])
        cam.orthographic = True
        self.assertIsNone(self.vis["camera_planes"](viewport, cam, cam))

    def test_obb_support_keeps_all_visible_corners(self):
        import numpy as np
        from itertools import product

        rng = np.random.default_rng(412)
        centers = rng.standard_normal((1024, 3))
        axes = rng.standard_normal((1024, 3, 3))
        eye = rng.standard_normal(3)
        planes = rng.standard_normal((5, 3))
        skip = self.vis["outside"](centers, axes, eye, planes)
        corners = np.asarray(list(product((-1, 1), repeat=3)))
        coords = centers[:, None] + np.einsum("nij,kj->nki", axes, corners)
        self.assertTrue(skip.any())
        for visible in np.all((coords - eye) @ planes.T >= 0, axis=2).T:
            self.assertFalse(np.any(skip & visible))

    def test_native_failure_restores_display_lists(self):
        cls = self.vis["VisibleMeshes"]
        v = cls.__new__(cls)
        g = Obj(dataid=8)

        def draw(*args):
            self.assertEqual(g.dataid, -1)
            raise RuntimeError("failed")

        v.hidden = lambda *args: [(g, 8)]
        v.mj = Obj(mjr_render=draw)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            v.draw(None, None, None)
        self.assertEqual(g.dataid, 8)

    def test_use_separate_passes_only_when_the_masks_differ(self):
        import numpy as np

        cls = self.vis["VisibleMeshes"]
        v = cls.__new__(cls)
        g = Obj(dataid=5)
        masks = np.array([1], dtype=np.uint8)
        calls = []
        v.mj = Obj(mjr_render=lambda *_: calls.append(g.dataid))
        v.classify = lambda *_: ([g], [1], masks, np.array([800]))
        v.pass_renderer = lambda x, y, z, bits: calls.append(bits.tolist())
        v.pass_views = v.extra_skips = 0
        for mode in (1, 2, 3, 0):
            masks[0] = mode
            v.draw(None, Obj(ngeom=3), None)
        self.assertEqual(calls, [[0, 1, 0], [0, 2, 0], -1, 5])
        self.assertEqual((v.pass_views, v.extra_skips, g.dataid), (2, 1600, 5))

    def test_reject_changed_binary_or_unaccounted_culling(self):
        root = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
        with patch.object(sys, "path", [str(root), *sys.path]):
            from compare import check_mesh_passes
            from sequence import validate
        args = dict(pass_library="/opt/draw.so", pass_sha256="a"*64, mesh_passes="separate",
                    cull_meshes=True, renderer="osmesa")
        m = dict(bounded_views=2, split_views=1, pass_skipped_faces=70, bounded_faces=100, skipped_faces=30)
        row = dict(metadata={"robosched_pass_sha256": "a"*64}, records=[dict(metrics=m)])
        check_mesh_passes(args, [row])
        for changed in (dict(pass_sha256="b"*64), dict(renderer="egl"), dict(mesh_passes="combined")):
            with self.assertRaises(ValueError):
                check_mesh_passes({**args, **changed}, [row])
        m["pass_skipped_faces"] += 1
        with self.assertRaises(ValueError):
            check_mesh_passes(args, [row])
        with self.assertRaises(ValueError):
            validate([dict(name="case", episodes=1, pass_library="/tmp/plugin")])

    def test_zero_threads_is_distinct_from_false_or_missing(self):
        root = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
        with patch.object(sys, "path", [str(root), *sys.path]):
            from compare import check_threads
            from sequence import validate
        base = dict(name="case", episodes=1)
        validate([{**base, "lp_threads": 0}])
        for bad in (False, 0., -1, "0"):
            with self.assertRaises(ValueError):
                validate([{**base, "lp_threads": bad}])
        cfg = dict(lp_threads=0)
        old = dict(metadata={})
        zero = dict(metadata=dict(robosched_lp_threads=0))
        check_threads(cfg, {}, [old])
        check_threads(cfg, dict(return_clock="v1"), [zero])
        for row in (old, dict(metadata=dict(robosched_lp_threads=False)),
                    dict(metadata=dict(robosched_lp_threads=1))):
            with self.assertRaises(ValueError):
                check_threads(cfg, dict(return_clock="v1"), [row])
            with self.assertRaises(ValueError):
                check_threads(cfg, {}, [zero, row])

    def test_sampled_submission_keeps_distinct_coverage_counts(self):
        import numpy as np

        v = self.vis["VisibleMeshes"].__new__(self.vis["VisibleMeshes"])
        v.table = object()
        v.pass_renderer = lambda *args: (128, 32)
        v.classify = lambda *_: ([Obj(dataid=2)], [0], np.array([0], dtype=np.uint8), np.array([128]))
        v.sample_views = v.tested = v.submitted = v.pass_views = v.extra_skips = 0
        v.views, v.faces, v.skipped = 1, 128, 0
        v.draw(None, Obj(ngeom=1), None)
        counts = v.take_stats()
        self.assertEqual((counts["sample_views"], counts["split_views"]), (1, 0))
        self.assertEqual((counts["tested_faces"], counts["submitted_faces"]), (128, 32))
        self.assertTrue(all(x == 0 for x in v.take_stats().values()))
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] /
                                             "examples/libero_sipb"), *sys.path]):
            from compare import check_mesh_passes
        args = dict(pass_library="/draw.so", pass_sha256="d"*64, mesh_passes="sampled",
                    cull_meshes=True, renderer="osmesa")
        row = dict(metadata={"robosched_pass_sha256": "d"*64}, records=[dict(metrics=counts)])
        check_mesh_passes(args, [row])
        with self.assertRaises(ValueError):
            check_mesh_passes({**args, "mesh_passes": "separate"}, [row])
        counts["submitted_faces"] = 129
        with self.assertRaises(ValueError):
            check_mesh_passes(args, [row])

    def test_old_adapter_cannot_filter_clipped_meshes(self):
        import hashlib
        import os
        from unittest.mock import Mock

        implementation = Path(__file__).resolve().parents[1] / "examples/libero_sipb/mesa_pass.py"
        adapter = runpy.run_path(str(implementation))["MesaPass"]
        old = Obj(rs_pass_version=Mock(return_value=323), rs_draw=Mock(), rs_draw_sampled=Mock())
        mj = Obj(__version__="3.2.3", mj_version=lambda: 323)
        sha = hashlib.sha256(implementation.read_bytes()).hexdigest()
        with patch("ctypes.CDLL", return_value=old), patch.object(sys, "platform", "linux"), \
                patch.dict(os.environ, MUJOCO_GL="osmesa"):
            adapter(implementation, sha, mj)
            with self.assertRaisesRegex(RuntimeError, "clip guard"):
                adapter(implementation, sha, mj, sampled=True)
            old.rs_draw_interior = Mock()
            renderer = adapter(implementation, sha, mj, sampled=True)
            self.assertIs(renderer.sample, old.rs_draw_interior)

    def test_native_indexer_protects_mesh_shapes_and_ranges(self):
        import numpy as np

        mesh = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  "examples/libero_sipb/mesa_pass.py"))["MeshTable"]
        index = Obj()
        model = Obj(nmesh=1, mesh_faceadr=[0], mesh_facenum=[128], mesh_vertadr=[0],
                    mesh_vertnum=[3], mesh_vert=np.ones((3,3), dtype=np.float32),
                    mesh_face=np.zeros((127,3), dtype=np.int32))
        with self.assertRaisesRegex(ValueError, "mesh attributes"):
            mesh(model, Obj(rs_index=index))
        model.mesh_faceadr[0] = -1
        with self.assertRaisesRegex(ValueError, "face range"):
            mesh(model, Obj(rs_index=index))

    def test_solver_state_change_cannot_hide_behind_identical_pose(self):
        import numpy as np

        sim = Obj(model=Obj(_model=None), data=Obj(_data=None))
        env = Obj(env=Obj(sim=sim), get_sim_state=lambda: np.zeros(3))

        def state(warm):
            mj = Obj(mjtState=Obj(mjSTATE_INTEGRATION=7),
                     mj_stateSize=lambda *a: 5,
                     mj_getState=lambda m, d, data, spec: data.fill(warm))
            with patch.dict(sys.modules, mujoco=mj):
                audit = self.audit(env)
                audit.record(1, True)
                self.assertEqual(audit.count, 2)
                return audit.public.hexdigest(), audit.full.hexdigest()

        a, b = state(0), state(1e-14)
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[1], b[1])
