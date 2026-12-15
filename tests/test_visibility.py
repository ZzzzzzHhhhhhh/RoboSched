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
