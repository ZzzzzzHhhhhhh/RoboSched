"""Exercise control-read accounting and scoped method replacement without a GPU."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "examples/libero_sipb"), *sys.path]):
    from compare import check_control
    from control_reads import SharedReads, pair, verify_installation
    from sequence import validate


class SharedControlTest(unittest.TestCase):
    def test_missing_extra_and_undeclared_substeps(self):
        m = dict(jacobian_updates=24, gripper_updates=25)
        check_control("fused", m, 1)
        check_control("fused", {**m, "jacobian_updates": 25}, 1)
        check_control("stock", {}, 1)
        for name, counters in [("stock", m), ("fused", {}), ("other", m),
                               ("fused", {**m, "jacobian_updates": 23}),
                               ("fused", {**m, "gripper_updates": 24}),
                               ("fused", {**m, "gripper_updates": 25.0})]:
            with self.assertRaises(ValueError):
                check_control(name, counters, 1)
        validate([dict(name="a", controller="fused", episodes=1)])
        with self.assertRaises(ValueError):
            validate([dict(name="a", controller=True, episodes=1)])

    def test_unpinned_control_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "controllers").mkdir()
            (root / "controllers/base_controller.py").write_text("changed")
            with self.assertRaisesRegex(RuntimeError, "Unrecognized"):
                verify_installation(root)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_both_odd_and_even_jacobians_are_separately_aligned(self):
        for n in (37, 43, 48):
            a, b = pair(n)
            for x in a, b:
                self.assertEqual(x.ctypes.data % 16, 0)
                self.assertEqual(x.shape, (3, n))
                self.assertTrue(x.flags.c_contiguous and x.flags.owndata)

    def test_restore_on_step_failure(self):
        shared = SharedReads.__new__(SharedReads)
        shared.ctrl, shared.grip = SimpleNamespace(), object()
        shared.robot = SimpleNamespace(controller=shared.ctrl, gripper=shared.grip)
        shared.refresh, shared.actuate = object(), object()

        def step(action):
            self.assertIs(shared.ctrl.update, shared.refresh)
            self.assertIs(shared.robot.grip_action, shared.actuate)
            raise ValueError("sensor")

        with self.assertRaisesRegex(ValueError, "sensor"):
            shared.step(step, 1)
        self.assertFalse(hasattr(shared.ctrl, "update"))
        self.assertFalse(hasattr(shared.robot, "grip_action"))
        shared.robot.controller = None
        with self.assertRaisesRegex(RuntimeError, "configuration"):
            shared.step(step, 1)
