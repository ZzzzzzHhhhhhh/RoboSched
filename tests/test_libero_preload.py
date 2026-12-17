"""The launcher remains a single command across all audited execution variants."""
import os
import runpy
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

from robosched.backends.command import load_items_jsonl

ROOT = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
PRELOAD = runpy.run_path(str(ROOT / "preload.py"))


class PreloadCase(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "requires numpy")
    def test_existing_pi05_adapter_has_its_own_stride_and_seed_namespace(self):
        import numpy as np

        bench = runpy.run_path(str(ROOT / "bench.py"))
        args = Obj(adapter="pi05", seed=19, batch=8, length=200, revision="test",
                   renderer="osmesa", egl_samples=None)
        meta = bench["protocol"](args)
        self.assertEqual(meta["horizon"], 5)
        self.assertIn("pi05_libero_batched_policy.py", meta["code"])
        self.assertIn("native_server.py", meta["code"])
        args.adapter = "native"
        self.assertEqual(bench["protocol"](args)["horizon"], 8)
        server = runpy.run_path(str(ROOT / "native_server.py"))
        key = "libero_goal/01/0005"
        row = dict(state=[0,1,2,9,9,9,7,8], quat=[3,4,5,6], frames={"agentview": 0, "wrist": 1},
                   episode_key=key, step=10, prompt="open")
        unmodified = server["policy_input"](row)
        pi = server["policy_input"](row, pi05_seed=19)
        self.assertEqual(unmodified.episode_id, key)
        self.assertEqual(pi.episode_id, "19/" + key)
        self.assertEqual(pi.step, 10)
        for obs in (pi, unmodified):
            np.testing.assert_array_equal(obs.features["state.proprioception"], np.arange(9, dtype=np.float32))
        account = server["pi05_summary"]({2: 4, 8: 1}, 8, 200, 7.5)
        self.assertEqual(account["padded_slots"], 24)
        self.assertAlmostEqual(account["avg_real_b"], 3.2)

    def test_disjoint_cpu_masks_never_add_unassigned_cores(self):
        split = runpy.run_path(str(ROOT / "bench.py"))["cpu_masks"]
        self.assertEqual(split({8, 1, 6}, 0), ([1, 6, 8], [1, 6, 8]))
        self.assertEqual(split([6, 30, 1, 23], 2), ([1, 6], [23, 30]))
        for n in [-1, 2, 7]:
            with self.assertRaises(ValueError):
                split([1, 3], n)

    def test_leave_one_cpu_free_for_service_without_restricting_its_threads(self):
        split = runpy.run_path(str(ROOT / "bench.py"))["cpu_masks"]
        check = runpy.run_path(str(ROOT / "compare.py"))["verify_placement"]
        cpus = [1, 5, 7, 12]
        for mode in (0, 1, 2):
            for n in range(4):
                limits = (n, 0) if mode == 1 else (0, n) if mode == 2 else (0, 0)
                sim, service = split(cpus, *limits)
                self.assertEqual(sim, cpus[:4-sum(limits)])
                self.assertEqual(service, cpus[-limits[0]:])
                cfg = dict(cpus=cpus, placement=dict(sim=sim, policy=service),
                           args=dict(policy_cpus=limits[0], reserve_cpus=limits[1]))
                check(cfg)
                cfg["placement"]["sim"] = [*sim, 30]
                with self.assertRaisesRegex(ValueError, "placement"):
                    check(cfg)
        for pair in ((1, 1), (0, 4), (2, True), (0, -1), (0, 1.0), (False, 0)):
            with self.assertRaises(ValueError):
                split(cpus, *pair)
            with self.assertRaises(ValueError):
                check(dict(cpus=cpus, args=dict(policy_cpus=pair[0], reserve_cpus=pair[1])))

    def test_preload_shared_layouts_only_and_bound_dormant_slots(self):
        ids = PRELOAD["representatives"]
        keys = list("AABBBCDEFF")
        self.assertEqual(ids(keys, "scene", 2), [2])
        self.assertEqual(ids(keys, "layouts", 1), [2])
        self.assertEqual(ids(keys, "layouts", 10), [2, 0])
        self.assertEqual(ids(list("ABCD"), "layouts", 2), [])
        self.assertEqual(ids(keys, "imports", 10), [])

    def test_no_fork_gpu_threaded_or_non_linux(self):
        guard = PRELOAD["check_parent"]
        with patch.object(sys, "platform", "linux"), patch.dict(os.environ, CUDA_VISIBLE_DEVICES="", MUJOCO_GL="osmesa"):
            with patch.object(os, "listdir", return_value=["only"]):
                guard()
                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="4"), self.assertRaises(RuntimeError):
                    guard()
                with patch.dict(os.environ, MUJOCO_GL="egl"), self.assertRaises(RuntimeError):
                    guard()
            with patch.object(os, "listdir", return_value=["one", "two"]), self.assertRaises(RuntimeError):
                guard()
        with patch.object(sys, "platform", "darwin"), self.assertRaises(RuntimeError):
            guard()

    def test_deferred_graphics_context_invokes_exactly_one_forward(self):
        class Sim:
            calls = 0

            def forward(self):
                self.calls += 1

            def add_render_context(self, ctx):
                self.context = ctx

        sim = Sim()
        def option():
            return Obj(geomgroup=[1, 1, 1])
        with patch.dict(sys.modules, {"mujoco": Obj(MjvOption=option)}):
            deferred = PRELOAD["Deferred"](sim, -1)
        sim.context.vopt.geomgroup[0] = 0

        def constructor(s, device_id):
            self.assertEqual(device_id, -1)
            s.forward()
            ctx = Obj(vopt=option())
            s.add_render_context(ctx)
            return ctx

        with patch.dict(sys.modules, {"robosuite.utils.binding_utils": Obj(MjRenderContextOffscreen=constructor)}):
            deferred.materialize(sim)
        self.assertEqual(sim.context.vopt.geomgroup, [0, 1, 1])
        self.assertEqual(sim.calls, 1)
        self.assertNotIn("forward", vars(sim))
        sim.forward()
        self.assertEqual(sim.calls, 2)

    def test_disjoint_initial_states_are_explicit_in_manifest(self):
        write = runpy.run_path(str(ROOT / "bench.py"))["write_items"]
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "items.jsonl"
            write(dest, "0-1", 10, 2)
            items = load_items_jsonl(dest)
            self.assertEqual([row.payload["episode"] for row in items], [10, 10, 11, 11])
            self.assertEqual(items[3].item_id, "task-0001-ep-0011")
            self.assertEqual(items[1].payload["seed"], 10)
            self.assertEqual(len(set(row.item_id for row in items)), 4)
            with self.assertRaises(ValueError):
                write(Path(temp)/"dup", "0-2,0-1", 0, 3)

    def test_mixed_indices_are_identical_to_a_union_of_independent_suites(self):
        bench = runpy.run_path(str(ROOT / "bench.py"))
        with tempfile.TemporaryDirectory() as temp:
            def make(label, suites):
                path = Path(temp) / label
                bench["write_items"](path, "0-2", 7, 2, suites=suites)
                rows = [x.to_dict() for x in load_items_jsonl(path)]
                for r in rows:
                    r.pop("ordinal")
                return {r["item_id"]: r for r in rows}
            mixed = make("all", tuple(bench["HORIZONS"]))
            separate = {}
            for suite in bench["HORIZONS"]:
                part = make(suite, [suite])
                self.assertFalse(part.keys() & separate.keys())
                separate.update(part)
            self.assertEqual(len(mixed), 24)
            self.assertEqual(mixed, separate)
            key = "libero_10/task-0002-ep-0008"
            self.assertEqual(mixed[key]["env_seed"], 8)
            self.assertEqual(mixed[key]["max_steps"], 520)
            with self.assertRaises(ValueError):
                bench["write_items"](Path(temp)/"bad", "1-10", 0, 1, suites=["libero_goal"])
