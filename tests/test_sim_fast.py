"""Small dependency-free guards for the opt-in LIBERO-Goal specializations."""

import concurrent.futures
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

FAST = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/libero_sipb/sim_fast.py"))


class LayoutTest(unittest.TestCase):
    def test_spatial_rebinds_only_movable_on_and_in(self):
        scene = ["define", ["problem", "table"], [":objects", "cup", "dish"],
                 [":goal", ["on"]], [":language", "test"], [":obj_of_interest", "cup"]]

        def signature(*init):
            return FAST["layout_key"](scene + [[":init", *init]], movable={"cup", "dish"})

        a = ["on", "cup", "table"]
        b = ["in", "cup", "cabinet"]
        self.assertEqual(signature(a), signature(b))
        self.assertNotEqual(signature(a), signature(b, ["open", "cabinet"]))
        self.assertNotEqual(signature(a), signature(b, ["on", "cabinet", "table"]))
        self.assertNotEqual(signature(a), signature(b, ["unexpected", "cup", "dish"]))

    def test_only_the_three_goal_fields_can_change(self):
        key = FAST["layout_key"]
        scene = ["define", ["problem", "table"], [":objects", "x", "y"], [":init", "near"]]
        a = [[":language", "a"], [":goal", ["open"]], [":obj_of_interest", "x"]]
        b = [[":language", "b"], [":goal", ["close"]], [":obj_of_interest", "y"]]
        self.assertEqual(key(scene + a), key(scene + b))
        for change in (["x", "z"], ["y", "x"]):
            self.assertNotEqual(key(scene + a), key(scene[:2] + [[":objects", *change]] + scene[3:] + a))
        self.assertNotEqual(key(scene + a), key(scene[:-1] + [[":init", "far"]] + a))
        self.assertNotEqual(key(scene + a), key(scene + [[":unknown", "extra"]] + a))
        for invalid in (scene, scene + a + a, []):
            with self.assertRaises(ValueError):
                key(invalid)

    def test_bind_replaces_full_goal_and_initial_states(self):
        cls = FAST["TabletopLayouts"]
        layouts = cls.__new__(cls)
        layouts.spatial = set()
        layouts.paths = ["f0", "f1", "f2"]
        layouts.keys = ["a", "a", "b"]
        layouts.parser = Obj(
            get_problem_info=lambda f: dict(problem_name="p", domain_name="table",
                                            language_instruction=f"language-{f}"),
            robosuite_parse_problem=lambda f: dict(problem_name="p", goal_state=[f], obj_of_interest=[f]),
        )
        env = Obj(env=Obj(), problem_name="p", domain_name="table")
        slot = Obj(task_id=0, env=env, clean_soft_reset=True)
        for i in (1, 0, 1):
            layouts.bind(slot, i, [i], "fallback")
            self.assertEqual(slot.task_id, i)
            self.assertEqual(slot.lang, f"language-f{i}")
            self.assertEqual(slot.init_states, [i])
            self.assertEqual(env.env.parsed_problem["goal_state"], [f"f{i}"])
            self.assertEqual(env.env.obj_of_interest, [f"f{i}"])
            self.assertEqual(env.env.bddl_file_name, f"f{i}")
        with self.assertRaises(ValueError):
            layouts.bind(slot, 2, [2], "fallback")
        self.assertEqual(slot.task_id, 1)
        slot.clean_soft_reset = False
        with self.assertRaises(ValueError):
            layouts.bind(slot, 0, [0], "fallback")


class ModelsTest(unittest.TestCase):
    @staticmethod
    def fake_mj(truncate=False):
        return Obj(
            MjModel=Obj(from_xml_string=lambda xml: bytearray(xml.encode()),
                        from_binary_path=lambda p: bytearray(Path(p).read_bytes())),
            mj_sizeModel=len,
            mj_saveModel=lambda model, path: Path(path).write_bytes(model[:-1] if truncate else model),
        )

    def test_concurrent_loads_share_assets_but_not_dynamic_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            caches = [FAST["SweepModels"](Path(tmp), self.fake_mj()) for _ in range(12)]
            with concurrent.futures.ThreadPoolExecutor(6) as pool:
                models = list(pool.map(lambda c: c.compile("scene"), caches))
            self.assertEqual(sum(c.misses for c in caches), 1)
            self.assertEqual(sum(c.hits for c in caches), 11)
            models[0][0] = 99
            self.assertTrue(all(m == b"scene" for m in models[1:]))
            self.assertEqual(caches[0].compile("second"), b"second")
            self.assertEqual(len(list(Path(tmp).glob("*.mjb"))), 2)
            caches[0].take_stats()
            self.assertEqual(caches[0].take_stats()["mjb_hits"], 0)

    def test_no_truncated_artifact_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = FAST["SweepModels"](Path(tmp), self.fake_mj(True))
            with self.assertRaises(OSError):
                cache.compile("scene")
            self.assertFalse(list(Path(tmp).glob("*.mjb")))

    def test_unknown_versions_fail_closed(self):
        fn = FAST["check_versions"]
        with patch.dict(fn.__globals__, version=lambda name: "unknown"):
            with self.assertRaises(RuntimeError):
                fn()


class StepTest(unittest.TestCase):
    def test_articulated_fixture_passes_match_a_fresh_environment_after_retries(self):
        events = []
        class Sim:
            def reset(self):
                pass
            def forward(self):
                pass

        def sampler(kind, state):
            p = type(kind, (), {})()
            p.name, p.joint_ranges, p.state_type = state, (0, 1), state
            return p

        props = [sampler("OpenCloseSampler", "open"), sampler("TurnOnOffSampler", "turnon")] * 4
        inner = Obj(hard_reset=False, sim=Sim(), object_property_initializers=props,
                    parsed_problem={"initial_state": [["on"], ["open"], ["turnon"]]})
        def retry():
            for _ in range(2):
                inner.sim.reset()
                events.append([p.state_type for p in inner.object_property_initializers])
        for _ in range(2):
            FAST["restore_solver"](Obj(env=inner, reset=retry))
            self.assertIs(inner.object_property_initializers, props)
        self.assertEqual(events, [["open", "turnon"] * n for n in (2, 3, 2, 3)])
        props.pop()
        with self.assertRaisesRegex(RuntimeError, "sampler count"):
            FAST["restore_solver"](Obj(env=inner, reset=retry))
        props.append(sampler("Other", "turnon"))
        with self.assertRaisesRegex(RuntimeError, "sampler"):
            FAST["restore_solver"](Obj(env=inner, reset=retry))

    def test_snapshot_precedes_placement_and_preserves_factory_descriptor(self):
        class Sim:
            @classmethod
            def from_xml_string(cls, xml):
                return Obj(model=Obj(_model=Obj(body_pos=[xml])))

        original = vars(Sim)["from_xml_string"]
        with patch.dict(sys.modules, {"robosuite.utils.binding_utils": Obj(MjSim=Sim)}):
            with self.assertRaisesRegex(RuntimeError, "placement"):
                with FAST["capture_initial_model"](True):
                    sim = Sim.from_xml_string(1.5)
                    sim.model._model.body_pos[0] = -3.0
                    self.assertEqual(sim.robosched_initial_model["body_pos"], [1.5])
                    raise RuntimeError("placement")
        self.assertIs(vars(Sim)["from_xml_string"], original)
        self.assertFalse(hasattr(Sim.from_xml_string(0.5), "robosched_initial_model"))

    def test_forward_pair_on_every_soft_reset_attempt(self):
        events = []

        class Sim:
            def reset(self):
                events.append("data")

            def forward(self):
                events.append("forward")

        sim = Sim()

        def retry():
            for _ in range(2):
                sim.reset()
                events.append("placement")
            raise RuntimeError("retry")

        env = Obj(env=Obj(sim=sim, hard_reset=False), reset=retry)
        with self.assertRaisesRegex(RuntimeError, "retry"):
            FAST["restore_solver"](env)
        self.assertNotIn("reset", vars(sim))
        self.assertEqual(events, ["data", "forward", "forward", "placement"] * 2)
        env.env.hard_reset = True
        with self.assertRaisesRegex(RuntimeError, "soft reset"):
            FAST["restore_solver"](env)

    def test_hooks_are_local_to_one_step_and_restored_even_on_error(self):
        fn = FAST["make_step"]
        events = []
        mj = Obj(mjtIntegrator=Obj(mjINT_EULER=0), mjtStage=Obj(mjSTAGE_VEL=2),
                 get_mjcb_control=lambda: None, get_mjcb_sensor=lambda: None,
                 get_mjcb_passive=lambda: None,
                 mj_forwardSkip=lambda m, d, stage, s: events.append((stage, s)),
                 mj_step2=lambda m, d: events.append("step2"))
        ctrl = type("OperationalSpaceController", (), {})()
        model = Obj(opt=Obj(integrator=0, disableflags=0), nplugin=0)
        sim = Obj(model=Obj(_model=model), data=Obj(_data=object()),
                  forward=lambda: events.append("full"), step=lambda: events.append("stock"))
        inner = Obj(sim=sim, robots=[Obj(controller=ctrl)], _pre_action=lambda: sim.forward(),
                    _observables={"rgb": 1, "unused": 0})
        before = (inner._observables, sim.forward, sim.step, inner._pre_action)

        def run(action):
            self.assertEqual(inner._observables, {"rgb": 1})
            sim.forward()
            inner._pre_action()
            sim.step()
            raise ArithmeticError("stop")

        env = Obj(env=inner, step=run)
        with patch.dict(sys.modules, mujoco=mj), patch.dict(fn.__globals__, check_versions=lambda: None):
            step = fn(env, ["rgb"])
            with self.assertRaises(ArithmeticError):
                step(None)
            self.assertEqual(before, (inner._observables, sim.forward, sim.step, inner._pre_action))
            self.assertEqual(events, ["full", (2, 0), "step2"])
            with self.assertRaises(RuntimeError):
                fn(env, ["unknown"])
            model.opt.integrator = 1
            with self.assertRaises(RuntimeError):
                fn(env, ["rgb"])
