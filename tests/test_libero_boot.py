"""The simulator bootstrap must never substitute a provisional policy contract."""

from __future__ import annotations

import os
import sys
import unittest
from dataclasses import dataclass, replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from robosched.backends import libero_boot as boot
from robosched.backends.libero_egl import resolve_device
from robosched.backends.roboscope import RoboScopeBackend
from robosched.cli.launcher import _libero_env


@dataclass(frozen=True)
class Spec:
    command: tuple[str, ...]
    cwd: str = "/work"
    env: str = "same"


class TestBoot(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "requires numpy")
    def test_capture_public_and_solver_streams_for_every_kit_record(self):
        import hashlib
        import numpy as np

        @dataclass
        class Result:
            records: tuple
            metadata: dict

        class MiniAudit:
            def __init__(self, env):
                self.env, self.count = env, 1
                self.full = hashlib.sha256(b"init")
                self.public = hashlib.sha256(b"read")

            def record(self, reward, done):
                self.count += 1
                self.full.update(bytes([int(done)]))
                self.public.update(bytes([int(reward)]))

        class Queue:
            def reset(self, ctx):
                pass

            def step(self):
                return np.ones(7, dtype=np.float32)

            def end_episode(self):
                pass

        worker = SimpleNamespace(PolicyActionQueue=Queue, build_observation=lambda *a: None)
        worker.create_task_runtime = lambda: SimpleNamespace(env=SimpleNamespace(
            step=lambda a: (None, a, True, None), set_init_state=lambda: None))
        def simulate(count):
            env = worker.create_task_runtime().env
            q = worker.PolicyActionQueue()
            records = []
            for i in range(count):
                q.reset(SimpleNamespace(episode_id=str(i)))
                env.set_init_state()
                q.step()
                env.step(i)
                q.end_episode()
                records.append(SimpleNamespace(record_id=str(i)))
            return Result(tuple(records), {"suite": "demo"})
        worker.run_chunk = simulate
        with patch.object(boot, "StateAudit", MiniAudit):
            boot.audit_trajectories(worker)
            grouped = worker.run_chunk(2).metadata["robosched_integration_by_record_v1"]
            single = worker.run_chunk(1).metadata["robosched_integration_v1"]
        self.assertEqual(single, grouped["0"])
        self.assertEqual(grouped["1"]["samples"], 2)
        self.assertNotEqual(grouped["1"]["public_state_sha256"], grouped["0"]["public_state_sha256"])

    def setUp(self):
        self.spec = Spec(
            ("python", "-u", "-m", boot.MODULE, "--policy-socket", "provisional")
        )

    def test_release_actual_arguments_once(self):
        with TemporaryDirectory() as tmp:
            ticket = Path(tmp) / "worker.json"
            spec = boot.launch_spec(self.spec, ticket, 5)
            self.assertEqual(spec.command[:3], ("python", "-u", str(boot.ENTRY)))
            self.assertNotIn("provisional", spec.command)
            final = replace(
                self.spec,
                command=(
                    *self.spec.command[:-1],
                    "/a b/ok",
                    "--chunk-camera-rendering",
                ),
            )
            boot.release(self.spec, final, ticket)
            self.assertEqual(
                boot.wait_for_args(ticket, 1),
                ["native", "--policy-socket", "/a b/ok", "--chunk-camera-rendering"],
            )
            self.assertRaises(TimeoutError, boot.wait_for_args, ticket, 0)

    def test_environment_must_match_and_no_arbitrary_entrypoint(self):
        with TemporaryDirectory() as tmp:
            ticket = Path(tmp) / "w.json"
            for revised in (
                replace(self.spec, env="wrong"),
                replace(self.spec, cwd="other"),
                replace(self.spec, command=("other", "-m", boot.MODULE)),
                Spec(("python", "other.py")),
            ):
                with self.assertRaises(RuntimeError):
                    boot.release(self.spec, revised, ticket)
                self.assertFalse(ticket.exists())

    def test_can_keep_prior_session_and_camera(self):
        spec = Spec(("python", boot.SESSION, "both", "--chunk-camera-rendering"))
        self.assertEqual(
            boot.launch_spec(spec).command[2:],
            ("run", "both", "--chunk-camera-rendering"),
        )

    def test_reuse_stays_out_of_automatic_recommendations(self):
        from examples.benchmarks.tune_libero import make_command, recommend

        args = SimpleNamespace(
            policy_python=Path("python"),
            model="groot",
            suite="libero_goal",
            episodes=1,
            checkpoint=Path("model"),
            runtime=Path("rt"),
            gpus=[0],
            egl_match=True,
        )
        rows = []
        for case in ["camera", "preload", "reuse"]:
            env, cmd = make_command(args, Path("output"), case, "central_fifo")
            self.assertEqual(
                env["ROBOSCHED_LIBERO_REUSE_MODEL"], str(int(case == "reuse"))
            )
            self.assertEqual(
                env["ROBOSCHED_LIBERO_PRELOAD"], str(int(case != "camera"))
            )
            self.assertEqual(env["ROBOSCHED_LIBERO_EGL_MATCH"], "1")
            self.assertIn("node0:0:8:1", cmd)
            for i in range(3):
                rows.append(
                    {
                        "case": case,
                        "scheduler": "central_fifo",
                        "repeat": i,
                        "different_success": 0,
                        "different_length": 0,
                        "paired_process_speedup": 1.1,
                        "process_s": {"camera": 5, "preload": 4, "reuse": 3}[case],
                    }
                )
        result = recommend(rows, ("camera", "central_fifo"))
        self.assertEqual(result["chosen"]["case"], "preload")

    def test_only_forward_known_env(self):
        env = {
            "ROBOSCHED_LIBERO_PRELOAD": "1",
            "ROBOSCOPE_POLICY_ENCODING": "msgpack",
            "ROBOSCHED_REPLICA_START_PEAK_GIB": "16",
        }
        self.assertEqual(
            _libero_env(
                {**env, "UNRELATED": "private", "ROBOSCHED_LIBERO_LOCAL": "bad"}
            ),
            env,
        )

    def test_worker_profile_counts_build_once_and_forwards_kit_arguments(self):
        @dataclass(frozen=True)
        class Record:
            metadata: dict

        def evaluate(args, item, runtime, policy, videos=None):
            self.assertEqual(videos, "video")
            self.assertEqual(runtime.env.reset(), 0)
            self.assertEqual(runtime.env.set_init_state(4), 4)
            self.assertEqual(runtime.env.step(1), 1)
            self.assertEqual(runtime.env.step(2), 2)
            return Record({"task_id": 3, "elapsed_s": 4.0})

        env = SimpleNamespace(
            reset=lambda: 0, set_init_state=lambda x: x, step=lambda a: a
        )
        worker = SimpleNamespace(
            create_task_runtime=lambda: SimpleNamespace(env=env), run_chunk=evaluate
        )
        boot.profile_simulator(worker)
        with patch("time.perf_counter", side_effect=range(18)):
            runtime = worker.create_task_runtime()
            for n in [1, 0]:
                row = worker.run_chunk(None, None, runtime, None, "video")
                self.assertEqual(row.metadata["task_id"], 3)
                self.assertEqual(
                    row.metadata["robosched_sim"],
                    {
                        "build_s": n,
                        "reset_s": 1.0,
                        "set_init_state_s": 1.0,
                        "step_s": 2.0,
                        "step_calls": 2,
                    },
                )
        with self.assertRaises(RuntimeError):
            worker.run_chunk(None, None, object(), None)

    def test_masked_egl_is_not_the_physical_index(self):
        self.assertEqual(resolve_device("5", [None, 0, None, None]), 1)
        for mask, data in [("0,1", [0]), ("", [0]), ("1", [None, 1]), ("5", [0, 0])]:
            with self.assertRaises(RuntimeError):
                resolve_device(mask, data)

    def test_reuse_only_in_a_compatible_task(self):
        original = Mock()
        gripper = type("PandaGripper", (), {})()
        gripper.current_action = [0.0]
        inner = SimpleNamespace(
            hard_reset=True,
            robots=[SimpleNamespace(gripper=gripper)],
            reset=lambda: gripper.current_action.copy(),
        )
        original.return_value.env.env = inner
        worker = SimpleNamespace(create_task_runtime=original)
        with patch(
            "importlib.metadata.version",
            side_effect=lambda key: {"robosuite": "1.4.0", "mujoco": "3.2.3"}[key],
        ):
            for args in [
                ["--suite", "libero_10"],
                ["--suite", "libero_goal", "--video-dir", "tmp"],
            ]:
                self.assertRaises(RuntimeError, boot.reuse_model, worker, args)
            boot.reuse_model(worker, ["--suite", "libero_goal"])
        self.assertTrue(inner.hard_reset)
        self.assertIs(worker.create_task_runtime(1, seed=7), original.return_value)
        self.assertFalse(inner.hard_reset)
        for _ in range(3):
            gripper.current_action[:] = [-1, 1]
            self.assertEqual(inner.reset(), [0.0])
        original.assert_called_once_with(1, seed=7)
        with patch("importlib.metadata.version", return_value="unknown"):
            self.assertRaises(
                RuntimeError, boot.reuse_model, worker, ["--suite", "libero_goal"]
            )

    def test_clean_soft_reset_restores_mjmodel_gripper_and_seed(self):
        gripper = type("PandaGripper", (), {})()
        gripper.current_action = [0.0, 0.0]
        model = SimpleNamespace(
            body_pos=[1.0, 2.0],
            body_quat=[1.0, 0.0, 0.0, 0.0],
            geom_rgba=[0.5, 0.5, 0.5, 1.0],
        )
        seeds = []
        reset_snapshots = []

        def fake_reset():
            inner.sim.reset()
            reset_snapshots.append(
                (model.body_pos.copy(), gripper.current_action.copy())
            )
            return "ok"

        class Sim:
            @classmethod
            def from_xml_string(cls, xml):
                return cls()

            def __init__(self):
                self.model = SimpleNamespace(_model=model)
                self.forward = Mock()

            def reset(self):
                pass

        inner = SimpleNamespace(
            hard_reset=True,
            robots=[SimpleNamespace(gripper=gripper)],
            sim=None,
        )
        env = SimpleNamespace(
            env=inner,
            seed=lambda s: seeds.append(s),
            reset=fake_reset,
            close=Mock(),
        )
        original = Mock(return_value=SimpleNamespace(env=env))
        worker = SimpleNamespace(create_task_runtime=original)

        with patch(
            "importlib.metadata.version",
            side_effect=lambda key: {"robosuite": "1.4.0", "mujoco": "3.2.3"}[key],
        ):
            with self.assertRaises(RuntimeError):
                boot.install_clean_soft_reset(worker, ["--suite", "libero_spatial"])
            boot.install_clean_soft_reset(worker, ["--suite", "libero_goal"])

        def create(*args):
            inner.sim = Sim.from_xml_string("table")
            model.body_pos[:] = [-6, -7]  # placement occurs after compilation
            return original.return_value

        original.side_effect = create
        # Import the optional array backend outside the temporary module map.
        boot._snapshot_writable_model_arrays(model)
        with patch.dict(sys.modules, {"robosuite.utils.binding_utils": SimpleNamespace(MjSim=Sim)}):
            runtime = worker.create_task_runtime("libero_goal", 3, 97)
        self.assertIs(runtime, original.return_value)
        self.assertFalse(inner.hard_reset)

        # Mutate model and gripper between episodes, then verify clean restoration.
        model.body_pos[:] = [9.0, 9.0]
        gripper.current_action[:] = [-1.0, 1.0]
        self.assertEqual(env.reset(), "ok")
        self.assertEqual(inner.sim.forward.call_count, 2)
        self.assertEqual(seeds, [97])
        self.assertEqual(reset_snapshots[-1], ([1.0, 2.0], [0.0, 0.0]))
        self.assertEqual(model.body_pos, [1.0, 2.0])

    def test_model_template_lru_caches_multiple_tasks(self):
        compiled = []

        def compile_xml(xml):
            compiled.append(xml)
            return [xml]

        cache = boot.ModelTemplate(compile_xml, lambda m: m, max_entries=2)
        m1 = cache("<a/>")
        m2 = cache("<b/>")
        m3 = cache("<a/>")  # LRU hit -> refreshes <a/>
        m4 = cache("<c/>")  # evicts <b/>
        m5 = cache("<a/>")  # still hit!
        self.assertEqual(compiled, ["<a/>", "<b/>", "<c/>"])
        self.assertIsNot(m1, m3)
        self.assertEqual((m1, m2, m3, m4, m5), (["<a/>"], ["<b/>"], ["<a/>"], ["<c/>"], ["<a/>"]))
        self.assertEqual(cache.take_counts(), {"mjcf_hits": 2, "mjcf_misses": 3})

    def test_libero_env_forwards_clean_soft_reset_and_lru_size(self):
        env = {
            "ROBOSCHED_LIBERO_CLEAN_SOFT_RESET": "1",
            "ROBOSCHED_LIBERO_MJCF_CACHE_SIZE": "10",
        }
        self.assertEqual(_libero_env({**env, "IGNORED": "x"}), env)


@unittest.skipUnless(find_spec("roboscope_kit"), "requires RoboScope Kit")
class TestStartup(unittest.TestCase):
    def run_pool(self, root, fail=False, mode="fast", probe=False):
        from roboscope_kit.runtime.benchmark import policy_process, processes
        from roboscope_kit.runtime.benchmark.adapters import ProcessSpec

        stage = []
        adapter = Mock()

        def make_spec(ctx):
            return ProcessSpec(
                (
                    sys.executable,
                    "-m",
                    boot.MODULE,
                    "--policy-socket",
                    str(ctx.replica_socket),
                    "--action-representation",
                    ctx.execution_contract.action_representation,
                )
            )

        adapter.worker_process.side_effect = make_spec
        backend = RoboScopeBackend(
            benchmark="libero", suite="libero_goal", runtime_dir=root
        )
        pool = Mock()
        pool.contexts = {0: SimpleNamespace(socket_path=root / "real.sock")}
        mp = Mock()
        mp.process.poll.return_value = None

        def scale(*a, **kw):
            stage.append("policy")
            if fail:
                raise RuntimeError("failed policy")

        pool.scale.side_effect = scale

        def launch(spec, path, timeout):
            stage.append("worker")
            if mode == "fast":
                self.assertEqual(spec.command[2], "wait")
                Path(spec.command[3]).with_suffix(".ready").touch()
            else:
                self.assertEqual(spec.command[1:3], ("-m", boot.MODULE))
            (root / "worker-state" / "worker-000.json").write_text("{}")
            return mp

        contract = SimpleNamespace(
            benchmark="libero", eval_mode=mode, action_representation="native"
        )
        policy = Mock()
        policy.execution_contract.return_value = contract
        with (
            patch.object(backend, "_ensure_adapter", return_value=adapter),
            patch.object(processes, "InferencePool", return_value=pool),
            patch.object(processes, "start_process", side_effect=launch),
            patch.object(policy_process, "PolicyProcessAdapter", return_value=policy),
            patch.dict(
                os.environ,
                {"ROBOSCHED_LIBERO_PRELOAD": "1", "ROBOSCHED_LIBERO_EGL_MATCH": "1"},
            ),
            patch.object(boot, "release", wraps=boot.release) as release,
        ):

            def start():
                return backend.start_node_pool(
                    gpu_device="1",
                    concurrency=1,
                    replicas=1,
                    base_port=48008,
                    policy_cmd="unused",
                    policy_cwd=root,
                    scratch_dir=root,
                    ready_timeout_s=1,
                    eval_mode=mode,
                )

            if fail:
                with self.assertRaisesRegex(RuntimeError, "failed policy"):
                    start()
                mp.stop.assert_called_once()
                pool.stop.assert_called_once()
                release.assert_not_called()
            else:
                result = start()
                self.assertEqual(result.workers, {0: mp})
                if probe:
                    self.assertEqual(
                        release.call_args.args[1].command[-3:],
                        (str(root / "real.sock"), "--action-representation", "native"),
                    )
                else:
                    release.assert_not_called()
        self.assertEqual(
            stage, ["worker", "policy"] if mode == "fast" else ["policy", "worker"]
        )
        self.assertFalse(list((root / "worker-state").glob(".preload-*")))

    def test_preload_and_release(self):
        with TemporaryDirectory() as tmp:
            self.run_pool(Path(tmp), probe=True)

    def test_preload_teardown_on_policy_error(self):
        with TemporaryDirectory() as tmp:
            self.run_pool(Path(tmp), fail=True)

    def test_non_fast_mode_unchanged(self):
        with TemporaryDirectory() as tmp:
            self.run_pool(Path(tmp), mode="strict")
