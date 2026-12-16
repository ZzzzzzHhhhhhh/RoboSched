"""The process really persists, while job-specific state and socket clients do not."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from robosched.serving.microbatch import MicroBatchPolicyClient

HERE = Path(__file__).resolve().parents[1]
EXAMPLES = HERE / "examples/libero_sipb"
with patch.object(sys, "path", [str(EXAMPLES), *sys.path]):
    from session import PolicyGroup, PolicyProcess, difference, split_command
    from sequence import validate
    from bench import expand_simulation, simulation_settings


SCRIPT = """
import os
from pathlib import Path
from types import SimpleNamespace
from session import serve_jobs
if not hasattr(os,'sched_getaffinity'):
    os.sched_getaffinity = lambda pid: {5}
counter = 0
def predict(batch):
    global counter
    counter += len(batch)
    return [v["value"] for v in batch]
def summary():
    return dict(calls=counter,real_queries=counter,padded_slots=0,real_b_hist={"1":counter},
                canonical_b=1,canonical_l=9,gpu_ms_total=counter*400.,boot_s=5.5)
serve_jobs(SimpleNamespace(initial_checkpoint=Path("/tmp/demo"),canonical_b=1),predict,summary)
"""


class TestSession(unittest.TestCase):
    def test_no_late_or_dropped_input_identities(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"checkpoint"
            p.write_text("123")
            inputs = {"model": p}
            session = PolicyProcess(None)
            self.assertIsNone(session.bind_assets(None))
            first = session.bind_assets(inputs)
            self.assertIs(first, session.bind_assets(inputs))
            with self.assertRaises(ValueError):
                session.bind_assets(None)
            later = PolicyProcess(None)
            later.process = object()
            with self.assertRaises(ValueError):
                later.bind_assets(inputs)

    def test_reader_pool_ends_before_session_and_does_not_rehash(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("part1", "part2"):
                (root/name).write_bytes(name.encode())
            session = PolicyProcess(None)
            paths = {"model": root}
            first = session.bind_assets(paths, readers=4)
            self.assertEqual((first.readers, first.unique_bytes), (2, 10))
            self.assertIs(first, session.bind_assets(paths, readers=1))
            (root/"part2").write_bytes(b"changed")
            with self.assertRaises(RuntimeError):
                session.bind_assets(paths, readers=4)

    def test_reject_unsafe_plans_and_repeated_jobs(self):
        good = dict(name="a", episodes=1)
        self.assertEqual(validate([good]), [good])
        for plan in [[], [good, good], [dict(good, name="../x")], [dict(good, gpu=1)],
                     [dict(good, wait_ms=float("nan"))], [dict(good, episode_start=50)],
                     [dict(good, scheduler="--gpu")], [dict(good, episodes=True)],
                     [dict(good, simulation="unknown")], [dict(good, simulation="fresh", preload="scene")]]:
            with self.assertRaises(ValueError):
                validate(plan)

    def test_expanded_simulation_profiles_preserve_manual_defaults(self):
        for suite in ("libero_all", "libero_goal", "libero_spatial", "libero_object", "libero_10"):
            for profile in ("fresh", "optimized", "cached", None):
                flags = dict.fromkeys(simulation_settings("fresh", suite), False)
                flags.update(pipeline=None, preload=None, renderer="osmesa")
                args = SimpleNamespace(suite=suite, simulation=profile, **flags)
                expand_simulation(args)
                self.assertNotIn("simulation", vars(args))
                self.assertEqual(args.pipeline, "shared" if profile else "standard")
                self.assertEqual(args.fresh_reset, profile == "fresh")
                self.assertEqual(args.fast_physics, profile == "optimized")
                self.assertEqual(args.cull_meshes, profile == "optimized")
                self.assertEqual(args.reuse_layouts, profile == "optimized"
                                 and suite not in ("libero_10", "libero_object"))
                self.assertEqual(args.preload, "layouts" if args.reuse_layouts
                                 else ("imports" if profile else "off"))
        for conflict in (dict(pipeline="standard"), dict(renderer="egl"),
                         dict(preload="scene"), dict(fast_physics=True)):
            with self.assertRaises(ValueError):
                expand_simulation(SimpleNamespace(suite=suite, simulation="fresh", **(flags | conflict)))

    def test_guard_crossed_counts(self):
        counter = dict(calls=4, real_queries=8, real_b_hist={"2":4}, padded_slots=4, canonical_b=3)
        self.assertEqual(difference(counter, {})["avg_real_b"], 2)
        for bad in [dict(calls=6), dict(real_b_hist={"3":1}), dict(padded_slots=4)]:
            with self.assertRaises(RuntimeError):
                difference(counter, bad)

    def test_group_reuses_both_replicas_without_cross_job_counts(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(EXAMPLES), str(HERE / "src"))))
        pids = []
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryFile() as log:
            root = Path(td)
            with PolicyGroup(log) as session:
                for n in range(2):
                    paths = [root / f"j{n}s{i}" for i in range(2)]
                    outputs = [q.with_suffix(".json") for q in paths]
                    processes = []
                    for i, (path, out) in enumerate(zip(paths, outputs)):
                        cmd = [sys.executable, "-B", "-c", SCRIPT, "--sock", str(path),
                               "--wait-ms", str(n), "--stats-out", str(out), "--adaptive-wait"]
                        if n:
                            cmd += ["--period-wait-ms", "35"]
                        processes.append(session.start(cmd, dict(env, CUDA_VISIBLE_DEVICES=str(i))))
                    pids.append([p.pid for p in processes])
                    for i, sock in enumerate(paths):
                        until = time.monotonic()+10
                        while not sock.exists() and time.monotonic() < until:
                            time.sleep(.005)
                        with MicroBatchPolicyClient(sock, timeout_s=5) as client:
                            for k in range(i+1):
                                client.act({"value": k}, audit_exchange=True)
                            client.end_episode()
                    session.drain()
                    for i, path in enumerate(outputs):
                        data = json.loads(path.read_text())
                        self.assertEqual(data["device"], str(i))
                        self.assertEqual(data["engine"]["real_queries"], i+1)
                        self.assertEqual(data["server"]["period_wait_ms"], 35*n)
                        self.assertEqual(data["session"]["index"], n)
                self.assertEqual(pids[0], pids[1])
                self.assertNotEqual(*pids[0])
        self.assertTrue(all(p.returncode == 0 for p in processes))

    def test_real_pipe_new_socket_and_fresh_histogram(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(EXAMPLES), str(HERE / "src"))))
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryFile() as log:
            root = Path(td)
            with PolicyProcess(log) as session:
                for n in (1, 2, 3, 4):
                    sock, out = root/f"s{n}", root/f"log{n}.json"
                    cmd = [sys.executable, "-B", "-c", SCRIPT, "--sock", str(sock),
                           "--wait-ms", str(n), "--stats-out", str(out), "--adaptive-wait"]
                    if n == 2:
                        cmd += ["--cycle-wait-ms", "40"]
                    if n == 3:
                        cmd += ["--sim-slots", "1", "--sim-order", "tail"]
                    self.assertEqual(split_command(cmd)[1]["stats"], str(out))
                    p = session.start(cmd, env)
                    deadline = time.monotonic() + 8
                    while not sock.exists() and p.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.005)
                    self.assertTrue(sock.exists())
                    with self.assertRaises(RuntimeError):
                        session.start(cmd, env)
                    with MicroBatchPolicyClient(sock, timeout_s=4) as client:
                        for i in range(n):
                            turn = ("g", i+1, n) if n == 3 else None
                            self.assertEqual(client.act(dict(value=i), sim_turn=turn)["action"], i)
                        client.end_episode()
                    session.drain()
                    self.assertFalse(sock.exists())
                    data = json.loads(out.read_text())
                    self.assertEqual(data["session"]["index"], n-1)
                    self.assertEqual(data["session"]["pid"], p.pid)
                    self.assertGreater(data["session"]["policy_cpu_s"], 0)
                    self.assertEqual(data["engine"]["real_b_hist"], {"1": n})
                    self.assertEqual(data["engine"]["boot_s"], 5.5 if n == 1 else 0.0)
                    self.assertEqual(data["engine"]["gpu_ms_total"], 400*n)
                    self.assertEqual(data["server"]["requests"], n)
                    self.assertEqual(data["server"]["active_clients"], 0)
                    self.assertEqual("simulation_window" in data["server"], n == 3)
                    self.assertEqual(len(data["server"]["batch_timing"]), n)
                    with self.assertRaises(RuntimeError):
                        session.start(cmd + ["--pi05"], env)
                    with self.assertRaises(RuntimeError):
                        session.start(cmd, dict(env, CUDA_VISIBLE_DEVICES="4"))
            self.assertEqual(p.returncode, 0)
