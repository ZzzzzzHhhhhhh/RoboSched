"""A retained simulation may influence placement, never the manifest or results."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

from robosched.core.affinity import AffinityQueue
from robosched.worker import run_worker_loop

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
with patch.object(sys, "path", [str(EXAMPLES), *sys.path]):
    from compare import check_resident
    from resident import ResidentPool, atomic, execute, validate_request, warm_start
    from sequence import program, run


class CacheImport(unittest.TestCase):
    def test_reordered_jobs_have_distinct_indices_and_same_content(self):
        tasks = {k: dict(group_id=k, suite_id="S", checkpoint_id="m", ordinal=i)
                 for i, k in enumerate("AB")}
        q = AffinityQueue(tasks)
        q.load(["A", "B"])
        self.assertEqual(q.initial_cache("n", 2, [[["S","B"]],[["S","A"]]]), 2)
        pairs = q.reserve("n", 2, 2, "m")
        self.assertEqual({w: i for w,i,_ in pairs}, {0: "B", 1: "A"})
        self.assertEqual(q.sim_cache, {})
        self.assertFalse(q.pending)
        q.reclaim(["A", "B"])
        q.forget_node("n")
        self.assertFalse(q.sim_cache)
        self.assertEqual({i for _,i,_ in q.reserve("n", 2, 2, "m")}, {"A", "B"})

    def test_malformed_entries_and_large_payload(self):
        for value in [None, {}, [], ["bad"], [None], [[]], [[["x","y"], ["x","y"]]],
                      [[["suite",{}]]], [[["x",""]]], [[["x","g"]]*129]]:
            q = AffinityQueue({})
            self.assertEqual(q.initial_cache("n", 1, value), 0)
            self.assertFalse(q.sim_cache)
        self.assertEqual(warm_start("n", [{"cache":[["a", "0"*65536]]}]), "")
        msg = warm_start("n", [{"cache":[["a","g"]]}, {"cache":[]}])
        self.assertEqual(json.loads(msg), {"node":"n","workers":[[["a","g"]],[]]})

    def test_cache_import_is_never_a_checkpoint_lease(self):
        q = AffinityQueue({"A":dict(group_id="A", suite_id="S", checkpoint_id="m", ordinal=0)})
        q.load(["A"])
        q.initial_cache("n", 1, [[["S","B"], ["T","A"]]])
        self.assertFalse(q.routes)
        self.assertFalse(q.resident)
        self.assertEqual(q.reserve("n", 1, 1, "m")[0][:2], (0, "A"))


class Attachments(unittest.TestCase):
    def test_incremental_submissions_preserve_exact_jobs_but_close_the_handle(self):
        with tempfile.TemporaryDirectory() as td, patch("sequence.bench.main") as launch:
            root = Path(td)/"session"
            job = dict(name="r1", selection=[["libero_10",4,0]])
            with program(root, ["--suite", "libero_all"]) as submit:
                self.assertEqual(submit(job), root/"r1")
                with self.assertRaisesRegex(ValueError, "Repeated"):
                    submit(job)
                job["name"] = "r2"
                job["selection"][0][2] = 7
                submit(job)
            plan = json.loads((root/"sequence.json").read_text())["plan"]
            self.assertEqual(launch.call_count,2)
            self.assertEqual(plan[0],dict(name="r1",selection=[["libero_10",4,0]]))
            self.assertEqual(plan[1],job)
            with self.assertRaisesRegex(ValueError, "idle"):
                submit(dict(name="r3",episodes=1))

    def test_caught_failure_cannot_publish_a_shorter_program(self):
        with tempfile.TemporaryDirectory() as td, patch("sequence.bench.main", side_effect=[None, OSError]):
            root = Path(td)/"session"
            with self.assertRaisesRegex(ValueError,"failed job"):
                with program(root, []) as submit:
                    submit(dict(name="ok",episodes=1))
                    with self.assertRaises(OSError):
                        submit(dict(name="bad",episodes=1))
                    with self.assertRaisesRegex(ValueError, "idle"):
                        submit(dict(name="bad2",episodes=1))
            self.assertFalse((root/"sequence.json").exists())

    def test_one_session_one_pid_one_index(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, ROBOSCHED_GPU="2"):
            root = Path(td)
            job = dict(EXP_SOCK_DIR="/tmp/job", EXP_BENCH_PROTOCOL_SHA256="deadbeef", EXP_RESIDENT_JOB="3")
            atomic(root/"job.json", job)
            cfg = dict(**job, ROBOSCHED_GPU="2", ROBOSCHED_WORKER_ID="4",
                       ROBOSCHED_SCRATCH_DIR="scratch", ROBOSCHED_CANCEL_DIR="cancel")
            validate_request(root, cfg, 4, 3)
            for k in cfg:
                if k.startswith("ROBOSCHED_") and k.endswith("DIR"):
                    continue
                with self.assertRaises(ValueError):
                    validate_request(root, dict(cfg, **{k:"old"}), 4, 3)
            with self.assertRaises(ValueError):
                validate_request(root, dict(cfg, extra="bad"), 4, 3)

    def test_new_connection_per_job_and_shutdown_is_required(self):
        state = dict(client=None, active_ckpt_path="before", env_lru={"a":1})
        clients = []
        def evaluate(ctx):
            self.assertIsNone(state["active_ckpt_path"])
            self.assertIsNone(state["client"])
            self.assertEqual(state["socket_path"], len(clients))
            state["client"] = Mock()
            clients.append(state["client"])
            state["active_ckpt_path"] = "now"
            print("stdout log")
            return dict(success=True, steps=2)

        w = Obj(_STATE=state, _policy_path=lambda:len(clients), run_worker_loop=run_worker_loop,
                _load_ckpt=Mock(), _evaluate=evaluate)
        command = '{"cmd":"run","item_id":"A"}\n'
        for i in range(2):
            reply, log = io.StringIO(), io.StringIO()
            execute(w, io.StringIO(command+'{"cmd":"shutdown"}\n'), reply, log)
            self.assertEqual(json.loads(reply.getvalue())["success"], True)
            self.assertEqual(log.getvalue(), "stdout log\n")
            self.assertEqual(len(clients), i+1)
            clients[-1].close.assert_called_once()
            self.assertIsNone(state["client"])
            self.assertIsNone(state["active_ckpt_path"])
            self.assertEqual(state["env_lru"], {"a":1})
        with self.assertRaisesRegex(RuntimeError, "before shutdown"):
            execute(w, io.StringIO(command), io.StringIO(), io.StringIO())
        clients[-1].close.assert_called_once()
        state["client"] = Mock()
        with self.assertRaisesRegex(RuntimeError, "leaked"):
            execute(w, io.StringIO(command), io.StringIO(), io.StringIO())

    def test_receipts_cannot_be_reassigned(self):
        cfg = dict(resident=0, args=dict(workers=1,fingerprint_assets=True,
                   preload="imports", fresh_reset=False, share_models=False))
        row = dict(worker_id=0,metadata={"robosched_resident":dict(pid=13,job=0)})
        report = dict(pids=[13], resident=0, warm_workers=0, cpu_s=2.,parent_cpu_s=1.,
                      workers=[dict(worker=0,pid=13,job=0,cpu_s=1.)])
        check_resident(cfg, report, [row])
        for key,value in [("pids",[14]),("pids",[-1]),("resident",1),("warm_workers",1),("cpu_s",4.)]:
            with self.assertRaises(ValueError):
                check_resident(cfg, dict(report, **{key:value}), [row])
        for worker in [-1,True,1]:
            with self.assertRaises(ValueError):
                check_resident(cfg, report, [dict(row, worker_id=worker)])
        with self.assertRaises(ValueError):
            check_resident({}, report, [row])

    def test_incompatible_session_rejected_before_start(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)/"run"
            with self.assertRaisesRegex(ValueError,"immutable"):
                run(out,[dict(name="a",episodes=1)],[],True,keep_sim=True)
            self.assertFalse(out.exists())
            with ResidentPool(out) as pool:
                pool.identity = ("other",{},5,0)
                with self.assertRaisesRegex(ValueError,"settings"):
                    pool.start(["prog"],dict(EXP_SOCK_DIR="s",EXP_BENCH_PROTOCOL_SHA256="p"),out,5,0)
                self.assertIsNone(pool.process)
            self.assertFalse(pool.root.exists())


if __name__ == "__main__":
    unittest.main()
