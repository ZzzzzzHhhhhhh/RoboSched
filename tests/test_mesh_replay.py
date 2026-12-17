from __future__ import annotations

from copy import deepcopy
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

EXAMPLES = Path(__file__).resolve().parents[1]/"examples/libero_sipb"
with patch.object(sys, "path", [str(EXAMPLES), *sys.path]):
    from mesh_replay import CAMERAS, PairedViews, check_frame, configure_child, replay_task, summary


def views():
    expected = dict(steps=9, samples=20, queries=2, success=True, inputs="a")
    job = dict(chunk=8, episode=2, suite="goal", expected=expected)
    receipt = dict(seconds=.2, cpu_s=.25, sha256="1"*64)
    frames = [dict(step=i*8, camera=name, first="sampled" if (i+k) % 2 else "separate",
                   separate=receipt.copy(), sampled=receipt.copy(),
                   first_difference=None, changed_bytes=0)
              for i in range(2) for k, name in enumerate(CAMERAS)]
    return {"a": job}, [dict(key="a", frames=frames, observed=expected.copy(), counters=dict(
        sample_views=4, tested_faces=7, submitted_faces=3))]


class MeshReplay(unittest.TestCase):
    def test_child_diagnostics_never_enter_the_json_stream(self):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err), patch("mesh_replay._execute_group", side_effect=print):
            replay_task("LIBERO notice")
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), "LIBERO notice\n")

    def test_standalone_child_does_not_need_an_agent(self):
        with patch.dict(os.environ, {"EXP_PASS_LIBRARY": "trusted"}, clear=True):
            configure_child("libero_object")
            self.assertEqual(os.environ["ROBOSCHED_WORKER_ID"], "0")
            self.assertEqual(os.environ["EXP_PASS_LIBRARY"], "trusted")
            self.assertEqual(os.environ["EXP_SUITE"], "libero_object")

    def test_compare_every_view_and_reject_unverified_timings(self):
        jobs, rows = views()
        result = summary(jobs, rows)
        self.assertTrue(result["valid"])
        self.assertEqual(result["views"], 4)
        self.assertEqual(result["sections"][0]["separate_first"], 2)
        self.assertEqual(result["sections"][0]["cpu_s_ratio"], 1.)
        out = deepcopy(rows)
        out[0]["observed"]["inputs"] = "b"
        self.assertIsNone(summary(jobs, out)["sections"][0]["seconds_ratio"])
        view = rows[0]["frames"][1]
        view["sampled"]["sha256"] = "2"*64
        with self.assertRaises(ValueError):
            summary(jobs, rows)
        view.update(changed_bytes=1, first_difference=[0, 0, 1, 0, 1])
        result = summary(jobs, rows)
        self.assertFalse(result["valid"])
        self.assertEqual(result["different_views"], 1)
        self.assertTrue(all(r["seconds_ratio"] is None for r in result["sections"]))

    def test_bad_receipts_and_duplicate_views(self):
        jobs, rows = views()
        frame = rows[0]["frames"][0]
        for change in [dict(changed_bytes=-1), dict(step=2), dict(first="sampled"),
                       dict(camera="bad"), dict(sampled=dict(frame["sampled"], cpu_s=float("nan")))]:
            with self.assertRaises(ValueError):
                check_frame(dict(frame, **change), jobs["a"])
        rows[0]["frames"][1] = frame
        with self.assertRaisesRegex(ValueError, "repeated"):
            summary(jobs, rows)

    @unittest.skipUnless(find_spec("numpy"), "requires numpy")
    def test_query_boundaries_and_sensor_restoration(self):
        import numpy as np

        jobs, _ = views()
        table = object()
        visible = SimpleNamespace(table=table)

        class Sim:
            def render(self, **kwargs):
                return np.full((224, 224, 3), int(visible.table is table), np.uint8)

        enabled = []
        gate = SimpleNamespace(enabled=False)
        slot = SimpleNamespace(visibility=visible, gate=gate, step=lambda a: enabled.append(gate.enabled),
                               env=SimpleNamespace(env=SimpleNamespace(sim=Sim()), get_sim_state=None))
        hook = PairedViews(slot, jobs["a"])
        for i in range(19):
            hook.step([])
            if gate.enabled:
                result = hook.draw(camera_name="agentview", width=224, height=224)
                self.assertFalse(np.any(result))
                self.assertIs(visible.table, table)
        self.assertEqual([i for i, hit in enumerate(enabled) if hit], [9, 17])
        self.assertEqual(hook.frames[0]["first_difference"], [0, 0, 0, 0, 1])
        hook.render = lambda **kw: None
        hook.step_number = 0
        with self.assertRaises(AttributeError):
            hook.draw(camera_name="agentview", width=224, height=224)
        self.assertIs(visible.table, table)
