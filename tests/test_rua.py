"""Test the native pool adapter without GPU, network, HexaShell or a model."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from robosched.cli.main import main
from robosched.rua.audit import compare
from robosched.rua.plan import manifest
from robosched.rua.pool import PoolClock

A = "libero_goal_swap_t0"
B = "libero_object_lan_t0"
C = "libero_10_lan_t0"
BUDGETS = {A: 300, B: 280, C: 520}
ROWS = [f"libero {t} {s}" for t in BUDGETS for s in (16, 17)]
PROTOCOL = SimpleNamespace(test_tasks=lambda: list(BUDGETS), official_steps=BUDGETS.__getitem__)


class TestRUA(unittest.TestCase):
    def test_schedule_and_retries(self):
        items = [*ROWS, f"libero {A} 18 2"]
        for name, order in (
            ("native", range(7)),
            ("budget", [4, 5, 0, 1, 6, 2, 3]),
            ("spread", [4, 0, 2, 5, 1, 3, 6]),
        ):
            result = manifest(items, name, BUDGETS)
            self.assertEqual(Counter(items), Counter(result))
            self.assertEqual(result, [items[i] for i in order])
            self.assertEqual(result, manifest(result, name, BUDGETS))

    def test_invalid_manifest(self):
        for rows in (
            [],
            [" "],
            [ROWS[0], ROWS[0] + " 2"],
            ["libero ../x 2"],
            [ROWS[0] + " 0"],
            [ROWS[0] + " -1"],
            [f"libero {A} 001"],
            ["robocasa fake 10"],
        ):
            with self.assertRaises(ValueError):
                manifest(rows, "native", BUDGETS)

    def test_offline_cli_keeps_input_and_existing_output(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("robosched.rua.plan.libero_protocol", return_value=PROTOCOL),
        ):
            source, target = Path(d, "src"), Path(d, "out")
            source.write_text("\n".join(ROWS))
            cmd = ["rua", "plan", str(source), str(target)]
            with contextlib.redirect_stdout(io.StringIO()):
                main(cmd)
            before = target.read_bytes()
            self.assertEqual(target.read_text().splitlines(), manifest(ROWS, "spread", BUDGETS))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(cmd)
            self.assertEqual(target.read_bytes(), before)
            self.assertEqual(source.read_text(), "\n".join(ROWS))

    def test_poll_clock_is_local(self):
        with patch("time.sleep") as sleep:
            clock = PoolClock(0.05)
            clock.sleep(5)
            sleep.assert_called_once_with(0.05)
            clock.sleep(0.4)
            sleep.assert_called_with(0.4)

    def test_pool_setup_and_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "src"
            source.write_text("\n".join(ROWS))
            out = base / "run"
            expected = list(sys.argv)

            def invoke():
                self.assertEqual(sys.argv[2:], ["0,0", "2"])
                self.assertEqual(pool.SETS[-1], "max_turns=0")
                self.assertIn("script=/dev/null", pool.SETS)
                self.assertEqual(pool.server_env(None, "0")["CUDA_VISIBLE_DEVICES"], "")
                self.assertFalse(pool.gpu_urls("0=test"))
                self.assertEqual(pool.GATEWAY_RELISTS, 0)
                self.assertEqual(pool.GPU_CHECK, 0)
                raise KeyboardInterrupt

            pool = SimpleNamespace(
                SPACING=0,
                RECYCLE=20,
                main=invoke,
                __file__="bench_pool.py",
                server_env=lambda env, gpu: {"HEXA_EGL_DEVICE": "0"},
            )
            env = {"HEXASHELL_PYTHON": sys.executable, "HEXASHELL_LIBERO_PYTHON": sys.executable}
            with (
                patch.dict(os.environ, env, clear=True),
                patch("robosched.rua.plan.libero_protocol", return_value=PROTOCOL),
                patch("robosched.rua.pool.load_pool", return_value=pool),
                patch("os.sched_getaffinity", return_value={0, 1}, create=True),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    main(
                        ["rua", "run", str(source), str(out), "--probe-open", "--osmesa", "--slots", "0,0"]
                    )
                self.assertEqual(sys.argv, expected)
                self.assertNotIn("HEXASHELL_POOL_ENV", os.environ)
                self.assertEqual(json.loads((out / "run.json").read_text())["mode"], "opening")
                self.assertEqual((out / "logs" / "rua.todo").read_text().splitlines(), ROWS)

    def test_compare_rejects_changed_budget_and_input(self):
        base = {"meta": {"slots": ["0", "0"]}, "episodes": {"x": {"config_hash": "one"}}}
        other = {"meta": {"slots": ["0"]}, "episodes": {"x": {"config_hash": "two"}}}
        with self.assertRaisesRegex(ValueError, "slots"):
            compare(base, other, {}, {})
        other["meta"] = base["meta"]
        with self.assertRaisesRegex(ValueError, "config_hash"):
            compare(base, other, {}, {})


if __name__ == "__main__":
    unittest.main()
