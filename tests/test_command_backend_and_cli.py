"""Tests for zero-code CommandBackend (`--backend cmd`), JSON config loading, and CLI subcommands."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from robosched.backends.command import CommandBackend, load_items_jsonl, parse_task_list


REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_SCRIPT = REPO_ROOT / "examples" / "cmd_eval_demo.py"


class TestCommandBackendAndCLI(unittest.TestCase):
    def test_parse_task_list_and_items_jsonl(self) -> None:
        self.assertEqual(parse_task_list("0-2,pick_cube"), ["task-0000", "task-0001", "task-0002", "pick_cube"])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "items.jsonl"
            p.write_text(
                "\n".join(
                    [
                        json.dumps({"task": "open_drawer", "episode": 0, "seed": 101}),
                        json.dumps({"item_id": "custom-1", "group_id": "pick_cube", "episode": 1, "seed": 102}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            items = load_items_jsonl(p)
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0].group_id, "open_drawer")
            self.assertEqual(items[1].item_id, "custom-1")
            self.assertEqual(items[1].payload["seed"], 102)

    def test_command_backend_result_json_and_stdout_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp) / "scratch"
            # 1) Explicit --out {result_json}
            b_file = CommandBackend.from_args(
                cmd_template=f"{sys.executable} {DEMO_SCRIPT} --task {{task}} --episode {{episode}} --out {{result_json}} --step-ms 0.01",
                tasks="pick_cube,open_drawer",
                episodes=1,
            )
            res = b_file.execute_item(b_file.list_items()[0], worker_id=0, gpu_device="3", scratch_dir=scratch)
            self.assertEqual(len(res["records"]), 1)
            self.assertEqual(res["records"][0]["metrics"]["gpu"], "3")
            self.assertGreater(res["records"][0]["steps"], 0)

            # 2) Stdout JSON fallback (no --out)
            b_stdout = CommandBackend.from_args(
                cmd_template=f"{sys.executable} {DEMO_SCRIPT} --task {{task}} --episode {{episode}} --step-ms 0.01",
                tasks="stack_blocks",
                episodes=1,
            )
            res2 = b_stdout.execute_item(b_stdout.list_items()[0], worker_id=1, gpu_device="cpu", scratch_dir=scratch)
            self.assertEqual(len(res2["records"]), 1)
            self.assertEqual(res2["records"][0]["group_id"], "stack_blocks")

    def test_cli_run_cmd_backend_with_config_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cmd_run"
            cfg_path = Path(tmp) / "run_cfg.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "backend": "cmd",
                        "policy": "cost_aware_rebalance",
                        "pilot_mode": "streaming",
                        "start_mode": "async",
                        "tasks": "pick_cube,open_drawer,stack_blocks",
                        "episodes": 3,
                        "cmd": f"{sys.executable} {DEMO_SCRIPT} --task {{task}} --episode {{episode}} --out {{result_json}} --step-ms 0.01",
                        "nodes": ["node0:0:2:1", "node1:1:1:1"],
                        "output_dir": str(out_dir),
                        "status_interval_s": 60.0,
                    }
                ),
                encoding="utf-8",
            )
            env = {"PYTHONPATH": str(REPO_ROOT / "src")}
            proc = subprocess.run(
                [sys.executable, "-m", "robosched.cli.main", "run", "--config", str(cfg_path)],
                env={**dict(__import__("os").environ), **env},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["integrity"]["coverage_verified"])
            self.assertTrue(summary["integrity"]["uniqueness_verified"])
            self.assertEqual(summary["total_episodes"], 9)
            self.assertEqual(summary["start_mode"], "async")

            # Verify --resume on an already-complete WAL finishes immediately with 9 resumed items.
            proc2 = subprocess.run(
                [sys.executable, "-m", "robosched.cli.main", "run", "--config", str(cfg_path), "--resume"],
                env={**dict(__import__("os").environ), **env},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc2.returncode, 0, msg=f"stdout:\n{proc2.stdout}\nstderr:\n{proc2.stderr}")
            summary2 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary2["resumed_items"], 9)
            self.assertTrue(summary2["integrity"]["coverage_verified"])

    def test_cli_version_and_standalone_subcommand_help(self) -> None:
        env = {**dict(__import__("os").environ), "PYTHONPATH": str(REPO_ROOT / "src")}
        for args in (
            ["--version"],
            ["coordinator", "--help"],
            ["agent", "--help"],
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "robosched.cli.main", *args],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"args={args} stderr={proc.stderr}")

    def test_unique_checkpoint_labels_disambiguates_same_basenames(self) -> None:
        from robosched.cli.main import _unique_checkpoint_labels

        # Distinct basenames stay compact.
        self.assertEqual(
            _unique_checkpoint_labels(["/runs/ckpt_10k.pt", "/runs/ckpt_20k.pt"]),
            ["ckpt_10k.pt", "ckpt_20k.pt"],
        )
        # Shared basenames across different run directories include parent directory names.
        self.assertEqual(
            _unique_checkpoint_labels([
                "/runs/arm_a/head_final.pt",
                "/runs/arm_b/head_final.pt",
                "/runs/arm_c/other.pt",
            ]),
            ["arm_a__head_final.pt", "arm_b__head_final.pt", "other.pt"],
        )
        # Identical parent + basename still stay collision-free.
        labels = _unique_checkpoint_labels(["/a/same/best.pt", "/b/same/best.pt"])
        self.assertEqual(len(set(labels)), 2)


if __name__ == "__main__":
    unittest.main()
