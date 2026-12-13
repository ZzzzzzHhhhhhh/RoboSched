"""Real child processes with a finite self-destruct timer for broken readers."""

import shlex
import sys
import tempfile
import time
from pathlib import Path
from unittest import TestCase

from robosched.backends.persistent_cmd import _PersistentWorkerSlot
from robosched.core.types import WorkItemSpec


FIXTURE = r"""
import json,sys,time,signal
signal.alarm(2)
mode=sys.argv[1]
if mode=="blocked":
    time.sleep(1.2)
for line in sys.stdin:
    msg=json.loads(line)
    if msg["cmd"]=="shutdown":
        break
    if mode=="noisy":
        sys.stderr.write("x"*1048576)
        sys.stderr.flush()
    if mode in ("partial","switch"):
        sys.stdout.write('{"result":')
        sys.stdout.flush()
        time.sleep(1.2)
        break
    if mode=="progress":
        for _ in range(60):
            print(json.dumps({"type":"progress","step":1}),flush=True)
            time.sleep(.02)
    if msg["cmd"]=="switch_checkpoint":
        print(json.dumps({"type":"switch_ack","checkpoint_id":msg["checkpoint_id"]}),flush=True)
        continue
    if mode=="wrong":
        msg["item_id"]="stale"
    print(json.dumps({"type":"result","item_id":msg["item_id"],"steps":4,"success":True}),flush=True)
"""


def run_case(root, mode):
    worker = root / "command.py"
    worker.write_text(FIXTURE)
    slot = _PersistentWorkerSlot(
        worker_id=0,
        cmd_template=shlex.join([sys.executable, "-u", str(worker), mode]),
        gpu_device="cpu",
        scratch_dir=root,
        cwd=root,
        timeout_s=0.25 if mode != "noisy" else 1.5,
        set_cuda_visible_devices=False,
        max_restarts=1,
    )
    item = WorkItemSpec(
        0, "item", "group", {"txt": "z" * (2**20 if mode == "blocked" else 1)}
    )
    t = time.monotonic()
    try:
        if mode in ("switch", "noisy"):
            slot.switch_checkpoint("new", "/new")
        result = slot.run_item(item)
        assert result["item_id"] == "item" and result["records"][0]["success"]
        status = "ok"
    except RuntimeError as exc:
        status = (
            "timeout"
            if "timed out" in str(exc)
            else "wrong-id"
            if "Mismatched" in str(exc)
            else "error"
        )
    finally:
        slot.stop(force=True)
    return dict(
        mode=mode, status=status, elapsed=time.monotonic() - t, restarts=slot.restarts
    )


class TestWorkerPipes(TestCase):
    def test_bounded_io(self):
        for mode in ("noisy", "partial", "switch", "progress", "blocked", "wrong"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                row = run_case(Path(tmp), mode)
                self.assertEqual(
                    row["status"],
                    {"wrong": "wrong-id", "noisy": "ok"}.get(mode, "timeout"),
                )
                self.assertLess(row["elapsed"], 1.1 if mode != "noisy" else 1.8)
                self.assertEqual(row["restarts"], 0)
