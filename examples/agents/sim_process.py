"""Exclusive, local process for a simulated tool session. No sockets."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path


class Peer:
    def __init__(self, python, env, script):
        if script not in ("hex_server.py", "fetch_server.py"):
            raise ValueError("Expected a supported simulator")
        self.script = script
        self.python, self.env = python, env
        self.proc = None
        self.failed = False

    async def call(self, op, **kwargs):
        if self.failed:
            raise RuntimeError("Unconfirmed response from simulator")
        if self.proc is None:
            self.proc = await asyncio.create_subprocess_exec(
                self.python, "-B", "-u", str(Path(__file__).with_name(self.script)),
                env=self.env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                limit=16*1024*1024)
        try:
            line = json.dumps(dict(op=op, **kwargs), allow_nan=False)
            self.proc.stdin.write(line.encode()+b"\n")
            await self.proc.stdin.drain()
            raw = await asyncio.wait_for(self.proc.stdout.readline(), timeout=180)
            if not raw:
                raise RuntimeError(f"Simulator exited during {op}")
            return json.loads(raw)
        except BaseException:
            self.failed = True
            raise

    async def shutdown(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        proc.stdin.close()
        try:
            # Drain any in-flight observation. A cancelled reader can leave
            # the stdout pipe full and prevent the child from exiting.
            await asyncio.wait_for(proc.communicate(), timeout=4)
        except asyncio.TimeoutError:
            if proc.returncode is None:
                proc.kill()
            await proc.communicate()
        except BaseException:
            if proc.returncode is None:
                proc.kill()
            await proc.wait()
            raise
