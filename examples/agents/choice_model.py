"""A private single-flight service for the optional, frozen agent example."""
from __future__ import annotations

import asyncio
import base64
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path


class Choices:
    def __init__(self, proc):
        self.process = proc
        self.lock = asyncio.Lock()
        self.info = {}
        self.records = []
        self.usable = True

    async def reply(self, seconds):
        raw = await asyncio.wait_for(self.process.stdout.readline(), timeout=seconds)
        if not raw:
            raise RuntimeError("Model process closed without a reply")
        return json.loads(raw)

    async def select(self, prompt, images, count):
        if not isinstance(prompt, str) or type(count) is not int or not 1 <= count <= 26:
            raise ValueError("Expected a text prompt with one to 26 choices")
        encoded = [base64.b64encode(data).decode() for data in images]
        async with self.lock:
            if not self.usable:
                raise RuntimeError("Discard this model session after an interrupted exchange")
            index = len(self.records)
            record = dict(id=index, prompt=prompt, images=encoded, count=count)
            self.usable = False
            self.process.stdin.write(json.dumps(record).encode()+b"\n")
            await self.process.stdin.drain()
            result = await self.reply(60)
            if (result.get("id") != index or type(result["choice"]) is not int
                    or not 0 <= result["choice"] < count):
                raise RuntimeError("Unexpected model response")
            self.records.append(result)
            self.usable = True
            return result["choice"]

    async def web(self, state, history, image):
        if not image:
            raise ValueError("A screenshot is required")
        controls = state["controls"]
        labels = "\n".join(
            f"{chr(65+i)}: {c['role']} {json.dumps(c['label'])}" +
            (" [selected]" if c["checked"] else "") for i, c in enumerate(controls))
        prompt = ("Choose exactly one enabled control to click next on this web page. "
                  "Follow the page instruction. If the requested options are already selected, click Submit. "
                  "Reply with just the letter of the next control.\n"
                  f"Instruction: {state['task']}\nAlready clicked: {json.dumps(history)}\n"
                  f"Controls:\n{labels}")
        return await self.select(prompt, [image], len(controls))


@asynccontextmanager
async def model(python, weights):
    """Use the GPU assigned to the child through the caller's device mask."""
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_TELEMETRY": "1"}
    env.pop("PYTHONPATH", None)
    proc = await asyncio.create_subprocess_exec(
        os.fspath(python), "-B", "-u", str(Path(__file__).with_name("qwen_worker.py")),
        str(Path(weights).resolve(strict=True)), stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, env=env)
    try:
        client = Choices(proc)
        client.info = await client.reply(300)
        if client.info.get("ready") is not True:
            raise RuntimeError("Model readiness check failed")
        yield client
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 12)
        except asyncio.TimeoutError:
            if proc.returncode is None:
                proc.kill()
            await proc.wait()
