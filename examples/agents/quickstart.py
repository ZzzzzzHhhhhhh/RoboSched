"""Run a bounded stream of local tool requests. Only the standard library is needed."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from time import monotonic_ns

from robosched.agents import Changed, Job, Limits, Outcome, View, digest, run, serve


class Notebook:
    """One private note with a revision. The operation has no evaluation score."""
    def __init__(self, text):
        self.text = text
        self.version = 0

    async def observe(self):
        token = digest([self.version, self.text])
        if self.text == self.text.strip():
            return Outcome.complete(token)
        return View(token, self.text)

    async def decide(self, observation):
        # Replace this pure decision with an async model or a tool planner.
        await asyncio.sleep(0)
        return {"replace": observation.data.strip()}

    async def apply(self, observation, action, deadline_ns):
        # This single-writer local operation has no await between checking
        # the revision and performing the write. Use a conditional update
        # at the tool for remote or multi-writer state.
        if observation.token != digest([self.version, self.text]):
            return Changed()
        if deadline_ns is not None and monotonic_ns() >= deadline_ns:
            return Changed("expired")
        self.text = action["replace"]
        self.version += 1
        return Outcome.complete(digest([self.version, self.text]))


def note_job(key, text):
    @asynccontextmanager
    async def open_note():
        yield Notebook(text)

    return Job(key, open_note, kind="notes", max_steps=1, max_refresh=1)


async def main():
    def requests():
        for i, text in enumerate(("  first", "second", "third  ", " fourth ")):
            yield note_job(f"note-{i}", text)

    async def arrivals():
        for job in requests():
            yield job
            await asyncio.sleep(0)

    receipts = {}

    async def receive(result):
        receipts[result.key] = result.trace
        print(result.key, result.status, result.attempts[-1].status)

    summary = await serve(arrivals(), receive, Limits(live=3, tools=2, decisions=1),
                          slots={"notes": 2}, backlog=2)
    # Only for this disposable, isolated example. Never replay live writes.
    reference = await run(requests(), Limits(live=1))
    if receipts != {r.key: r.trace for r in reference.results}:
        raise RuntimeError("Unexpected receipt difference")
    print(f"{summary.delivered} completed, all receipts match the isolated reference")


if __name__ == "__main__":
    asyncio.run(main())
