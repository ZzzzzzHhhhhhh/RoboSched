"""An example robot-use agent calling named tools on private Fetch simulations."""
from __future__ import annotations

import asyncio
import base64
import os
from contextlib import asynccontextmanager
from time import monotonic_ns

from fetch_server import HORIZON, STEPS, TOOLS
from robosched.agents import Changed, Job, Outcome, View, digest
from sim_process import Peer

GOAL = {
    "FetchReach-v4": "Move the robot hand to the target position.",
    "FetchPush-v4": "Push the block to the target on the table. Align behind it before pushing.",
    "FetchPickAndPlace-v4": "Pick up the block and place it at the target using the gripper.",
}


class Pool:
    """At most one retained simulator per worker, always reset before use."""
    def __init__(self, peers, retain, affinity):
        self.idle = {p: None for p in peers}
        self.retain = retain
        self.affinity = affinity
        self.wake = asyncio.Condition()
        self.failed = False

    @asynccontextmanager
    async def lease(self, identity):
        async with self.wake:
            await self.wake.wait_for(lambda: bool(self.idle) or self.failed)
            if self.failed:
                raise RuntimeError("Discard the simulator pool after a failed exchange")
            peer = next(iter(self.idle))
            if self.affinity:
                # Break ties in least-recently-used order.
                peer = min(self.idle, key=lambda p: (self.idle[p] != identity, self.idle[p] is not None))
            del self.idle[peer]
        ok = False
        try:
            yield peer
            ok = True
        finally:
            async with self.wake:
                if ok and not peer.failed:
                    self.idle[peer] = identity if self.retain else None
                else:
                    self.failed = True
                self.wake.notify_all()


@asynccontextmanager
async def fetch_pool(python, env, workers, *, retain=False, affinity=False):
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive simulator count")
    if affinity and not retain:
        raise ValueError("Affinity requires retention")
    peers = [Peer(os.fspath(python), dict(env), "fetch_server.py") for _ in range(workers)]
    try:
        yield Pool(peers, retain, affinity)
    finally:
        await asyncio.gather(*(p.shutdown() for p in peers))


def question(kind, tools, view, history):
    def coords(point):
        return str([round(x, 3) for x in point])

    block = "" if view["block"] is None else f"Block: {coords(view['block'])}\n"
    labels = "\n".join(f"{chr(65+i)}: {tool}" for i, tool in enumerate(tools))
    return (f"You control a simulated robot via tools. {GOAL[kind]}\n"
            "Choose the next skill. Hold still when already at the goal. "
            "Reply with only the letter of the tool.\n"
            f"Hand: {coords(view['hand'])}\n{block}Target: {coords(view['target'])}\n"
            f"Tools called so far: {history}\nAvailable tools:\n{labels}")


class FetchSession:
    def __init__(self, peer, info, select, log):
        self.peer, self.info, self.select, self.log = peer, info, select, log
        self.kind = info["kind"]
        self.history = []

    async def observe(self):
        frame = await self.peer.call("observe")
        prompt = question(self.kind, TOOLS[self.kind], frame, self.history)
        return View(digest([self.info, prompt, frame]), (prompt, frame))

    async def decide(self, view):
        prompt, frame = view.data
        tools = TOOLS[self.kind]
        index = await self.select(prompt, [base64.b64decode(frame["png"], validate=True)], len(tools))
        if type(index) is not int or not 0 <= index < len(tools):
            raise ValueError("Expected an index into the available tools")
        return dict(tool=tools[index])

    async def apply(self, view, action, deadline_ns):
        reply = await self.peer.call("apply", version=view.data[1]["version"], action=action,
                                     deadline_ns=deadline_ns)
        if "refused" in reply:
            return Changed(reply["refused"])
        self.history.append(action["tool"])
        self.log["calls"].append(dict(action=action, **reply))
        score = reply["moves"][-1]["success"] if reply["terminal"] else None
        return Outcome(digest(reply), score)


def fetch_job(pool, name, seed, select, *, side=224, log=None, max_age_ns=None, max_refresh=0,
              prepare=False):
    """Schedule a 50-step episode. The model receives no reward, seed or hidden state."""
    if (name not in TOOLS or type(seed) is not int or not 0 <= seed < 2**32
            or type(side) is not int or not 64 <= side <= 384):
        raise ValueError("Expected a Fetch task, seed and image size from 64 to 384")

    @asynccontextmanager
    async def open_session():
        ready = monotonic_ns()
        async with pool.lease((name, side)) as peer:
            acquired = monotonic_ns()
            info = await peer.call("open", kind=name, seed=seed, side=side, prepare=prepare)
            if (info["kind"], info["seed"]) != (name, seed):
                raise ValueError("Unexpected simulation")
            data = log if log is not None else {}
            data.update(hit=info.pop("hit"), start=info["version"], calls=[],
                        open_ns=monotonic_ns()-acquired, wait_ns=acquired-ready)
            try:
                yield FetchSession(peer, info, select, data)
            finally:
                if not peer.failed and await peer.call("close", retain=pool.retain) != {"closed": True}:
                    raise RuntimeError("Missing close receipt")

    identity = f"{name}/{side}" if pool.affinity else None
    return Job(f"{name}-{seed}", open_session, "fetch", HORIZON//STEPS, max_refresh, max_age_ns,
               reuse_key=identity)
