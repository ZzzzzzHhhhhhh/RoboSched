"""Bind robot tool sessions to isolated HexaShell simulator processes.

This adapter cannot connect to a physical robot. A process may serve a
second job after an acknowledged close. The default opens a fresh simulator.
"""
from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager

from robosched.agents import Changed, Job, Outcome, View, digest
from sim_process import Peer, Pool


@asynccontextmanager
async def simulators(python, env, count):
    if type(count) is not int or count < 1:
        raise ValueError("Expected a positive process count")
    peers = [Peer(os.fspath(python), dict(env), "hex_server.py") for _ in range(count)]
    try:
        yield Pool(peers, retain=True, affinity=True)
    finally:
        await asyncio.gather(*(peer.shutdown() for peer in peers))


class RobotSession:
    def __init__(self, peer, info, policy, cache, images, log):
        self.peer, self.info, self.policy = peer, info, policy
        self.cache, self.images, self.log = cache, images, log
        self.step = 0
        self.receipt = None

    async def observe(self):
        packet = await self.peer.call("observe", cache=self.cache, images=self.images)
        hit = packet.pop("hit")
        if packet["status"]["over"]:
            return Outcome(digest(packet), int(packet["status"]["success"]))
        self.log["hits"] += int(hit)
        token = digest([self.info, self.step, packet, self.receipt])
        return View(token, packet)

    async def decide(self, view):
        # Do not expose integration state, evaluator status, horizon or
        # reference actions to a live model.
        previous = None if self.receipt is None else self.receipt["steps"]
        return await self.policy(self.info["instruction"], dict(view.data["png"]), self.step, previous)

    async def apply(self, view, action, deadline_ns):
        reply = await self.peer.call("apply", version=view.data["version"], action=action,
                                     deadline_ns=deadline_ns)
        if "refused" in reply:
            return Changed(reply["refused"])
        self.receipt = reply
        self.step += 1
        self.log["moves"].append(reply)
        score = int(reply["status"]["success"]) if reply["status"]["over"] else None
        return Outcome(digest(reply), score)


def robot_job(pool, key, task, seed, policy, *, log=None, warm=False, cache=False,
              images=True, size=512, max_steps=64, max_refresh=0, max_age_ns=None):
    """Run a decision callback on live robot feedback. No ground truth is passed to it."""
    if not isinstance(task, str) or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid task or seed")
    if type(size) is not int or not 32 <= size <= 512:
        raise ValueError("Expected a side length from 32 to 512")
    if type(warm) is not bool or type(cache) is not bool or type(images) is not bool:
        raise ValueError("Warm, cache and images must be boolean flags")
    identity = (task, size) if warm else None

    @asynccontextmanager
    async def open_session():
        async with pool.lease(identity) as peer:
            info = await peer.call("open", task=task, seed=seed, size=size, warm=warm)
            if (info["task"], info["seed"]) != (task, seed):
                raise ValueError("Simulator opened an unexpected episode")
            data = log if log is not None else {}
            data.update(start=info["state"], moves=[], hits=0, reused=info.pop("reused"))
            try:
                yield RobotSession(peer, info, policy, cache, images, data)
            finally:
                if not peer.failed:
                    result = await peer.call("close")
                    if result != {"closed": True}:
                        raise RuntimeError("Did not receive a close receipt")

    return Job(key, open_session, "sim", max_steps, max_refresh, max_age_ns,
               reuse_key=digest(list(identity)) if warm else None)
