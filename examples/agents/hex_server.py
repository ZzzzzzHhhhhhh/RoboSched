"""Simulation only. A line protocol for a private HexaShell LIBERO-PRO instance.

Never evaluate a Python string or pass arbitrary operation names to the
harness. The peer is a trusted local process. No listening socket is opened.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import sys
from time import monotonic_ns


def fingerprint(blob):
    return hashlib.sha256(blob).hexdigest()


def number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("Expected a finite number")
    return float(x)


def triple(seq):
    if type(seq) is not list or len(seq) != 3:
        raise ValueError("Expected three numbers")
    return [number(v) for v in seq]


def tool(server, action):
    from hexashell.benches.pose import rotation_of
    import numpy as np

    if action["kind"] == "goto" and set(action) == {"kind", "angles", "target", "grip", "speed", "dry_run"}:
        if type(action["dry_run"]) is not bool:
            raise ValueError("Invalid dry run flag")
        pose = np.eye(4)
        pose[:3, :3] = rotation_of(*triple(action["angles"]))
        pose[:3, 3] = triple(action["target"])
        grip = None if action["grip"] is None else number(action["grip"])
        speed = None if action["speed"] is None else number(action["speed"])
        return server.op_goto(pose, grip=grip, speed=speed, dry_run=action["dry_run"])
    if action["kind"] == "gripper" and set(action) == {"kind", "opening"}:
        return server.op_gripper(number(action["opening"]))
    raise ValueError("Only typed simulated goto and gripper operations are supported")


def state(server):
    import mujoco as mj
    import numpy as np

    sim = server.sim
    flags = mj.mjtState.mjSTATE_INTEGRATION
    data = np.empty(mj.mj_stateSize(sim.model, flags))
    mj.mj_getState(sim.model, sim.data, data, flags)
    return fingerprint(data.tobytes())


def encode(rgb):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    # Third-party startup and simulation output may include native writes.
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    from hexashell.benches.libero.server import Server

    server = Server()
    active, revision, cached = False, 0, None
    try:
        for line in sys.stdin:
            req = json.loads(line)
            op = req["op"]
            if op == "quit":
                break
            if op == "open" and not active:
                server.warm = bool(req["warm"])
                if not server.warm and server.sim is not None:
                    server.op_close()
                previous = server.sim
                info = server.open(req["task"], req["seed"], size=req["size"])
                active, revision, cached = True, 0, None
                reply = dict(task=info["facts"]["task"], seed=info["facts"]["seed"],
                             instruction=info["facts"]["instruction"], state=state(server),
                             reused=server.sim is previous)
                del previous
            elif op == "close" and active:
                server.op_close()
                active, cached = False, None
                reply = dict(closed=True)
            elif not active:
                raise ValueError("The session is not active")
            elif op == "observe":
                version = [revision, state(server)]
                hit = req["cache"] and cached is not None and cached["version"] == version
                if not hit:
                    obs = server.op_observe(robot_mask=False)["obs"]
                    if state(server) != version[1]:
                        raise RuntimeError("The renderer changed the integration state")
                    cached = dict(version=version, step=obs["step"], status=server.status(),
                                  rgb={k: fingerprint(v.tobytes()) for k, v in obs["images"].items()},
                                  depth={k: fingerprint(v.tobytes()) for k, v in obs["depth"].items()},
                                  png={k: encode(v) for k, v in obs["images"].items()} if req["images"] else {})
                reply = dict(cached, hit=bool(hit))
            elif op == "apply":
                if req["version"] != [revision, state(server)]:
                    reply = dict(refused="changed")
                elif req["deadline_ns"] is not None and monotonic_ns() >= req["deadline_ns"]:
                    reply = dict(refused="expired")
                else:
                    motion = req["action"]
                    before = server.status()["step"]
                    result = tool(server, motion)
                    status = server.status()
                    # Only verified read-only probes preserve the cached view.
                    if not motion.get("dry_run") or before != status["step"]:
                        revision += 1
                        cached = None
                    reply = dict(state=state(server), status=status,
                                 steps=status["step"]-before, log=fingerprint(result["log"].tobytes()))
            else:
                raise ValueError("Invalid transition")
            print(json.dumps(reply, sort_keys=True, allow_nan=False), file=out)
    finally:
        server.warm = False
        if server.sim is not None:
            server.op_close()


if __name__ == "__main__":
    main()
