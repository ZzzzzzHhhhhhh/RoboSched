"""Private Gymnasium-Robotics worker with a small typed skill API.

Only the three registered simulation environments below are supported.
A decision dispatches ten standard control steps. The stock 50-step
TimeLimit and per-step reward are left in place, including after success.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sys
from time import monotonic_ns

TOOLS = {
    "FetchReach-v4": ("reach_target", "raise_hand", "hold"),
    "FetchPush-v4": ("align_behind_block", "push_to_target", "raise_hand", "hold"),
    "FetchPickAndPlace-v4": ("hover_above_block", "lower_open_hand", "grasp",
                             "carry_to_target", "release", "hold"),
}
STEPS = 10
HORIZON = 50


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(obs):
    return {k: sha(v.tobytes()) for k, v in sorted(obs.items())}


def packet(image):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode()


def version(env, obs, step):
    import mujoco
    import numpy as np
    core = env.unwrapped
    flags = mujoco.mjtState.mjSTATE_INTEGRATION
    data = np.empty(mujoco.mj_stateSize(core.model, flags))
    mujoco.mj_getState(core.model, core.data, data, flags)
    return [step, sha(data.tobytes()), fingerprint(obs)]


def skill(name, obs):
    """Set a waypoint from the observation available at dispatch time."""
    import numpy as np
    arm = obs["observation"][:3]
    obj = obs["observation"][3:6]
    goal = obs["desired_goal"]
    if name == "hold":
        return arm, 0
    if name == "reach_target":
        return goal, 0
    if name == "raise_hand":
        return arm + [0, 0, .08], 0
    if name == "align_behind_block":
        delta = goal - obj
        delta[2] = 0
        direction = delta / max(1e-6, np.linalg.norm(delta))
        return obj - .075 * direction, 0
    if name == "push_to_target":
        return goal, 0
    if name == "hover_above_block":
        return obj + [0, 0, .08], 1
    if name == "lower_open_hand":
        return obj, 1
    if name == "grasp":
        return arm, -1
    if name == "carry_to_target":
        return goal, -1
    if name == "release":
        return arm, 1
    raise ValueError("Expected a supported simulated skill")


def main():
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    import gymnasium as gym
    import gymnasium_robotics
    import numpy as np

    gym.register_envs(gymnasium_robotics)
    env = None
    active = False
    retained = None
    try:
        for line in sys.stdin:
            req = json.loads(line)
            op = req["op"]
            if op == "open" and not active:
                kind, seed, side = req["kind"], req["seed"], req["side"]
                if (kind not in TOOLS or type(seed) is not int or not 0 <= seed < 2**32
                        or type(side) is not int or not 64 <= side <= 384):
                    raise ValueError("Bad Fetch configuration")
                hit = retained == (kind, side)
                if not hit:
                    if env is not None:
                        env.close()
                    env = gym.make(kind, render_mode="rgb_array", width=side, height=side)
                    if env.spec.max_episode_steps != HORIZON:
                        raise RuntimeError("Unexpected Fetch horizon")
                retained = None
                obs, _ = env.reset(seed=seed)
                steps, active, ended = 0, True, False
                starting = version(env, obs, steps)
                if req.get("prepare") and not hit:
                    # Optional Gymnasium 1.2.2 hook. Allocate the offscreen
                    # context without sampling a frame ahead of the gate.
                    env.unwrapped.mujoco_renderer._get_viewer("rgb_array")
                    if starting != version(env, obs, steps):
                        raise RuntimeError("Renderer allocation changed the simulation")
                reply = dict(kind=kind, seed=seed, hit=hit, version=starting)
            elif op == "close" and active:
                if req["retain"] is True:
                    retained = (kind, side)
                else:
                    env.close()
                    env = None
                active = False
                reply = dict(closed=True)
            elif not active or ended:
                raise ValueError("Inactive simulation")
            elif op == "observe":
                image = env.render()
                reply = dict(version=version(env, obs, steps), rgb=sha(image.tobytes()),
                             png=packet(image), hand=obs["observation"][:3].tolist(),
                             target=obs["desired_goal"].tolist(),
                             block=None if kind == "FetchReach-v4" else obs["observation"][3:6].tolist())
            elif op == "apply":
                action = req["action"]
                if set(action) != {"tool"} or action["tool"] not in TOOLS[kind]:
                    raise ValueError("Unsupported tool for this task")
                target, grip = skill(action["tool"], obs)
                if req["version"] != version(env, obs, steps):
                    reply = dict(refused="changed")
                elif req["deadline_ns"] is not None and monotonic_ns() >= req["deadline_ns"]:
                    reply = dict(refused="expired")
                else:
                    moves = []
                    for _ in range(STEPS):
                        delta = np.clip((target - obs["observation"][:3]) * 12, -1, 1)
                        control = np.array([*delta, grip], dtype=np.float32)
                        obs, reward, done, truncated, info = env.step(control)
                        steps += 1
                        ended = bool(done or truncated)
                        if done or ended != (steps == HORIZON):
                            raise RuntimeError("A Fetch episode must use its original 50-step horizon")
                        moves.append(dict(control=sha(control.tobytes()), version=version(env, obs, steps),
                                          reward=float(reward), success=int(info["is_success"]),
                                          terminated=bool(done), truncated=bool(truncated)))
                        if ended:
                            break
                    reply = dict(moves=moves, terminal=ended)
            else:
                raise ValueError("Invalid transition")
            print(json.dumps(reply, sort_keys=True, allow_nan=False), file=out)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
