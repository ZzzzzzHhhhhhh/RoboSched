#!/usr/bin/env python3
"""Portable SAPIEN 3 / RoboTwin 2.0 persistent worker for RoboSched (`--backend persistent-cmd`).

Demonstrates how RoboSched accelerates GPU-rendered non-MuJoCo simulators without
hardcoded paths or modifying policy internals:
  1. Warm process-global SAPIEN 3 asset/shader cache reuse via `close_env(clear_cache=False)`
     (eliminates repeated cold URDF/shader/cuRobo setup while releasing per-episode scenes).
  2. Chunk-boundary multi-camera Vulkan observation gating (`--chunk-camera`), skipping
     redundant intermediate `get_obs()` renders during open-loop action chunk execution.
  3. POSIX shared-memory micro-batching via `MicroBatchPolicyClient` and
     auditing at policy requests and applied qpos action boundaries.

Example:
  export ROBOTWIN_ROOT=/path/to/RoboTwin
  robosched run --backend persistent-cmd \\
    --benchmark robotwin --suite demo_clean \\
    --tasks beat_block_hammer,lift_pot,adjust_bottle,click_bell --episodes 6 \\
    --cmd "python3 examples/robotwin_sapien_worker.py --sock /tmp/vla.sock --warm-reuse 1 --chunk-camera 1" \\
    --node gpu0:0:4:1 --policy cost_aware_rebalance --output-dir runs/robotwin_demo
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from pathlib import Path
from typing import Any

from robosched.serving.microbatch import MicroBatchPolicyClient
from robosched.worker import EpisodeContext, run_worker_loop


STATE_SCHEMA = "sapien-physx-and-poses-v1"


def _record_physics(digest, env, step: int, success: bool) -> None:
    """Record the exposed solver and entity poses, including at reset.

    pack_poses alone misses a velocity change at fixed pose. Success and
    counters alone cannot distinguish two failed episodes. Do not substitute
    either for PhysX when running a different version of SAPIEN.
    """
    scene = env.scene
    try:
        physics = scene.physx_system.pack()
        poses = scene.pack_poses()
    except (AttributeError, NotImplementedError) as exc:
        raise RuntimeError("RoboTwin auditing requires SAPIEN 3 PhysX and pose snapshots") from exc
    for data in (physics, poses):
        if not isinstance(data, (bytes, bytearray, memoryview)) or not len(data):
            raise ValueError("Missing or unsupported SAPIEN state snapshot")
    digest.record_state(STATE_SCHEMA, step, success, physics, poses)


def _action_chunk(values, width: int):
    """Reject missing, extra or nonfinite joints before sending qpos to PhysX."""
    import numpy as np

    chunk = np.asarray(values, dtype=np.float32)
    if chunk.ndim == 1:
        chunk = chunk[None, :]
    if (width <= 0 or chunk.ndim != 2 or not chunk.shape[0]
            or chunk.shape[1] != width or not np.isfinite(chunk).all()):
        raise ValueError(f"Expected nonempty finite qpos actions of width {width}, got {chunk.shape}")
    return chunk


def _load_task_config(robotwin_root: Path, task_config: str) -> dict[str, Any]:
    import yaml

    cfg_path = robotwin_root / "task_config" / f"{task_config}.yml"
    args = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    emb_cfg = yaml.safe_load(
        (robotwin_root / "task_config" / "_embodiment_config.yml").read_text(encoding="utf-8")
    )
    cam_cfg = yaml.safe_load(
        (robotwin_root / "task_config" / "_camera_config.yml").read_text(encoding="utf-8")
    )
    emb_types = args.get("embodiment", ["aloha-agilex"])
    left_emb = emb_types[0]
    right_emb = emb_types[1] if len(emb_types) > 1 else left_emb
    args["left_robot_file"] = str(robotwin_root / emb_cfg[left_emb]["file_path"])
    args["right_robot_file"] = str(robotwin_root / emb_cfg[right_emb]["file_path"])
    args["dual_arm_embodied"] = left_emb == right_emb
    args["left_embodiment_config"] = yaml.safe_load(
        (Path(args["left_robot_file"]) / "config.yml").read_text(encoding="utf-8")
    )
    args["right_embodiment_config"] = yaml.safe_load(
        (Path(args["right_robot_file"]) / "config.yml").read_text(encoding="utf-8")
    )
    cam = args.get("camera", {})
    head_type = cam.get("head_camera_type", "D435")
    wrist_type = cam.get("wrist_camera_type", "D435")
    args["head_camera_h"] = cam_cfg[head_type]["h"]
    args["head_camera_w"] = cam_cfg[head_type]["w"]
    args["wrist_camera_h"] = cam_cfg[wrist_type]["h"]
    args["wrist_camera_w"] = cam_cfg[wrist_type]["w"]
    args["eval_mode"] = True
    args["render_freq"] = 0
    args["save_data"] = False
    args["eval_video_log"] = False
    args["need_plan"] = False
    args["data_type"] = {
        "rgb": True,
        "third_view": False,
        "depth": False,
        "pointcloud": False,
        "endpose": True,
        "qpos": True,
        "mesh_segmentation": False,
        "actor_segmentation": False,
    }
    return args


def _instantiate_task(task_name: str):
    mod = importlib.import_module(f"envs.{task_name}")
    return getattr(mod, task_name)()


def _extract_images_and_state(obs: dict[str, Any]):
    import numpy as np

    cams = obs.get("observation", {})
    head = np.ascontiguousarray(cams["head_camera"]["rgb"], dtype=np.uint8)
    wrist_src = cams.get("right_camera") or cams.get("left_camera") or cams["head_camera"]
    wrist = np.ascontiguousarray(wrist_src["rgb"], dtype=np.uint8)
    joint = obs.get("joint_action", {})
    vec = joint.get("vector")
    if vec is None:
        vec = np.concatenate(
            [
                np.asarray(joint.get("left_arm", []), dtype=np.float32).ravel(),
                np.asarray([joint.get("left_gripper", 0.0)], dtype=np.float32).ravel(),
                np.asarray(joint.get("right_arm", []), dtype=np.float32).ravel(),
                np.asarray([joint.get("right_gripper", 0.0)], dtype=np.float32).ravel(),
            ]
        )
    state = np.asarray(vec, dtype=np.float32).ravel()
    return head, wrist, state


def main() -> None:
    ap = argparse.ArgumentParser(description="RoboSched SAPIEN 3 / RoboTwin 2.0 persistent worker.")
    ap.add_argument(
        "--robotwin-root",
        type=Path,
        default=Path(os.environ.get("ROBOTWIN_ROOT", ".")),
        help="Path to RoboTwin checkout (defaults to $ROBOTWIN_ROOT).",
    )
    ap.add_argument("--task-config", default="demo_clean")
    ap.add_argument("--sock", type=Path, required=True, help="Unix socket of MicroBatchPolicyServer.")
    ap.add_argument("--warm-reuse", type=int, choices=(0, 1), default=1)
    ap.add_argument("--chunk-camera", type=int, choices=(0, 1), default=1)
    ap.add_argument("--chunk-horizon", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--seed-base", type=int, default=100000)
    args = ap.parse_args()
    if min(args.max_steps, args.chunk_horizon) <= 0:
        ap.error("max-steps and chunk-horizon must be positive")

    robotwin_root = args.robotwin_root.resolve()
    args.sock = args.sock.resolve()
    if str(robotwin_root) not in sys.path:
        sys.path.insert(0, str(robotwin_root))
    os.chdir(robotwin_root)

    base_cfg = _load_task_config(robotwin_root, args.task_config)
    state: dict[str, Any] = {"client": None, "envs": {}}

    def setup() -> None:
        state["client"] = MicroBatchPolicyClient(args.sock, timeout_s=180.0)

    def teardown() -> None:
        for env in state["envs"].values():
            try:
                env.close_env(clear_cache=True)
            except Exception:
                pass
        state["envs"].clear()
        if state["client"] is not None:
            state["client"].close()
            state["client"] = None

    def load_ckpt(_checkpoint_id: str, checkpoint_path: str | None) -> None:
        if checkpoint_path and state["client"] is not None:
            state["client"].reload_checkpoint(checkpoint_path)

    def eval_episode(ctx: EpisodeContext) -> dict[str, Any]:
        task_name = str(ctx.task)
        ep_idx = int(ctx.episode)
        max_steps = int(args.max_steps if ctx.max_steps is None else ctx.max_steps)
        if max_steps <= 0:
            raise ValueError("Episode limit must be positive")
        seed = args.seed_base + ep_idx

        t_setup0 = time.perf_counter()
        env = state["envs"].get(task_name) if args.warm_reuse else None
        cold_init = env is None
        if cold_init:
            env = _instantiate_task(task_name)
            if args.warm_reuse:
                state["envs"][task_name] = env

        cfg = dict(base_cfg)
        cfg["task_name"] = task_name
        cfg["save_path"] = None
        env.setup_demo(now_ep_num=ep_idx, seed=seed, is_test=True, **cfg)
        setup_s = time.perf_counter() - t_setup0

        prompt = task_name.replace("_", " ")
        digest = ctx.trajectory_digest()
        obs_s = 0.0
        policy_s = 0.0
        sim_s = 0.0
        obs_calls = 0
        queries = 0
        steps_done = 0
        success = False
        cancelled = False

        try:
            if getattr(env, "step_lim", None) is not None:
                max_steps = min(max_steps, int(env.step_lim))
            if max_steps <= 0 or env.take_action_cnt != 0 or env.eval_success:
                raise ValueError("RoboTwin did not reset to an executable state")
            _record_physics(digest, env, 0, False)
            t0 = time.perf_counter()
            obs = env.get_obs()
            obs_s += time.perf_counter() - t0
            obs_calls += 1

            while steps_done < max_steps:
                if ctx.is_cancelled():
                    cancelled = True
                    break

                head, wrist, prop = _extract_images_and_state(obs)
                digest.record_input(head, wrist, prop, prompt, ctx.item_id, ctx.policy_seed, steps_done)

                t_pol0 = time.perf_counter()
                resp = state["client"].act(
                    {
                        "instruction": prompt,
                        "state": prop.tolist(),
                        "episode_id": ctx.item_id,
                        "step": steps_done,
                        "policy_seed": ctx.policy_seed,
                    },
                    frames={"agentview": head, "wrist": wrist},
                    expected_checkpoint=ctx.checkpoint,
                )
                policy_s += time.perf_counter() - t_pol0
                queries += 1

                raw_act = _action_chunk(resp["action"], prop.size)
                n_sub = min(args.chunk_horizon, raw_act.shape[0], max_steps - steps_done)

                for j in range(n_sub):
                    step_act = raw_act[j]
                    t_sim0 = time.perf_counter()
                    env.take_action(step_act.tolist(), action_type="qpos")
                    sim_s += time.perf_counter() - t_sim0
                    steps_done += 1
                    if env.take_action_cnt != steps_done:
                        raise RuntimeError("RoboTwin skipped or repeated an action")
                    digest.record_action(step_act)

                    need_obs = (not args.chunk_camera) or (j == n_sub - 1)
                    if need_obs:
                        t_obs0 = time.perf_counter()
                        obs = env.get_obs()
                        obs_s += time.perf_counter() - t_obs0
                        obs_calls += 1

                    done = bool(env.eval_success or env.check_success())
                    _record_physics(digest, env, steps_done, done)
                    if done:
                        success = True
                        break

                ctx.report_progress(steps_done, max_steps=max_steps)
                if success:
                    break
        finally:
            try:
                # Preserve process-global SAPIEN 3 asset/shader cache on warm reuse while
                # destroying the active scene so GPU memory does not grow across episodes.
                env.close_env(clear_cache=not bool(args.warm_reuse))
            except Exception:
                pass
            if not args.warm_reuse:
                state["envs"].pop(task_name, None)

        return {
            "success": success,
            "steps": max(1, steps_done),
            "max_steps": max_steps,
            "cancelled": cancelled,
            "metrics": {
                "cold_init": int(cold_init),
                "setup_s": round(setup_s, 4),
                "obs_s": round(obs_s, 4),
                "policy_s": round(policy_s, 4),
                "sim_s": round(sim_s, 4),
                "obs_calls": obs_calls,
                "queries": queries,
            },
            "metadata": digest.to_metadata({
                "robotwin_state_schema": STATE_SCHEMA,
                "robotwin_state_samples": steps_done + 1,
                "robotwin_seed": seed,
            }),
        }

    run_worker_loop(
        eval_episode,
        load_ckpt_fn=load_ckpt,
        setup_fn=setup,
        teardown_fn=teardown,
    )


if __name__ == "__main__":
    main()
