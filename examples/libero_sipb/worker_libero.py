"""RoboSched persistent-cmd LIBERO worker talking to GrootSIPB SHM server."""

from __future__ import annotations

import base64
import functools
import hashlib
import json
import os
import struct
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

if __name__ == "__main__" and os.environ.get("EXP_PRELOAD", "off") != "off":
    from preload import attach

    raise SystemExit(attach(Path(os.environ["EXP_SOCK_DIR"])))

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("LP_NUM_THREADS", "2")

if os.environ.get("MUJOCO_GL", "egl") == "egl" and "ROBOSCHED_GPU" in os.environ:
    os.environ["MUJOCO_EGL_DEVICE_ID"] = os.environ["ROBOSCHED_GPU"]


import numpy as np
import renderer
import sim_fast
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from robosched.backends.libero_boot import install_model_template
from robosched.core.occupancy import missed_starts
from robosched.serving.microbatch import MicroBatchPolicyClient
from robosched.serving.routing import RoutedClient
from robosched.worker import EpisodeContext, run_worker_loop


def _quat_xyzw_to_axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).ravel()
    w = float(np.clip(q[3], -1.0, 1.0))
    den = float(np.sqrt(max(0.0, 1.0 - w * w)))
    if den < 1e-8:
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * np.arccos(w)) / den).astype(np.float32)


class _CameraGate:
    """Skip offscreen camera rendering on non-replan physics substeps (0-pixel diff).

    Re-attaches after `env.reset()` because robosuite recreates `_observables` on hard resets.
    Preserves exact IEEE-754 `_time_since_last_sample` timing and `__modality__` via `functools.wraps`.
    """

    def __init__(self, image_size: int) -> None:
        self.enabled = True
        self._dummy = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        self.frames = 0
        self.camera_s = 0.0
        self._wrapped_ids: set[int] = set()

    def attach(self, inner_env: Any) -> None:
        obs_map = getattr(inner_env, "_observables", {})
        for cam_key in ("agentview_image", "robot0_eye_in_hand_image"):
            ob = obs_map.get(cam_key)
            if ob is None or not hasattr(ob, "_sensor"):
                continue
            oid = id(ob)
            if oid in self._wrapped_ids and getattr(
                ob._sensor, "_robosched_gated", False
            ):
                continue
            orig_sensor = ob._sensor

            def _make_wrapped(fn):
                @functools.wraps(fn)
                def _wrapped(obs_cache):
                    if not self.enabled:
                        return self._dummy
                    t0 = time.perf_counter()
                    image = fn(obs_cache)
                    self.camera_s += time.perf_counter() - t0
                    self.frames += 1
                    return image

                _wrapped._robosched_gated = True  # type: ignore[attr-defined]
                return _wrapped

            ob._sensor = _make_wrapped(orig_sensor)
            self._wrapped_ids.add(oid)


class _TaskSlot:
    def __init__(
        self,
        task_id: int,
        env: Any,
        init_states: Any,
        lang: str,
        clean_soft_reset: bool,
        chunk_camera: bool,
        image_size: int,
    ) -> None:
        self.task_id = task_id
        self.group = f"task-{task_id:04d}"
        self.env = env
        self.init_states = init_states
        self.lang = lang
        self.clean_soft_reset = clean_soft_reset
        self.visibility = None
        self.gate = _CameraGate(image_size) if chunk_camera else None
        self.model_snap: dict[str, Any] | None = None
        self.init_gripper: np.ndarray | None = None

        if clean_soft_reset:
            sim_fast.check_versions()
            if _STATE["single_build"] and self.gate is not None:
                self.gate.attach(env.env)
                self.gate.enabled = False
            env.seed(0)
            with sim_fast.capture_initial_model(not _STATE["single_build"]):
                env.reset()
            inner = env.env
            self.model_snap = vars(inner.sim).pop("robosched_initial_model")
            self.init_gripper = inner.robots[0].gripper.current_action.copy()
            inner.hard_reset = False
            if self.gate is not None:
                self.gate.attach(inner)

        self.control = None
        self.advance = (
            sim_fast.make_step(env, _OBS_HASH_FIELDS)
            if _STATE.get("fast_physics") else env.step
        )

    def step(self, action):
        if self.control is not None:
            return self.control.step(self.advance, action)
        return self.advance(action)

    def control_stats(self):
        return self.control.stats() if self.control is not None else {}

    def reset_for_episode(self, ep_idx: int) -> dict[str, Any]:
        if _STATE.get("cull_meshes") and self.visibility is None:
            # With scene preload the real graphics context belongs to a child.
            import mujoco
            from visibility import VisibleMeshes

            sim_fast.check_versions()
            if os.environ.get("EXP_PASS_LIBRARY") and "pass_renderer" not in _STATE:
                from mesa_pass import MesaPass

                _STATE["pass_renderer"] = MesaPass(
                    os.environ["EXP_PASS_LIBRARY"], os.environ["EXP_PASS_SHA256"], mujoco,
                    sampled=os.environ.get("EXP_SAMPLE_CULL") == "1")
            self.visibility = VisibleMeshes(self.env.env.sim._render_context_offscreen, mujoco,
                                            _STATE.get("pass_renderer"))
        if self.gate is not None:
            # No policy consumes reset frames when the settling phase
            # produces the first observation. Never skip an actual query.
            self.gate.enabled = _STATE["settle_steps"] == 0 or _STATE["reset_frames"]
        if self.clean_soft_reset:
            inner = self.env.env
            model = inner.sim.model._model
            assert self.model_snap is not None and self.init_gripper is not None
            for k, orig in self.model_snap.items():
                cur = getattr(model, k, None)
                if not isinstance(cur, np.ndarray) or not cur.flags.writeable:
                    raise RuntimeError(f"Cannot restore {k} on reset")
                # Distinguish signed zero as well as finite numeric changes.
                if not np.array_equal(cur.ravel().view(np.uint8), orig.ravel().view(np.uint8)):
                    np.copyto(cur, orig)
            inner.robots[0].gripper.current_action = self.init_gripper.copy()
            inner.sim.data.qacc_warmstart[:] = 0.0
            inner.sim.data.ctrl[:] = 0.0
            inner.hard_reset = False
        self.env.seed(ep_idx)
        if self.clean_soft_reset:
            sim_fast.restore_solver(self.env)
        else:
            self.env.reset()
        obs = self.env.set_init_state(self.init_states[ep_idx])
        if _STATE.get("controller") == "fused":
            if not _STATE.get("fast_physics") or not self.clean_soft_reset:
                raise RuntimeError("Shared control reads need persistent fast stepping")
            import mujoco
            from control_reads import SharedReads

            inner = self.env.env
            self.control = SharedReads(inner.robots[0], inner.sim, mujoco)
        if self.gate is not None:
            self.gate.attach(self.env.env)
        return obs

    def close(self) -> None:
        renderer.activate(self.env)
        if _STATE["remote_render"]:
            self.env.env.sim._render_context_offscreen.close()
        self.env.close()


_STATE: dict[str, Any] = {}


def _policy_path(lane=None) -> Path:
    gpu_id = os.environ.get("ROBOSCHED_GPU", "0")
    if lane is None:
        lane = int(os.environ["ROBOSCHED_WORKER_ID"]) % int(os.environ.get("EXP_REPLICAS", "1"))
    return Path(os.environ["EXP_SOCK_DIR"]) / f"groot_gpu{gpu_id}_r{lane}.sock"


@functools.lru_cache(maxsize=1)
def _runtime():
    """Collect once in the worker, after its first camera observation."""
    import mujoco

    info = {"mujoco": mujoco.mj_versionString(), "numpy": np.__version__}
    if not _STATE["remote_render"]:
        from OpenGL import GL

        for name in ("GL_RENDERER", "GL_VENDOR", "GL_VERSION"):
            value = GL.glGetString(getattr(GL, name))
            if not value:
                raise RuntimeError(f"No current rendering context for {name}")
            info[name] = value.decode("utf-8", "replace")
    return info


def _setup() -> None:
    remote_render = int(os.environ.get("EXP_RENDER_BATCH", "0")) > 0
    if not remote_render:
        renderer.configure_worker()
    suite_name = os.environ.get("EXP_SUITE", "libero_goal")
    sock_dir = Path(os.environ["EXP_SOCK_DIR"])
    if suite_name not in {"libero_goal", "libero_spatial", "libero_object", "libero_10", "libero_all"}:
        raise ValueError("Unsupported LIBERO suite")
    if os.environ.get("EXP_SHARE_MODELS") == "1":
        _STATE["models"] = sim_fast.install_sweep_models(sock_dir)
    elif (os.environ.get("ROBOSCHED_LIBERO_MJCF_CACHE") == "1"
          and os.environ.get("EXP_CLEAN_SOFT_RESET", "1") == "1"):
        _STATE["mjcf"] = install_model_template()
    bddl_root = Path(get_libero_path("bddl_files"))
    if os.environ.get("EXP_SHARED_CATALOG") == "1":
        from catalog import receive

        tasks, init_states_cache = receive(sock_dir)
    else:
        from libero.libero import benchmark

        suite_obj = benchmark.get_benchmark_dict()[suite_name]()
        tasks = [suite_obj.get_task(i) for i in range(suite_obj.n_tasks)]
        init_states_cache = {
            i: suite_obj.get_task_init_states(i) for i in range(len(tasks))
        }
    name_to_tid = {task.name: i for i, task in enumerate(tasks)}
    mixed = suite_name == "libero_all"
    groups = [f"{task.problem_folder}/task-{task.local_id:04d}" if mixed else f"task-{i:04d}"
              for i, task in enumerate(tasks)]
    if len(set(groups)) != len(tasks):
        raise ValueError("Duplicate tasks in the evaluation catalog")

    clean_soft_reset = os.environ.get("EXP_CLEAN_SOFT_RESET", "1") == "1"
    chunk_camera = os.environ.get("EXP_CHUNK_CAMERA", "1") == "1"
    cache_size = int(
        os.environ.get("EXP_ENV_CACHE_SIZE", "10" if clean_soft_reset else "1")
    )
    image_size = int(os.environ.get("EXP_IMAGE_SIZE", "224"))
    replan_steps = int(os.environ.get("EXP_REPLAN_STEPS", "8"))
    max_steps = int(os.environ.get("EXP_MAX_STEPS", "300"))
    settle_steps = int(os.environ.get("EXP_SETTLE_STEPS", "10"))
    layouts = None
    if os.environ.get("EXP_REUSE_LAYOUTS") == "1":
        if not clean_soft_reset or os.environ.get("EXP_SINGLE_BUILD") != "1":
            raise ValueError("Layout reuse requires a persistent clean simulator")
        layouts = sim_fast.TabletopLayouts(tasks, bddl_root, suite_name)

    _STATE.update(
        suite_name=suite_name,
        remote_render=remote_render,
        layouts=layouts,
        tasks=tasks,
        single_build=os.environ.get("EXP_SINGLE_BUILD") == "1",
        fast_physics=os.environ.get("EXP_FAST_PHYSICS") == "1",
        controller=os.environ.get("EXP_CONTROLLER", "stock"),
        cull_meshes=os.environ.get("EXP_CULL_MESHES") == "1",
        bddl_root=bddl_root,
        name_to_tid=name_to_tid,
        groups=groups,
        group_index={k: i for i, k in enumerate(groups)},
        suite_limits=json.loads(os.environ.get("EXP_SUITE_LIMITS", "{}")),
        init_states_cache=init_states_cache,
        client=None,
        socket_path=_policy_path(),
        clean_soft_reset=clean_soft_reset,
        chunk_camera=chunk_camera,
        cache_size=max(1, cache_size),
        image_size=image_size,
        replan_steps=replan_steps,
        max_steps=max_steps,
        settle_steps=settle_steps,
        reset_frames=os.environ.get("EXP_RESET_FRAMES") == "1",
        env_lru=OrderedDict(),
        dormant={},
        active_ckpt_path=None,
    )


def _teardown() -> None:
    lru = _STATE.get("env_lru")
    if lru:
        for slot in lru.values():
            slot.close()
        lru.clear()
    client = _STATE.get("client")
    if client is not None:
        client.close()


def _connect() -> MicroBatchPolicyClient | RoutedClient:
    client = _STATE["client"]
    if client is None and os.environ.get("EXP_ROUTING") == "finish":
        # Open reservations here, never in the parent of a preloaded worker.
        client = RoutedClient(
            Path(os.environ["EXP_SOCK_DIR"]) / "routes",
            [_policy_path(i) for i in range(int(os.environ["EXP_REPLICAS"]))],
            int(os.environ["ROBOSCHED_WORKER_ID"]), os.environ["EXP_INITIAL_CHECKPOINT"],
            float(os.environ["EXP_WAIT_MS"]) / 1000.0, float(os.environ["EXP_STARTUP_TIMEOUT_S"]),
        )
        _STATE["client"] = client
    if client is None:
        deadline = time.monotonic() + float(os.environ.get("EXP_STARTUP_TIMEOUT_S", "180"))
        path = _STATE["socket_path"]
        while True:
            try:
                client = MicroBatchPolicyClient(path, timeout_s=180.0)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if (path.parent / "failed").exists():
                    raise RuntimeError("Policy server exited during startup")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Policy socket not ready: {path}") from None
                time.sleep(0.025)
        _STATE["client"] = client
    return client


def _load_ckpt(checkpoint_id: str, checkpoint_path: str | None) -> None:
    if not checkpoint_path:
        return
    if checkpoint_path == _STATE.get("active_ckpt_path"):
        return
    if _STATE["client"] is None:
        # Imports, scene construction and settling can overlap the first
        # model load. Only this adapter's *initial* path may be deferred.
        if checkpoint_path == os.environ.get("EXP_INITIAL_CHECKPOINT"):
            _STATE["active_ckpt_path"] = checkpoint_path
            return
        _connect()
    resp = _STATE["client"].reload_checkpoint(checkpoint_path)
    if not resp.get("ok"):
        raise RuntimeError(f"Policy reload failed for {checkpoint_id}: {resp}")
    _STATE["active_ckpt_path"] = checkpoint_path


def _resolve_tid(task_str: str) -> int:
    s = str(task_str).strip()
    if s.startswith("task-"):
        return int(s.split("-", 1)[1])
    if s.isdigit():
        return int(s)
    name_to_tid = _STATE["name_to_tid"]
    if s in name_to_tid:
        return int(name_to_tid[s])
    raise ValueError(f"Unknown LIBERO task identifier: {task_str!r}")


def _get_slot(tid: int) -> tuple[_TaskSlot, bool]:
    lru = _STATE["env_lru"]
    layouts = _STATE["layouts"]
    key = layouts.keys[tid] if layouts else tid
    _STATE["rebound"] = False
    if not _STATE["clean_soft_reset"]:
        # Native reference: a new environment for every episode. A hard
        # reset on the *same* Python object accumulates property samplers
        # for drawers and switches, making results depend on worker order.
        while lru:
            lru.popitem(last=False)[1].close()
    if key in _STATE["dormant"]:
        while len(lru) >= _STATE["cache_size"]:
            lru.popitem(last=False)[1].close()
        slot = _STATE["dormant"].pop(key)
        sim = slot.env.env.sim
        begin = time.monotonic()
        sim._render_context_offscreen.materialize(sim)
        _STATE["materialize_s"] = time.monotonic() - begin
        lru[key] = slot
    if key in lru:
        lru.move_to_end(key)
        slot = lru[key]
        renderer.activate(slot.env)
        if slot.task_id != tid:
            layouts.bind(slot, tid, _STATE["init_states_cache"][tid], _STATE["tasks"][tid].language)
            _STATE["rebound"] = True
        return slot, False
    while len(lru) >= _STATE["cache_size"]:
        _, old = lru.popitem(last=False)
        old.close()
    task = _STATE["tasks"][tid]
    bddl_file = str(_STATE["bddl_root"] / task.problem_folder / task.bddl_file)
    img_sz = _STATE["image_size"]
    # Constructor draws must not inherit the preceding episode's generator.
    # The actual reset still gets the requested initial-state index.
    import random

    np.random.seed(0)
    random.seed(0)
    with renderer.creation_options(remote=_STATE["remote_render"]), sim_fast.capture_initial_model(
        _STATE["clean_soft_reset"] and _STATE["single_build"]
    ):
        env = OffScreenRenderEnv(
            hard_reset=not _STATE["single_build"],
            bddl_file_name=bddl_file,
            camera_heights=img_sz,
            camera_widths=img_sz,
        )
    if (not _STATE["remote_render"] and os.environ.get("EXP_RENDERER") == "egl"
            and not _STATE.get("egl_verified")):
        renderer.verify_current_gpu()
        _STATE["egl_verified"] = True
    lang = str(getattr(env, "language_instruction", "") or task.language)
    slot = _TaskSlot(
        tid,
        env,
        _STATE["init_states_cache"][tid],
        lang,
        clean_soft_reset=_STATE["clean_soft_reset"],
        chunk_camera=_STATE["chunk_camera"],
        image_size=img_sz,
    )
    lru[key] = slot
    return slot, True


def _cache_groups():
    layouts = _STATE["layouts"]
    names = _STATE["groups"]
    groups = []
    for key, slot in reversed(_STATE["env_lru"].items()):
        groups.append(slot.group)
        if layouts and slot.group == names[slot.task_id]:
            groups.extend(names[i] for i, k in enumerate(layouts.keys)
                          if k == key and i != slot.task_id)
    return groups


def _cache_hint():
    groups = _cache_groups()
    if _STATE["suite_name"] == "libero_all":
        return {"robosched_env_cache_v2": [[g.split("/", 1)[0], g] for g in groups]}
    return {"robosched_env_cache_v1": groups}


_OBS_HASH_FIELDS = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "robot0_joint_pos",
)


def _evaluate(ctx: EpisodeContext) -> dict[str, Any]:
    if not ctx.checkpoint or ctx.checkpoint != _STATE.get("active_ckpt_path"):
        raise RuntimeError("Episode checkpoint differs from the worker's active lease")

    t_ep0 = time.perf_counter()
    cpu_start_ns = time.process_time_ns()
    ep_idx = int(ctx.episode)
    suite_name = _STATE["suite_name"]
    if suite_name == "libero_all":
        suite_name = ctx.suite_id
        if (ctx.group_id != f"{suite_name}/{ctx.task}" or ctx.env_seed != ep_idx
                or ctx.max_steps != _STATE["suite_limits"][suite_name]):
            raise ValueError("Unexpected cross-suite lease, seed or horizon")
        tid = _STATE["group_index"][ctx.group_id]
        local_id = _STATE["tasks"][tid].local_id
    else:
        tid = local_id = _resolve_tid(ctx.task)
    replan_steps = _STATE["replan_steps"]
    max_steps = int(ctx.max_steps) if ctx.max_steps is not None else _STATE["max_steps"]
    settle_steps = _STATE["settle_steps"]

    t_rst0 = time.perf_counter()
    slot, env_created = _get_slot(tid)
    slot.group = ctx.group_id
    build_s = (time.perf_counter() - t_rst0) if env_created else 0.0
    obs = slot.reset_for_episode(ep_idx)
    t_reset_s = time.perf_counter() - t_rst0
    if slot.gate is not None:
        slot.gate.camera_s = 0.0
        slot.gate.frames = 0

    h_in = hashlib.sha256()
    h_act = hashlib.sha256()
    commands = bytearray() if os.environ.get("EXP_RECORD_ACTIONS") == "1" else None
    exchange = {"inputs": hashlib.sha256(), "chunks": hashlib.sha256()}
    if os.environ.get("EXP_AUDIT_MODEL_INPUTS") == "1":
        exchange["model_inputs"] = hashlib.sha256()
    state_audit = sim_fast.StateAudit(slot.env)

    t_settle0 = time.perf_counter()
    dummy_action = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    for s_i in range(settle_steps):
        if slot.gate is not None:
            slot.gate.enabled = s_i == settle_steps - 1
        obs, rew, done, _ = slot.step(dummy_action)
        state_audit.record(rew, done)
        if done or slot.env.env.done:
            raise RuntimeError("Episode terminated during settling before the first policy query")
    t_settle_s = time.perf_counter() - t_settle0

    ready_s = time.perf_counter()
    client = _connect()
    # A catalog offset may change when suites are combined. It must never
    # enter the model RNG stream, the language instruction or the state index.
    episode_key = f"{suite_name}/{local_id:02d}/{ep_idx:04d}"
    action_queue: list[np.ndarray] = []
    success = False
    cancelled = False
    steps = 0
    queries = 0
    t_policy_s = 0.0
    first_request_s = None
    first_reply_s = None
    waits = []
    batches = []
    service_times = []
    lanes = [0] * int(os.environ.get("EXP_REPLICAS", "1"))
    home = int(os.environ["ROBOSCHED_WORKER_ID"]) % len(lanes)
    last_lane = None
    changes = 0
    t_sim_s = 0.0
    use_slots = int(os.environ.get("EXP_SIM_SLOTS", "0")) > 0
    ranked = os.environ.get("EXP_BATCH_ORDER", "fifo") != "fifo"
    turn_limit = (max_steps + replan_steps - 1) // replan_steps
    queue_s = 0.0
    previous_reply = None
    missed = 0
    return_us = []

    for step_i in range(max_steps):
        if not action_queue:
            if ctx.is_cancelled():
                cancelled = True
                break
            ctx.report_progress(step_i, max_steps=max_steps)

            h_in.update(struct.pack("<Q", step_i))
            h_in.update(hashlib.sha256(slot.lang.encode("utf-8")).digest())
            for fname in _OBS_HASH_FIELDS:
                h_in.update(
                    hashlib.sha256(np.ascontiguousarray(obs[fname]).tobytes()).digest()
                )

            av = np.ascontiguousarray(
                obs["agentview_image"][::-1, ::-1], dtype=np.uint8
            )
            wr = np.ascontiguousarray(
                obs["robot0_eye_in_hand_image"][::-1, ::-1], dtype=np.uint8
            )
            st = np.concatenate(
                [
                    np.asarray(obs["robot0_eef_pos"], dtype=np.float32).ravel(),
                    _quat_xyzw_to_axisangle(obs["robot0_eef_quat"]),
                    np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).ravel()[
                        :2
                    ],
                ]
            )

            tp0 = time.perf_counter()
            if previous_reply is not None:
                gap = tp0 - previous_reply
                missed += missed_starts(gap, service_times[-1])
                return_us.append(round(1_000_000 * gap))
            if not queries:
                first_request_s = tp0
            progress = None
            if ranked:
                progress = (ctx.group_id, queries + 1, turn_limit, ctx.item_id)
            elif use_slots:
                progress = (ctx.group_id, queries + 1, turn_limit)
            resp = client.act(
                {
                    "state": st.tolist(),
                    "quat": np.asarray(obs["robot0_eef_quat"]).tolist(),
                    "prompt": slot.lang,
                    "episode_key": episode_key,
                    "step": step_i,
                },
                frames={"agentview": av, "wrist": wr},
                expected_checkpoint=ctx.checkpoint,
                sim_turn=progress,
                audit_exchange=True,
            )
            previous_reply = time.perf_counter()
            lane = resp.get("replica", home)
            lanes[lane] += 1
            changes += int(last_lane is not None and last_lane != lane)
            last_lane = lane
            waits.append(previous_reply - tp0)
            if use_slots:
                queue_s += resp["sim_wait_s"]
            if not queries:
                first_reply_s = tp0 + waits[-1]
            batches.append(int(resp["batch_size"]))
            service_times.append(float(resp["service_s"]))
            t_policy_s += waits[-1]
            queries += 1
            for name, stream in exchange.items():
                digest = resp["model_input"] if name == "model_inputs" else resp["exchange"][name]
                if not isinstance(digest, str) or len(digest) != 64:
                    raise ValueError("Missing or malformed policy audit")
                raw = bytes.fromhex(digest)
                if len(raw) != 32:
                    raise ValueError("Expected one SHA-256 digest")
                stream.update(raw)
            chunk = np.asarray(resp["action"], dtype=np.float32)
            if (chunk.ndim != 2 or chunk.shape[0] < replan_steps or chunk.shape[1] != 7
                    or not np.isfinite(chunk[:replan_steps]).all()):
                raise ValueError("Expected a complete finite LIBERO action chunk of width seven")
            action_queue = [chunk[k] for k in range(replan_steps)]

        act = action_queue.pop(0)
        command = np.ascontiguousarray(act, dtype=np.float32).tobytes()
        h_act.update(command)
        if commands is not None:
            commands.extend(command)
        if slot.gate is not None:
            # No policy observes a frame taken exactly at the episode horizon.
            slot.gate.enabled = not action_queue and step_i + 1 < max_steps

        ts0 = time.perf_counter()
        obs, rew, done, _ = slot.step(act.tolist())
        t_sim_s += time.perf_counter() - ts0
        state_audit.record(rew, done)
        steps += 1
        if done:
            success = True
            break
        if slot.env.env.done and steps < max_steps:
            raise RuntimeError("Unexpected simulator termination before the evaluation limit")

    if ((use_slots or ranked) and queries) or os.environ.get("EXP_CYCLE_WAIT") == "1":
        client.end_episode()
    elapsed_s = time.perf_counter() - t_ep0
    record_id = f"{ctx.item_id}-r0"
    # Feed the same accounting as the native worker to the v8 estimator.
    out: dict[str, Any] = {
        "record_id": record_id,
        "success": bool(success),
        "steps": max(1, steps),
        "max_steps": max_steps,
        "elapsed_s": round(elapsed_s, 4),
        "progress": 1.0 if success else round(steps / max(1, max_steps), 4),
        "metrics": {
            "queries": queries,
            "camera_s": round(slot.gate.camera_s, 6) if slot.gate else None,
            "camera_frames": slot.gate.frames if slot.gate else None,
            **(slot.visibility.take_stats() if slot.visibility else {}),
            **slot.control_stats(),
            **(_STATE["models"].take_stats() if "models" in _STATE else {}),
            "env_created": int(env_created),
            "layout_switch": int(_STATE["rebound"]),
            "context_setup_s": round(_STATE.pop("materialize_s", 0.0), 6),
            "build_s": round(build_s, 5),
            "reset_s": round(t_reset_s, 4),
            "settle_s": round(t_settle_s, 4),
            "policy_s": round(t_policy_s, 4),
            **({"sim_wait_s": round(queue_s, 8)} if use_slots else {}),
            "sim_s": round(t_sim_s, 4),
        },
        "metadata": {
            **({"robosched_resident": {"job": int(os.environ["EXP_RESIDENT_JOB"]), "pid": os.getpid()}}
               if "EXP_RESIDENT_JOB" in os.environ else {}),
            "robosched_cpus": sorted(os.sched_getaffinity(0)),
            "robosched_worker_cpu": {"nice": os.getpriority(os.PRIO_PROCESS, 0),
                                     "cpu_ns": time.process_time_ns() - cpu_start_ns},
            "robosched_runtime": _runtime(),
            "robosched_lp_threads": int(os.environ["LP_NUM_THREADS"]),
            "robosched_pass_sha256": getattr(_STATE.get("pass_renderer"), "digest", None),
            "robosched_bench_protocol": os.environ.get("EXP_BENCH_PROTOCOL_SHA256"),
            "robosched_clock": {"start": t_ep0, "ready": ready_s, "request": first_request_s,
                                "reply": first_reply_s, "end": t_ep0 + elapsed_s},
            **_cache_hint(),
            "elapsed_s": elapsed_s - build_s,
            "inference_wait_s": t_policy_s,
            "robosched_service": {
                "p10_s": sorted(waits)[(len(waits) - 1) // 10] if waits else 0,
                "queries": queries,
                "width": int(os.environ["EXP_BATCH_CAPACITY"]),
                "stride": replan_steps,
                "missed_starts": missed,
                "gap_count": max(0, queries - 1),
                "return_us": return_us,
                "service_s": sum(service_times) / max(queries, 1),
                "batch_equivalents": sum(1.0 / b for b in batches),
                "sim_s": t_sim_s,
                "settle_s": t_settle_s,
            },
            "robosched_sim": {
                "build_s": build_s,
                "reset_s": t_reset_s - build_s,
                "set_init_state_s": 0.0,
                "step_s": t_sim_s + t_settle_s,
                "step_calls": steps + settle_steps,
            },
            "robosched_integration_v1": {
                "samples": state_audit.count,
                "public_state_sha256": state_audit.public.hexdigest(),
            },
            "robosched_exchange_v1": {
                "requests": queries,
                **{name: stream.hexdigest() for name, stream in exchange.items()},
            },
            "robosched_routes_v1": {"requests": lanes, "changes": changes},
            **({"robosched_commands_v1": base64.b64encode(commands).decode("ascii")}
               if commands is not None else {}),
            "robosched_trajectory_v1": {
                record_id: {
                    "inputs": h_in.hexdigest(),
                    "actions": h_act.hexdigest(),
                    "states": state_audit.full.hexdigest(),
                }
            },
        },
    }
    if cancelled:
        out["cancelled"] = True
    return out


if __name__ == "__main__":
    run_worker_loop(
        _evaluate,
        load_ckpt_fn=_load_ckpt,
        setup_fn=_setup,
        teardown_fn=_teardown,
    )
