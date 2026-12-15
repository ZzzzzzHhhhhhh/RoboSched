"""Verify a fixed-action prefix against fresh LIBERO without a VLA or a GPU.

Two independent processes write one digest trace per initial state. Repeated
tasks and rebindings stress clean resets. Only policy-visible frames are
compared. Never infer policy throughput or closed-loop equivalence from this.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys

from bench import HORIZONS, simulation_settings
from compare import check_control
from robosched.backends.command import parse_task_list

OBS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
       "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos")


def cases(tasks, start, count):
    names = [f"task-{int(x):04d}" if x.isdigit() else x for x in parse_task_list(tasks)]
    if (len(names) != len(set(names)) or not set(names) <= {f"task-{i:04d}" for i in range(10)}
            or not 0 <= start < start + count <= 50):
        raise ValueError("Use distinct task ranges 0-9 and initial states within 0-49")
    return [(int(name[-4:]), i) for i in range(start, start + count) for name in names]


def first_difference(a, b):
    """Locate the first divergent step, including signed zero and an early stop."""
    for i, (left, right) in enumerate(zip(a, b)):
        delta = [k for k in sorted(left.keys() | right.keys())
                 if k not in left or k not in right or left[k] != right[k]]
        if delta:
            return dict(step=i, fields=delta)
    if len(a) != len(b):
        return dict(step=min(len(a), len(b)), fields=["length"])
    return None


def replay(env, prompt, step, gate, tid, index, count, chunk):
    import mujoco as mj
    import numpy as np

    def digest(value):
        arr = np.ascontiguousarray(value)
        h = hashlib.sha256(str((arr.dtype.str, arr.shape)).encode())
        h.update(arr.tobytes())
        return h.hexdigest()

    sim = env.env.sim
    flag = mj.mjtState.mjSTATE_INTEGRATION
    full = np.empty(mj.mj_stateSize(sim.model._model, flag), dtype=np.float64)

    def state():
        mj.mj_getState(sim.model._model, sim.data._data, full, flag)
        return dict(public=digest(env.get_sim_state()), integration=digest(full))

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Missing prompt")
    trace = [dict(prompt=prompt, **state())]
    rng = np.random.default_rng(1264 + index * 11 + tid)
    for i in range(10 + count):
        action = [0.] * 6 + [-1.] if i < 10 else rng.uniform(-.35, .35, 7).tolist()
        consume = i >= 9 and (i - 9) % chunk == 0 and i < 9 + count
        if gate is not None:
            gate.enabled = consume
        obs, reward, done, _ = step(action)
        if not math.isfinite(reward):
            raise ValueError("Invalid reward")
        event = dict(action=digest(action), reward=struct.pack("<d", reward).hex(),
                     done=bool(done), **state())
        if consume:
            event.update({name: digest(obs[name]) for name in OBS})
        trace.append(event)
        if i >= 10 and done:
            break
    return trace


def collect(out, suite, plan, native):
    import numpy as np

    mode = "native" if native else "candidate"
    common = plan["switches"]
    if native:
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        tasks = benchmark.get_benchmark_dict()[suite]()
    else:
        os.environ.update(EXP_SOCK_DIR=str(out), ROBOSCHED_WORKER_ID="0", EXP_SUITE=suite,
                          EXP_ENV_CACHE_SIZE="2", EXP_CLEAN_SOFT_RESET="1", EXP_SINGLE_BUILD="1",
                          EXP_REUSE_LAYOUTS=str(int(common["reuse_layouts"])),
                          EXP_FAST_PHYSICS=str(int(common["fast_physics"])),
                          EXP_CONTROLLER=plan.get("controller", "stock"),
                          EXP_CULL_MESHES=str(int(common["cull_meshes"])),
                          EXP_CHUNK_CAMERA="1", EXP_RESET_FRAMES="0", EXP_RENDERER="osmesa",
                          EXP_PASS_LIBRARY=plan["library"], EXP_PASS_SHA256=plan["pass_sha256"],
                          EXP_SAMPLE_CULL=str(int(plan.get("mesh_passes") == "sampled")))
        import worker_libero as worker

        worker._setup()

    try:
        with (out / f"{suite}.{mode}.jsonl").open("x") as output:
            for tid, index in plan["cases"]:
                if native:
                    task = tasks.get_task(tid)
                    initial = tasks.get_task_init_states(tid)[index]
                    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
                    random.seed(0)
                    np.random.seed(0)
                    env = OffScreenRenderEnv(bddl_file_name=str(bddl), hard_reset=True,
                                              camera_heights=224, camera_widths=224)
                    try:
                        env.seed(index)
                        env.reset()
                        env.set_init_state(initial)
                        trace = replay(env, env.language_instruction or task.language, env.step, None,
                                       tid, index, plan["steps"], plan["chunk"])
                    finally:
                        env.close()
                    stats = {}
                else:
                    slot, _ = worker._get_slot(tid)
                    slot.reset_for_episode(index)
                    trace = replay(slot.env, slot.lang, slot.step, slot.gate,
                                   tid, index, plan["steps"], plan["chunk"])
                    stats = slot.visibility.take_stats() if slot.visibility else {}
                    stats.update(slot.control_stats())
                row = dict(task=tid, episode=index, trace=trace, counters=stats)
                print(json.dumps(row, allow_nan=False, sort_keys=True), file=output, flush=True)
    finally:
        if not native:
            worker._teardown()


def audit(out, suite, plan):
    def read(mode):
        path = out / f"{suite}.{mode}.jsonl"
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        if [[x["task"], x["episode"]] for x in rows] != [list(case) for case in plan["cases"]]:
            raise ValueError(f"Incomplete or out-of-order data in {path}")
        for row in rows:
            trace = row["trace"]
            if not (12 <= len(trace) <= 11 + plan["steps"]) or (
                    len(trace) < 11 + plan["steps"] and not trace[-1]["done"]):
                raise ValueError(f"Partial trace in {path}")
            for i, event in enumerate(trace):
                expect = {"public", "integration"}
                expect.update({"prompt"} if not i else {"action", "done", "reward"})
                if i >= 10 and (i - 10) % plan["chunk"] == 0 and i < 10 + plan["steps"]:
                    expect.update(OBS)
                if (event.keys() != expect or (10 < i < len(trace)-1 and event["done"])):
                    raise ValueError(f"Incorrect fields or termination at step {i} in {path}")
                digests = expect - {"prompt", "reward", "done"}
                if any(not re.fullmatch("[a-f0-9]{64}", event[key])
                       or event[key] == hashlib.sha256(b"").hexdigest() for key in digests):
                    raise ValueError(f"Invalid digest at step {i} in {path}")
                if (i == 0 and not event["prompt"].strip()) or (i > 0 and (
                        type(event["done"]) is not bool
                        or not re.fullmatch("[a-f0-9]{16}", event["reward"])
                        or not math.isfinite(struct.unpack("<d", bytes.fromhex(event["reward"]))[0]))):
                    raise ValueError(f"Invalid initial prompt or step result at {i} in {path}")
        return rows

    total, failures, separate = 0, [], 0
    samples = {}
    if plan.get("mesh_passes") == "sampled":
        samples = dict(sample_views=0, tested_faces=0, submitted_faces=0)
    for ref, other in zip(read("native"), read("candidate")):
        check_control("stock", ref["counters"], len(ref["trace"]) - 1)
        check_control(plan.get("controller", "stock"), other["counters"], len(other["trace"]) - 1)
        total += 1
        separate += other["counters"].get("split_views", 0)
        for name in samples:
            value = other["counters"].get(name)
            if type(value) is not int or value < 0:
                raise ValueError(f"Missing or invalid {name} for sampled rendering")
            samples[name] += value
        diff = first_difference(ref["trace"], other["trace"])
        if diff:
            failures.append(dict(task=ref["task"], episode=ref["episode"], **diff))
    if samples and not (samples["sample_views"] and
                        0 < samples["submitted_faces"] <= samples["tested_faces"]):
        raise ValueError("The sampled renderer did not process any supported meshes")
    return dict(suite=suite, cases=total, matched=total-len(failures),
                split_views=separate, differences=failures, **samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", choices=(*HORIZONS, "libero_all"), default="libero_goal")
    parser.add_argument("--tasks", default="0-2")
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--chunk", type=int, choices=(5, 8), default=8)
    parser.add_argument("--lp-threads", type=int, default=2)
    parser.add_argument("--simulation", choices=("cached", "optimized"), default="optimized")
    parser.add_argument("--controller", choices=("stock", "fused"), default="stock")
    parser.add_argument("--pass-library", type=Path)
    parser.add_argument("--mesh-passes", choices=("combined", "separate", "sampled"))
    parser.add_argument("--_child", choices=("native", "candidate"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.out.resolve()
    suites = list(HORIZONS) if args.suite == "libero_all" else [args.suite]
    if not 1 <= args.steps <= min(HORIZONS[s] for s in suites) or args.lp_threads < 0:
        parser.error("Specify a valid prefix length and nonnegative LP thread count")
    if args.pass_library and args.simulation != "optimized":
        parser.error("The optional pass library requires optimized simulation")
    if args.controller == "fused" and args.simulation != "optimized":
        parser.error("Shared control reads require optimized simulation")
    mode = args.mesh_passes or ("separate" if args.pass_library else "combined")
    if (mode != "combined") != bool(args.pass_library):
        parser.error("Only separate and sampled rendering require --pass-library")
    if args._child:
        # Native code can only be named explicitly on the command line.
        plan = json.loads((out / f"{args.suite}.plan.json").read_text())
        if (plan["library"] != (str(args.pass_library.resolve(strict=True)) if args.pass_library else "")
                or plan["mesh_passes"] != mode or plan["controller"] != args.controller):
            raise ValueError("Unexpected renderer")
        collect(out, args.suite, plan, args._child == "native")
        return
    items = cases(args.tasks, args.episode_start, args.episodes)
    out.mkdir(parents=True, exist_ok=False)
    lib = args.pass_library.resolve(strict=True) if args.pass_library else None
    env = {k: v for k, v in os.environ.items() if not k.startswith("EXP_")}
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               LP_NUM_THREADS=str(args.lp_threads), CUDA_VISIBLE_DEVICES="",
               MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa")
    reports = []
    for suite in suites:
        plan = dict(cases=items, steps=args.steps, chunk=args.chunk, lp_threads=args.lp_threads,
                    mesh_passes=mode, controller=args.controller,
                    switches=simulation_settings(args.simulation, suite),
                    library=str(lib) if lib else "",
                    pass_sha256=hashlib.sha256(lib.read_bytes()).hexdigest() if lib else "")
        (out / f"{suite}.plan.json").write_text(json.dumps(plan, indent=2))
        for phase in ("native", "candidate"):
            cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--out", str(out),
                   "--suite", suite, "--_child", phase, "--mesh-passes", mode,
                   "--controller", args.controller]
            if lib:
                cmd.extend(["--pass-library", str(lib)])
            log = out / f"{suite}.{phase}.log"
            with log.open("x") as target:
                status = subprocess.run(cmd, env=env, stdout=target, stderr=subprocess.STDOUT)
            if status.returncode:
                raise RuntimeError(f"{phase} replay exited with {status.returncode}. See {log}")
        reports.append(audit(out, suite, plan))
        print(json.dumps(reports[-1]), flush=True)
    (out / "summary.json").write_text(json.dumps(reports, indent=2))
    if any(row["differences"] for row in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
