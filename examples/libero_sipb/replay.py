"""Validate a recorded policy run against fresh, unmodified LIBERO environments.

Only the simulator runs again. Check every consumed observation and command,
plus every public and integration state, reward, terminal flag and length.
Use the trusted LIBERO install on this host. Never load Python or weights
specified by the saved run. Use --inspect to recheck a copied evidence bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import platform
import random
import re
import struct
import sys
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from compare import decode_commands, read_run, require
from robosched.cli.pairs import audit_pairs
from robosched.core.assets import AssetGuard, encode

CAP = {"libero_goal": 300, "libero_spatial": 220, "libero_object": 280, "libero_10": 520}
FIELDS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
          "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def simulation_assets(suites):
    """The same names should be passed to bench.py via --asset NAME=PATH."""
    from libero.libero import config_file, get_libero_path

    paths = dict(worlds=Path(get_libero_path("assets")), config=Path(config_file))
    for name in sorted(suites):
        paths["init-" + name] = Path(get_libero_path("init_states")) / name
        paths["bddl-" + name] = Path(get_libero_path("bddl_files")) / name
    return paths


def plan(path):
    cfg, folder, queries, _ = read_run(path)
    proto = cfg["protocol"]
    require(cfg["args"].get("record_actions") and proto.get("assets_sha256")
            and proto["rendering"] == "osmesa" and proto["settle"] == 10
            and proto["size"] == 224 and proto["constructor_seed"] == 0
            and proto["reset_target"] == "libero-fresh-instance-hard-reset-v2"
            and proto["state_audit"] == "mjSTATE_INTEGRATION-v1"
            and proto["exchange_audit"] == "bidirectional-sha256-v1"
            and audit_pairs(folder, folder)["trajectory_verified"], "Need a complete audited recording")
    manifest = json.loads((folder / "manifest.json").read_text())
    results = {r["item_id"]: r["result"] for r in
               map(json.loads, (folder / "completed.jsonl").read_text().splitlines())}
    jobs = {}
    for item in manifest["items"]:
        key = item["item_id"]
        payload = item["payload"]
        task, ep = payload["task"], payload["episode"]
        suite = item["suite_id"] if proto["suite"] == "libero_all" else proto["suite"]
        require(suite in CAP and re.fullmatch(r"task-000[0-9]", task) and type(ep) is int and 0 <= ep < 50
                and ep == item["env_seed"], "Invalid LIBERO identity")
        record = results[key]["records"][0]
        require(record["max_steps"] == CAP[suite], "Unexpected episode limit")
        meta = results[key]["metadata"]
        trace = meta["robosched_trajectory_v1"][record["record_id"]]
        integ = meta["robosched_integration_v1"]
        expected = dict(queries=queries[key], success=record["success"], steps=record["steps"],
                        samples=integ["samples"], public=integ["public_state_sha256"],
                        requests=meta["robosched_exchange_v1"]["inputs"], **trace)
        jobs[key] = dict(key=key, suite=suite, task=int(task[-1]), episode=ep,
                         chunk=proto["horizon"], commands=meta["robosched_commands_v1"], expected=expected)
    require(jobs.keys() == queries.keys() and jobs, "Missing or duplicated work")
    suites = {j["suite"] for j in jobs.values()}
    files = json.loads((path / "assets.json").read_text())["files"]
    names = {"worlds", "config"} | {prefix+s for s in suites for prefix in ("init-", "bddl-")}
    require(names <= files.keys(), "Declare worlds, config, init-SUITE and bddl-SUITE via --asset")
    assets = {k: files[k] for k in names}
    meta = dict(format="stock-libero-v1", protocol=digest(encode(proto)), manifest=manifest["sha256"],
                tasks=digest(encode(jobs)), episodes=len(jobs), versions=proto["simulator_versions"],
                assets=digest(encode(dict(format="sha256-v1", files=assets))))
    return jobs, meta


def observation(stream, wire, obs, text, key, step):
    """Reconstruct both the pre-adapter bytes and the request seen at the socket."""
    import numpy as np

    stream.update(struct.pack("<Q", step))
    stream.update(hashlib.sha256(text.encode()).digest())
    for name in FIELDS:
        stream.update(hashlib.sha256(obs[name].tobytes(order="C")).digest())

    q = np.asarray(obs["robot0_eef_quat"], dtype=np.float64).reshape(4)
    w = min(1., max(-1., float(q[3])))
    sine = float(np.sqrt(max(0., 1 - w*w)))
    rotation = np.zeros(3) if sine < 1e-8 else (q[:3]*2*np.arccos(w))/sine
    vec = np.concatenate([np.ravel(obs["robot0_eef_pos"]), rotation,
                          np.ravel(obs["robot0_gripper_qpos"])[:2]]).astype(np.float32)
    header = dict(state=vec.tolist(), quat=obs["robot0_eef_quat"].tolist(),
                  prompt=text, episode_key=key, step=step)
    msg = hashlib.sha256(hashlib.sha256(encode(header)).digest())
    for name, field in zip(("agentview", "wrist"), FIELDS):
        a = obs[field]
        require(a.dtype == np.uint8 and a.shape == (224, 224, 3), "Unexpected RGB format")
        msg.update(hashlib.sha256(encode([name, list(a.shape), "uint8", a.nbytes])).digest())
        msg.update(np.flip(a, axis=(0, 1)).tobytes(order="C"))
    wire.update(msg.digest())


def execute(env, text, job, snapshot):
    """Run the stock step method for *every* action, including all settling frames."""
    expected = job["expected"]
    raw = decode_commands(job["commands"], expected["steps"], expected["actions"])
    key = "{suite}/{task:02d}/{episode:04d}".format(**job)
    state = hashlib.sha256(b"mjSTATE_INTEGRATION-v1")
    public = hashlib.sha256()
    inputs, actions, requests = (hashlib.sha256() for _ in range(3))

    def record(flags=b""):
        state.update(snapshot())
        public.update(env.get_sim_state().tobytes())
        for h in state, public:
            h.update(flags)

    def step(cmd):
        obs, reward, done, _ = env.step(cmd)
        require(math.isfinite(float(reward)), "Nonfinite LIBERO reward")
        record(struct.pack("<dd", float(reward), float(done)))
        return obs, bool(done)

    record()
    for _ in range(10):
        obs, done = step([0.]*6 + [-1.])
        require(not done and not env.env.done, "Episode terminated during settling")
    num = count = 0
    for i, command in enumerate(struct.iter_unpack("<7f", raw)):
        if i % job["chunk"] == 0:
            observation(inputs, requests, obs, text, key, i)
            num += 1
        actions.update(struct.pack("<7f", *command))
        obs, done = step(list(command))
        count += 1
        if done or env.env.done:
            break
    return dict(queries=num, steps=count, success=done, samples=11+count, public=public.hexdigest(),
                states=state.hexdigest(), inputs=inputs.hexdigest(), actions=actions.hexdigest(),
                requests=requests.hexdigest())


@lru_cache(maxsize=4)
def catalog(suite):
    from libero.libero import benchmark

    return benchmark.get_benchmark_dict()[suite]()


def native(job):
    import mujoco as mj
    import numpy as np
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    tasks = catalog(job["suite"])
    task = tasks.get_task(job["task"])
    initial = tasks.get_task_init_states(job["task"])[job["episode"]]
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    random.seed(0)
    np.random.seed(0)
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), hard_reset=True,
                             camera_heights=224, camera_widths=224)
    try:
        env.seed(job["episode"])
        env.reset()
        env.set_init_state(initial)
        sim = env.env.sim
        flags = mj.mjtState.mjSTATE_INTEGRATION
        buf = np.empty(mj.mj_stateSize(sim.model._model, flags), dtype=np.float64)

        def snapshot():
            mj.mj_getState(sim.model._model, sim.data._data, buf, flags)
            return buf.tobytes()

        result = execute(env, env.language_instruction or task.language, job, snapshot)
        return dict(key=job["key"], observed=result)
    finally:
        env.close()


def compare_rows(jobs, rows):
    pending = set(jobs)
    failed = []
    totals = dict(queries=0, steps=0, samples=0, success=0)
    for row in rows:
        key = row["key"]
        require(key in pending, "Repeated or unexpected replay")
        pending.remove(key)
        actual, expected = row["observed"], jobs[key]["expected"]
        require(actual.keys() == expected.keys(), f"Missing evidence for {key}")
        fields = sorted(k for k in expected if type(actual[k]) is not type(expected[k])
                        or actual[k] != expected[k])
        if fields:
            failed.append(dict(key=key, fields=fields))
        for k in totals:
            totals[k] += expected[k]
    require(not pending, "Incomplete replay")
    return dict(episodes=len(jobs), matched=len(jobs)-len(failed), differences=sorted(
                failed, key=lambda x: x["key"]), recorded=totals)


def inspect(path, out):
    jobs, meta = plan(path)
    require(json.loads((out / "source.json").read_text()) == meta, "Changed recording")
    rows = (out / "stock.jsonl").read_bytes()
    result = compare_rows(jobs, map(json.loads, rows.splitlines()))
    return dict(**result, source=digest(encode(meta)), evidence=digest(rows))


def prepare(jobs, meta, workers, threads):
    """Validate and configure a CPU-only replay before starting simulator children."""
    require(1 <= workers <= len(os.sched_getaffinity(0)) and threads >= 0
            and sys.byteorder == "little", "Invalid stock replay resources")
    os.environ.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", CUDA_VISIBLE_DEVICES="",
                      LP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS="1")
    for k in list(os.environ):
        if k.startswith(("ROBOSCHED_", "EXP_")):
            del os.environ[k]
    for pkg, version in meta["versions"].items():
        try:
            current = platform.python_version() if pkg == "python" else metadata.version(pkg)
        except metadata.PackageNotFoundError:
            current = None
        require(current == version, f"Simulator environment mismatch for {pkg}")
    guard = AssetGuard(simulation_assets({j["suite"] for j in jobs.values()}))
    require(guard.sha256 == meta["assets"], "Installed LIBERO data differ from recording")
    return guard


def run(path, out, workers, threads):
    jobs, meta = plan(path)
    guard = prepare(jobs, meta, workers, threads)
    out.mkdir(parents=True, exist_ok=False)
    (out / "source.json").write_bytes(encode(meta))
    # Longest known trajectories first. The policy has already run.
    work = sorted(jobs.values(), key=lambda j: -j["expected"]["steps"])
    with (out / "stock.jsonl").open("xb") as log:
        with multiprocessing.get_context("spawn").Pool(min(len(work), workers), maxtasksperchild=50) as pool:
            for row in pool.imap_unordered(native, work):
                log.write(encode(row)+b"\n")
                log.flush()
    guard.confirm()
    result = inspect(path, out)
    (out / "audit.json").write_bytes(encode(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lp-threads", type=int, default=0)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if args.inspect:
        data = inspect(args.run, args.out)
        require(data == json.loads((args.out / "audit.json").read_text()), "Changed replay summary")
    else:
        data = run(args.run, args.out, args.workers, args.lp_threads)
    print(json.dumps(data, sort_keys=True))
    if data["differences"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
