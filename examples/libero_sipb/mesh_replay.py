"""Compare two OSMesa paths in the same camera callback on a recorded rollout.

Only the trusted local simulator and the explicitly selected local renderer run.
The original actions stay fixed. Both render paths see the same MuJoCo data at
the sensor's actual sampling time. The reference observation is also checked
against the recording. A timing ratio describes paired draws only.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time

import replay
from compare import require
from robosched.core.assets import encode

CAMERAS = ("agentview", "robot0_eye_in_hand")
MODES = ("separate", "sampled")


def fingerprint():
    """Include exactly the local adapter scripts relevant to generating the comparison."""
    names = ("mesh_replay", "replay", "worker_libero", "sim_fast", "visibility", "mesa_pass", "control_reads")
    return {n: replay.digest(Path(__file__).with_name(n+".py").read_bytes()) for n in names}


def camera_order(episode, index, name):
    require(name in CAMERAS, "Expected a LIBERO camera")
    return (episode + index + CAMERAS.index(name)) % 2


class PairedViews:
    def __init__(self, slot, job):
        self.slot, self.job = slot, job
        self.env = slot.env.env
        self.get_sim_state = slot.env.get_sim_state
        self.index = 0
        self.frames = []
        self.step_number = None
        self.render = self.env.sim.render
        self.table = slot.visibility.table
        require(self.table is not None and "render" not in vars(self.env.sim),
                "Expected an unmodified simulator and the local indexed renderer")

    def draw(self, **opts):
        name = opts.get("camera_name")
        require(not opts.get("depth") and not opts.get("segmentation")
                and opts["width"] == opts["height"] == 224 and self.step_number is not None,
                "Unexpected camera request")
        first = camera_order(self.job["episode"], self.step_number // self.job["chunk"], name)
        images = {}
        measurements = {}
        visible = self.slot.visibility
        try:
            for number in (first, 1-first):
                arm = MODES[number]
                visible.table = self.table if number else None
                begin, process = time.perf_counter(), time.process_time()
                raw = self.render(**opts)
                cpu = time.process_time() - process
                elapsed = time.perf_counter() - begin
                require(raw.shape == (224, 224, 3) and raw.dtype.name == "uint8", "Expected RGB bytes")
                images[arm] = raw.copy()
                measurements[arm] = dict(seconds=elapsed, cpu_s=cpu, sha256=replay.digest(raw.tobytes()))
        finally:
            visible.table = self.table
        ref, test = images["separate"], images["sampled"]
        changed = int((ref != test).sum())
        if changed:
            import numpy as np
            y, x, c = map(int, np.argwhere(ref != test)[0])
            point = [y, x, c, int(ref[y, x, c]), int(test[y, x, c])]
        else:
            point = None
        self.frames.append(dict(camera=name, step=self.step_number, first=MODES[first], **measurements,
                                changed_bytes=changed, first_difference=point))
        return ref

    def step(self, action):
        # Calls 0..9 settle the scene. The image produced at call 9 is
        # consumed by policy query 0. Never use an unconsumed final image.
        k = self.index - 9
        self.index += 1
        self.slot.gate.enabled = (0 <= k < self.job["expected"]["steps"] and k % self.job["chunk"] == 0)
        self.step_number = k if self.slot.gate.enabled else None
        return self.slot.step(action)

    def collect(self):
        import mujoco as mj
        import numpy as np
        sim = self.env.sim
        flags = mj.mjtState.mjSTATE_INTEGRATION
        buf = np.empty(mj.mj_stateSize(sim.model._model, flags))

        def snapshot():
            mj.mj_getState(sim.model._model, sim.data._data, buf, flags)
            return buf.tobytes()

        sim.render = self.draw
        try:
            actual = replay.execute(self, self.slot.lang, self.job, snapshot)
        finally:
            del sim.render
        stats = self.slot.visibility.take_stats()
        return dict(key=self.job["key"], observed=actual, frames=self.frames, counters=stats)


def configure_child(suite):
    # _setup constructs a policy socket name even in a simulation-only replay.
    # No socket is opened. Do not rely on the launching agent's environment.
    os.environ.update(EXP_SUITE=suite, EXP_ENV_CACHE_SIZE="1", EXP_FAST_PHYSICS="1",
                      EXP_CONTROLLER="fused", EXP_CULL_MESHES="1", EXP_SAMPLE_CULL="1",
                      EXP_SINGLE_BUILD="1", EXP_CLEAN_SOFT_RESET="1", EXP_CHUNK_CAMERA="1",
                      EXP_SOCK_DIR="/tmp", ROBOSCHED_WORKER_ID="0")


def replay_task(group):
    """Use one task per fresh process and one clean simulation over its initial states."""
    # LIBERO prints task and data notices from the child process. Keep the
    # command's standard output parseable as a single verification report.
    with redirect_stdout(sys.stderr):
        return _execute_group(group)


def _execute_group(group):
    import worker_libero as worker

    suite, task = group[0]["suite"], group[0]["task"]
    require(all((j["suite"], j["task"]) == (suite, task) for j in group), "Different tasks in one replay")
    configure_child(suite)
    worker._setup()
    try:
        slot, _ = worker._get_slot(task)
        rows = []
        for job in group:
            slot.reset_for_episode(job["episode"])
            slot.visibility.take_stats()
            rows.append(PairedViews(slot, job).collect())
        return rows
    finally:
        worker._teardown()


def check_frame(row, job):
    step, name = row["step"], row["camera"]
    require(type(step) is int and 0 <= step < job["expected"]["steps"] and not step % job["chunk"]
            and row["first"] == MODES[camera_order(job["episode"], step // job["chunk"], name)],
            "Wrong view order or query")
    for mode in MODES:
        evidence = row[mode]
        digest = evidence["sha256"]
        require(type(digest) is str and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
                and all(type(evidence[k]) in (int, float) and math.isfinite(evidence[k]) and evidence[k] > 0
                        for k in ["seconds", "cpu_s"]), "Bad view receipt")
    n, first = row["changed_bytes"], row["first_difference"]
    require(type(n) is int and 0 <= n <= 224*224*3 and
            (not n) == (row["separate"]["sha256"] == row["sampled"]["sha256"]),
            "RGB count contradicts receipt")
    require(first is None if not n else
            isinstance(first, list) and len(first) == 5 and first[3] != first[4]
            and all(type(x) is int and 0 <= x < limit for x, limit in zip(first, [224, 224, 3, 256, 256])),
            "Invalid first difference")
    return step, name


def summary(jobs, rows):
    result = replay.compare_rows(jobs, rows)
    views, differences = [], []
    by_group = {}
    for r in rows:
        key = r["key"]
        j = jobs[key]
        needed = {(i, name) for i in range(0, j["expected"]["steps"], j["chunk"]) for name in CAMERAS}
        seen = [check_frame(t, j) for t in r["frames"]]
        require(len(seen) == len(needed) == 2*j["expected"]["queries"] and set(seen) == needed,
                f"Missing or repeated view for {key}")
        counters = r["counters"]
        require(all(type(v) is int and v >= 0 for v in counters.values())
                and 0 < counters["sample_views"] <= len(seen)
                and 0 < counters["submitted_faces"] <= counters["tested_faces"], "Missing mesh activity")
        for v in r["frames"]:
            views.append(v)
            by_group.setdefault((j["suite"], v["camera"]), []).append(v)
            if v["changed_bytes"]:
                differences.append(dict(key=key, **v))
    valid = not result["differences"] and not differences
    sections = []
    for (suite, camera), tickets in [(("all", "all"), views), *sorted(by_group.items())]:
        counts = dict(suite=suite, camera=camera, views=len(tickets),
                      different=sum(r["changed_bytes"] > 0 for r in tickets),
                      changed_bytes=sum(r["changed_bytes"] for r in tickets),
                      separate_first=sum(r["first"] == "separate" for r in tickets))
        for field in ("seconds", "cpu_s"):
            ref, alt = (math.fsum(r[k][field] for r in tickets) for k in MODES)
            counts.update({field+"_separate": ref, field+"_sampled": alt,
                           field+"_ratio": ref/alt if valid else None})
        sections.append(counts)
    return dict(**result, valid=valid, views=len(views), sections=sections, different_views=len(differences),
                first_differences=sorted(differences, key=lambda d: (d["key"], d["step"], d["camera"]))[:10])


def inspect(path, out):
    jobs, meta = replay.plan(path)
    manifest = (out / "source.json").read_bytes()
    identity = json.loads(manifest)
    require(identity["recording"] == meta, "Changed recording")
    evidence = (out / "views.jsonl").read_bytes()
    result = summary(jobs, [json.loads(r) for r in evidence.splitlines()])
    return dict(**result, source=replay.digest(manifest), evidence=hashlib.sha256(evidence).hexdigest())


def run(path, out, workers, threads, library):
    jobs, meta = replay.plan(path)
    guard = replay.prepare(jobs, meta, workers, threads)
    library = library.resolve(strict=True)
    code = replay.digest(library.read_bytes())
    os.environ.update(EXP_PASS_LIBRARY=str(library), EXP_PASS_SHA256=code,
                      TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    identity = dict(recording=meta, renderer=code, scripts=fingerprint(), workers=workers,
                    cpus=sorted(os.sched_getaffinity(0)), lp_threads=threads)
    out.mkdir(parents=True, exist_ok=False)
    (out / "source.json").write_bytes(encode(identity))
    by_task = {}
    for j in jobs.values():
        by_task.setdefault((j["suite"], j["task"]), []).append(j)
    groups = sorted(by_task.values(), key=lambda g: -sum(j["expected"]["steps"] for j in g))
    completed = 0
    with (out / "views.jsonl").open("xb") as log:
        with multiprocessing.get_context("spawn").Pool(min(workers, len(groups)), maxtasksperchild=1) as pool:
            for rows in pool.imap_unordered(replay_task, groups):
                for row in rows:
                    log.write(encode(row)+b"\n")
                log.flush()
                completed += len(rows)
                print(f"Recorded {completed}/{len(jobs)} episodes", file=sys.stderr, flush=True)
    guard.confirm()
    require(code == replay.digest(library.read_bytes()), "Renderer changed during replay")
    result = inspect(path, out)
    (out / "audit.json").write_bytes(encode(result))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--lp-threads", type=int, default=0)
    p.add_argument("--pass-library", type=Path)
    p.add_argument("--inspect", action="store_true")
    args = p.parse_args()
    if args.inspect:
        result = inspect(args.run, args.out)
        require(encode(result) == (args.out / "audit.json").read_bytes(), "Changed rendering report")
    else:
        if not args.pass_library:
            p.error("Pass a trusted, locally compiled --pass-library")
        with redirect_stdout(sys.stderr):
            result = run(args.run, args.out, args.workers, args.lp_threads, args.pass_library)
    print(json.dumps(result, sort_keys=True))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
