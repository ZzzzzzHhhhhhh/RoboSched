"""Keep an independent process-local simulator cache for ordered jobs.

Only the sequence driver owns this private Linux pool. Each job still
creates its own policy socket, pipes, coordinator, leases and audit.
The parent has no GL state. It forks once before any worker starts GL.
"""
from __future__ import annotations

import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path

from preload import _IDS, check_parent, prepare

_JOB = ("EXP_SOCK_DIR", "EXP_BENCH_PROTOCOL_SHA256", "EXP_RESIDENT_JOB")


def atomic(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


def warm_start(node, results):
    """Keep the optional environment entry small, including on a large pool."""
    groups = [r["cache"] for r in results]
    raw = json.dumps(dict(node=node, workers=groups), separators=(",", ":"))
    return raw if len(raw) <= 65536 else ""


class ResidentPool(ExitStack):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.process = self.identity = self.output = None
        self.previous = []
        self.index = 0
        self.warm = 0

    def __enter__(self):
        self.root = Path(self.enter_context(tempfile.TemporaryDirectory(prefix="rs_sim_")))
        return super().__enter__()

    def start(self, command, env, out, width, gpu):
        if self.output is not None:
            raise RuntimeError("Previous simulator job was not drained")
        env["EXP_RESIDENT_ROOT"] = str(self.root)
        env["EXP_RESIDENT_JOB"] = str(self.index)
        job = {k: env[k] for k in _JOB}
        # Neither model nor simulator sees the preceding scheduler's state.
        fixed = {k: v for k, v in env.items() if k not in _JOB}
        identity = (command, fixed, width, gpu)
        if self.identity is not None and self.identity != identity:
            raise ValueError("Cannot change resident simulator settings, workers or devices")
        atomic(self.root / "job.json", job)
        if self.process is None:
            self.identity = identity
            log = self.enter_context((self.folder / "resident.log").open("x"))
            self.process = subprocess.Popen(
                [*command, str(width)], start_new_session=True, stdin=subprocess.PIPE,
                env=dict(env, CUDA_VISIBLE_DEVICES="", ROBOSCHED_GPU=str(gpu), ROBOSCHED_WORKER_ID="0"),
                stdout=log, stderr=subprocess.STDOUT,
            )
        if self.process.poll() is not None:
            raise RuntimeError("Resident simulator exited")
        self.output, self.width = out, width
        if self.previous:
            raw = warm_start(f"gpu{gpu}", self.previous)
            if raw:
                env["ROBOSCHED_WORKER_CACHE"] = raw
                self.warm = sum(bool(r["cache"]) for r in self.previous)
            else:
                self.warm = 0
        return self.process

    def drain(self):
        if self.output is None or self.process.poll() is not None:
            raise RuntimeError("No healthy simulator job to drain")
        base = json.loads((self.root / "ready.json").read_text())
        if self.index:
            base.update(scenes=0, catalog_indices=[], prepare_s=0.0, imports_s=0.0, parent_cpu_s=0.0)
        records = []
        for i in range(self.width):
            row = json.loads((self.root / f"worker{i}.json").read_text())
            if (row["job"] != self.index or row["worker"] != i or row["pid"] != base["pids"][i]
                    or (self.index and self.previous[i]["pid"] != row["pid"])):
                raise RuntimeError("Simulator job not drained by its original worker")
            records.append(row)
        cpu = base["parent_cpu_s"] + sum(r["cpu_s"] for r in records)
        base.update(children=self.width, failed=0, resident=self.index, workers=records,
                    warm_workers=self.warm, cpu_s=cpu)
        atomic(self.output / "pool.json", base)
        self.previous = records
        self.index += 1
        self.output = None
        return cpu

    def __exit__(self, kind, error, trace):
        proc = self.process
        try:
            if proc is not None:
                if kind is not None and proc.poll() is None:
                    stop_group(proc, signal.SIGTERM)
                proc.stdin.close()
                try:
                    code = proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    stop_group(proc, signal.SIGKILL)
                    proc.wait()
                    raise RuntimeError("Simulator shutdown timed out") from None
                if kind is None and (code or self.output is not None):
                    raise RuntimeError("Unfinished simulator job or unsuccessful shutdown")
        finally:
            super().__exit__(kind, error, trace)


def stop_group(proc, sig):
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def validate_request(root, config, worker, job):
    if (config.keys() != set(_IDS + _JOB)
            or any(not isinstance(v, str) for v in config.values())
            or config["ROBOSCHED_GPU"] != os.environ["ROBOSCHED_GPU"]
            or config["ROBOSCHED_WORKER_ID"] != str(worker)
            or config["EXP_RESIDENT_JOB"] != str(job)
            or {k: config[k] for k in _JOB} != json.loads((root / "job.json").read_text())):
        raise ValueError("Wrong worker, job or simulator session")


def execute(w, source, dest, log):
    """A broken pipe cannot be interpreted as a successful shutdown."""
    complete = False

    def commands():
        nonlocal complete
        for raw in source:
            if raw.strip() and json.loads(raw).get("cmd") == "shutdown":
                complete = True
            yield raw

    state = w._STATE
    state["socket_path"] = w._policy_path()
    state["active_ckpt_path"] = None
    if state["client"] is not None:
        raise RuntimeError("Policy client leaked across jobs")
    with redirect_stdout(log), redirect_stderr(log):
        try:
            w.run_worker_loop(w._evaluate, load_ckpt_fn=w._load_ckpt, stdin=commands(), stdout=dest)
        finally:
            if state["client"] is not None:
                state["client"].close()
            state["client"] = state["active_ckpt_path"] = None
    if not complete:
        raise RuntimeError("A simulator attachment ended before shutdown")


def serve_worker(root, w, worker):
    used = 0.0
    index = 0
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        pending = root / f"pending{worker}"
        listener.bind(str(pending))
        listener.listen(1)
        pending.replace(root / f"slot{worker}.sock")
        while True:
            # The owner closes the sole write end of stdin on normal exit.
            ready = select.select([0, listener], [], [])[0]
            if 0 in ready:
                break
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(5)
                raw, fds, flags, _ = socket.recv_fds(conn, 16384, 3)
                with ExitStack() as pipes:
                    for fd in fds:
                        pipes.callback(os.close, fd)
                    if len(fds) != 3 or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                        raise ValueError("Invalid pipe attachment")
                    cfg = json.loads(raw)
                    validate_request(root, cfg, worker, index)
                    os.environ.update(cfg)
                    streams = [pipes.enter_context(open(fd, mode, closefd=False, buffering=1))
                               for fd, mode in zip(fds, ("r", "w", "w"))]
                    execute(w, *streams)
                total = time.process_time()
                groups = w._cache_groups()
                if w._STATE["suite_name"] == "libero_all":
                    hints = [[name.split("/", 1)[0], name] for name in groups]
                else:
                    hints = [[w._STATE["suite_name"], name] for name in groups]
                atomic(root / f"worker{worker}.json", dict(
                    worker=worker, pid=os.getpid(), job=index, cpu_s=total-used, cache=hints,
                ))
                used = total
                index += 1
                conn.sendall(b"0")
    w._teardown()


def serve(root, width):
    mode = os.environ["EXP_PRELOAD"]
    w, summary = prepare(mode, Path(os.environ["EXP_SOCK_DIR"]))
    if mode == "imports":
        w._setup()
    elif mode == "layouts":
        w._STATE["dormant"] = dict(w._STATE["env_lru"])
        w._STATE["env_lru"].clear()
    else:
        raise ValueError("Expected a CPU-only imports or layouts preload")
    check_parent()
    sys.stdout.flush()
    sys.stderr.flush()
    children = []
    try:
        for i in range(width):
            pid = os.fork()
            if not pid:
                try:
                    serve_worker(root, w, i)
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
            children.append(pid)
        atomic(root / "ready.json", dict(summary, pids=children, parent_cpu_s=time.process_time()))
        while children:
            pid, status = os.wait()
            children.remove(pid)
            if status or not select.select([0], [], [], 0)[0]:
                raise RuntimeError(f"Simulator {pid} exited unexpectedly")
    finally:
        if children:
            (root / "failed").touch()
            for pid in children:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.waitpid(pid, 0)


if __name__ == "__main__":
    serve(Path(os.environ["EXP_RESIDENT_ROOT"]), int(sys.argv[1]))
