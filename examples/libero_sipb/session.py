"""Keep only the policy weights alive between fully drained benchmark jobs.

The parent has a private pipe to the child. Each job owns its socket, shared
memory mappings, collection statistics and timing trace. No external daemon
or network service is involved. A model change always needs a new session.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from robosched.serving.microbatch import MicroBatchPolicyServer


def policy_runtime():
    """Read the initialized device only. CPU fixtures need no CUDA import."""
    torch = sys.modules.get("torch")
    info = dict(python=platform.python_version())
    if torch is not None and torch.cuda.is_initialized():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        info.update(torch=str(torch.__version__), cuda=torch.version.cuda, name=props.name,
                    capability=[props.major, props.minor], devices=torch.cuda.device_count())
        uuid = getattr(props, "uuid", None)
        if uuid is not None:
            info["uuid"] = str(uuid)
    return info


def difference(current, previous):
    """Report counter deltas, excluding the previous job's requests and loads."""
    out = dict(current)
    for name in ("calls", "real_queries", "padded_slots", "prep_ms_total", "gpu_ms_total",
                 "decode_ms_total", "wait_ms_total", "overlapped_batches", "cold_head_loads",
                 "hot_head_swaps", "packed_images", "packed_batches", "interleaved_views", "direct_images",
                 "model_rows", "model_hash_s"):
        if name in current:
            out[name] = current[name] - previous.get(name, 0)
            if out[name] < 0:
                raise RuntimeError(f"Decreasing policy counter {name}")
    hist = {str(k): n for k, n in current["real_b_hist"].items()}
    for b, count in previous.get("real_b_hist", {}).items():
        hist[str(b)] = hist.get(str(b), 0) - count
    if (any(n < 0 for n in hist.values()) or sum(hist.values()) != out["calls"]
            or sum(int(b)*n for b, n in hist.items()) != out["real_queries"]
            or out["padded_slots"] + out["real_queries"] != out["canonical_b"]*out["calls"]):
        raise RuntimeError("Inconsistent batch history across job boundary")
    out["real_b_hist"] = {b: n for b, n in hist.items() if n}
    out["avg_real_b"] = out["real_queries"] / max(out["calls"], 1)
    if previous:
        out["boot_s"] = 0.0
    if out.get("reload_events"):
        raise RuntimeError("This session cannot switch checkpoint")
    return out


def serve_jobs(args, infer, summary, *, stream=None, server_type=MicroBatchPolicyServer, stages=None,
               select_layout=None, select_readers=None):
    """Child side. Only accept a new job after closing the previous socket."""
    stream = sys.stdin if stream is None else stream
    previous = {}
    policy_cpu = 0.0
    initial = str(args.initial_checkpoint.resolve())
    for index, line in enumerate(stream):
        job = json.loads(line)
        if job["index"] != index:
            raise ValueError("Out-of-order session job")
        output = Path(job["stats"])
        if output.exists():
            raise FileExistsError(output)
        ahead = job.get("input_stage", "serial")
        if ahead not in ("serial", "ahead") or (ahead == "ahead" and stages is None):
            raise ValueError("Unsupported input pipeline")
        layout = job.get("input_layout", "original")
        if select_layout:
            select_layout(layout)
        elif layout != "original":
            raise ValueError("This adapter cannot change its input layout")
        readers = job.get("tensor_readers", 1)
        if select_readers:
            select_readers(readers)
        elif readers != 1:
            raise ValueError("This adapter cannot parallelize tensor audits")

        def immutable(path):
            if path != initial:
                raise ValueError("Session checkpoint is immutable")

        srv = server_type(
            infer, socket_path=Path(job["socket"]), max_batch_size=args.canonical_b,
            max_wait_ms=job["wait_ms"], adaptive_wait=job["adaptive_wait"],
            service_wait=job["service_wait"], cycle_wait_ms=job["cycle_wait_ms"],
            period_wait_ms=job.get("period_wait_ms", 0.0),
            sim_slots=job["sim_slots"], sim_order=job["sim_order"],
            batch_order=job.get("batch_order", "fifo"), episode_count=job.get("episode_count", 0),
            **({"order_workers": job["order_workers"]} if job.get("order_workers") else {}),
            initial_checkpoint=initial, reload_fn=immutable, record_timing=True,
            **({"input_stages": stages} if ahead == "ahead" else {}),
        )
        srv.start()
        try:
            line = stream.readline()
            if not line:  # parent exited, close everything without publishing a result
                return
            if json.loads(line) != {"drain": index}:
                raise ValueError("Expected the end of this session job")
        finally:
            srv.stop()
        stats = srv.stats()
        current = summary()
        engine = difference(current, previous)
        previous = current
        if (stats["active_clients"] or stats["reloads"] or stats["current_checkpoint"] != initial
                or stats["requests"] != engine["real_queries"] or stats["batches"] != engine["calls"]):
            raise RuntimeError("Incomplete policy drain or crossed job boundary")
        now_cpu = time.process_time()
        data = dict(engine=engine, server=stats, cpus=sorted(os.sched_getaffinity(0)),
                    device=os.environ.get("CUDA_VISIBLE_DEVICES"), runtime=policy_runtime(),
                    session=dict(index=index, pid=os.getpid(), checkpoint=initial,
                                 policy_cpu_s=now_cpu - policy_cpu + engine.get("processor_child", {}).get("cpu_s", 0.)))
        policy_cpu = now_cpu
        temp = output.with_suffix(".pending")
        temp.write_text(json.dumps(data, allow_nan=False, indent=2))
        temp.replace(output)


def split_command(command):
    """Only the I/O paths and collection policy may vary within a service."""
    fixed = list(command)
    job = {}
    for flag, name in (("--sock", "socket"), ("--stats-out", "stats"),
                       ("--wait-ms", "wait_ms"), ("--cycle-wait-ms", "cycle_wait_ms"),
                       ("--period-wait-ms", "period_wait_ms")):
        if flag in ("--cycle-wait-ms", "--period-wait-ms") and flag not in fixed:
            job[name] = 0.0
            continue
        pos = fixed.index(flag)
        val = fixed[pos + 1]
        job[name] = float(val) if name.endswith("_ms") else val
        del fixed[pos:pos+2]
    for flag, name in (("--adaptive-wait", "adaptive_wait"), ("--service-wait", "service_wait")):
        job[name] = flag in fixed
        if job[name]:
            fixed.remove(flag)
    for flag, name, default in (("--sim-slots", "sim_slots", 0), ("--sim-order", "sim_order", "fcfs"),
                                ("--batch-order", "batch_order", "fifo"), ("--episode-count", "episode_count", 0),
                                ("--order-workers", "order_workers", 0)):
        job[name] = default
        if flag in fixed:
            pos = fixed.index(flag)
            job[name] = type(default)(fixed[pos + 1])
            del fixed[pos:pos+2]
    if "--input-stage" in fixed:
        pos = fixed.index("--input-stage")
        job["input_stage"] = fixed[pos+1]
        del fixed[pos:pos+2]
    if "--input-layout" in fixed:
        pos = fixed.index("--input-layout")
        job["input_layout"] = fixed[pos+1]
        del fixed[pos:pos+2]
    if "--tensor-readers" in fixed:
        pos = fixed.index("--tensor-readers")
        job["tensor_readers"] = int(fixed[pos+1])
        del fixed[pos:pos+2]
    return tuple(fixed), job


class PolicyProcess:
    """A synchronous session for one local replica. The caller owns the log."""

    def __init__(self, log):
        self.log = log
        self.process = None
        self.identity = None
        self.index = 0
        self.output = None
        self.assets = None

    def bind_assets(self, paths, *, readers=1):
        """Validate immutable file identity before every job on this model."""
        from robosched.core.assets import AssetGuard

        if self.assets is not None:
            self.assets.check(paths)
        elif paths:
            if self.process is not None:
                raise ValueError("Asset hashing must start before loading the policy")
            self.assets = AssetGuard(paths, readers=readers)
        return self.assets

    def send(self, message):
        self.process.stdin.write((json.dumps(message, allow_nan=False) + "\n").encode())
        self.process.stdin.flush()

    def start(self, command, env):
        fixed, job = split_command(command)
        identity = fixed, env.copy()
        if self.output is not None:
            raise RuntimeError("Previous job not drained")
        if self.process is None:
            self.identity = identity
            self.process = subprocess.Popen([*command, "--session"], env=env,
                                            stdin=subprocess.PIPE, stdout=self.log,
                                            stderr=subprocess.STDOUT)
        elif self.identity != identity or self.process.poll() is not None:
            raise RuntimeError("Policy configuration changed or session exited")
        self.output = Path(job["stats"])
        self.send(dict(index=self.index, **job))
        return self.process

    def drain(self):
        if self.output is None:
            raise RuntimeError("No active policy job")
        self.send(dict(drain=self.index))
        until = time.monotonic() + 60
        while not self.output.exists():
            if self.process.poll() is not None or time.monotonic() >= until:
                raise RuntimeError("Policy service failed to drain")
            time.sleep(0.01)
        data = json.loads(self.output.read_text())
        info = data["session"]
        if info["index"] != self.index or info["pid"] != self.process.pid:
            raise RuntimeError("Job statistics belong to another session")
        self.index += 1
        self.output = None

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        p = self.process
        if not p:
            return
        if kind is not None and p.poll() is None:
            p.terminate()
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass
        try:
            status = p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
            status = p.wait()
        if kind is None and (status or self.output is not None):
            raise RuntimeError("Unfinished policy job or unsuccessful shutdown")


class PolicyGroup(ExitStack):
    """Own a stable ordered list of replica processes and one immutable asset manifest."""

    def __init__(self, log):
        super().__init__()
        self.log = log
        self.owners = [self.enter_context(PolicyProcess(log))]
        self.cursor = self.index = 0

    def bind_assets(self, paths, *, readers=1):
        return self.owners[0].bind_assets(paths, readers=readers)

    def start(self, command, env):
        if self.cursor == len(self.owners):
            if self.index:
                raise RuntimeError("Cannot add a replica within a policy session")
            self.owners.append(self.enter_context(PolicyProcess(self.log)))
        proc = self.owners[self.cursor].start(command, env)
        self.cursor += 1
        return proc

    def drain(self):
        if self.cursor != len(self.owners):
            raise RuntimeError("Missing replica in this job")
        for owner in self.owners:
            owner.drain()
        self.cursor = 0
        self.index += 1
