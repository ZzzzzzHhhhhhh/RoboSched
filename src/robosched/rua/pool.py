"""Run an isolated LIBERO-PRO list through HexaShell's own bench_pool.py."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import signal
import sys
import time
from collections import Counter
from pathlib import Path

from .plan import ORDERS, libero_protocol, manifest

UPSTREAM = "3218ffe1846a976f87627f9aa335c3ed7fc8613b0d5d576508329c4995800637"


class PoolClock:
    """Only bench_pool.run's five-second polling sleep is adjusted. Episode clocks are untouched."""

    strftime = staticmethod(time.strftime)
    time = staticmethod(time.time)

    def __init__(self, poll):
        self.poll = poll

    def sleep(self, seconds):
        time.sleep(self.poll if seconds == 5 else seconds)


def load_pool(out, poll):
    root = Path(libero_protocol().__file__).resolve().parents[3]
    source = root / "scripts" / "bench_pool.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != UPSTREAM:
        raise RuntimeError(
            "Unverified bench_pool.py. Use HexaShell 7988c6a or check the pool interface first."
        )
    os.environ["HEXASHELL_POOL_ENV"] = "1"  # settings are already exported by the caller
    spec = importlib.util.spec_from_file_location("hexa_pool", source)
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    pool.HERE = out  # only the run's own logs, socket workdirs and results
    if poll != 5:
        pool.time = PoolClock(poll)
    return pool


def add_run_arguments(parser):
    parser.add_argument("todo", type=Path)
    parser.add_argument("out", type=Path, help="A fresh run directory, never the HexaShell checkout")
    parser.add_argument("--slots", required=True, help="GPU index per simulator, e.g. 0,0,0,0")
    parser.add_argument("--live", type=int, help="Maximum simultaneously active episodes")
    parser.add_argument("--poll", type=float, default=0.05, help="5 for the unmodified upstream loop")
    parser.add_argument("--order", choices=ORDERS, default="native")
    parser.add_argument(
        "--probe-open",
        action="store_true",
        help="Measure simulator opening, initial pictures and shutdown only. No model or SAM requests.",
    )
    parser.add_argument(
        "--osmesa",
        action="store_true",
        help="Use CPU rendering on a host with OSMesa. Keep rendering fixed across comparison arms.",
    )
    parser.add_argument(
        "--one-attempt", action="store_true", help="Disable episode relists, including gateway outages"
    )


def run(args):
    slots = args.slots.split(",")
    limit = args.live if args.live is not None else len(slots)
    if not all(s.isascii() and s.isdigit() for s in slots) or not 1 <= limit <= len(slots):
        raise ValueError("Provide valid GPU indices and a live count within the number of slots")
    if not math.isfinite(args.poll) or not 0.01 <= args.poll <= 5:
        raise ValueError("Use a polling interval between 0.01 and 5 seconds")
    for key in ("HEXASHELL_PYTHON", "HEXASHELL_LIBERO_PYTHON"):
        path = Path(os.environ.get(key, ""))
        if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"Export an absolute interpreter path in {key}")
    if os.environ.get("HEXASHELL_SCRIPT") or any(
        v.startswith("script=") for v in os.environ.get("SETS", "").split()
    ):
        raise ValueError("Live evaluation requires a model, not a script")
    if not hasattr(os, "sched_getaffinity"):
        raise SystemExit("Run the simulator pool on Linux")
    signals = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    argv, mask = sys.argv, os.umask(0o077)
    old_env = os.environ.get("HEXASHELL_POOL_ENV")
    try:
        _run(args, slots, limit)
    finally:
        sys.argv = argv
        os.umask(mask)
        for sig, handler in signals.items():
            signal.signal(sig, handler)
        if old_env is None:
            os.environ.pop("HEXASHELL_POOL_ENV", None)
        else:
            os.environ["HEXASHELL_POOL_ENV"] = old_env


def _run(args, slots, limit):
    t0 = time.monotonic()
    raw = args.todo.read_bytes()
    order = manifest(raw.decode().splitlines(), args.order)
    out = args.out.resolve()
    pool = load_pool(out, args.poll)
    if args.osmesa:
        base_env = pool.server_env

        def cpu_env(env_file, gpu):
            env = base_env(env_file, None)
            for k in ("HEXA_EGL_DEVICE", "__EGL_VENDOR_LIBRARY_FILENAMES", "MUJOCO_EGL_DEVICE_ID"):
                env.pop(k, None)
            env.update(
                MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", LP_NUM_THREADS="0", CUDA_VISIBLE_DEVICES=""
            )
            return env

        pool.server_env = cpu_env
        pool.GPU_CHECK = 0
        pool.NEED = 0
    if args.probe_open:
        # ScriptGateway reads an empty file. A zero-turn limit exits before any decision.
        pool.SETS = ["script=/dev/null", "sam3_url=", "skills=no", "max_turns=0"]
        pool.gpu_urls = lambda _: {}
    if args.one_attempt or args.probe_open:
        pool.ATTEMPTS = 1
        pool.GATEWAY_RELISTS = 0
        pool.GATEWAY_HOLD = 0
    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    (out / "input.todo").write_bytes(raw)
    queue = "\n".join(order) + "\n"
    (out / "scheduled.todo").write_text(queue)
    todo = out / "logs" / "rua.todo"
    todo.write_text(queue)
    info = {
        "order": args.order,
        "mode": "opening" if args.probe_open else "live",
        "render": "osmesa" if args.osmesa else "native",
        "slots": slots,
        "live": limit,
        "poll": args.poll,
        "spacing": pool.SPACING,
        "gpu_check": pool.GPU_CHECK,
        "attempts": pool.ATTEMPTS,
        "gateway_relists": pool.GATEWAY_RELISTS,
        "recycle": pool.RECYCLE,
        "manifest": hashlib.sha256(raw).hexdigest(),
        "pool": UPSTREAM,
        "episodes": len(order),
        "started": time.time(),
        "cpus": sorted(os.sched_getaffinity(0)),
    }
    (out / "run.json").write_text(json.dumps(info, indent=2))
    # Native CLI handles signal cleanup, retry lists, per-task affinity and the original agent process.
    sys.argv = [str(pool.__file__), "rua", args.slots, str(limit)]
    code = pool.main()
    info.update(wall_s=time.monotonic() - t0, finished=time.time(), code=code)
    (out / "run.json").write_text(json.dumps(info, indent=2))
    if todo.read_text().strip():
        raise SystemExit("Run interrupted. Unfinished episodes are in logs/rua.todo")
    if code:
        raise SystemExit(code)
    if args.one_attempt or args.probe_open:
        expected = {(line.split()[1], int(line.split()[2])) for line in order}
        completed = Counter()
        for path in (out / "results" / "rua").glob("*/result.json"):
            result = json.loads(path.read_bytes())
            if result["end"] in ("gateway_error", "error") or result["verdict"].get("failure"):
                raise SystemExit(f"Invalid episode, inspect {path}")
            if args.probe_open and (
                result["turns"] or result["step"] or result["settings"]["script"] != "/dev/null"
            ):
                raise SystemExit(f"Invalid opening probe, inspect {path}")
            completed[(result["task"], result["seed"])] += 1
        if Counter(expected) != completed:
            raise SystemExit("Incomplete result set")
    print(json.dumps(info), flush=True)
