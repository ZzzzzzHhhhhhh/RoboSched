"""Measured exact sweep on one host. The outer timer includes launch and teardown."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Conventional LIBERO rollout limits, excluding the ten warm-up actions.
HORIZONS = {"libero_10": 520, "libero_object": 280, "libero_spatial": 220, "libero_goal": 300}
SIMULATIONS = ("fresh", "cached", "optimized")


def simulation_settings(profile, suite):
    """Expand a complete simulation profile into the audited switches.

    The numerical protocol, policy, scheduler, wait window and parallelism
    remain explicit. A profile is never inferred from the GPU name.
    """
    if profile not in SIMULATIONS:
        raise ValueError(f"Unknown simulation profile {profile!r}")
    fast = profile == "optimized"
    layouts = fast and suite in ("libero_goal", "libero_spatial", "libero_all")
    return dict(pipeline="shared", renderer="osmesa", single_build=False,
                share_models=False, reference_runtime=False, fresh_reset=profile == "fresh",
                preload="layouts" if layouts else "imports", reuse_layouts=layouts,
                fast_physics=fast, cull_meshes=fast)


def expand_simulation(args):
    """Keep settings and comparisons identical for equivalent manual flags."""
    profile = vars(args).pop("simulation")
    if profile:
        for name, value in simulation_settings(profile, args.suite).items():
            current = getattr(args, name)
            if current is not None and current is not False and current != value:
                raise ValueError(f"--simulation {profile} conflicts with --{name.replace('_', '-')}")
            setattr(args, name, value)
    if args.pipeline is None:
        args.pipeline = "standard"
    if args.preload is None:
        args.preload = "off"


def service_script(adapter):
    return HERE / ("head_server.py" if adapter == "head" else "native_server.py")


def cpu_masks(cpus, policy_cpus, reserve_cpus=0):
    """Restrict simulators and optionally pin the policy within the original CPU budget."""
    cpus = sorted(set(cpus))
    if any(type(n) is not int or not 0 <= n < len(cpus) for n in (policy_cpus, reserve_cpus)):
        raise ValueError("Reserve at least one logical CPU for simulation")
    if reserve_cpus:
        if policy_cpus:
            raise ValueError("Use either --policy-cpus or --reserve-cpus")
        return cpus[:-reserve_cpus], cpus
    if not policy_cpus:
        return cpus, cpus
    return cpus[:-policy_cpus], cpus[-policy_cpus:]


def background_workers(base, increment):
    """Lower only the simulator pool's CPU priority. Leave the caller untouched."""
    if (type(base) is not int or not -20 <= base <= 19 or type(increment) is not int
            or not 0 <= increment <= 19 or base + increment > 19):
        raise ValueError("Use a nonnegative worker nice increment, up to an effective nice value of 19")
    return ["nice", "-n", str(increment)] if increment else []


def cpu_seconds():
    """Benchmark driver and reaped descendants on this Linux host."""
    import resource

    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


def selection_suites(rows):
    """Validate an explicit disjoint selection before loading any assets or model."""
    if type(rows) is not list or not rows:
        raise ValueError("Expected a nonempty list of [suite, task, initial state] triples")
    seen = set()
    for triple in rows:
        if type(triple) is not list or len(triple) != 3:
            raise ValueError("Each selection must give a suite, task and initial state")
        suite, task, ep = triple
        if (type(suite) is not str or suite not in HORIZONS or type(task) is not int
                or type(ep) is not int or not 0 <= task < 10 or not 0 <= ep < 50):
            raise ValueError(f"Invalid LIBERO episode {triple!r}")
        if (suite, task, ep) in seen:
            raise ValueError(f"Repeated LIBERO episode {triple!r}. Keep repetitions in separate runs")
        seen.add((suite, task, ep))
    return tuple(s for s in HORIZONS if any(row[0] == s for row in rows))


def write_explicit(path, rows):
    with path.open("x") as f:
        for suite, task, ep in rows:
            row = dict(task=task, episode=ep, seed=ep, item_id=f"{task}-ep-{ep:04d}")
            if suite:
                row.update(suite_id=suite, group_id=f"{suite}/{task}",
                           item_id=f"{suite}/{row['item_id']}", max_steps=HORIZONS[suite])
            f.write(json.dumps(row) + "\n")


def write_items(path, tasks, start, count, *, suites=()):
    """Use explicit, stable IDs to separate evaluation from duration calibration."""
    from robosched.backends.command import parse_task_list

    names = parse_task_list(tasks)
    if len(set(names)) != len(names) or start < 0 or count < 1:
        raise ValueError("Expected nonduplicated tasks and a positive episode range")
    if suites and not set(names) <= {f"task-{i:04d}" for i in range(10)}:
        raise ValueError("Combined evaluations require task ranges within 0-9")
    write_explicit(path, ((s, task, ep) for s in suites or (None,)
                          for ep in range(start, start + count) for task in names))


def protocol(args):
    # The socket, parallelism and scheduling knobs are execution details.
    # Stamp the evaluator and checkpoint metadata separately from them.
    files = [
        HERE / "worker_libero.py",
        HERE / "catalog.py",
        HERE / "renderer.py",
        HERE / "visibility.py",
        HERE / "mesa_pass.py",
        HERE / "mesa" / "draw.c",
        HERE / "mesa" / "triangles.inc",
        HERE / "mesa" / "build.py",
        HERE / "mesa" / "source.sha256",
        HERE / "render_batch.py",
        HERE / "preload.py",
        HERE / "resident.py",
        HERE / "session.py",
        HERE / "sim_fast.py",
        HERE / "control_reads.py",
        service_script(args.adapter),
        HERE.parents[1] / "src/robosched/backends/libero_boot.py",
        HERE.parents[1] / "src/robosched/serving/sipb.py",
        HERE.parents[1] / "src/robosched/serving/ahead.py",
        HERE.parents[1] / "src/robosched/serving/remaining.py",
        HERE.parents[1] / "src/robosched/core/calendar.py",
        HERE.parents[1] / "src/robosched/serving/microbatch.py",
        HERE.parents[1] / "src/robosched/serving/routing.py",
        HERE.parents[1] / "src/robosched/core/return_schedule.py",
        HERE.parents[1] / "src/robosched/serving/turns.py",
    ]
    if args.adapter == "native":
        files.append(HERE.parent / "groot_libero_sipb_policy.py")
        files.append(HERE / "input_layout.py")
        files.append(HERE / "cpu_input.py")
        files.append(HERE / "pack_pixels.c")
    elif args.adapter == "pi05":
        files.append(HERE.parent / "pi05_libero_batched_policy.py")
    from importlib.metadata import PackageNotFoundError, version
    import platform

    runtime = {"python": platform.python_version()}
    for package in ("mujoco", "robosuite", "numpy", "PyOpenGL", "scipy", "libero"):
        try:
            runtime[package] = version(package)
        except PackageNotFoundError:
            # Source trees (notably LIBERO) may not be installed distributions.
            runtime[package] = None
    suite = getattr(args, "suite", "libero_goal")
    return {
        "suite": suite,
        "rendering": args.renderer,
        "egl_samples": args.egl_samples,
        "horizon": 5 if args.adapter == "pi05" else 8,
        "settle": 10,
        "max_steps": HORIZONS if suite == "libero_all" else HORIZONS[suite],
        "size": 224,
        "seed": args.seed,
        "episode_start": getattr(args, "episode_start", 0),
        "adapter": args.adapter,
        "B": args.batch,
        "L": args.length,
        "reset_target": "libero-fresh-instance-hard-reset-v2",
        "constructor_seed": 0,
        "simulator_versions": runtime,
        "state_audit": "mjSTATE_INTEGRATION-v1",
        "exchange_audit": "bidirectional-sha256-v1",
        **({"action_record": "float32-le-libero-v1"} if getattr(args, "record_actions", False) else {}),
        **({"tensor_audit": "canonical-cpu-sha256-v1"} if getattr(args, "audit_model_inputs", False) else {}),
        "return_clock": "reply-to-request-us-v1",
        "chunk_camera": True,
        "data_revision": args.revision,
        "code": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }


def main(argv=None, *, session=None, selection=None, pool=None):
    cpu_start = cpu_seconds()
    from robosched.core.affinity import AFFINITY_TAILS

    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", choices=["native", "head", "pi05"], required=True)
    parser.add_argument("--policy-python", required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--fingerprint-assets", action="store_true",
                        help="Hash checkpoint files and all named --asset inputs before loading")
    parser.add_argument("--asset-readers", type=int, default=1,
                        help="Read up to this many distinct files at once when hashing, within the CPU mask")
    parser.add_argument("--record-actions", action="store_true",
                        help="Store executed controls for offline replay on stock LIBERO")
    parser.add_argument("--asset", action="append", default=[], metavar="NAME=PATH",
                        help="Additional immutable inputs such as a base model, tokenizer or initial states")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=4 if selection is None else None)
    parser.add_argument("--episode-start", type=int, default=0,
                        help="First initial state index for each task. Useful for held-out tests")
    parser.add_argument("--tasks", default="0-9" if selection is None else None)
    parser.add_argument("--suite", choices=(*HORIZONS, "libero_all"),
                        default="libero_goal" if selection is None else "libero_all")
    parser.add_argument("--partition", choices=tuple(HORIZONS),
                        help="Run just one disjoint part of the libero_all manifest")
    parser.add_argument("--replicas", type=int, help="Policy replicas on --gpu, default one")
    parser.add_argument("--policy-devices", type=int, nargs="+",
                        help="Distinct local GPUs, starting with --gpu. One replica per device.")
    parser.add_argument("--routing", choices=("fixed", "finish"), default="fixed",
                        help="Fixed worker assignment or predicted request finish on identical replicas")
    parser.add_argument("--replica-peak-gib", type=float, default=0.0)
    parser.add_argument("--cost-cache", type=Path)
    parser.add_argument("--seed", type=int, default=97)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--length", type=int, help="Token length, 200 for pi05 or 180 otherwise by default")
    parser.add_argument("--wait-ms", type=float, default=15)
    parser.add_argument("--lp-threads", type=int, default=1,
                        help="LP_NUM_THREADS per OSMesa context. Zero runs llvmpipe without a thread pool")
    parser.add_argument("--policy-cpus", type=int, default=0,
                        help="Pin the service to the last N CPUs within taskset and simulation to the rest")
    parser.add_argument("--reserve-cpus", type=int, default=0,
                        help="Keep simulators off the last N CPUs. The service can still use the whole mask")
    parser.add_argument("--worker-nice", type=int, default=0,
                        help="Lower OSMesa worker CPU priority by N nice levels within the existing CPU mask")
    parser.add_argument("--sim-slots", type=int, default=0,
                        help="Concurrent post-policy action chunks, 0 releases every reply immediately")
    parser.add_argument("--sim-order", choices=("fcfs", "caas", "tail"), default="fcfs",
                        help="Select which client may simulate when a slot becomes free")
    parser.add_argument("--startup-timeout-s", type=int, default=180,
                        help="Allow time to load a large checkpoint before the first connection")
    parser.add_argument("--renderer", choices=("osmesa", "egl"), default="osmesa")
    parser.add_argument("--render-batch", type=int, default=0,
                        help="Experimental EGL atlas, maximum tables per readback (0 disables it)")
    parser.add_argument("--render-wait-ms", type=float, default=1.0)
    parser.add_argument("--egl-samples", type=int, choices=(0, 2, 4),
                        help="NVIDIA EGL multisampling. A change defines a new evaluation protocol.")
    parser.add_argument("--cache", type=int, default=2)
    parser.add_argument("--simulation", choices=SIMULATIONS,
                        help="Shared Linux OSMesa profile. Leave unset for manual simulation flags")
    parser.add_argument("--pass-library", type=Path, help="Trusted local OSMesa build from mesa/build.py")
    parser.add_argument("--mesh-passes", choices=("combined", "separate", "sampled"),
                        help="Default to combined unless --pass-library is provided")
    parser.add_argument("--preload", choices=("off", "imports", "scene", "layouts"),
                        help="Linux CPU workers only. Preload the simulator before creating GL contexts")
    parser.add_argument("--share-models", action="store_true",
                        help="Compile a scene XML once per sweep and load private copies")
    parser.add_argument("--reuse-layouts", action="store_true",
                        help="Rebind compatible Goal or Spatial tasks on a clean resident tabletop")
    parser.add_argument("--fast-physics", action="store_true",
                        help="Reuse MuJoCo substep work with the validated Panda controller")
    parser.add_argument("--controller", choices=("stock", "fused"), default="stock",
                        help="Share Jacobian reads within stock Panda control updates (experimental)")
    parser.add_argument("--fresh-reset", action="store_true",
                        help="Reference with a native hard reset on every episode, without model caching")
    parser.add_argument("--cull-meshes", action="store_true",
                        help="Skip meshes outside the direct and reflected OSMesa views")
    parser.add_argument(
        "--scheduler",
        choices=["fifo", *AFFINITY_TAILS],
        required=True,
    )
    parser.add_argument("--adaptive-wait", action="store_true")
    parser.add_argument("--input-stage", choices=("serial", "ahead"), default="serial",
                        help="Prepare only the next full batch while executing a frozen policy")
    parser.add_argument("--input-layout", choices=("original", "dense", "direct", "isolated"), default="original",
                        help="Direct and isolated require tensor audits. Isolated starts a CPU input child")
    parser.add_argument("--audit-model-inputs", action="store_true",
                        help="Hash canonical native GR00T model tensors and row seeds")
    parser.add_argument("--tensor-readers", type=int, default=1,
                        help="Concurrent per-row hashes before inference, within the policy CPU mask")
    parser.add_argument("--batch-order", choices=("fifo", "remaining", "drain", "caps", "slots"), default="fifo",
                        help="Choose FIFO, median lengths, or caps with optional queued work after reset")
    parser.add_argument("--cycle-wait-ms", type=float, default=0.0,
                        help="Additional collection policy with a cap from window open (0 disables)")
    parser.add_argument("--period-wait-ms", type=float, default=0.0,
                        help="Compare periodic service rates before extending collection (0 disables)")
    parser.add_argument("--service-wait", action="store_true",
                        help="Use expected additional service share to price coalescing delays")
    parser.add_argument(
        "--pipeline",
        choices=("standard", "shared"),
        help="Use one numeric state catalog, a single scene build and concurrent shutdown",
    )
    parser.add_argument(
        "--single-build",
        action="store_true",
        help="Enable only the single-build optimization",
    )
    parser.add_argument(
        "--reference-runtime",
        action="store_true",
        help="Load policy before workers, keep reset images, use fixed coalescing",
    )
    args = parser.parse_args(argv)
    if args.record_actions and (not args.fingerprint_assets or args.renderer != "osmesa"
                                or sys.byteorder != "little"):
        parser.error("Recording controls requires --fingerprint-assets and little-endian OSMesa")
    from robosched.serving.routing import Reservations, policy_devices

    try:
        expand_simulation(args)
        devices = policy_devices(args.policy_devices, args.gpu, args.replicas)
        args.replicas = len(devices)
    except ValueError as exc:
        parser.error(str(exc))
    if session is not None and (len(args.checkpoints) != 1
                                or args.pipeline != "shared" or args.reference_runtime):
        parser.error("A session requires --pipeline shared and one checkpoint")
    if (args.policy_devices or args.routing == "finish") and (
            args.pipeline != "shared" or args.renderer != "osmesa" or len(args.checkpoints) != 1):
        parser.error("Device groups and routing require OSMesa, shared execution and one checkpoint")
    if args.routing == "finish" and (args.replicas < 2 or args.cycle_wait_ms or args.period_wait_ms
                                     or args.service_wait or args.sim_slots):
        parser.error("Finish routing requires multiple replicas and fixed or adaptive collection")
    if args.startup_timeout_s <= 0:
        parser.error("A positive service startup timeout is required")
    if args.length is None:
        args.length = 200 if args.adapter == "pi05" else 180
    if args.adapter == "pi05":
        if args.length != 200 or os.environ.get("PI05_STOCHASTIC_NOISE", "0") != "0":
            parser.error("The pi05 adapter requires fixed length 200 and deterministic noise")
    allowed = sorted(os.sched_getaffinity(0))
    try:
        sim_cpus, policy_cpus = cpu_masks(allowed, args.policy_cpus, args.reserve_cpus)
        args.base_nice = os.getpriority(os.PRIO_PROCESS, 0)
        background = background_workers(args.base_nice, args.worker_nice)
        if background and (sys.platform != "linux" or args.renderer != "osmesa" or args.render_batch):
            raise ValueError("Worker priority requires Linux OSMesa")
    except ValueError as exc:
        parser.error(str(exc))

    def pinned(cpus, command):
        if cpus == allowed:
            return command
        return ["taskset", "-c", ",".join(map(str, cpus)), *command]

    shared = args.pipeline == "shared"
    if (not 0 <= args.cycle_wait_ms <= 5000 or not 0 <= args.period_wait_ms <= 5000
            or sum(map(bool, (args.cycle_wait_ms, args.period_wait_ms, args.service_wait))) > 1):
        parser.error("Choose one service, cycle or period wait policy with a cap of 0 to 5000 ms")
    if args.service_wait or args.cycle_wait_ms or args.period_wait_ms:
        args.adaptive_wait = True
    combined = args.suite == "libero_all"
    if selection is not None:
        if (not combined or args.partition or args.episode_start or args.episodes is not None
                or args.tasks is not None or len(args.checkpoints) != 1):
            parser.error("Explicit selections require libero_all and one checkpoint, without range flags")
        suites = selection_suites(selection)
        args.selection = selection
    else:
        if args.episode_start < 0 or args.episodes <= 0 or args.episode_start + args.episodes > 50:
            parser.error("LIBERO needs a nonempty range of initial states within 0..49")
        suites = ((args.partition,) if args.partition else tuple(HORIZONS)) if combined else ()
    if args.partition and not combined:
        parser.error("--partition requires --suite libero_all")
    if combined and not shared:
        parser.error("Cross-suite evaluation requires --pipeline shared")
    if combined and args.preload == "scene":
        parser.error("For a mixed catalog, use --preload imports or --preload layouts")
    if args.reuse_layouts and args.suite not in ("libero_goal", "libero_spatial", "libero_all"):
        parser.error("Task rebinding requires the Goal or Spatial tabletop adapter")
    if args.suite != "libero_goal" and args.renderer != "osmesa":
        parser.error("The experimental EGL adapter is restricted to LIBERO-Goal")
    if args.preload != "off" and (not shared or args.renderer != "osmesa" or sys.platform != "linux"):
        parser.error("Preload requires Linux, --pipeline shared and --renderer osmesa")
    if pool is not None and (session is None or args.preload not in ("layouts", "imports") or
                             args.fresh_reset or args.share_models or not args.fingerprint_assets):
        parser.error("Retained workers require a frozen policy, --fingerprint-assets and a reusable "
                     "simulation with the layouts or imports preload")
    if args.preload in ("scene", "layouts") and not args.reuse_layouts:
        parser.error("Scene preload requires --reuse-layouts")
    if args.fresh_reset and (args.renderer != "osmesa" or args.preload == "scene"
                            or args.single_build or args.reuse_layouts or args.share_models
                            or args.fast_physics or args.cull_meshes):
        parser.error("The native hard-reset reference requires OSMesa and stock simulation")
    if args.cull_meshes and (not shared or args.renderer != "osmesa"):
        parser.error("Mesh culling requires --pipeline shared and OSMesa")
    if args.controller == "fused" and not args.fast_physics:
        parser.error("Fused control reads require --fast-physics or --simulation optimized")
    args.mesh_passes = args.mesh_passes or ("separate" if args.pass_library else "combined")
    if args.mesh_passes in ("separate", "sampled"):
        if not args.cull_meshes or args.pass_library is None or sys.platform != "linux":
            parser.error("Separate passes require Linux, mesh culling and an explicit --pass-library")
        path = args.pass_library.resolve(strict=True)
        args.pass_library = str(path)
        args.pass_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        args.pass_library = args.pass_sha256 = None
    if (args.fast_physics or args.share_models or args.reuse_layouts) and not shared:
        parser.error("Simulation optimizations require --pipeline shared")
    if args.renderer == "egl":
        if not shared:
            parser.error("EGL requires --pipeline shared")
        if args.egl_samples is None:
            args.egl_samples = 4
    elif args.egl_samples is not None:
        parser.error("--egl-samples requires --renderer egl")
    if not 0 <= args.render_batch <= 64 or not 0 <= args.render_wait_ms <= 1000:
        parser.error("Invalid render batch or wait")
    if args.render_batch:
        if args.renderer != "egl":
            parser.error("--render-batch requires --renderer egl")
        args.share_models = True
    if args.reference_runtime and (shared or args.single_build):
        parser.error("The serial reference requires standard initialization")
    if args.reference_runtime and args.adaptive_wait:
        parser.error("The reference runtime uses a fixed wait window")
    if min(args.workers, args.cache, args.batch, args.length) <= 0 or args.lp_threads < 0:
        parser.error("Use positive capacities and a nonnegative llvmpipe thread count")
    if args.adapter in ("native", "pi05") and len(args.checkpoints) != 1:
        parser.error("The selected adapter serves one immutable checkpoint")
    if (args.input_layout != "original" or args.audit_model_inputs) and args.adapter != "native":
        parser.error("CPU input layout and tensor hashes require the native GR00T adapter")
    if args.input_layout in ("direct", "isolated") and not args.audit_model_inputs:
        parser.error("Direct image packing requires --audit-model-inputs")
    if not 1 <= args.tensor_readers <= min(32, len(policy_cpus), args.batch):
        parser.error("Choose a positive --tensor-readers up to 32, the policy CPU count and the batch width")
    if args.tensor_readers > 1 and not args.audit_model_inputs:
        parser.error("Parallel tensor readers require --audit-model-inputs")
    if args.input_stage != "serial" and (args.adapter == "pi05" or len(args.checkpoints) != 1
                                         or args.sim_slots or args.reference_runtime):
        parser.error("Input overlap requires one GR00T checkpoint without a simulation window")
    if not 1 <= args.replicas <= args.workers:
        parser.error("replicas must be between 1 and workers")
    if args.batch_order != "fifo" and (args.replicas != 1 or len(args.checkpoints) != 1
                                       or args.sim_slots or args.reference_runtime):
        parser.error("Remaining-work ordering requires one fixed replica without simulation slots")
    if not 0 <= args.sim_slots <= args.workers or (not args.sim_slots and args.sim_order != "fcfs"):
        parser.error("Use a positive --sim-slots up to the worker count for simulation ordering")
    if args.sim_slots and (args.replicas != 1 or len(args.checkpoints) != 1 or args.cycle_wait_ms
                           or args.period_wait_ms or args.service_wait):
        parser.error("Simulation slots require a fixed policy, one replica and ordinary collection")
    checkpoints = [str(p.resolve(strict=True)) for p in args.checkpoints]
    args.checkpoints = checkpoints
    if args.asset and not args.fingerprint_assets:
        parser.error("--asset requires --fingerprint-assets")
    if not 1 <= args.asset_readers <= 32 or (args.asset_readers != 1 and not args.fingerprint_assets):
        parser.error("Use 1 to 32 --asset-readers with --fingerprint-assets")
    out = args.out.absolute()
    out.mkdir(parents=True, exist_ok=False)
    from robosched.core.assets import AssetGuard, roots

    asset_start = time.monotonic()
    paths = roots(checkpoints, args.asset) if args.fingerprint_assets else None
    readers = min(args.asset_readers, len(allowed))
    if session is None:
        guard = AssetGuard(paths, readers=readers) if paths else None
    else:
        guard = session.bind_assets(paths, readers=readers)
    proto = protocol(args)
    if guard:
        (out / "assets.json").write_bytes(guard.raw)
        proto["assets_sha256"] = guard.sha256
    asset_s = time.monotonic() - asset_start
    digest = hashlib.sha256(json.dumps(proto, sort_keys=True).encode()).hexdigest()
    root = HERE.parents[1]
    env = os.environ.copy()
    for variable in ("EXP_RESIDENT_ROOT", "EXP_RESIDENT_JOB", "ROBOSCHED_WORKER_CACHE"):
        env.pop(variable, None)
    env.update(
        PYTHONPATH=os.pathsep.join(
            [str(root / "src"), str(root / "examples"), env.get("PYTHONPATH", "")]
        ),
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    record = {
        "args": vars(args),
        "protocol": proto,
        "cpus": allowed,
        "placement": dict(sim=sim_cpus, policy=policy_cpus),
        "cost_cache_sha256": hashlib.sha256(args.cost_cache.read_bytes()).hexdigest()
        if args.cost_cache else None,
    }
    if pool is not None:
        record["resident"] = pool.index
    (out / "settings.json").write_text(json.dumps(record, default=str, indent=2))
    fifo = args.scheduler == "fifo"
    with tempfile.TemporaryDirectory(prefix="rs_sipb_") as temp, ExitStack() as files:
        route_path = Path(temp) / "routes"
        if args.routing == "finish":
            Reservations.create(route_path, args.replicas, args.workers, args.batch)
        sim_env = dict(
            env,
            MUJOCO_GL=args.renderer,
            PYOPENGL_PLATFORM=args.renderer,
            EXP_RENDERER=args.renderer,
            EXP_PRELOAD=args.preload,
            EXP_RENDER_BATCH=str(args.render_batch),
            EXP_RENDER_WAIT=str(args.render_wait_ms),
            EXP_EGL_SAMPLES=str(args.egl_samples),
            LP_NUM_THREADS=str(args.lp_threads),
            EXP_SUITE=args.suite,
            EXP_CATALOG_SUITES=json.dumps(tuple(HORIZONS) if pool is not None and combined else suites),
            EXP_SUITE_LIMITS=json.dumps(HORIZONS),
            EXP_SHARED_CATALOG="1" if shared else "0",
            EXP_SHARE_MODELS="1" if args.share_models else "0",
            EXP_REUSE_LAYOUTS="1" if args.reuse_layouts else "0",
            EXP_FAST_PHYSICS="1" if args.fast_physics else "0",
            EXP_CONTROLLER=args.controller,
            EXP_CULL_MESHES="1" if args.cull_meshes else "0",
            EXP_PASS_LIBRARY=args.pass_library or "",
            EXP_PASS_SHA256=args.pass_sha256 or "",
            EXP_SAMPLE_CULL=str(int(args.mesh_passes == "sampled")),
            EXP_SINGLE_BUILD="1" if (shared or args.single_build) and not args.fresh_reset else "0",
            ROBOSCHED_PARALLEL_CLOSE="1" if shared else "0",
            EXP_INITIAL_CHECKPOINT=checkpoints[0],
            EXP_BENCH_PROTOCOL_SHA256=digest,
            EXP_STARTUP_TIMEOUT_S=str(args.startup_timeout_s),
            EXP_ENV_CACHE_SIZE=str(args.cache),
            EXP_SOCK_DIR=temp,
            EXP_REPLICAS=str(args.replicas),
            EXP_ROUTING=args.routing,
            EXP_WAIT_MS=str(args.wait_ms),
            EXP_BATCH_CAPACITY=str(args.batch),
            EXP_CYCLE_WAIT="1" if args.cycle_wait_ms or args.period_wait_ms else "0",
            EXP_SIM_SLOTS=str(args.sim_slots),
            EXP_BATCH_ORDER=args.batch_order,
            EXP_AUDIT_MODEL_INPUTS=str(int(args.audit_model_inputs)),
            EXP_RECORD_ACTIONS=str(int(args.record_actions)),
            EXP_RESET_FRAMES="1" if args.reference_runtime else "0",
            EXP_CHUNK_CAMERA="1",
            EXP_CLEAN_SOFT_RESET="0" if args.fresh_reset else "1",
            EXP_IMAGE_SIZE="224",
            EXP_SETTLE_STEPS="10",
            EXP_REPLAN_STEPS=str(proto["horizon"]),
            EXP_MAX_STEPS=str(0 if combined else HORIZONS[args.suite]),
            TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
        )
        if args.renderer == "egl":
            # The NVIDIA ICD may be installed without a GLVND manifest on a
            # headless node. Scope this file to the selected simulation workers.
            vendor = Path(temp) / "nvidia.json"
            vendor.write_text(json.dumps({
                "file_format_version": "1.0.0",
                "ICD": {"library_path": "libEGL_nvidia.so.0"},
            }))
            sim_env.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(vendor))
        # With preloading, the process launched by this string only attaches
        # the pipes. The actual simulators inherit priority from preload.py.
        prefix = background if args.preload == "off" else []
        worker = "exec " + shlex.join([*prefix, sys.executable, "-u", str(HERE / "worker_libero.py")])
        work = ["--tasks", args.tasks]
        if args.episode_start or combined:
            path = out / "items.jsonl"
            if selection is not None:
                write_explicit(path, ((s, f"task-{tid:04d}", ep) for s, tid, ep in selection))
            else:
                write_items(path, args.tasks, args.episode_start, args.episodes, suites=suites)
            work = ["--items-jsonl", str(path)]
        cmd = [
            sys.executable,
            "-m",
            "robosched.cli.main",
            "sweep",
            "--continuous",
            "--backend",
            "persistent-cmd",
            "--cmd",
            worker,
            *work,
            "--episodes",
            str(args.episodes if selection is None else 1),  # ignored for explicit items
            "--suite",
            args.suite,
            "--benchmark",
            "libero",
            "--budget-mode",
            "exact",
            "--speculative-mode",
            "off",
            "--start-mode",
            "barrier",
            "--policy",
            "central_fifo" if fifo else "worker_affinity",
            "--affinity-tail",
            "split" if fifo else args.scheduler,
            "--pilot-episodes-per-task",
            "0",
            "--savi-seed",
            "17023",
            "--protocol-id",
            digest,
            "--cmd-timeout-s",
            str(max(300, args.startup_timeout_s + 120)),
            "--lease-timeout-s",
            str(max(360, args.startup_timeout_s + 180)),
            "--status-interval-s",
            "15",
            "--node",
            f"gpu{args.gpu}:{args.gpu}:{args.workers}:{args.replicas}",
            "--output-root",
            str(out / "eval"),
            "--checkpoints",
            *checkpoints,
        ]
        if args.cost_cache:
            cmd += ["--cost-cache", str(args.cost_cache.resolve(strict=True))]
        # Overlap imports and settling with model loads. Bound simultaneous
        # cold loads by the same transient VRAM test used for Kit replicas.
        t0 = time.monotonic()
        from robosched.backends.replica_start import startup_width

        width = (len(devices) if args.policy_devices else
                 startup_width(str(args.gpu), args.replicas, args.replica_peak_gib))
        # On consecutive sweeps, utilization may still reflect the previous
        # process. Recheck once, retaining all the original VRAM/idle gates.
        if width == 1 and args.replicas > 1 and args.replica_peak_gib > 0:
            time.sleep(1.1)
            width = startup_width(str(args.gpu), args.replicas, args.replica_peak_gib)
        print(f"Replica startup width {width}")
        paths = []
        processes = []
        auxiliary = None
        retained = None
        simulator_cpu = 0.0
        sockets = []
        catalog = None
        try:
            if args.render_batch:
                auxiliary = subprocess.Popen(
                    pinned(sim_cpus, [sys.executable, "-u", str(HERE / "render_batch.py"), str(out / "render.json")]),
                    env=dict(sim_env, CUDA_VISIBLE_DEVICES=str(args.gpu),
                             MUJOCO_EGL_DEVICE_ID=str(args.gpu)),
                    stdout=files.enter_context((out / "render.log").open("w")),
                    stderr=subprocess.STDOUT,
                )
            elif pool is not None:
                retained = pool.start(
                    pinned(sim_cpus, [*background, sys.executable, "-u", str(HERE / "resident.py")]),
                    sim_env, out, args.workers, args.gpu,
                )
            elif args.preload != "off":
                auxiliary = subprocess.Popen(
                    pinned(sim_cpus, [*background, sys.executable, "-u", str(HERE / "preload.py"),
                                      args.preload, str(out / "pool.json")]),
                    env=dict(sim_env, CUDA_VISIBLE_DEVICES="", ROBOSCHED_GPU=str(args.gpu),
                             ROBOSCHED_WORKER_ID="0"),
                    stdin=subprocess.DEVNULL,
                    stdout=files.enter_context((out / "pool.log").open("w")),
                    stderr=subprocess.STDOUT,
                )
            if shared and (pool is None or not pool.index):
                catalog = subprocess.Popen(
                    pinned(sim_cpus, [sys.executable, str(HERE / "catalog.py"), temp]),
                    env=dict(sim_env, CUDA_VISIBLE_DEVICES=""),
                )
            for lane in range(args.replicas):
                if lane >= width:
                    until = time.monotonic() + args.startup_timeout_s
                    while not sockets[lane - width].exists():
                        if time.monotonic() >= until or any(
                            p.poll() is not None for p in processes
                        ):
                            raise RuntimeError("Replica failed to start")
                        time.sleep(0.05)
                sockets.append(Path(temp) / f"groot_gpu{args.gpu}_r{lane}.sock")
                paths.append(
                    out / ("stats.json" if args.replicas == 1 else f"stats_{lane}.json")
                )
                command = [
                    args.policy_python,
                    "-u",
                    str(service_script(args.adapter)),
                    "--initial-checkpoint",
                    checkpoints[0],
                    "--sock",
                    str(sockets[-1]),
                    "--canonical-b",
                    str(args.batch),
                    "--canonical-l",
                    str(args.length),
                    "--base-seed",
                    str(args.seed),
                    "--wait-ms",
                    str(args.wait_ms),
                    "--stats-out",
                    str(paths[-1]),
                ]
                if args.adapter == "pi05":
                    command.append("--pi05")
                if args.adaptive_wait:
                    command.append("--adaptive-wait")
                if args.input_stage != "serial":
                    command.extend(["--input-stage", args.input_stage])
                if args.input_layout != "original":
                    command.extend(["--input-layout", args.input_layout])
                if args.audit_model_inputs:
                    command.append("--audit-model-inputs")
                    if args.tensor_readers > 1:
                        command.extend(["--tensor-readers", str(args.tensor_readers)])
                if args.batch_order != "fifo":
                    from robosched.backends.command import parse_task_list

                    count = (len(selection) if selection is not None else
                             len(parse_task_list(args.tasks)) * args.episodes * max(1, len(suites)))
                    command.extend(["--batch-order", args.batch_order, "--episode-count", str(count)])
                    if args.batch_order == "slots":
                        command.extend(["--order-workers", str(args.workers)])
                if args.service_wait:
                    command.append("--service-wait")
                if args.cycle_wait_ms:
                    command.extend(["--cycle-wait-ms", str(args.cycle_wait_ms)])
                if args.period_wait_ms:
                    command.extend(["--period-wait-ms", str(args.period_wait_ms)])
                if args.sim_slots:
                    command.extend(["--sim-slots", str(args.sim_slots), "--sim-order", args.sim_order])
                policy_env = dict(env, CUDA_VISIBLE_DEVICES=str(devices[lane]), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                                  ROBOSCHED_EXTERNAL_SHM="1" if shared else "0")
                if session is not None:
                    processes.append(session.start(pinned(policy_cpus, command), policy_env))
                    continue
                log = files.enter_context(
                    (out / ("server.log" if not lane else f"server_{lane}.log")).open(
                        "w"
                    )
                )
                processes.append(
                    subprocess.Popen(
                        pinned(policy_cpus, command),
                        env=policy_env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
            if args.reference_runtime:
                until = time.monotonic() + args.startup_timeout_s
                while not all(path.exists() for path in sockets):
                    if time.monotonic() >= until or any(
                        p.poll() is not None for p in processes
                    ):
                        raise RuntimeError("Reference server failed to start")
                    time.sleep(0.05)
            sweep_start = time.monotonic()
            with subprocess.Popen(pinned(sim_cpus, cmd), env=sim_env) as sweep:
                while sweep.poll() is None:
                    if any(p is not None and p.poll() is not None for p in (auxiliary, retained)) or any(
                        p.poll() is not None for p in processes
                    ) or (
                        catalog is not None and catalog.poll() not in (None, 0)
                    ):
                        (Path(temp) / "failed").touch()
                    try:
                        sweep.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        continue
                if sweep.returncode:
                    raise subprocess.CalledProcessError(sweep.returncode, cmd)
            sweep_end = time.monotonic()
            if catalog is not None and catalog.wait(timeout=30):
                raise RuntimeError("Failed to publish state catalog")
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("Unexpected policy exit")
            if auxiliary is not None and auxiliary.poll() is not None:
                raise RuntimeError("Unexpected simulation service exit")
            if pool is not None:
                simulator_cpu = pool.drain()
            if session is not None:
                session.drain()
                processes.clear()  # the parent owns the one drained policy
        finally:
            if auxiliary is not None:
                processes.append(auxiliary)
            if catalog is not None and catalog.poll() is None:
                catalog.kill()
                catalog.wait()
            for server in processes:
                server.terminate()
            for server in processes:
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
        elapsed = time.monotonic() - t0
        if any(p.returncode for p in processes):
            raise RuntimeError("Failed service teardown")
        if args.routing == "finish":
            table = Reservations(route_path)
            try:
                (out / "routes.json").write_text(json.dumps(table.summary(), allow_nan=False))
            finally:
                table.close()
        if args.replicas > 1:
            stats = [json.loads(path.read_text()) for path in paths]
            counts = {
                k: sum(r["engine"][k] for r in stats)
                for k in ("real_queries", "padded_slots", "calls", "gpu_ms_total", "prep_ms_total")
                if all(k in r["engine"] for r in stats)
            }
            counts["avg_real_b"] = round(
                counts["real_queries"] / max(1, counts["calls"]), 3
            )
            counts["canonical_b"] = args.batch
            counts["canonical_l"] = args.length
            (out / "stats.json").write_text(
                json.dumps({"engine": counts, "replicas": stats}, indent=2)
            )
    summary = json.loads(
        (out / f"eval/continuous__{args.suite}/summary.json").read_text()
    )
    if guard:
        before = time.monotonic()
        guard.confirm()
        asset_s += time.monotonic() - before
    service_stats = json.loads((out / "stats.json").read_text())
    stats = service_stats["engine"]
    # A retained policy is absent from RUSAGE_CHILDREN until session exit.
    retained_cpu = (sum(r["session"]["policy_cpu_s"] for r in service_stats.get("replicas", [service_stats]))
                    if session is not None else 0)
    timing = {
        "origin_s": t0,
        "total_s": round(elapsed, 4),
        "asset_check_s": asset_s if guard else 0,
        "asset_reader_limit": guard.readers if guard else 0,
        "asset_unique_bytes": guard.unique_bytes if guard else 0,
        "job_cpu_s": cpu_seconds() - cpu_start + retained_cpu + simulator_cpu,
        "sweep_process_s": round(sweep_end - sweep_start, 4),
        "before_sweep_s": round(sweep_start - t0, 4),
        "startup_width": width,
        "makespan_s": summary["makespan_s"],
        "successes": summary["successes"],
        "steps": summary["total_steps"],
        "queries": stats["real_queries"],
        "avg_real_b": stats["avg_real_b"],
    }
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
