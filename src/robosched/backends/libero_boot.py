"""Optional launcher for native LIBERO. Also runs in the simulator's interpreter.

The preloaded process only imports modules. The controller publishes the actual
worker arguments after the policy reports its execution contract. No socket,
image size or action representation is guessed by a running worker.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import OrderedDict
from dataclasses import replace
from contextlib import contextmanager
from pathlib import Path
from typing import Any

MODULE = "roboscope_kit.runtime.benchmarks.libero.worker"
ENTRY = Path(__file__).resolve()
SESSION = str(ENTRY.with_name("libero_session.py"))


def split_command(command):
    if MODULE in command:
        pos = command.index(MODULE)
        if pos > 0 and command[pos - 1] == "-m":
            return command[: pos - 1], ["native", *command[pos + 1 :]]
    elif SESSION in command:
        pos = command.index(SESSION)
        if command[pos + 1 : pos + 2] in (("session",), ("both",), ("rgb",)):
            return command[:pos], list(command[pos + 1 :])
    raise RuntimeError("Expected the native Kit LIBERO worker or its session wrapper")


def launch_spec(spec, ticket=None, timeout=0):
    prefix, args = split_command(spec.command)
    command = (*prefix, str(ENTRY))
    if ticket is None:
        return replace(spec, command=(*command, "run", *args))
    return replace(spec, command=(*command, "wait", str(ticket), str(timeout)))


def release(provisional, final, ticket):
    prefix, _ = split_command(provisional.command)
    actual, args = split_command(final.command)
    if actual != prefix or replace(final, command=provisional.command) != provisional:
        raise RuntimeError("LIBERO worker configuration changed during preload")
    tmp = ticket.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as output:
        json.dump(args, output)
    tmp.replace(ticket)


def wait_for_args(ticket, timeout):
    deadline = time.monotonic() + timeout
    while not ticket.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("No contract for preloaded LIBERO worker")
        time.sleep(0.02)
    args = json.loads(ticket.read_text(encoding="utf-8"))
    ticket.unlink()
    if (
        not isinstance(args, list)
        or not args
        or not all(isinstance(arg, str) for arg in args)
    ):
        raise ValueError("Invalid LIBERO worker arguments")
    return args


def install_task_reset(runtime):
    """Reset the Panda integrator that lives outside MuJoCo's simulator state."""
    inner = runtime.env.env
    if not hasattr(inner, "hard_reset") or len(inner.robots) != 1:
        raise RuntimeError("Expected a single native LIBERO robot")
    gripper = inner.robots[0].gripper
    if type(gripper).__name__ != "PandaGripper":
        raise RuntimeError("Unsupported gripper for task reuse")
    initial = gripper.current_action.copy()
    reset = inner.reset

    def clean_reset(*args, **kwargs):
        gripper.current_action = initial.copy()
        return reset(*args, **kwargs)

    inner.hard_reset = False
    inner.reset = clean_reset


def reuse_model(worker, args):
    """Use robosuite's native soft reset within a single task runtime."""
    from importlib.metadata import version

    if (version("robosuite"), version("mujoco")) != ("1.4.0", "3.2.3"):
        raise RuntimeError(
            "LIBERO reset reuse requires robosuite 1.4.0 and mujoco 3.2.3"
        )
    if (
        "--suite" not in args
        or args[args.index("--suite") + 1 :][:1] != ["libero_goal"]
        or any(flag in args for flag in ("--video-dir", "--trace-dir"))
    ):
        raise RuntimeError("LIBERO reset reuse supports unrecorded libero_goal only")
    create = worker.create_task_runtime

    def create_reusable(*a, **kw):
        runtime = create(*a, **kw)
        try:
            install_task_reset(runtime)
        except BaseException:
            runtime.env.close()
            raise
        return runtime

    worker.create_task_runtime = create_reusable


_CLEAN_SOFT_RESET_VERIFIED_SUITES = frozenset({"libero_goal", "libero_10"})
_PRISTINE_MODEL_VERSIONS = frozenset({("1.4.0", "3.2.3"), ("1.4.0", "3.3.2")})


def _snapshot_writable_model_arrays(model) -> dict[str, Any]:
    """Copy every writable non-empty numpy array on a MuJoCo MjModel (or test stub)."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    snap: dict[str, Any] = {}
    for name in dir(model):
        if name.startswith("_"):
            continue
        try:
            val = getattr(model, name)
        except Exception:
            continue
        if np is not None and isinstance(val, np.ndarray):
            if val.flags.writeable and val.size > 0:
                snap[name] = val.copy()
        elif isinstance(val, list):
            snap[name] = val.copy()
    return snap


@contextmanager
def capture_initial_model(enabled):
    """Capture the compiled model BEFORE robosuite moves the static fixtures.

    A snapshot taken after env.reset() already contains sampled body positions
    and rotations. Reusing those changes the first solver passes and can
    affect subsequent conditional placements. The hook is scoped to one
    single-threaded environment constructor. Preserve the installed factory
    verbatim, including classmethod or template-cache wrappers.
    """
    if not enabled:
        yield
        return
    from robosuite.utils.binding_utils import MjSim

    descriptor = vars(MjSim)["from_xml_string"]
    constructor = MjSim.from_xml_string

    def capture(*a, **kw):
        sim = constructor(*a, **kw)
        sim.robosched_initial_model = _snapshot_writable_model_arrays(sim.model._model)
        return sim

    MjSim.from_xml_string = staticmethod(capture)
    try:
        yield
    finally:
        MjSim.from_xml_string = descriptor


def property_pass(inner):
    """One BDDL _load_model pass, in declaration order, for pinned LIBERO.

    Each load APPENDS stateless joint samplers to the same list. A fresh
    constructor followed by one hard reset samples each property twice.
    A cached environment with N prior resets must not inherit N passes.
    """
    props = getattr(inner, "object_property_initializers", ())
    if not props:
        return []
    kinds = {"open": "OpenCloseSampler", "close": "OpenCloseSampler",
             "turnon": "TurnOnOffSampler", "turnoff": "TurnOnOffSampler"}
    states = [row[0] for row in inner.parsed_problem["initial_state"] if row[0] in kinds]
    if not states or len(props) % len(states):
        raise RuntimeError("Unexpected LIBERO property sampler count")
    first = list(props[:len(states)])
    for i, prop in enumerate(props):
        k = i % len(states)
        if (type(prop).__name__ != kinds[states[k]] or prop.state_type != states[k]
                or prop.name != first[k].name
                or tuple(prop.joint_ranges) != tuple(first[k].joint_ranges)):
            raise RuntimeError("Unrecognized or stateful LIBERO property sampler")
    return first


def reset_properties(inner):
    """Keep only the constructor's pass before a reused hard reset.

    A hard reset loads a new model but LIBERO keeps the sampler *list*.
    Normalize once per caller reset. Placement retries inside that call
    must still append a pass each, just as they would on a fresh instance.
    Soft resets have a separate implementation in restore_solver().
    """
    if not getattr(inner, "hard_reset", False):
        return
    first = property_pass(inner)
    if first:
        inner.object_property_initializers = first


def restore_solver(env, reset_fn=None, *args, **kwargs):
    """Recreate the two solves performed before a native hard reset.

    In robosuite 1.4, _initialize_sim and MjRenderContext.__init__ each
    call forward() before robot/placement reset. mj_resetData alone misses
    both. A different warm start can change the very first integrated state
    even with byte-identical qpos, qvel and commands. Keep the call order on
    every placement retry and restore the instance if reset raises.
    """
    inner, sim = env.env, env.env.sim
    if inner.hard_reset or "reset" in vars(sim):
        raise RuntimeError("Expected the stock MjSim soft reset")
    original = sim.reset
    props = property_pass(inner)
    previous = getattr(inner, "object_property_initializers", None)
    passes = 1

    def reset():
        nonlocal passes
        if props:
            passes += 1
            inner.object_property_initializers = props * passes
        original()
        sim.forward()
        sim.forward()

    sim.reset = reset
    try:
        return (env.reset if reset_fn is None else reset_fn)(*args, **kwargs)
    finally:
        if props:
            inner.object_property_initializers = previous
        del sim.reset


class StateAudit:
    """Full MuJoCo integration state plus the old public-state digest for diagnostics."""

    def __init__(self, env):
        import hashlib
        import numpy as np
        import mujoco as mj

        self.env = env
        sim = env.env.sim
        self.model, self.data = sim.model._model, sim.data._data
        self.fields = mj.mjtState.mjSTATE_INTEGRATION
        self.values = np.empty(mj.mj_stateSize(self.model, self.fields), dtype=np.float64)
        self.read = mj.mj_getState
        self.public = hashlib.sha256()
        self.full = hashlib.sha256(b"mjSTATE_INTEGRATION-v1")
        self.count = 0
        self.record()

    def record(self, reward=None, done=None):
        import struct

        self.read(self.model, self.data, self.values, self.fields)
        self.full.update(self.values)
        self.public.update(self.env.get_sim_state().tobytes())
        self.count += 1
        if reward is not None:
            flags = struct.pack("<dd", float(reward), float(done))
            self.full.update(flags)
            self.public.update(flags)


def install_clean_soft_reset(worker, args=None):
    """Restore pristine model arrays, initial solver passes and the Panda gripper.

    This opt-in Kit hook is restricted to pinned versions. Verify against a
    hard reset with the same construction seed and suite before timing.
    """
    from importlib.metadata import version

    if (version("robosuite"), version("mujoco")) not in _PRISTINE_MODEL_VERSIONS:
        raise RuntimeError(
            "LIBERO clean soft reset requires robosuite 1.4.0 and MuJoCo 3.2.3 or 3.3.2"
        )
    if args is not None and os.environ.get("ROBOSCHED_LIBERO_CLEAN_SOFT_RESET_FORCE") != "1":
        suite = args[args.index("--suite") + 1] if "--suite" in args and args.index("--suite") + 1 < len(args) else None
        if suite not in _CLEAN_SOFT_RESET_VERIFIED_SUITES:
            raise RuntimeError(
                f"LIBERO clean soft reset is verified for {sorted(_CLEAN_SOFT_RESET_VERIFIED_SUITES)}, got {suite!r}"
            )
    create = worker.create_task_runtime

    def make_runtime(task_suite, task_id, seed, *args, **kwargs):
        with capture_initial_model(True):
            runtime = create(task_suite, task_id, seed, *args, **kwargs)
        env = runtime.env
        inner = env.env
        if not hasattr(inner, "hard_reset") or len(inner.robots) != 1:
            runtime.env.close()
            raise RuntimeError("Expected a single native LIBERO robot")
        gripper = inner.robots[0].gripper
        if type(gripper).__name__ != "PandaGripper":
            runtime.env.close()
            raise RuntimeError("Unsupported gripper for clean soft reset")
        model_snap = vars(inner.sim).pop("robosched_initial_model", None)
        if not model_snap:
            runtime.env.close()
            raise RuntimeError("Could not capture model before object placement")
        gripper_snap = gripper.current_action.copy()
        inner.hard_reset = False
        orig_reset = env.reset

        def clean_reset(*a, **kw):
            mm = inner.sim.model._model
            for name, arr in model_snap.items():
                getattr(mm, name)[:] = arr
            sim_data = getattr(getattr(inner.sim, "data", None), "_data", None)
            if sim_data is not None:
                if hasattr(sim_data, "qacc_warmstart"):
                    sim_data.qacc_warmstart[:] = 0.0
                if hasattr(sim_data, "ctrl"):
                    sim_data.ctrl[:] = 0.0
            inner.robots[0].gripper.current_action = gripper_snap.copy()
            env.seed(seed)
            return restore_solver(env, orig_reset, *a, **kw)

        env.reset = clean_reset
        return runtime

    worker.create_task_runtime = make_runtime


def reset_like_fresh(worker):
    """Restore property sampler multiplicity and Kit's construction seed.

    LIBERO seeds the simulator at construction. Even a hard reset can sample
    different visual properties on the second visit. Do not alter the selected
    initial-state index, action stream or settling loop.
    """
    create = worker.create_task_runtime

    def make_runtime(task_suite, task_id, seed, *args, **kwargs):
        runtime = create(task_suite, task_id, seed, *args, **kwargs)
        env = runtime.env
        reset = env.reset

        def seeded_reset(*a, **kw):
            reset_properties(getattr(env, "env", None))
            env.seed(seed)
            return reset(*a, **kw)

        env.reset = seeded_reset
        return runtime

    worker.create_task_runtime = make_runtime


class ModelTemplate:
    """Pristine compiled MJCF model cache (LRU, default capacity 1). All assets must be immutable."""

    def __init__(self, compile_xml, make_sim, *, max_entries: int = 1):
        self.compile_xml = compile_xml
        self.make_sim = make_sim
        self.max_entries = max(1, int(max_entries))
        self.entries: OrderedDict = OrderedDict()
        self.key = None
        self.template = None
        self.hits = self.misses = 0

    def __call__(self, xml):
        from copy import copy

        key = (os.getcwd(), xml)
        template = self.entries.get(key)
        if template is None:
            # Never retain a key for a failed compilation, and evict LRU before
            # compiling when at capacity so peak memory stays bounded.
            while len(self.entries) >= self.max_entries:
                self.entries.popitem(last=False)
            self.template = self.key = None
            template = self.compile_xml(xml)
            self.entries[key] = template
            self.misses += 1
        else:
            self.entries.move_to_end(key)
            self.hits += 1
        self.key = key
        self.template = template
        # MuJoCo's model __copy__ owns its C buffers. Neither the first call
        # nor any subsequent episode can mutate the template or old MjData.
        model = copy(template)
        if model is template:
            raise RuntimeError("MuJoCo model did not produce an independent copy")
        return self.make_sim(model)

    def take_counts(self):
        counts = {"mjcf_hits": self.hits, "mjcf_misses": self.misses}
        self.hits = self.misses = 0
        return counts


def install_model_template():
    """Replace only MjSim's XML constructor in one native simulator subprocess."""
    from importlib.metadata import version

    if (version("robosuite"), version("mujoco")) not in _PRISTINE_MODEL_VERSIONS:
        raise RuntimeError(
            "LIBERO MJCF cache requires robosuite 1.4.0 and MuJoCo 3.2.3 or 3.3.2"
        )
    if os.environ.get("ROBOSCHED_LIBERO_REUSE_MODEL") == "1":
        raise RuntimeError("LIBERO MJCF cache requires hard resets")
    import mujoco
    from robosuite.utils.binding_utils import MjSim

    raw_cap = os.environ.get("ROBOSCHED_LIBERO_MJCF_CACHE_SIZE", "1")
    max_entries = max(1, int(raw_cap))
    cache = ModelTemplate(
        mujoco.MjModel.from_xml_string, MjSim, max_entries=max_entries
    )
    MjSim.from_xml_string = staticmethod(cache)
    return cache


def profile_simulator(worker, cache=None):
    """Add disjoint worker timings to Kit results without recording inputs."""
    create = worker.create_task_runtime
    run = worker.run_chunk
    attached = None
    totals = {}

    def measured_create(*args, **kwargs):
        nonlocal attached
        t0 = time.perf_counter()
        runtime = create(*args, **kwargs)
        totals.clear()
        totals["build_s"] = time.perf_counter() - t0
        attached = id(runtime)

        def timer(name, method):
            def measured(*a, **kw):
                start = time.perf_counter()
                result = method(*a, **kw)
                key = name + "_s"
                totals[key] = totals.get(key, 0.0) + (time.perf_counter() - start)
                if name == "step":
                    totals["step_calls"] = totals.get("step_calls", 0) + 1
                return result

            return measured

        for field in ("reset", "set_init_state", "step"):
            original = getattr(runtime.env, field)
            setattr(runtime.env, field, timer(field, original))
        return runtime

    def measured_chunk(args, item, runtime, policy, *extra, **kwargs):
        if id(runtime) != attached:
            raise RuntimeError("Unexpected LIBERO task runtime in simulator profile")
        try:
            result = run(args, item, runtime, policy, *extra, **kwargs)
            stats = {
                "build_s": 0.0,
                "reset_s": 0.0,
                "set_init_state_s": 0.0,
                "step_s": 0.0,
                "step_calls": 0,
                **totals,
            }
            if cache is not None:
                stats.update(cache.take_counts())
            return replace(result, metadata={**result.metadata, "robosched_sim": stats})
        finally:
            totals.clear()

    worker.create_task_runtime = measured_create
    worker.run_chunk = measured_chunk


def audit_trajectories(worker):
    """Attach compact digests to the WAL. Keep images and actions in the worker."""
    import hashlib
    import struct

    import numpy as np

    create = worker.create_task_runtime
    run = worker.run_chunk
    build = worker.build_observation
    fields = (
        "agentview_image",
        "robot0_eye_in_hand_image",
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
        "robot0_joint_pos",
    )
    traces = {}
    integration = {}
    active = None
    active_state = None

    def observe(episode_id, step, observation, task_description):
        if active is None or active[0] != episode_id:
            raise RuntimeError("LIBERO observation outside the audited episode")
        recorded = active[1]["inputs"]
        recorded.update(struct.pack("<Q", step))
        recorded.update(hashlib.sha256(task_description.encode()).digest())
        for name in fields:
            value = np.ascontiguousarray(observation[name])
            recorded.update(hashlib.sha256(value.tobytes()).digest())
        return build(episode_id, step, observation, task_description)

    def measured_create(*args, **kwargs):
        runtime = create(*args, **kwargs)
        env = runtime.env

        def trace(fn, is_step):
            def measured(*a, **kw):
                nonlocal active_state
                result = fn(*a, **kw)
                if active is not None:
                    if is_step:
                        if (active_state is None or active_state.env is not env
                                or active_state.full is not active[1]["states"]):
                            raise RuntimeError("No initial state for this LIBERO episode")
                        active_state.record(result[1], result[2])
                    else:
                        active_state = StateAudit(env)
                        active[1]["states"] = active_state.full
                return result

            return measured

        env.step = trace(env.step, True)
        env.set_init_state = trace(env.set_init_state, False)
        return runtime

    class AuditedQueue(worker.PolicyActionQueue):
        def reset(self, context):
            nonlocal active
            if active is not None or context.episode_id in traces:
                raise RuntimeError("Overlapping LIBERO episode")
            active = (
                context.episode_id,
                {k: hashlib.sha256() for k in ("inputs", "states", "actions")},
            )
            return super().reset(context)

        def step(self, *args, **kwargs):
            action = super().step(*args, **kwargs)
            active[1]["actions"].update(np.ascontiguousarray(action).tobytes())
            return action

        def end_episode(self):
            nonlocal active, active_state
            result = super().end_episode()
            if active is not None:
                episode_id, digests = active
                if active_state is None:
                    raise RuntimeError("Missing initial LIBERO state")
                integration[episode_id] = dict(
                    samples=active_state.count, public_state_sha256=active_state.public.hexdigest()
                )
                traces[episode_id] = {k: h.hexdigest() for k, h in digests.items()}
                active = None
                active_state = None
            return result

    def audited_chunk(*args, **kwargs):
        nonlocal active, active_state
        try:
            result = run(*args, **kwargs)
            if set(traces) != {r.record_id for r in result.records}:
                raise RuntimeError("Missing LIBERO trajectory digest")
            extra = ({"robosched_integration_v1": next(iter(integration.values()))}
                     if len(integration) == 1 else {"robosched_integration_by_record_v1": dict(integration)})
            return replace(
                result,
                metadata={**result.metadata, "robosched_trajectory_v1": dict(traces), **extra},
            )
        finally:
            traces.clear()
            integration.clear()
            active = None
            active_state = None

    worker.build_observation = observe
    worker.create_task_runtime = measured_create
    worker.PolicyActionQueue = AuditedQueue
    worker.run_chunk = audited_chunk


def report_progress(worker, path):
    """Sample completed actions at query boundaries. Never block on a coordinator."""
    run = worker.run_chunk
    current = None
    samples = []
    pending = path.with_suffix(".tmp")

    class ProgressQueue(worker.PolicyActionQueue):
        def step(self, observation, task_description, step):
            query = not self.actions.size
            before = self.inference_wait_s
            action = super().step(observation, task_description, step)
            if query and current is not None:
                samples.append(self.inference_wait_s - before)
                # The action for this step has not reached the simulator yet.
                if step >= current["step"] + 8:
                    current["step"] = step
                    try:
                        pending.write_text(json.dumps(current), encoding="utf-8")
                        pending.replace(path)
                    except OSError:
                        pass  # Observability is optional even on a full scratch disk.
            return action

    def measured(args, item, runtime, policy, *extra, **kwargs):
        nonlocal current
        current = {"item_id": item.item_id, "step": -8, "max_steps": args.max_steps}
        try:
            result = run(args, item, runtime, policy, *extra, **kwargs)
            if not samples:
                return result
            stats = {"queries": len(samples), "p10_s": sorted(samples)[len(samples) // 10]}
            return replace(result, metadata={**result.metadata, "robosched_service": stats})
        finally:
            samples.clear()
            current = None
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    worker.PolicyActionQueue = ProgressQueue
    worker.run_chunk = measured


def main():
    start = time.monotonic()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from roboscope_kit.runtime.benchmarks.libero import worker

    if os.environ.get("ROBOSCHED_LIBERO_EGL_MATCH") == "1":
        from libero_egl import match_worker

        match_worker()
    if sys.argv[1] == "wait":
        from libero.libero import benchmark  # noqa: F401
        from libero.libero.envs import OffScreenRenderEnv  # noqa: F401

        ticket = Path(sys.argv[2])
        print(f"RoboSched LIBERO imports {time.monotonic() - start:.3f}s", flush=True)
        ticket.with_suffix(".ready").touch(exist_ok=False)
        args = wait_for_args(ticket, float(sys.argv[3]))
    elif sys.argv[1] == "run":
        args = sys.argv[2:]
    else:
        raise ValueError("Expected wait or run")
    mode, *argv = args
    if os.environ.get("ROBOSCHED_LIBERO_CLEAN_SOFT_RESET") == "1":
        install_clean_soft_reset(worker, argv)
    elif os.environ.get("ROBOSCHED_LIBERO_REUSE_MODEL") == "1":
        reuse_model(worker, argv)
    if os.environ.get("ROBOSCHED_LIBERO_RESEED") == "1":
        reset_like_fresh(worker)
    cache = None
    if os.environ.get("ROBOSCHED_LIBERO_MJCF_CACHE") == "1":
        cache = install_model_template()
    if os.environ.get("ROBOSCHED_LIBERO_PROFILE") == "1":
        profile_simulator(worker, cache)
    if os.environ.get("ROBOSCHED_LIBERO_AUDIT") == "1":
        audit_trajectories(worker)
    if os.environ.get("ROBOSCHED_PROGRESS_PATH"):
        report_progress(worker, Path(os.environ["ROBOSCHED_PROGRESS_PATH"]))
    sys.argv = [MODULE, *argv]
    if mode == "native":
        worker.main()
    elif mode in ("session", "rgb", "both"):
        from libero_session import worker_options

        with worker_options(worker, reuse=mode != "rgb", rgb=mode != "session"):
            worker.main()
    else:
        raise ValueError("Invalid LIBERO worker mode")


if __name__ == "__main__":
    main()
