"""Opt-in optimizations for the pinned LIBERO evaluator.

The model cache belongs to one local sweep with immutable assets. The
stepping specialization relies on robosuite 1.4's Panda OSC call order.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path


def check_versions():
    versions = version("robosuite"), version("mujoco")
    if versions not in {("1.4.0", "3.2.3"), ("1.4.0", "3.3.2")}:
        raise RuntimeError(f"Unvalidated LIBERO fast path for robosuite and MuJoCo {versions}")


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
    from robosched.backends.libero_boot import _snapshot_writable_model_arrays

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


def restore_solver(env):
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

    def reset():
        original()
        sim.forward()
        sim.forward()

    sim.reset = reset
    try:
        return env.reset()
    finally:
        del sim.reset


class StateAudit:
    """Full MuJoCo integration state plus the old public-state digest for diagnostics."""

    def __init__(self, env):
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


def layout_key(tokens, *, movable=()):
    """Compare ordered BDDL syntax. Even a change in placement order is significant."""
    mutable = {":goal", ":language", ":obj_of_interest"}
    if not tokens or tokens[0] != "define":
        raise ValueError("Expected a LIBERO task definition")
    groups = tokens[1:]
    for tag in mutable:
        if sum(group[0] == tag for group in groups) != 1:
            raise ValueError(f"Expected one {tag} declaration")
    layout = [group for group in groups if group[0] not in mutable]
    if movable:
        # In Spatial these predicates feed a placement sampler, not the
        # scene constructor. Never ignore changes to fixture placement or
        # property samplers. Rebuild placement logic on every task switch.
        def retained(group):
            if group[0] != ":init":
                return group
            return [group[0]] + [
                p for p in group[1:]
                if not (len(p) == 3 and p[0] in {"on", "in"} and p[1] in movable)
            ]
        layout = [retained(group) for group in layout]
    return hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest()


class TabletopLayouts:
    """Only for the stock Goal and Spatial tabletops with RGB cameras.

    Construction and placement use ordered fixtures, objects, regions and
    initial predicates. The stock reward evaluates parsed_problem on each
    step. Rebind the task *before* the usual full clean reset and set_init_state.
    """

    def __init__(self, tasks, root, suite):
        check_versions()
        from libero.libero.envs import bddl_utils as bddl

        self.parser = bddl
        self.spatial = set()
        self.paths = []
        self.keys = []
        for i, task in enumerate(tasks):
            folder = task.problem_folder
            if suite != "libero_all" and folder != suite:
                raise ValueError("Task belongs to a different suite")
            path = str(root / task.problem_folder / task.bddl_file)
            self.paths.append(path)
            if suite == "libero_all" and folder in ("libero_10", "libero_object"):
                # A singleton key permits within-task reuse only.
                self.keys.append((folder, i))
                continue
            if folder not in ("libero_goal", "libero_spatial"):
                raise ValueError("Only Goal and Spatial support layout rebinding")
            tokens = bddl.scan_tokens(filename=path)
            if ["problem", "libero_tabletop_manipulation"] not in tokens:
                raise ValueError("Unsupported LIBERO domain")
            movable = set()
            if folder == "libero_spatial":
                self.spatial.add(i)
                parsed = bddl.robosuite_parse_problem(path)
                movable = {name for names in parsed["objects"].values() for name in names}
            self.keys.append((folder, layout_key(tokens, movable=movable)))

    def bind(self, slot, tid, states, fallback):
        if self.keys[slot.task_id] != self.keys[tid] or not slot.clean_soft_reset:
            raise ValueError("Cannot rebind a different layout or skip the clean reset")
        path = self.paths[tid]
        env = slot.env
        inner = env.env
        parsed = self.parser.robosuite_parse_problem(path)
        info = self.parser.get_problem_info(path)
        if (env.problem_name != info["problem_name"] or env.domain_name != info["domain_name"]
                or parsed["problem_name"] != env.problem_name or not parsed["goal_state"]):
            raise ValueError("Task does not match the resident domain")
        inner.bddl_file_name = path
        inner.parsed_problem = parsed
        inner.obj_of_interest = parsed["obj_of_interest"]
        if tid in self.spatial:
            # Stock BDDLBaseDomain creates fresh sequential, conditional-site
            # and conditional-object samplers. Its arena argument is unused.
            # _add_placement_initializer appends to the property list.
            inner.object_property_initializers = []
            inner._setup_placement_initializer(None)
        env.language_instruction = info["language_instruction"]
        slot.lang = str(env.language_instruction or fallback)
        slot.task_id, slot.init_states = tid, states


class SweepModels:
    """Compile each distinct trusted XML once. Never share mutable simulation state."""

    def __init__(self, root: Path, mj):
        self.root = root
        self.mj = mj
        self.hits = self.misses = 0
        self.elapsed = 0.0

    @staticmethod
    def key(xml):
        return hashlib.sha256(os.fsencode(os.getcwd()) + b"\x00" + xml.encode()).hexdigest()

    def compile(self, xml):
        import fcntl

        t0 = time.monotonic()
        key = self.key(xml)
        target = self.root / (key + ".mjb")
        try:
            # On a cache hit there is no lock or wait for other readers. On a
            # miss only one process does mesh parsing and model compilation.
            if not target.is_file():
                with target.with_suffix(".lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if not target.is_file():
                        model = self.mj.MjModel.from_xml_string(xml)
                        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as tmp:
                            tmp_path = Path(tmp.name)
                        try:
                            self.mj.mj_saveModel(model, str(tmp_path))
                            if tmp_path.stat().st_size != self.mj.mj_sizeModel(model):
                                raise OSError("Incomplete MuJoCo binary model")
                            os.replace(tmp_path, target)
                        finally:
                            tmp_path.unlink(missing_ok=True)
                        self.misses += 1
                        return model
            model = self.mj.MjModel.from_binary_path(str(target))
            self.hits += 1
            return model
        finally:
            self.elapsed += time.monotonic() - t0

    def take_stats(self):
        out = {"mjb_hits": self.hits, "mjb_misses": self.misses, "mjb_s": round(self.elapsed, 5)}
        self.hits = self.misses = 0
        self.elapsed = 0.0
        return out


def install_sweep_models(root):
    check_versions()
    import mujoco
    from robosuite.utils.binding_utils import MjSim

    store = SweepModels(root, mujoco)
    # A template, if requested, remains a pristine process-local copy.
    if os.environ.get("ROBOSCHED_LIBERO_MJCF_CACHE") == "1":
        from robosched.backends.libero_boot import ModelTemplate

        limit = int(os.environ.get("ROBOSCHED_LIBERO_MJCF_CACHE_SIZE", "1"))
        factory = ModelTemplate(store.compile, MjSim, max_entries=limit)
    else:
        def factory(xml):
            return MjSim(store.compile(xml))

    def build(xml):
        sim = factory(xml)
        sim.robosched_xml_key = store.key(xml)
        return sim

    MjSim.from_xml_string = staticmethod(build)
    return store


def make_step(env, fields):
    """Reuse position and velocity calculations within each Euler substep.

    In this adapter robosuite calls forward() at the start of each substep.
    The controller calls it again before setting ctrl. The acceleration solve
    still has to run both times to preserve the solver's warm start. The next
    step only needs the second half of Euler integration. Never skip sensor
    clocks, advance multiple actions at once, or run past a terminal step.
    """
    check_versions()
    import mujoco as mj

    inner = env.env
    sim = inner.sim
    model, data = sim.model._model, sim.data._data
    if (len(inner.robots) != 1
            or type(inner.robots[0].controller).__name__ != "OperationalSpaceController"
            or model.opt.integrator != mj.mjtIntegrator.mjINT_EULER
            or model.nplugin or model.opt.disableflags
            or any(getattr(mj, name)() is not None for name in (
                "get_mjcb_control", "get_mjcb_passive", "get_mjcb_sensor"
            ))):
        raise RuntimeError("Fast stepping requires the stock Panda OSC, Euler, no plugins or callbacks")
    original_pre = inner._pre_action
    original_step = sim.step
    original_forward = sim.forward
    all_obs = inner._observables
    # Preserve the order and cadence of all sensors consumed by this adapter.
    kept = {key: ob for key, ob in all_obs.items() if key in fields}
    if len(kept) != len(fields):
        raise RuntimeError("Unrecognized LIBERO sensor layout")

    def refresh():
        mj.mj_forwardSkip(model, data, mj.mjtStage.mjSTAGE_VEL, 0)

    def pre(*args, **kwargs):
        sim.forward = refresh
        try:
            return original_pre(*args, **kwargs)
        finally:
            sim.forward = original_forward

    def integrate():
        mj.mj_step2(model, data)

    def step(action):
        if inner.sim is not sim or inner._observables is not all_obs:
            raise RuntimeError("Fast stepping requires one persistent simulator")
        inner._pre_action, sim.step, inner._observables = pre, integrate, kept
        try:
            return env.step(action)
        finally:
            inner._pre_action, sim.step, inner._observables = original_pre, original_step, all_obs

    return step
