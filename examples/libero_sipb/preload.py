"""Optional Linux single-threaded simulator parent, scoped to one local sweep.

The parent never creates a graphics or CUDA context, steps an episode, reads a
policy reply or owns a mutable simulation shared by workers. After fork each
child materializes its own OSMesa context and uses ordinary worker pipes.
"""
from __future__ import annotations

import json
import os
import select
import signal
import socket
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

_IDS = ("ROBOSCHED_WORKER_ID", "ROBOSCHED_GPU", "ROBOSCHED_SCRATCH_DIR", "ROBOSCHED_CANCEL_DIR")


def attach(root):
    """Hand the persistent-cmd pipes to one child. Keep the normal supervisor."""
    deadline = time.monotonic() + 175
    path = root / "pool.sock"
    fields = _IDS
    if os.environ.get("EXP_RESIDENT_ROOT"):
        from resident import _JOB

        path = Path(os.environ["EXP_RESIDENT_ROOT"]) / f"slot{int(os.environ['ROBOSCHED_WORKER_ID'])}.sock"
        fields += _JOB
    while not path.exists():
        if ((root / "failed").exists() or (path.parent / "failed").exists()
                or time.monotonic() >= deadline):
            raise RuntimeError("Simulator parent failed to start")
        time.sleep(0.02)
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as control:
        control.connect(str(path))
        config = {k: os.environ[k] for k in fields}
        socket.send_fds(control, [json.dumps(config).encode()], [0, 1, 2])
        return 0 if control.recv(1) == b"0" else 1


def check_parent():
    # Refuse to fork from threaded, GPU-backed or non-Linux parents.
    if (sys.platform != "linux" or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or os.environ.get("MUJOCO_GL") != "osmesa"
            or len(os.listdir("/proc/self/task")) != 1):
        raise RuntimeError("Preloading requires single-threaded Linux, CPU simulation and OSMesa")


class Deferred:
    """Preserve the initial forward. Discard only unconsumed constructor images."""
    offscreen = True

    def __init__(self, sim, device_id=-1):
        import mujoco as mj

        self.vopt = mj.MjvOption()
        self.device_id = device_id
        sim.forward()
        sim.add_render_context(self)

    def render(self, width, height, camera_id=None, segmentation=False):
        if segmentation:
            raise ValueError("No segmentation in the LIBERO-Goal protocol")

    def read_pixels(self, width, height, depth=False, segmentation=False):
        import numpy as np

        if depth or segmentation:
            raise ValueError("No auxiliary cameras during preload")
        return np.zeros((height, width, 3), dtype=np.uint8)

    def materialize(self, sim):
        from robosuite.utils.binding_utils import MjRenderContextOffscreen

        # The matching forward() already happened in __init__. An additional
        # solve here would alter the solver state before restore.
        if "forward" in vars(sim):
            raise RuntimeError("Unexpected simulator hook during preload")
        sim.forward = lambda: None
        try:
            context = MjRenderContextOffscreen(sim, device_id=self.device_id)
        finally:
            del sim.forward
        context.vopt.geomgroup[:] = self.vopt.geomgroup


def representatives(keys, mode, capacity):
    """Only shared layouts justify a second copy-on-write template."""
    if mode == "scene":
        return [keys.index(Counter(keys).most_common(1)[0][0])]
    if mode == "layouts":
        return [keys.index(key) for key, n in Counter(keys).most_common(min(2, capacity)) if n > 1]
    return []


def prepare(mode, root):
    """Import the simulator once. Scene mode also shares immutable pages via COW."""
    check_parent()
    t0 = time.monotonic()
    import worker_libero as w
    from robosuite.environments import base

    imports = time.monotonic() - t0
    before = time.monotonic()
    ids = []
    if mode in ("scene", "layouts"):
        w._setup()
        if (not w._STATE["layouts"]
                or not w._STATE["settle_steps"] or w._STATE["reset_frames"]
                or not w._STATE["chunk_camera"]):
            raise ValueError("Scene preload requires a validated camera-gated layout")
        keys = w._STATE["layouts"].keys
        ids = representatives(keys, mode, w._STATE["cache_size"])
        original = base.MjRenderContextOffscreen
        base.MjRenderContextOffscreen = Deferred
        try:
            for tid in ids:
                slot, _ = w._get_slot(tid)
                if not isinstance(slot.env.env.sim._render_context_offscreen, Deferred):
                    raise RuntimeError("GL allocation before fork is not allowed")
        finally:
            base.MjRenderContextOffscreen = original
    check_parent()
    return w, {"mode": mode, "imports_s": imports, "prepare_s": time.monotonic() - before,
               "scenes": len(ids), "catalog_indices": ids}


def run_child(w, mode):
    def setup():
        if mode not in ("scene", "layouts"):
            w._setup()
            return
        w._STATE["socket_path"] = w._policy_path()
        if mode == "layouts":
            # Move CPU-only dormant templates outside the live GL cache.
            # Materialize each at most once, and only if that worker needs it.
            w._STATE["dormant"] = dict(w._STATE["env_lru"])
            w._STATE["env_lru"].clear()
            return
        sim = next(iter(w._STATE["env_lru"].values())).env.env.sim
        t0 = time.monotonic()
        sim._render_context_offscreen.materialize(sim)
        w._STATE["materialize_s"] = time.monotonic() - t0

    w.run_worker_loop(w._evaluate, load_ckpt_fn=w._load_ckpt, setup_fn=setup, teardown_fn=w._teardown)


def spawn(listener, control, children, main):
    control.settimeout(5)
    raw, fds, flags, _ = socket.recv_fds(control, 16384, 3)
    try:
        cfg = json.loads(raw)
        if (len(fds) != 3 or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)
                or cfg.keys() != set(_IDS) or cfg["ROBOSCHED_GPU"] != os.environ["ROBOSCHED_GPU"]
                or not cfg["ROBOSCHED_WORKER_ID"].isdecimal()):
            raise ValueError("Invalid simulator attachment")
        check_parent()
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            status = 1
            try:
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                signal.signal(signal.SIGINT, signal.SIG_DFL)
                listener.close()
                for other in children.values():
                    other.close()
                control.close()
                for target, fd in enumerate(fds):
                    os.dup2(fd, target)
                    os.close(fd)
                os.environ.update(cfg)
                main()
                status = 0
            except BaseException:
                traceback.print_exc()
            finally:
                os._exit(status)
        children[pid] = control
    finally:
        for fd in fds:
            os.close(fd)


def serve(root, mode, stats_path):
    w, stats = prepare(mode, root)
    children = {}
    stopping = False

    def shutdown(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    stats.update(children=0, failed=0)
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        pending, ready = root / "pool.pending", root / "pool.sock"
        listener.bind(str(pending))
        listener.listen(128)
        os.replace(pending, ready)
        try:
            while not stopping:
                readable = select.select([listener, *children.values()], [], [], 0.02)[0]
                if listener in readable:
                    conn, _ = listener.accept()
                    try:
                        spawn(listener, conn, children, lambda: run_child(w, mode))
                    except Exception:
                        conn.close()
                        raise
                    stats["children"] += 1
                for pid, ctrl in list(children.items()):
                    # A killed launcher closes its socket, so no worker is
                    # orphaned on retry. Reap every process we own.
                    if ctrl in readable:
                        try:
                            os.kill(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    done, status = os.waitpid(pid, os.WNOHANG)
                    if done:
                        del children[pid]
                        stats["failed"] += int(status != 0)
                        try:
                            ctrl.sendall(b"0" if status == 0 else b"1")
                        except OSError:
                            pass
                        ctrl.close()
        finally:
            ready.unlink(missing_ok=True)
            for pid, ctrl in children.items():
                ctrl.close()
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.waitpid(pid, 0)
                stats["failed"] += 1
            stats_path.write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    folder = Path(os.environ["EXP_SOCK_DIR"])
    if sys.argv[1] == "attach":
        sys.exit(attach(folder))
    serve(folder, sys.argv[1], Path(sys.argv[2]))
