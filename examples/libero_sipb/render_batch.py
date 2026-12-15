"""Experimental local EGL service for the pinned LIBERO-Goal adapter.

Each simulation keeps its own MjModel and MjData. Copy the *derived* visual
poses actually used by robosuite (they can lag qpos by a substep). Render
both cameras at the native origin, blit to an atlas, read once per batch.
This does not fuse the individual MuJoCo draw calls or use a physics port.
"""

from __future__ import annotations

import json
import os
import re
import signal
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from robosched.serving.microbatch import MicroBatchPolicyClient, MicroBatchPolicyServer

SIZE = 224
VIEWS = ("agentview", "robot0_eye_in_hand")
_DATA = ("xpos", "xmat", "xipos", "ximat", "geom_xpos", "geom_xmat",
         "site_xpos", "site_xmat", "cam_xpos", "cam_xmat", "light_xpos", "light_xdir")
_MODEL = ("geom_rgba", "geom_size", "geom_matid", "site_rgba", "site_size",
          "site_matid", "mat_rgba", "body_pos", "body_quat")


def pose_fields(sim, vopt):
    model, data = sim.model._model, sim.data._data
    if model.nskin or model.nflex or model.nplugin or model.ntendon:
        raise ValueError("The render service only supports the pinned rigid tabletop")
    return {**{k: getattr(data, k) for k in _DATA},
            **{k: getattr(model, k) for k in _MODEL}, "geomgroup": vopt.geomgroup}


def frame_type(fields):
    return np.dtype([(k, a.dtype, a.shape) for k, a in fields.items()] + [
        ("seq", "<u8"), ("ack", "<u8"), ("rgb", "u1", (len(VIEWS), SIZE, SIZE, 3))
    ], align=True)


def validate_message(request):
    if (not re.fullmatch("[0-9a-f]{64}", request["key"])
            or not re.fullmatch("pose_[a-z0-9_]{8}", request["slot"])
            or type(request["seq"]) is not int or request["seq"] <= 0):
        raise ValueError("Invalid render slot")


class RemoteContext:
    """robosuite context for a single worker. Every request owns one slot until its ACK."""

    offscreen = True

    def __init__(self, sim, device_id=-1):
        import mujoco as mj

        self.client = None
        self.root = Path(os.environ["EXP_SOCK_DIR"])
        self.key = sim.robosched_xml_key
        self.vopt = mj.MjvOption()
        self.cameras = [sim.model.camera_name2id(name) for name in VIEWS]
        self.view = None
        self.available = set()
        self.seq = 0
        self.fields = pose_fields(sim, self.vopt)
        with tempfile.NamedTemporaryFile(dir=self.root, prefix="pose_", delete=False) as f:
            self.path = Path(f.name)
        self.slot = np.memmap(self.path, dtype=frame_type(self.fields), mode="w+", shape=(1,))[0]
        sim.forward()
        sim.add_render_context(self)

    def _connect(self):
        if not self.client:
            path = self.root / "render.sock"
            deadline = time.monotonic() + 90
            while not path.exists():
                if (self.root / "failed").exists() or time.monotonic() > deadline:
                    raise RuntimeError("Renderer unavailable")
                time.sleep(0.01)
            self.client = MicroBatchPolicyClient(path, timeout_s=90)

    def render(self, width, height, camera_id=None, segmentation=False):
        if (width, height) != (SIZE, SIZE) or segmentation or camera_id not in self.cameras:
            raise ValueError("Only the two fixed 224x224 RGB views are supported")
        self.view = self.cameras.index(camera_id)
        if self.view in self.available and all(
            np.array_equal(self.slot[k], arr) for k, arr in self.fields.items()
        ):
            return
        self._connect()
        self.seq += 1
        for k, arr in self.fields.items():
            np.copyto(self.slot[k], arr)
        self.slot["seq"] = self.seq
        req = {"slot": self.path.name, "key": self.key, "seq": self.seq}
        validate_message(req)
        reply = self.client.act(req)
        if reply["action"] != self.seq or self.slot["ack"] != self.seq:
            raise RuntimeError("Missing or stale render response")
        self.available = set(range(len(VIEWS)))

    def read_pixels(self, width, height, depth=False, segmentation=False):
        if depth or segmentation or (width, height) != (SIZE, SIZE) or self.view not in self.available:
            raise ValueError("No such RGB frame in this request")
        self.available.remove(self.view)
        # Observables can outlive the next request and must not alias writable IPC memory.
        return self.slot["rgb"][self.view].copy()

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None
        self.path.unlink(missing_ok=True)


class Atlas:
    """Single-sample draw target. Resolve MSAA only after each native draw."""

    def __init__(self, gl, capacity):
        self.gl = gl
        self.width = len(VIEWS) * SIZE
        height = capacity * SIZE
        if height > int(gl.glGetIntegerv(gl.GL_MAX_RENDERBUFFER_SIZE)):
            raise ValueError("Requested render atlas is too tall for this device")
        self.fb = gl.glGenFramebuffers(1)
        self.rb = gl.glGenRenderbuffers(1)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, self.rb)
        gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_RGBA8, self.width, height)
        gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, self.fb)
        gl.glFramebufferRenderbuffer(gl.GL_DRAW_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0,
                                     gl.GL_RENDERBUFFER, self.rb)
        if gl.glCheckFramebufferStatus(gl.GL_DRAW_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Incomplete render atlas")
        self.pixels = np.empty((height, self.width, 3), dtype=np.uint8)

    def copy_view(self, source, i, j):
        gl = self.gl
        x, y = j * SIZE, i * SIZE
        scissor = gl.glIsEnabled(gl.GL_SCISSOR_TEST)
        if scissor:
            gl.glDisable(gl.GL_SCISSOR_TEST)
        try:
            gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, source)
            gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, self.fb)
            gl.glBlitFramebuffer(0, 0, SIZE, SIZE, x, y, x + SIZE, y + SIZE,
                                 gl.GL_COLOR_BUFFER_BIT, gl.GL_NEAREST)
        finally:
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, source)
            if scissor:
                gl.glEnable(gl.GL_SCISSOR_TEST)

    def read(self, source, slots):
        gl = self.gl
        height = len(slots) * SIZE
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, self.fb)
        try:
            gl.glReadPixels(0, 0, self.width, height, gl.GL_RGB, gl.GL_UNSIGNED_BYTE,
                            self.pixels[:height])
        finally:
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, source)
        views = self.pixels[:height].reshape(len(slots), SIZE, len(VIEWS), SIZE, 3)
        for i, slot in enumerate(slots):
            slot["rgb"][:] = views[i].transpose(1, 0, 2, 3)
            slot["ack"] = slot["seq"]

    def close(self):
        self.gl.glDeleteRenderbuffers(1, [self.rb])
        self.gl.glDeleteFramebuffers(1, [self.fb])


class RenderBatch:
    """Own all GL objects on the microbatch thread. Only one resident scene."""

    def __init__(self, root, capacity):
        self.root, self.capacity = root, capacity
        self.configured = False
        self.key = self.context = self.atlas = None
        self.slots = {}
        self.stats = dict(contexts=0, tables=0, views=0, readbacks=0, stage_s=0., read_s=0.)

    def _load(self, key):
        import mujoco as mj
        from OpenGL import GL
        from robosuite.utils.binding_utils import MjSim
        import renderer

        if not self.configured:
            renderer.configure_worker()
            self.configured = True
        self.close()
        model = mj.MjModel.from_binary_path(str(self.root / (key + ".mjb")))
        sim = MjSim(model)
        import robosuite.environments.base as base

        with renderer.creation_options():
            self.context = base.MjRenderContextOffscreen(sim, device_id=-1)
        renderer.verify_current_gpu()
        self.fields = pose_fields(sim, self.context.vopt)
        self.dtype = frame_type(self.fields)
        self.cameras = [sim.model.camera_name2id(name) for name in VIEWS]
        self.atlas = Atlas(GL, self.capacity)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.context.con.offFBO)
        self.stats["contexts"] += 1
        self.key = key

    def _slot(self, req):
        name = req["slot"]
        if name not in self.slots:
            path = self.root / name
            if path.is_symlink() or path.stat().st_size != self.dtype.itemsize:
                raise ValueError("Render slot schema mismatch")
            # A closed worker unlinks its own file. Keep only live mappings.
            self.slots = {n: s for n, s in self.slots.items() if (self.root / n).exists()}
            self.slots[name] = np.memmap(path, dtype=self.dtype, mode="r+", shape=(1,))[0]
        slot = self.slots[name]
        if int(slot["seq"]) != req["seq"] or int(slot["ack"]) >= req["seq"]:
            raise ValueError("Stale or duplicate render request")
        return slot

    def __call__(self, requests):
        for req in requests:
            validate_message(req)
        key = requests[0]["key"]
        if any(req["key"] != key for req in requests) or len(requests) > self.capacity:
            raise RuntimeError("Incompatible render batch")
        if len(set(req["slot"] for req in requests)) != len(requests):
            raise RuntimeError("Concurrent access to the same render slot")
        if self.key != key:
            self._load(key)
        slots = [self._slot(req) for req in requests]
        t0 = time.monotonic()
        source = self.context.con.offFBO
        for i, slot in enumerate(slots):
            for k, dest in self.fields.items():
                np.copyto(dest, slot[k])
            for j, cid in enumerate(self.cameras):
                self.context.render(SIZE, SIZE, camera_id=cid)
                self.atlas.copy_view(source, i, j)
        t1 = time.monotonic()
        self.atlas.read(source, slots)
        self.stats["stage_s"] += t1 - t0
        self.stats["read_s"] += time.monotonic() - t1
        self.stats["readbacks"] += 1
        self.stats["tables"] += len(slots)
        self.stats["views"] += len(slots) * len(VIEWS)
        return [req["seq"] for req in requests]

    def close(self):
        if self.atlas is not None:
            self.atlas.close()
            self.atlas = None
        if self.context is not None:
            self.context.sim._render_context_offscreen = None
            self.context = None
        self.key = None
        self.slots.clear()


class RenderServer(MicroBatchPolicyServer):
    def _batch_loop(self):
        try:
            super()._batch_loop()
        finally:
            self.act_batch_fn.close()


def main():
    import sys

    root = Path(os.environ["EXP_SOCK_DIR"])
    capacity = int(os.environ["EXP_RENDER_BATCH"])
    engine = RenderBatch(root, capacity)
    server = RenderServer(engine, socket_path=root / "render.sock",
                          max_batch_size=capacity, max_wait_ms=float(os.environ["EXP_RENDER_WAIT"]),
                          bucket_key_fn=lambda r: r.get("key"))
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    server.start()
    try:
        stop.wait()
    finally:
        server.stop()
        Path(sys.argv[1]).write_text(json.dumps({"engine": engine.stats, "server": server.stats()}, indent=2))


if __name__ == "__main__":
    main()
