"""Renderer selection for the process-isolated LIBERO-Goal example.

CPU and NVIDIA OpenGL have different image formation. Keep both the backend
and antialiasing in the evaluation protocol, independent of scheduling options.
"""

from __future__ import annotations

import ctypes as ct
import os
import subprocess
import uuid
from contextlib import contextmanager


def configure_worker():
    """Choose the EGL device *after* robosuite checks the CUDA mask."""
    if os.environ.get("EXP_RENDERER") == "egl":
        from robosched.backends.libero_egl import match_worker

        match_worker()


def verify_current_gpu():
    """Make sure GL actually bound the GPU selected for this experiment."""
    device = os.environ["CUDA_VISIBLE_DEVICES"]
    egl = ct.CDLL("libEGL.so.1")
    get_proc = egl.eglGetProcAddress
    get_proc.restype = ct.c_void_p
    get_proc.argtypes = [ct.c_char_p]
    addr = get_proc(b"glGetUnsignedBytevEXT")
    if not addr:
        raise RuntimeError("EGL verification requires GL_EXT_memory_object")
    key = (ct.c_ubyte * 16)()
    query = ct.CFUNCTYPE(None, ct.c_uint, ct.POINTER(ct.c_ubyte))(addr)
    query(0x9597, key)  # GL_DEVICE_UUID_EXT
    actual = "GPU-" + str(uuid.UUID(bytes=bytes(key)))
    wanted = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
        timeout=10,
    ).strip()
    if actual != wanted:
        raise RuntimeError("EGL render device differs from the requested GPU")


@contextmanager
def creation_options(*, remote=False):
    """Set MSAA before robosuite allocates the context, within this worker only."""
    if os.environ.get("EXP_RENDERER") != "egl":
        yield
        return
    import robosuite.environments.base as base

    original = base.MjRenderContextOffscreen
    samples = int(os.environ["EXP_EGL_SAMPLES"])

    def build(sim, *args, **kwargs):
        sim.model._model.vis.quality.offsamples = samples
        ctx = original(sim, *args, **kwargs)
        if ctx.con.offSamples != samples:
            raise RuntimeError(f"Requested {samples} EGL samples, got {ctx.con.offSamples}")
        return ctx

    if remote:
        from render_batch import RemoteContext

        base.MjRenderContextOffscreen = RemoteContext
    else:
        base.MjRenderContextOffscreen = build
    try:
        yield
    finally:
        base.MjRenderContextOffscreen = original


def activate(env):
    """MuJoCo 3 / robosuite 1.4 render through the thread's current GL context."""
    ctx = env.env.sim._render_context_offscreen
    if not int(os.environ.get("EXP_RENDER_BATCH", "0")):
        ctx.gl_ctx.make_current()
