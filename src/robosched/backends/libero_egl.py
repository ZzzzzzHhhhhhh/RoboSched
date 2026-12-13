"""Bind a single-GPU LIBERO worker to the EGL device for local CUDA ordinal 0.

CUDA and EGL enumerate GPUs independently. Import this module in the isolated
simulator process only. It neither creates a CUDA context nor widens its mask.
"""

from __future__ import annotations

import ctypes as ct
import os


def cuda_ordinals() -> list[int | None]:
    """Query EGL_NV_device_cuda. Invisible devices have no CUDA ordinal."""
    egl = ct.CDLL("libEGL.so.1")
    get = egl.eglGetProcAddress
    get.argtypes = [ct.c_char_p]
    get.restype = ct.c_void_p

    def bind(name, *args):
        addr = get(name)
        if not addr:
            raise RuntimeError(f"Missing EGL entry point {name.decode()}")
        return ct.CFUNCTYPE(ct.c_uint, *args)(addr)

    query = bind(
        b"eglQueryDevicesEXT", ct.c_int, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int)
    )
    attr = bind(
        b"eglQueryDeviceAttribEXT", ct.c_void_p, ct.c_int, ct.POINTER(ct.c_ssize_t)
    )
    count = ct.c_int()
    if not query(0, None, ct.byref(count)) or count.value <= 0:
        raise RuntimeError("No EGL devices returned")
    devices = (ct.c_void_p * count.value)()
    if not query(len(devices), devices, ct.byref(count)):
        raise RuntimeError("EGL device enumeration failed")
    ordinals = []
    for i in range(count.value):
        ordinal = ct.c_ssize_t(-1)
        ok = attr(devices[i], 0x323A, ct.byref(ordinal))  # EGL_CUDA_DEVICE_NV
        ordinals.append(ordinal.value if ok and ordinal.value >= 0 else None)
    egl.eglGetError()  # clear optional-attribute errors before the renderer starts
    return ordinals


def resolve_device(mask, ordinals):
    if not mask or "," in mask or not mask.strip().isdigit():
        raise RuntimeError("EGL matching requires a single visible numeric CUDA device")
    matches = [i for i, k in enumerate(ordinals) if k == 0]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one EGL device for CUDA ordinal 0, found {len(matches)}"
        )
    return matches[0]


def match_worker():
    if os.environ.get("MUJOCO_GL", "").lower() != "egl":
        raise RuntimeError("EGL matching requires MUJOCO_GL=egl")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    index = resolve_device(mask, cuda_ordinals())
    # robosuite 1.4.0 checks the CUDA mask at module import, but indexes the
    # EGL device list later, at first display creation. Preserve the CUDA mask.
    from robosuite.renderers.context import egl_context
    from robosuite.utils import binding_utils as binding

    if egl_context.EGL_DISPLAY is not None:
        raise RuntimeError("EGL already initialized before LIBERO device selection")
    if not hasattr(binding, "MjRenderContextOffscreen"):
        raise RuntimeError("Unsupported robosuite rendering API")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(index)
    print(
        f"RoboSched matched CUDA_VISIBLE_DEVICES={mask} to EGL device {index}",
        flush=True,
    )
    return index
