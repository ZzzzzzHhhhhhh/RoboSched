"""Synchronous bridge for the optional trusted OSMesa pass renderer."""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import sys

import numpy as np


class MesaPass:
    def __init__(self, path, digest, mj):
        if sys.platform != "linux" or os.environ.get("MUJOCO_GL") != "osmesa":
            raise RuntimeError("Per-pass culling requires Linux OSMesa")
        library = Path(path).resolve(strict=True)
        if hashlib.sha256(library.read_bytes()).hexdigest() != digest:
            raise ValueError("Renderer binary changed after launch")
        self.digest = digest
        # Each worker loads its local trusted build after receiving its own
        # context. A plan file cannot name a native library to load.
        self.lib = ctypes.CDLL(str(library))
        version = self.lib.rs_pass_version
        version.argtypes = []
        version.restype = ctypes.c_int
        if mj.__version__ not in ("3.2.3", "3.3.2") or version() != mj.mj_version():
            raise RuntimeError("Rebuild the renderer for the installed MuJoCo")
        self.fn = self.lib.rs_draw
        self.fn.argtypes = [ctypes.c_int] * 6 + [ctypes.c_void_p] * 7
        self.fn.restype = ctypes.c_int
        self.mj = mj

    def __call__(self, viewport, scene, context, masks):
        if not (isinstance(scene, self.mj.MjvScene) and isinstance(context, self.mj.MjrContext)
                and viewport.left == viewport.bottom == 0 and masks.size == scene.ngeom):
            raise ValueError("Expected a single fixed camera with one mask per geom")
        # Each triple must be views of the same live MuJoCo structure. C checks
        # their independent offsets against the matching public headers.
        views = [scene.flags, scene.translate, scene.rotate, context.fogRGBA,
                 context.auxWidth, context.auxHeight, masks]
        types = (np.uint8, np.float32, np.float32, np.float32, np.int32, np.int32, np.uint8)
        if any(x.dtype != kind or x.ndim != 1 or not x.flags.c_contiguous
               for x, kind in zip(views, types)):
            raise ValueError("Unsupported MuJoCo buffers")
        status = self.fn(viewport.width, viewport.height, scene.ngeom, scene.maxgeom,
                         context.baseMesh, context.offWidth, *(x.ctypes.data for x in views))
        if status:
            raise RuntimeError(f"Unsupported renderer, scene, or ABI ({status})")
