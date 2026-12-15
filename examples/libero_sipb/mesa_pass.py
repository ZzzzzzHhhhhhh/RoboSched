"""Synchronous bridge for the optional trusted OSMesa pass renderer."""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import sys

import numpy as np


class _Mesh(ctypes.Structure):
    _fields_ = [("corners", ctypes.c_void_p), ("indices", ctypes.c_void_p),
                ("size", ctypes.c_int), ("uv", ctypes.c_int), ("count", ctypes.c_int)]


class MeshTable:
    """Index the exact vertex attributes for one immutable model, keeping seams."""

    def __init__(self, model, lib):
        self.items = (_Mesh * model.nmesh)()
        # References into the arrays are valid for the lifetime of this table.
        self.storage = []
        index = lib.rs_index
        index.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 8
        index.restype = ctypes.c_int
        for mesh in range(model.nmesh):
            first, faces = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
            if faces < 128:
                continue
            if first < 0 or faces > 20_000_000:
                raise ValueError("Unexpected mesh face range")
            attrs, refs = [], []
            for name in ("vert", "normal", "texcoord"):
                offset = int(getattr(model, "mesh_" + name + "adr")[mesh])
                count = int(getattr(model, "mesh_" + name + "num")[mesh])
                optional = name == "texcoord"
                if optional and offset < 0:
                    attrs.append(None)
                    refs.append(None)
                    continue
                values = getattr(model, "mesh_" + name)[offset:offset+count]
                ref = "mesh_face" + ("" if name == "vert" else name)
                indices = getattr(model, ref)[first:first+faces]
                if not (offset >= 0 and count > 0 and values.shape == (count, 2 if optional else 3)
                        and indices.shape == (faces, 3) and values.dtype == np.float32
                        and indices.dtype == np.int32 and values.flags.c_contiguous
                        and indices.flags.c_contiguous and np.isfinite(values).all()):
                    raise ValueError("Unsupported MuJoCo mesh attributes")
                attrs.append(values)
                refs.append(indices)
            corners = np.empty((3*faces, 8), dtype=np.float32)
            indices = np.empty(3*faces, dtype=np.uint32)
            unique = index(3*faces, *(0 if a is None else len(a) for a in attrs),
                           *(None if a is None else a.ctypes.data for a in attrs + refs),
                           corners.ctypes.data, indices.ctypes.data)
            if not (0 < unique <= len(indices) and indices.max() < unique):
                raise ValueError(f"Unsupported mesh index in model {mesh}")
            packed = corners[:unique].copy()
            self.storage.extend((packed, indices))
            self.items[mesh] = _Mesh(packed.ctypes.data, indices.ctypes.data, len(indices),
                                     int(attrs[2] is not None), unique)


class MesaPass:
    def __init__(self, path, digest, mj, *, sampled=False):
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
        self.sampled = sampled
        if sampled:
            # Earlier experimental builds filtered clipped meshes and
            # changed a few pixels. Never silently load that entry point.
            try:
                self.sample = self.lib.rs_draw_interior
            except AttributeError as exc:
                raise RuntimeError("Rebuild the OSMesa adapter with the full mesh clip guard") from exc
            self.sample.argtypes = self.fn.argtypes + [ctypes.POINTER(_Mesh), ctypes.c_int,
                                                        ctypes.POINTER(ctypes.c_int64)]
            self.sample.restype = ctypes.c_int
        self.mj = mj

    def bind(self, model):
        return MeshTable(model, self.lib) if self.sampled else None

    def __call__(self, viewport, scene, context, masks, table=None):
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
        args = (viewport.width, viewport.height, scene.ngeom, scene.maxgeom,
                context.baseMesh, context.offWidth, *(x.ctypes.data for x in views))
        if table is None:
            status = self.fn(*args)
        else:
            if not self.sampled or not isinstance(table, MeshTable) or context.rangeMesh != 2*len(table.items):
                raise ValueError("Invalid model table for OSMesa context")
            faces = (ctypes.c_int64 * 2)()
            status = self.sample(*args, table.items, len(table.items), faces)
        if status:
            raise RuntimeError(f"Unsupported renderer, scene, or ABI ({status})")
        if table is not None:
            return tuple(faces)
