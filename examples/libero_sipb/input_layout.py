"""Optional CPU input layout for a pinned GR00T + Qwen image processor.

The original CPU image conversion, smart resize, normalization, text and
state processors stay in control. Identical-size images have an identity
grouping permutation. Copy the temporal repeat directly into the final
patch buffer instead of materializing repeated frames and concatenations.
Nothing in this module owns the model or changes the device computation.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import tempfile
import subprocess
from collections.abc import Mapping
from pathlib import Path

_QWEN = "09bfa9b17df7c3f0c6159bc34008ee50f21d2472cd5bae7e5c21ba1ca13a423c"
_NORMALIZE = "038a4aa9e57716be46a18822f5f2f977c8a5b9d0e9cc3db63f032cddafd7d1ac"
_PIL = "9f68a7ae7a09c8670b9d675b39b65067622f1486800e0c4dca385242ae74412e"
_TENSOR = "77fd0e1f6972cdcf0334f18f2e84724629f6746612721b6b27135ccb23f00b3f"


def digest(method):
    return hashlib.sha256(Path(inspect.getfile(method)).read_bytes()).hexdigest()


def image_order(images):
    """Pillow can copy an HWC view directly when its stride is dense."""
    import numpy as np

    if not isinstance(images, np.ndarray) or images.ndim != 4 or images.dtype != np.uint8:
        raise ValueError("Expected one batch of channel-first byte images")
    return np.ascontiguousarray(images.transpose(0, 2, 3, 1)).transpose(0, 3, 1, 2)


def arrange(batch, patch, merge, repeat):
    """Group spatial blocks by merge tile. A zero stride expresses a repeated still."""
    if batch.ndim != 4 or min(patch, merge, repeat) < 1:
        raise ValueError("Expected still images and positive patch parameters")
    n, c, h, w = batch.shape
    if min(n, c, h, w) <= 0 or h % (patch*merge) or w % (patch*merge):
        raise ValueError("Image does not fit the requested tile")
    gh, gw = h//patch, w//patch
    tiles = batch.reshape(n, c, gh//merge, merge, patch, gw//merge, merge, patch)
    # Fold the batch and all tile indices into the first output axis.
    tiles = tiles.permute(0, 2, 5, 3, 6, 1, 4, 7)
    tiled = tiles.unsqueeze(-3).expand(*tiles.shape[:-2], repeat, patch, patch)
    return tiled.contiguous().view(n*gh*gw, c*repeat*patch*patch), (1, gh, gw)


class PixelTable:
    """Pack normalized bytes into the exact bfloat16 camera rows used by GR00T.

    Build from this checkout on explicit opt-in. Keep the loaded library in
    this process only. No model code, headers or GPU compiler are needed.
    """

    def __init__(self):
        import ctypes

        source = Path(__file__).with_name("pack_pixels.c")
        with tempfile.TemporaryDirectory(prefix="rs_pixels_") as td:
            path = Path(td) / "pixels.so"
            subprocess.run(["cc", "-std=c11", "-O3", "-fPIC", "-shared", str(source.absolute()),
                            "-o", str(path)], check=True, timeout=60)
            self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            self.fn = ctypes.CDLL(str(path)).pack_pixels
        self.fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]*3 + [ctypes.c_int]*6
        self.fn.restype = ctypes.c_int
        self.checked = set()

    def apply(self, pixels, p, m, t, normalize):
        import torch

        if pixels.device.type != "cpu" or pixels.dtype != torch.uint8 or pixels.ndim != 4:
            raise ValueError("Expected resized RGB bytes on the CPU")
        n, channels, h, w = pixels.shape
        if (not all(type(x) is int for x in (p,m,t)) or not 0 < p <= 32 or not 0 < m <= 8
                or not 0 < t <= 4 or not 0 < n <= 32 or channels != 3 or not 0 < h <= 512
                or not 0 < w <= 512 or h % (p*m) or w % (p*m)):
            raise ValueError("Unexpected byte packing dimensions")
        # Evaluate the actual channel transform on its entire finite domain.
        # No algebraic rearrangement of normalization or rounding constants.
        values = torch.arange(256, dtype=torch.uint8, device="cpu").view(1, 1, 16, 16)
        lut = normalize(values.expand(1, 3, 16, 16).contiguous())
        if lut.dtype != torch.float32 or lut.device.type != "cpu" or lut.shape != (1, 3, 16, 16):
            raise ValueError("Unexpected normalization output")
        lut = lut.to(torch.bfloat16).contiguous()
        source = pixels.contiguous()
        grid = (1, h//p, w//p)
        out = torch.empty((n*grid[1]*grid[2], 3*t*p*p), dtype=lut.dtype, device="cpu")
        if self.fn(source.data_ptr(), source.nbytes, lut.data_ptr(), lut.nbytes, out.data_ptr(),
                   out.nbytes, n, h, w, p, m, t):
            raise ValueError("Invalid pixel buffers")
        # Cross-check the first actual batch for each shape in every new job.
        shape = n, h, w, p, m, t
        if shape not in self.checked:
            expected, ref_grid = arrange(normalize(pixels), p, m, t)
            ref = expected.to(torch.bfloat16)
            if grid != ref_grid or not torch.equal(out.view(torch.int16), ref.view(torch.int16)):
                raise ValueError("CPU pixel packing changed the model input")
            self.checked.add(shape)
        return out, grid


def attach(policy, *, enabled=lambda: True, direct=lambda: None):
    """Install on this loaded adapter instance only. Fail closed on unknown implementations."""
    import torch
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.image_processing_utils_fast import SizeDict
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import smart_resize

    processor = policy.processor
    image = policy.collate_fn.processor.image_processor
    render = processor._apply_vlm_processing
    wrapper = digest(render)
    original = image._preprocess
    if (wrapper not in {_PIL, _TENSOR} or digest(original) != _QWEN
            or "_preprocess" in vars(image) or "_apply_vlm_processing" in vars(processor)
            or processor.training):
        raise ValueError("Unknown or mutable CPU input processor")
    counters = dict(packed_batches=0, packed_images=0, interleaved_views=0)

    def dense(images, language):
        if not enabled():
            return render(images, language)
        out = render(image_order(images), language)
        counters["interleaved_views"] += len(images)
        return out

    def pack(images, **args):
        if not enabled():
            return original(images, **args)
        if (not images or any(x.ndim != 3 or x.dtype != torch.uint8 or x.device.type != "cpu"
                              or x.shape[0] != 3 or x.shape != images[0].shape for x in images)
                or args["return_tensors"] != "pt"):
            raise ValueError("Dense input requires same-size RGB stills on the CPU")
        m, p, t = (args[k] for k in ("merge_size", "patch_size", "temporal_patch_size"))
        pixels = torch.stack(images)
        if args["do_resize"]:
            size = args["size"]
            h, w = smart_resize(*pixels.shape[-2:], factor=m*p, min_pixels=size["shortest_edge"],
                                max_pixels=size["longest_edge"])
            pixels = image.resize(image=pixels, size=SizeDict(height=h, width=w),
                                  interpolation=args["interpolation"])
        def normalize(data):
            return image.rescale_and_normalize(
                data, args["do_rescale"], args["rescale_factor"], args["do_normalize"],
                args["image_mean"], args["image_std"],
            )

        packer = direct()
        if packer is None:
            values, grid = arrange(normalize(pixels), p, m, t)
        else:
            values, grid = packer.apply(pixels, p, m, t, normalize)
            counters["direct_images"] = counters.get("direct_images", 0) + len(images)
        counters["packed_batches"] += 1
        counters["packed_images"] += len(images)
        return BatchFeature(data=dict(pixel_values=values, image_grid_thw=torch.tensor([grid]*len(images))),
                            tensor_type="pt")

    if wrapper == _PIL:
        processor._apply_vlm_processing = dense
    image._preprocess = pack
    return counters


class Layout:
    """A session can switch layout only between fully drained jobs."""

    def __init__(self, policy):
        self.policy = policy
        self.counters = {}
        self.dense = False
        self.direct = None
        self.table = None

    def select(self, mode):
        if mode not in ("original", "dense", "direct"):
            raise ValueError("Unknown CPU input layout")
        if mode == "direct":
            image = self.policy.collate_fn.processor.image_processor
            if digest(image.rescale_and_normalize) != _NORMALIZE:
                raise ValueError("Unverified byte normalization implementation")
            if self.table is None:
                self.table = PixelTable()
            self.table.checked.clear()
        if mode != "original" and not self.counters:
            self.counters = attach(self.policy, enabled=lambda: self.dense, direct=lambda: self.direct)
        self.dense = mode != "original"
        self.direct = self.table if mode == "direct" else None

    def summary(self):
        if self.direct is None:
            return self.counters.copy()
        return dict(self.counters, pixel_binary_sha256=self.direct.sha256,
                    checked_pixel_shapes=len(self.direct.checked))


class TensorReaders:
    """One pool per policy. Reconfigure only after the previous job drains."""

    def __init__(self):
        self.executor = None
        self.count = 1

    def select(self, count):
        from concurrent.futures import ThreadPoolExecutor

        if type(count) is not int or not 1 <= count <= 32:
            raise ValueError("Expected 1 to 32 tensor readers")
        if count != self.count:
            self.close()
            if count > 1:
                self.executor = ThreadPoolExecutor(max_workers=count, thread_name_prefix="tensor")
                self.count = count

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None
            self.count = 1


def model_inputs(payload, width, *, executor=None):
    """Hash each real row after packing, padding and dtype conversion.

    Include all state values used for decoding and the per-query seed.
    Patch tensors concatenate equal-size views along their first axis.
    Arbitrary scalar metadata or tensors without a batch axis are refused.
    """
    import numpy as np
    import torch

    batch, state, seeds, size = payload[:4]
    if not 0 < size <= width == len(seeds):
        raise ValueError("Invalid batch size for tensor audit")
    streams = [hashlib.sha256(f"rs-input-v1/{seeds[i]}/".encode()) for i in range(size)]
    segments = [] if executor is not None and size > 1 else None

    def visit(node, key, n):
        if isinstance(node, Mapping):
            if not node:
                raise ValueError("Empty input mapping")
            for name in sorted(node):
                visit(node[name], [*key, name], n)
            return
        if not isinstance(node, (np.ndarray, torch.Tensor)) or not node.ndim or not node.shape[0]:
            raise ValueError("Expected a batched model input")
        units, residual = divmod(node.shape[0], n)
        if residual or 0 in node.shape:
            raise ValueError("Cannot split model input into aligned rows")
        shape = [units, *node.shape[1:]]
        header = json.dumps([key, str(node.dtype), shape], separators=(",", ":")).encode() + b"\x00"
        if isinstance(node, torch.Tensor):
            if node.device.type != "cpu":
                raise ValueError("Hash the CPU batch before device placement")
            raw = node.detach().contiguous().view(torch.uint8).numpy()
        else:
            if node.dtype.hasobject:
                raise ValueError("Expected numeric state")
            raw = np.ascontiguousarray(node)
        data = memoryview(raw).cast("B")
        count = len(data)//n
        if segments is not None:
            # Retain even temporary contiguous arrays until all rows have been checked.
            segments.append((header, data.toreadonly(), count))
            return
        for i, stream in enumerate(streams):
            stream.update(header)
            stream.update(data[i*count:(i+1)*count])

    visit(batch, ["input"], width)
    visit(state, ["state"], size)
    if segments is not None:
        from concurrent.futures import wait

        def hash_row(i):
            for header, data, count in segments:
                streams[i].update(header)
                streams[i].update(data[i*count:(i+1)*count])

        # No GPU work on this payload, buffer reuse or publication before the
        # last read completes. Drain already submitted work even on failure.
        pending = []
        try:
            for i in range(size):
                pending.append(executor.submit(hash_row, i))
        finally:
            wait(pending)
        for future in pending:
            future.result()
    return [h.hexdigest() for h in streams]
