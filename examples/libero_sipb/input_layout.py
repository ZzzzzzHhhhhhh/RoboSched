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
from collections.abc import Mapping
from pathlib import Path

_QWEN = "09bfa9b17df7c3f0c6159bc34008ee50f21d2472cd5bae7e5c21ba1ca13a423c"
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


def attach(policy, *, enabled=lambda: True):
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
        normal = image.rescale_and_normalize(
            pixels, args["do_rescale"], args["rescale_factor"], args["do_normalize"],
            args["image_mean"], args["image_std"],
        )
        values, grid = arrange(normal, p, m, t)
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

    def select(self, mode):
        if mode not in ("original", "dense"):
            raise ValueError("Unknown CPU input layout")
        if mode == "dense" and not self.counters:
            self.counters = attach(self.policy, enabled=lambda: self.dense)
        self.dense = mode == "dense"


def model_inputs(payload, width):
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
        for i, stream in enumerate(streams):
            stream.update(header)
            stream.update(data[i*count:(i+1)*count])

    visit(batch, ["input"], width)
    visit(state, ["state"], size)
    return [h.hexdigest() for h in streams]
