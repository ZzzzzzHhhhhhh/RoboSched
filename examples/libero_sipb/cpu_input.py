"""A private CPU-only GR00T input processor. No model, CUDA context or network endpoint.

A socket carries bounded JSON descriptors. One anonymous mapping carries
the numeric storage in alternating directions. Both receivers own a copy
before granting reuse, including the overlapped path. No pickled input.
"""
from __future__ import annotations

import copy
import json
import math
import mmap
import os
import subprocess
import sys
import tempfile
import threading
import time
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace

_BYTES = 64 << 20
_HEADER = 1 << 20
_DTYPES = ("bfloat16", "float32", "float16", "float64", "int64", "int32", "int16", "int8", "uint8", "bool")


def write(arena, obj):
    """Pack dense CPU tensors and arrays in traversal order, retaining their exact bytes."""
    import numpy as np
    import torch

    pos = 0

    def store(data, kind, dtype, shape):
        nonlocal pos
        if not 0 < len(shape) <= 16 or min(shape) < 1 or dtype not in _DTYPES:
            raise ValueError("Unsupported input type or dimensions")
        buf = memoryview(data).cast("B")
        end = pos + len(buf)
        if end > len(arena):
            raise ValueError("Unsupported or oversized input array")
        arena[pos:end] = buf
        pos = end
        return [kind, dtype, list(shape)]

    def visit(x):
        if type(x) is dict and all(type(k) is str for k in x):
            return {k: visit(v) for k, v in x.items()}
        if type(x) in (tuple, list):
            return ["tuple" if type(x) is tuple else "list", [visit(v) for v in x]]
        if type(x) in (str, int, float, bool) or x is None:
            return x
        if type(x) is torch.Tensor and x.ndim and x.device.type == "cpu" and not x.requires_grad:
            raw = x.detach().contiguous().view(torch.uint8).numpy()
            return store(raw, "tensor", str(x.dtype).removeprefix("torch."), x.shape)
        if type(x) is np.ndarray and x.dtype.isnative and not x.dtype.hasobject:
            return store(np.ascontiguousarray(x), "array", str(x.dtype), x.shape)
        raise ValueError(f"Unsupported input type {type(x)}")

    tree = visit(obj)
    wire = json.dumps([tree, pos], allow_nan=False, separators=(",", ":")).encode()
    if len(wire) > _HEADER:
        raise ValueError("Input metadata too large")
    return wire, pos


def read(arena, wire):
    import numpy as np
    import torch

    if len(wire) > _HEADER:
        raise ValueError("Input metadata too large")
    tree, size = json.loads(wire)
    if type(size) is not int or not 0 <= size <= len(arena):
        raise ValueError("Incorrect payload size")
    pos = 0

    def visit(x):
        nonlocal pos
        if type(x) is dict:
            return {k: visit(v) for k, v in x.items()}
        if type(x) is not list:
            if type(x) is float and not math.isfinite(x):
                raise ValueError("Invalid input scalar")
            return x
        if len(x) == 2 and x[0] in ("tuple", "list") and type(x[1]) is list:
            unpack = tuple if x[0] == "tuple" else list
            return unpack(map(visit, x[1]))
        if (len(x) != 3 or x[0] not in ("tensor", "array") or x[1] not in _DTYPES or
                type(x[2]) is not list or not 0 < len(x[2]) <= 16 or
                any(type(n) is not int or n < 1 or n > len(arena) for n in x[2])):
            raise ValueError("Invalid array descriptor")
        kind, code, shape = x
        if kind == "array" and code == "bfloat16":
            raise ValueError("Only CPU tensors may have bfloat16 storage")
        count = math.prod(shape)
        item = 2 if code == "bfloat16" else np.dtype(code).itemsize
        start, pos = pos, pos + count*item
        if pos > size:
            raise ValueError("Truncated input buffer")
        # Neither side can observe the next write through a returned tensor.
        raw = np.frombuffer(arena, dtype=np.uint8, count=pos-start, offset=start).copy()
        if kind == "tensor":
            return torch.from_numpy(raw).view(getattr(torch, code)).reshape(shape)
        return raw.view(code).reshape(shape)

    result = visit(tree)
    if pos != size:
        raise ValueError("Unconsumed input bytes")
    return result


def identical(x, y):
    """Compare both actual and padded rows, including signed zeros."""
    import numpy as np
    import torch

    if type(x) is not type(y):
        return False
    if type(x) is dict:
        return list(x) == list(y) and all(identical(x[k], y[k]) for k in x)
    if type(x) in (list, tuple):
        return len(x) == len(y) and all(identical(a, b) for a, b in zip(x, y))
    if type(x) is torch.Tensor:
        return (x.dtype == y.dtype and x.shape == y.shape and
                torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)))
    if type(x) is np.ndarray:
        return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
    return x == y


def key_order(obj):
    """The pinned collator iterates an unordered set of modality names."""
    if type(obj) is dict:
        return {k: key_order(v) for k, v in obj.items()}
    return None


def reorder(keys, obj):
    if keys is None and type(obj) is not dict:
        return obj
    if type(keys) is not dict or type(obj) is not dict or keys.keys() != obj.keys():
        raise ValueError("Processor changed the input fields")
    return {k: reorder(sub, obj[k]) for k, sub in keys.items()}


def _processor(cfg):
    from groot_libero_sipb_policy import GrootN17LiberoSIPBPolicy
    import gr00t.model  # noqa: F401  Register the checkpoint processor.
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from transformers import AutoProcessor
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise RuntimeError("The preprocessing child must be CPU only")
    root = Path(cfg["checkpoint"])
    folder = root/"processor" if (root/"processor").is_dir() and not (root/"processor_config.json").exists() else root
    # Only the pinned processor methods are used. The regular constructor
    # also loads the network, which belongs exclusively to the parent.
    agent = Gr00tPolicy.__new__(Gr00tPolicy)
    agent.embodiment_tag = EmbodimentTag.LIBERO_PANDA
    agent.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    agent.processor.eval()
    agent.modality_configs = {k: v for k, v in agent.processor.get_modality_configs()[
        agent.embodiment_tag.value].items() if k != "rl_info"}
    agent.collate_fn = agent.processor.collator
    agent.language_key = agent.modality_configs["language"].modality_keys[0]
    policy = GrootN17LiberoSIPBPolicy(mode="sipb_sync", canonical_b=cfg["width"],
                                    canonical_l=cfg["length"], base_seed=cfg["seed"])
    policy.policy = agent
    policy.pad_id = cfg["pad_id"]
    return policy


def _child(pipe, arena):
    from input_layout import Layout
    import torch

    config = json.loads(pipe.recv_bytes(_HEADER))
    policy = _processor(config)
    layout = Layout(policy.policy)
    pipe.send_bytes(json.dumps(sorted(os.sched_getaffinity(0))).encode())
    while True:
        try:
            wire = pipe.recv_bytes(_HEADER)
        except EOFError:
            return
        if wire == b"reset":
            layout.select("direct")
            pipe.send_bytes(b"ready")
            continue
        jobs = read(arena, wire)
        observations = tuple(SimpleNamespace(features=f, episode_id=i, step=s) for f, i, s in jobs)
        payload = policy.prepare_batch(observations)
        if torch.cuda.is_initialized():
            raise RuntimeError("Unexpected CUDA context in the processor")
        reply, _ = write(arena, (payload, layout.summary(), time.process_time()))
        pipe.send_bytes(reply)


class Producer:
    """At most one preparation is outstanding. The execution thread may run concurrently."""

    def __init__(self, policy, checkpoint):
        self._lock = threading.Lock()
        self._pipe, child = Pipe()
        self._process = None
        self._arena = None
        try:
            # Avoid writing image buffers to a network-backed temporary directory.
            with (os.fdopen(os.memfd_create("robosched-input"), "w+b") if hasattr(os, "memfd_create")
                  else tempfile.TemporaryFile()) as temp:
                temp.truncate(_BYTES)
                self._arena = mmap.mmap(temp.fileno(), _BYTES)
                self._process = subprocess.Popen(
                    [sys.executable, "-B", str(Path(__file__).resolve()), str(child.fileno()), str(temp.fileno())],
                    pass_fds=(child.fileno(), temp.fileno()), stdin=subprocess.DEVNULL,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
                )
            child.close()
            message = dict(width=policy.canonical_b, length=policy.canonical_l, seed=policy.base_seed,
                           pad_id=policy.pad_id, checkpoint=str(checkpoint))
            cpus = json.loads(self._transfer(json.dumps(message).encode()))
            if cpus != sorted(os.sched_getaffinity(0)):
                raise RuntimeError("CPU input child left the policy mask")
        except BaseException:
            self.close(failed=True)
            raise
        finally:
            child.close()

    def _transfer(self, message):
        self._pipe.send_bytes(message)
        if not self._pipe.poll(300):
            raise TimeoutError("CPU input process did not reply")
        return self._pipe.recv_bytes(_HEADER)

    def reset(self):
        with self._lock:
            if self._transfer(b"reset") != b"ready":
                raise RuntimeError("CPU input process failed to reset")

    def prepare(self, observations):
        with self._lock:
            wire, sent = write(self._arena, [(o.features, o.episode_id, o.step) for o in observations])
            response = self._transfer(wire)
            payload, layout, cpu = read(self._arena, response)
            return payload, layout, cpu, sent, json.loads(response)[1]

    def close(self, *, failed=False):
        self._pipe.close()
        p = self._process
        if p:
            if failed and p.poll() is None:
                p.terminate()
            try:
                status = p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
                status = p.wait()
        if self._arena is not None:
            self._arena.close()
            self._arena = None
        if p and status and not failed:
            raise RuntimeError(f"CPU input process exited with status {status}")


class Preparation:
    """Alternate local and isolated preparation only at a drained job boundary."""

    def __init__(self, policy, checkpoint, audit):
        from input_layout import Layout

        self.policy, self.checkpoint, self.audit = policy, checkpoint, audit
        self.layout = Layout(policy.policy)
        self.helper = None
        self.external = {}
        self.isolated = False
        self.total_cpu = 0.0

    def select(self, mode):
        self.isolated = mode == "isolated"
        self.layout.select("original" if self.isolated else mode)
        if self.isolated:
            if not self.audit:
                raise ValueError("Isolated inputs require tensor auditing")
            if self.helper is None:
                self.helper = Producer(self.policy, self.checkpoint)
            self.helper.reset()
            self.checked = {}
            self.sent = self.received = self.calls = 0
            self.elapsed = 0.0
            self.base_cpu = self.total_cpu

    def prepare(self, observations):
        if not self.isolated:
            return self.policy.prepare_batch(observations)
        start = time.monotonic()
        data, self.external, self.total_cpu, sent, received = self.helper.prepare(observations)
        n = len(observations)
        if data[3] != n or len(data[2]) != self.policy.canonical_b:
            raise ValueError("Wrong input batch size")
        check = n not in self.checked
        if check:
            # The shallow copy keeps the authoritative processor and avoids
            # charging padded slots and preparation time to this job twice.
            expected = copy.copy(self.policy).prepare_batch(observations)
            order = (key_order(expected[0]), key_order(expected[1]))
        else:
            order = self.checked[n]
        # Restore this interpreter's iteration order before comparing all
        # bytes and before calling the unchanged GPU execution method.
        data = (reorder(order[0], data[0]), reorder(order[1], data[1]), *data[2:])
        if check:
            if not identical(expected[:4], data[:4]):
                raise ValueError("Isolated inputs differ from local CPU preparation")
            self.checked[n] = order
        self.policy.padded_slots += self.policy.canonical_b-n
        self.policy.prep_ms_sum += data[4]
        self.calls += 1
        self.sent += sent
        self.received += received
        self.elapsed += time.monotonic()-start
        return data

    def summary(self):
        local = self.layout.summary()
        if self.helper is None:
            return local
        for k in ("packed_batches", "packed_images", "interleaved_views", "direct_images"):
            local[k] = local.get(k, 0) + self.external.get(k, 0)
        if self.isolated:
            for k in ("pixel_binary_sha256", "checked_pixel_shapes"):
                local[k] = self.external[k]
            local["processor_child"] = dict(calls=self.calls, widths=sorted(self.checked), sent=self.sent,
                                            received=self.received, elapsed_s=self.elapsed,
                                            cpu_s=self.total_cpu-self.base_cpu)
        return local

    def close(self):
        if self.helper is not None:
            self.helper.close()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as _pipe, mmap.mmap(int(sys.argv[2]), _BYTES) as _arena:
        _child(_pipe, _arena)
