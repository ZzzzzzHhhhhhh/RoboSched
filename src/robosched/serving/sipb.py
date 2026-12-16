"""Schedule-Invariant Pipelined Micro-Batching (SIPB) primitives and capacity planning.

Control the shape and random stream of policy calls, then check the resulting
trajectories on the actual adapter and device.

1. Stateless per-(episode_id, step) cryptographic seeding (`query_seed`) +
   independent per-slot noise injection (`PerItemRandnContext`).
2. Canonical sequence-length locking (`pad_left_sequence_tensors`) on nested
   `Mapping` / HuggingFace `BatchFeature` structures, respecting tokenizer pad side.
3. Post-collation tensor padding (`pad_collated_batch`) to canonical batch width `B*`
   so padded slots incur zero CPU image/text preprocessing cost while preserving
   bit-exact GPU tensor layouts (including concatenated vision-patch tensors).
4. Discrete worker sizing for a declared width or a legacy fluid estimate.
5. Adapter checks (`audit_schedule_invariance`) covering order reversal,
   circular slot shift, tail clone padding, and heterogeneous-neighbor invariance.
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any


def query_seed(base_seed: int | str, episode_id: str, step: int) -> int:
    """Derive a cross-process, schedule-invariant 63-bit RNG seed for one query."""
    key = f"robosched-query-v1/{base_seed}/{episode_id}/{int(step)}"
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little") & (
        (1 << 63) - 1
    )


def pad_sequence_tensors(
    obj: Any,
    target_len: int,
    pad_token_id: int,
    *,
    pad_side: str = "left",
    seq_keys: tuple[str, ...] = ("input_ids", "attention_mask"),
) -> Any:
    """Pad 2D sequence tensors in a nested Mapping (dict / BatchFeature) to `target_len`.

    Raises ValueError if any sequence exceeds `target_len` so canonical shape locking
    never silently breaks schedule invariance.
    """
    if target_len <= 0:
        return obj
    if pad_side not in ("left", "right"):
        raise ValueError(f"pad_side must be 'left' or 'right', got {pad_side!r}")
    import torch

    def _walk(node: Any) -> None:
        if not isinstance(node, Mapping):
            return
        for key in list(node.keys()):
            val = node[key]
            if key in seq_keys and torch.is_tensor(val) and val.ndim == 2:
                cur_len = int(val.shape[1])
                if cur_len > target_len:
                    raise ValueError(
                        f"Sequence length {cur_len} for {key!r} exceeds canonical L*={target_len}"
                    )
                if cur_len < target_len:
                    pad_n = target_len - cur_len
                    fill = 0 if key == "attention_mask" else int(pad_token_id)
                    pad_spec = (pad_n, 0) if pad_side == "left" else (0, pad_n)
                    node[key] = torch.nn.functional.pad(val, pad_spec, value=fill)
            elif isinstance(val, Mapping):
                _walk(val)

    _walk(obj)
    return obj


def pad_collated_batch(obj: Any, real_b: int, canonical_b: int) -> Any:
    """Pad already-collated tensors from `real_b` to `canonical_b` by cloning slot 0.

    Supports both standard `(B, ...)` tensors and concatenated multi-patch/multi-view
    tensors whose leading dimension is `real_b * unit` (e.g., Qwen3-VL `pixel_values`
    and `image_grid_thw`). Avoids running CPU image/text preprocessing on dummy slots.
    """
    if real_b <= 0:
        raise ValueError(f"real_b must be positive, got {real_b}")
    if canonical_b < real_b:
        raise ValueError(f"canonical_b ({canonical_b}) < real_b ({real_b})")
    pad_n = canonical_b - real_b
    if pad_n == 0:
        return obj

    import torch

    def _pad(node: Any) -> Any:
        if isinstance(node, Mapping):
            return {k: _pad(v) for k, v in node.items()}
        if torch.is_tensor(node):
            if node.ndim < 1 or int(node.shape[0]) % real_b != 0:
                raise ValueError(
                    f"Tensor shape {tuple(node.shape)} is not divisible by real_b={real_b}"
                )
            unit = int(node.shape[0]) // real_b
            rep_shape = (pad_n,) + (1,) * (node.ndim - 1)
            rep = node[:unit].repeat(rep_shape)
            return torch.cat([node, rep], dim=0)
        return node

    return _pad(obj)


class PerItemRandnContext:
    """Context manager injecting independent per-slot `torch.Generator` draws into `torch.randn`.

    Matches batched noise tensors of shape `(len(seeds), ...)` with rank >= 2 so flow-matching
    or diffusion VLA heads receive identical initial noise for each `(episode_id, step)`
    regardless of batch size, slot position, or co-batched neighbors.
    """

    def __init__(self, seeds: Sequence[int], *, min_ndim: int = 3) -> None:
        self.seeds = [int(s) for s in seeds]
        self.min_ndim = int(min_ndim)
        self._orig: Any = None
        self.used: int = 0

    def __enter__(self) -> PerItemRandnContext:
        import torch

        self._orig = torch.randn
        orig = self._orig
        seeds = self.seeds
        min_ndim = self.min_ndim
        owner = threading.get_ident()

        def _patched(*args: Any, **kwargs: Any) -> Any:
            # A CPU input thread must never consume a policy query's seed.
            if threading.get_ident() != owner:
                return orig(*args, **kwargs)
            size = kwargs.get("size", None)
            if size is None and args:
                size = args[0] if isinstance(args[0], (tuple, list)) else args
            if (
                isinstance(size, (tuple, list))
                and len(size) >= min_ndim
                and int(size[0]) == len(seeds)
            ):
                device = kwargs.get("device", None)
                dtype = kwargs.get("dtype", None)
                row_shape = (1,) + tuple(int(d) for d in size[1:])
                rows = []
                for sd in seeds:
                    gen = torch.Generator(device=device)
                    gen.manual_seed(sd)
                    rows.append(orig(row_shape, generator=gen, device=device, dtype=dtype))
                self.used += 1
                return torch.cat(rows, dim=0)
            return orig(*args, **kwargs)

        torch.randn = _patched
        return self

    def __exit__(self, *exc: Any) -> None:
        import torch

        if self._orig is not None:
            torch.randn = self._orig
            self._orig = None


@dataclass(frozen=True)
class SIPBProfilePoint:
    """Measured single-replica latency and memory profile at batch width `batch_size`."""

    batch_size: int
    prep_ms: float
    gpu_ms: float
    vram_gib: float


@dataclass(frozen=True)
class SIPBPlan:
    """A planning estimate. Check whole-program throughput before deploying."""

    canonical_b: int
    replicas: int
    workers: int
    async_prep: bool
    cycle_ms: float
    predicted_steps_per_s: float
    estimated_vram_gib: float
    bottleneck: str
    routing_model: str = "fluid"
    saturation_workers: int | None = None
    rate_upper_steps_per_s: float | None = None


def _locked_population(point, replicas, workers, gap, async_prep, routing):
    from robosched.core.population import size_pool

    times = [Fraction(str(t)) for t in (point.prep_ms, point.gpu_ms, gap)]
    scale = math.lcm(*(x.denominator for x in times))
    ticks = [int(x * scale) for x in times]
    plan = size_pool(workers, replicas, point.batch_size, *ticks, overlap=async_prep, routing=routing)
    return plan, 1000 * scale


def plan_sipb_pipeline(
    profile: Sequence[SIPBProfilePoint],
    *,
    sim_chunk_ms: float,
    action_horizon: int,
    gpu_vram_gib: float,
    worker_vram_gib: float = 0.45,
    max_workers: int = 32,
    max_replicas: int = 2,
    vram_headroom_gib: float = 2.0,
    allow_async_prep: bool = False,
    async_prep_min_gain: float = 0.08,
    canonical_b: int | None = None,
    routing: str | None = None,
) -> SIPBPlan:
    """Choose a configuration under worker and GPU memory limits.

    Models a closed-loop evaluation pool with `g` policy replicas, canonical batch width
    `B*`, and `K` simulator workers where each worker spends `sim_chunk_ms` between policy
    queries and advances `action_horizon` simulator steps per query. Set
    `canonical_b` to lock the protocol and size indivisible calls. Default
    routing for this mode is modulo assignment. Pooled estimates assume
    flexible assignment to identical independent lanes. Unlocked legacy
    calls retain the continuous-rate approximation across profile points.
    Use measured times at the intended concurrency and recheck the result.
    """
    if not profile:
        raise ValueError("profile must contain at least one SIPBProfilePoint")
    if canonical_b is None and routing is not None:
        raise ValueError("Select canonical_b before choosing a routing model")
    locked = canonical_b is not None
    if locked and (type(canonical_b) is not int or canonical_b < 1
                   or routing not in (None, "fixed", "pooled")):
        raise ValueError("Expected a positive canonical width and fixed or pooled routing")
    if (any(type(n) is not int or n <= 0 for n in (action_horizon, max_workers, max_replicas))
            or any(not math.isfinite(v) or v < 0 for v in
                   (sim_chunk_ms, gpu_vram_gib, worker_vram_gib, vram_headroom_gib, async_prep_min_gain))
            or sim_chunk_ms == 0 or gpu_vram_gib <= vram_headroom_gib):
        raise ValueError("Invalid service times, concurrency, memory or preparation budget")
    usable_vram = Fraction(str(gpu_vram_gib)) - Fraction(str(vram_headroom_gib))

    best: SIPBPlan | None = None
    for pt in profile:
        b = pt.batch_size
        if (type(b) is not int or b < 1 or (locked and b != canonical_b)
                or not all(math.isfinite(x) for x in (pt.gpu_ms, pt.prep_ms, pt.vram_gib))
                or pt.gpu_ms <= 0.0 or pt.prep_ms < 0.0 or pt.vram_gib < 0):
            continue
        sync_ms = pt.prep_ms + pt.gpu_ms
        async_ms = max(pt.prep_ms, pt.gpu_ms)
        # Only enable async prep when explicitly supported and CPU prep is substantial.
        use_async = allow_async_prep and ((sync_ms - async_ms) / sync_ms >= async_prep_min_gain)
        cycle_ms = async_ms if use_async else sync_ms

        for g in range(1, max(1, int(max_replicas)) + 1):
            policy_vram = g * Fraction(str(pt.vram_gib))
            if policy_vram > usable_vram:
                continue
            max_k_vram = (
                (usable_vram - policy_vram) // Fraction(str(worker_vram_gib))
                if worker_vram_gib > 0.0
                else max_workers
            )
            k_cap = min(int(max_workers), max_k_vram)
            if k_cap < 1:
                continue
            estimates = {}
            if locked:
                model = routing or "fixed"
                pool, ticks_s = _locked_population(pt, g, k_cap, sim_chunk_ms, use_async, model)
                k_eff = pool.workers
                thr = float(pool.lower * ticks_s * action_horizon)
                estimates.update(routing_model=model, saturation_workers=pool.saturation,
                                 rate_upper_steps_per_s=round(float(pool.upper * ticks_s * action_horizon), 3))
                bottleneck = pool.bottleneck
            else:
                k_star = math.ceil(g * b * (1.0 + sim_chunk_ms / cycle_ms))
                k_eff = max(1, min(k_cap, k_star))
                gpu_cap_sps = (g * b * action_horizon) / (cycle_ms / 1000.0)
                sim_cap_sps = (k_eff * action_horizon) / ((sim_chunk_ms + cycle_ms) / 1000.0)
                thr = min(gpu_cap_sps, sim_cap_sps)
                if thr == gpu_cap_sps:
                    bottleneck = "prep" if (use_async and pt.prep_ms > pt.gpu_ms) else "gpu"
                else:
                    bottleneck = "sim_workers"
            est_vram = float(policy_vram) + k_eff * worker_vram_gib

            cand = SIPBPlan(
                canonical_b=b,
                replicas=g,
                workers=k_eff,
                async_prep=use_async,
                cycle_ms=round(cycle_ms, 3),
                predicted_steps_per_s=round(thr, 3),
                estimated_vram_gib=round(est_vram, 3),
                bottleneck=bottleneck,
                **estimates,
            )
            if best is None or (
                cand.predicted_steps_per_s > best.predicted_steps_per_s + 1e-6
                or (
                    abs(cand.predicted_steps_per_s - best.predicted_steps_per_s) <= 1e-6
                    and cand.estimated_vram_gib < best.estimated_vram_gib
                )
            ):
                best = cand

    if best is None:
        raise ValueError("No valid profile fits the width, worker and GPU memory budgets")
    return best


def audit_schedule_invariance(
    act_batch_fn: Callable[[Sequence[Any]], Sequence[Any]],
    samples: Sequence[Any],
    canonical_b: int,
) -> dict[str, dict[str, Any]]:
    """Certify a batched policy implementation across 4 schedule-invariance perturbations.

    Requires at least `canonical_b + 1` heterogeneous samples (ideally spanning distinct
    tasks and instruction lengths). Returns per-test `{exact_count, total, bit_exact,
    max_abs_diff}` using numpy array comparison.
    """
    import numpy as np

    if canonical_b < 2:
        raise ValueError("canonical_b must be >= 2 for schedule-invariance audit")
    if len(samples) < canonical_b + 1:
        raise ValueError(f"Need at least {canonical_b + 1} samples, got {len(samples)}")

    head = list(samples[:canonical_b])
    base = [np.asarray(x) for x in act_batch_fn(head)]

    rev_out = [np.asarray(x) for x in act_batch_fn(list(reversed(head)))][::-1]
    shift_in = head[1:] + head[:1]
    shift_raw = [np.asarray(x) for x in act_batch_fn(shift_in)]
    shift_out = [shift_raw[-1]] + shift_raw[:-1]
    clone_out = [np.asarray(x) for x in act_batch_fn([head[0]])]
    neighbor_in = [head[0]] + list(samples[1 : canonical_b])
    neighbor_in[-1] = samples[canonical_b]
    neighbor_out = [np.asarray(x) for x in act_batch_fn(neighbor_in)][:1]

    checks = {
        "order_reversal": (rev_out, base),
        "circular_shift": (shift_out, base),
        "tail_clone_pad": (clone_out, base[:1]),
        "heterogeneous_neighbors": (neighbor_out, base[:1]),
    }
    report: dict[str, dict[str, Any]] = {}
    for name, (cand, ref) in checks.items():
        exact_n = sum(1 for a, b in zip(cand, ref) if np.array_equal(a, b))
        max_diff = max(float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) for a, b in zip(cand, ref))
        report[name] = {
            "exact_count": exact_n,
            "total": len(ref),
            "bit_exact": exact_n == len(ref),
            "max_abs_diff": max_diff,
        }
    return report
