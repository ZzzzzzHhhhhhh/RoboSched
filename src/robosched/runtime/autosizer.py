"""Shared-GPU headroom-aware safe auto-sizer (`--gpus auto`).

Unlike exclusive-GPU autotuners that consume ~500s and assume 100% empty cards,
RoboSched inspects live GPU free VRAM, GPU utilization, and host CPU count in <1s
and selects safe per-GPU `(concurrency K, replicas g, cpuset)` respecting a VRAM
safety reserve for co-resident users.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GPUProbe:
    index: str
    name: str
    memory_used_mib: int
    memory_free_mib: int
    memory_total_mib: int
    utilization_pct: int

    @property
    def free_gib(self) -> float:
        return self.memory_free_mib / 1024.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "memory_used_mib": self.memory_used_mib,
            "memory_free_mib": self.memory_free_mib,
            "memory_total_mib": self.memory_total_mib,
            "utilization_pct": self.utilization_pct,
        }


def probe_local_gpus() -> list[GPUProbe]:
    """Query local NVIDIA GPUs via `nvidia-smi`; returns empty list if unavailable."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=8)
    except Exception:
        return []
    probes: list[GPUProbe] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            probes.append(
                GPUProbe(
                    index=parts[0],
                    name=parts[1],
                    memory_used_mib=int(float(parts[2])),
                    memory_free_mib=int(float(parts[3])),
                    memory_total_mib=int(float(parts[4])),
                    utilization_pct=int(float(parts[5])),
                )
            )
        except ValueError:
            continue
    return probes


def auto_plan_local_nodes(
    *,
    gpu_ids: list[str] | None = None,
    max_gpus: int = 4,
    model_vram_gib: float = 8.0,
    worker_vram_gib: float = 0.6,
    reserve_vram_gib: float = 6.0,
    max_replicas_per_gpu: int = 2,
    workers_per_replica: int = 2,
    max_concurrency_per_gpu: int = 4,
    max_util_pct: int = 80,
    cpus_per_node: int | None = None,
) -> list[dict[str, Any]]:
    """Compute safe, non-overlapping node specs from live local GPU headroom.

    Returns a list of dicts: `node_id`, `gpu_device`, `concurrency`, `replicas`,
    `cpu_set`, `gpu_name`, `free_gib`, `utilization_pct`.
    """
    probes = probe_local_gpus()
    if not probes:
        raise RuntimeError("No NVIDIA GPUs detected via nvidia-smi.")

    if gpu_ids is not None:
        wanted = {str(g).strip() for g in gpu_ids}
        selected = [p for p in probes if p.index in wanted]
        if not selected:
            raise RuntimeError(f"Requested GPUs {sorted(wanted)} not found in nvidia-smi output.")
    else:
        # Rank candidates by free VRAM descending, preferring idle GPUs.
        eligible = [
            p
            for p in probes
            if p.free_gib >= (model_vram_gib + worker_vram_gib + reserve_vram_gib)
            and p.utilization_pct <= max_util_pct
        ]
        eligible.sort(key=lambda p: (-p.free_gib, p.utilization_pct, int(p.index)))
        selected = eligible[: max(1, int(max_gpus))]

    if not selected:
        raise RuntimeError(
            f"No GPUs meet safety threshold (free >= {model_vram_gib + worker_vram_gib + reserve_vram_gib:.1f} GiB "
            f"and util <= {max_util_pct}%)."
        )

    total_cpus = os.cpu_count() or 8
    # Keep at least 20% host CPUs unpinned on shared servers unless explicitly requested.
    usable_cpus = max(len(selected) * 2, int(total_cpus * 0.75))
    per_node_cpus = cpus_per_node or min(16, max(2, usable_cpus // len(selected)))

    plans: list[dict[str, Any]] = []
    cpu_cursor = 0
    for idx, gpu in enumerate(selected):
        usable_vram = max(0.0, gpu.free_gib - reserve_vram_gib)
        # Fit as many replicas as safe VRAM headroom allows (capped by utilization).
        g = int(usable_vram // max(1.0, model_vram_gib + workers_per_replica * worker_vram_gib))
        g = max(1, min(max_replicas_per_gpu, g))
        if gpu.utilization_pct >= 50:
            # Conservative concurrency on busy shared GPUs.
            g = 1
        k = min(max_concurrency_per_gpu, g * workers_per_replica)
        if gpu.utilization_pct >= 50:
            k = min(k, max(1, workers_per_replica // 2))
        # Ensure at least 2 CPUs per worker when host has sufficient cores.
        k = max(1, min(k, max(1, per_node_cpus // 2)))

        c_lo = cpu_cursor
        c_hi = min(total_cpus - 1, cpu_cursor + per_node_cpus - 1)
        cpu_set = f"{c_lo}-{c_hi}" if c_lo <= c_hi else None
        cpu_cursor = c_hi + 1

        plans.append(
            {
                "node_id": f"node{idx}",
                "gpu_device": gpu.index,
                "concurrency": k,
                "replicas": g,
                "cpu_set": cpu_set,
                "gpu_name": gpu.name,
                "free_gib": round(gpu.free_gib, 2),
                "utilization_pct": gpu.utilization_pct,
            }
        )
    return plans
