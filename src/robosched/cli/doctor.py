"""Preflight cluster and environment diagnostics (`robosched doctor`)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from robosched.runtime.autosizer import auto_plan_local_nodes, probe_local_gpus


def _check_disk(path: Path, min_gib: float = 5.0) -> dict[str, Any]:
    target = path if path.exists() else path.parent
    usage = shutil.disk_usage(target)
    free_gib = usage.free / (1024**3)
    return {
        "path": str(path),
        "free_gib": round(free_gib, 2),
        "ok": free_gib >= min_gib,
        "min_gib": min_gib,
    }


def _check_dir_write_latency_ms(path: Path) -> dict[str, Any]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        tmp = path / f".robosched_probe_{os.getpid()}"
        tmp.write_text("ok\n", encoding="utf-8")
        _ = tmp.read_text(encoding="utf-8")
        tmp.unlink()
        ms = (time.perf_counter() - t0) * 1000.0
        return {"path": str(path), "writable": True, "latency_ms": round(ms, 2), "ok": ms < 50.0}
    except Exception as exc:
        return {"path": str(path), "writable": False, "error": str(exc), "ok": False}


def _check_remote_ssh(host: str) -> dict[str, Any]:
    cmd = [
        "ssh",
        "-nT",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=6",
        "-o", "ConnectionAttempts=1",
        "-o", "ClearAllForwardings=yes",
        "-o", "StrictHostKeyChecking=yes",
        host,
        "hostname && nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv,noheader",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=12)
        lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
        return {
            "host": host,
            "ok": True,
            "hostname": lines[0] if lines else host,
            "gpus": lines[1:],
        }
    except Exception as exc:
        return {"host": host, "ok": False, "error": str(exc)}


def run_doctor(
    *,
    local_scratch: Path | None = None,
    runtime_dir: Path | None = None,
    checkpoint: Path | None = None,
    model_vram_gib: float = 8.0,
    reserve_vram_gib: float = 6.0,
    max_gpus: int = 4,
    ssh_hosts: list[str] | None = None,
) -> dict[str, Any]:
    """Run local and optional remote preflight checks and print a concise report."""
    report: dict[str, Any] = {"ok": True}

    # 1. Local GPU probe & safe auto-plan preview.
    gpus = probe_local_gpus()
    report["gpus"] = [g.to_dict() for g in gpus]
    print("=== [1/4] Local GPUs & Safe Auto-Sizer Preview ===")
    if not gpus:
        print("  [WARN] nvidia-smi unavailable or no GPUs detected.")
        report["ok"] = False
    else:
        for g in gpus:
            print(
                f"  GPU {g.index}: {g.name:<28} free={g.free_gib:5.1f} GiB / "
                f"{g.memory_total_mib/1024.0:5.1f} GiB  util={g.utilization_pct:3d}%"
            )
        try:
            plan = auto_plan_local_nodes(
                max_gpus=max_gpus,
                model_vram_gib=model_vram_gib,
                reserve_vram_gib=reserve_vram_gib,
            )
            report["recommended_nodes"] = plan
            print(f"  Recommended safe allocation (reserve={reserve_vram_gib:.1f} GiB/GPU):")
            for p in plan:
                print(
                    f"    {p['node_id']}: gpu={p['gpu_device']} K={p['concurrency']} "
                    f"g={p['replicas']} cpus={p['cpu_set']} (free={p['free_gib']} GiB)"
                )
        except Exception as exc:
            print(f"  [WARN] auto-sizer could not select safe GPUs: {exc}")
            report["recommended_nodes"] = []

    # 2. Disk headroom & scratch latency (catch full `/` or NFS stalls!).
    print("\n=== [2/4] Disk Headroom & Scratch I/O Latency ===")
    scratch = local_scratch or Path(tempfile.gettempdir()) / "robosched_probe"
    root_disk = _check_disk(Path("/"), min_gib=5.0)
    scratch_disk = _check_disk(scratch, min_gib=10.0)
    scratch_io = _check_dir_write_latency_ms(scratch)
    tmp_io = _check_dir_write_latency_ms(Path(tempfile.gettempdir()))
    report["storage"] = {
        "root": root_disk,
        "scratch_disk": scratch_disk,
        "scratch_io": scratch_io,
        "tmp_io": tmp_io,
    }
    print(
        f"  / free={root_disk['free_gib']} GiB ({'OK' if root_disk['ok'] else 'LOW'}) | "
        f"scratch ({scratch}) free={scratch_disk['free_gib']} GiB "
        f"write={scratch_io.get('latency_ms', 'ERR')} ms ({'OK' if scratch_io['ok'] else 'WARN'})"
    )
    if not tmp_io["ok"]:
        print(f"  [WARN] /tmp write check failed: {tmp_io.get('error')}")
    if not scratch_disk["ok"] or not scratch_io["ok"]:
        report["ok"] = False

    # 3. Runtime & checkpoint checks.
    print("\n=== [3/4] Backend Runtime & Checkpoint ===")
    rt_ok = True
    if runtime_dir is not None:
        manifest = runtime_dir / "benchmark-manifest.json"
        if manifest.is_file():
            print(f"  [OK] RoboScope runtime manifest found: {manifest}")
        else:
            print(f"  [FAIL] Missing benchmark-manifest.json under {runtime_dir}")
            rt_ok = False
    else:
        print("  [SKIP] --runtime not provided")

    if checkpoint is not None:
        if checkpoint.exists():
            print(f"  [OK] Checkpoint path exists: {checkpoint}")
        else:
            print(f"  [FAIL] Checkpoint path missing: {checkpoint}")
            rt_ok = False
    else:
        print("  [SKIP] --checkpoint not provided")
    report["runtime_ok"] = rt_ok
    if not rt_ok:
        report["ok"] = False

    # 4. Optional remote SSH cluster check.
    print("\n=== [4/4] Remote SSH Nodes ===")
    remote_results = []
    if ssh_hosts:
        for h in ssh_hosts:
            res = _check_remote_ssh(h)
            remote_results.append(res)
            if res["ok"]:
                print(f"  [OK] {h} ({res['hostname']}): {len(res['gpus'])} GPUs visible")
                for gl in res["gpus"][:4]:
                    print(f"       {gl}")
            else:
                print(f"  [FAIL] {h}: {res['error']}")
                report["ok"] = False
    else:
        print("  [SKIP] No --ssh-host specified")
    report["remote"] = remote_results

    print(f"\nDoctor overall status: {'PASS' if report['ok'] else 'WARN/FAIL'}")
    return report
