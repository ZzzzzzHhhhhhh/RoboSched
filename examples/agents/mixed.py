"""Exercise a shared decision lane on real local browser and robotics tools."""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
from time import monotonic_ns

from choice_model import model
from fetch_sim import TOOLS, fetch_job, fetch_pool
from miniwob import PAGES, browser_job
from robosched.agents import Limits, run

# mode, cap backends separately, retain simulator, prefer a matching worker
VARIANTS = {
    "serial": ("eager", False, False, False),
    "eager": ("eager", False, False, False),
    "capped": ("eager", True, False, False),
    "window": ("window", True, False, False),
    "adaptive": ("adaptive", True, False, False),
    "reset": ("eager", True, True, False),
    "affinity": ("eager", True, True, True),
    "bounded": ("window", True, True, True),
    "planned": ("adaptive", True, True, True),
    "prepare": ("adaptive", True, False, False),
    "reuse": ("adaptive", True, True, True),
    "local": ("adaptive", True, True, True),
    "open": ("eager", True, True, True),
    "fixed": ("window", True, True, True),
}


def simulator_env(packages):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MUJOCO_GL="osmesa",
               PYOPENGL_PLATFORM="osmesa", LP_NUM_THREADS="0", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    env.pop("__EGL_VENDOR_LIBRARY_FILENAMES", None)
    if packages:
        env["PYTHONPATH"] = str(packages.resolve(strict=True))
    return env


def manifest(seeds, order):
    cases = [(kind, seed) for seed in seeds for kind in (*TOOLS, *PAGES)]
    if order == "robots":
        cases.sort(key=lambda x: x[0] not in TOOLS)
    if order == "browsers":
        cases.sort(key=lambda x: x[0] in TOOLS)
    return cases


async def trial(browser, client, args, seeds, arm, tag):
    mode, cap, retain, affinity = VARIANTS[arm]
    live = 1 if arm == "serial" else args.live
    workers = 1 if arm == "serial" else args.workers
    prepare = arm in ("prepare", "reuse", "local", "open", "fixed")
    reorder = arm in ("local", "open", "fixed")
    limits = Limits(live, args.tools, 1, mode, locality=args.locality if reorder else 0)
    slots = {"fetch": workers} if cap else None
    if browser.contexts:
        raise RuntimeError("Expected a clean browser")
    logs, jobs = {}, []
    start = len(client.records)
    t0 = monotonic_ns()
    async with fetch_pool(args.fetch_python, simulator_env(args.fetch_path), workers,
                          retain=retain, affinity=affinity) as pool:
        for name, seed in manifest(seeds, args.order):
            key = f"{name}-{seed}"
            if name in TOOLS:
                logs[key] = {}
                job = fetch_job(pool, name, seed, client.select, log=logs[key], prepare=prepare)
            else:
                logs[key] = []
                job = browser_job(browser, args.html, name, seed, policy=client.web,
                                  activation=args.activation, log=logs[key], max_steps=7)
            jobs.append(job)
        result = await run(jobs, limits, slots=slots)
    wall_ns = monotonic_ns()-t0
    if browser.contexts:
        raise RuntimeError("Browser context leaked")
    turns = sorted((a.deciding, r.key, i) for r in result.results for i, a in enumerate(r.attempts)
                   if a.deciding is not None)
    # The single decision lane establishes a total order of model calls.
    calls = [dict(**rec, key=k, attempt=i) for rec, (_, k, i)
             in zip(client.records[start:], turns, strict=True)]
    report = dict(arm=arm, browser=browser.version, model=client.info, order=args.order,
                  activation=args.activation, seeds=seeds, workers=workers, wall_ns=wall_ns,
                  steps=7, age=0, refresh=0, sessions=logs, reports=asdict(result), calls=calls,
                  hashes={r.key: r.trace for r in result.results})
    with (args.output / (tag+".json")).open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, sort_keys=True)
    ok = {kind: sum(r.score == 1 for r in result.results if r.kind == kind)
          for kind in ("fetch", "browser")}
    print(tag, round(wall_ns/1e9, 3), ok, "calls", len(calls), "reuse",
          sum(x["hit"] for x in logs.values() if isinstance(x, dict)), flush=True)
    return result


def schedule(arms, block):
    for i in range(len(arms)):
        offset = (i+1)//2 if i % 2 else -i//2
        yield arms[(block+offset) % len(arms)]


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch-python", required=True, type=Path)
    parser.add_argument("--fetch-path", type=Path)
    parser.add_argument("--html", required=True, type=Path)
    parser.add_argument("--model-python", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", choices=VARIANTS, default=["serial", "eager", "planned"])
    parser.add_argument("--order", choices=("mixed", "robots", "browsers"), default="mixed")
    parser.add_argument("--activation", choices=("open", "read", "budget"), default="read")
    parser.add_argument("--seed", type=int, default=23000)
    parser.add_argument("--cases", type=int, default=2)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--live", type=int, default=8)
    parser.add_argument("--tools", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--locality", type=int, default=3)
    args = parser.parse_args()
    if (min(args.cases, args.blocks, args.workers, args.live, args.tools, args.seed) < 1
            or args.seed+args.cases*args.blocks > 2**32 or len(set(args.arms)) != len(args.arms)):
        parser.error("Expected positive counts, a valid seed interval and unique variants")
    from playwright.async_api import async_playwright

    args.output.mkdir(parents=True)
    started = monotonic_ns()
    async with async_playwright() as api, model(args.model_python, args.checkpoint) as client:
        browser = await api.chromium.launch()
        try:
            print("services_ready_s", (monotonic_ns()-started)/1e9, client.info, flush=True)
            await trial(browser, client, args, [args.seed-1], "eager", "startup")
            for i in range(args.blocks):
                seeds = list(range(args.seed+i*args.cases, args.seed+(i+1)*args.cases))
                reference = None
                for arm in schedule(args.arms, i):
                    result = await trial(browser, client, args, seeds, arm, f"b{i}{arm}")
                    if reference is None:
                        reference = result
                    print("diff", arm, reference.differences(result), flush=True)
        finally:
            await browser.close()
    print("total_s", (monotonic_ns()-started)/1e9, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
