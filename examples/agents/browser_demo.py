"""Run local MiniWoB++ pages with the same public job API as the mixed example."""
from __future__ import annotations

import argparse
import asyncio
import os
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from statistics import median

from choice_model import model
from miniwob import PAGES, browser_job
from moving import moving_job
from robosched.agents import Limits, run


@asynccontextmanager
async def policy(args):
    if args.checkpoint is None:
        yield None
        return
    async with model(args.model_python, args.checkpoint) as client:
        yield client


async def first_visible(prompt, images, n):
    return 0


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("--moving", action="store_true")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=310)
    parser.add_argument("--live", type=int, default=8)
    parser.add_argument("--mode", choices=("paced", "eager", "adaptive", "window"), default="paced")
    parser.add_argument("--ahead", type=int, default=1)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-python", type=Path)
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.model_python):
        parser.error("Supply the model Python and local checkpoint together")
    if args.seeds < 1 or args.seed < 0 or args.seed+args.seeds > 2**32:
        parser.error("Invalid seed interval")
    if args.checkpoint and "CUDA_VISIBLE_DEVICES" not in os.environ:
        parser.error("Assign a single GPU for the model process")
    from playwright.async_api import async_playwright

    limits = Limits(args.live, 4, 1, args.mode, ahead=args.ahead)
    seeds = range(args.seed, args.seed+args.seeds)
    async with async_playwright() as api, policy(args) as actor:
        browser = await api.chromium.launch()
        try:
            if args.moving:
                select = actor.select if actor else first_visible
                jobs = [moving_job(browser, args.html, seed, select) for seed in seeds]
            else:
                web = actor.web if actor else None
                jobs = [browser_job(browser, args.html, page, seed, policy=web,
                                    activation="read", max_steps=7) for seed in seeds for page in PAGES]
            result = await run(jobs, limits)
            if browser.contexts:
                raise RuntimeError("Context leaked")
        finally:
            await browser.close()
    print("status", dict(Counter(r.status for r in result.results)))
    print("seconds with services ready", round(result.elapsed_ns/1e9, 3))
    values = [a.age_ns for r in result.results for a in r.attempts if a.age_ns is not None]
    if values:
        print("median ms from read start to entering apply", round(median(values)/1e6, 2))
    print("raw page rewards", {r.key: r.score for r in result.results})


if __name__ == "__main__":
    asyncio.run(main())
