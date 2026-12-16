"""Event-driven MiniWoB++ moving-items. The page keeps its own ten-second clock.

This is a restricted, local DOM agent. It chooses a point on a visible
circle. It cannot follow the target by ID or substitute new coordinates.
"""
from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from time import monotonic_ns

from miniwob import local_page
from robosched.agents import Changed, Job, Outcome, View, digest


START = """seed => {
    Math.seedrandom(seed);
    core.setDataMode("test");
    core.startEpisodeReal();
    const svg = document.querySelector('#area_svg');
    window.rsTargets = () => {
        const area = svg.getBoundingClientRect();
        const points = [];
        for (const node of svg.querySelectorAll('circle.item')) {
            const r = node.getBoundingClientRect();
            const x = Math.round(r.left + r.width/2);
            const y = Math.round(r.top + r.height/2);
            if (x < area.left || x >= area.right || y < area.top || y >= area.bottom) continue;
            if (document.elementFromPoint(x, y) === node)
                points.push({x, y, cx:x-area.left, cy:y-area.top, id:node.id});
        }
        return points;
    };
    // Only the audit log receives this value. The agent sees a raster
    // and the centers currently visible to it, never the initial layout.
    return svg.outerHTML;
}"""
READ = """async () => {
    if (WOB_DONE_GLOBAL) return {score: WOB_RAW_REWARD_GLOBAL};
    const t = performance.now();
    const targets = rsTargets();
    if (!targets.length) return {t, targets};
    // Copy the visible vector scene and its candidates in one JS task.
    // Later rasterization neither pauses nor changes the source page.
    const svg = document.querySelector('#area_svg').cloneNode(true);
    svg.setAttribute('width', 160);
    svg.setAttribute('height', 160);
    const image = new Image();
    const text = new XMLSerializer().serializeToString(svg);
    image.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(text);
    await image.decode();
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 160;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, 160, 160);
    ctx.drawImage(image, 0, 0);
    return {t, targets, png:canvas.toDataURL().split(',')[1]};
}"""
CLICK = """({point, t, budget}) => {
    const {id, x, y} = point;
    const node = document.elementFromPoint(x, y);
    if (WOB_DONE_GLOBAL || !node || !node.matches('#area_svg circle.item') || node.id !== id)
        return {refused:'changed'};
    const count = () => document.querySelectorAll('#area_svg circle.item').length;
    const before = count();
    const age = performance.now() - t;
    if (budget !== null && age >= budget) return {refused:'expired'};
    node.dispatchEvent(new MouseEvent('click',
        {view: window, bubbles: true, cancelable: true, clientX: x, clientY: y}));
    return {removed:before-count(), ms:age};
}"""


class Motion:
    def __init__(self, page, select, log, wait):
        self.page, self.select, self.log = page, select, log
        if wait:
            self.wait_ready = self._ready

    async def _ready(self):
        handle = await self.page.wait_for_function(
            "() => WOB_DONE_GLOBAL || rsTargets().length > 0", timeout=15000)
        await handle.dispose()

    async def observe(self):
        if not hasattr(self, "wait_ready"):
            # Identical condition when waiting inside a metered tool slot.
            await self._ready()
        frame = await self.page.evaluate(READ)
        self.ack = monotonic_ns()
        if "score" in frame:
            self.log["reward"] = frame["score"]
            return Outcome(digest(frame), frame["score"])
        self.points = frame["targets"]
        self.stamp = frame.pop("t")
        return View(digest(frame), frame)

    async def decide(self, view):
        if not self.points:
            return {"wait": True}
        labels = "\n".join(f"{chr(65+i)}: ({p['cx']}, {p['cy']})" for i, p in enumerate(self.points))
        prompt = ("Click as many moving circles as possible. Select one visible point now. "
                  "Reply with just the letter for the next click.\n" + labels)
        png = base64.b64decode(view.data["png"], validate=True)
        i = await self.select(prompt, [png], len(self.points))
        if type(i) is not int or not 0 <= i < len(self.points):
            raise ValueError("Invalid selection")
        self.log["decisions"] += 1
        return dict(index=i, x=self.points[i]["x"], y=self.points[i]["y"])

    async def apply(self, view, action, deadline_ns):
        if not self.points:
            self.log["lost_ready"] += 1
            return Changed()
        p = self.points[action["index"]]
        if (action["x"], action["y"]) != (p["x"], p["y"]):
            raise ValueError("Point changed after decision")
        budget = None if deadline_ns is None else (deadline_ns-self.ack)/1e6 - 1
        result = await self.page.evaluate(CLICK, dict(point=p, t=self.stamp, budget=budget))
        if "refused" in result:
            self.log["rejected"] += 1
            return Changed(result["refused"])
        self.log["clicks"].append(dict(action=action, **result))
        return Outcome(digest([action, result["removed"]]))


def moving_job(browser, html, seed, select, *, log=None, wait=True, max_refresh=32):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid seed")

    @asynccontextmanager
    async def open_session():
        async with local_page(browser, html, "moving-items") as page:
            data = log if log is not None else {}
            data.update(clicks=[], decisions=0, lost_ready=0, rejected=0, reward=None)
            data["initial"] = digest(await page.evaluate(START, seed))
            yield Motion(page, select, data, wait)

    return Job(f"moving-items-{seed}", open_session, kind="moving",
               max_steps=16, max_refresh=max_refresh)
