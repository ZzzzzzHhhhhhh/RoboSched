"""Controlled browser sessions on a fixed set of local MiniWoB++ tasks.

Each episode gets a new Chromium context. A single JavaScript task checks
the observed revision and performs at most one DOM action. No browser
credentials, remote sites, network APIs or arbitrary agent code are used.
"""
from __future__ import annotations

import hashlib
import re
from copy import deepcopy
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic_ns
from urllib.parse import unquote, urlsplit

from robosched.agents import Changed, Clock, Job, Outcome, View, digest

PAGES = ("click-test", "click-test-2", "click-button", "click-link",
         "click-button-sequence", "click-option", "click-checkboxes")
START = """seed => {
    Math.seedrandom(seed);
    core.setDataMode("test");
    core.startEpisodeReal();
    window.rsRevision = 0;
    const area = document.querySelector("#wrap");
    new MutationObserver(() => window.rsRevision++).observe(area,
        {childList: true, attributes: true, characterData: true, subtree: true});
    for (const k of ["click", "input", "change"]) {
        area.addEventListener(k, () => window.rsRevision++, true);
    }
    window.rsNodes = () => Array.from(area.querySelectorAll(
       "#area button, #area .alink, #area input[type=radio], #area input[type=checkbox]"));
    window.rsState = () => ({
        task: document.querySelector("#query").innerText,
        controls: rsNodes().map((e, i) => ({
            id:i, label:(e.labels?.[0]?.innerText || e.innerText).trim(),
            role:e.type || "link", checked:!!e.checked, disabled:!!e.disabled,
            box:Array.from([e.offsetLeft, e.offsetTop, e.offsetWidth, e.offsetHeight])
        })),
        revision:rsRevision, done:WOB_DONE_GLOBAL,
        score:WOB_DONE_GLOBAL ? WOB_RAW_REWARD_GLOBAL : null
    });
}"""
READ = """() => {
    const t = performance.now();
    return {state: rsState(), t};
}"""
APPLY = """({before, target, budget}) => {
    const current = rsState();
    if (JSON.stringify(before.state) !== JSON.stringify(current) || current.done)
        return {refused:"changed"};
    const element = rsNodes()[target];
    if (!element || element.disabled) throw Error("No such enabled control");
    if (budget !== null && performance.now()-before.t >= budget)
        return {refused:"expired"};
    element.click();
    return {state:rsState(), reward: WOB_DONE_GLOBAL ? WOB_REWARD_GLOBAL : null};
}"""


def rules(state, history):
    """A deterministic control using only the instruction and visible controls."""
    question = state["task"]
    choices = state["controls"]
    selected = re.fullmatch("Select (.*) and click Submit[.]", question)
    if selected:
        wanted = selected.group(1).split(", ")
        for control in choices:
            if control["label"] in wanted and not control["checked"]:
                return control["id"]
        label = "Submit"
    elif '"' in question:
        label = question.split('"')[1]
    elif "ONE" in question:
        label = "TWO" if history else "ONE"
    else:
        label = "Click Me!"
    return next(c["id"] for c in choices if c["label"] == label)


class MiniSession:
    def __init__(self, page, policy, images, log, pending_seed=None):
        self.page, self.policy, self.images, self.log = page, policy, images, log
        self.history = []
        self.before = None
        self.read_ack_ns = 0
        self.pending_seed = pending_seed

    async def observe(self):
        if self.pending_seed is not None:
            await self.page.evaluate(START, self.pending_seed)
            self.pending_seed = None
        self.before = await self.page.evaluate(READ)
        self.read_ack_ns = monotonic_ns()
        state = self.before["state"]
        if state["done"]:
            return Outcome(digest(state), state["score"])
        image = b""
        if self.images:
            # Hiding the caret would change the style of every INPUT and
            # invalidate the read through our own mutation observer.
            image = await self.page.screenshot(clip=dict(x=0, y=0, width=160, height=210),
                                               caret="initial")
            after = await self.page.evaluate("rsState()")
            if after["done"]:
                return Outcome(digest(after), after["score"])
            if after != state:
                raise RuntimeError("The static page changed during the screenshot")
        history = self.history.copy()
        token = digest([state, history, hashlib.sha256(image).hexdigest()])
        return View(token, (deepcopy(state), history, image))

    async def decide(self, view):
        state, history, image = view.data
        target = rules(state, history) if self.policy is None else await self.policy(state, history, image)
        if type(target) is not int or not 0 <= target < len(state["controls"]):
            raise ValueError("Expected an index into the observed controls")
        return {"click": target}

    async def apply(self, view, action, deadline_ns):
        # The JS timestamp precedes the local acknowledgement. Subtracting
        # elapsed JS time from the remaining budget at acknowledgement errs
        # on the early side. Allow an extra millisecond for clock quantization.
        budget = None if deadline_ns is None else (deadline_ns - self.read_ack_ns) / 1e6 - 1
        if deadline_ns is not None and monotonic_ns() >= deadline_ns:
            return Changed("expired")
        if self.before is None or view.data[0] != self.before["state"]:
            raise ValueError("Observation does not belong to this turn")
        target = action["click"]
        result = await self.page.evaluate(APPLY, dict(before=self.before, target=target, budget=budget))
        if "refused" in result:
            return Changed(result["refused"])
        self.history.append(view.data[0]["controls"][target]["label"])
        state = result["state"]
        self.log.append(dict(index=target, score=state["score"], time_reward=result["reward"]))
        return Outcome(digest(state), state["score"])


@asynccontextmanager
async def local_page(browser, html, name):
    if name not in (*PAGES, "moving-items"):
        raise ValueError("Unsupported task")
    base = html.resolve(strict=True)
    path = (base / "miniwob" / f"{name}.html").resolve(strict=True)
    path.relative_to(base)

    async def local_only(route):
        url = urlsplit(route.request.url)
        if url.scheme == "file" and not url.netloc and Path(unquote(url.path)).resolve().is_relative_to(base):
            await route.continue_()
        else:
            await route.abort()

    ctx = await browser.new_context(viewport={"width": 500, "height": 320},
                                    service_workers="block", accept_downloads=False)
    try:
        await ctx.route("**/*", local_only)
        page = await ctx.new_page()
        await page.goto(path.as_uri(), wait_until="load")
        if await page.evaluate("core.EPISODE_MAX_TIME") != 10000:
            raise ValueError("This example expects MiniWoB's standard ten-second budget")
        yield page
    finally:
        await ctx.close()


def browser_job(browser, html: Path, name: str, seed: int, *, policy=None, images=True,
                log=None, max_steps=9, max_refresh=0, max_age_ns=None, activation="open"):
    """html is the miniwob/html folder of a trusted MiniWoB++ checkout."""
    if name not in PAGES or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Unsupported page or seed")
    if activation not in ("open", "read", "budget"):
        raise ValueError("Choose open, read or budget for clock activation")

    @asynccontextmanager
    async def open_session():
        async with local_page(browser, html, name) as page:
            if activation == "open":
                await page.evaluate(START, seed)
            yield MiniSession(page, policy, images, log if log is not None else [],
                              None if activation == "open" else seed)

    return Job(f"{name}-{seed}", open_session, kind="browser", max_steps=max_steps,
               max_refresh=max_refresh, max_age_ns=max_age_ns,
               clock=Clock(10_000_000_000, prepared=True) if activation == "budget" else None)
