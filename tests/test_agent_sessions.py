"""Exercise agent protocols without a browser, model or simulator."""
import asyncio
import unittest
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import replace
from itertools import permutations, product

from robosched.agents import Changed, Clock, Job, Limits, Outcome, View, capacity, digest, fits, release_delay, run
from robosched.agents.admission import lead_ns
from robosched.agents import serve


class CounterSession:
    def __init__(self, value=0, stop=3):
        self.value = value
        self.stop = stop
        self.writes = 0

    async def observe(self):
        await asyncio.sleep(0)
        return View(str(self.value), self.value)

    async def decide(self, view):
        await asyncio.sleep(0)
        return {"next": view.data + 1}

    async def apply(self, view, action, deadline_ns):
        if view.data != self.value:
            return Changed()
        self.writes += 1
        self.value = action["next"]
        return Outcome(str(self.value), 1 if self.value >= self.stop else None)


def single(session, **kwargs):
    @asynccontextmanager
    async def open_one():
        yield session
    return Job("counter", open_one, **kwargs)


class TestLimits(unittest.TestCase):
    def test_invalid(self):
        for k in ["live", "tools", "decisions", "margin_ns", "ahead", "locality"]:
            for v in [True, -1, 1.0]:
                with self.assertRaises(ValueError):
                    Limits(**{k: v})
        for k in ["live", "tools", "decisions"]:
            with self.assertRaises(ValueError):
                Limits(**{k: 0})
        for invalid in ({"mode": "fast"}, {"mode": None}):
            with self.assertRaises(ValueError):
                Limits(**invalid)
        for invalid in ({"max_steps": 0}, {"max_age_ns": 0}, {"max_refresh": -1}):
            with self.assertRaises(ValueError):
                single(CounterSession(), **invalid)
        with self.assertRaises(ValueError):
            Changed("maybe")
        with self.assertRaises(ValueError):
            Outcome("done", float("nan"))
        self.assertEqual(digest({"a": 1, "b": 2}), digest({"b": 2, "a": 1}))
        for bad in (float("inf"), [object()], {1: True}, {"x": (1, 2)}):
            with self.assertRaises((ValueError, TypeError)):
                digest(bad)

    def test_departures(self):
        for pending, delay in enumerate([0, 0, 6, 25, None]):
            self.assertEqual(lead_ns(100, width=2, pending=pending, finishing=[130, 111],
                                     read_ns=3, margin_ns=2), delay)
        self.assertEqual(lead_ns(111, width=1, pending=1, finishing=[100], read_ns=10, margin_ns=0), 0)

    def test_clock_reservations_for_arbitrary_serial_order(self):
        for d in product(range(1, 8), repeat=3):
            work = list(zip((1, 2, 2), d))
            ok = True
            for seq in permutations(work):
                now = 0
                for cost, deadline in seq:
                    now += cost
                    ok &= now <= deadline
            self.assertEqual(fits(work[:2], work_ns=2, budget_ns=d[-1]), ok)
        self.assertFalse(fits([(1, -1)], work_ns=1, budget_ns=10))
        with self.assertRaises(ValueError):
            Clock(0)
        with self.assertRaises(TypeError):
            single(CounterSession(), clock=5)
        with self.assertRaises(ValueError):
            single(CounterSession(), reuse_key="")

    def test_release_minimizes_empirical_cost(self):
        for lag in (1, 2, 4, 16):
            for r in product((1, 3, 8), repeat=2):
                for d in product((0, 2, 5, 9), repeat=3):
                    def loss(t):
                        return sum(max(0, y-x-t) + lag*max(0, t+x-y) for x in r for y in d)
                    self.assertEqual(release_delay(r, d, lag), min(range(10), key=loss))
        with self.assertRaises(ValueError):
            release_delay((1,), ())

    def test_window_is_necessary_for_work_bound(self):
        for r, d, w in product(range(1, 5), repeat=3):
            for tools, slots, live in product((1, 2, 4), repeat=3):
                p = capacity(r, d, w, tools=tools, decisions=slots, live=live)
                self.assertGreaterEqual(p.spacing * tools, r+w)
                self.assertEqual(p.spacing * slots == d, p.decision_limited)
                self.assertGreaterEqual(p.spacing * live, r+d+w)
                self.assertLessEqual(p.window, live)
                self.assertGreaterEqual(p.spacing * p.window, r+d)
                self.assertLess(p.spacing * (p.window-1), r+d)


class TestSessions(unittest.IsolatedAsyncioTestCase):
    async def test_unscored_requests_can_finish_after_read_or_effect(self):
        class Resolved(CounterSession):
            async def observe(self):
                return Outcome.complete("already resolved")

        class WriteOnce(CounterSession):
            async def apply(self, view, action, deadline_ns):
                self.writes += 1
                return Outcome.complete("saved")

        a, b = Resolved(), WriteOnce()
        first, second = (await run([single(a), replace(single(b), key="write")])).results
        self.assertEqual([a.writes, b.writes], [0, 1])
        self.assertEqual([first.attempts[0].status, second.attempts[0].status],
                         ["terminal", "applied"])
        for row in (first, second):
            self.assertEqual(row.status, "complete")
            self.assertIsNone(row.score)
            self.assertTrue(row.attempts[0].terminal)
            self.assertEqual(len(row.attempts), 1)
        with self.assertRaises(TypeError):
            Outcome("bad", finished=1)

    async def test_stream_backpressure_eof_and_closed_manifest_equivalence(self):
        release = asyncio.Event()
        full = asyncio.Event()
        submitted, returned = [], {}

        class SlowStart(CounterSession):
            async def wait_ready(self):
                await release.wait()

        def jobs():
            return [replace(single(SlowStart()), kind="web" if i % 3 else "sim",
                            key=str(i), reuse_key=str(i % 4)) for i in range(20)]

        async def incoming():
            for job in jobs():
                submitted.append(job.key)
                if len(submitted) == 5:
                    full.set()
                yield job

        async def collect(result):
            self.assertNotIn(result.key, returned)
            returned[result.key] = result.trace

        settings = Limits(2, 1, 1, "adaptive", locality=2)
        stream = asyncio.create_task(serve(incoming(), collect, settings,
                                           backlog=3, slots={"sim": 1}))
        await asyncio.wait_for(full.wait(), 2)
        await asyncio.sleep(0)
        self.assertEqual(len(submitted), 5)
        release.set()
        summary = await asyncio.wait_for(stream, 3)
        self.assertEqual((summary.submitted, summary.delivered, summary.peak_waiting), (20, 20, 3))
        serial = await run(jobs(), Limits(1))
        self.assertEqual(returned, {x.key: x.trace for x in serial.results})

    async def test_stream_cancels_source_and_rejects_duplicates(self):
        closed = asyncio.Event()
        sent = asyncio.Event()
        counter = CounterSession(stop=1)

        async def source():
            try:
                yield single(counter)
                sent.set()
                await asyncio.Event().wait()
            finally:
                closed.set()

        async def lost(row):
            await sent.wait()
            raise OSError("consumer failed")

        with self.assertRaisesRegex(OSError, "consumer failed"):
            await asyncio.wait_for(serve(source(), lost, backlog=1), 2)
        self.assertTrue(closed.is_set())
        self.assertEqual(counter.writes, 1)

        async def feed(n):
            for _ in range(n):
                yield single(CounterSession())

        async def collect(row):
            pass

        with self.assertRaisesRegex(ValueError, "unique"):
            await serve(feed(2), collect)
        with self.assertRaises(ValueError):
            await serve(feed(0), collect, backlog=0)
        self.assertEqual((await serve(feed(0), collect)).delivered, 0)

    async def test_external_wait_does_not_block_an_unrelated_decision(self):
        ready = asyncio.Event()

        class Blocked(CounterSession):
            async def wait_ready(self):
                await ready.wait()

        class Independent(CounterSession):
            async def apply(self, *args):
                ready.set()
                return await super().apply(*args)

        jobs = [replace(single(impl(stop=1)), key=impl.__name__)
                for impl in (Blocked, Independent)]
        result = await asyncio.wait_for(run(jobs, Limits(2, 1, 1, "window", 0)), 2)
        a, b = (r.attempts[0] for r in result.results)
        self.assertLessEqual(a.waiting, b.read)
        self.assertLessEqual(b.applying, a.ready)
        self.assertEqual(result.peak_pending, 1)
        self.assertIsNone(b.waiting)

        class BadWait(CounterSession):
            async def wait_ready(self):
                return View("forbidden", 1)
        with self.assertRaisesRegex(TypeError, "wait_ready"):
            await run([single(BadWait())])

    async def test_locality_bound_uses_original_rank(self):
        order = []

        @asynccontextmanager
        async def start(i):
            order.append(i)
            yield CounterSession(stop=1)

        jobs = [Job(str(i), lambda i=i: start(i), reuse_key=k)
                for i, k in enumerate("abaaaaaaaaacbbcc")]
        ref = await run(jobs, Limits(1))
        self.assertEqual(order, list(range(len(jobs))))
        for budget in (1, 2, 4):
            order.clear()
            new = await run(jobs, Limits(1, locality=budget))
            self.assertEqual(ref.differences(new), ())
            self.assertEqual(order.index(1), budget+1)
            for i in range(len(jobs)):
                self.assertLessEqual(sum(x > i for x in order[:order.index(i)]), budget)

    async def test_preparation_does_not_spend_admission(self):
        for prepared in (False, True):
            async def pause():
                await asyncio.sleep(0)

            class State(CounterSession):
                async def decide(self, view):
                    await pause()
                    return await super().decide(view)

            @asynccontextmanager
            async def session():
                yield State()

            jobs = [Job(str(i), session, clock=Clock(1, prepared=prepared)) for i in range(6)]
            result = await asyncio.wait_for(run(jobs, Limits(mode="adaptive")), 4)
            self.assertEqual(result.peak_active_clocks, 1)
            self.assertTrue(all(r.status == "complete" for r in result.results))
            for r in result.results:
                self.assertLessEqual(r.activated, r.attempts[0].read)
                if prepared:
                    self.assertLessEqual(r.opened, r.activated)
                else:
                    self.assertGreaterEqual(r.opened, r.activated)
            for a, b in zip(result.results, result.results[1:]):
                self.assertLessEqual(a.attempts[-1].finished, b.activated)

    async def test_enter_while_room_remains(self):
        @asynccontextmanager
        async def session():
            yield CounterSession(stop=5)
        jobs = [Job(str(i), session, clock=Clock(10**15)) for i in range(4)]
        report = await run(jobs, Limits(mode="adaptive"))
        self.assertGreater(report.peak_active_clocks, 1)
        self.assertEqual(len(report.results), len(jobs))

    async def test_capacity_fairness_and_trace_identity(self):
        used = Counter()
        peaks = Counter()

        @asynccontextmanager
        async def count(name):
            used[name] += 1
            peaks[name] = max(peaks[name], used[name])
            try:
                await asyncio.sleep(0)
                yield
            finally:
                used[name] -= 1

        class Capped(CounterSession):
            async def observe(self):
                async with count("tools"):
                    return await super().observe()

            async def decide(self, view):
                async with count("model"):
                    return await super().decide(view)

            async def apply(self, *args):
                async with count("tools"):
                    return await super().apply(*args)

        @asynccontextmanager
        async def open_one():
            async with count("live"):
                yield Capped(stop=3)

        jobs = [Job(str(i), open_one, kind=str(i % 2)) for i in range(13)]
        initial = None
        for mode, ahead in product(["eager", "window", "paced", "adaptive"], [0, 1, 3]):
            peaks.clear()
            report = await asyncio.wait_for(run(jobs, Limits(6, 2, 3, mode, ahead)), 5)
            self.assertFalse(+used)
            for name, ceiling in zip(["live", "tools", "model"], [6, 2, 3]):
                self.assertLessEqual(peaks[name], ceiling)
            self.assertEqual(peaks["live"], 6)
            if mode in ("window", "paced"):
                self.assertLessEqual(report.peak_pending, 3+ahead)
            self.assertEqual([r.key for r in report.results], [j.key for j in jobs])
            for r in report.results:
                self.assertEqual((r.status, r.score, len(r.attempts)), ("complete", 1, 3))
                last = r.opened
                for a in r.attempts:
                    stamps = [last, a.ready, a.admitted, a.read, a.observed, a.deciding, a.decided,
                              a.applying, a.finished, r.closed, report.elapsed_ns]
                    self.assertEqual(stamps, sorted(stamps))
                    self.assertGreaterEqual(a.age_ns, 0)
                    last = a.finished
            initial = initial or report
            self.assertEqual(initial.differences(report), ())

    async def test_changed_requires_a_new_decision(self):
        class Churn(CounterSession):
            async def decide(self, view):
                if self.value == 0:
                    self.value = 2
                return await super().decide(view)

        for budget in [0, 1]:
            state = Churn()
            result, = (await run([single(state, max_refresh=budget)])).results
            self.assertEqual(state.writes, budget)
            self.assertEqual(result.status, "complete" if budget else "changed")
            self.assertEqual(result.attempts[0].status, "changed")
            if budget:
                self.assertNotEqual(result.attempts[0].action_hash, result.attempts[1].action_hash)

    async def test_deadline_expires_before_model_and_after_model(self):
        s = CounterSession()
        result, = (await run([single(s, max_age_ns=1, max_refresh=2)])).results
        self.assertEqual((result.status, len(result.attempts), s.writes), ("expired", 3, 0))
        self.assertIsNone(result.attempts[0].decided)

        class Delayed(CounterSession):
            async def decide(self, view):
                clock[0] += 1_000_000_000
                return await super().decide(view)

        from unittest.mock import patch
        clock = [1000]
        s = Delayed()
        with patch("robosched.agents.runtime.monotonic_ns", side_effect=lambda: clock[0]):
            result, = (await run([single(s, max_age_ns=1_000_000_000)])).results
        self.assertIsNotNone(result.attempts[0].decided)
        self.assertEqual((result.status, s.writes), ("expired", 0))

    async def test_lost_reply_is_never_retried_and_siblings_close(self):
        active = set()
        both = asyncio.Event()

        class Lost(CounterSession):
            async def apply(self, view, action, deadline):
                await both.wait()
                self.writes += 1
                raise TimeoutError("unknown side effect")

        class Waiting(CounterSession):
            async def observe(self):
                await asyncio.Event().wait()

        first, second = Lost(), Waiting()

        @asynccontextmanager
        async def open_job(obj):
            active.add(obj)
            try:
                if len(active) == 2:
                    both.set()
                yield obj
            finally:
                active.remove(obj)

        jobs = [Job("a", lambda: open_job(first), max_refresh=4), Job("b", lambda: open_job(second))]
        with self.assertRaisesRegex(TimeoutError, "unknown"):
            await asyncio.wait_for(run(jobs), 3)
        self.assertEqual(first.writes, 1)
        self.assertFalse(active)

    async def test_nonterminating_record_and_cancellation(self):
        class Infinite(CounterSession):
            async def observe(self):
                await asyncio.Event().wait()

        exited = asyncio.Event()
        live = asyncio.Event()

        @asynccontextmanager
        async def open_job():
            live.set()
            try:
                yield Infinite()
            finally:
                exited.set()

        task = asyncio.create_task(run([Job("1", open_job)]))
        await live.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(exited.is_set())

    async def test_terminal_observations_and_mismatch(self):
        class TimedOut(CounterSession):
            async def observe(self):
                return Outcome("timeout", 0.0)

        ref = await run([single(TimedOut())])
        other = await run([single(CounterSession(), max_steps=1)])
        self.assertEqual(other.results[0].status, "step_limit")
        self.assertEqual(ref.results[0].score, 0)
        self.assertIsNone(ref.results[0].attempts[0].action_hash)
        self.assertEqual(ref.differences(other), ("counter",))
        self.assertEqual(ref.differences(replace(ref, results=())), ("counter",))
        for jobs in ([], [single(TimedOut()), single(TimedOut())]):
            with self.assertRaises(ValueError):
                await run(jobs)

    async def test_suppressed_error_is_invalid(self):
        class Ambiguous(CounterSession):
            async def apply(self, *args):
                if self.writes:
                    raise OSError("unable to confirm")
                return await super().apply(*args)

        @asynccontextmanager
        async def bad_context():
            try:
                yield Ambiguous()
            except OSError:
                pass

        with self.assertRaisesRegex(RuntimeError, "suppressed"):
            await run([Job("a", bad_context)])

    async def test_saturated_backend_does_not_block_independent_sessions(self):
        starts, active = [], Counter()
        browser_ready = asyncio.Event()

        @asynccontextmanager
        async def open_job(kind, key):
            starts.append(key)
            active[kind] += 1
            self.assertLessEqual(active[kind], 1 if kind == "sim" else 2)
            try:
                if key == "b":
                    browser_ready.set()
                await browser_ready.wait()
                yield CounterSession()
            finally:
                active[kind] -= 1

        jobs = [Job(k, lambda c=c, k=k: open_job(c, k), kind=c)
                for k, c in (("a", "sim"), ("c", "sim"), ("d", "sim"),
                             ("b", "web"), ("e", "web"))]
        slots = {"sim": 1, "web": 2}
        result = await asyncio.wait_for(run(jobs, Limits(2), slots=slots), 2)
        self.assertEqual(starts[:2], ["a", "b"])
        self.assertEqual(list(r.key for r in result.results), [j.key for j in jobs])
        self.assertEqual([k for k in starts if k in "acd"], ["a", "c", "d"])
        self.assertFalse(+active)
        self.assertEqual(dict(result.slots), slots)
        self.assertEqual(result.differences(await run(jobs, Limits(1))), ())
        for bad in ({"sim": False}, {"": 2}, {"sim": 0}):
            with self.assertRaises(ValueError):
                await run(jobs, slots=bad)
