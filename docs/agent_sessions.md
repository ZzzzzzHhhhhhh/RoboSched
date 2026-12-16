# Connecting a stateful agent

RoboSched schedules sessions that interleave independent tool requests and decisions. Keep application state in the adapter. The runtime owns admission, resource limits, clock estimates, cancellation and receipts. See [the runnable local example](../examples/agents/quickstart.py).

## Define a session

A `Job` owns a unique key, a service class called `kind` and an async context manager factory. The factory acquires one private environment and releases it in a `finally` block. The runtime calls the session sequentially. Different sessions may run concurrently. Every callback executes on the event loop, so use asynchronous I/O or a dedicated process for blocking work.

| Method | Contract | Resource |
|---|---|---|
| Optional `wait_ready()` | Await a readiness signal and return `None`. Do not sample the input, start a prepared clock or perform a write. The signal can be stale. | Live session |
| `observe()` | Read a consistent view and return `View(token, data)`, or a terminal `Outcome` if already finished. | Live session and one tool |
| `decide(view)` | Return one JSON action with string keys, finite numbers and no external effects. | Live session and one decision |
| `apply(view, action, deadline_ns)` | At the owner of the state, check revision, preconditions and the local deadline before applying the exact action. Return an `Outcome` or a certified `Changed`. | Live session and one tool |

`Outcome(token)` continues the session. `Outcome.complete(token)` finishes without assigning a score. `Outcome(token, score)` also finishes, including when the score is zero or negative. An adapter may return a terminal outcome on the initial read. Receipts are strings. Use `digest` on canonical JSON or hash a binary record with a well-defined serialization.

A view token should cover the actual decision inputs, their revision and relevant history. A result token should cover effects and the new state. Treat both as immutable. A digest of an object ID alone says nothing about its changing content. Keep secrets out of receipts. Hashing a low-entropy string does not anonymize it.

## Choose an entry point

An incoming stream can produce the next job while earlier actions are running. The example below imports the local adapter when run from `examples/agents` after installing the package.

```python
import asyncio
from quickstart import note_job
from robosched.agents import Limits, serve

async def incoming():
    for key, text in [("draft-a", " remove spaces "), ("draft-b", "ready")]:
        yield note_job(key, text)

async def receive(row):
    print(row.key, row.status, row.trace)

asyncio.run(serve(incoming(), receive, Limits(live=3, tools=2, decisions=1),
                  slots={"notes": 2}, backlog=8))
```

`serve` does not request another item when the backlog is full. Once admitted, a job occupies a live slot through cleanup. The result sink is serialized. If it is slow it also limits throughput. The engine retains a set of all submitted keys for the lifetime of the stream, plus a short timing history for each service class. Rotate long-lived streams and keep a durable operation ledger outside the process when deduplication must survive restarts. There is no durable broker.

For a finite manifest, use `await run(jobs, limits, slots=...)`. It checks uniqueness before opening any context and returns a `Run` whose results are in input order. `run` rejects an empty manifest. `serve` accepts an empty source. Streaming validation can only detect a duplicate once the second request arrives. Earlier jobs may already have committed.

## Bound work on each resource

- `live` includes context setup, waiting, decisions, tool execution and cleanup. A backend with three workers can be capped by `slots={"fetch": 3}`. Other classes can continue using the remaining capacity. Caps are upper bounds, without reservations for future arrivals.
- `tools` is shared by observations and actions. `decisions` counts concurrent callbacks. A single-flight model service needs one decision slot. If a client queues requests internally, the scheduler observes that queue as additional service time.
- `mode="paced"` uses rolling median durations. `mode="window"` keeps at most `decisions + ahead` reads and decisions in flight. With one decision slot, `ahead=0` is a strong baseline. `mode="adaptive"` estimates a capacity window and a release time from duration samples. `mode="eager"` disables read pacing. See [the assumptions and bounds](session_scheduling.md).
- `locality` defaults to zero. With a positive value, a newly free backend can prefer a pending job whose `reuse_key` matches the resource last returned. Include all compatibility dimensions in that key. The owner must still decide if reset is safe. Leave `reuse_key=None` on sensitive or unverified backends.
- The observed `kind` must identify a stable service class. The timing estimators do not infer that a browser and a simulator share a service cost.

## Respect two clocks

`Job.max_age_ns` limits the time from the beginning of an observation to starting its effect. A delayed read does not consume this budget. A slow read does. The engine checks the budget before calling the model and before entering the adapter. The state owner checks again at the action boundary. The deadline is absolute in the host's `monotonic_ns()` clock. Do not transmit it as a timestamp to another host. A remote service needs its own deadline and uncertainty protocol. A duration limit does not interrupt a tool already in progress.

`Clock(duration_ns, prepared=False)` describes an external timer. The scheduler can wait before opening the session. Set `prepared=True` only if setup is private and the adapter can start the clock on its first observation. The scheduler never pauses a timer, extends it or changes a reward. Already running clocks require explicit owner-side enforcement. The estimate can be wrong under contention. Timed-out jobs must still be reported.

## Handle failures and retries

On a version mismatch, return `Changed()` **only if the action had no effect**. For a refused deadline use `Changed("expired")`. With `max_refresh` greater than zero, the next attempt obtains a new observation and a new decision. The budget covers the whole job. The default is zero. After an uncertain commit, raise and reconcile with the tool through its own operation ID. Do not turn a lost reply into a retry.

An exception in a session, source or sink cancels siblings and waits for their cleanup. Actions that already happened remain in effect. A cancelled task cannot roll back a side effect or preempt arbitrary blocking Python. Set adapter timeouts, drain child pipes and avoid suppressing exceptions in context managers. A process or model that stops mid-exchange must be discarded.

## Interpret results

Use `run_a.differences(run_b)` to find missing keys and differing session traces. The trace covers each attempt's input, JSON action, output receipt, status, score, service class and final disposition. Timing, slot counts and unreported tool state are excluded. Also compare the manifest, model and environment versions, policies, terminal coverage and any fields outside the receipt. Equal traces containing two incomplete sessions are still incomplete.

`attempt.age_ns` is measured at entry to `apply`. Network transfer and final validation can increase the age at the actual effect. Log the tool's own action time when that distinction matters. For autonomous environments report useful actions per second, rejection rates, unfinished sessions and actual rewards. For deterministic closed replay, name the coverage and timing boundary before reporting paired wall times.
