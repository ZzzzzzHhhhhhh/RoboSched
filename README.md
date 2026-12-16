# RoboSched

RoboSched runs independent tool-use agents on shared resources. It coordinates when a session opens, when it reads the world, when a model takes the next decision and when a tool can apply that decision. A robot-use agent waiting for a simulator and a computer-use agent watching a page can share one decision service. Neither needs a benchmark, a checkpoint format or a score.

## Start with four local requests

Python 3.10 or later is sufficient. The scheduler has no third-party runtime dependencies.

```bash
python -m pip install -e .
python examples/agents/quickstart.py
```

The example handles four private notes, applies conditional updates and checks the resulting receipts against a disposable serial run. It never reaches an external service. [See the complete source](examples/agents/quickstart.py).

## Connect an agent

Each request supplies an async context manager that owns one private session. Implement `observe`, `decide` and `apply`. Return `Outcome.complete(receipt)` when the operation finishes. A separate `wait_ready` hook can wait for a UI event without using a model or tool slot.

```python
from robosched.agents import Limits, serve

async def handle(incoming_jobs, on_result):
    return await serve(
        incoming_jobs,
        on_result,
        Limits(live=8, tools=4, decisions=1),
        slots={"browser": 6, "fetch": 3},
        backlog=32,
    )
```

`serve` accepts a stream of jobs and delivers each result after its session closes. For a finite list, `await run(jobs, limits)` returns results in input order. The default scheduler delays reads when a shared decision service is busy. A tool must still validate the state at the point of use. The runner cannot make a remote operation atomic.

| Need | Start here |
|---|---|
| Implement an adapter and handle uncertain effects | [Session contract and resource limits](docs/agent_sessions.md) |
| Run local browser or simulated robot tools | [Agent examples and environment setup](examples/agents/README.md) |
| Understand the scheduling rules and assumptions | [Scheduling model](docs/session_scheduling.md) |
| Use the existing distributed coordinator and rollout CLI | [Rollout guide and historical results](ROLLOUTS.md) |

## What the runtime protects

* **Private state.** A live limit covers construction through teardown. Optional backend caps let other jobs run when a specific pool fills. Reuse requires explicit adapter support and a fresh reset.
* **Decision freshness.** A bounded number of observations can be in flight. The scheduler can allocate an environment before it starts sampling or before its own timer begins, if the tool permits it. Running external clocks are never stopped.
* **Conditional effects.** A changed state can be read again only when the adapter certifies that nothing was applied and the job has a refresh budget. Unknown outcomes fail the run. The default budget is zero.
* **Inspection.** A result contains per-attempt timings and content digests. Traces cover only fields supplied by the adapter. A faster timed interaction can legitimately change its score. Compare such workloads by useful work and deadline outcomes.

The agent scheduler runs in one Python event loop. It can coordinate separate tool and model processes. The older distributed CLI command `robosched agent` starts a cluster node and is documented separately. No code in the new examples connects to a physical robot or a live website.

Licensed under the [Apache License 2.0](LICENSE).
