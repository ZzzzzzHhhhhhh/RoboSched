# RoboSched

RoboSched schedules and audits batches of robot-use agent (RUA) evaluations. The first integration runs **HexaShell on LIBERO-PRO**. A task and seed identify one episode. HexaShell owns the prompts, image history, Python sandbox, tools, simulator and score.

The scheduler can start another episode as soon as a simulator becomes available. An optional ordering policy starts different tasks on different slots so each slot can reuse its own scene across seeds. The audit compares each task and seed, including the initial pictures, generated actions, recorded states and verdict.

## Try a four-episode list

Install RoboSched with Python 3.10 or later. Put the [tested HexaShell checkout](https://github.com/HexaFuture/HexaShell/tree/7988c6a321778d7b22c32c79ce22443964425926) on the Python path. Planning makes no model requests.

```bash
python -m pip install -e '.[rua]'
export PYTHONPATH="/absolute/path/to/HexaShell${PYTHONPATH:+:$PYTHONPATH}"
robosched rua plan examples/rua/libero-validation.todo spread.todo --order spread
```

On a configured Linux simulation host, use [the setup and comparison guide](docs/rua.md) to measure startup alone, run a model or audit existing records. The live command uses the configured gateway and can incur charges.

## What the first experiment showed

Faster dispatch and task grouping shortened **scene setup and teardown** on a four-episode list. The median across three runs was 25.4 seconds with upstream polling, 12.0 seconds with faster polling and 8.5 seconds with both changes. These runs included initial pictures and made no model calls.

**End-to-end acceleration is unproven.** The native agent succeeded in all four episodes. With both changes, one episode exhausted its control budget and one hit a request limit. A separate continuation of the interrupted episode succeeded. The incomplete batch has no comparable completion time. Task grouping remains opt-in. [See the measurements and limitations](docs/rua.md#measurements).

## Existing interfaces

* [Stateful tool-use agents and the local quickstart](TOOL_AGENTS.md)
* [Session contracts and resource limits](docs/agent_sessions.md)
* [Distributed rollouts and prior results](ROLLOUTS.md)

Licensed under the [Apache License 2.0](LICENSE).
