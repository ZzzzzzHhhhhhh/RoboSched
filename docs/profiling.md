# Finding bottlenecks in an evaluation

Add `--profile` to `run` or `sweep`. Each run directory gets a `profile.json` after the processes exit. Its `coordinator` and `nodes` sections come from a final `ROBOSCHED_PROFILE` line in the corresponding logs. Remote agents need the same version. A missing report is `null`, for example after a hard kill. A standalone `agent` or `coordinator` with this option prints its own report. The profiler stores stage names and measurements, with no observations, prompts, tokens or RPC payloads.

Here is a complete example after following the [CPU setup](mujoco_control.md). Use an unused output directory.

```bash
export PYTHONPATH="$PWD/src:$PWD/examples"
python -m robosched.cli.main run --profile --backend vecenv \
  --python-backend mujoco_control:make_backend \
  --backend-config-json '{"task":"HalfCheetah","engine":"batch","actor":"grouped","threads":4,"episodes":128,"start":576,"audit":false,"overlap_min_batch":32}' \
  --node n:cpu:128:1 --policy central_fifo --pilot-episodes-per-task 0 \
  --speculative-mode off --budget-mode exact --status-interval-s 0 \
  --output-dir runs/profile-control
python -m robosched.cli.main analyze --profile runs/profile-control
```

## Interpret the measurements

Time the uninstrumented CLI from its parent process for deployment comparisons. Keep the manifest, policy, seeds, hardware and resource limits fixed. Check `summary.json` for coverage, duplicates and pruning. Audit trajectory identity separately when changing numerical execution. Use repeated trials in randomized order. A timing report can add overhead to very short steps.

| Field or stage | Interpretation |
|---|---|
| `launcher_s` and `coordinator_ready_s` | Host elapsed time inside the launcher until collection, and the time until the ready file appears. Python startup and exit are outside this timer |
| `wall_s`, `cpu_s`, `peak_rss_bytes` | Wall and process CPU during the profiling scope, and process lifetime peak resident bytes on Linux/macOS. Child processes have separate usage. CPU time can exceed wall time |
| `node.setup`, `node.switch`, `node.teardown` | Worker setup, checkpoint changes and release. Native Kit setup includes policy loading and worker startup |
| `rpc.*` and `serve.*` | Agent round trip and coordinator request handling. Pull may include deliberate long polling. Client and server percentiles cannot be subtracted to estimate network latency |
| `plan.*`, `disk.*`, `finalize.*` | Selected planning calls, buffered writes and fsync in the logger threads, final integrity check, aggregation and flushing |
| `python.execute`, `python.wait` | Per-item worker duration and agent waiting for a completion or a refill check |
| `vector.*` | Environment and policy setup, reset, policy, simulation, waiting for the simulation thread and the whole control loop. Divide `slot_steps` by `slot_capacity` for utilization |
| `openpi.*` | Client creation, WebSocket connect, serialization, send, receive, decode, inference call and simulation for the bundled adapter. Receive includes server queueing and compute |
| `kit.*` | Agent-side policy load, readiness, health checks and sleep between file polls. Use the separate [LIBERO tools](libero_pipeline.md) inside the policy process |

Timers are inclusive and may overlap, especially across worker threads. Do not sum them. A policy call that launches asynchronous GPU work measures host dispatch up to its return. No GPU synchronization is inserted. Stage totals, counts and maxima use all calls. Each stage retains at most 2,048 uniformly sampled durations for approximate percentiles. Sampling uses a private random generator. Counters describe attempts inside a process. The canonical completion log remains the authority for coverage.

## Choose execution options

- For CPU control, compare serial and split execution with the [calibration command](mujoco_control.md#overlapping-policy-and-simulation). Keep the serial path if splitting degrades speed or consumes too much CPU.
- For a stateless OpenPI endpoint, the Python factory can set `OpenPIEpisodeBackend(..., reuse_policy_client=True)`. This caches one client per device and worker slot, discards it on failure or checkpoint change and closes all cached clients during teardown. The caller still owns remote weight changes. Leave the option off for connection-local episode state, an endpoint that closes between episodes, or an unverified server. A receive timeout closes the socket without replaying the action request.
- For `persistent-cmd`, set `--cmd-timeout-s` above the expected longest episode or reload. The deadline covers POSIX pipe input, partial lines, progress messages, crash retries and weight restoration. A timed-out command is stopped without automatic replay. The worker must emit newline-delimited JSON and flush each reply. Send logs to stderr. The most recent 4 KiB of stderr is buffered for diagnostics. Process creation, user callbacks and cleanup can extend observed latency. With no timeout specified, a silent worker may still wait indefinitely.
- Use one live agent per node ID and a separate scratch directory per launch. The built-in agents make one logical pull at a time. Retries on broken keep-alive connections reuse its ID. The coordinator remembers only the last request per node in memory. This does not implement general exactly-once execution across disconnects or restarts. Kit child cleanup belongs to the agent on the worker host. Older Kit versions without a child reaper require external supervision on abrupt termination.

A completion RPC can acknowledge an item before the asynchronous WAL writer has synced it. Finalization flushes the WAL and checks coverage before publishing the summary. A process or storage failure may require replaying unfinished work with `--resume`. Keep the same protocol and immutable checkpoint identities. On a validated relaunch, prior profile and summary files are renamed with a timestamp and `.previous.json`. Only a successful run's new summary should be used.
