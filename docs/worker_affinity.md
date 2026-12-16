# Worker affinity for repeated simulation tasks

Choose `--policy worker_affinity` with the native RoboScope Kit backend or `persistent-cmd` when multiple items use the same environment. The [persistent LIBERO-Goal example](../examples/libero_sipb/README.md) runs both scheduling policies against the same fixed-shape service. For a matched FIFO comparison, keep the same manifest, policy service, reset protocol, GPU, worker count, precision and concurrency. Use one trial per item to let the scheduler decide when to split.

```bash
# Append the backend's usual runtime, checkpoint, policy and output arguments.
export ROBOSCHED_LIBERO_PROFILE=1 ROBOSCHED_LIBERO_RESEED=1
robosched run --backend roboscope --benchmark libero --suite libero_goal \
  --episodes 2 --node g:0:2:1 --eval-mode fast --profile \
  --budget-mode exact --speculative-mode off --pilot-episodes-per-task 0 \
  --policy worker_affinity --affinity-tail split "$@"

robosched analyze --profile /path/to/run
```

Use a fresh output directory for each run. Select `--policy central_fifo` for the reference. Check the profile for actual task runtime builds, time spent resetting and policy wait. Worker seconds overlap. A drop in worker seconds can exceed the change in elapsed time. The timeline's `assign` rows include the destination worker and one of `hit`, `cold` or `split`. The simulator profile counts builds from successful items. This excludes abandoned leases.

## Ownership ends at completion

The coordinator leases **one item** to a specific (node, worker) slot. A private Kit queue or the persistent process for that worker receives the item. A persistent agent rejects missing, invalid or occupied worker IDs before dispatch. The remaining items stay at the coordinator. A slot becomes eligible for a warm match only after its completion passes the worker identity check and the coordinator records the result. Recovery returns the in-flight item to its group and clears the corresponding hint. Draining or replacing a node clears its hints.

For split and wait, the coordinator first uses idle workers whose last task matches the pending group. A group is keyed by checkpoint, suite and group ID. Among cold placements it prefers fewer live copies, then more unleased items, then manifest order. Three tail options trade the cost of another build against waiting for a busy worker.

| Tail option | When only a busy worker's group remains |
|---|---|
| `split` (default) | Another worker can take one episode. This is useful when the current worker still has a long rollout. |
| `wait` | Keep the task with its owner until completion or release. A worker can sit idle. |
| `adaptive` | Recompute the predicted time to finish before opening a second environment. |

The following accounting assumes a stable single-checkpoint pool, one immutable group per task, one resident task per worker and no restarts. The number of builds equals the number of nonempty worker histories plus the number of group transitions within those histories. With `wait` each nonempty group needs one build under these assumptions. This lower bound does not minimize overall latency. When each group has one item there is no repeat to exploit.

### Advertising multiple resident environments

A persistent simulator can return `metadata.robosched_env_cache_v1` on a completed lease. This optional field contains 1–128 group IDs as strings in most-recently-used order, including the group just completed. Advertise a group only if its environment can be restored independently of the checkpoint. With no valid field, the queue uses its single-task hint. Reclaiming a lease or dropping a worker invalidates the relevant hints.

The scheduler matches idle workers with pending groups in the same suite, considering slots with fewer choices first. A checkpoint switch can reuse a simulator after draining the previous checkpoint. The policy must still serve the checkpoint named by the new lease. The example validates this both in the simulator and under the service's model lock at inference. Count actual constructions in the worker when using more than one resident environment. Group transitions alone overestimate the cost.

## Predict the cost of a split

Use `--policy worker_affinity --affinity-tail adaptive` for experimental, online decisions. Keep `--affinity-tail split` for the original default. Native LIBERO automatically collects timing samples and publishes completed steps at policy query boundaries to a private, atomically replaced scratch file. The agent includes those observations on the next pull and heartbeat. All math stays on the coordinator. No action, image, reset or inference request is elided by this option.

The scheduler considers keeping the resident group, opening an untouched group, helping an active group and, when all remaining groups have local owners, waiting for a completion. It plans one checkpoint on one node at a time. Other nodes' leases influence the shortlist. The projections assume the local node consumes the current pending work. They do not predict concurrent pulls on remote nodes.

- A setup consists of a switch on a miss, plus the reset, state initialization and settling steps. A worker's first build includes process initialization. As soon as switch samples exist, the model stops using first-build times for switches.
- Task means and conditional remaining steps come from the existing cost estimator. Supply a compatible earlier run's `--cost-cache` to initialize the means. One episode per item provides the best progress data. Without a live step or for a multi-episode item, the estimate uses elapsed lease time. Without simulator timings it falls back to the estimated node rate.
- Policy requests share a replica according to `worker_id % replicas`. The controller estimates a solo step cost and a contention factor from completed items. The low request-latency quantile and equal-share bound approximate service time. Queueing time is inferred. This approximation can be biased by bursts, parallel inference, shared compute across replicas or a changing number of active workers.
- Each candidate is rolled forward with a greedy continuation. An event advances the simulation to a setup or rollout completion. The score includes an uncertainty margin of one quarter of a switch per projected build. Evicting a usable resident or splitting while fresh groups remain costs an additional switch in the score. Candidates within one microsecond of the minimum adjusted score are tied. The shortlist favors hits and considers waiting last. These are heuristics. After committing one lease, the controller can reconsider its plan. There is no future outcome lookup.
- Each decision considers at most two fresh groups, two active groups, a hit and a wait. To bound coordinator lock time the ordinary split rule runs while more than 64 items for the checkpoint remain pending or the node has over 16 workers. Successful completions still train the timing model.

Inspect `robosched analyze --profile RUN_DIR`. The timeline's `affinity_decision` entries contain forecast seconds, projected builds, pressure, live progress coverage and the chosen group. Repeated wait polls can be coalesced. The forecast error is measured after dispatch begins, once per assignment with an active peer, against the actual remaining wall time for a single node and checkpoint. A forecast for an unchosen action cannot be verified from that run. Always compare whole runs against FIFO and the default split rule.

## Optional parallel replica startup

Set `ROBOSCHED_REPLICA_START_PEAK_GIB` only after measuring a conservative **per-replica peak** during loading, including transient copies. A value of `16` specifies 16 GiB per replica. It is an example for a measured workload. Omit the variable to keep Kit's standard launch order. With multiple replicas this option attempts to start at most two policy processes concurrently during initial setup. It leaves the replica count, request protocol, workers and execution contract unchanged. Check the agent log for `startup width=2`. Use the same setting for all policies in a scheduling comparison.

This optimization uses the tested Kit pool launch hook and a process adapter with replica locking. It falls back to Kit's launch order if the hook or lock is missing, MPS is active, the GPU probe is unavailable, GPU utilization exceeds 5%, or free memory cannot cover all requested peaks plus the larger of 4 GiB and 15% of total VRAM. Telemetry is a snapshot. It cannot reserve memory against other jobs. An underestimated peak or an incompatible Kit version can still cause startup failure. Keep it disabled on a shared, unreserved GPU.


## Reset and policy randomness

A native LIBERO worker can draw different properties on a later hard reset. Each BDDL model load can append joint samplers for open, close and power states. Even with a fixed seed, those extra draws change the reset. Affinity restores one constructor pass of the recognized samplers and reapplies Kit's task seed before each episode reset. It preserves any retries within a reset, the episode's initial-state index and the settling loop. Set `ROBOSCHED_LIBERO_RESEED=1` for FIFO too. This protocol can differ from an existing experiment that relies on successive random draws. Start a new run when moving from the seed-only protocol to `libero-fresh-reset-seed-properties-v2`.

Task order can affect model noise, batch membership and low-level numerics. Pair by episode ID and step when drawing policy noise. Validate both success and step counts, then compare actual policy inputs, actions and simulator states if exact reproducibility matters. A coverage check alone establishes that every intended item returned. It says nothing about trajectory equality. Keep soft resets off for this comparison.

## Optional compiled model cache

Set `ROBOSCHED_LIBERO_MJCF_CACHE=1` only with an immutable LIBERO installation, robosuite 1.4.0, MuJoCo 3.2.3 and fast mode with hard resets. This separate option applies to both FIFO and worker affinity. The simulator process retains at most one pristine compiled model. A hit requires an identical XML string and current directory. Every construction, including the first, receives an independent model copy and fresh simulation data. Assets referenced by a path must stay unchanged throughout the run. The cache does not detect changes inside an external file.

The first copy costs time and each worker needs memory for the template. Check `MJCF template hits` and `compiles` in the profile before enabling it on another suite. The cache leaves the Kit item IDs and rollout length limits unchanged. Use a new output directory after switching modes. The feature is independent of the previous optional soft-reset path.

## Reject unverified trajectory comparisons

For a same-protocol run, set `ROBOSCHED_LIBERO_AUDIT=1` on both sides. Use the same seed-aware service, such as [the matched GR00T adapter](../examples/groot_libero_paired_policy.py). It keeps the underlying action function, uses batch size one, and keys CUDA noise by episode and query step. Its throughput is specific to that protocol. Set a shared `--protocol-id` identifying the exact renderer, environment assets, policy source and settings. Choose a new ID when any of them change.

```bash
robosched audit-pairs /path/to/fifo /path/to/affinity --require-trajectory --out paired.json
```

This command returns nonzero for missing digests, incomplete comparisons, a different protocol ID, or differences in the audited outputs. It checks the two images and four robot fields at each policy query, the instruction and step, the consumed actions, the simulation states after initialization and each step, rewards, termination flags, success and episode length. It stores per-episode SHA-256 digests in the completion log. Initial camera frames that never go to the policy are outside this check. Digest equality checks these recorded values for the observed runs. It does not establish determinism for arbitrary hardware or future rollouts. Treat any failing comparison as diagnostic and rerun FIFO against itself to measure background variability.

## Account for fixed-shape batches

Use `--policy worker_affinity --affinity-tail joint` or the
[LIBERO-Goal runner](../examples/libero_sipb/README.md) with `--scheduler joint`.
This option estimates how an assignment changes the time until the local queue
finishes. The default remains `split`. The controller returns to that rule
until the first valid service sample, for pools above 32 workers, or while
more than 64 pending items belong to this checkpoint. A missing service trace
does not prevent dispatch.

The controller needs `metadata.robosched_service` from the worker. For each
completed episode, report `width` (fixed capacity B), `stride` (actions per
request), `queries`, mean measured batch execution time `service_s`, total
rollout simulation time `sim_s`, and `batch_equivalents`. Each request served
with b real requests contributes 1/b to that last field. The sum across all
episodes equals the number of executed batches for a complete run. No padded
slot counts as a real request.

Given q requests, e batch equivalents and m other assigned workers on this
replica at completion, estimate p as (q/e − 1)/m, capped at one. A lone worker
provides timing but no estimate of p. Use medians over the last 32 completed
leases on the node. A different capacity or stride clears the window.
For n workers actively rolling out on a replica, s seconds per batch and
g simulation seconds per query, the model uses

```text
real width     b(n) = min(B, 1 + p (n − 1))
cycle time     c(n) = max(g + s, n s / b(n))
padding rate   r(n) = n s / (b(n) c(n)) × (1 − b(n) / B)
```

The two time bounds account for a client's simulation and reply cycle and the
service capacity shared by all clients. A worker setting up a scene uses no
policy capacity in that interval. Recompute the rate at each setup or rollout
completion in the projection. The amount of work comes from task statistics
and observed progress, including conditional remaining steps when available.

For each candidate, project the remaining makespan T, additional builds M and
the integral P of the padding rate over all active replicas. If H is the
observed build cost and K the number of local slots available to this projection,
choose the lowest `T + (H M + P) / K`. The extra term is a heuristic charge
for tied-up resources. It can favor an inexpensive split even when it creates
one more environment. Only the current assignment is committed. Inspect
`affinity_decision` in the timeline for the curve, unadjusted finish times,
builds, projected padding seconds and adjusted scores.

This is a bounded local approximation. Active peers at completion can differ
from peers during a lease. Early finishers can underrepresent timeouts. A
single curve pools replicas and cannot predict changes in outside load.
The projection tracks one selected resident per worker after matching all
advertised environments. It can overestimate later switches. Validate elapsed
time and recorded trajectories on each target workload.
