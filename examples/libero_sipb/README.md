# LIBERO with persistent simulators and a shared policy

**For a first evaluation, use the [four-suite runner](../../docs/libero_evaluation.md).** It records the full manifest, fingerprints model and simulator assets, and checks the trajectories of a fresh reference. The instructions below expose the individual controls for a paired experiment on Goal. Use `--suite libero_all` for one pool across Spatial, Object, Goal and Long. Use a policy supporting the entire workload.

Run the same complete evaluation twice to measure the effect of assigning a task to a particular worker. The example uses Linux, OSMesa, two Python environments, Unix sockets and POSIX shared memory. Each run starts new workers and policy processes. Allow enough host memory and shared memory for the requested concurrency.

## Choose the adapter

* `native` loads a single GR00T-N1.7 LIBERO_PANDA checkpoint through `examples/groot_libero_sipb_policy.py`. Put RoboScope Kit on the Python path and configure the GR00T repository and local backbone. The measured shape is 8 × 160.
* `head` loads trusted GR00T action heads for the local new_embodiment setup. It requires the existing project helper `cache_vlm_features`, compatible weights, tokenizer and backbone in the policy environment. These assets are external. Only load trusted files, as model and simulator loaders can deserialize Python objects. The measured shape is 8 × 180. Multiple checkpoint paths run in order.

Install LIBERO, its assets and configuration, MuJoCo, robosuite and OSMesa for the simulator. Both interpreters need the checkout's `src` and `examples` on their Python paths. Set `LIBERO_CONFIG_PATH` and any local model paths first. Use an immutable data revision and fresh output paths.

## Paired example

Run in Bash at the repository root. Set `SIM_PY`, `POLICY_PY`, `CKPT`, `REVISION`, `CPU_SET` and `GPU` to local values. The timer includes all process startup and teardown. Use the same CPU affinity and GPU for both arms.

```bash
set -eu
export PYTHONPATH="$PWD/src:$PWD/examples:${PYTHONPATH:-}"
common=(--adapter native --policy-python "$POLICY_PY" --checkpoints "$CKPT"
        --revision "$REVISION" --gpu "$GPU" --workers 16 --replicas 1
        --seed 97 --episodes 4 --tasks 0-9 --cache 2 --lp-threads 2
        --batch 8 --length 160 --adaptive-wait --wait-ms 70)
for rule in fifo adaptive; do
  /usr/bin/time -f '%e %U %S %M' -o "$rule.wall" taskset -c "$CPU_SET" \
    "$SIM_PY" examples/libero_sipb/bench.py "${common[@]}" \
    --out "$rule" --scheduler "$rule"
done
"$SIM_PY" -m robosched.cli.main audit-pairs --require-trajectory \
  fifo/eval/continuous__libero_goal adaptive/eval/continuous__libero_goal
"$SIM_PY" examples/libero_sipb/compare.py fifo adaptive
```

Use the same host and immutable software and model versions for both runs. The comparison reads the two sibling `.wall` files, rejects differing launch settings or observed startup width, and verifies per-episode query counts and recorded trajectories. Keep the CSV and JSON outputs even if a candidate loses.

## Controls and diagnostics

* `fifo` shares the same reset, simulator cache, startup overlap, policy, batching and resource caps. `split` uses simple worker affinity. `adaptive` estimates cold setup, remaining work and per-replica contention before granting a lease. `wait` defers a split. See [worker affinity](../../docs/worker_affinity.md) for planning limits and fallback behavior. An optional compatible earlier `--cost-cache` can initialize cost estimates. The benchmark starts without one.
* Each process retains up to `--cache` live environments and advertises the resident tasks after successful completion. The worker restores the clean snapshot, resets its seed and applies the requested initial state. It skips camera frames unused by this policy during reset, settling and open-loop actions. Use only a policy that observes replanning frames. The optional compiled MJCF cache depends on the MuJoCo version.
* Startup overlaps policy loading with simulator initialization and initial settling. A worker waits for the correct policy before the first query. With multiple replicas, each worker routes to its ID modulo the replica count. Set `--replica-peak-gib` only for a measured peak on a reserved GPU. The launcher retries a failed parallel-start eligibility check once after 1.1 seconds and records `startup_width` in `timing.json`. Compare the realized width as well as the requested replica count.
* A fixed collection window is the default. `--adaptive-wait` learns the interval between a reply and the next request from the same client within an episode. It drains queued requests first, caps extra collection by the oldest arrival and the measured batch service time, and keeps the policy tensor shape fixed. Inspect `server.gap_samples`, `server.prediction_batches` and `server.collect_s` in `stats.json`. Use the engine's real queries divided by calls and canonical width for slot utilization. Padding happens inside the adapter.
* To test the collection rule alone, compare with `--wait-ms 15` and omit `--adaptive-wait`. To measure a serial-start reference that also renders unused reset frames, add `--reference-runtime` to that fixed configuration. The reference is a controlled variant of this runner.
* Each completed episode reports actual builds, worker times and SHA-256 digests for query observations, executed actions and simulator states with rewards and termination flags. Hash equality covers the recorded fields. A new device, render path, model, suite, precision or shape needs its own paired check. Reject a speed comparison if the two paths disagree.

## CPU placement for a shared policy

Start with the CPU mask granted by the machine. With no placement flags the policy and simulators can both use that full mask. On a busy host, test one change at a time.

* `--worker-nice 6` lowers the relative CPU priority of simulator processes. A worker keeps its full CPU mask.
* `--reserve-cpus 1` excludes the last logical CPU in the sorted mask from the simulators. The policy keeps the full mask, so more than one thread can prepare input and serve requests. Other users on the host can still use that CPU.
* `--policy-cpus 2` partitions the mask. Only the last two CPUs serve the policy. The simulator processes use the rest. This mode cannot be combined with `--reserve-cpus`.

The `sequence.py` runner can change `reserve_cpus` between drained jobs with a fresh simulation pool and a resident policy. A retained simulation pool requires constant placement. Use `compare.py --include-placement` for CPU subset changes within an identical host mask. Use `--include-threads` as well for a change in nice level. Both checks require each worker and the policy to report their actual CPU masks. Check elapsed time, service cost per call, preemptions and call count together. Fewer switches can coincide with fewer arrivals and more calls.

## Measure the whole pipeline and the scheduler separately

The `shared` pipeline and the `joint` scheduler are independent switches.
Both are opt-in. Use the Bash variables and `common` array above. Each command
starts a fresh evaluation. Choose a new output directory for each repetition.

```bash
run_libero_trial() {
  local name=$1
  shift
  /usr/bin/time -f '%e %U %S %M' -o "$name.wall" taskset -c "$CPU_SET" \
    "$SIM_PY" examples/libero_sipb/bench.py "${common[@]}" --out "$name" "$@"
}
run_libero_trial standard --scheduler split
run_libero_trial shared   --scheduler split --pipeline shared
run_libero_trial joint    --scheduler joint --pipeline shared
check=("$SIM_PY" examples/libero_sipb/compare.py)
"${check[@]}" --include-pipeline standard shared
"${check[@]}" shared joint
"${check[@]}" --include-pipeline standard joint
```

The comparator accepts any reference scheduler. By default it requires the same
pipeline. `--include-pipeline` permits changes to `--pipeline` and `--single-build`
while retaining all resource, protocol and per-episode checks. Repeat in reverse
order. Record other workloads on shared hosts. Use the outer timer for end-to-end
speed, and `timing.json` to separate the sweep subprocess and coordinator
evaluation intervals. The first result can include model startup.

* With `--pipeline shared`, one simulator-side process reads the trusted task
  metadata and initial states while the policy starts. Workers map immutable
  numeric arrays after atomic publication. Each worker owns its live MuJoCo
  environments and restores the clean snapshot before each episode.
* For this LIBERO-Goal adapter a seeded constructor and a soft first reset avoid
  recompiling the same scene. `--single-build` enables only this part on the
  standard pipeline. Check trajectories again after any simulator or asset change.
* After the evaluation pool drains, the shared pipeline closes independent
  simulators concurrently. Only the simulator client owns its shared memory.
  The separate policy interpreter detaches without unlinking client segments.
  Keep this ownership scheme limited to independent processes.
* `--scheduler joint` uses the [batch model](../../docs/worker_affinity.md#account-for-fixed-shape-batches).
  Use `stats.json` to check real requests, padded slots and call counts.
  `completed.jsonl` records episode-level timings and batch shares.
  `timeline.jsonl` records the options and actual choice. Neither adds any
  policy query or changes the model, precision, horizon or tensor shape.

## Choose the comparison before collecting timings

Use the same resource mask, checkpoint and batch protocol in both arms. Add `--fingerprint-assets` with the asset paths, and `--record-actions` for replay. For native GR00T also use `--audit-model-inputs` in both arms. These settings have a cost. The paired runner in the guide above sets them automatically.

| Question | Compare | Held fixed |
| --- | --- | --- |
| What does environment reuse save? | `--simulation fresh` vs `cached` | `--scheduler split` |
| What do preparation, stepping and visibility save beyond reuse? | `--simulation cached` vs `optimized` | `--scheduler split` |
| Does task assignment help? | `--scheduler fifo`, `split`, `capacity` | `--simulation optimized` |
| Do requests at the back of the queue delay completion? | `--batch-order fifo` vs `remaining` | Same scheduler, simulation and width |
| Does a resident simulator pool help across successive manifests? | [Sequence with or without retained workers](../../docs/resident_simulation.md) | Same jobs in the same order and one model |

The `fresh` profile uses a new environment and hard reset on each episode. All three profiles share startup preparation, the OSMesa renderer, a policy service and chunk-boundary camera observations. For the first two rows, use `compare.py --include-simulation` and `diagnose.py --include-simulation`. For request ordering, use `--include-wait`. The diagnostic separates call count, duration per call, idle gaps and startup. See [time accounting](../../docs/closed_loop.md). A separate [unmodified simulator replay](../../docs/stock_replay.md) tests the recorded controls on the original observation loop.

For multiple submissions, see [pooling work and replica limits](../../docs/slots.md), [the release-time model](../../docs/releases.md) and [ordered service opportunities](../../docs/calendar.md). Choose configuration candidates in [recipes.json](recipes.json), time them with [tune.py](tune.py), and validate the recommendation on separate work. A short calibration can be slower than the job it would accelerate.

### Render protocols

OSMesa is the default. The optional `--pipeline shared --renderer egl` path
matches NVIDIA EGL to the assigned GPU and checks its device UUID. Select
`--egl-samples 0`, `2` or `4` (default 4) explicitly when comparing systems.
The sample count and renderer are part of the protocol. Their pixels can
differ even for identical physics states. Run two full baselines and
`audit-pairs --require-trajectory` on your device and driver before
attempting any timing comparison. A change of renderer invalidates direct
parity claims with OSMesa. Some A100 drivers produce different values across
repeated OpenGL draws even at the same sample count. These optional
configurations cannot inherit the validation of any other configuration.
