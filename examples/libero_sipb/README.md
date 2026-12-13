# LIBERO-Goal with persistent simulators and a shared policy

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
* Each process retains up to `--cache` live environments and advertises the resident tasks after successful completion. The worker restores the clean snapshot, resets its seed and applies the requested initial state. It skips camera frames unused by this policy during reset, settling and open-loop actions. Keep this worker scoped to LIBERO-Goal and a policy that only observes replanning frames. The optional compiled MJCF cache depends on the MuJoCo version.
* Startup overlaps policy loading with simulator initialization and initial settling. A worker waits for the correct policy before the first query. With multiple replicas, each worker routes to its ID modulo the replica count. Set `--replica-peak-gib` only for a measured peak on a reserved GPU. The launcher retries a failed parallel-start eligibility check once after 1.1 seconds and records `startup_width` in `timing.json`. Compare the realized width as well as the requested replica count.
* A fixed collection window is the default. `--adaptive-wait` learns the interval between a reply and the next request from the same client within an episode. It drains queued requests first, caps extra collection by the oldest arrival and the measured batch service time, and keeps the policy tensor shape fixed. Inspect `server.gap_samples`, `server.prediction_batches` and `server.collect_s` in `stats.json`. Use the engine's real queries divided by calls and canonical width for slot utilization. Padding happens inside the adapter.
* To test the collection rule alone, compare with `--wait-ms 15` and omit `--adaptive-wait`. To measure a serial-start reference that also renders unused reset frames, add `--reference-runtime` to that fixed configuration. The reference is a controlled variant of this runner.
* Each completed episode reports actual builds, worker times and SHA-256 digests for query observations, executed actions and simulator states with rewards and termination flags. Hash equality covers the recorded fields. A new device, render path, model, suite, precision or shape needs its own paired check. Reject a speed comparison if the two paths disagree.
