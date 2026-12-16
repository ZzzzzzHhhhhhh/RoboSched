# One local checkpoint, four suites, one result

The [single-command evaluator](../examples/libero_sipb/evaluate.py) runs all ten tasks in each of LIBERO Spatial, Object, Goal and Long. Each task uses initial states 0 through 49 by default. The primary result always includes the entire requested grid. It uses Linux OSMesa and the native GR00T N1.7 LIBERO Panda adapter, one local checkpoint, width 8, padded length 160, a replanning horizon of 8 and ten settling steps. This is a source-checkout example. The scheduler itself does not install simulator, model or rendering dependencies.

## Prerequisites

Use trusted weights, dataset files and a trusted local installation. No files are downloaded. The simulator interpreter needs LIBERO, its configuration and assets, NumPy, robosuite 1.4.0 and a supported MuJoCo build (3.2.3 or 3.3.2 in these experiments). The policy interpreter needs the compatible GR00T N1.7 checkout, a local Cosmos-Reason2-2B backbone, its model dependencies and RoboScope Kit. A [community four-suite checkpoint](https://huggingface.co/twanghcmut/GR00T-N1.7-LIBERO-4suite-combined) and [NVIDIA's per-suite release](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO) have different scopes. Choose a checkpoint covering the requested tasks. This runner uses the former protocol.

Run from the RoboSched checkout. Set the two Python executable paths as well as `LIBERO_ROOT`, `LIBERO_CONFIG_PATH`, `GR00T_REPO_PATH`, `ROBOSCOPE_KIT_SRC`, `GR00T_QWEN3_BACKBONE_PATH` and `CHECKPOINT` for your installation. Use absolute paths. `LIBERO_ROOT` contains the `libero` package. `LIBERO_CONFIG_PATH/config.yaml` must already exist. `ROBOSCOPE_KIT_SRC` points to the package's `src` directory. Select an assigned physical GPU index and an allowed CPU mask. The runner inherits the mask. It rejects a selected index missing from a numeric `CUDA_VISIBLE_DEVICES` list. UUID and remapped device masks need a site-specific launcher. Load any required system OSMesa libraries first.

```bash
export PYTHONPATH="$PWD/src:$PWD/examples:$LIBERO_ROOT:$ROBOSCOPE_KIT_SRC"
export LIBERO_CONFIG_PATH GR00T_REPO_PATH ROBOSCOPE_KIT_SRC GR00T_QWEN3_BACKBONE_PATH
taskset -c "$CPU_SET" "$SIM_PY" examples/libero_sipb/evaluate.py \
  --policy-python "$POLICY_PY" --checkpoint "$CHECKPOINT" --gpu "$GPU" \
  --workers 24 --episodes 1 --out results/smoke
```

This first invocation runs 40 primary episodes and independently reruns all 40 from fresh environment instances. Use a new destination each time. Remove `--episodes 1` for a full 2,000-episode primary evaluation. Use an outer wall clock to include command startup, reporting and teardown.

```bash
/usr/bin/time -f '%e %U %S %M' -o full.wall taskset -c "$CPU_SET" \
  "$SIM_PY" examples/libero_sipb/evaluate.py \
  --policy-python "$POLICY_PY" --checkpoint "$CHECKPOINT" --gpu "$GPU" \
  --out results/full
PYTHONPATH=src python examples/libero_sipb/evaluate.py --inspect results/full
```

**The default also reruns the full grid.** This costs a second set of policy calls. The same loaded checkpoint serves both jobs with separate sockets, fresh counters, independent simulator pools and the same per-query seeds. The first job includes checkpoint startup. The second uses the resident policy. Dividing these two times would confound startup and runtime differences. `program_seconds` counts the two submissions, the first result check, and closing the session. `primary_seconds` counts just the first submission. The report never credits a saved rerun as an evaluation speedup.

The default `portable` setting enables capacity-aware assignment, shared preparation, compatible layout reuse, controller-stage physics reuse and conservative visibility checks. It requires no additional compiled rendering module. Each optional profile keeps the policy, width, horizon, precision, image dimensions and audit fields fixed.

Keep `--scheduler capacity` for the reference configuration. The experimental [family scheduling rules](family_setup.md) provide a matched control for starting long jobs earlier (`--scheduler priced`) and a joint decision about additional environment copies (`--scheduler family`). They affect job order and placement only. Validate each setting against a saved reference with the same protocol and input records.

| `--profile` | Controller reads | CPU image preparation | Overlap a full batch |
| --- | --- | --- | --- |
| `cached` | stock | original processor | no |
| `portable` | stock | original processor | no |
| `fused` | shared | original processor | no |
| `ahead` | shared | original processor | yes |
| `dense` | shared | dense layout | no |
| `overlap` | shared | dense layout | yes |
| `direct` | shared | byte lookup and direct packing | no |
| `direct-ahead` | shared | byte lookup and direct packing | yes |
| `isolated` | shared | direct packing in a separate CPU process | yes |

**The isolated profile is experimental.** One CPU-only child loads the local checkpoint processor, using the same CPU mask as the service. The model runs only in the original process. The child uses a private pipe for JSON descriptors and a 64 MiB mapping for dense arrays. On Linux it uses a memory file where available. Each receiver takes ownership of its own copy. Only one next batch can be prepared. No network interface or background service is created.

The parent restores its own processor's field order. For the first actual batch of each observed width in each job, it compares the entire prepared payload with the local original path, including padded rows. Every real query still gets the usual tensor fingerprint. This does not guarantee equivalence for new checkpoints or software. Use a fresh rerun. The extra process pays its own import, processor setup, transfer and copy costs. It can lose time on short jobs and under CPU pressure. Compare `--profile direct-ahead` with `--profile isolated` on the target workload. At the lower level, `bench.py --input-layout isolated` can also be tested without overlap. The session CPU measurement includes the extra process through its last completed input. Count process shutdown with the outer clock.

**Start with the default on a new installation.** The accelerated processor and controller paths check supported source revisions. Direct packing requires a C11 compiler named `cc` on the policy host and an executable temporary directory. It compiles [a small CPU function](../examples/libero_sipb/pack_pixels.c) for the life of this process. The [wrapper](../examples/libero_sipb/input_layout.py) evaluates the pinned channel transform at all 256 byte values, preserves the original resize, and checks the first batch of each shape against the reference packing in each job. The per-request audit additionally records the resulting model inputs on the CPU. A faster isolated input conversion can lose time to CPU contention during closed-loop evaluation. Compare whole jobs on the intended machine.

An optional `--pass-library /absolute/path/draw.so` enables separate direct and reflected visibility checks for the primary run. Use only a library produced by [the pinned build](../examples/libero_sipb/mesa/build.py) against the same local OSMesa and MuJoCo version. `--lp-threads 0` disables the llvmpipe thread pool for the primary run. The reference uses the original input layout, serial preparation, stock controller, two llvmpipe threads and a fresh hard-reset environment every episode. It retains the policy adapter and observation cadence. A separate [stock replay](stock_replay.md) checks the simulator without this wrapper.

If the simulation and model compete for a small CPU allocation, try `--worker-nice 6` in a paired run. It lowers the priority of the primary simulator processes within the inherited CPU mask. It does not raise policy privileges, reserve cores, change the reference or guarantee a particular CPU share. Keep the default 0 when unsure. Check both call duration and batch occupancy. Use `--scheduler split` for simple task affinity or `--scheduler fifo` as a control against the default `capacity` assignment. `openings` and `occupancy` are experimental.

## Short jobs with large checkpoints

Use `--asset-readers 4` on a fast local disk to hash different files concurrently before model loading. The default is one reader. The limit is also capped at the number of CPUs in the inherited affinity mask. All reads finish before loading begins. Each file keeps its original SHA-256 stream, aliases share one read and the sorted content manifest is independent of completion order. A single large file still takes one reader. A shared filesystem may be faster with fewer readers.

The session checks for tree changes after hashing and again after each job. No hash is reused between separate invocations. Use immutable inputs throughout a run. `timing.json` reports the bound manifest's `asset_reader_limit`, `asset_unique_bytes` and the current job's `asset_check_s`. Only the first job in a session reads all bytes. Use an outer wall clock to include this work in deployment timings.

## CPU cost of per-request evidence

With spare CPU capacity, try `--tensor-readers 4` for the primary job. Each real request owns an independent SHA-256 stream over its seed, model inputs and decoding state. At most one thread updates a given stream. The service waits for every row before exposing the batch to inference. The order of the fields, the bytes and the request identifiers stay fixed. The reference returns to one reader. The default is one reader throughout.

These threads share the policy's CPU mask. Allocating more to hashing can slow the simulator or delay launches. The `model_hash_s` and `model_readers` fields in `stats.json` describe wall time inside this check and its concurrency limit. With input overlap, part of this time may be hidden behind the previous call. Use `compare.py --include-pipeline` for audited pairs with different row concurrency.

## Compare two user-facing runs

Use `--profile cached --scheduler split` to measure the earlier path with cleaned environment reuse. This control uses the standard controller and simulation stages. Omit `--pass-library` for this control. To isolate the effect of assignment, repeat the candidate profile and change only `--scheduler capacity` to `--scheduler fifo`. This changes the order in which workers get episodes. Policy requests use FIFO in both cases.

After `results/full` has passed its full rerun, two further commands can use the stored reference. Each starts its own policy and executes every primary episode.

```bash
run_trial() {
  taskset -c "$CPU_SET" "$SIM_PY" examples/libero_sipb/evaluate.py \
    --policy-python "$POLICY_PY" --checkpoint "$CHECKPOINT" --gpu "$GPU" \
    --reference results/full "$@"
}
run_trial --profile cached --scheduler split --out results/cached
run_trial --profile ahead --scheduler capacity --out results/ahead
PYTHONPATH=src python examples/libero_sipb/evaluate.py \
  --inspect results/ahead --versus results/cached --explain
```

The comparison rechecks both full verifications, asset and installed-source identities, and the primary trajectories against one another. It refuses sampled or unchecked runs. The ratio uses first submissions, including the corresponding policy initialization. It excludes fresh reruns, inspection, saving references and final program teardown. Measure the whole command separately to compare user wait times. The output records changes in worker count, render threads and worker priority. Keep these fixed when testing a scheduling change. Independent replications and a balanced order are still needed to assess timing variability.

## What would adding workers buy?

Run `PYTHONPATH=src python examples/libero_sipb/evaluate.py --inspect results/full --explain` on a saved evaluation. This verifies the saved report first and prints an additional `performance` section. It leaves the sealed result unchanged. Use `examples/libero_sipb/capacity_report.py JOB` on a single bench job with a complete trace for timing analysis only. Both paths work offline.

First read `elapsed_parts`. These five parts add to the primary elapsed time. The separate asset timer, worker CPU, and overlapped preparation may already be included in those parts. A large CPU fraction means the job used much of its permitted CPU time. Other applications can still interfere. A batch-thread switch is a scheduling observation, with no specific cause implied.

The three `calls` limits progressively impose episode dependencies, worker count, and recorded assignment. The count with the same workers also uses an [indivisible-job load bound](slots.md). If the observed count is already close to that limit, estimate the remaining arithmetic opportunity with `unchanged_mean_and_edges`. This calculation removes all unserved gaps and collection time and charges the lowest allowed count at the same mean cost. It holds startup and outside time fixed. A target of twice the speed requires the mean to fall to at most `mean_ms_needed_for_2x_at_count_bound`, or is impossible at those fixed edges when the field is null. The calculation makes no claim that the bound is reachable or that the mean stays constant after changing the schedule.

The separate `fixed_assignment_scenario` uses the [call frontier](call_frontier.md) for the observed sum of episode lengths per worker, with common median durations and the measured CPU budget. It reports a steady worker count and a finite-job tradeoff. The CPU estimate includes job overhead while the lane estimate ends at the final reply. The maximum is an optimistic calculation inside that scenario. The section is null if no within-episode return was observed or timings are too small. Do not change a deployment based on this estimate alone. Recheck timing and trajectories at the candidate setting.

## How to read the verification scope

* `--verify all` is the default. Only `scope=all` and `trajectory_verified=true` indicate a full paired match. The checker compares each episode's two RGB views, observed robot signals, policy requests, CPU model inputs, full reply chunks, executed controls, state digests, rewards, terminal flags, lengths and outcome.
* `--verify 1` samples one initial state per task after recording all primary results. Larger integers choose that many states per task without replacement. A total of 40 checks in a full run leaves 1,960 unchecked. A passing subset has `selection_verified=true` and `trajectory_verified=false`. Any observed disagreement exits nonzero.
* `--verify 0` runs just the requested evaluation. No equality claim is made. The action records remain available for later simulator checks.

`result.json` separates the primary task scores from the checks. `draw.json` contains the primary evidence digest and the subset ranks. `run/primary` stores the actual manifest, per-episode records, timings and service traces. `run/reference` contains a fresh rerun when requested. Inspection recomputes the result from the saved evidence and requires no simulator or GPU. The hashes check internal consistency of trusted logs. They are not digital signatures.

## Reuse a complete reference while tuning

**When a grid already has a successful independent rerun, a second scheduling experiment can check every new trajectory against that saved reference.** This saves the cost of generating the reference again. The new primary still executes every episode. Choose a previously completed output directory from this command with the same seed, checkpoint, initial states, CPU mask and GPU. For the full run above, a different worker count can be checked as follows.

```bash
taskset -c "$CPU_SET" "$SIM_PY" examples/libero_sipb/evaluate.py \
  --policy-python "$POLICY_PY" --checkpoint "$CHECKPOINT" --gpu "$GPU" \
  --workers 16 --reference results/full --out results/other-workers
PYTHONPATH=src python examples/libero_sipb/evaluate.py --inspect results/other-workers
```

The command rechecks the prior full report and copies only the evidence for its fresh job to `archive/reference`. It rejects partial checks, earlier archived comparisons, incompatible protocols and unavailable device identities. `sources.json` lists the declared GR00T, Kit, LIBERO and robosuite Python source hashes and policy package versions. Their digest joins the asset fingerprint. An older result without this file can be inspected but cannot supply a saved reference. Keep software and assets immutable and use the same checkout path. Changed installed code, local binary libraries and driver behavior can require fresh checks. These checks identify the declared inputs and the recorded runtime, without certifying the entire operating system.

The format `libero-archive-v1` records `reference_origin=previous_full_rerun` and `fresh_episodes_this_run=0`. A successful comparison still requires a complete query and trajectory match. For speed measurements include the reference cost where it was paid and time each new primary independently. The saved job ran under a different background load and after checkpoint startup. Its own elapsed time is unsuitable as a paired cold-start baseline.

## Exact conditional limit for a zero-discrepancy sample

Suppose there are $g$ equal-sized tasks with $n$ initial states per task. The set of discrepant pairs must be fixed independently of the audit draw. Select $k$ states independently and uniformly without replacement in each task. Given $d_i$ differences in task $i$, the chance of missing every difference is
$$
\prod_i\frac{\binom{n-d_i}{k}}{\binom{n}{k}}.
$$
The ratio of consecutive factors in a single task is $(n-d_i-k)/(n-d_i)$ while positive. This decreases with $d_i$. Moving a discrepancy from a task with a higher count to one with at least two fewer cannot reduce the product. Thus at fixed total $D=ag+r$, the worst case puts $a+1$ discrepancies in $r$ tasks and $a$ in every other task. The [implementation](../src/robosched/core/spotcheck.py) uses exact integer ratios and inverts this nonincreasing probability at 0.05. With no differences observed, use the largest $D$ whose miss probability exceeds 0.05. On any observed discrepancy, the runner rejects the pair and provides no such limit. This gives one-sided coverage under the stated assumption.

For 40 tasks, 50 states each and one draw per task, even a perfect sample leaves a conditional upper limit of 144 discrepancies. With five draws per task the limit is 28. If failures depend on batch composition, machine load, or the sampled schedule, a fixed discrepancy set may not exist. Use the observed coverage only in that case. The limit is neither a per-episode guarantee nor evidence about other model versions.

This is a fixed-size check. [SUITE](https://arxiv.org/abs/1809.04235) handles stratified auditing with nuisance allocations in a different application. [Finite-population sequential auditing](https://www.mdpi.com/2227-7390/14/18/3427) addresses sequential release decisions. This check uses neither early stopping nor adaptive peeking.
