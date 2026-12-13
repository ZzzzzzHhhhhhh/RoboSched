# Profiling and accelerating a LIBERO evaluation

Start with one GPU and central FIFO. Keep the checkpoint, episode list, observation size, seed rule, action horizon, integration steps and model precision fixed. Tune local execution first. Compare cluster schedulers on the same local configuration afterward.

## Run the local comparison

Use the existing initialized LIBERO runtime and the same policy interpreter and weights as the original [GR00T](../examples/groot_libero_batched_policy.py) or [Pi0.5](../examples/pi05_libero_batched_policy.py) example. Pi0.5 still needs the external `icml_pi05_vla` module and the LoRA checkpoint its loader expects. The coordinator and the policy process need [RoboScope Kit](https://pypi.org/project/roboscope-kit/0.13.0/). The native camera gate in the tested release requires robosuite 1.4.0 inside the simulator environment. The core RoboSched package gains no dependencies.

The following command prints a shuffled plan. Add `--execute` to run it sequentially. Pick a new output directory per invocation. Use one or more integer local GPU IDs after `--gpus`. The script starts one policy replica per GPU. Check free CPU, RAM, GPU memory and simulator capacity before including more workers. No remote hosts are configured.

```bash
PYTHONPATH=src python examples/benchmarks/tune_libero.py \
  --model groot --policy-python "$POLICY_PYTHON" \
  --runtime "$LIBERO_RUNTIME" --checkpoint "$CHECKPOINT" \
  --suite libero_goal --episodes 10 --gpus 0 \
  --cases baseline wire camera b4 fixed8 adapt8 k12 k16 fixed16 adapt16 \
  --repeats 1 --out runs/libero-probe
```

Add `--profile` to the plan to collect [host timings](profiling.md) inside every run directory when executed. Read them with `python -m robosched.cli.main analyze --profile runs/libero-probe/r*`. Collect the final timing comparisons in a separate directory with the flag off.

Each case runs the same list. Ten trials per task on LIBERO Goal means 100 episodes per case. Every case uses `fast`, a start barrier, full evaluation, no speculative copies, and the same timing wrapper. The first listed case and first listed scheduler define the reference regardless of execution order. Change `--model` to `pi05` for the second template. The launcher stops if worker metadata do not confirm the requested encoding and camera setting. The original scripts remain available unchanged in their default behavior.

| Case | Workers K | Batch cap B | Collection | Wire format | Skip unused RGB |
| --- | ---: | ---: | --- | --- | --- |
| baseline | 8 | 8 | Immediate | JSON | Off |
| wire | 8 | 8 | Immediate | MessagePack | Off |
| camera | 8 | 8 | Immediate | MessagePack | On |
| b4 | 8 | 4 | Immediate | MessagePack | On |
| fixed8, adapt8 | 8 | 8 | Fixed or adaptive | MessagePack | On |
| k12, k16 | 12 or 16 | 8 | Immediate | MessagePack | On |
| fixed16, adapt16 | 16 | 8 | Fixed or adaptive | MessagePack | On |
| compile8, compile16 | 8 or 16 | 8 | Match fixed8 or k16 respectively | MessagePack | On |

The collection cap defaults to 25 ms in waiting cases. Sweep `--wait-ms 5`, `--wait-ms 25` and `--wait-ms 100` in separate directories if the measured return times justify it. This only limits the collection stage after a server becomes available. Queued requests can still wait for active inference. The adaptive policy uses the last 128 same-episode return intervals from policy completion to the next request. After cold start it waits for outstanding episodes whose median return fits within the cap, allowing up to their estimated 95th percentile plus slack. It stops when full, on shutdown, or when the deadline expires.

Check `pairs.csv` after each repeat. `process_s` includes process startup, warmup and shutdown. `wall_total_s` ends at the coordinator's evaluation completion. `makespan_s` measures the evaluation phase. `policy_fraction` measures policy wall time over the observed call windows, including preprocessing and output handling. It cannot measure CUDA occupancy. `inference_wait_worker_s` is summed over workers and overlaps in time. Keep the full logs and separate cold starts from warm throughput.

**Reject a speed claim when the work changes.** Inspect `different_success`, `different_length` and `total_steps` together. The script screens for matching terminal records. It does not prove identical actions or initial states. GR00T currently seeds a process globally. Its random stream may change with batch membership. Pi0.5 derives the initial noise from the episode and step by default. Numerical differences can still change later actions. Use matched initial-state and action traces for a separate parity audit. Do not turn on video or privileged traces in the timing experiment.

When a configuration looks promising, repeat the comparison on held-out tasks or checkpoints with at least three launches per configuration. Set `--cases k16` to the measured winner and compare `--schedulers central_fifo central_lpt cost_aware_rebalance` on the same GPU list. Include pinned CPU resources, peak memory and total GPU time in the report.

## Use one configuration directly

This example uses immediate collection, up to eight simultaneous requests per model call and twelve environments. Keep the original `--policy-cmd` to test only the worker changes. Check the worker metadata in `completed.jsonl` to confirm what actually ran.

```bash
export ROBOSCOPE_POLICY_ENCODING=msgpack
export ROBOSCHED_LIBERO_CHUNK_CAMERA=1
PYTHONPATH=src python -m robosched.cli.main run \
  --backend roboscope --benchmark libero --suite libero_goal --episodes 10 \
  --runtime "$LIBERO_RUNTIME" --checkpoint "$CHECKPOINT" \
  --policy central_fifo --budget-mode exact --speculative-mode off \
  --eval-mode fast --start-mode barrier --node node0:0:12:1 \
  --policy-cmd "'$POLICY_PYTHON' '$PWD/examples/roboscope_pipeline.py' serve --model groot --batch-size 8 --wait-ms 0 --trace-dir '$PWD/runs/one/timings'" \
  --output-dir runs/one

python examples/roboscope_pipeline.py summary runs/one/timings/*.jsonl
```

The camera switch only affects the native LIBERO worker in fast mode with a declared observation stride greater than one, no step updates, no video and no privileged trace. It uses the Kit's own sensor gate. All physics steps and early termination checks still run. Only enable this on compatible deterministic camera setups. The Kit rejects unsupported sensors. Unset both variables to restore application defaults.

The queue adapter uses Kit 0.13.0's private `PolicyServer._batch_queue`. It checks the expected interface before serving. It keeps the Kit's original validation, FIFO order, duplicate-episode handling, response matching and shutdown. Verify compatibility before changing Kit versions. Strict single-observation calls bypass the collection queue.

## Pi0.5 full-batch experiment

Compare `--model pi05 --cases fixed8 compile8` or `--model pi05 --cases k16 compile16` separately. Use `--pi05-compile` on the policy service for direct runs. Compilation is off by default. The experiment only targets `sample_actions` at the configured batch cap. Partial batches use the original sampler with the same action horizon and integration steps. The loader runs one synthetic batch through each path, restores PyTorch RNG state, prints setup time and maximum absolute action error, and rejects nonfinite results or disagreement outside `rtol=atol=1e-4`. This startup diagnostic still requires a separate policy equivalence test.

Only report a compile comparison when `full_calls` is positive. This count records eligible invocations. Use `TORCH_LOGS=graph_breaks,recompiles` in a separate diagnostic run to confirm graph capture and recompile behavior. A graph break, excessive compilation time, numerical drift or insufficient device memory can make this option unsuitable. Record cold compilation time and cache state. Do not silently replace the baseline. See [PyTorch's compilation guide](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/programming_model.recompilation.html).

## Verify on CPU

With Python 3.12 and roboscope-kit 0.13.0, these commands exercise the real Unix protocol. The benchmark uses synthetic service delays and artificial simulator returns. It checks each reply against two markers in the incoming RGB observations. It does not benchmark the VLA or MuJoCo.

```bash
PYTHONPATH=src:examples python -m unittest discover -s tests -p test_roboscope_pipeline.py -v
PYTHONPATH=examples python examples/benchmarks/bench_roboscope_pipeline.py --ipc-only --repeats 5 --chunks 16 --output ipc.csv
PYTHONPATH=examples python examples/benchmarks/bench_roboscope_pipeline.py --output closed_loop.csv
PYTHONPATH=examples python examples/benchmarks/bench_roboscope_pipeline.py --k16-control --output control16.csv
```

## Bounded probes and configuration selection

For `tune_libero.py`, set `--max-workers` to cap total simulator processes across the requested GPUs. Set `--reserve-gib` to require observed spare VRAM for recommendations. This is a sampled filter, not a hard memory reservation. Memory is sampled once per second using `nvidia-smi`. Brief peaks can be missed. The first case and first scheduler define the reference. Include at least three shuffled repetitions for a candidate to replace it. Each paired run must match terminal flags and lengths and improve external process time by at least 2%. Both thresholds are engineering defaults. The tool writes `recommendation.json` with exclusion reasons, environment and an argument vector when a configuration qualifies. Recheck model actions and timing on held-out data before deploying. A matching terminal record does not prove trajectory equivalence.

For exact single-model RoboScope runs use `--tune-concurrency` or add `probe16` to the case list. This experimental probe holds the original worker pool and model count fixed. It alternates lease caps $K$ and $\lfloor 3K/4\rfloor$ over five windows. Each window discards $K$ transition completions from the throughput estimate and measures the next $2K$. Every completed episode still counts toward evaluation. Both reduced-cap windows must exceed all reference windows by 5% in completed steps per second. Check `nodes/<node>/concurrency_probe.json`. Short jobs keep the reference. A tighter telemetry limit overrides the probe. Mixed task lengths and slowdowns can confound the estimate. Existing workers still occupy memory, so reducing leases cannot recover model or worker allocations.

Queue polling now tests only outstanding completion paths. Kit 0.13.0 publishes a result under the same file name as the pending item. Verify this contract when upgrading Kit. The code leaves the historical completion files available for inspection.

## Compare batches on identical LIBERO observations

Use a separate diagnostic run for this test. It is designed for the two stateless adapters shipped here. The default service captures nothing. For one suite and checkpoint, append `--capture-inputs /absolute/local/path/to/probe` to the `serve` command inside `--policy-cmd`. Each process writes a private `inputs-*` directory with one observation per distinct episode up to the configured batch cap. This includes both raw camera frames, the instruction, proprioception, step and episode identifier. Only enable this where storing those inputs is appropriate. Leave the option off for timing runs. Do not combine captures across checkpoints, suites or repetitions.

Use the policy interpreter in a fresh process on the same device and software stack. Set `CAPTURE` to a single generated `inputs-*` directory and select widths no larger than its file count. For GR00T, set `--model groot` and use its checkpoint and interpreter. For the compiled Pi0.5 path add `--pi05-compile` and include the original batch cap as the largest width.

```bash
"$POLICY_PYTHON" examples/roboscope_batch_probe.py \
  --model pi05 --suite libero_goal --checkpoint "$CHECKPOINT" \
  --inputs "$CAPTURE" --widths 1 2 3 4 5 7 8 --output probe.json
```

The probe repeats single and batched calls, reverses the input order and rotates it by one. An incomplete final group reuses earlier peers to keep the requested width. Counts refer to exposures and can exceed the distinct input count. The comparison checks all returned action values, including actions the simulator might never consume. Nonfinite results, incompatible shapes, dtype changes and missing rows fail the check. The output directory must exist.

- `unstable_repeats` means repeated calls already disagree. Check per-episode noise and mutable model state before attributing differences to batching. The stock GR00T template seeds the process globally.
- `difference_found` flags a counterexample to bitwise agreement for the observed inputs. Inspect `vs_single`, `reverse` and `shifted` separately. Both of these statuses return exit code 1 after saving the report.
- `no_difference_observed` returns 0. It describes this sample only. A matching probe does not authorize switching hardware or kernels.

Run whole episodes on held-out initial states as a separate test. Compare the reference with itself first. Then hold weights, random streams, environment, reset state, precision, action horizon and simulator settings fixed while varying one execution parameter. Use the Kit's LIBERO trajectory tools for state and action attribution where available. Distinguish the first mismatched observation, first mismatched applied action, termination flag, length and score. Report timing and diagnostic runs separately.

## Optional worker transport and preprocessing

The fast LIBERO worker can reuse one Kit client between reset and end of each episode with `ROBOSCHED_LIBERO_SESSION=1`. It closes the client on error and avoids replaying a failed action request. Each new episode reconnects. `ROBOSCHED_LIBERO_RGB=1` copies the two flipped uint8 images channel by channel while preserving the native feature builder. The two options are independent, default to off, and only apply to the fast native LIBERO worker in Kit 0.13.0. They leave frame selection and action horizons unchanged. The worker interpreter must be able to import the matching Kit distribution. The adapter runs in the simulator child process. The installed Kit files remain unchanged.

In `tune_libero.py` compare `--cases wire session rgb both` for immediate MessagePack delivery with intermediate rendering retained. Compare `--cases fixed8 worker8` for the same two changes added together to the existing fixed-wait camera configuration. The sweep explicitly resets both switches for other cases. Inspect the effect with and without policy latency. Changes to request timing can change batch composition and therefore actions.

```bash
export PYTHONPATH="$PWD/src:$PWD/examples"
python examples/benchmarks/bench_libero_worker.py worker.csv
python examples/benchmarks/bench_libero_worker.py waits.csv --collection
```

The CPU benchmark runs the real Kit server, native action queue and MessagePack transport with synthetic 256 × 256 RGB frames. A toy policy returns image markers that the client checks on each action. The delayed case sleeps for 5% of the archived Pi0.5 latency curve with a simulated 5 ms return delay plus deterministic jitter. These are transport and batching measurements only.

## One-chunk diagnostic for Pi0.5

This diagnostic tests whether one batch-width change alters a complete closed-loop episode. Use the same runtime, policy Python environment with `icml_pi05_vla`, checkpoint, GPU and suite as in the normal Pi0.5 run. Keep deterministic episode and step noise. The following command prints all three commands by default. Add `--execute` to run them. Choose a fresh directory each time.

```bash
PYTHONPATH="$PWD/src:$PWD/examples" python examples/pi05_one_chunk.py run \
  --policy-python "$POLICY_PYTHON" --runtime "$LIBERO_RUNTIME" \
  --checkpoint "$CHECKPOINT" --suite libero_goal --episodes 2 \
  --gpus 0 --width 8 --step 0 --out runs/pi05-step0
```

Use a nonnegative multiple of five for `--step`, the zero-based index of the first action in the target chunk. Each policy request calls the original stateless singleton path. At the selected step, each arm also evaluates the observation repeated to the specified width with the same keyed noise and rechecks singleton repeatability. The intervention sends the first row of the padded batch. The reference and its repeat send the singleton result. Repeated rows are internal policy inputs and never become additional LIBERO episodes. This isolates width and row-zero arithmetic. Use the separate same-observation probe for genuine neighbors and permutations. A stateful policy or process-wide random generator needs a different intervention design.

The probe writes hashes of input features and per-step actions, and the largest absolute difference at the target. It never writes raw images. Run `python examples/pi05_one_chunk.py check runs/pi05-step0` to recheck coverage. Compare `eligible`, `executed_action_changed`, `lost` and `gained`. The executed prefix is inferred from LIBERO's step count and the fixed horizon. Partial final chunks only contribute actions reached by both runs. The diagnostic rejects missing requests, repeated episode IDs, disagreements in the reference repeat or pre-intervention prefix, and unexplained changes without a changed executed action. An intervention past termination has no exposure. Even a valid comparison with zero exposures gives no information about that step. Check the per-episode rows before interpreting the result. Extra policy evaluations and logging make the diagnostic unsuitable for throughput comparisons.

## Simulator startup and reset controls

All three switches default to off. They apply to the native LIBERO worker in `fast` mode. The launcher forwards explicitly configured LIBERO switches and the policy wire format to SSH agents. Each host must have the same worker code. The policy checkpoint, action horizon, precision, and serving implementation stay fixed.

| Variable set to `1` | Effect | Scope |
|---|---|---|
| `ROBOSCHED_LIBERO_PRELOAD` | Import Kit, LIBERO and the simulation bindings while the policy loads. The worker receives its final arguments only after the health check and contract handshake. | Use on machines with enough CPU and memory for concurrent imports. Check total process time and peak memory. |
| `ROBOSCHED_LIBERO_EGL_MATCH` | Query `EGL_NV_device_cuda` after applying the worker's CUDA mask. Select the unique EGL device corresponding to visible CUDA ordinal zero. | NVIDIA EGL, one numeric CUDA device per simulator. Missing support, ambiguous mappings and an existing display are errors. Verify UUIDs on each host since device ordering can vary. |
| `ROBOSCHED_LIBERO_REUSE_MODEL` | Keep the compiled environment and renderer for the same task. Restore the Panda gripper accumulator and call the native soft reset, initial-state setter and settling loop. A task change still creates a new runtime. | Experimental, unrecorded `libero_goal` only. Requires robosuite 1.4.0, MuJoCo 3.2.3 and a single Panda gripper. The reset mode has its own resume fingerprint. |

Start with the existing camera configuration and add preload. Select EGL matching on qualified hosts for every arm. An unverified host can render on a different GPU even when the CUDA mask looks correct. The launcher log shows the chosen EGL index.

```bash
export ROBOSCOPE_POLICY_ENCODING=msgpack
export ROBOSCHED_LIBERO_CHUNK_CAMERA=1
export ROBOSCHED_LIBERO_PRELOAD=1
export ROBOSCHED_LIBERO_EGL_MATCH=1
```

For a separate reset experiment, add `ROBOSCHED_LIBERO_REUSE_MODEL=1` to a fresh run. Keep the switch off when comparing policies under an exact observation protocol. A pair of successful episodes with equal lengths can still differ in action bytes. Compare fixed-action trajectories on the same host, check RGB at every policy request, then compare actual closed-loop actions and results. Include a second episode on the same runtime to expose hidden controller state. The launcher's coverage checks only validate the record set.

The tuner accepts `--cases camera preload reuse` and an optional `--egl-match` for all arms. The three cases hold the batch cap and concurrency at eight. Use the same policy configuration in every arm. The tuner reports the reset case for manual review and excludes it from automatic selection because terminal records cannot establish trajectory parity. The established default case list is unchanged.

### Per-item simulator timings

Set `ROBOSCHED_LIBERO_PROFILE=1` to add `result.metadata.robosched_sim` to the native fast worker's entries in `completed.jsonl`. Use the same value in all measured arms. The flag is independent of the host-level `--profile` option. It adds clocks around environment calls without saving RGB frames or policy actions.

Each item reports `build_s` (task construction, charged once to the first item), `reset_s`, `set_init_state_s`, `step_s` and `step_calls` (including settling). Kit still reports `inference_wait_s` separately. The per-worker times overlap across workers. Do not sum them into makespan. Build time lies outside Kit's chunk duration. A small `kit.worker_ready` with preload reports the remaining delay after policy setup. It excludes the imports hidden behind setup.

```bash
python - "$RUN/completed.jsonl" <<'PY'
import collections, json, sys
totals = collections.Counter()
with open(sys.argv[1]) as rows:
    for line in rows:
        meta = json.loads(line)["result"]["metadata"]
        totals.update(meta["robosched_sim"])
        totals["inference_wait_s"] += meta["inference_wait_s"]
print(dict(totals))
PY
```
