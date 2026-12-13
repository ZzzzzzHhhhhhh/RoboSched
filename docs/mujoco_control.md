# Reproducible full control runs on a CPU

This optional example runs complete seeded Walker2d, Hopper or HalfCheetah episodes through the normal coordinator, vector agent, outcome log and resume path. It is also a small test case for changes to the inference code. The default scheduler, LIBERO integration and core installation remain unchanged.

## Start here

Use a separate Python 3.12 environment. Run from the source checkout. The download command needs `curl` and reads only tensor archives at pinned revisions. It verifies each SHA-256 before loading with `weights_only=True`. Set `ROBOSCHED_SAC_CACHE` to choose a local directory, or use `~/.cache/robosched/sac`. Workers require these files locally and never fetch them.

```bash
python -m pip install -e '.[control]'
python examples/mujoco_sac.py Walker2d Hopper HalfCheetah
export PYTHONPATH="$PWD/src:$PWD/examples"
python -m robosched.cli.main run --backend vecenv \
  --python-backend mujoco_control:make_backend \
  --backend-config-json '{"task":"Walker2d","engine":"batch","actor":"grouped","threads":4,"episodes":128,"start":448,"audit":true}' \
  --node cpu0:cpu:64:1 --policy central_fifo --pilot-episodes-per-task 0 \
  --speculative-mode off --budget-mode exact --status-interval-s 0 \
  --output-dir runs/walker-audit
```

Choose a new output directory for each configuration. Use `--resume` only with the original settings and files. Read `summary.json → official_result.mean_return` and each `completed.jsonl → result.records[0].metrics`. Gymnasium returns an environment termination flag and a separate time-limit flag. The scheduler's binary success field in this example merely denotes truncation without environment termination. In particular, stock HalfCheetah runs to the time limit. Use the returns and flags for control comparisons.

## Select slot count and check semantics

```bash
PYTHONPATH="$PWD/src:$PWD/examples" python examples/benchmarks/bench_mujoco_control.py \
  check.jsonl --tasks Walker2d Hopper HalfCheetah --slots 8 16 32 64 \
  --threads 4 --start 384 --calibration 64 --episodes 128 --repeats 3
```

The benchmark compares all candidates with the default Gymnasium environment and singleton actor. It screens the full observation, action and reward digests, termination flags, step counts and returns. Among candidates passing calibration, it chooses the lowest measured time on that seed range. On independent seeds it audits the decision and the baseline again, then repeats both in shuffled order. A mismatch ends the experiment. Use `"engine":"gym","actor":"single"` if the selected path disagrees. Repeat calibration when the hardware, weights, libraries or evaluation task change. A sample match gives no guarantee for unseen inputs.

The local timer includes resets, policy calls, simulation, auto-refill and result building. It excludes environment construction, model loading, hashing and coordinator traffic. Time the full CLI command separately with `audit` disabled for a deployment estimate. The thread setting controls the physics pool per worker. The PyTorch policy uses one intra-op thread. Changing the number of slots changes inference shapes, memory use and tail utilization. Compare against the same optimized FIFO configuration before attributing any speedup to scheduling.

| Option | Meaning |
| --- | --- |
| `engine=gym` | Default Gymnasium v4 environments stepped one at a time |
| `engine=batch` | Gymnasium resets, full integration state transfer, native [MuJoCo Batch](https://mujoco.readthedocs.io/en/stable/python.html) stepping for active slots, NumPy reconstruction of default v4 observations, rewards and terminal flags |
| `actor=single` | One PyTorch linear call per layer per observation |
| `actor=grouped` | One batched matrix-vector product per layer with separate rows. Verify on the target CPU |
| `actor=native` | Standard batched linear. Its arithmetic may change the closed-loop trajectory |
| `audit=true` | Keep each slot's trace in memory up to its horizon and store SHA-256 digests on completion |

The supported control case is one fixed SAC actor per run, deterministic mean actions, default frameskip and reward settings, no rendering, no sensors consumed by the policy and a 1,000-step limit. The [Walker2d](https://huggingface.co/sb3/sac-Walker2d-v3), [Hopper](https://huggingface.co/sb3/sac-Hopper-v3) and [HalfCheetah](https://huggingface.co/sb3/sac-HalfCheetah-v3) actors were trained on v3 tasks. We reuse them on v4 for controlled execution experiments. Do not treat these returns as official benchmark scores. Gymnasium may print a deprecation warning. Physics engines and wrappers with different states, contacts, observations or termination logic need their own parity tests.

## Runtime behavior

A worker that still has active work asks for an immediate reply to a refill request. Empty replies back off for 20 to 80 ms while the active count stays unchanged. A count change reopens the window. Idle workers can still long-poll. Under a burst of newly available work, an unchanged live set can therefore incur a delay before its next probe. Static plans can opt into bounded fetches even with lease expiration disabled.

The vector agent checks item uniqueness, batch lengths and step counts. Each step can report several completions in a single request when the coordinator advertises support. The coordinator processes results in order with the usual per-item validation and logging. A valid prefix can persist if a later result fails. Resubmitting that prefix does not duplicate the canonical outcome. Pending assignments for the next checkpoint wait for active slots from the previous checkpoint to drain. The local launcher can release the final server grace interval after the job is complete and all local workers have exited successfully.

## Overlapping policy and simulation

Use `overlap_min_batch` only with an independent, deterministic policy that returns owned action buffers and gives identical actions when the batch is split. A positive value of at least two enables the split at that many live slots. The default is zero. The example restricts this option to the native batch engine and grouped actor. Test it on the target machine.

```bash
PYTHONPATH="$PWD/src:$PWD/examples" python examples/benchmarks/bench_mujoco_control.py \
  tune.jsonl --tasks Hopper HalfCheetah Walker2d --slots 64 128 \
  --baseline 128 --overlap-min-batch 32 --threads 4 --start 704 \
  --calibration 128 --episodes 128 --calibration-repeats 3 --repeats 3
```

The command compares each slot count with and without overlap, checks against singleton Gymnasium rollouts on calibration seeds, and chooses the smallest median warm wall time among matching candidates. It audits the chosen configuration and serial baseline on held-out seeds before recording the final timings. Read `selected` as the slot count, `overlap_min_batch` as a backend configuration value, and compare `cpu_seconds` as well as wall time. The command leaves production defaults unchanged. Calibration and reference evaluation have a cost and should be amortized over repeated runs.

The runner submits the first group's simulation to one helper while the main thread predicts the other group's actions. It can predict the first group's next action while the second group steps. It joins both before publishing results or resetting slots. Unused predictions may be discarded. A custom adapter must support advancing only the specified slots, running the step call on a helper, and retaining observations across subsequent calls. A recurrent actor, shared mutable buffers, a global simulator step or a batch-sensitive RNG can invalidate the calculation. See [profiling](profiling.md) for the timing boundaries.
