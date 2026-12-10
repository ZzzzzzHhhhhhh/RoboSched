# RoboSched

**RoboSched** is a lightweight, zero-dependency distributed evaluation scheduler for embodied AI and closed-loop simulation across shared, heterogeneous, or multi-site GPU clusters.

It turns slow single-GPU or statically sharded evaluation runs (LIBERO, RoboTwin, SimplerEnv, ManiSkill, IsaacLab, Genesis, MuJoCo, or custom scripts) into fault-tolerant, tail-balanced multi-GPU / cross-host runs—without Docker, without Ray, without shared storage, and without transferring RGB observations over the network.

---

## What Problem Does It Solve?

Multi-GPU evaluation on real research clusters regularly wastes 30%–55% of GPU time because of four coupled constraints:
1. **Unequal & contended GPUs**: on shared lab servers (or mixed 4090 / A100 / H100 / B200 clusters), fixed episode sharding (`i % N` or round-robin) leaves fast GPUs idling for minutes waiting on slow or contended GPUs.
2. **Bimodal rollout durations & scene-switch costs**: failed episodes hit `max_steps` (often 2×–4× longer than successes), while naive dynamic FIFO queues repeatedly switch tasks (triggering costly simulator resets) and let slow GPUs grab long tasks at the end, extending makespan.
3. **Single-sample inference bottleneck (`B=1`)**: duplicating heavy VLA models across many replicas exhausts VRAM on shared GPUs, whereas single-sample inference leaves modern GPUs under-utilized.
4. **Operational fragility**: a single OOM, node crash, or job preemption forces manual restarts or risks missing/duplicated episodes in the final score.

**RoboSched** fixes all four at the scheduling and execution layer:
- **Decoupled online cost estimation**: separates hardware-invariant task work (`S_t`, Empirical Bayes shrinkage + variance-aware priority `S_t + 0.5*sigma_t`) from task-invariant node throughput (`R_m`, sliding window + cold-start damping) and learns task-switch overhead online.
- **Full-lifecycle tail elimination**: zero-barrier async start (`--start-mode async`), one-time `/dev/shm` checkpoint staging (`--stage-checkpoint-shm`), non-blocking streaming pilot, periodic mid-run contiguous block rebalancing, switch-aware ERT-guarded tail work-stealing, and optional idempotent speculative tail backup (`--speculative-tail`).
- **Native low-VRAM micro-batching (`--eval-mode fast` + `act_batch`)**: coalesces concurrent simulator observations into batched VLM+DiT inference on just `g=1` model replica per GPU (~5.9–6.4 GiB VRAM for GR00T-N1.7).
- **Production reliability & canonical audit**: sub-millisecond async group-commit WAL (`completed.jsonl`), exact `--resume`, heartbeat + lease expiry crash recovery, and strict 100% coverage / zero-duplicate verification.

---

## Installation

Pure Python 3.10+ standard library core—no required third-party dependencies:

```bash
pip install -e .
# Optional YAML config support:
pip install -e ".[yaml]"
```

Run a 3-second preflight check on local GPUs, VRAM headroom, local disk latency, and optional SSH hosts:

```bash
robosched doctor --max-gpus 4
```

---

## Three Ways to Use RoboSched

### Mode 1: Zero-Code CLI Wrapper (`--backend cmd`) — Works with ANY Existing Script

Wrap any existing standalone evaluation script (LIBERO, RoboTwin, SimplerEnv, ManiSkill, IsaacLab, MuJoCo, Habitat, custom RL) without importing `robosched`. RoboSched sets `CUDA_VISIBLE_DEVICES` per node automatically and reads metrics from `{result_json}` or the last JSON line printed to stdout (`{"success": true, "steps": 142}`).

```bash
# Try immediately with zero GPUs using the bundled demo script:
robosched run --backend cmd \
  --tasks pick_cube,open_drawer,stack_blocks,pour_water --episodes 5 \
  --cmd "python3 examples/cmd_eval_demo.py --task {task} --episode {episode} --out {result_json}" \
  --node fast_gpu:0:4:1 --node slow_gpu:1:1:1 \
  --output-dir runs/cmd_demo

# Or pass a JSONL manifest (--items-jsonl) with arbitrary custom columns:
# {"task": "open_drawer", "seed": 42, "scene": "kitchen_01"}
# and reference {task}, {seed}, {scene}, {gpu}, {result_json} directly in --cmd!

# Or launch from a JSON/YAML config file (CLI flags override config values):
robosched run --config examples/configs/cmd_demo.json
```

### Mode 2: Custom Python Backend (`--backend python`)

Implement a 3-method `EvalBackend` (or `PythonFuncBackend`) with optional `setup_node()` / `teardown_node()` hooks to load a persistent GPU model once per node and execute items without subprocess startup overhead. See [examples/custom_simulator_backend.py](examples/custom_simulator_backend.py).

```bash
PYTHONPATH=src:examples robosched run \
  --backend python --python-backend custom_simulator_backend:build_backend \
  --node node0:0:4:1 --node node1:1:2:1 --node node2:2:1:1 \
  --output-dir runs/python_demo
```

### Mode 3: Native RoboScope Kit + Dynamic Micro-Batching (`--backend roboscope`)

Zero-invasively wraps `MINT-SJTU/RoboScope-Kit` benchmarks (LIBERO, RoboTwin, CALVIN, RoboCasa, MetaWorld, etc.) with persistent policy pools, worker pools, and `--eval-mode fast` dynamic `act_batch` coalescing (see [examples/groot_libero_batched_policy.py](examples/groot_libero_batched_policy.py) and [examples/configs/roboscope_libero_4gpu.json](examples/configs/roboscope_libero_4gpu.json)).

```bash
robosched run --backend roboscope \
  --benchmark libero --suite libero_goal --episodes 50 \
  --runtime /path/to/runtimes/libero --checkpoint /path/to/ckpt \
  --policy-cmd "/path/to/policy-venv/bin/python examples/groot_libero_batched_policy.py" \
  --eval-mode fast --start-mode async --speculative-tail --stage-checkpoint-shm \
  --node gpu0:0:8:1 --node gpu1:1:8:1 --node gpu2:2:8:1 --node gpu3:3:8:1 \
  --local-scratch /tmp/robosched_scratch --output-dir runs/libero_goal_500ep

# Sweep multiple checkpoints while chaining cost_cache.json automatically:
robosched sweep --config examples/configs/roboscope_libero_4gpu.json \
  --checkpoints /path/to/ckpt_a /path/to/ckpt_b --output-root runs/sweep
```

### Analysis, Gantt Charts & Offline Replay

```bash
robosched analyze runs/baseline runs/libero_goal_500ep --baseline runs/baseline
robosched gantt runs/libero_goal_500ep
robosched replay --records runs/baseline/records.json --episodes-per-task 50
```

---

## Multi-Site Cross-Cluster Deployment (No Shared Filesystem)

To combine GPUs across separate firewalled clusters with different local paths (e.g., A100 nodes on Site A + RTX 4090 nodes on Site B), start a standalone Coordinator on Site A, forward port `19457` over loopback SSH (`ssh -N -L` / `ssh -N -R`), and launch `robosched agent` on each site using its own local paths. All rendering and inference stay local; only ~200-byte JSON RPCs traverse the tunnel.

```bash
# Site A: Coordinator
robosched coordinator \
  --host 127.0.0.1 --port 19457 --expected-nodes 4 --auth-token "$TOKEN" \
  --policy cost_aware_rebalance --pilot-mode streaming --start-mode async --speculative-tail \
  --backend roboscope --benchmark libero --suite libero_goal --episodes 20 \
  --runtime /siteA/runtimes/libero --output-dir /siteA/runs/cross_site

# Each GPU on Site A or Site B (reaching Coordinator at 127.0.0.1:19457 via SSH tunnel):
robosched agent \
  --node-id siteB_gpu0 --coordinator-url http://127.0.0.1:19457 --auth-token "$TOKEN" \
  --backend roboscope --gpu-device 0 --concurrency 8 --replicas 1 --eval-mode fast \
  --benchmark libero --suite libero_goal --episodes 20 \
  --runtime /siteB/runtimes/libero --checkpoint /siteB/ckpt \
  --policy-cmd "/siteB/venv/bin/python /siteB/policy.py" \
  --local-scratch /siteB/scratch/siteB_gpu0
```

---

## Verified Real-Cluster Benchmarks (GR00T-N1.7 on LIBERO)

| Cluster & Workload | Baseline | RoboSched v0.4.0 | Speedup | Tail Idle | Integrity |
| --- | --- | --- | ---: | ---: | :---: |
| **4× RTX 4090**, `libero_10` 60 ep (`K=4/2/2/1`, same concurrency) | `modulo`: 251.4 s (65.2 steps/s) | Cold streaming + `/dev/shm`: **138.0 s** (123.7 steps/s) | **1.82×** | 36.0% → **1.0%** | 60/60 |
| **4× RTX 4090**, `libero_10` 100 ep (`g=1`/GPU, ~6.4 GiB VRAM) | `modulo` throughput: 65.2 steps/s | `rebal + act_batch` (`K=8×4`): **107.4 s** (**248.6 steps/s**, SR 94.0%) | **3.81×** (steps/s) | **6.7%** | 100/100 |
| **4× RTX 4090**, real mid-run slowdown (`node0 K=4→1` at `t=35s`) | `cost_aware_static`: 390.2 s | `cost_aware_rebalance`: **187.9 s** | **2.08×** | 51.5% → **2.0%** | 60/60 |
| **4× Shared A100-80G** (live 4.1× contention), `libero_goal` 100 ep | `modulo strict`: 345.4 s | `rebal + act_batch + --speculative-tail`: **82.9 s** (140.6 steps/s) | **4.17×** | 39.4% → **14.7%** | 100/100 |
| **4× Shared A100-80G**, **Full 500-ep `libero_goal`** (`5.87 GiB`/GPU) | Serial 1× A100: **58.9 min** (3,535.8 s) | `rebal + act_batch + warm`: **4.77 min** (286.4 s wall, 215.3 steps/s, SR 94.2%) | **12.35×** | **3.6%** | 500/500 |
| **Cross-Site: 2× A100-80G + 2× RTX 4090** (dual SSH tunnel, no shared disk), 200 ep | — | **86.9 s** makespan (**265.8 steps/s** = 92.8% combined peak, RPC 0.25 ms) | — | **5.7%** | 200/200 |

Fault tolerance verified on live GPUs: real `SIGKILL` of a worker node recovered in 13.5 s with 20/20 verified episodes; `SIGTERM` mid-run followed by `--resume` skipped completed episodes cleanly with zero duplicates.

---

## Scope & Non-Goals

- **Use RoboSched when** you run multi-episode simulation evaluations across multiple GPUs, shared lab servers with background contention, mixed GPU generations, or multiple checkpoints (`sweep`), and want predictable turnaround without rewriting your simulator.
- **RoboSched does not replace** GPU-vectorized physics engines (e.g., Isaac Lab, ManiSkill3) or distributed RL training frameworks (e.g., RLinf / FSDP / PPO trainers)—it focuses specifically on the distributed evaluation scheduling and execution layer and complements them.

---

## Running Tests & License

```bash
PYTHONPATH=src:examples python3 -m unittest discover -s tests -v
```

Licensed under the [Apache License 2.0](LICENSE).
