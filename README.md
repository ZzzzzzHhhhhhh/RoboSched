# RoboSched

**RoboSched** runs closed-loop robot evaluations. Independent simulator workers send observations to a shared policy and immediately start the next episode when a slot opens. It can keep a checkpoint loaded across suites, reuse compatible environments, and compare the observations, actions and states of each episode against a reference. The Python control plane uses the standard library. Each simulator and policy has its own dependencies.

[中文项目介绍与实验图表](course_report/README.md) · [五分钟讲稿](course_report/汇报提纲.md) · [实验设置与数据](course_report/protocol.md)

## Can we finish 2,000 episodes faster and preserve each result?

In an early test, FIFO and RoboSched both succeeded on 187 of 200 episodes. **They disagreed on 22 individual outcomes.** Eleven gains offset eleven losses. That observation motivated checking each rollout before comparing execution times.

In the four-suite LIBERO experiment below, every configuration ran the same 2,000 episodes with a GR00T N1.7 checkpoint and 24 simulator workers. On each host, all six pairings matched on the recorded inputs, actions, states, lengths and outcomes. The final two timing columns use the same optimized executor and differ only in episode assignment.

| Single GPU | Fresh environment | Basic reuse | Optimized FIFO | RoboSched | Speedup vs. fresh | Time saved vs. optimized FIFO |
|---|---:|---:|---:|---:|---:|---:|
| A100, 8 logical CPUs | 72.29 min | 49.42 min | 38.68 min | **31.33 min** | 2.31× | 19.0% |
| RTX 4090, 24 logical CPUs | 43.77 min | 37.98 min | 31.61 min | **29.00 min** | 1.51× | 8.2% |

Each timing is one full process run, including model loading, simulation, auditing and shutdown. Compare within a host. The software stacks and CPU budgets differed. The [configuration search](course_report/data/field_choices.csv) cost an additional 82.87 and 81.71 minutes respectively. These timings describe a run after calibration.

**Verify the published records offline** using the Python standard library. The [demo](course_report/demo.py) checks episode coverage, compares saved digests and recomputes the timing ratios from the [included data](course_report/data/). No model or GPU is required.

```bash
python3 -B course_report/demo.py
```

## Run your own evaluation

**Start with [one local checkpoint on all four LIBERO suites](docs/libero_evaluation.md).** The example runs GR00T with Linux OSMesa. Start with one initial state for each of the 40 tasks. The default verification runs an independent fresh environment per episode and charges the extra work separately. A full run covers 2,000 initial states. For other models or workloads see [the worker API](#1-persistent-worker-api) and [batched experiments](examples/libero_sipb/README.md).

- **Works across simulators and benchmarks.** See [Multi-Benchmark Integration Guide](docs/multi_benchmark.md) for plug-and-play patterns covering custom `--backend persistent-cmd` simulators, [SAPIEN 3 / RoboTwin 2.0](examples/robotwin_sapien_worker.py), [LIBERO / robosuite](examples/libero_sipb/README.md), [Gymnasium MuJoCo control](docs/mujoco_control.md), GPU-vectorized environments (`--backend vecenv`), OpenPI WebSocket, and RoboScope Kit.
- **Full evaluation is the default.** Use `--budget-mode exact` to run the complete manifest. Compare throughput at fixed policy settings and verify the recorded fields with `robosched audit-pairs --require-trajectory`. This requires full paired coverage, the same nonempty protocol ID and per-episode digests. [Fixed-table screening](docs/finite_screening.md) is an optional, separate objective.
- **Locate the bottleneck.** Add [`--profile`](docs/profiling.md) to a run or sweep for per-process timings, RPC counts, CPU time and peak resident memory.

![RoboSched Mechanism Contrast and Architecture Teaser](docs/figures/fig0_method_teaser.png)

---

## What limits throughput?

**More simulator workers only help until the limiting resource fills.** After a policy call, each simulator must execute its actions before producing a new observation. Additional workers can fill this gap. They also consume memory, compete for CPU time and may need new environments. A long rollout left alone at the end can keep a GPU busy on mostly padding. FIFO is a useful control and can be competitive. See the [closed-loop guide](docs/closed_loop.md), [opening a second environment](docs/openings.md), [joint allocation across tasks](docs/family_setup.md), [ordering policy requests](docs/calendar.md) and [choosing replicas](docs/replica_frontier.md) for the conditions behind these decisions.

1. **Unequal horizons.** A timeout can take several times as long as a success. The conditional remaining work $\mathbb{E}[T-s\mid T>s]$ can rise as the episode passes the typical success window. The scheduler can use step progress and completed rollouts to estimate this work.
2. **Statistical Selection Bias Under Naive Speculative Execution**: Because successful trajectories are much shorter than failing timeouts, racing an independent speculative backup copy and committing the first finisher systematically inflates reported success rates on stochastic policies. In a 4,000-trial calibrated simulation, naive first-to-finish racing inflates reported SR from 54.43% to 79.80%, and on 100 real 3.64B $\pi_{0.5}$ stochastic rollouts it inflates reported SR from 43.0% to 50.0%.
3. **Partial batches and idle slots.** Independent tasks can share the same fixed-width policy call when the adapter supports them. Resetting a finished slot early or pooling multiple suites can reduce the time spent waiting for stragglers. The benefit depends on the workload.
4. **Shared Multi-Tenant GPUs and Serial Multi-Checkpoint Cold Restarts**: On shared clusters, co-resident training jobs fluctuate free VRAM and SM availability mid-run and can crash static high-concurrency evaluators with CUDA OOM. Meanwhile, evaluating 4 to 20 checkpoints sequentially tears down and cold-starts simulator pools and repeats tail idle bubbles at every checkpoint boundary.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Control["Coordinator (HTTP/1.1 Keep-Alive + Async WAL + Live Web UI)"]
        EST["Bimodal Survival ERT & Batch Curve<br/>E[T-s | T>s] + R_m(k)"]
        SCH["Partitioned Continuous Scheduler<br/>Risk-LPT + Burst Rebalance + Tail Steal"]
        STAT["Conditional Replication & SAVI v2<br/>Seed-Coupled Cancel / Stratified Betting"]
    end

    subgraph Nodes["Heterogeneous / Shared / Cross-Site GPU NodeAgents"]
        TEL["Proportional NVML Controller<br/>Dynamic K_m(t) vs Free VRAM"]
        SIM["Warm Simulator Workers / Auto-Refill VecEnv<br/>Live (step / max_steps) Heartbeats"]
        SRV["Shared-Memory Micro-Batch Policy Server<br/>OpenPI-WS / RoboScope / Persistent-CMD"]
    end

    SCH -->|"Work + Hot Ckpt Switch + Active Cancel"| SIM
    SIM -->|"Step Progress + Terminal Outcome"| EST
    TEL -->|"Free VRAM / SM Util"| EST
    EST --> SCH
    STAT --> SCH
    SIM <-->|"Local POSIX SHM Frames + UDS"| SRV
```

### Core capabilities

- **Micro-batching.** The [SIPB guide](docs/sipb_and_soft_reset.md) explains fixed shapes, per-query seeds and optional length buckets. A Unix socket carries descriptors. The service copies the shared frames into owned buffers before the worker can reuse them. A fixed shape still requires a paired test on the target model, software and hardware.
- **Recorded trajectory checks.** The worker chooses which inputs, actions and states to feed into `TrajectoryDigest`. Check this scope before interpreting equality. For LIBERO the [independent replay](docs/stock_replay.md) can also check recorded actions against the unmodified simulator.
- **Cross-Simulator Warm Reuse and Chunk-Boundary Rendering**: Supports Clean-Snapshot `MjModel` soft-resets + phase-preserving `_CameraGate` for robosuite/LIBERO, warm asset/shader cache reuse (`close_env(clear_cache=False)`) + chunk-boundary Vulkan rendering for SAPIEN 3 / RoboTwin 2.0, and selective-reset `AutoRefillVecEnvRunner` (`--backend vecenv`) for ManiSkill3 / Isaac Lab.
- **Checkpoint-Partitioned Continuous Screening & Fail-Closed Barriers**: Keep simulator workers warm across hot adapter or action-head swaps while choosing between full evaluation (`exact`), finite-table paired screening (`finite-paired`, `finite-logical`, `--selection-only`, see [docs/finite_screening.md](docs/finite_screening.md)), or population anytime-valid screening (`adaptive-savi`).
- **Censored-Bimodal Survival ERT, Elastic Shared-GPU Control, and Multi-Node Slurm**: Live intra-episode step progress feeds $\mathbb{E}[T - s \mid T > s]$ and $R_m(k)$ scheduling; `--elastic-gpu` adapts per-GPU concurrency under co-tenant VRAM pressure; `robosched slurm` generates multi-node `sbatch` jobs; and `GET /` serves a zero-dependency live dashboard.

---

## Installation

Core `robosched` requires only Python 3.10+ and zero third-party packages:

```bash
pip install -e .
# Optional YAML config or OpenPI/vla-eval WebSocket client support:
pip install -e ".[yaml]"
pip install -e ".[openpi]"
```

Run a 3-second preflight check on local GPUs, VRAM headroom, scratch disk latency, and optional SSH hosts:

```bash
robosched doctor --max-gpus 4
```

---

## Quickstart

### 1. Persistent worker API

Keep your model and simulator loaded once per GPU worker across all episodes and checkpoints with automatic stdout-to-stderr isolation, progress streaming, and active speculative cancellation (`examples/persistent_cmd_worker_demo.py`):

```python
from robosched import EpisodeContext, run_worker_loop

def eval_episode(ctx: EpisodeContext) -> dict:
    # Load model/simulator once outside or switch when load_ckpt_fn runs
    digest = ctx.trajectory_digest()
    for step in range(ctx.max_steps or 300):
        if ctx.is_cancelled():
            return {"cancelled": True, "steps": max(1, step), "success": False}
        digest.record_input(obs_rgb, proprio)
        digest.record_action(action)
        digest.record_state(next_state, done)
        if step % 25 == 0:
            ctx.report_progress(step, ctx.max_steps)
    return {"success": True, "steps": 140, "metadata": digest.to_metadata()}

run_worker_loop(eval_episode)
```

Run all episodes of a continuous multi-checkpoint sweep with warm workers.

```bash
robosched sweep --continuous --backend persistent-cmd \
  --tasks pick_cube,open_drawer,stack_blocks --episodes 20 \
  --checkpoints ckpt_early ckpt_mid ckpt_best \
  --cmd "python3 examples/persistent_cmd_worker_demo.py" \
  --node gpu0:0:4:1 --node gpu1:1:2:1 \
  --start-mode async --speculative-mode off \
  --budget-mode exact \
  --output-root runs/continuous_demo
```

Optional checkpoint selection requires explicit flags. See [fixed-table screening](docs/finite_screening.md) for the `--policy failure_first --budget-mode finite-logical` branch. Keep these modes off for full evaluation and speed comparisons.

For quick one-shot scripts without a persistent loop, `--backend cmd` remains supported (`robosched run --config examples/configs/cmd_demo.json`).

### 2. Shared-memory micro-batching

Expose any batched PyTorch or JAX VLA inference function over local Unix socket and POSIX shared memory so concurrent simulator workers coalesce into GPU batches automatically (`examples/microbatch_shm_demo.py`):

```python
from robosched.serving import serve_policy, MicroBatchPolicyClient

# Policy process (1 GPU replica, optional Length-Exact SIPB via bucket_key_fn):
server = serve_policy(
    my_act_batch_fn,
    socket_path="/tmp/vla.sock",
    max_batch_size=12,
    reload_fn=my_reload_fn,
    bucket_key_fn=lambda obs: token_length(obs["instruction"]),
    initial_checkpoint="/path/to/init_ckpt",
)

# Simulator worker process (RGB frames via POSIX shared memory):
with MicroBatchPolicyClient("/tmp/vla.sock") as client:
    resp = client.act({"instruction": "pick up mug"}, frames={"images.primary": rgb_uint8})
    action = resp["action"]
```

### 3. Auto-Refill GPU-Vectorized Environments (`--backend vecenv`)

Eliminate lockstep max-horizon padding waste in ManiSkill3, Isaac Lab, or SpatialRT by selectively resetting only finished environment slots (`examples/vecenv_autorefill_demo.py`):

```bash
PYTHONPATH=src python3 examples/vecenv_autorefill_demo.py
# Bimodal 256-episode benchmark (E=32 slots):
#   Naive Lockstep Batching slot utilization:  50.7%
#   RoboSched Auto-Refill slot utilization:    86.3% (1.70x the slot utilization)
```

### 4. Multi-Benchmark Adapters: SAPIEN 3 / RoboTwin 2.0, LIBERO, Gymnasium MuJoCo, OpenPI, and RoboScope Kit

See the [Multi-Benchmark Integration Guide](docs/multi_benchmark.md) for plug-and-play patterns across simulators:

- **SAPIEN 3 / RoboTwin 2.0 (`--backend persistent-cmd`)**: See [examples/robotwin_sapien_worker.py](examples/robotwin_sapien_worker.py) for warm asset/shader cache reuse (`close_env(clear_cache=False)`) and chunk-boundary Vulkan observation gating with `MicroBatchPolicyClient` and `TrajectoryDigest`.
- **Gymnasium MuJoCo Control (`--backend persistent-cmd`)**: See [docs/mujoco_control.md](docs/mujoco_control.md) and [examples/mujoco_control.py](examples/mujoco_control.py) for complete CPU SAC evaluations with trajectory hashing and vector slot tuning.
- **LIBERO / robosuite (`--backend persistent-cmd` or `--backend roboscope`)**: See [examples/libero_sipb/README.md](examples/libero_sipb/README.md), [docs/worker_affinity.md](docs/worker_affinity.md), and [docs/libero_pipeline.md](docs/libero_pipeline.md) for Clean-Snapshot soft-reset, post-reset camera gating, and adaptive collection windows.
- **OpenPI / `vla-eval` (`--backend openpi`)**: See [examples/openpi_policy_example.py](examples/openpi_policy_example.py) for `OpenPIEpisodeBackend` and `OpenPIWebSocketClient` ($\pi_0 / \pi_{0.5}$, OpenVLA-OFT, GR00T).
- **RoboScope Kit (`--backend roboscope`)**: Wraps `MINT-SJTU/RoboScope-Kit` benchmarks (LIBERO, RoboTwin, CALVIN, RoboCasa, MetaWorld) with warm-worker checkpoint switching and bundled batched policy templates for GR00T-N1.7 ([examples/groot_libero_batched_policy.py](examples/groot_libero_batched_policy.py)) and 3.64B $\pi_{0.5}$ ([examples/pi05_libero_batched_policy.py](examples/pi05_libero_batched_policy.py)):

```bash
robosched run --backend roboscope \
  --benchmark libero --suite libero_goal --episodes 50 \
  --runtime /path/to/runtimes/libero --checkpoint /path/to/ckpt \
  --policy-cmd "/path/to/policy-venv/bin/python examples/groot_libero_batched_policy.py" \
  --eval-mode fast --start-mode async --speculative-mode seed_coupled \
  --elastic-gpu --stage-checkpoint-shm \
  --node gpu0:0:8:1 --node gpu1:1:8:1 --node gpu2:2:8:1 --node gpu3:3:8:1 \
  --local-scratch /tmp/robosched_scratch --output-dir runs/libero_goal_500ep
```

### 5. Multi-Node Slurm Script Generation (`robosched slurm`) and Live Dashboard

Generate a ready-to-submit multi-node Slurm `sbatch` script with Coordinator startup, readiness polling, and `srun` per-GPU NodeAgents:

```bash
robosched slurm --nodes 2 --gpus-per-node 8 --partition gpu \
  --backend persistent-cmd --tasks pick,place,open --episodes 50 \
  --cmd "python3 my_worker.py" --budget-mode exact --speculative-mode off \
  --checkpoints ckpt1.pt ckpt2.pt ckpt3.pt ckpt4.pt \
  --output-dir runs/slurm_eval --out eval.sbatch
```

While any distributed job is running, open `http://<coordinator-host>:<port>/?token=<token>` in a browser to inspect live throughput, per-GPU progress, active concurrency $K_m(t)$, and SAVI confidence sequences with zero external frontend dependencies.

### 6. Visual HTML/SVG Reports, LaTeX Tables, and 4 to 256 GPU Replay

```bash
# Terminal summary, standalone HTML/SVG report, and LaTeX booktabs table:
robosched analyze runs/baseline runs/robosched --baseline runs/baseline
robosched report runs/baseline runs/robosched --baseline runs/baseline --out report.html
robosched latex runs/baseline runs/robosched --baseline runs/baseline

# Calibrated discrete-event suite (9 policies + Oracle + bias audit + SAVI v2 sweep + 4-256 GPU scaling):
robosched replay --episodes-per-task 50 --bias-audit --sweep-sim --scale-gpus 4,16,64,128,256
```

---

## Multi-Site Cross-Cluster Deployment (No Shared Filesystem)

RoboSched combines GPUs across independent firewalled clusters with different local paths using loopback SSH port forwarding. Visual rendering and VLA inference remain local to each GPU, while only ~200-byte HTTP/1.1 Keep-Alive JSON RPCs traverse the tunnel:

```bash
# Site A: Coordinator
robosched coordinator \
  --host 127.0.0.1 --port 19457 --expected-nodes 4 --auth-token "$TOKEN" \
  --policy cost_aware_rebalance --pilot-mode streaming --start-mode async \
  --speculative-mode seed_coupled --backend roboscope \
  --benchmark libero --suite libero_goal --episodes 20 \
  --runtime /siteA/runtimes/libero --output-dir /siteA/runs/cross_site

# Each GPU on Site A or Site B (reaching Coordinator via SSH tunnel):
robosched agent \
  --node-id siteB_gpu0 --coordinator-url http://127.0.0.1:19457 --auth-token "$TOKEN" \
  --backend roboscope --gpu-device 0 --concurrency 8 --replicas 1 --eval-mode fast \
  --elastic-gpu --benchmark libero --suite libero_goal --episodes 20 \
  --runtime /siteB/runtimes/libero --checkpoint /siteB/ckpt \
  --policy-cmd "/siteB/venv/bin/python /siteB/policy.py" \
  --local-scratch /siteB/scratch/siteB_gpu0
```

---

## Full four-suite LIBERO comparisons

The earlier A100 runs used a different checkpoint and CPU allocation from the [paired study above](course_report/README.md).

In two single-GPU tests, each run evaluated the same 40 tasks and 50 initial states per task. Each pair used 24 workers, 24 logical CPUs, OSMesa, eight slots per call, one checkpoint and an eight-step action horizon. Both arms used adaptive collection and chunk-boundary rendering. At the recorded protocol, all 2,000 pairs in each comparison matched on observations, service requests and full replies, executed actions, per-step simulator states, reward, termination, length and success.

| Test | Reference | Candidate | Time in seconds | Ratio |
| --- | --- | --- | ---: | ---: |
| RTX 4090, GR00T four-suite checkpoint | Fresh, split | Optimized, split | 2,380.16 → 1,924.18 | 1.24× |
| A100, GR00T local action head | Fresh, split | Optimized, split | 2,160.61 → 1,787.26 | 1.21× |
| RTX 4090, GR00T four-suite checkpoint | Optimized, split | Optimized, capacity | 2,148.79 → 1,969.42 | 1.09× |
| A100, GR00T local action head | Optimized, split | Optimized, capacity | 1,983.66 → 1,950.11 | 1.02× |

The first two rows time one new process per arm through shutdown (seed 138877). The last two sum ten 200-episode blocks with a resident model and a different seed (90839). The scheduler alone was faster in 10/10 and 7/10 blocks respectively. Do not multiply these ratios. Filesystem cache and other users' GPU load were uncontrolled. The two hosts used different weights. The A100 head succeeded on 453/2,000 cold-run episodes and the RTX checkpoint on 1,934/2,000, so their workloads differ substantially. These are internal comparisons. See [the execution profiles](examples/libero_sipb/README.md) for the controls and [the timing breakdown](docs/closed_loop.md) for interpretation.

## Historical release measurements

Older tables preserve the original timing context. A completed manifest establishes coverage. Matched success totals can hide different trajectories. Throughput across different episode counts, a checkpoint-selection sweep and a full same-work speedup answer different questions. The present full-pair check rejects missing protocol identifiers or incomplete coverage.

### v1.2.0 A100-SXM4-80GB

| Workload | Previously reported measurement | What was checked |
| --- | --- | --- |
| GR00T-N1.7 Goal, four checkpoints, 800 planned | 2,049.3 s standard B=1, 536.1 s simulator optimizations B=1, 298.1 s full SIPB, 214.5 s paired screening | 800 pairs for the simulator change. Screening compared 626 common episodes. |
| GR00T-N1.7 schedule sensitivity, 40 episodes | Dynamic batching changed all 40 trajectories, including 3 outcome changes. Fixed width 8 with exact-length buckets took 53.3 s at K=20. | The fixed-protocol comparison reported 40 matches. |
| π0.5, one GPU, 40 episodes | 558.1 s B=1, 253.0 s with two MPS replicas B=1, 147.3 s with one replica B=12 | The simulator comparison covered 40 episodes. These checks do not establish cross-width equality. |
| π0.5, one to four GPUs | 63.0 steps/s on 200 episodes to 227.7 steps/s on 500 episodes, 3.61× throughput | 200 common episodes across device counts. |
| π0.5, four checkpoints | 639.0 s for all 400 episodes, 422.6 s with paired screening | 356 common episodes. Same selected checkpoint in this run. |
| RoboTwin 2.0, π0.5, 24 episodes | 731.8 s cold, 226.6 s warm with chunk cameras, 221.0 s with batching. The total rates are 1.97, 6.35 and 6.52 episodes/min. | The old state digest covered step count and termination only. The current worker also records PhysX and scene poses. |

### v1.1.0 multi-cluster measurements

The following historical results use the original coverage checks. [Measurement summaries](benchmarks/results_summary.json) and [plotting code](benchmarks/generate_figures.py) describe those experiments. The first table holds concurrency fixed. The second changes resources, batching or the number of completed episodes.

### A. Multi-Model, Multi-Simulator, and Controlled Same-Microbatch Evaluation

![Multi-Model and Multi-Simulator Real-Cluster Evaluation](docs/figures/fig1_multi_model_multi_sim.png)

#### Table 1: Controlled Same-GPU and Same-Concurrency Scheduling Comparison

| Model & Simulator | Cluster & Setup | Baseline (`modulo` / `central_fifo`) | RoboSched | Speedup | Tail Idle | Switches | Verified |
| --- | --- | --- | --- | ---: | ---: | ---: | :---: |
| **GR00T-N1.7** + LIBERO (`libero_10`, 60 ep) | 4× RTX 4090 (`K=4/2/2/1`, `strict`) | `modulo`: 251.4 s | **138.0 s** (cold + `/dev/shm`) | **1.82×** | 36.0% → **1.0%** | 50 → **31** | 60/60 |
| **GR00T-N1.7** + LIBERO (mid-run drift) | 4× RTX 4090 (`node0 K=4→1` at 35 s) | `cost_aware_static`: 390.2 s | **187.9 s** (`rebalance`) | **2.08×** | 51.5% → **2.0%** | - | 60/60 |
| **GR00T-N1.7** + LIBERO (`libero_goal`, 200 ep) | 4× A100 (`K=8/8/2/1` + drift, **same `act_batch`**) | `modulo`: 490.6 s / `fifo`: **187.9 s** | **189.4 s** (`rebalance`) | **2.59×** vs `mod` (`0.99×` vs `fifo`) | 40.9% / 3.9% → **1.3%** | 161 → **102** (-37%) | 200/200 |
| **GR00T-N1.7** + LIBERO (`libero_10`, 150 ep) | 4× RTX 4090 (`K=8/8/2/1` + drift, **same `act_batch`**) | `modulo`: 643.7 s / `fifo`: **294.5 s** | **297.4 s** (`rebalance`) | **2.16×** vs `mod` (`0.99×` vs `fifo`) | 34.8% / 1.8% → 2.8% | 121 / 112 → **81** (-28%) | 150/150 |
| **3.64B $\pi_{0.5}$** + LIBERO (`libero_goal`, 60 ep) | 4× A100-80G (`K=4×4`, `strict`) | `modulo`: 216.7 s / `fifo`: 202.6 s | **185.0 s** (`strict`) | **1.17×** (`1.10×` vs `fifo`) | - | 41 / 36 → **16** | 60/60 |
| **OpenWAM + RoboCasa365** (`persistent-cmd`, 24 ep) | 3× Idle A100 (6 tasks, `gcd(6,3)=3`, zero RoboScope) | `modulo`: 415.1 s / `fifo`: 328.9 s | **274.0 s** | **1.52×** (`1.20×` vs `fifo`) | 22.8% / 5.5% → **0.5%** | 21 → **11** (-48%) | 24/24 |
| **OpenWAM + RoboCasa365** (`persistent-cmd`, 90 ep) | 3× Idle A100 (10 tasks, `gcd(10,3)=1`, zero RoboScope) | `modulo`: 1,492.1 s / `fifo`: 1,428.4 s | **1,396.1 s** | **1.07×** (`1.02×` vs `fifo`) | 4.5% / 3.7% → **1.4%** | 87 → **34** (-61%) | 90/90 |
| **GR00T-N1.7** + LIBERO (shared VRAM hog, 160 ep) | 4× A100 (`--elastic-gpu`, co-tenant drops VRAM to 2.5 GiB) | `modulo`: 178.4 s wall / `fifo`: 147.8 s wall | **145.7 s wall** (115.8 s mksp) | Fastest wall, **0 OOM** | 22.6% / 8.2% → **3.1%** | 109 / 118 → **106** | 160/160 |

#### Table 2: Combined End-to-End Turnaround Reduction (Scheduling + `act_batch` + Multi-GPU / SAVI)

| Model & Benchmark | Cluster & Protocol | Reference Baseline | RoboSched Result | End-to-End Speedup | Tail Idle | Integrity |
| --- | --- | --- | --- | ---: | ---: | :---: |
| **3.64B $\pi_{0.5}$** + LIBERO-Goal (**500 ep**) | 8× A100-80G (`K=8×8=64`, `7.02 GiB`/GPU) | Official serial: 227.4 min | **6.38 min mksp / 7.68 min wall** (209.3 st/s) | **29.62×** | **3.9%** | 500/500 |
| **GR00T-N1.7** + LIBERO-Goal (**500 ep**, `native` / `smooth`) | 8× A100-80G (`K=8×8=64`, 2-ckpt sweep) | Serial: 58.9 / 64.9 min | **3.18 min** (93.0% SR) / **4.31 min** (80.8% SR, 407.6 st/s) | **18.52× / 15.05×** | **5.3% / 2.3%** | 1,000/1,000 |
| **GR00T-N1.7** + Cross-Host LIBERO-Goal (**500 ep**) | 4× Site A + 4× Site B A100 (dual SSH tunnel) | Official serial: 58.9 min | **3.02 min mksp / 3.37 min wall** (324.6 st/s, 0.44 ms RPC) | **17.47×** | **1.04%** | 500/500 |
| **GR00T-N1.7** + **Full LIBERO 4 Suites (2,000 ep)** | 5× RTX 4090-48G (`K=8×5=40`) | 4× 500-ep suites | **17.58 min mksp / 19.28 min wall** (96.3% avg SR) | - | **1.3% mean** | 2,000/2,000 |
| **3.64B $\pi_{0.5}$** 4-Ckpt Continuous Sweep (**800 ep**) | 8× A100-80G (warm MuJoCo workers) | Continuous Exact: 16.54 min (24 sw) | **10.79 min mksp / 12.07 min wall** (6 sw, 138 ep pruned) | **1.53×** vs Exact | **5.1%** | 662/662 (+138) |

**Regime Boundary Finding**: Table 1 establishes a clear empirical boundary between dynamic queues (`central_fifo`) and RoboSched. When scene-reset overhead is negligible ($\tau_{\text{sw}} \approx 0.25\text{ s}$ on LIBERO) and all workers run identical `act_batch` micro-batching without VRAM contention or multi-checkpoint sweeps, `central_fifo` already removes static `modulo` skew (`2.19×` to `2.61×`) and matches RoboSched's raw makespan within 1% while RoboSched reduces task switches by 28% to 37%. The experiments below separately study costly resets, memory pressure, checkpoint switching and replication. Each comparison uses its stated baseline.

- **Fault tolerance verified on live GPUs**: Real `SIGKILL` of a worker node recovered in 13.5 s with 20/20 verified episodes, and mid-run `SIGTERM` followed by `--resume` skipped completed WAL entries cleanly with zero duplicates.

### B. Strong Scaling (`1 → 8× A100` Real Hardware and `4 → 256 GPU` Calibrated Replay)

![Strong Scaling Across Real A100 Hardware and Calibrated 256-GPU Heterogeneous Clusters](docs/figures/fig2_scaling_real_and_256gpu.png)

- **Real Hardware Strong Scaling (`GR00T-N1.7`, `libero_goal`, `K=8/GPU`, `fast act_batch`)**: Scaling from 1 to 2 to 4 to 8 A100 GPUs moves throughput from 63.3 steps/s (`366.2 s`) to 120.4 steps/s (`196.5 s`, 93.2% efficiency) to 212.2 steps/s (`114.2 s`, 80.1% efficiency) to 270.2 steps/s on short 200-ep runs (3.1 ep/slot) and **349.0 to 407.6 steps/s** on full 500-ep evaluations (6.44× single-GPU throughput, 80.5% scaling efficiency on shared A100s, `tail_idle` 2.3% to 5.3%).
- **Large-Scale Heterogeneous Replay (`examples/benchmarks/run_iccv_benchmark_suite.py`, 4 to 256 mixed 3-tier GPUs with mid-run contention, up to 10,240 episodes)**: At 256 GPUs (10,240 episodes), RoboSched finishes in **186.9 s** versus `modulo` 1,712.1 s (**9.16×**), `heft` 919.4 s (**4.92×**), and `central_fifo` 266.5 s (**1.43×**).

### C. Controlled 3-Repeat Ablation (`mean ± std`), Contended-GPU Stack, and Bias Audit

![Ablation Study, Contended-GPU Stack Gains, and Replication Audit](docs/figures/fig3_ablation_and_bias_audit.png)

| Configuration (4× A100, `K=4/2/2/1`, 60 ep × 3 repeats = 900 real ep) | Makespan (`mean ± std`) | Paired Speedup | Tail Idle (%) | Imbalance | Switches (`sw`) | Steps/s | SR (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `modulo (strict)` | 122.54 ± 12.73 s | 1.00× | 38.3 ± 3.7% | 1.626 ± 0.101× | 48.0 ± 0.0 | 59.9 ± 5.0 | 91.7 ± 3.3% |
| `cost_aware_static (strict)` | 96.81 ± 23.08 s | 1.29 ± 0.16× | 14.8 ± 5.7% | 1.178 ± 0.082× | 33.0 ± 2.6 | 81.5 ± 17.9 | 89.4 ± 1.0% |
| `central_fifo (strict)` | 76.67 ± 6.45 s | 1.60 ± 0.07× | 7.4 ± 1.1% | 1.080 ± 0.013× | 46.3 ± 0.6 | 95.2 ± 8.5 | 91.7 ± 0.0% |
| **`RoboSched strict`** (`rebal + async + spec`) | **76.25 ± 12.45 s** | **1.62 ± 0.09×** | **1.5 ± 0.3%** | **1.015 ± 0.004×** | **27.0 ± 3.6** | **98.0 ± 15.5** | **91.7 ± 1.7%** |
| **`RoboSched fast`** (`+act_batch`, `K=8/4/4/2`) | **55.00 ± 11.75 s** | **2.27 ± 0.28×** | **7.6 ± 5.1%** | **1.084 ± 0.061×** | **17.0 ± 1.0** | **140.2 ± 26.2** | **90.0 ± 4.4%** |

- **Contended Shared A100 Stack (4× A100 with live 4.1× contention, 100 ep)**: `modulo strict` 345.4 s → `RoboSched strict` **162.8 s** (`2.12×`) → `+act_batch (K=8×4)` **124.7 s** (`2.77×`) → `+speculative-tail (seed_coupled)` **82.9 s** (**4.17×**, 9 speculative wins, SR 93.0%).
- **Speculative Selection-Bias Audit (Calibrated + Real 3.64B $\pi_{0.5}$)**:
  - Across 4,000 calibrated stochastic bimodal trials (true SR 54.43%), naive LATE first-to-finish racing inflates reported SR from 54.43% to **79.80%**. Identical simulated copies preserve 54.43% by construction. The replay also reports sensitivity to imperfect copies.
  - Across 100 real 3.64B $\pi_{0.5}$ stochastic rollouts (`smooth_3p0x`, true mean SR 43.0% across two independent draws of 46.0% and 40.0%), 14/100 episodes disagree between copies and all 14/14 successes finish earlier than the 300-step timeouts (230.2 vs 300.0 mean steps), inflating naive first-to-finish SR from **43.0% to 50.0%**. In the cross-GPU matched-seed test, 94/100 pairs agree on the outcome and 59/100 match exactly on steps. First-to-finish success rose from 42% to 45% relative to the average of the copies. Recheck each device and batching configuration.

### D. Native `act_batch` Scaling, Shared-Memory Transport, and Multi-Checkpoint Sweeps

![Micro-Batch Throughput Pareto and Multi-Checkpoint Sweep Acceleration](docs/figures/fig4_microbatch_and_sweep.png)

- **Native Micro-Batching (`act_batch`) and Shared-Memory IPC**: Moving from `B=1` to `B=8` increases single-GPU throughput by **3.88×** on `GR00T-N1.7` (RTX 4090: 69.2 to 268.5 steps/s, VRAM 5.87 to 6.56 GiB) and **3.58×** on `3.64B Pi0.5` (A100-80G: 12.3 to 44.0 steps/s, VRAM 7.23 to 8.63 GiB). On dual-camera `256×256×3` uint8 RGB observations (~393 KB/step), `robosched.serving` (POSIX SHM + UDS) achieves **0.569 ms** p50 (**0.671 ms** p95, 1,655.5 req/s) at `B=1` versus TCP+pickle at 1.138 ms p50 (2.212 ms p95, 759.1 req/s), cutting p95 latency by **3.30×** (and by **1.73×** at `B=8`: 8.00 ms vs 13.85 ms).
- **Historical six-checkpoint simulation.** The previous 10.26× estimate used a label-filtered workload before scheduling. It omitted the cost of in-flight work after a stop. Use the current event-driven `robosched replay --sweep-sim` for simulation studies.
- **Environment slot utilization (`E=32` slots, 256 bimodal episodes)**: Naive lockstep batching **50.7%** → RoboSched `AutoRefillVecEnvRunner` **86.3%** (**1.70×** higher slot utilization).

### E. Cross-cluster balance and historical success rates

![Same-SHA256 Cross-Host Balance and Canonical SR Parity Verification](docs/figures/fig5_cross_host_and_sr_parity.png)

- **Exact Same-SHA256 Cross-Host 8× A100 (4× Site A + 4× Site B, zero shared storage, dual SSH tunnel)**: Full 500-ep `libero_goal` finished in **181.3 s makespan / 202.4 s wall** (3.37 min vs official serial 58.9 min = **17.47×**) at **324.6 steps/s**, **0.439 ms** mean RPC, and **1.04% tail idle** (`imbalance = 1.0105×`). All 8 GPUs across both servers finished within 4.2 s (`177.1 s` to `181.3 s`, SR 94.6%, 500/500 verified). Cross-architecture 2× A100 + 2× RTX 4090 (200 ep) reached 265.8 steps/s (92.8% of combined peak, 0.25 ms RPC).
- **Historical success-rate comparisons.** The original two-proportion tests did not establish equivalence. Use paired, full-table audits with a prespecified margin before making that claim. On `GR00T-N1.7 native`, official serial reaches 92.8% versus 93.0% on 8×A100 ($p = 0.90$) and 94.6% on Cross-Host 8×A100 ($p = 0.24$). On `GR00T-N1.7 smooth`, official serial reaches 76.4% versus 80.8% on 8×A100 ($p = 0.09$). On `3.64B Pi0.5`, strict `B=1` reaches 73.3% versus 73.6% on fast 8×A100 500-ep ($p = 0.96$).

### F. Wave 2 Real-Cluster Systems Validation: SAVI v2, Elastic VRAM Control, and Full LIBERO 4-Suite Scale

![Wave 2 Real-Cluster Systems Validation](docs/figures/fig6_wave2_systems_validation.png)

- **Real 8× A100 3.64B $\pi_{0.5}$ 4-Checkpoint Continuous Sweep + SAVI v2 (Panel A, 800 planned ep)**: Weak checkpoints fail more often and run **1.82×** longer per episode (`smooth_3p0x`: 43.5% SR, 269.4 mean steps vs `stall_cured`: 83.0% SR, 148.3 mean steps). Starting from `Continuous Exact` (warm MuJoCo pools, **992.2 s / 16.5 min**, 24 weight reloads, 1.58% idle), adding Checkpoint Partitioning (`SAVI v1`) cuts reloads from 24 to 10 (**887.0 s**, 1.12×), upgrading to Exact Stratified Betting (`SAVI v2`) prunes weak checkpoints cleanly to **687.2 s** (1.44×, 6 reloads, 103 ep saved), and adding Stratified Streaming Pilot (`SAVI v2 + StratPilot`) prunes `smooth_3p0x` at `t = 267.7 s` after just 66 episodes and `smooth_2p0x` at `t = 569.4 s`, finishing in **647.6 s (10.8 min, 1.53× vs Continuous Exact, 75% fewer reloads, 138 episodes saved, Top-1 `stall_cured` preserved at 82.5%)**.
- **Real Shared-GPU `--elastic-gpu` VRAM Protection (Panel B, 4× A100, 160 ep)**: Under severe co-tenant pressure (4.5 GiB free), static `K=8` `modulo` crashed with `CUDA error: out of memory`. Under realistic 9.5 GiB free + SM hog pressure, proportional `--elastic-gpu` smoothly stepped GPU 0 concurrency `K: 8 → 5 → 4 → 3 → 2 → 1` as free VRAM fell to `2.49 GiB`, migrated 58 blocks to peer GPUs, recovered `K: 1 → 2 → ... → 8` via hysteresis when VRAM returned to `16.45 GiB`, and achieved the **fastest wall time (145.7 s vs FIFO 147.8 s and modulo 178.4 s)** with **3.1% tail idle** (vs FIFO 8.2% and modulo 22.6%) and zero OOMs.
- **Full LIBERO 4-Suite Benchmark (Panel C, 5× RTX 4090-48G, 2,000 real ep)**: All four official 500-episode suites (`libero_spatial` 99.0% SR in 222.0 s, `libero_object` 98.8% SR in 229.4 s, `libero_goal` 97.8% SR in 210.1 s, `libero_10` 89.6% SR in 393.6 s) completed 2,000/2,000 verified rollouts in **17.58 min makespan (19.28 min wall)** with **1.3% mean tail idle** (0.5% to 2.4%) and **96.3% average SR**.

---

## Reproducing Benchmarks and Figures

```bash
# 1. Run full unit, statistical, IPC, and distributed E2E test suite:
PYTHONPATH=src:examples python3 -m unittest discover -s tests -v

# 2. Run calibrated 9-policy + bias audit + continuous/SAVI v2 sweep + 4-256 GPU scaling suite:
PYTHONPATH=src python3 examples/benchmarks/run_iccv_benchmark_suite.py --out-dir runs/iccv_suite

# 3. Regenerate all publication figures (300-DPI PNG + vector PDF) in docs/figures/:
uv run --no-project --with matplotlib --with numpy python3 benchmarks/generate_teaser.py
uv run --no-project --with matplotlib --with numpy python3 benchmarks/generate_figures.py
```

---

## Scope and Ecosystem Positioning

- **Complementary to Layer-1 Simulators** (MuJoCo, SAPIEN, ManiSkill3, Isaac Lab, Genesis, SpatialRT): Measure the limiting stage after any simulator change. A faster renderer may leave little wall time for the scheduler to recover.
- **Complementary to Layer-2 Harnesses** (RoboScope Kit, `vla-eval`, OpenPI): RoboSched plugs directly into their protocols while adding heterogeneous cluster scheduling, elastic shared-GPU concurrency, optional tail replication, and barrier-free multi-checkpoint sweeps.
- **Focused on Evaluation Orchestration**: RoboSched targets distributed closed-loop evaluation and checkpoint sweeps.

Licensed under the [Apache License 2.0](LICENSE).
