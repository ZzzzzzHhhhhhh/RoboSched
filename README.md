# RoboSched

**RoboSched** is a zero-dependency distributed evaluation scheduler, continuous multi-checkpoint sweep runtime, and shared-memory micro-batching toolkit for closed-loop embodied AI across shared, heterogeneous, and multi-site GPU clusters.

RoboSched coordinates compatible evaluators across GPUs and hosts. The standard library control plane supports warm pools, checkpoint switching, elastic concurrency, survival-based task scheduling and recovery from completed work.

**Full evaluation is the default.** Use `--budget-mode exact` to run the complete manifest. Compare throughput at fixed policy settings and check that changing batch composition preserves the intended rollout behavior. See [SIPB and Clean-Snapshot Soft-Reset](docs/sipb_and_soft_reset.md) for the scope of fixed-shape batching and the [LIBERO pipeline and batch diagnostics](docs/libero_pipeline.md).

**Locate the bottleneck.** Add [`--profile`](docs/profiling.md) to a run or sweep for per-process timings, RPC counts, CPU time and peak resident memory.

**Try a complete CPU evaluation.** The [MuJoCo control example](docs/mujoco_control.md) runs real SAC policies, checks trajectory hashes and tunes vector slot counts on separate seeds. The [Pi0.5 closed-loop diagnostic](docs/libero_pipeline.md#one-chunk-diagnostic-for-pi05) isolates a single batch-width change using a fixed action horizon.

**The GPU results and figures below document earlier releases.** Their timings predate the current diagnostics. Replay now integrates changing worker rates and runs the actual coordinator for continuous sweeps. Historical figures cannot establish equivalence across devices or predict current wall time.

![RoboSched Mechanism Contrast and Architecture Teaser](docs/figures/fig0_method_teaser.png)

---

## Why Embodied Evaluation Breaks Generic Schedulers

Evaluating Vision-Language-Action (VLA) models and visuomotor policies across real clusters exposes four domain-specific bottlenecks that classical batch schedulers (`modulo` sharding, centralized FIFO queues, HEFT, or naive speculative execution) fail to address.

1. **Censored-Bimodal Rollout Horizons (Mid-Episode Hazard Inversion)**: Closed-loop episodes either succeed early (often in 120 to 200 steps) or fail and run to `max_steps` (300 to 1,050 steps). Once an in-flight episode crosses the task's success window without terminating, its conditional expected remaining work $\mathbb{E}[T - s \mid T > s]$ rises toward $H_g - s$. Linear remaining-time estimators misclassify timeout-bound rollouts as almost finished and miss rebalance opportunities.
2. **Statistical Selection Bias Under Naive Speculative Execution**: Because successful trajectories are much shorter than failing timeouts, racing an independent speculative backup copy and committing the first finisher systematically inflates reported success rates on stochastic policies. In our 4,000-trial stochastic audit, naive first-to-finish racing inflates reported SR from 54.43% to 79.80%, and on 100 real 3.64B $\pi_{0.5}$ stochastic rollouts it inflates reported SR from 43.0% to 50.0%.
3. **Tail Batch Collapse ($B: K \to 1$) and Vectorized In-Batch Padding**: Modern VLM+DiT policies rely on micro-batching for 3.6× to 3.9× single-GPU throughput with minimal extra VRAM. As episodes finish in the tail, per-GPU concurrency collapses from $K=8$ to $1$ and cuts throughput sharply. In GPU-vectorized environments (ManiSkill3, Isaac Lab, SpatialRT), lockstep `all(done)` barriers leave finished slots idle while waiting on timeout stragglers.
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

### Core Capabilities (v1.1)

- **Censored-Bimodal Survival ERT and Nonlinear Batch Model $R_m(k)$**: Live intra-episode step progress piggybacked on heartbeats feeds $\mathbb{E}[T - s \mid T > s]$ and a concave batch-throughput drain model, enabling early burst rebalancing and tail straggler mitigation.
- **Optional speculative backups** use the existing survival guard and per-item policy seeds. Require verified determinism for `seed_coupled`. Same seeds can produce different outcomes under dynamic batches. Heartbeat cancellation is cooperative and backend-dependent. Zero observed pairs give no estimate of agreement.
- **Checkpoint-partitioned continuous sweeps** keep simulators warm across weight changes. The population controller `adaptive-savi` retains stratified mixture bounds and paired betting on canonical prefixes. It assumes stable conditional means and independent tasks within each round. [Fixed-table screening](docs/finite_screening.md) provides separate targets for a finite manifest.
- **Elastic control** (`--elastic-gpu`) samples GPU headroom and utilization, reduces the concurrency ceiling under pressure and restores it with hysteresis. For long exact RoboScope runs the optional `--tune-concurrency` probe compares two lease caps within the existing worker pool. See [LIBERO tuning](docs/libero_pipeline.md).
- **Five-Line Worker SDK, Slurm Generator, and Live Web Dashboard**: Wrap any Python evaluator with `robosched.worker.run_worker_loop` (automatic stray stdout isolation and cooperative cancellation), generate multi-node Slurm scripts with `robosched slurm`, and monitor live GPUs, throughput, and SAVI confidence sequences in any browser at `GET /` on the Coordinator.
- **Shared-Memory Micro-Batching (`robosched.serving`) and Auto-Refill VecEnv (`--backend vecenv`)**: Two-line POSIX shared memory + Unix domain socket batching server cuts p95 dual-camera 256×256 RGB transport latency by 3.30× versus TCP+pickle (`0.67 ms` vs `2.21 ms` at `B=1`), while `AutoRefillVecEnvRunner` selectively resets finished vectorized slots to eliminate lockstep padding.
- **Zero-Dependency Production Control Plane**: Pure Python 3.10+ standard library core (`dependencies = []`), HTTP/1.1 Keep-Alive connection pooling, asynchronous group-commit WAL (`completed.jsonl`), `--resume`, SSH reverse tunnels, interactive HTML/SVG reports (`robosched report`), and LaTeX booktabs tables (`robosched latex`).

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

## Quickstart: Six Ways to Plug In

### 1. Five-Line Persistent Worker SDK (`robosched.worker`, Any Simulator or Policy)

Keep your model and simulator loaded once per GPU worker across all episodes and checkpoints with automatic stdout-to-stderr isolation, progress streaming, and active speculative cancellation (`examples/persistent_cmd_worker_demo.py`):

```python
from robosched import EpisodeContext, run_worker_loop

def eval_episode(ctx: EpisodeContext) -> dict:
    # Load model/simulator once outside or switch when ctx.checkpoint changes
    for step in range(ctx.max_steps):
        if ctx.is_cancelled():
            return {"cancelled": True, "steps": step, "success": False}
        if step % 25 == 0:
            ctx.report_progress(step, ctx.max_steps)
    return {"success": True, "steps": 140}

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

### 2. Two-Line Shared-Memory Micro-Batching Server (`robosched.serving`)

Expose any batched PyTorch or JAX VLA inference function over local Unix socket and POSIX shared memory so concurrent simulator workers coalesce into GPU batches automatically (`examples/microbatch_shm_demo.py`):

```python
from robosched.serving import serve_policy, MicroBatchPolicyClient

# Policy process (1 GPU replica):
server = serve_policy(my_act_batch_fn, socket_path="/tmp/vla.sock", max_batch_size=12, reload_fn=my_reload_fn)

# Simulator worker process (RGB frames via POSIX SHM):
with MicroBatchPolicyClient("/tmp/vla.sock") as client:
    action = client.act({"instruction": "pick up mug"}, frames={"images.primary": rgb_uint8})
```

### 3. Auto-Refill GPU-Vectorized Environments (`--backend vecenv`)

Eliminate lockstep max-horizon padding waste in ManiSkill3, Isaac Lab, or SpatialRT by selectively resetting only finished environment slots (`examples/vecenv_autorefill_demo.py`):

```bash
PYTHONPATH=src python3 examples/vecenv_autorefill_demo.py
# Bimodal 256-episode benchmark (E=32 slots):
#   Naive Lockstep Batching slot utilization:  50.7%
#   RoboSched Auto-Refill slot utilization:    86.3% (1.70x higher GPU occupancy)
```

### 4. OpenPI / `vla-eval` WebSocket and RoboScope Kit Adapters

Use [worker affinity](docs/worker_affinity.md) to keep repeated tasks on the same simulator and inspect environment builds with `robosched analyze --profile`. For LIBERO-Goal with a persistent simulator process and shared policy inference, see the [paired SIPB example](examples/libero_sipb/README.md). The default tail rule is `split`. Try `--policy worker_affinity --affinity-tail adaptive` to compare the cost of a new environment with the owner's remaining rollout and contention on each replica. The [startup budget](docs/worker_affinity.md#optional-parallel-replica-startup) is a separate opt-in for dedicated GPUs.

The [LIBERO profiling guide](docs/libero_pipeline.md) covers optional camera rendering, MessagePack, batch collection and paired worker sweeps for the native GR00T and Pi0.5 templates.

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

## Verified Benchmarks (12,100+ Real GPU Rollouts Across 3 Models, 2 Simulators, and 3 Clusters)

All real-cluster benchmarks report 100% coverage-verified runs (`verified=True`, zero missing or duplicate records). To avoid conflating scheduler improvements with GPU count or micro-batching, we separate **Table 1 (Controlled Same-GPU, Same-Concurrency Scheduling Comparison)** from **Table 2 (Combined End-to-End Turnaround Reduction)**. Machine-readable results and plotting code live in [benchmarks/results_summary.json](benchmarks/results_summary.json) and [benchmarks/generate_figures.py](benchmarks/generate_figures.py), and every figure is exported as both 300-DPI PNG and vector PDF in `docs/figures/`.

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

### E. Exact Same-Checkpoint Cross-Cluster Balance and Canonical SR Parity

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

- **Complementary to Layer-1 Simulators** (MuJoCo, SAPIEN, ManiSkill3, Isaac Lab, Genesis, SpatialRT): Faster rendering makes VLA inference and episode-length skew even more dominant, amplifying RoboSched's scheduling gains.
- **Complementary to Layer-2 Harnesses** (RoboScope Kit, `vla-eval`, OpenPI): RoboSched plugs directly into their protocols while adding heterogeneous cluster scheduling, elastic shared-GPU concurrency, optional tail replication, and barrier-free multi-checkpoint sweeps.
- **Focused on Evaluation Orchestration**: RoboSched is designed specifically for distributed closed-loop evaluation and checkpoint sweeps rather than RL gradient training loops (such as RLinf or VeRL).

Licensed under the [Apache License 2.0](LICENSE).
