# RoboSched

**RoboSched** is a zero-dependency distributed evaluation scheduler, continuous multi-checkpoint sweep runtime, and zero-copy micro-batching toolkit for closed-loop embodied AI across shared, heterogeneous, or multi-site GPU clusters.

Built to sit cleanly **above** simulation engines (MuJoCo, SAPIEN, ManiSkill3, Isaac Lab, Genesis, **SpatialRT**) and single-node evaluation harnesses (**RoboScope Kit**, **`vla-eval`**, **OpenPI**), RoboSched turns slow single-GPU or statically sharded evaluations into tail-balanced, statistically unbiased, fault-tolerant multi-GPU and cross-cluster pipelines—without Docker, Ray, shared storage, or cross-node RGB image transfer.

---

## Why Embodied Evaluation Breaks Generic Schedulers

Evaluating Vision-Language-Action (VLA) models and visuomotor policies across real lab clusters exposes four domain-specific bottlenecks that classical batch schedulers (`modulo` sharding, centralized FIFO queues, HEFT, or naive speculative execution) fail to solve:

1. **Censored-Bimodal Rollout Horizons (Mid-Episode Hazard Inversion)**  
   Closed-loop episodes either succeed early (e.g., 120–200 steps) or fail and run to `max_steps` (e.g., 520 steps). Once an in-flight episode crosses the task's success window without terminating, its conditional expected remaining work $\mathbb{E}[T - s \mid T > s]$ **increases** toward $H_g - s$. Linear remaining-time estimators misclassify timeout-bound rollouts as "almost finished" and miss rebalance opportunities.
2. **Statistical Selection Bias Under Naive Speculative Execution**  
   Because successful trajectories are much shorter than failing timeouts, racing an independent speculative backup copy and committing the first finisher systematically inflates reported success rates on stochastic policies (by 15%–25% on speculated stragglers).
3. **Tail Batch Collapse ($B: K \to 1$) & Vectorized In-Batch Padding**  
   Modern VLM+DiT policies rely on micro-batching for 3×–5× GPU efficiency. As episodes finish in the tail, per-GPU active concurrency collapses from $K=8$ to $1$, dropping aggregate throughput sharply. In GPU-vectorized environments (ManiSkill3, Isaac Lab, SpatialRT), waiting for `all(done)` wastes 40%–60% of parallel slots while finished envs wait on a single timeout straggler.
4. **Shared Multi-Tenant GPUs & Serial Multi-Checkpoint Cold Restarts**  
   On shared clusters, co-resident training jobs fluctuate VRAM and SM availability mid-run. Meanwhile, evaluating 5–20 training checkpoints sequentially tears down and cold-starts simulator pools and suffers tail idle bubbles at every checkpoint boundary.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Control["Coordinator (HTTP/1.1 Keep-Alive + Async WAL)"]
        EST["Bimodal Survival ERT & Batch Curve<br/>E[T-s | T>s] + R_m(k)"]
        SCH["Continuous Multi-Ckpt Scheduler<br/>Risk-LPT + Block Rebalance + Tail Steal"]
        STAT["Unbiased Speculation & Optional SAVI<br/>Seed-Coupled Guard / Betting CS"]
    end

    subgraph Nodes["Heterogeneous / Shared / Cross-Site GPU NodeAgents"]
        TEL["Elastic NVML Controller<br/>Dynamic K_m(t) vs Co-Tenant Load"]
        SIM["Warm Simulator Workers / Auto-Refill VecEnv<br/>Live (step / max_steps) Heartbeats"]
        SRV["Zero-Copy SHM Micro-Batch Policy Server<br/>OpenPI-WS / RoboScope / Persistent-CMD"]
    end

    SCH -->|"Work + Hot Ckpt Switch"| SIM
    SIM -->|"Step Progress + Terminal Outcome"| EST
    TEL -->|"Free VRAM / SM Util"| EST
    EST --> SCH
    STAT --> SCH
    SIM <-->|"Local POSIX SHM Frames + UDS"| SRV
```

### Core Capabilities in v1.0

- **Censored-Bimodal Survival ERT & Nonlinear Batch Model $R_m(k)$**: Live intra-episode step counts piggybacked on heartbeats feed $\mathbb{E}[T - s \mid T > s]$ and a concave batch-throughput drain model, catching mid-episode timeout stragglers and tail batch collapse early.
- **Statistically Unbiased Tail Governance**: Canonical per-item `policy_seed` enforces **Seed-Coupled Speculation** (zero selection bias on stochastic policies) with exact same-trajectory survival gating ($r_{\text{helper}} / r_{\text{owner}} > 1 + s / \hat{R}_g(s)$), automatic blocking on non-deterministic items, and built-in paired parity auditing.
- **Closed-Loop Elastic Shared-GPU Runtime (`--elastic-gpu`)**: Hysteresis telemetry controller monitors live per-GPU free VRAM and utilization, throttling `K_m(t)` before co-resident jobs cause OOM and reclaiming capacity once the GPU frees up.
- **Native Zero-Copy SHM Micro-Batching SDK (`robosched.serving`)**: Two-line drop-in policy server using Unix Domain Sockets + POSIX `shared_memory` zero-copy frame passing with adaptive coalescing and hot checkpoint weight reloading.
- **Barrier-Free Continuous Sweeps & Optional SAVI Pruning (`--continuous`, `--budget-mode adaptive-savi`)**: Evaluates multiple checkpoints in one Coordinator with warm simulator pools, cross-checkpoint bubble filling, hierarchical Bayesian cost transfer, and optional task-stratified Hedged-Capital Betting Confidence Sequences (Waudby-Smith & Ramdas 2024; Snyder et al. RSS 2026) for mathematically bounded Top-$k$ checkpoint pruning.
- **Auto-Refill GPU-Vectorized Slot Execution (`robosched.backends.vecenv`)**: Continuously commits finished slots and selectively resets replacement episodes in ManiSkill3 / Isaac Lab / SpatialRT vectorized environments.
- **Zero-Dependency Production Control Plane**: Pure Python 3.10+ standard library core, HTTP/1.1 Keep-Alive connection pooling, asynchronous group-commit WAL (`completed.jsonl`), non-blocking timeline logger, `--resume`, SSH reverse tunnels, interactive HTML/SVG reports (`robosched report`), and LaTeX booktabs table export (`robosched latex`).

---

## Installation

Pure Python 3.10+ standard library core—no required third-party packages:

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

## Quickstart: Five Ways to Plug In

### 1. Two-Line Native Zero-Copy Micro-Batching Server (Any PyTorch / JAX VLA)

Expose any batched VLA inference function over local Unix socket + POSIX shared memory so concurrent simulator workers automatically coalesce into GPU batches (`examples/microbatch_shm_demo.py`):

```python
from robosched.serving import serve_policy, MicroBatchPolicyClient

# Policy process (1 GPU replica):
server = serve_policy(my_act_batch_fn, socket_path="/tmp/vla.sock", max_batch_size=12, reload_fn=my_reload_fn)

# Simulator worker process (zero-copy RGB frames via POSIX SHM):
with MicroBatchPolicyClient("/tmp/vla.sock") as client:
    action = client.act({"instruction": "pick up mug"}, frames={"images.primary": rgb_uint8})
```

### 2. Zero-Reload Persistent Worker (`--backend persistent-cmd`) & Continuous Sweep

Keep your VLA model and simulator loaded **once** per worker across all episodes and checkpoints, streaming optional live step progress over stdout JSONL (`examples/persistent_cmd_worker_demo.py`):

```bash
# Barrier-free multi-checkpoint continuous sweep with SAVI anytime-valid pruning:
robosched sweep --continuous --backend persistent-cmd \
  --tasks pick_cube,open_drawer,stack_blocks --episodes 20 \
  --checkpoints ckpt_early ckpt_mid ckpt_best \
  --cmd "python3 examples/persistent_cmd_worker_demo.py" \
  --node gpu0:0:4:1 --node gpu1:1:2:1 \
  --start-mode async --speculative-mode seed_coupled \
  --budget-mode adaptive-savi --savi-alpha 0.05 \
  --output-root runs/continuous_demo
```

For quick one-shot scripts without a stdin loop, `--backend cmd` remains supported out of the box (`robosched run --config examples/configs/cmd_demo.json`).

### 3. Auto-Refill GPU-Vectorized Environments (ManiSkill3 / Isaac Lab / SpatialRT)

Eliminate in-batch max-horizon padding waste by selectively resetting only finished environment slots (`examples/vecenv_autorefill_demo.py`):

```bash
PYTHONPATH=src python3 examples/vecenv_autorefill_demo.py
# Bimodal 256-episode benchmark (E=32 slots):
#   Naive Lockstep Batching slot utilization:  50.7%
#   RoboSched Auto-Refill slot utilization:    86.3% (1.70x higher GPU occupancy)
```

### 4. OpenPI / `vla-eval` WebSocket & RoboScope Kit Adapters

- **OpenPI / `vla-eval`**: See [examples/openpi_policy_example.py](examples/openpi_policy_example.py) for `OpenPIEpisodeBackend` + `OpenPIWebSocketClient` ($\pi_0 / \pi_{0.5}$, OpenVLA-OFT, GR00T).
- **RoboScope Kit (`--backend roboscope`)**: Zero-invasively wraps `MINT-SJTU/RoboScope-Kit` benchmarks (LIBERO, RoboTwin, CALVIN, RoboCasa, MetaWorld) with bundled batched policy templates for both GR00T-N1.7 ([examples/groot_libero_batched_policy.py](examples/groot_libero_batched_policy.py)) and 3B $\pi_{0.5}$ ([examples/pi05_libero_batched_policy.py](examples/pi05_libero_batched_policy.py)):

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

### 5. Visual HTML/SVG Reports, LaTeX Paper Tables & 4–256 GPU Replay Suite

```bash
# Compare runs in terminal, render ASCII Gantt, export standalone HTML/SVG report & LaTeX table:
robosched analyze runs/baseline runs/robosched --baseline runs/baseline
robosched report runs/baseline runs/robosched --baseline runs/baseline --out report.html
robosched latex runs/baseline runs/robosched --baseline runs/baseline

# Run calibrated discrete-event comparison (9 policies + Oracle + bias audit + sweep + 4-256 GPU scaling):
robosched replay --episodes-per-task 50 --bias-audit --sweep-sim --scale-gpus 4,16,64,128,256
```

---

## Multi-Site Cross-Cluster Deployment (No Shared Filesystem)

Combine GPUs across separate firewalled clusters with different local paths (e.g., A100 nodes on Site A + RTX 4090 nodes on Site B) via loopback SSH port forwarding. All visual rendering and VLA inference stay local; only ~200-byte HTTP/1.1 Keep-Alive JSON RPCs traverse the tunnel:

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

## Verified Benchmarks (4,800+ Real GPU Rollouts Across 3 Models & 2 Simulators)

All real-cluster benchmarks report 100% coverage-verified runs (`verified=True`, zero missing or duplicate episodes). We explicitly separate **same-concurrency scheduling net speedup** (isolating RoboSched's scheduler from GPU count or intra-node micro-batching) from **combined end-to-end speedup**. Full machine-readable results and plotting code live in [benchmarks/results_summary.json](benchmarks/results_summary.json) and [benchmarks/generate_figures.py](benchmarks/generate_figures.py).

### A. Multi-Model & Multi-Simulator Real-Cluster Evaluation

![Multi-Model and Multi-Simulator Real-Cluster Evaluation](docs/figures/fig1_multi_model_multi_sim.png)

| Model & Simulator | Cluster & Protocol | Comparison Basis | Baseline | RoboSched | Speedup | Tail Idle | Switches | Integrity |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | :---: |
| **GR00T-N1.7** + LIBERO (`libero_10`, 60 ep) | 4× RTX 4090 (`K=4/2/2/1`) | **Same GPUs & concurrency** | `modulo`: 251.4 s | Cold streaming + `/dev/shm`: **138.0 s** | **1.82×** | 36.0% → **1.0%** | 50 → **31** | 60/60 |
| **GR00T-N1.7** + LIBERO (mid-run drift) | 4× RTX 4090 (`node0 K=4→1` at 35 s) | **Same GPUs & concurrency** | `cost_aware_static`: 390.2 s | `cost_aware_rebalance`: **187.9 s** | **2.08×** | 51.5% → **2.0%** | — | 60/60 |
| **3.64B $\pi_{0.5}$** + LIBERO (`libero_goal`, 60 ep) | 4× A100-80G (`K=4×4` vs `8×4`) | **Same 4 GPUs** (`strict` / `+batch`) | `modulo`: 216.7 s (`fifo`: 202.6 s) | `strict`: **185.0 s** / `+act_batch`: **119.4 s** | **1.17× / 1.81×** | — | 41 → **16 / 11** | 60/60 |
| **3.64B $\pi_{0.5}$** + LIBERO (**Full 500 ep**) | **8× A100-80G** (`K=8×8=64`, `7.02 GiB`/GPU) | **Combined end-to-end** | Official serial: 227.4 min | **6.38 min makespan / 7.68 min wall** (209.3 st/s) | **29.62×** | **3.9%** | — | 500/500 |
| **OpenWAM + RoboCasa365** (`persistent-cmd`, **zero RoboScope-Kit**) | **3× Idle A100-80G** (0% util, 6 tasks, 300–1,050 steps) | **Same GPUs & concurrency** (pure scheduling) | `modulo`: 415.1 s (`fifo`: 328.9 s) | `cost_aware_rebalance`: **274.0 s** | **1.52×** (`1.20×` vs FIFO) | 22.8% → **0.5%** | 21 → **11** | 24/24 |
| **GR00T-N1.7** + LIBERO (**Full 500 ep**, `native` & `smooth`) | **8× A100-80G** (`K=8×8=64`, 2-ckpt `sweep`) | **Combined end-to-end** | Serial: 58.9 / 64.9 min | **3.18 min** (`93.0%` SR) / **4.31 min** (`80.8%` SR, `407.6` st/s) | **18.52× / 15.05×** | **5.3% / 2.3%** | — | 1,000/1,000 |

- **Zero-harness generality (`OpenWAM + RoboCasa365`)**: Wrapping an external MuJoCo kitchen simulator and world-action policy with a lightweight JSONL stdin/stdout worker via `--backend persistent-cmd` (zero `RoboScope-Kit` dependency) beat both `modulo` (**1.52×**) and dynamic `central_fifo` (**1.20×**, saving 54.9 s) on 3 completely idle A100s by cutting expensive kitchen scene reconstructions in half (`sw: 21 → 11`) and driving tail idle to **0.5%** (`imbalance = 1.005×`).
- **Fault tolerance verified on live GPUs**: Real `SIGKILL` of a worker node recovered in 13.5 s with 20/20 verified episodes; mid-run `SIGTERM` followed by `--resume` skipped completed WAL episodes cleanly with zero duplicates.

### B. Strong Scaling (`1 → 8× A100` Real Hardware & `4 → 256 GPU` Calibrated Replay)

![Strong Scaling Across Real A100 Hardware and Calibrated 256-GPU Heterogeneous Clusters](docs/figures/fig2_scaling_real_and_256gpu.png)

- **Real Hardware Strong Scaling (`GR00T-N1.7`, `libero_goal`, `K=8/GPU`, `fast act_batch`)**:
  - `1× A100`: 366.2 s (63.3 steps/s) → `2× A100`: 196.5 s (**1.86×**, 93.2% eff., `0.0%` idle) → `4× A100`: 114.2 s (**3.21×**, 80.1% eff., `2.3%` idle) → `8× A100`: **85.7 s** on 200 ep (270.2 steps/s; short 200-ep run has only 3.1 ep/slot) and **349.0–407.6 steps/s** on full 500-ep evaluations (**6.44× single-GPU throughput = 80.5% scaling efficiency** on shared A100s, `tail_idle = 2.3%–5.3%`).
  - **8× A100 4-Way Comparison (200 ep)**: `modulo strict` 131.7 s (`idle=15.0%`, `sw=145`) → `central_fifo strict` 125.6 s (`idle=7.7%`, `sw=153`) → `RoboSched strict` **117.9 s** (`idle=3.0%`, `sw=82`) → `RoboSched + act_batch` **85.7 s** (**1.54×**, SR 94.5%).
- **Large-Scale Heterogeneous Replay (`examples/benchmarks/run_iccv_benchmark_suite.py`, 4 → 256 mixed 3-tier GPUs with mid-run contention, up to 10,240 episodes)**:
  - **16 GPUs** (640 ep): `modulo` 1,436.2 s, `heft` 836.2 s, `central_fifo` 210.3 s → **RoboSched 189.2 s** (**7.59×** vs `modulo`).
  - **64 GPUs** (2,560 ep): `modulo` 1,528.8 s, `heft` 920.7 s, `central_fifo` 244.2 s → **RoboSched 193.7 s** (**7.89×** vs `modulo`).
  - **256 GPUs** (10,240 ep): `modulo` 1,712.1 s, `heft` 919.4 s, `central_fifo` 266.5 s → **RoboSched 192.0 s** (**8.92×** vs `modulo`, **1.39×** vs `central_fifo`).

### C. Controlled 3-Repeat Ablation (`mean ± std`), Contended-GPU Stack & Bias Audit

![Ablation Study, Contended-GPU Stack Gains, and Zero-Bias Speculation Audit](docs/figures/fig3_ablation_and_bias_audit.png)

| Configuration (4× A100, `K=4/2/2/1`, 60 ep × 3 repeats = 900 real ep) | Makespan (`mean ± std`) | Paired Speedup | Tail Idle (%) | Imbalance | Switches (`sw`) | Steps/s | SR (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `modulo (strict)` | 122.54 ± 12.73 s | 1.00× | 38.3 ± 3.7% | 1.626 ± 0.101× | 48.0 ± 0.0 | 59.9 ± 5.0 | 91.7 ± 3.3% |
| `cost_aware_static (strict)` | 96.81 ± 23.08 s | 1.29 ± 0.16× | 14.8 ± 5.7% | 1.178 ± 0.082× | 33.0 ± 2.6 | 81.5 ± 17.9 | 89.4 ± 1.0% |
| `central_fifo (strict)` | 76.67 ± 6.45 s | 1.60 ± 0.07× | 7.4 ± 1.1% | 1.080 ± 0.013× | 46.3 ± 0.6 | 95.2 ± 8.5 | 91.7 ± 0.0% |
| **`RoboSched strict`** (`rebal + async + spec`) | **76.25 ± 12.45 s** | **1.62 ± 0.09×** | **1.5 ± 0.3%** | **1.015 ± 0.004×** | **27.0 ± 3.6** | **98.0 ± 15.5** | **91.7 ± 1.7%** |
| **`RoboSched fast`** (`+act_batch`, `K=8/4/4/2`) | **55.00 ± 11.75 s** | **2.27 ± 0.28×** | **7.6 ± 5.1%** | **1.084 ± 0.061×** | **17.0 ± 1.0** | **140.2 ± 26.2** | **90.0 ± 4.4%** |

- **Contended Shared A100 Stack (4× A100 w/ live 4.1× contention, 100 ep)**: `modulo strict` 345.4 s → `RoboSched strict` **162.8 s** (`2.12×`) → `+act_batch (K=8×4)` **124.7 s** (`2.77×`) → `+speculative-tail (seed_coupled)` **82.9 s** (**4.17×**, 9 speculative wins, SR 93.0%).
- **Speculative Selection-Bias Audit (4,000 stochastic bimodal trials, true SR = 54.43%)**: Naive first-to-finish LATE racing reports **79.80%** (+25.38% inflation bias), whereas RoboSched `seed_coupled` reports **54.43%** (**+0.00% exact zero bias**).

### D. Native `act_batch` Scaling & Multi-Checkpoint Sweeps

![Micro-Batch Throughput Pareto and Multi-Checkpoint Sweep Acceleration](docs/figures/fig4_microbatch_and_sweep.png)

- **Native Micro-Batching (`act_batch`)**: Moving from `B=1` to `B=8` boosts single-GPU throughput **3.88×** on `GR00T-N1.7` (RTX 4090: 69.2 → 268.5 steps/s, 5.87 → 6.56 GiB VRAM) and **3.58×** on `3.64B Pi0.5` (A100-80G: 12.3 → 44.0 steps/s, 7.23 → 8.63 GiB VRAM — only +1.4 GiB!).
- **Multi-Checkpoint Sweeps**:
  - **Real 4-Checkpoint `3.64B Pi0.5` Sweep (8× A100, 400 ep)**: Warm `cost_cache.json` transfer eliminated pilot overhead (`pilot=0.0 s`) on checkpoints 2–4; stronger checkpoints (90% SR, 116.5 s) finished 39 s faster than weaker checkpoints (64% SR, 155.1 s), directly demonstrating censored-bimodal early-termination dynamics.
  - **Calibrated 6-Checkpoint Sweep (3,000 ep on 4 heterogeneous GPUs)**: Serial `modulo` **131.6 min** → Barrier-Free Continuous Exact **50.8 min** (**2.59×**, 100% episodes) → Continuous + SAVI Pruning ($\alpha=0.05$) **29.3 min** (**4.49×**, 39.7% episodes saved, Top-1 checkpoint preserved).
  - **Vectorized GPU Env Occupancy (`E=32` slots, 256 bimodal episodes)**: Naive lockstep batching **50.7%** → RoboSched `AutoRefillVecEnvRunner` **86.3%** (**1.70×** higher GPU occupancy).

### E. Exact Same-Checkpoint Cross-Cluster Balance & Canonical SR Parity

![Same-SHA256 Cross-Host Balance and Canonical SR Parity Verification](docs/figures/fig5_cross_host_and_sr_parity.png)

- **Exact Same-SHA256 Cross-Host 8× A100 (`4× Site A + 4× Site B`, zero shared storage, dual SSH tunnel, `gr00t_native` SHA256 `47a11c1b...`)**:
  - **Full 500-ep `libero_goal`**: Completed in **181.3 s makespan / 202.4 s wall_total (3.37 min vs official serial 58.9 min = `17.47×`)** at **324.6 steps/s**, **`0.439 ms` mean RPC**, and **`1.04%` tail idle (`imbalance = 1.0105×`)** — all 8 GPUs across both independent servers finished within **4.2 seconds** (`177.1 s – 181.3 s`) via 93 mid-run cross-host block rebalances + 9 steals (`208 ep` on Site A + `292 ep` on Site B, `SR = 94.6% (473/500)`, 500/500 verified).
- **Cross-Architecture Cross-Site (`2× A100-80G + 2× RTX 4090`, dual SSH tunnel, 200 ep)**: **86.9 s makespan** (**265.8 steps/s** = 92.8% combined peak, `tail_idle = 5.7%`, `RPC = 0.25 ms`, 200/200 verified).
- **Canonical SR Parity**: Across 2,500+ verified episodes, `RoboSched` matches official serial `std500` baselines (`GR00T-N1.7 native`: official `92.8%` vs 4×A100 `94.2%`, 8×A100 `93.0%`, Cross-Host 8×A100 `94.6%`; `3.64B Pi0.5` same-harness `strict B=1` `73.3%` vs `fast act_batch` 4×A100 `75.0%` & 8×A100 500-ep `73.6%`).

---

## Reproducing Benchmarks & Figures

```bash
# 1. Run full unit, statistical, IPC, and distributed E2E tests (25 tests):
PYTHONPATH=src:examples python3 -m unittest discover -s tests -v

# 2. Run calibrated 9-policy + bias audit + continuous/SAVI sweep + 4->256 GPU scaling suite:
PYTHONPATH=src python3 examples/benchmarks/run_iccv_benchmark_suite.py --out-dir runs/iccv_suite

# 3. Regenerate all 5 publication figures in docs/figures/ from benchmarks/results_summary.json:
uv run --with matplotlib --with numpy python3 benchmarks/generate_figures.py
```

---

## Scope & Ecosystem Positioning

- **Complementary to Layer-1 Simulators** (MuJoCo, SAPIEN, ManiSkill3, Isaac Lab, Genesis, **SpatialRT**): Faster rendering makes VLA inference and episode-length skew even more dominant, amplifying RoboSched's scheduling gains.
- **Complementary to Layer-2 Harnesses** (**RoboScope Kit**, **`vla-eval`**, **OpenPI**): RoboSched plugs directly into their protocols while adding heterogeneous cluster scheduling, elastic shared-GPU concurrency, unbiased tail mitigation, and barrier-free multi-checkpoint sweeps.
- **Not a replacement for RL trainers** (e.g., RLinf / VeRL / PPO gradient loops): RoboSched focuses specifically on distributed closed-loop evaluation and rollout orchestration.

Licensed under the [Apache License 2.0](LICENSE).
