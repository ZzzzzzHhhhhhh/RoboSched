# Schedule-Invariant Pipelined Micro-Batching (SIPB) and Clean-Snapshot Soft-Reset

Both fixed-table screening (`finite-paired`, `finite-logical`) and reproducible paired benchmarking require a cell-invariance condition: **no execution choice (batch size, co-batched neighbors, worker count, or scheduling policy) may alter an episode's outcome**.

Changing the width, prompt length or random stream can alter floating-point results and actions. A fixed batch shape and a per-query random stream remove several sources of variation. Equivalence remains specific to the adapter, model, device, rendering, data, shape and precision that were checked.

## 1. SIPB under a fixed evaluation protocol

`robosched.serving.sipb` provides tools for keeping the inference protocol stable across scheduling choices. Verify the implementation in the target adapter, including how it pads observations and assigns random draws. A successful comparison at one canonical width does not establish equivalence to a different width or to unbatched inference.

1. **Stateless per-query RNG (`query_seed` + `PerItemRandnContext`)**: Every `(episode_id, step)` query receives an independent 63-bit SHA-256 seed consumed via an isolated `torch.Generator`, eliminating cross-request RNG coupling.
2. **Canonical shape locking $(B^*, L^*)$ or Length-Exact Bucketing (`pad_sequence_tensors` / `bucket_key_fn`)**:
   - **Fixed canonical length $L^*$ (`pad_sequence_tensors`)**: All sequence tensors (`input_ids`, `attention_mask`) are padded to a fixed canonical length $L^*$ using the tokenizer's native pad side (`left` for decoder-only VLM backbones such as Qwen3/Cosmos-Reason2, `right` for encoder/PaliGemma). Exceeding $L^*$ raises an explicit `ValueError`.
   - **Length-Exact Bucketed SIPB (`bucket_key_fn` on `MicroBatchPolicyServer`)**: Some decoder-only VLM + DiT policies (notably `GR00T-N1.7` with `Cosmos-Reason2-2B` + `AlternateVLDiT`) exhibit non-trivial numerical sensitivity to padded sequence tokens (`attention_mask == 0`), where padding a prompt from $L$ to $L^*$ alters backbone features and shifts closed-loop actions even when `attention_mask` masks pad slots. Passing `bucket_key_fn` to `MicroBatchPolicyServer` (e.g., keying on prompt token length) coalesces only equal-length queries into each canonical-$B^*$ micro-batch with zero sequence pad tokens (`attention_mask.min() == 1`), using a zero-starvation deferred FIFO queue and early-fire when queued items reach $B^*$.
3. **Post-collation tensor padding (`pad_collated_batch`)**: Only the $b \le B^*$ real observations run through CPU image/text preprocessing and collation. Collated tensors (including concatenated multi-patch vision tensors whose leading dimension is $b \cdot P$) are then padded to canonical width $B^*$ by replicating slot `0`, avoiding redundant CPU preprocessing on dummy slots when the adapter supports this layout.
4. **Serialized Checkpoint Reloads and Fail-Closed Barriers**: `MicroBatchPolicyServer` serializes `act_batch_fn` and `reload_fn` under an internal lock and skips redundant reloads when `initial_checkpoint` or the active checkpoint already matches. In distributed continuous sweeps (`CoordinatorState.heartbeat` + `run_python_agent`), async worker heartbeats do not regress `active_checkpoint` during drain/reload transitions, and agents enforce a drain-and-switch barrier before executing a new checkpoint batch.

### Sizing the pool

**A continuous-rate calculation can underestimate the population needed for full batches.** Let $g$ be the number of identical policy replicas, $B$ the fixed width, $S$ the time per call and $G$ the time before a simulator can issue its next request. The fluid estimate in `plan_sipb_pipeline` is $\lceil gB(1+G/S)\rceil$. It ignores simultaneous starts and indivisible calls.

For deterministic times the exact saturated population is $B\lceil g(1+G/S)\rceil$ with flexible routing and $gB\lceil 1+G/S\rceil$ with fixed routing. For two replicas, width eight, a 10 ms service time and a 2 ms return delay, these three numbers are 20, 24 and 32. See the [proof and executable calculation](replica_schedule.md) and [the rate below saturation](replica_frontier.md). Contention, setup, variable returns and short jobs require measurements. Keep the canonical width fixed for paired comparisons.

Pass `canonical_b=8` to the planner to restrict it to that width and use the discrete calculation with modulo routing. See [worker demand with overlapped CPU preparation](population.md) for the two-stage model, pooled option and API examples. Omitting the width keeps the legacy estimate.

### Adapter checks (`audit_schedule_invariance`)

Before running a large sweep with a new VLA adapter, run `audit_schedule_invariance` to verify `0.000e+00` (`bit_exact=True`) across four perturbations:
- `order_reversal`
- `circular_shift`
- `tail_clone_pad` ($b=1 \to B^*$)
- `heterogeneous_neighbors` (mixing short and long prompts)

## 2. Clean-Snapshot `MjModel` Soft-Reset and LRU MJCF Cache

**A new environment and one hard reset per episode define the reference.** In robosuite 1.4.0, resetting only the simulator data leaves writable model arrays, gripper actions and Python sampler lists outside the reset. A second visit to the same task can then produce a different scene or solver state even if the public joint positions and velocities agree.

The [LIBERO boot helpers](../src/robosched/backends/libero_boot.py) and [persistent worker](../examples/libero_sipb/worker_libero.py) preserve three details of the reference.

1. Capture writable model arrays immediately after compilation, before fixtures move. Restore the pristine arrays and the Panda gripper accumulator on reuse.
2. Replay the two initial forward passes of simulation initialization and render-context construction. The solver warm start can affect the first integrated state.
3. Match the sequence of property draws performed during construction, reset and any placement retries. A pinned LIBERO revision appends drawer and switch samplers on every model load. Allowing that list to grow across episodes advances the RNG. Unknown samplers fail the check.

The four-suite worker resets the episode seed to the initial-state index and loads that state after reset. It records the public state and MuJoCo integration state after loading, settling and executing controls. See [the independent stock replay](stock_replay.md). The Kit hook `ROBOSCHED_LIBERO_CLEAN_SOFT_RESET=1` has a separate interface and seeds from the runtime. Its default allowlist is Goal and Long. Forcing another suite bypasses that guard. Both paths require revalidation on changes to the simulator or assets. The pinned versions are robosuite 1.4.0 and MuJoCo 3.2.3 or 3.3.2.

Setting `ROBOSCHED_LIBERO_MJCF_CACHE=1` with `ROBOSCHED_LIBERO_MJCF_CACHE_SIZE=10` retains an LRU cache of compiled `MjModel` templates per worker process so cross-task switches avoid redundant XML compilations.

### Chunk-Boundary Camera Gating and Cross-Simulator Warm Reuse

Action-chunking VLA policies (executing $H$ physics substeps per policy query, e.g., $H=8$ in LIBERO or $H=5$ in RoboTwin 2.0) consume camera frames only at chunk boundaries, yet standard simulator step loops render all cameras on every substep.
- **Robosuite / LIBERO (`_CameraGate` in `examples/libero_sipb/worker_libero.py`)**: Because `env.reset()` recreates `_observables` and IEEE-754 substep accumulation (`0.002 * 25 < 0.05`) makes disabling `Observable._enabled` perturb sampling phase, `_CameraGate` keeps observables enabled and wraps `ob._sensor` after every `env.reset()` using `@functools.wraps` (preserving `__modality__`), returning a dummy buffer on intermediate substeps while preserving exact substep phase and observation timing at replan boundaries.
- **SAPIEN 3 / RoboTwin 2.0**: Calling `Base_Task.close_env(clear_cache=False)` destroys the active scene while keeping SAPIEN 3's process-global asset and shader cache warm across episodes, and invoking `get_obs()` only on chunk-boundary substeps eliminates redundant multi-camera Vulkan renders during open-loop action execution.

## 3. Usage

For the paired persistent worker, adaptive batch collection and the end-to-end audit, see the [LIBERO-Goal example](../examples/libero_sipb/README.md).

- **GR00T-N1.7 SIPB adapter**: `examples/groot_libero_sipb_policy.py` (`SIPB_MODE=sipb_sync`, `SIPB_BATCH_SIZE=8`, `SIPB_SEQ_LEN=160`, `SIPB_WAIT_MS=15.0`).
- **Pi0.5 3.64B SIPB mode**: set `SIPB_CANONICAL_B=1` with `examples/pi05_libero_batched_policy.py`.
- **Generic SHM server**: pass `canonical_batch=True` to `robosched.serving.serve_policy(...)`.
- **Verification**: always verify end-to-end equivalence with `robosched audit-pairs --require-trajectory <ref> <cand>`. Note that hardware GPU EGL rendering can occasionally introduce +/-1 pixel rasterizer variance on long episodes; use `MUJOCO_GL=osmesa` when strict bit-for-bit trajectory hashing across schedules is required.
