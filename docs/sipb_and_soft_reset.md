# Schedule-Invariant Pipelined Micro-Batching (SIPB) and Clean-Snapshot Soft-Reset

Both fixed-table screening (`finite-paired`, `finite-logical`) and reproducible paired benchmarking require a cell-invariance condition: **no execution choice (batch size, co-batched neighbors, worker count, or scheduling policy) may alter an episode's outcome**.

Changing the width, prompt length or random stream can alter floating-point results and actions. A fixed batch shape and a per-query random stream remove several sources of variation. Equivalence remains specific to the adapter, model, device, rendering, data, shape and precision that were checked.

## 1. SIPB under a fixed evaluation protocol

`robosched.serving.sipb` provides three tools for keeping the inference protocol stable across scheduling choices. Verify the implementation in the target adapter, including how it pads observations and assigns random draws. A successful comparison at one canonical width does not establish equivalence to a different width or to unbatched inference.

1. **Stateless per-query RNG (`query_seed` + `PerItemRandnContext`)**: Every `(episode_id, step)` query receives an independent 63-bit SHA-256 seed consumed via an isolated `torch.Generator`, eliminating cross-request RNG coupling.
2. **Canonical shape locking $(B^*, L^*)$ or Length-Exact Bucketing (`pad_sequence_tensors` / `bucket_key_fn`)**:
   - **Fixed canonical length $L^*$ (`pad_sequence_tensors`)**: All sequence tensors (`input_ids`, `attention_mask`) are padded to a fixed canonical length $L^*$ using the tokenizer's native pad side (`left` for decoder-only VLM backbones such as Qwen3/Cosmos-Reason2, `right` for encoder/PaliGemma). Exceeding $L^*$ raises an explicit `ValueError`.
   - **Length-Exact Bucketed SIPB (`bucket_key_fn` on `MicroBatchPolicyServer`)**: Some decoder-only VLM + DiT policies (notably `GR00T-N1.7` with `Cosmos-Reason2-2B` + `AlternateVLDiT`) exhibit non-trivial numerical sensitivity to padded sequence tokens (`attention_mask == 0`), where padding a prompt from $L$ to $L^*$ alters backbone features and shifts closed-loop actions even when `attention_mask` masks pad slots. Passing `bucket_key_fn` to `MicroBatchPolicyServer` (e.g., keying on prompt token length) coalesces only equal-length queries into each canonical-$B^*$ micro-batch with zero sequence pad tokens (`attention_mask.min() == 1`), using a zero-starvation deferred FIFO queue and early-fire when queued items reach $B^*$.
3. **Post-collation tensor padding (`pad_collated_batch`)**: Only the $b \le B^*$ real observations run through CPU image/text preprocessing and collation. Collated tensors (including concatenated multi-patch vision tensors whose leading dimension is $b \cdot P$) are then padded to canonical width $B^*$ by replicating slot `0`, avoiding redundant CPU preprocessing on dummy slots when the adapter supports this layout.
4. **Serialized Checkpoint Reloads and Fail-Closed Barriers**: `MicroBatchPolicyServer` serializes `act_batch_fn` and `reload_fn` under an internal lock and skips redundant reloads when `initial_checkpoint` or the active checkpoint already matches. In distributed continuous sweeps (`CoordinatorState.heartbeat` + `run_python_agent`), async worker heartbeats do not regress `active_checkpoint` during drain/reload transitions, and agents enforce a drain-and-switch barrier before executing a new checkpoint batch.

### Little's Law Closed-Loop Auto-Tuner (`plan_sipb_pipeline`)

For $g$ policy replicas with canonical batch width $B^*$, cycle time $L_{\text{cyc}}(B^*) = L_{\text{prep}}(B^*) + L_{\text{gpu}}(B^*)$, and simulator chunk time $T_{\text{sim}}$, saturating the canonical batch requires over-subscribing simulator workers beyond $g B^*$:

$$
K^*(B^*, g) = \left\lceil g B^* \left(1 + \frac{T_{\text{sim}}}{L_{\text{cyc}}(B^*)}\right) \right\rceil.
$$

`plan_sipb_pipeline` evaluates candidate $(B^*, g, K)$ configurations under GPU VRAM (accounting for both policy weights and per-worker rendering contexts) and CPU worker caps.

### Self-Certification Audit (`audit_schedule_invariance`)

Before running a large sweep with a new VLA adapter, run `audit_schedule_invariance` to verify `0.000e+00` (`bit_exact=True`) across four perturbations:
- `order_reversal`
- `circular_shift`
- `tail_clone_pad` ($b=1 \to B^*$)
- `heterogeneous_neighbors` (mixing short and long prompts)

## 2. Clean-Snapshot `MjModel` Soft-Reset and LRU MJCF Cache

In LIBERO/robosuite, `BDDLBaseDomain._reset_internal()` mutates fixture fields on `MjModel` (`body_pos`, `body_quat`, `geom_pos`, `geom_quat`, `geom_rgba`, `mat_rgba`, `site_pos`, `site_quat`, `site_rgba`), which MuJoCo's `sim.reset()` does not restore. Naive soft resets (`hard_reset = False`) therefore drift visually and physically on subsequent episodes.

Setting `ROBOSCHED_LIBERO_CLEAN_SOFT_RESET=1` enables `install_clean_soft_reset` in `src/robosched/backends/libero_boot.py`:
- Captures pristine copies of all writable `MjModel` arrays (including `body_pos`, `body_quat`, `mesh_polynormal`, `geom_*`, `site_*`, `mat_*`) and `PandaGripper.current_action` once after task construction.
- Restores those arrays, clears `MjData.qacc_warmstart`/`ctrl`, and replays the task seed (`env.seed(seed)`) before every soft reset.
- Verified with zero state, proprioception, and pixel divergence on `libero_goal` (0/43.25M pixel diffs) and `libero_10` (0/0.39M pixel diffs). Gated by default to verified suites (`libero_goal`, `libero_10`); on `libero_spatial` and `libero_object`, additional Python-side initializer state outside `MjModel` can still diverge, so hard resets + LRU `ModelTemplate` remain the safe default there unless `ROBOSCHED_LIBERO_CLEAN_SOFT_RESET_FORCE=1` is explicitly set.

Setting `ROBOSCHED_LIBERO_MJCF_CACHE=1` with `ROBOSCHED_LIBERO_MJCF_CACHE_SIZE=10` retains an LRU cache of compiled `MjModel` templates per worker process so cross-task switches avoid redundant XML compilations.

### Chunk-Boundary Camera Gating and Cross-Simulator Warm Reuse

Action-chunking VLA policies (executing $H$ physics substeps per policy query, e.g., $H=8$ in LIBERO or $H=5$ in RoboTwin 2.0) consume camera frames only at chunk boundaries, yet standard simulator step loops render all cameras on every substep.
- **Robosuite / LIBERO (`_CameraGate` in `examples/libero_sipb/worker_libero.py`)**: Because `env.reset()` recreates `_observables` and IEEE-754 substep accumulation (`0.002 * 25 < 0.05`) makes disabling `Observable._enabled` perturb sampling phase, `_CameraGate` keeps observables enabled and wraps `ob._sensor` after every `env.reset()` using `@functools.wraps` (preserving `__modality__`), returning a dummy buffer on intermediate substeps while preserving exact substep phase and 0-pixel-diff observations on replan boundaries.
- **SAPIEN 3 / RoboTwin 2.0**: Calling `Base_Task.close_env(clear_cache=False)` destroys the active scene without leaking GPU memory while keeping SAPIEN 3's process-global asset and shader cache warm across episodes, and invoking `get_obs()` only on chunk-boundary substeps eliminates redundant multi-camera Vulkan renders during open-loop action execution.

## 3. Usage

For the paired persistent worker, adaptive batch collection and the end-to-end audit, see the [LIBERO-Goal example](../examples/libero_sipb/README.md).

- **GR00T-N1.7 SIPB adapter**: `examples/groot_libero_sipb_policy.py` (`SIPB_MODE=sipb_sync`, `SIPB_BATCH_SIZE=8`, `SIPB_SEQ_LEN=160`, `SIPB_WAIT_MS=15.0`).
- **Pi0.5 3.64B SIPB mode**: set `SIPB_CANONICAL_B=1` with `examples/pi05_libero_batched_policy.py`.
- **Generic SHM server**: pass `canonical_batch=True` to `robosched.serving.serve_policy(...)`.
- **Verification**: always verify end-to-end equivalence with `robosched audit-pairs --require-trajectory <ref> <cand>`. Note that hardware GPU EGL rendering can occasionally introduce +/-1 pixel rasterizer variance on long episodes; use `MUJOCO_GL=osmesa` when strict bit-for-bit trajectory hashing across schedules is required.
