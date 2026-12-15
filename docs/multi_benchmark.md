# Using RoboSched Across Benchmarks and Simulators

RoboSched's core control plane (`robosched.core`, `robosched.runtime`, `robosched.serving`, `robosched.worker`) has zero third-party dependencies and zero benchmark-specific assumptions. Any closed-loop robotics simulator or benchmark can use the same distributed scheduling, Length-Exact SIPB micro-batching, continuous multi-checkpoint screening, and cryptographic trajectory auditing (`robosched audit-pairs --require-trajectory`).

## Integration Matrix

| Benchmark / Simulator Family | Recommended Backend | Starting Template | Key Acceleration Knobs |
| :--- | :--- | :--- | :--- |
| **Custom Python Simulators** (RoboCasa, CALVIN, SimplerEnv, MetaWorld, RLBench, Genesis) | `--backend persistent-cmd` | [`examples/persistent_cmd_worker_demo.py`](../examples/persistent_cmd_worker_demo.py) | `run_worker_loop`, warm env cache per process, `serve_policy(..., bucket_key_fn=...)`, `ctx.trajectory_digest()` |
| **SAPIEN 3 / RoboTwin 2.0** (Vulkan + cuRobo) | `--backend persistent-cmd` | [`examples/robotwin_sapien_worker.py`](../examples/robotwin_sapien_worker.py) | `close_env(clear_cache=False)` warm shader/asset reuse + chunk-boundary `get_obs()` gating; cap `K` below GPU Vulkan-CUDA contention knee |
| **LIBERO / robosuite** (MuJoCo) | `--backend persistent-cmd` or `--backend roboscope` | [`examples/libero_sipb/`](../examples/libero_sipb/README.md) | Clean-Snapshot `MjModel` soft-reset (`libero_goal`, `libero_10`), post-reset `_CameraGate`, LRU MJCF cache, `MUJOCO_GL=osmesa` for bit-exactness |
| **Gymnasium MuJoCo Control** (HalfCheetah, Hopper, Walker2d, Ant, Humanoid) | `--backend persistent-cmd` | [`examples/mujoco_control.py`](../examples/mujoco_control.py) | Vectorized slot tuning + exact trajectory hashing ([guide](mujoco_control.md)) |
| **GPU-Vectorized Simulators** (ManiSkill3, Isaac Lab, SpatialRT) | `--backend vecenv` | [`examples/vecenv_autorefill_demo.py`](../examples/vecenv_autorefill_demo.py) | Selective slot reset (`AutoRefillVecEnvRunner`) eliminates lockstep max-horizon padding waste |
| **OpenPI / `vla-eval` WebSocket Policies** ($\pi_0$, $\pi_{0.5}$, OpenVLA-OFT) | `--backend openpi` | [`examples/openpi_policy_example.py`](../examples/openpi_policy_example.py) | Persistent WebSocket policy sessions across distributed nodes |
| **RoboScope Kit Multi-Suite** (LIBERO, RoboTwin, CALVIN, RoboCasa, MetaWorld) | `--backend roboscope` | [`examples/configs/roboscope_libero_4gpu.json`](../examples/configs/roboscope_libero_4gpu.json) | Warm multi-checkpoint sweeps, `--elastic-gpu`, `--policy worker_affinity` |

## Three-Step Pattern for Any New Benchmark

### 1. Wrap Your Simulator Loop with `run_worker_loop` and `TrajectoryDigest`

The audit covers only the values supplied to the recorder. Include the initial
state, the actual policy inputs, every applied action and every observed state,
reward and termination signal. A step counter and a success flag alone cannot
detect a change in physical state. Keep the same serialization and protocol in
both runs. Regenerate references that used PyTorch display strings before this
fix. They could omit changed elements in the middle of a large tensor.

Dense PyTorch tensors are read in logical order, including their shape, dtype
and bytes. Recording a CUDA tensor synchronizes a host copy. Unsupported values
such as sparse tensors and NumPy object arrays raise an error. Supply explicit
numeric fields for these. Use string or integer keys for dictionaries.

Keep environments warm across episodes in process memory and emit cryptographic digests so any acceleration change can be audited with `robosched audit-pairs --require-trajectory`:

```python
from robosched import EpisodeContext, run_worker_loop
from robosched.serving import MicroBatchPolicyClient

CLIENT = None
ENV_CACHE = {}

def setup():
    global CLIENT
    CLIENT = MicroBatchPolicyClient("/tmp/vla.sock")

def load_ckpt(_ckpt_id: str, ckpt_path: str | None) -> None:
    if ckpt_path:
        CLIENT.reload_checkpoint(ckpt_path)

def eval_episode(ctx: EpisodeContext) -> dict:
    env = get_or_reset_warm_env(ENV_CACHE, ctx.task, ctx.episode)
    digest = ctx.trajectory_digest()
    obs = env.reset_for_episode(ctx.episode)
    limit = ctx.max_steps or 300
    digest.record_state(obs["state"])
    steps = 0
    while steps < limit:
        if ctx.is_cancelled():
            return {"success": False, "steps": max(1, steps), "cancelled": True}
        digest.record_input(obs["rgb"], obs["state"], obs["lang"])
        resp = CLIENT.act(
            {"instruction": obs["lang"], "episode_id": ctx.item_id, "step": steps},
            frames={"rgb": obs["rgb"]},
            expected_checkpoint=ctx.checkpoint,
        )
        action_chunk = resp["action"][:limit - steps]
        if len(action_chunk) == 0:
            raise ValueError("Empty action chunk")
        for j, sub_action in enumerate(action_chunk):
            digest.record_action(sub_action)
            obs, reward, done = env.step(sub_action, render=j + 1 == len(action_chunk))
            steps += 1
            digest.record_state(obs["state"], reward, done)
            if done:
                return {"success": bool(env.check_success()), "steps": steps, "metadata": digest.to_metadata()}
        ctx.report_progress(steps, max_steps=limit)
    return {"success": False, "steps": steps, "metadata": digest.to_metadata()}

if __name__ == "__main__":
    run_worker_loop(eval_episode, load_ckpt_fn=load_ckpt, setup_fn=setup)
```

### 2. Serve Any Batched VLA Policy with Length-Exact SIPB

Use `serve_policy` over local Unix domain sockets and POSIX shared memory. For decoder-only VLM backbones sensitive to sequence padding, supply `bucket_key_fn` (for example keying on prompt token count or task name) so only equal-length queries share a canonical-$B^*$ batch with zero pad tokens:

```python
from robosched.serving import serve_policy

server = serve_policy(
    my_vla_act_batch,
    socket_path="/tmp/vla.sock",
    max_batch_size=12,
    max_wait_ms=15.0,
    reload_fn=my_hot_reload_fn,
    bucket_key_fn=lambda obs: token_length(obs["instruction"]),
    initial_checkpoint="/path/to/init_ckpt",
)
```

### 3. Size Worker Concurrency $K$ to Match Your Simulator's Rendering Architecture

- **Decoupled CPU-rendered simulators (MuJoCo/OSMesa, PyBullet, or dedicated render GPUs)**: Oversubscribe workers per GPU according to $K^*(B^*, g) = \lceil g B^* (1 + T_{\text{sim}} / L_{\text{cyc}}(B^*)) \rceil$ (`plan_sipb_pipeline`). Because rendering runs off the policy GPU, pushing $K$ to 16 to 20 per GPU saturates $B^* = 8$ to $12$ and yields 2.8x to 3.8x single-GPU serving speedups with lower VRAM than multi-replica serving.
- **GPU-co-resident rendered simulators (SAPIEN 3 / Vulkan + cuRobo sharing the policy GPU)**: Prioritize warm asset/shader cache reuse (`close_env(clear_cache=False)`) and chunk-boundary rendering (`get_obs()` only on replan steps), and keep per-GPU $K$ moderate (`K = 4` to `8`) so simulator Vulkan kernels do not contend with policy CUDA kernels. When multiple GPUs are available, splitting simulator rendering and policy inference onto separate devices restores the decoupled SIPB regime.
- **Verify Equivalence After Every Optimization**: Always compare candidate runs against a full reference run with:

```bash
robosched audit-pairs --require-trajectory runs/reference runs/candidate
```
