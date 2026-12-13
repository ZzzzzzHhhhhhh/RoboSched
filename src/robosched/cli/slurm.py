"""Slurm `sbatch` multi-node job generator (`robosched slurm`).

Generates a self-contained, production-ready Slurm batch script launching one
Coordinator on rank 0 (with live Web Dashboard + HTTP/1.1 Keep-Alive) and one
NodeAgent per allocated GPU across all Slurm nodes via `srun`.
"""

from __future__ import annotations

from pathlib import Path


def generate_slurm_script(
    *,
    job_name: str = "robosched-eval",
    partition: str = "gpu",
    nodes: int = 2,
    gpus_per_node: int = 8,
    cpus_per_gpu: int = 8,
    time_limit: str = "02:00:00",
    backend: str = "persistent-cmd",
    policy: str = "cost_aware_rebalance",
    output_dir: str = "runs/slurm_eval",
    concurrency: int = 8,
    port: int = 19450,
    tasks: str = "task0,task1,task2,task3",
    episodes: int = 50,
    cmd: str = "python worker.py",
    benchmark: str = "libero",
    suite: str = "libero_goal",
    runtime: str | None = None,
    checkpoint: str | None = None,
    policy_cmd: str | None = None,
    elastic_gpu: bool = True,
    budget_mode: str = "exact",
    speculative_mode: str = "seed_coupled",
    python_exec: str = "python3",
) -> str:
    """Return a ready-to-submit Slurm `sbatch` shell script string."""
    if policy == "worker_affinity" and backend not in ("roboscope", "persistent-cmd"):
        raise ValueError("worker_affinity requires RoboScope Kit or persistent-cmd workers")
    total_gpus = nodes * gpus_per_node
    cpus_per_node = gpus_per_node * cpus_per_gpu
    elastic_flag = "--elastic-gpu " if elastic_gpu else ""

    if backend == "roboscope":
        rt = runtime or "/path/to/roboscope/runtimes/libero"
        ck = checkpoint or "/path/to/checkpoint"
        pc = policy_cmd or "python policy_server.py"
        coord_backend = (
            f"--backend roboscope --benchmark {benchmark} --suite {suite} "
            f"--episodes {episodes} --runtime {rt}"
        )
        agent_backend = (
            f"--backend roboscope --benchmark {benchmark} --suite {suite} "
            f"--episodes {episodes} --runtime {rt} --checkpoint {ck} "
            f"--policy-cmd '{pc}' --eval-mode fast"
        )
    else:
        coord_backend = (
            f"--backend {backend} --tasks '{tasks}' --episodes {episodes} "
            f"--cmd '{cmd}'"
        )
        agent_backend = f"--backend {backend} --cmd '{cmd}'"

    return f"""#!/usr/bin/env bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node={gpus_per_node}
#SBATCH --cpus-per-task={cpus_per_node}
#SBATCH --time={time_limit}
#SBATCH --output={output_dir}/slurm-%j.out

set -euo pipefail

ROBOSCHED_PY="{python_exec}"
OUT_DIR="{output_dir}"
SCRATCH_ROOT="${{SLURM_TMPDIR:-/tmp}}/robosched_${{SLURM_JOB_ID:-local}}"
mkdir -p "$OUT_DIR"

COORD_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
COORD_PORT={port}
AUTH_TOKEN=$(openssl rand -hex 12 2>/dev/null || python3 -c "import secrets; print(secrets.token_hex(12))")
EXPECTED_NODES={total_gpus}

echo "[robosched-slurm] Coordinator: http://${{COORD_HOST}}:${{COORD_PORT}}/?token=${{AUTH_TOKEN}}"
echo "[robosched-slurm] Nodes={nodes} x {gpus_per_node} GPUs = ${{EXPECTED_NODES}} agents"

# 1. Start Coordinator on head node (with live HTTP/1.1 Keep-Alive + Web Dashboard)
srun --nodes=1 --ntasks=1 --nodelist="$COORD_HOST" --exclusive \\
  "$ROBOSCHED_PY" -m robosched.runtime.coordinator_cli \\
    --host 0.0.0.0 --port "$COORD_PORT" \\
    --policy {policy} --pilot-mode streaming --start-mode async \\
    --speculative-mode {speculative_mode} --budget-mode {budget_mode} \\
    --expected-nodes "$EXPECTED_NODES" --auth-token "$AUTH_TOKEN" \\
    {coord_backend} \\
    --output-dir "$OUT_DIR" \\
  > "$OUT_DIR/coordinator.log" 2>&1 &
COORD_PID=$!

# Wait for Coordinator /health
for i in $(seq 1 60); do
  if curl -sf -H "Authorization: Bearer ${{AUTH_TOKEN}}" \\
      "http://${{COORD_HOST}}:${{COORD_PORT}}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

# 2. Launch 1 NodeAgent per GPU across all allocated Slurm nodes
srun --nodes={nodes} --ntasks={nodes} --ntasks-per-node=1 bash -c '
  set -euo pipefail
  NODE_IDX="${{SLURM_NODEID:-0}}"
  PIDS=()
  for g in $(seq 0 $(({gpus_per_node} - 1))); do
    NID="n${{NODE_IDX}}_g${{g}}"
    BP=$((17200 + g * 20))
    "'"$ROBOSCHED_PY"'" -m robosched.runtime.agent \\
      --node-id "$NID" \\
      --coordinator-url "http://'"${{COORD_HOST}}"':'"${{COORD_PORT}}"'" \\
      --auth-token "'"${{AUTH_TOKEN}}"'" \\
      --gpu-device "$g" --concurrency {concurrency} --replicas 1 --base-port "$BP" \\
      {elastic_flag}{agent_backend} \\
      --local-scratch "'"${{SCRATCH_ROOT}}"'/$NID" \\
      > "'"${{OUT_DIR}}"'/${{NID}}.log" 2>&1 &
    PIDS+=("$!")
  done
  for p in "${{PIDS[@]}}"; do wait "$p"; done
'

wait "$COORD_PID"
"$ROBOSCHED_PY" -m robosched.cli.main analyze "$OUT_DIR"
"""


def write_slurm_script(out_path: Path | None, script: str) -> None:
    if out_path is None:
        print(script)
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(script, encoding="utf-8")
    out_path.chmod(0o755)
    print(f"Wrote executable Slurm job script to {out_path}")
