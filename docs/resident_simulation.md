# Sequential evaluation with a warm simulator pool

Use this mode when the next evaluation must wait for the current one. For independent requests with distinct episode identities, [bundle.py](../examples/libero_sipb/bundle.py) can also remove the wait between them.

## One session

[sequence.py](../examples/libero_sipb/sequence.py) accepts a JSON list of jobs. A common checkpoint, seed, model settings and device assignment apply to every job.

```json
[
  {"name":"first", "partition":"libero_object", "episode_start":0, "episodes":2},
  {"name":"next", "partition":"libero_object", "episode_start":2, "episodes":2},
  {"name":"repeat", "partition":"libero_object", "episode_start":0, "episodes":2}
]
```

Configure the [policy and simulator environments](../examples/libero_sipb/README.md) first. In Bash, set `SIM` and `POLICY` to the two Python executables and `CHECKPOINT` to one compatible GR00T directory. Start with empty output paths.

```bash
common=(--policy-python "$POLICY" --adapter native --checkpoints "$CHECKPOINT"
        --suite libero_all --revision libero-local --gpu 0 --batch 8 --length 160
        --seed 97 --workers 12 --scheduler capacity --simulation optimized
        --fingerprint-assets --adaptive-wait --wait-ms 70)
seq=examples/libero_sipb/sequence.py
/usr/bin/time -f '%e %U %S %M' -o ref.wall "$SIM" "$seq" \
  --out ref --plan plan.json -- "${common[@]}"
/usr/bin/time -f '%e %U %S %M' -o kept.wall "$SIM" "$seq" \
  --out kept --plan plan.json --keep-sim -- "${common[@]}"
"$SIM" "$seq" --compare ref kept --include-simulation
```

Both programs load the model once. Add the same `--asset name=PATH` flags to both for benchmark files, external processors, tokenizers and backbones. The asset check covers the checkpoint and only the additional paths you specify. The reference starts a new simulation process pool for each job. The candidate preserves one private process per slot, a bounded per-worker LRU cache, the read-only initial states and compatible dormant layouts. Repeated trials run again. Nothing caches actions or success labels.

## Decide what to run next

The synchronous Python interface yields a function which returns the completed job's output directory. Use it from one thread. For example, this code counts finished requests in the first job before constructing the second one.

```python
import json
from sequence import program  # Add examples/libero_sipb and src to PYTHONPATH.

with program("inspection", common, keep_sim=True) as submit:
    result = submit(dict(name="first", partition="libero_goal", episodes=2))
    timing = json.loads((result / "timing.json").read_text())
    print("Policy requests", timing["queries"])
    submit(dict(name="followup", selection=[["libero_goal", 0, 3], ["libero_10", 4, 9]]))
```

Here `common` is the same list of strings as in the shell example. Time spent in the caller between submissions counts towards the whole program. A failed launch invalidates the session. Errors never publish a shorter completed program. A repeated episode may appear across submissions. Within a job each identity must be unique. If the next selection depends on the result, report that sampling design separately from a fixed-manifest accuracy estimate.

## Scope and checks

* Linux, OSMesa, `--fingerprint-assets`, one immutable checkpoint with a shared execution pipeline, imports or layouts preload, and clean episode reset. Use the same worker count, CPU set, catalog, GPU set and simulation switches throughout. `libero_all` loads all four suites once even for subset jobs. Use a single suite when that is the only one installed.
* Each worker attaches fresh pipes, a new policy connection and a new scratch and cancellation directory at the job boundary. It rejects the wrong job tag or worker ID and watches the parent for shutdown. Episode reset, constructor seed, simulator restoration and policy input checks remain active. A partially closed pipe or lost process invalidates the job.
* A worker reports which environments are still available when it finishes a job. Only namespaced suite and group identities are offered as optional placement hints at the next registration. These cannot issue leases, bypass the scheduler or skip a rollout. A large hint set can be omitted.
* `pool.json` records parent setup once, process IDs, CPU time, cache entries and completed job IDs. The comparator checks the process and job identities of individual completions, the matching requests and replies, trajectories and the final process drain. Use the outer timer for setup, inter-job overhead and teardown. Individual job CPU excludes the final destruction of cached objects.
* The service and simulation processes end with the context. Reusing a process across jobs can expose simulator state leaks. Pair each new task family, controller or simulator version against the isolated reference before relying on it.
