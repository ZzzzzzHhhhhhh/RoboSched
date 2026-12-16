# Recheck a real policy rollout with stock LIBERO

A reference and an optimized worker can agree because both have the same bug. Record the real, executed controls once and feed them to a clean `OffScreenRenderEnv`. This checks an entire path, including contact and terminal behavior, independently of the fast worker. It uses CPU replay and no second policy call.

## Reproduce a run

Use the pinned simulation environment and a trusted LIBERO checkout. Set `LIBERO_CONFIG_PATH` and `PYTHONPATH` as in the [adapter instructions](../examples/libero_sipb/README.md). The installed benchmark root must agree with the config. Use GNU time to save the complete process clock next to the run. In Bash the following collects the environment assets for all four suites.

```bash
export PYTHONPATH="$PWD/src:$PWD/examples:$PYTHONPATH"
ex=examples/libero_sipb
assets=(--asset "config=$LIBERO_CONFIG_PATH/config.yaml" --asset "worlds=$LIBERO_ROOT/assets")
for family in libero_goal libero_spatial libero_object libero_10; do
    assets+=(--asset "init-$family=$LIBERO_ROOT/init_files/$family"
             --asset "bddl-$family=$LIBERO_ROOT/bddl_files/$family")
done
# Supply the usual adapter, task and worker flags plus any other model assets.
/usr/bin/time -o trial.wall -f '%e %U %S %M' "$SIM_PY" "$ex/bench.py" \
    --out trial --fingerprint-assets --record-actions "${assets[@]}" "${options[@]}"
"$SIM_PY" "$ex/replay.py" trial --out check --workers 4
"$SIM_PY" "$ex/replay.py" trial --out check --inspect
```

The last line reads saved evidence without a simulator. For a program of several jobs, provide one individual job directory at a time. The same setting can be passed to `sequence.py` after `--`. Recording is off by default. Each executed action costs 28 bytes before base64 encoding. Check access rules before sharing recorded actions.

## Check two rendering paths during a single replay

Use `mesh_replay.py` on a fixed-action recording before trying a new renderer in a live evaluation. It requires a locally compiled and trusted [OSMesa adapter](../examples/libero_sipb/mesa/build.py) and the pinned Panda and LIBERO installation. The library path is supplied by the caller, never read from the recording.

```bash
export PYTHONPATH="$PWD/src:$PWD/examples:$LIBERO_ROOT"
"$SIM_PYTHON" examples/libero_sipb/mesh_replay.py results/job \
    --out results/draw-check --pass-library "$PWD/draw.so" --workers 4 --lp-threads 2
python examples/libero_sipb/mesh_replay.py results/job --out results/draw-check --inspect
```

At each camera sample consumed by the policy, the tool renders the same scene through `separate` and `sampled` inside the same sensor callback. Camera, step and initial state determine which path goes first. This avoids confusing the observation time with a later simulator state. It compares exact RGB bytes, checks the reference path against the original run and records the first differing pixel of each mismatched view. The saved evidence contains counts, timings and hashes. It omits the images and does not invoke the model.

Any differing view or trajectory suppresses timing ratios for the entire comparison and gives an unsuccessful exit status. The tool times paired draws only. A single replay shares initialization, simulation and read-only mesh tables and does not measure a complete rollout speedup. The stock replay above separately checks fresh environments. Neither check replaces a live closed-loop test under the intended scheduling and rendering configuration.

## Scope and limits

* Replay rejects incomplete manifests, nonfinite commands, digest failures, missing declared assets and mismatched local simulator versions. It uses the locally configured assets and checks their contents against the recording. The installed simulator, data and environment must be trusted. This checks consistency, without signing the results or identifying arbitrary source edits to a LIBERO checkout.
* Each episode starts with fresh construction under seed zero, a hard reset under its own initial-state index and the recorded benchmark initial state. The stock API computes camera observations at every step. Comparisons cover exactly the consumed RGB and robot inputs, language, step, transformed socket request, public and integration state bytes, reward, terminal bits, number of actions and success. State checks include the initial sample and all ten settling steps. Results use SHA-256 over ordered streams.
* If the run stops early, its stock replay must stop at the same action with the same success flag. Replay cannot infer what the policy would do after the first differing observation. A match covers these realized paths and these assets. It does not establish equality of unused frames, other action sequences or the official policy wrapper. The replay does not rerun the network, verify unexecuted chunk elements or compare intermediate policy tensors. The optional live exchange and tensor checks cover those separate boundaries.
* Use a separate timer for this validation pass. An experiment that requires stock replay for every evaluation must charge its cost. If the operational protocol uses replay as a release check, disclose that cost separately from timed rollouts. The process pool is CPU only and is replaced periodically. `--lp-threads` controls Mesa software rasterization in the replay independently of the recorded job.
