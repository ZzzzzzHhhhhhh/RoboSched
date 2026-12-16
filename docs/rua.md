# Running a paired RUA evaluation

Keep the task list, seeds, model, prompts, skills, rendering backend, decision and control budgets, GPU assignment and gateway limits fixed across runs. Allocate a fresh output directory for each arm. The commands below evaluate two validation tasks with two seeds each.

## Prerequisites

Use Python 3.10 or newer and install RoboSched with `python -m pip install -e '.[rua]'`. The extra supplies NumPy and Pillow for image comparisons. The runner needs Linux, a working [HexaShell 1.5 installation](https://github.com/HexaFuture/HexaShell/tree/7988c6a321778d7b22c32c79ce22443964425926), the LIBERO-PRO assets and two Python environments configured according to HexaShell. The coordinator checks the hash of the tested upstream pool before launching it. Simulator and agent subprocesses keep using the upstream code.

Export the host's existing HexaShell settings. Both interpreter paths must be absolute. Preserve any additional site-specific setup. The example below assumes the tested host layout. Its `HEXASHELL_LIBERO_ENV` contains the simulator's environment variables.

```bash
export PYTHONPATH="/absolute/path/to/HexaShell${PYTHONPATH:+:$PYTHONPATH}"
export HEXASHELL_PYTHON=/absolute/path/to/agent/bin/python
export HEXASHELL_LIBERO_PYTHON=/absolute/path/to/libero/bin/python
export HEXASHELL_LIBERO_ENV=/absolute/path/to/libero.env
export SPACING=0
LIST=examples/rua/libero-validation.todo
```

The input consists of one `libero TASK SEED [ATTEMPT]` per line. Use canonical decimal integers and unique task/seed pairs. An attempt number is optional. Planning rejects invalid tasks and duplicate result keys. It never reads recorded runtimes or scores.

| Order | Initial choice when a slot has no matching task |
|---|---|
| `native` | Follow the input list. This is the run default. |
| `budget` | Start larger published step budgets first. |
| `spread` | Offer one seed per task before the second seed of any task, ordered by descending step budget within each round. |

The original pool still prefers its most recent task when the slot becomes free. A different slot can take a waiting seed if its own work runs out. The initial order does not guarantee a specific slot assignment.

## Measure the cost of opening a scene

`--probe-open` selects the upstream empty ScriptGateway, sets the turn limit to zero and disables SAM 3. The simulator loads the scene, takes both starting pictures and closes it. The output is marked as an opening probe and has no success score. The example uses CPU rendering with OSMesa installed. It makes no model requests.

```bash
robosched rua run "$LIST" runs/base --probe-open --osmesa --slots 0,0 --poll 5
robosched rua run "$LIST" runs/fast --probe-open --osmesa --slots 0,0 --poll 0.05
robosched rua run "$LIST" runs/spread --probe-open --osmesa --slots 0,0 --poll 0.05 --order spread
robosched rua compare runs/base runs/fast runs/spread --out openings.json --strict
```

Use `--poll 5` for the unmodified upstream loop. The default 0.05 seconds changes only the pool's wait between scheduling checks. `SPACING` is a separate minimum interval between launches. The experiment set it to zero in all arms after checking host capacity. Retain the interval your host needs. `--osmesa` selects single-threaded software rendering on the simulator side and disables the pool's GPU probe for that mode.

## Run the configured model

These commands start real model requests. Have the provider quota in place before launching them. Export `HEXASHELL_API_BASE`, `HEXASHELL_API_KEY_FILE`, `HEXASHELL_MODEL` and `HEXASHELL_SAM3_URL` through your existing configuration. Each entry in `--slots` names a GPU for one simulator. `--live` bounds active episodes. The gateway enforces request concurrency, tokens and total spend separately. The CLI does not impose a monetary limit. `--one-attempt` disables episode relisting. Retries within a model call can still consume quota.

```bash
export HEXASHELL_SKILLS=0
robosched rua run "$LIST" runs/reference --slots 0,0 --live 2 --poll 5 --one-attempt
robosched rua run "$LIST" runs/candidate --slots 0,0 --live 2 --poll 0.05 --order spread --one-attempt
robosched rua compare runs/reference runs/candidate --out paired.json
```

The runner saves the original and scheduled lists, configuration, wall time, native pool logs and per-episode records. It refuses to overwrite an existing run. The upstream pause file is `logs/rua.pause` under the output directory. On interruption, inspect `logs/rua.todo` for returned work. Preserve all attempts. The paired audit requires a unique result for every task and seed.

## Read the audit

The command checks task identity, model settings, initial state and prompt before comparing images, generated cells, tool counts, recorded control states and verdicts. It compares the state fields that HexaShell records. Those fields do not cover all simulator internals. A different generated program or image makes an equal-work speed comparison questionable. The report contains hashes, counts and pixel differences. In strict mode any differing pair returns a nonzero exit code.

A gateway interruption normally fails the comparison. Add `--diagnostic` to retain the partial record with a null score and no completed-batch throughput. The diagnostic command still exits nonzero. Keep any later continuation separate.

## Measurements

On 16 December 2026, three interleaved runs per configuration used six CPU cores, two simulator slots and OSMesa. The four validation cases were identical across all nine runs. All 32 comparisons to the first run matched on both starting images, task cards and recorded initial states.

| Opening probe, seconds per list | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| Upstream loop | 25.38 | 25.44 | 25.42 | 25.42 |
| Faster polling | 11.81 | 14.57 | 12.02 | 12.02 |
| Faster polling and spread | 8.54 | 10.56 | 8.45 | 8.54 |

The live comparison used one shared A100, two EGL simulators, a fresh SAM 3 service per arm and GPT-6.2-Astra with high reasoning, no skills, 40 replies and a 7,200-second episode budget. The project relay allowed two concurrent requests and up to 32 attempts per arm. The reference succeeded in four cases in 105.5 seconds with 22 requests. The candidate reached its limit after 115.5 seconds with two successes, one control-budget failure and one interrupted case. Reconstructing the interrupted session and continuing it with three more requests succeeded. This continuation counts toward cost only and provides no paired wall time.

The largest divergence occurred on the drawer task at seed 16. The first model input was byte-identical, yet the reference succeeded in five replies and the candidate exhausted 300 steps after fourteen. One of eight starting images also differed on another case. No effect on success or end-to-end speed can be attributed to the scheduler from this sample. A larger comparison needs repeated native runs, an equally tuned parallel baseline and explicit accounting for incomplete cases.
