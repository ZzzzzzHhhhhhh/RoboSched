# Agent tools

Start in the repository root with Python 3.10 or newer. Run `python -m pip install -e .` and `python examples/agents/quickstart.py` for an offline example. The [adapter contract](../../docs/agent_sessions.md) also applies to your own tools. These adapters exercise real local browser and physics processes. Their small menus deliberately restrict what a policy can do.

## Browser only

Use a trusted [Farama MiniWoB++](https://github.com/Farama-Foundation/miniwob-plusplus) checkout. The following revision was used for the local tasks. The adapters restrict page requests to files under the checkout's HTML directory and create a new context per job. They are designed for these pages, without arbitrary third-party websites, user profiles or credentials.

```bash
python -m pip install playwright==1.55.0
python -m playwright install chromium
git clone https://github.com/Farama-Foundation/miniwob-plusplus.git /tmp/miniwob-plusplus
git -C /tmp/miniwob-plusplus checkout 63ef788082fc5f51bd8f134ff8135831f6621457
HTML=/tmp/miniwob-plusplus/miniwob/html
python examples/agents/browser_demo.py "$HTML" --seeds 2
python examples/agents/browser_demo.py "$HTML" --moving --seeds 3
```

The default browser policy uses deterministic rules. For the moving page it selects the first visible target. For a local model, add `--checkpoint "$WEIGHTS" --model-python "$MODEL_PYTHON"` and assign one GPU. The model receives a raster and a list of visible candidates. It compares the next-token logits of candidate letters. This does not test unconstrained generation.

The seven static tasks use a revision observer and compare the visible UI before dispatching a DOM click. The dynamic [moving-items task](https://raw.githubusercontent.com/Farama-Foundation/miniwob-plusplus/63ef788082fc5f51bd8f134ff8135831f6621457/miniwob/html/miniwob/moving-items.html) snapshots the SVG and visible centers together. It sends a synthetic mouse event only when the original screen point still hits the selected circle. The target position cannot be updated at commit. Rejected attempts can request a new view. Page clocks and scoring are unchanged. The moving page is meant for comparing useful work over time. Its traces depend on elapsed time and scheduling.

## One decision service for two kinds of sessions

`mixed.py` runs the seven browser tasks alongside three [Fetch simulations](https://robotics.farama.org/envs/fetch/). Linux with the OSMesa library, local assets and one visible CUDA GPU were used. Keep the simulator and model in separate environments. Only the child processes require the additional dependencies.

- `FETCH_PYTHON` points to a Python with Gymnasium 1.2.2, Gymnasium-Robotics 1.4.1, MuJoCo 3.3.0, NumPy 1.26.4 and Pillow. Optional `--fetch-path` adds a directory of installed packages only to the simulator. The optional early renderer initialization in `prepare`, `reuse`, `local`, `open` and `fixed` uses a private Gymnasium 1.2.2 hook. Revalidate that hook after an upgrade.
- `MODEL_PYTHON` points to a Python with a compatible GPU build of PyTorch, Transformers and Pillow. The measured setup used PyTorch 2.7.1+cu128 and Transformers 4.57.6. `WEIGHTS` is a local [Qwen3-VL-2B-Instruct snapshot](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203). Model loading is offline. Different numerical stacks can produce different scores.
- `HTML` points to the directory from the browser example. `OUT` must be a new directory. The script does not overwrite a previous run.

```bash
python examples/agents/mixed.py "$OUT" \
  --html "$HTML" --model-python "$MODEL_PYTHON" --checkpoint "$WEIGHTS" \
  --fetch-python "$FETCH_PYTHON" --cases 2 --arms serial eager reuse local fixed
```

One case contains three robot sessions and seven browser sessions. Each Fetch session uses exactly 50 control steps. Every ten steps the policy receives an image, the public hand and target positions and the block position when present. It chooses a named tool. An unchanged controller maps that tool to simulated controls. Success uses the last step's `is_success`. It is possible to succeed on reaching and fail frequently on manipulation. This is a runtime example with structured inputs.

`serial` and `eager` create fresh simulators. `adaptive` also caps the number of active simulation sessions and adjusts read timing. `prepare` moves renderer initialization into private setup. `reuse` adds a seeded reset with a matching idle process when available. `local` adds bounded reordering. `open` and `fixed` retain that setup and use immediate and two-in-flight reads respectively. `reset`, `affinity`, `bounded` and `planned` allow isolated comparisons without early renderer setup. Reuse is opt-in. A matching name alone never proves that a reset is correct.

`startup.json` is a separate warmup. All block files include session receipts, model input and score digests, tool logs and the original raw page rewards. `wall_ns` includes the simulator pool from creation to shutdown. Browser and model startup are printed separately. Inspect `reports.results` for missing or incomplete outcomes. Compare the entire set of input keys and per-attempt receipts before interpreting time differences. A timed page's discounted reward can differ even when its clicks and raw score match.

## Existing robot tool harness

[HexaShell](https://github.com/HexaFuture/HexaShell) users can supply the existing LIBERO-PRO Python and environment to `hexashell_sim.simulators`. `robot_job` accepts an async callback with the instruction, the selected PNGs as base64, the tool index and the previous tool's duration in simulation steps. The callback returns a typed simulated tool request. See `hex_server.py` for the accepted fields. This process does not run agent code or control physical devices.

Both warm reuse and observation caching default to off. Use them only in the tested private simulator configuration. A read-only probe can retain the prior view if the step and integration state are unchanged. A fresh environment is still required when compatibility, reset equivalence or the absence of external mutations is uncertain. Verify state, sensors, actions, tool logs and terminal outcomes across the entire workload.
