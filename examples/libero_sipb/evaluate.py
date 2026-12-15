"""One GR00T checkpoint, all 40 LIBERO tasks, and an optional independent rerun.

Use a trusted local installation. Only the policy process needs GR00T. Run
with --inspect DIR to check saved evidence without a GPU or model files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import bench
import sequence
from compare import read_run, require
from robosched.cli.pairs import audit_pairs, audit_selection
from robosched.core.assets import encode
from robosched.core.spotcheck import decode_rank, sample_ranks, zero_upper

GROUPS = tuple((s, i) for s in bench.HORIZONS for i in range(10))
PROFILES = {
    "portable": ("stock", "serial", "original"),
    "overlap": ("fused", "ahead", "dense"),
    "direct": ("fused", "serial", "direct"),
    "direct-ahead": ("fused", "ahead", "direct"),
}


def primary(size, workers, profile, separate, threads):
    require(type(size) is int and 1 <= size <= 50 and type(separate) is bool
            and profile in PROFILES, "Invalid evaluation profile")
    control, stage, layout = PROFILES[profile]
    return dict(name="primary", scheduler="capacity", simulation="optimized", workers=workers,
                suite="libero_all", tasks="0-9", episode_start=0, episodes=size, lp_threads=threads,
                mesh_passes="separate" if separate else "combined", controller=control,
                input_stage=stage, input_layout=layout)


def rerun(size, quota, workers, ranks):
    require(type(quota) is int and 0 <= quota <= size and type(ranks) is list, "Invalid rerun quota")
    sample = 0 < quota < size
    require(len(ranks) == (len(GROUPS) if sample else 0), "Unexpected number of subset ranks")
    if not quota:
        return None
    job = dict(name="reference", scheduler="split", simulation="fresh", workers=workers, lp_threads=2,
               mesh_passes="combined", controller="stock", input_stage="serial", input_layout="original")
    if sample:
        job["selection"] = [[suite, task, i] for (suite, task), rank in zip(GROUPS, ranks)
                            for i in decode_rank(size, quota, rank)]
    else:
        job.update(suite="libero_all", tasks="0-9", episode_start=0, episodes=size)
    return job


def seal(path):
    """Bind the draw to the completed primary trial, including raw trajectory digests."""
    cfg, folder, q, _ = read_run(path)
    require(audit_pairs(folder, folder)["trajectory_verified"], "Primary evidence missing")
    files = [path / name for name in ("assets.json", "settings.json", "stats.json", "timing.json")]
    files.extend(folder / name for name in ("manifest.json", "completed.jsonl", "summary.json"))
    files.append(path.with_suffix(".wall"))
    return hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in files)).hexdigest()


def report(out):
    path = out / "run"
    jobs, program = sequence.inspect(path)
    require(program["loads"] == 1 and not program["restart"], "Expected one resident checkpoint")
    draw = json.loads((out / "draw.json").read_bytes())
    size, quota, workers = draw["size"], draw["quota"], draw["workers"]
    first = path / "primary"
    require(draw["primary"] == seal(first), "Primary results changed after selection")
    plan = [primary(size, workers, draw["profile"], draw["separate"], draw["threads"])]
    reference = rerun(size, quota, workers, draw["ranks"])
    if reference:
        plan.append(reference)
    require(plan == jobs and program["episodes"] == (size+quota)*len(GROUPS), "Unexpected job selection")
    cfg, folder, q, row = read_run(first)
    proto = cfg["protocol"]
    require(len(q) == size*len(GROUPS) and proto.get("tensor_audit") == "canonical-cpu-sha256-v1"
            and proto.get("exchange_audit") == "bidirectional-sha256-v1"
            and proto.get("action_record") == "float32-le-libero-v1"
            and proto.get("assets_sha256") and proto["adapter"] == "native"
            and (proto["B"], proto["L"], proto["horizon"]) == (8, 160, 8), "Unexpected GR00T protocol")
    proof = dict(scope="none", trajectory_verified=False, selection_verified=False,
                 unobserved=len(q), trajectory_pairs=0)
    if reference:
        ref = path / "reference"
        cfg2, second, selected, _ = read_run(ref)
        require(cfg2["protocol"] == proto and cfg["cpus"] == cfg2["cpus"]
                and cfg["runtime"] == cfg2["runtime"], "Reference protocol or hardware changed")
        proof = audit_selection(folder, second)
        require(proof["trajectory_pairs"] == len(selected) == quota*len(GROUPS)
                and proof["protocol_ids_match"], "Unpaired rerun")
        proof["query_count_changes"] = sorted(k for k, n in selected.items() if q[k] != n)
        if proof["query_count_changes"]:
            proof.update(selection_verified=False, trajectory_verified=False)
        if proof["scope"] == "selection" and proof["selection_verified"]:
            proof.update(conditional_upper_count_95=zero_upper(len(GROUPS), size, quota),
                         assumption="Independent uniform draws per task and fixed potential discrepancies. "
                                    "Unseen trajectories have not been checked.")
    suites = {s: dict(episodes=0, successes=0, steps=0) for s in bench.HORIZONS}
    items = json.loads((folder/"manifest.json").read_bytes())["items"]
    lookup = {spec["item_id"]: spec["suite_id"] for spec in items}
    for line in (folder/"completed.jsonl").read_bytes().splitlines():
        entry = json.loads(line)
        rec = entry["result"]["records"][0]
        part = suites[lookup[entry["item_id"]]]
        part["episodes"] += 1
        part["successes"] += int(rec["success"])
        part["steps"] += rec["steps"]
    require(all(v["episodes"] == size*10 for v in suites.values()), "Unbalanced primary coverage")
    return dict(format="libero-check-v1", episodes=len(q), successes=sum(v["successes"] for v in suites.values()),
                primary_seconds=row["seconds"], program_seconds=program["seconds"],
                primary_queries=sum(q.values()), primary_calls=row["calls"], primary_fill=sum(q.values()) /
                (row["calls"]*proto["B"]), suites=suites, checks=proof,
                assets=proto["assets_sha256"], primary_digest=draw["primary"],
                reference_digest=seal(path/"reference") if reference else None)


def setup(args):
    from replay import simulation_assets

    require(sys.platform == "linux", "Run on Linux with OSMesa")
    require(args.gpu is not None and args.gpu >= 0, "Specify the physical --gpu index")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    require(mask is None or str(args.gpu) in mask.split(","),
            "The requested physical index must be available in CUDA_VISIBLE_DEVICES")
    config = os.environ.get("LIBERO_CONFIG_PATH")
    require(config and (Path(config)/"config.yaml").is_file(), "Set LIBERO_CONFIG_PATH to the config directory")
    require(args.policy_python and args.policy_python.is_file() and os.access(args.policy_python, os.X_OK),
            "Select an executable --policy-python")
    require(args.checkpoint and args.checkpoint.exists(), "Select a trusted local --checkpoint")
    require(args.backbone and args.backbone.is_dir(), "Supply --backbone or GR00T_QWEN3_BACKBONE_PATH")
    for name in ("LIBERO_CONFIG_PATH", "GR00T_REPO_PATH", "ROBOSCOPE_KIT_SRC"):
        if name in os.environ:
            os.environ[name] = str(Path(os.environ[name]).absolute())
    paths = [str(Path(v).absolute()) for v in os.environ.get("PYTHONPATH", "").split(os.pathsep) if v]
    os.environ.update(PYTHONPATH=os.pathsep.join(paths), GR00T_QWEN3_BACKBONE_PATH=str(args.backbone.absolute()),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      PYTHONDONTWRITEBYTECODE="1", NO_ALBUMENTATIONS_UPDATE="1",
                      PYOPENGL_PLATFORM="osmesa", MUJOCO_GL="osmesa", CUDA_VISIBLE_DEVICES="")
    assets = simulation_assets(bench.HORIZONS)
    assets["backbone"] = args.backbone.absolute()
    common = ["--adapter", "native", "--checkpoints", str(args.checkpoint.absolute()),
              "--policy-python", str(args.policy_python.absolute()), "--gpu", str(args.gpu),
              "--batch", "8", "--length", "160", "--seed", str(args.seed), "--revision", "local-content-v1",
              "--wait-ms", "70", "--adaptive-wait", "--startup-timeout-s", "900",
              "--record-actions", "--audit-model-inputs", "--fingerprint-assets"]
    for key, item in sorted(assets.items()):
        common.extend(["--asset", f"{key}={item.absolute()}"])
    if args.pass_library:
        common.extend(["--pass-library", str(args.pass_library.resolve(strict=True))])
    return common


def execute(args):
    require(args.out is not None, "Choose a new --out directory")
    out = args.out.absolute()
    size = args.episodes
    quota = size if args.verify == "all" else int(args.verify)
    require(0 <= quota <= size, "Rerun quota must be between zero and episodes per task")
    options = dict(size=size, workers=args.workers, profile=args.profile,
                   separate=bool(args.pass_library), threads=args.lp_threads)
    first = primary(**options)
    sequence.validate([first])
    common = setup(args)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    previous = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="rs-check-") as temp:
        # Some upstream releases look up the backbone by its original relative name.
        folder = Path(temp) / "nvidia"
        folder.mkdir()
        (folder / "Cosmos-Reason2-2B").symlink_to(args.backbone.absolute(), target_is_directory=True)
        os.chdir(temp)
        try:
            with sequence.program(out / "run", common) as submit:
                digest = seal(submit(first))
                ranks = sample_ranks(len(GROUPS), size, quota) if 0 < quota < size else []
                draw = dict(**options, primary=digest, quota=quota, ranks=ranks)
                (out / "draw.json").write_bytes(encode(draw))
                repeat = rerun(size, quota, args.workers, ranks)
                if repeat:
                    submit(repeat)
        finally:
            os.chdir(previous)
    (out / "run.wall").write_text(f"{time.monotonic() - started:.9f}\n")
    data = report(out)
    (out / "result.json").write_bytes(encode(data))
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inspect", type=Path, help="Check an existing output directory, offline")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--policy-python", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--backbone", type=Path, default=os.environ.get("GR00T_QWEN3_BACKBONE_PATH"))
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--episodes", type=int, default=50, help="Initial states per task, starting at zero")
    ap.add_argument("--seed", type=int, default=97)
    ap.add_argument("--verify", default="all", help="Fresh reruns per task after the primary trial, all by default")
    ap.add_argument("--profile", choices=PROFILES, default="portable",
                    help="Direct modes compile a CPU pixel packer with cc on the policy host")
    ap.add_argument("--lp-threads", type=int, default=2)
    ap.add_argument("--pass-library", type=Path, help="Optional trusted draw.so from mesa/build.py")
    args = ap.parse_args()
    if args.inspect:
        data = report(args.inspect)
        require(encode(data) == (args.inspect / "result.json").read_bytes(), "Saved report changed")
    else:
        data = execute(args)
    print(json.dumps(data, indent=2, allow_nan=False))
    if data["checks"]["scope"] != "none" and not data["checks"]["selection_verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
