"""One GR00T checkpoint, all 40 LIBERO tasks, and an optional independent rerun.

Use a trusted local installation. Only the policy process needs GR00T. Run
with --inspect DIR to check saved evidence without a GPU or model files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bench
import sequence
from compare import compare, read_run, require
from robosched.cli.pairs import audit_pairs, audit_selection
from robosched.core.assets import encode
from robosched.core.spotcheck import decode_rank, sample_ranks, zero_upper

GROUPS = tuple((s, i) for s in bench.HORIZONS for i in range(10))
PROFILES = {
    "cached": ("stock", "serial", "original"),
    "portable": ("stock", "serial", "original"),
    "fused": ("fused", "serial", "original"),
    "ahead": ("fused", "ahead", "original"),
    "dense": ("fused", "serial", "dense"),
    "overlap": ("fused", "ahead", "dense"),
    "direct": ("fused", "serial", "direct"),
    "direct-ahead": ("fused", "ahead", "direct"),
    "isolated": ("fused", "ahead", "isolated"),
}


def primary(size, workers, profile, separate, threads, *, scheduler="capacity", worker_nice=None,
            tensor_readers=1):
    require(type(size) is int and 1 <= size <= 50 and type(separate) is bool
            and profile in PROFILES, "Invalid evaluation profile")
    require(scheduler in ("capacity", "split", "fifo", "openings", "occupancy", "priced", "family"),
            "Invalid scheduling rule")
    require(worker_nice is None or type(worker_nice) is int and 0 <= worker_nice <= 19,
            "Expected a simulation nice increment in [0,19]")
    require(type(tensor_readers) is int and 1 <= tensor_readers <= 8, "Expected 1 to 8 tensor readers")
    control, stage, layout = PROFILES[profile]
    require(profile != "cached" or not separate, "Omit --pass-library for the cached control")
    return dict(name="primary", scheduler=scheduler, simulation="cached" if profile == "cached" else "optimized",
                workers=workers,
                **({"worker_nice": worker_nice} if worker_nice is not None else {}),
                **({"tensor_readers": tensor_readers} if tensor_readers > 1 else {}),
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


def evidence(path, folder):
    files = [path / name for name in ("assets.json", "settings.json", "stats.json", "timing.json")]
    files.extend(folder / name for name in ("manifest.json", "completed.jsonl", "summary.json"))
    files.append(path.with_suffix(".wall"))
    return files


def seal(path):
    """Bind the draw to the completed primary trial, including raw trajectory digests."""
    _, folder, _, _ = read_run(path)
    require(audit_pairs(folder, folder)["trajectory_verified"], "Missing trajectory evidence")
    files = evidence(path, folder)
    return hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in files)).hexdigest()


def check_reference(path, size, expected):
    """Require the standalone, original-layout, full-grid fresh job."""
    require(seal(path) == expected, "Saved reference changed")
    cfg, _, q, job = read_run(path)
    args = cfg["args"]
    settings = dict(bench.simulation_settings("fresh", "libero_all"), suite="libero_all",
                    partition=None, tasks="0-9", episode_start=0, episodes=size,
                    controller="stock", input_stage="serial", input_layout="original",
                    mesh_passes="combined", lp_threads=2, render_batch=0, replicas=1,
                    record_actions=True, fingerprint_assets=True, audit_model_inputs=True)
    require(len(q) == len(GROUPS)*size and job["rule"] == "split" and "resident" not in cfg
            and args.get("tensor_readers", 1) == 1
            and "selection" not in args and all(args.get(k) == v for k, v in settings.items()),
            "Require the full fresh reference for this grid")
    return cfg


def source_index(roots, versions):
    """Make an installation-independent list of Python source bytes."""
    trees = {}
    for name, root in sorted(roots.items()):
        require(root.is_dir(), f"Cannot locate the {name} source tree")
        files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(root.rglob("*.py")) if p.is_file()}
        require(files, f"No Python sources in {root}")
        trees[name] = files
    return encode(dict(format="libero-sources-v1", trees=trees, policy=versions))


def software(policy_python):
    from libero import libero
    import robosuite

    for name in ("GR00T_REPO_PATH", "ROBOSCOPE_KIT_SRC"):
        require(os.environ.get(name), f"Set {name} to the installed checkout")
    paths = dict(gr00t=Path(os.environ["GR00T_REPO_PATH"])/"gr00t",
                 kit=Path(os.environ["ROBOSCOPE_KIT_SRC"])/"roboscope_kit",
                 libero=Path(next(iter(libero.__path__))),
                 robosuite=Path(next(iter(robosuite.__path__))))
    script = """
import json, sys
from importlib import metadata
versions = {}
for key in ('numpy', 'accelerate', 'transformers', 'torch', 'torchvision', 'pillow'):
    try:
        versions[key] = metadata.version(key)
    except metadata.PackageNotFoundError:
        versions[key] = None
print(json.dumps(dict(python=sys.version, packages=versions)))
"""
    versions = subprocess.check_output([policy_python, "-B", "-c", script], timeout=60)
    return source_index(paths, json.loads(versions))


def verify_software(out, primary, archived):
    listing = json.loads((primary/"assets.json").read_bytes())["files"]
    # Original, independently paired outputs remain inspectable.
    if "software" not in listing:
        require(not archived and not (out/"sources.json").exists(), "Missing source fingerprint")
        return
    raw = (out/"sources.json").read_bytes()
    require(listing["software"] == {".": [len(raw), hashlib.sha256(raw).hexdigest()]}
            and json.loads(raw).get("format") == "libero-sources-v1", "Saved source fingerprint changed")


def save_reference(previous, out, *, size, seed, gpu, checkpoint):
    """Retain only the validated fresh evidence, never a prior primary or a sampled draw."""
    saved = (previous/"result.json").read_bytes()
    old = json.loads(saved)
    require(old.get("format") == "libero-check-v1" and old.get("reference_digest")
            and old["checks"].get("scope") == "all" and old["checks"].get("trajectory_verified") is True
            and old["episodes"] == size*len(GROUPS), "Need a successful independent full rerun")
    require(encode(report(previous)) == saved, "Previous report differs from its evidence")
    path = previous/"run"/"reference"
    digest = old["reference_digest"]
    cfg = check_reference(path, size, digest)
    require(cfg["protocol"]["seed"] == seed and cfg["args"]["gpu"] == gpu
            and cfg["args"]["checkpoints"] == [str(checkpoint.resolve())],
            "Saved reference has a different seed, GPU or checkpoint")
    require((previous/"sources.json").read_bytes() == (out/"sources.json").read_bytes()
            and cfg["cpus"] == sorted(os.sched_getaffinity(0))
            and cfg["runtime"]["device_uuid"][0], "Software, hardware identity or CPU mask changed")
    current = bench.protocol(argparse.Namespace(**cfg["args"]))
    require(dict(current, assets_sha256=cfg["protocol"]["assets_sha256"]) == cfg["protocol"],
            "Evaluator sources or simulator protocol changed")
    target = out/"archive"/"reference"
    target.mkdir(parents=True, exist_ok=False)
    files = evidence(path, path/"eval"/"continuous__libero_all") + [path/"pool.json"]
    for f in files:
        dest = target.parent / f.relative_to(path.parent)
        dest.parent.mkdir(exist_ok=True, parents=True)
        with f.open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    check_reference(target, size, digest)
    return digest


def report(out):
    path = out / "run"
    jobs, program = sequence.inspect(path)
    require(program["loads"] == 1 and not program["restart"], "Expected one resident checkpoint")
    draw = json.loads((out / "draw.json").read_bytes())
    size, quota, workers = draw["size"], draw["quota"], draw["workers"]
    first = path / "primary"
    require(draw["primary"] == seal(first), "Primary results changed after selection")
    plan = [primary(size, workers, draw["profile"], draw["separate"], draw["threads"],
                    scheduler=draw.get("scheduler", "capacity"), worker_nice=draw.get("worker_nice"),
                    tensor_readers=draw.get("tensor_readers", 1))]
    archived = "archived_reference" in draw
    require(archived == (out/"archive").exists() and (not archived or quota == 0),
            "Archived and new checks cannot be combined")
    reference = rerun(size, quota, workers, draw["ranks"])
    if reference:
        plan.append(reference)
    require(plan == jobs and program["episodes"] == (size+quota)*len(GROUPS), "Unexpected job selection")
    cfg, folder, q, row = read_run(first)
    proto = cfg["protocol"]
    verify_software(out, first, archived)
    require(len(q) == size*len(GROUPS) and proto.get("tensor_audit") == "canonical-cpu-sha256-v1"
            and proto.get("exchange_audit") == "bidirectional-sha256-v1"
            and proto.get("action_record") == "float32-le-libero-v1"
            and proto.get("assets_sha256") and proto["adapter"] == "native"
            and proto["max_steps"] == bench.HORIZONS and proto["settle"] == 10
            and proto["size"] == 224 and proto["rendering"] == "osmesa" and proto["constructor_seed"] == 0
            and proto["reset_target"] == "libero-fresh-instance-hard-reset-v2"
            and proto["state_audit"] == "mjSTATE_INTEGRATION-v1"
            and (proto["B"], proto["L"], proto["horizon"]) == (8, 160, 8), "Unexpected GR00T protocol")
    proof = dict(scope="none", trajectory_verified=False, selection_verified=False,
                 unobserved=len(q), trajectory_pairs=0)
    ref = None
    if reference or archived:
        ref = (out/"archive" if archived else path) / "reference"
        if archived:
            check_reference(ref, size, draw["archived_reference"])
        cfg2, second, selected, _ = read_run(ref)
        require(cfg2["protocol"] == proto and cfg["cpus"] == cfg2["cpus"]
                and cfg["runtime"] == cfg2["runtime"] and cfg["placement"] == cfg2["placement"]
                and cfg["args"]["policy_python"] == cfg2["args"]["policy_python"],
                "Reference protocol or hardware changed")
        proof = audit_selection(folder, second)
        count = size if archived else quota
        require(proof["trajectory_pairs"] == len(selected) == count*len(GROUPS)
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
    return dict(format="libero-archive-v1" if archived else "libero-check-v1",
                **(dict(reference_origin="previous_full_rerun", fresh_episodes_this_run=0) if archived else {}),
                episodes=len(q), successes=sum(v["successes"] for v in suites.values()),
                primary_seconds=row["seconds"], program_seconds=program["seconds"],
                primary_queries=sum(q.values()), primary_calls=row["calls"], primary_fill=sum(q.values()) /
                (row["calls"]*proto["B"]), suites=suites, checks=proof,
                assets=proto["assets_sha256"], primary_digest=draw["primary"],
                reference_digest=seal(ref) if ref else None)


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
              "--record-actions", "--audit-model-inputs", "--fingerprint-assets",
              "--asset-readers", str(args.asset_readers)]
    for key, item in sorted(assets.items()):
        common.extend(["--asset", f"{key}={item.absolute()}"])
    if args.pass_library:
        common.extend(["--pass-library", str(args.pass_library.resolve(strict=True))])
    return common


def execute(args):
    require(args.out is not None, "Choose a new --out directory")
    out = args.out.absolute()
    size = args.episodes
    quota = 0 if args.reference else (size if args.verify == "all" else int(args.verify))
    require(0 <= quota <= size, "Rerun quota must be between zero and episodes per task")
    options = dict(size=size, workers=args.workers, profile=args.profile, scheduler=args.scheduler,
                   tensor_readers=args.tensor_readers,
                   worker_nice=args.worker_nice, separate=bool(args.pass_library), threads=args.lp_threads)
    first = primary(**options)
    sequence.validate([first])
    common = setup(args)
    started = time.monotonic()
    identity = software(args.policy_python)
    out.mkdir(parents=True, exist_ok=False)
    (out/"sources.json").write_bytes(identity)
    common.extend(["--asset", f"software={out/'sources.json'}"])
    if args.reference:
        saved = save_reference(args.reference, out, size=size, seed=args.seed, gpu=args.gpu,
                               checkpoint=args.checkpoint)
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
                if args.reference:
                    draw["archived_reference"] = saved
                (out / "draw.json").write_bytes(encode(draw))
                repeat = rerun(size, quota, args.workers, ranks)
                if repeat:
                    submit(repeat)
        finally:
            os.chdir(previous)
    require(software(args.policy_python) == identity, "Installed code changed during the evaluation")
    (out / "run.wall").write_text(f"{time.monotonic() - started:.9f}\n")
    data = report(out)
    (out / "result.json").write_bytes(encode(data))
    return data


def inspect_saved(folder, *, versus=None):
    data = report(folder)
    require(encode(data) == (folder / "result.json").read_bytes(), "Saved report changed")
    if versus:
        data["comparison"] = _compare(versus, folder, data)
    return data


def _compare(reference, candidate, b):
    """Compare only fully verified primary jobs on the same declared hardware."""
    require(reference.resolve() != candidate.resolve(), "Choose two independent results")
    a = inspect_saved(reference)
    for data in (a, b):
        proof = data["checks"]
        require(proof.get("scope") == "all" and proof.get("trajectory_verified") is True
                and proof["trajectory_pairs"] == data["episodes"], "Full independent trajectory checks required")
    require(a["primary_digest"] != b["primary_digest"], "Identical primary evidence")
    source = (reference/"sources.json").read_bytes()
    require(source == (candidate/"sources.json").read_bytes(), "Different installed sources")
    result = compare(reference/"run"/"primary", candidate/"run"/"primary", software_index=source,
                     include_simulation=True, include_pipeline=True, include_threads=True, include_workers=True)
    require(result["matched"] == a["episodes"] == b["episodes"] and
            result["reference"]["seconds"] == a["primary_seconds"] and
            result["candidate"]["seconds"] == b["primary_seconds"], "Primary job changed")
    return dict(scope="cold_primary_submissions", **result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inspect", type=Path, help="Check an existing output directory, offline")
    ap.add_argument("--versus", type=Path, help="With --inspect, compare primary timings to another full result")
    ap.add_argument("--explain", action="store_true",
                    help="Also print the primary time budget and worker scenario without changing the saved report")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--policy-python", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--backbone", type=Path, default=os.environ.get("GR00T_QWEN3_BACKBONE_PATH"))
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--asset-readers", type=int, default=1,
                    help="Concurrent file reads for SHA-256 before loading the checkpoint (1 to 32)")
    ap.add_argument("--tensor-readers", type=int, default=1,
                    help="Concurrent row checks before each model call (1 to 8)")
    ap.add_argument("--scheduler", choices=("capacity", "split", "fifo", "openings", "occupancy", "priced", "family"),
                    default="capacity", help="Assignment for the primary grid only")
    ap.add_argument("--worker-nice", type=int, default=0,
                    help="Lower the relative CPU priority of simulator workers by this increment (0 to 19)")
    ap.add_argument("--episodes", type=int, default=50, help="Initial states per task, starting at zero")
    ap.add_argument("--seed", type=int, default=97)
    checks = ap.add_mutually_exclusive_group()
    checks.add_argument("--verify", default="all", help="Fresh reruns per task after the primary trial, all by default")
    checks.add_argument("--reference", type=Path, help="Earlier successful --verify all output, same grid and protocol")
    ap.add_argument("--profile", choices=PROFILES, default="portable",
                    help="Direct modes compile a CPU pixel packer with cc on the policy host")
    ap.add_argument("--lp-threads", type=int, default=2)
    ap.add_argument("--pass-library", type=Path, help="Optional trusted draw.so from mesa/build.py")
    args = ap.parse_args()
    if not 1 <= args.asset_readers <= 32:
        ap.error("Use 1 to 32 --asset-readers")
    if not 1 <= args.tensor_readers <= 8:
        ap.error("Use 1 to 8 --tensor-readers")
    if args.versus and not args.inspect:
        ap.error("--versus requires --inspect")
    if args.inspect:
        if args.reference or args.out:
            ap.error("--inspect reads its own saved reference and requires no new output")
        data = inspect_saved(args.inspect, versus=args.versus)
    else:
        data = execute(args)
    if args.explain:
        from capacity_report import analyze
        data = dict(data, performance=analyze((args.inspect or args.out) / "run" / "primary"))
    print(json.dumps(data, indent=2, allow_nan=False))
    if data["checks"]["scope"] != "none" and not data["checks"]["selection_verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
