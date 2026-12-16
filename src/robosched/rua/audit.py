"""Compare full native HexaShell records without importing generated code or sending requests."""

from __future__ import annotations

import hashlib
import json
from collections import Counter

CAMERAS = ("agentview", "wrist")


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(value).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def picture(path, cam):
    i = CAMERAS.index(cam) + 1
    return path / "pictures" / f"{i:03d}_start_{cam}.jpg"


def episode(path, *, diagnostic=False, probe=False):
    r = json.loads((path / "result.json").read_bytes())
    events = rows(path / "events.jsonl")
    cells = rows(path / "cells.jsonl")
    states = rows(path / "states.jsonl")
    requests = [e for e in events if e["kind"] == "request"]
    replies = [e for e in events if e["kind"] == "reply"]
    (opening,) = [e for e in events if e["kind"] == "sim_open"]
    (start,) = [e for e in events if e["kind"] == "start"]
    interrupted = r["end"] == "gateway_error"
    if (
        r["bench"] != "libero"
        or r["end"] == "error"
        or r["verdict"].get("failure")
        or ((r["errors"] or interrupted) and not (diagnostic and interrupted))
    ):
        raise ValueError(f"Invalid infrastructure result {path}")
    if r["step"] != len(states) or any(s["step"] != n for n, s in enumerate(states, 1)):
        raise ValueError(f"Missing or out-of-order control state {path}")
    if probe:
        if (
            requests
            or replies
            or cells
            or states
            or r["turns"]
            or r["step"]
            or start["perception"]
            or r["settings"]["script"] != "/dev/null"
        ):
            raise ValueError(f"Unexpected activity during opening probe {path}")
    elif not replies or len(replies) != r["turns"] or r["cells"] != len(cells) or not start["perception"]:
        raise ValueError(f"Missing model, perception or cell records {path}")
    if (not probe and r["settings"]["script"]) or r["card"]["skill"] or r["settings"]["skills"]:
        raise ValueError(f"Expected a live no-skill run {path}")
    if (r["task"], r["seed"]) != (opening["facts"]["task"], opening["facts"]["seed"]):
        raise ValueError(f"Incorrect initial task {path}")
    settings = {k: v for k, v in r["settings"].items() if k not in ("api_base", "sam3_url", "ca_file")}
    # Keep counts and hashes only. The records can contain generated code, images and provider details.
    return {
        "task": r["task"],
        "seed": r["seed"],
        "init_state": r["init_state"],
        "success": None if interrupted else r["success"],
        "completed": not interrupted,
        "end": r["end"],
        "steps": r["step"],
        "step_limit": r["step_limit"],
        "turns": r["turns"],
        "requests": len(requests),
        "retries": sum(e["attempt"] > 1 for e in requests),
        "statuses": dict(Counter(str(e["status"]) for e in requests)),
        "tokens": r["tokens"],
        "calls": r["robot_calls"],
        "cell_errors": sum(bool(c["error"]) for c in cells),
        "seconds": r["seconds"],
        "open_s": r["open_s"],
        "sim_open_s": opening["seconds"],
        "api_s": round(sum(e["seconds"] for e in requests), 3),
        "warm_episode": opening["warm_server"]["episode"],
        "settings": {
            k: settings[k]
            for k in ("model", "reasoning_effort", "max_turns", "max_tokens", "skills", "budget_s")
        },
        "config_hash": digest(settings),
        "prompt": digest((path / "prompt.md").read_bytes()),
        "start": digest([opening["facts"], opening["start"]]),
        "initial_jpg": {c: digest(picture(path, c).read_bytes()) for c in CAMERAS},
        "transcript": digest(json.loads((path / "transcript.json").read_bytes())),
        "pictures": digest(
            [(p.name, digest(p.read_bytes())) for p in sorted((path / "pictures").glob("*.jpg"))]
        ),
        "actions": digest([c["code"] for c in cells]),
        "states": digest(states),
    }


def load(run, *, diagnostic=False):
    meta = json.loads((run / "run.json").read_bytes())
    source = (run / "input.todo").read_bytes()
    scheduled = (run / "scheduled.todo").read_text().splitlines()
    items = [s.strip() for s in source.decode().splitlines() if s.strip()]
    if (
        meta["code"]
        or meta["manifest"] != digest(source)
        or (run / "logs" / "rua.todo").read_text().strip()
    ):
        raise ValueError(f"Unfinished or changed queue {run}")
    if Counter(items) != Counter(scheduled) or len(items) != meta["episodes"]:
        raise ValueError(f"Changed task list {run}")
    paths = {}
    records = {}
    for path in sorted((run / "results" / "rua").iterdir()):
        if not path.is_dir():
            continue
        record = episode(path, diagnostic=diagnostic, probe=meta.get("mode") == "opening")
        key = f"{record['task']} {record['seed']}"
        if key in paths:
            raise ValueError(f"Duplicate result for {key}")
        paths[key], records[key] = path, record
    if Counter(records.keys()) != Counter(" ".join(s.split()[1:3]) for s in items):
        raise ValueError(f"Missing or unknown task and seed {run}")
    totals = {
        k: round(sum(r[k] for r in records.values()), 3)
        for k in (
            "completed",
            "steps",
            "requests",
            "turns",
            "retries",
            "cell_errors",
            "seconds",
            "sim_open_s",
            "api_s",
        )
    }
    totals["success"] = sum(r["success"] is True for r in records.values())
    totals["tokens"] = {
        k: sum(r["tokens"][k] for r in records.values())
        for k in ("prompt", "completion", "cached", "reasoning")
    }
    totals["wall_s"] = round(meta["wall_s"], 3)
    totals["completed_per_hour"] = (
        round(len(records) * 3600 / meta["wall_s"], 2) if len(records) == totals["completed"] else None
    )
    if meta.get("mode") == "opening":
        totals.pop("success")
        totals["openings"] = totals.pop("completed")
        totals["openings_per_hour"] = totals.pop("completed_per_hour")
        for record in records.values():
            record["success"] = None
    return {"meta": meta, "episodes": records, "totals": totals}, paths


def pixels(first, second):
    import numpy as np
    from PIL import Image

    def read(p):
        with Image.open(p) as im:
            if im.size != (512, 512):
                raise ValueError(f"Unexpected image size {p}")
            return np.array(im.convert("RGB"), dtype=np.int16)

    delta = np.abs(read(first) - read(second))
    return {"changed_pixels": int((delta != 0).any(axis=-1).sum()), "max_channel_delta": int(delta.max())}


def compare(first, second, ref_paths, other_paths):
    for k in (
        "manifest",
        "mode",
        "render",
        "pool",
        "slots",
        "live",
        "spacing",
        "gpu_check",
        "attempts",
        "recycle",
        "cpus",
        "gateway_relists",
    ):
        if first["meta"].get(k) != second["meta"].get(k):
            raise ValueError(f"Different comparison conditions for {k}")
    pairs = {}
    for key, a in first["episodes"].items():
        b = second["episodes"][key]
        for field in ("config_hash", "init_state", "step_limit", "prompt", "start"):
            if a[field] != b[field]:
                raise ValueError(f"Different {field} for {key}")
        pairs[key] = {
            "changed": [
                k
                for k in (
                    "success",
                    "end",
                    "steps",
                    "initial_jpg",
                    "pictures",
                    "actions",
                    "calls",
                    "states",
                    "transcript",
                    "turns",
                )
                if a[k] != b[k]
            ],
            "initial_views": {
                cam: pixels(picture(ref_paths[key], cam), picture(other_paths[key], cam)) for cam in CAMERAS
            },
        }
    return pairs


def audit(runs, *, diagnostic=False):
    if len(runs) < 2 or len({p.name for p in runs}) != len(runs):
        raise ValueError("Provide distinct baseline and comparison run names")
    baseline, *others = runs
    first, originals = load(baseline, diagnostic=diagnostic)
    out = {"reference": baseline.name, "runs": {baseline.name: first}, "comparisons": {}}
    for path in others:
        run, paths = load(path, diagnostic=diagnostic)
        out["runs"][path.name] = run
        out["comparisons"][path.name] = compare(first, run, originals, paths)
    return out
