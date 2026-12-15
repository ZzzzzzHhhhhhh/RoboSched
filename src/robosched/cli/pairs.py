"""Compare an unpruned reference with a second run on the same canonical items."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from robosched.core.wal import validate_result


def _check_sha256(name, value, key):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
            or value == hashlib.sha256().hexdigest()):
        raise ValueError(f"Invalid {name} digest for {key}")


def validate_exchange(proof, record, iid):
    """One ordered digest of all request and full reply hashes for a single episode."""
    if (not isinstance(proof, dict) or proof.keys() - {"model_inputs"} != {"requests", "inputs", "chunks"}
            or type(proof["requests"]) is not int or proof["requests"] <= 0
            or proof["requests"] != record.get("metrics", {}).get("queries")):
        raise ValueError(f"Invalid exchange coverage for {iid}")
    for name in proof.keys() - {"requests"}:
        _check_sha256(f"exchange {name}", proof[name], iid)


def _read(run: Path):
    summary = json.loads((run / "summary.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    expected_hash = manifest.pop("sha256", None)
    actual_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if expected_hash != actual_hash or summary.get("manifest_sha256") != actual_hash:
        raise ValueError(f"manifest checksum mismatch for {run}")
    if not (summary["integrity"]["coverage_verified"] and summary["integrity"]["uniqueness_verified"]):
        raise ValueError(f"unverified run {run}")
    specs = {it["item_id"]: it for it in manifest["items"]}
    if len(specs) != len(manifest["items"]):
        raise ValueError("duplicate manifest ID")
    if sum(spec.get("expected_results", 1) for spec in specs.values()) != manifest["total_records"]:
        raise ValueError("manifest size mismatch")
    completed_ids = set()
    records = {}
    digests = {}
    with (run / "completed.jsonl").open() as wal:
        for row in wal:
            entry = json.loads(row)
            iid = entry["item_id"]
            if iid in completed_ids or iid not in specs:
                raise ValueError(f"repeated or unknown completion {iid}")
            completed_ids.add(iid)
            spec = specs[iid]
            result = entry["result"]
            validate_result(spec, result)
            metadata = result.get("metadata") or {}
            proof = metadata.get("robosched_exchange_v1")
            if "robosched_exchange_v1" in metadata:
                if len(result["records"]) != 1:
                    raise ValueError(f"Ambiguous exchange metadata for {iid}")
                validate_exchange(proof, result["records"][0], iid)
            traces = metadata.get("robosched_trajectory_v1", {})
            state = metadata.get("robosched_integration_v1")
            by_record = metadata.get("robosched_integration_by_record_v1", {})
            if "robosched_integration_by_record_v1" in metadata:
                if (not isinstance(by_record, dict) or "robosched_integration_v1" in metadata
                        or by_record.keys() != {str(r["record_id"]) for r in result["records"]}):
                    raise ValueError(f"Invalid integration record coverage for {iid}")
            if state is not None:
                if len(result["records"]) != 1:
                    raise ValueError(f"Ambiguous integration metadata for {iid}")
                by_record = {str(result["records"][0]["record_id"]): state}
            elif "robosched_integration_v1" in metadata:
                raise ValueError(f"Missing integration metadata for {iid}")
            for entry_state in by_record.values():
                if (not isinstance(entry_state, dict)
                        or type(entry_state.get("samples")) is not int or entry_state["samples"] <= 0):
                    raise ValueError(f"Invalid integration metadata for {iid}")
                _check_sha256("public state", entry_state.get("public_state_sha256"), iid)
            for rec in result["records"]:
                key = (iid, str(rec["record_id"]))
                if key in records:
                    raise ValueError(f"duplicate result {key}")
                records[key] = (bool(rec["success"]), int(rec["steps"]))
                if key[1] in traces:
                    sample = traces[key[1]]
                    for name in ("inputs", "actions", "states"):
                        _check_sha256(name, sample.get(name), key)
                    digests[key] = dict(sample, public_state=by_record.get(key[1]),
                                        exchange_inputs=proof and proof["inputs"],
                                        exchange_chunks=proof and proof["chunks"],
                                        model_inputs=proof and proof.get("model_inputs"))
    if len(records) != summary["total_episodes"] or not records:
        raise ValueError("incomplete record file")
    if (sum(ok for ok, _ in records.values()) != summary["successes"]
            or sum(steps for _, steps in records.values()) != summary["total_steps"]):
        raise ValueError("result and summary totals disagree")
    return manifest, specs, records, digests


def audit_pairs(reference: Path, candidate: Path) -> dict[str, Any]:
    return _compare(_read(reference), _read(candidate))


def audit_selection(complete: Path, repeat: Path) -> dict[str, Any]:
    """Check a complete rerun of a declared subset. Keep full verification distinct.

    Partial WALs are never accepted. Both runs need their own complete manifests.
    Selection randomness, if desired, must be checked by the caller.
    """
    full = _read(complete)
    subset = _read(repeat)
    manifest, items, records, proofs = full
    keys = subset[1].keys()
    if (not keys or not keys <= items.keys() or len(records) != manifest["total_records"]
            or len(subset[2]) != subset[0]["total_records"] or proofs.keys() != records.keys()):
        raise ValueError("Incomplete, unaudited or unmatched selection")
    chosen = {k: items[k] for k in keys}
    rows = {k: v for k, v in records.items() if k[0] in keys}
    traces = {k: proofs[k] for k in rows}
    count = sum(it.get("expected_results", 1) for it in chosen.values())
    proof = _compare((dict(manifest, total_records=count), chosen, rows, traces), subset)
    all_items = len(chosen) == len(items)
    return dict(proof, reference_records=len(records), unobserved=len(records) - count,
                scope="all" if all_items else "selection",
                selection_verified=proof["trajectory_verified"],
                trajectory_verified=all_items and proof["trajectory_verified"])


def audit_partitions(references: list[Path], candidate: Path) -> dict[str, Any]:
    """Require disjoint, complete reference manifests with a common protocol.

    No relabeling, relaxed digest, or matching by ordinal. Only process
    boundaries are removed, never item IDs, seeds, observations or actions.
    """
    if not references:
        raise ValueError("No partitions")
    basis = {}
    specs, left, traces = {}, {}, {}
    expected = 0
    for part in references:
        manifest, items, rows, digests = _read(part)
        if not basis:
            basis = manifest.copy()
        if any(manifest.get(k) != basis.get(k)
               for k in ("benchmark", "suite", "checkpoints", "checkpoint_paths", "protocol_id")):
            raise ValueError("Partitions have different evaluation protocols")
        if len(rows) != manifest["total_records"] or items.keys() & specs.keys():
            raise ValueError("Reference partitions must be complete and disjoint")
        expected += manifest["total_records"]
        specs.update(items)
        left.update(rows)
        traces.update(digests)
    basis["total_records"] = expected
    return _compare((basis, specs, left, traces), _read(candidate))


def _compare(reference, candidate):
    a, specs, left, ref_traces = reference
    b, other, right, new_traces = candidate
    if len(left) != a["total_records"]:
        raise ValueError("reference must be a full evaluation")
    for key in ("benchmark", "suite", "checkpoint_paths"):
        if a.get(key) != b.get(key):
            raise ValueError(f"different {key}")
    if specs.keys() != other.keys() or right.keys() - left.keys():
        raise ValueError("unmatched canonical keys")
    for iid, item in specs.items():
        for key in (
            "payload",
            "env_seed",
            "policy_seed",
            "deterministic",
            "group_id",
            "suite_id",
            "checkpoint_id",
            "expected_results",
            "max_steps",
        ):
            if item.get(key) != other[iid].get(key):
                raise ValueError(f"{iid} mismatch on {key}")
    groups = defaultdict(list)
    observations = []
    for key, (ok, steps) in right.items():
        prior, old_steps = left[key]
        row = (prior, ok, old_steps == steps)
        observations.append(row)
        spec = specs[key[0]]
        groups[(spec["checkpoint_id"], spec["group_id"])].append(row)

    def stats(rows):
        return dict(
            n=len(rows),
            reference_successes=sum(p for p, _, _ in rows),
            candidate_successes=sum(q for _, q, _ in rows),
            lost=sum(p and not q for p, q, _ in rows),
            gained=sum(q and not p for p, q, _ in rows),
            length_changes=sum(not eq for _, _, eq in rows),
        )

    overlap = ref_traces.keys() & new_traces.keys()
    fields = ["inputs", "actions", "states", "public_state"]
    if any(t.get("exchange_inputs") for table in (ref_traces, new_traces) for t in table.values()):
        fields.extend(("exchange_inputs", "exchange_chunks"))
    if any(t.get("model_inputs") for table in (ref_traces, new_traces) for t in table.values()):
        fields.append("model_inputs")
    diffs = {
        name: sorted(
            [
                list(key)
                for key in overlap
                if ref_traces[key][name] != new_traces[key][name]
            ]
        )
        for name in fields
    }
    # Fail closed even when both runs lack audit metadata.
    identical = (
        len(overlap) == len(left) == len(right)
        and left == right
        and not any(diffs.values())
        and bool(a.get("protocol_id"))
        and a["protocol_id"] == b.get("protocol_id")
    )
    return dict(
        trajectory_verified=identical,
        trajectory_pairs=len(overlap),
        trajectory_differences=diffs,
        scope="all" if len(right) == len(left) else "overlap_only",
        reference_records=len(left),
        unobserved=len(left) - len(right),
        protocol_ids_match=a.get("protocol_id") == b.get("protocol_id"),
        paired=stats(observations),
        groups=[
            dict(checkpoint=ck, group=g, **stats(rows))
            for (ck, g), rows in sorted(groups.items())
        ],
    )
