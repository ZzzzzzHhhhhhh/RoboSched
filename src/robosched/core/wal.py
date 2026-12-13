"""Write-Ahead Log (WAL), async non-blocking timeline logger, and canonical integrity/parity audit."""

from __future__ import annotations

import json
import math
import os
import queue
import threading
from pathlib import Path
from typing import Any

from robosched import profiling


def _await_writes(q: queue.Queue, writer: threading.Thread | None) -> None:
    # Queue.join() waits forever if an fsync or write fails mid-batch.
    with q.all_tasks_done:
        while q.unfinished_tasks and writer and writer.is_alive():
            q.all_tasks_done.wait(timeout=0.1)


class AsyncLineLogger:
    """Dedicated background buffered JSONL writer so scheduling locks never block on disk I/O."""

    def __init__(self, path: Path, *, fsync_each_batch: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fsync_each_batch = bool(fsync_each_batch)
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._closed = False
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        try:
            with self.path.open("a", encoding="utf-8") as fh:
                while True:
                    item = self._queue.get()
                    if item is None:
                        fh.flush()
                        if self.fsync_each_batch:
                            profiling.call("disk.fsync", os.fsync, fh.fileno())
                        self._queue.task_done()
                        return
                    batch = [item]
                    try:
                        while len(batch) < 128:
                            nxt = self._queue.get_nowait()
                            if nxt is None:
                                profiling.call("disk.write", fh.writelines, batch)
                                fh.flush()
                                if self.fsync_each_batch:
                                    profiling.call("disk.fsync", os.fsync, fh.fileno())
                                for _ in batch:
                                    self._queue.task_done()
                                self._queue.task_done()
                                return
                            batch.append(nxt)
                    except queue.Empty:
                        pass
                    profiling.call("disk.write", fh.writelines, batch)
                    fh.flush()
                    if self.fsync_each_batch:
                        profiling.call("disk.fsync", os.fsync, fh.fileno())
                    for _ in batch:
                        self._queue.task_done()
        except BaseException as exc:
            self._error = exc

    def write_json(self, record: dict[str, Any]) -> None:
        if self._error is not None:
            raise RuntimeError(f"AsyncLineLogger failed for {self.path}") from self._error
        line = json.dumps(record, sort_keys=True) + "\n"
        if not self._closed:
            self._queue.put(line)
        else:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()

    def flush(self) -> None:
        if not self._closed:
            _await_writes(self._queue, self._thread)
        if self._error is not None:
            raise RuntimeError(f"AsyncLineLogger failed for {self.path}") from self._error

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._thread.join(timeout=10.0)
        if self._error is not None:
            raise RuntimeError(f"AsyncLineLogger failed for {self.path}") from self._error


class CompletionWAL:
    """Append-only durable log of completed item results.

    Uses a dedicated background writer thread with group-commit fsync so Coordinator
    HTTP handlers never block on slow HDD/NFS `fsync()` inside the global scheduling lock.
    """

    def __init__(self, path: Path, *, async_commit: bool = True, flush_interval_s: float = 0.05) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.async_commit = bool(async_commit)
        self.flush_interval_s = max(0.01, float(flush_interval_s))
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._flush_event = threading.Event()
        self._closed = False
        self._writer_error: BaseException | None = None
        self._thread: threading.Thread | None = None
        if self.async_commit:
            self._thread = threading.Thread(target=self._writer_loop, daemon=True)
            self._thread.start()

    def _writer_loop(self) -> None:
        try:
            with self.path.open("a", encoding="utf-8") as fh:
                while True:
                    item = self._queue.get()
                    if item is None:
                        fh.flush()
                        profiling.call("disk.fsync", os.fsync, fh.fileno())
                        self._queue.task_done()
                        return
                    batch = [item]
                    try:
                        while len(batch) < 64:
                            nxt = self._queue.get_nowait()
                            if nxt is None:
                                profiling.call("disk.write", fh.writelines, batch)
                                fh.flush()
                                profiling.call("disk.fsync", os.fsync, fh.fileno())
                                for _ in batch:
                                    self._queue.task_done()
                                self._queue.task_done()
                                return
                            batch.append(nxt)
                    except queue.Empty:
                        pass
                    profiling.call("disk.write", fh.writelines, batch)
                    fh.flush()
                    profiling.call("disk.fsync", os.fsync, fh.fileno())
                    for _ in batch:
                        self._queue.task_done()
        except BaseException as exc:
            self._writer_error = exc

    def load_existing(self) -> dict[str, dict[str, Any]]:
        """Load previously completed items from WAL, ignoring a truncated trailing line."""
        entries: dict[str, dict[str, Any]] = {}
        if not self.path.is_file():
            return entries
        # Only an unterminated tail can be a torn write. Repair it before appending.
        with self.path.open("r+b") as fh:
            while line := fh.readline():
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except (ValueError, UnicodeDecodeError) as exc:
                    if line.endswith(b"\n"):
                        raise RuntimeError(f"corrupt WAL at byte {fh.tell() - len(line)}") from exc
                    fh.truncate(fh.tell() - len(line))
                    break
                if not isinstance(entry, dict) or not isinstance(entry.get("item_id"), str) or not isinstance(entry.get("result"), dict):
                    raise RuntimeError("invalid WAL entry")
                item_id = entry["item_id"]
                if item_id in entries and entries[item_id]["result"] != entry["result"]:
                    raise RuntimeError(f"WAL conflict detected for item_id={item_id}")
                entries[item_id] = entry
                if not line.endswith(b"\n"):
                    fh.write(b"\n")
                    break
        return entries

    def append(
        self,
        *,
        item_id: str,
        node_id: str,
        source: str,
        result: dict[str, Any],
        t_s: float,
    ) -> None:
        if self._writer_error is not None:
            raise RuntimeError("WAL background writer failed") from self._writer_error
        record = {
            "item_id": item_id,
            "node_id": node_id,
            "source": source,
            "t_s": round(t_s, 4),
            "result": result,
        }
        line = json.dumps(record, sort_keys=True) + "\n"
        if self.async_commit and not self._closed:
            self._queue.put(line)
        else:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                profiling.call("disk.fsync", os.fsync, fh.fileno())

    def flush(self) -> None:
        if self.async_commit and not self._closed:
            _await_writes(self._queue, self._thread)
        if self._writer_error is not None:
            raise RuntimeError("WAL background writer failed") from self._writer_error

    def close(self) -> None:
        if self.async_commit and not self._closed:
            self._closed = True
            self._queue.put(None)
            if self._thread is not None:
                self._thread.join(timeout=10.0)
        if self._writer_error is not None:
            raise RuntimeError("WAL background writer failed") from self._writer_error


def validate_result(meta: dict[str, Any], result: dict[str, Any]) -> None:
    """Check the canonical envelope before accepting a completion or replaying the WAL."""
    for key in ("item_id", "group_id", "checkpoint_id", "suite_id"):
        if key in result and str(meta.get(key, "default")) != str(result[key]):
            raise ValueError(f"unexpected {key} for {meta['item_id']}")
    records = result.get("records")
    if not isinstance(records, list) or not records or len(records) != int(meta.get("expected_results", 1)):
        raise ValueError(f"invalid record count for {meta['item_id']}")
    for rec in records:
        if not isinstance(rec, dict) or rec.get("cancelled"):
            raise ValueError("a completed item needs terminal records")
        if type(rec.get("success")) not in (int, bool) or rec["success"] not in (0, 1):
            raise ValueError("expected binary success")
        for name in ("steps", "elapsed_s"):
            if name in rec:
                val = float(rec[name])
                if not math.isfinite(val) or val < 0 or (name == "steps" and not val.is_integer()):
                    raise ValueError(f"invalid {name}")
        if "group_id" in rec and "group_id" in meta and str(rec["group_id"]) != str(meta["group_id"]):
            raise ValueError("record group mismatch")
        if "record_id" not in rec and len(records) > 1:
            raise ValueError("multi-record results need explicit record IDs")
        if "record_id" in rec and (rec["record_id"] is None or not str(rec["record_id"]).strip()):
            raise ValueError("empty record ID")


def verify_canonical_integrity(
    *,
    canonical_item_ids: list[str],
    completed_results: dict[str, dict[str, Any]],
    expected_total_records: int,
    pruned_item_ids: set[str] | None = None,
    items_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify exact 100% canonical item coverage (accounting for any SAVI-pruned items)
    and strict record_id uniqueness."""
    pruned = set(pruned_item_ids or ())
    completed_ids = set(completed_results.keys())
    expected_ids = set(canonical_item_ids)
    active_expected_ids = expected_ids - pruned
    missing_items = sorted(active_expected_ids - completed_ids)
    extra_items = sorted(completed_ids - expected_ids)
    overlap_pruned = sorted(completed_ids & pruned)

    invalid = []
    scoped_record_ids = []
    declarations = items_by_id or {iid: {"item_id": iid} for iid in expected_ids}
    counts = {iid: int(it.get("expected_results", 1)) for iid, it in declarations.items()}
    active_expected = sum(counts.get(iid, 0) for iid in active_expected_ids)
    for iid, res in completed_results.items():
        if iid not in declarations:
            continue
        try:
            validate_result(declarations[iid], res)
        except (ValueError, TypeError, OverflowError):
            invalid.append(iid)
            continue
        ck = declarations[iid].get("checkpoint_id", iid.split("::", 1)[0] if "::" in iid else "")
        for idx, rec in enumerate(res["records"]):
            rid = str(rec.get("record_id", f"{iid}-idx-{idx}"))
            scoped_record_ids.append((ck, rid))

    unique_count = len(set(scoped_record_ids))
    uniqueness_verified = len(scoped_record_ids) == unique_count == active_expected
    coverage_verified = bool(
        not (invalid or missing_items or extra_items or overlap_pruned or pruned - expected_ids)
        and set(declarations) == expected_ids and len(expected_ids) == len(canonical_item_ids)
        and sum(counts.values()) == int(expected_total_records)
        and uniqueness_verified
    )
    return {
        "coverage_verified": coverage_verified,
        "uniqueness_verified": uniqueness_verified,
        "expected_items": len(canonical_item_ids),
        "active_expected_items": len(active_expected_ids),
        "pruned_items": len(pruned),
        "actual_items": len(completed_ids),
        "missing_items": len(missing_items),
        "extra_items": len(extra_items),
        "expected_records": int(expected_total_records),
        "actual_records": len(scoped_record_ids),
        "invalid_items": invalid,
        "active_expected_records": active_expected,
        "unique_records": unique_count,
    }


def audit_speculative_parity(
    parity_pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit outcome agreement when both primary and speculative backup finish an item."""
    total = len(parity_pairs)
    if total == 0:
        return {
            "paired_observations": 0,
            "outcome_agreement_rate": None,
            "step_exact_agreement_rate": None,
            "mean_sr_diff": None,
            "backup_only_successes": 0,
            "primary_only_successes": 0,
        }
    outcome_matches = 0
    step_matches = 0
    sr_diffs: list[float] = []
    for pair in parity_pairs:
        p_ok = bool(pair.get("primary_success"))
        b_ok = bool(pair.get("backup_success"))
        if p_ok == b_ok:
            outcome_matches += 1
        if int(pair.get("primary_steps", -1)) == int(pair.get("backup_steps", -2)):
            step_matches += 1
        sr_diffs.append((1.0 if b_ok else 0.0) - (1.0 if p_ok else 0.0))
    return {
        "paired_observations": total,
        "backup_only_successes": sr_diffs.count(1.0),
        "primary_only_successes": sr_diffs.count(-1.0),
        "outcome_agreement_rate": round(outcome_matches / total, 4),
        "step_exact_agreement_rate": round(step_matches / total, 4),
        "mean_sr_diff": round(sum(sr_diffs) / total, 4),
    }
