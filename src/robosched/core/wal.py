"""Write-Ahead Log (WAL) with asynchronous group-commit fsync for crash-safe --resume."""

from __future__ import annotations

import json
import os
import queue
import threading
from pathlib import Path
from typing import Any


class CompletionWAL:
    """Append-only durable log of completed item results.

    Uses a dedicated background writer thread with group-commit fsync (flush every batch
    or ~50ms) so Coordinator HTTP handlers never block on slow HDD `fsync()` inside the
    global scheduling lock. Call `flush()` before finalization to guarantee full durability.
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
                        os.fsync(fh.fileno())
                        self._queue.task_done()
                        return
                    batch = [item]
                    # Drain any immediately queued records for group-commit fsync without artificial delay.
                    try:
                        while len(batch) < 64:
                            nxt = self._queue.get_nowait()
                            if nxt is None:
                                fh.writelines(batch)
                                fh.flush()
                                os.fsync(fh.fileno())
                                for _ in batch:
                                    self._queue.task_done()
                                self._queue.task_done()
                                return
                            batch.append(nxt)
                    except queue.Empty:
                        pass
                    fh.writelines(batch)
                    fh.flush()
                    os.fsync(fh.fileno())
                    for _ in batch:
                        self._queue.task_done()
        except BaseException as exc:
            self._writer_error = exc

    def load_existing(self) -> dict[str, dict[str, Any]]:
        """Load previously completed items from WAL, ignoring a truncated trailing line."""
        entries: dict[str, dict[str, Any]] = {}
        if not self.path.is_file():
            return entries
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    entry = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                item_id = entry.get("item_id")
                result = entry.get("result")
                if not isinstance(item_id, str) or not isinstance(result, dict):
                    continue
                if item_id in entries and entries[item_id]["result"] != result:
                    raise RuntimeError(f"WAL conflict detected for item_id={item_id}")
                entries[item_id] = entry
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
                os.fsync(fh.fileno())

    def flush(self) -> None:
        if self.async_commit and not self._closed:
            self._queue.join()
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


def verify_canonical_integrity(
    *,
    canonical_item_ids: list[str],
    completed_results: dict[str, dict[str, Any]],
    expected_total_records: int,
) -> dict[str, Any]:
    """Verify exact 100% canonical item coverage and record_id uniqueness."""
    completed_ids = set(completed_results.keys())
    expected_ids = set(canonical_item_ids)
    missing_items = sorted(expected_ids - completed_ids)
    extra_items = sorted(completed_ids - expected_ids)

    all_records: list[dict[str, Any]] = []
    for iid in canonical_item_ids:
        res = completed_results.get(iid)
        if res is not None:
            all_records.extend(res.get("records") or [])

    record_ids = [
        str(r.get("record_id", f"idx-{idx}"))
        for idx, r in enumerate(all_records)
    ]
    unique_count = len(set(record_ids))
    uniqueness_verified = (
        len(all_records) == unique_count == int(expected_total_records)
    )
    coverage_verified = (
        (not missing_items)
        and (not extra_items)
        and uniqueness_verified
    )
    return {
        "coverage_verified": coverage_verified,
        "uniqueness_verified": uniqueness_verified,
        "expected_items": len(canonical_item_ids),
        "actual_items": len(completed_ids),
        "missing_items": len(missing_items),
        "extra_items": len(extra_items),
        "expected_records": int(expected_total_records),
        "actual_records": len(all_records),
        "unique_records": unique_count,
    }
