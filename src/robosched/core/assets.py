"""Content identity for *declared* immutable evaluation inputs.

Hash regular files once per policy session. A second tree scan detects writes,
missing entries or retargeted links during the run. This is an integrity check
on a trusted local filesystem, not a lock or an authenticity guarantee.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from concurrent.futures import ThreadPoolExecutor
from heapq import heapify, heapreplace
from pathlib import Path


def roots(checkpoints, extras):
    out = {f"checkpoint-{i}": Path(p).absolute() for i, p in enumerate(checkpoints)}
    if not out:
        raise ValueError("Expected at least one model checkpoint")
    for spec in extras:
        name, equals, path = spec.partition("=")
        if (not equals or not path or not re.fullmatch(r"[A-Za-z][a-zA-Z0-9_.-]{0,63}", name)
                or name in out or name.startswith("checkpoint-")):
            raise ValueError("Expected a unique asset NAME=PATH")
        out[name] = Path(path).absolute()
    return out


def _stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _walk(path, ancestors=frozenset()):
    st = path.stat()
    if stat.S_ISREG(st.st_mode):
        yield path, _stamp(st)
        return
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Expected a regular file or directory at {path}")
    identity = st.st_dev, st.st_ino
    if identity in ancestors:
        raise ValueError(f"Recursive asset directory at {path}")
    for sub in sorted(path.iterdir()):
        yield from _walk(sub, ancestors | {identity})


def _scan(paths):
    listing = {}
    for name, path in sorted(paths.items()):
        entries = {f.relative_to(path).as_posix(): stamp for f, stamp in _walk(path)}
        if not entries:
            raise ValueError(f"Empty asset {name}")
        listing[name] = entries
    return listing


def _hash(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        if _stamp(os.fstat(f.fileno())) != expected:
            raise RuntimeError(f"Changed asset {path}")
        for data in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(data)
        if _stamp(os.fstat(f.fileno())) != expected:
            raise RuntimeError(f"Asset changed while hashing {path}")
    return h.hexdigest()


def _hash_files(files, readers):
    """Read each inode once. Balance independent files without splitting any SHA-256 stream."""
    if readers == 1:
        return {stamp: _hash(path, stamp) for stamp, path in files.items()}
    # One task per lane bounds the executor's queue even for a large asset tree.
    lanes = [[] for _ in range(readers)]
    loads = [(0, i) for i in range(readers)]
    heapify(loads)
    for stamp in sorted(files, key=lambda x: x[2], reverse=True):
        size, i = loads[0]
        lanes[i].append(stamp)
        heapreplace(loads, (size + max(1, stamp[2]), i))

    def process(lane):
        return [(stamp, _hash(files[stamp], stamp)) for stamp in lane]

    # All file handles and threads close before model or simulator startup.
    with ThreadPoolExecutor(max_workers=readers, thread_name_prefix="asset") as pool:
        return {stamp: digest for batch in pool.map(process, lanes) for stamp, digest in batch}


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def check_manifest(raw, expected, names):
    """Validate a copied evidence bundle without accessing host input files."""
    if not re.fullmatch("[a-f0-9]{64}", expected) or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Asset list checksum mismatch")
    data = json.loads(raw)
    if (encode(data) != raw or type(data) is not dict or set(data) != {"format", "files"}
            or data["format"] != "sha256-v1" or type(data["files"]) is not dict
            or set(data["files"]) != set(names)):
        raise ValueError("Invalid asset manifest")
    for group in data["files"].values():
        if type(group) is not dict or not group or ("." in group and len(group) != 1):
            raise ValueError("Invalid asset group")
        for key, row in group.items():
            if (not key or Path(key).is_absolute() or ".." in Path(key).parts or Path(key).as_posix() != key
                    or type(row) is not list or len(row) != 2 or type(row[0]) is not int or row[0] < 0
                    or type(row[1]) is not str or not re.fullmatch("[a-f0-9]{64}", row[1])):
                raise ValueError("Invalid asset file record")
    return data


class AssetGuard:
    """Bind a single content manifest to the lifetime of a resident model."""

    def __init__(self, paths, *, readers=1):
        if type(readers) is not int or not 1 <= readers <= 32:
            raise ValueError("Expected 1 to 32 asset readers")
        self.paths = dict(paths)
        self.stamps = _scan(self.paths)
        files = {}
        for group, entries in self.stamps.items():
            for rel, stamp in entries.items():
                files.setdefault(stamp, self.paths[group] / rel)
        self.readers = min(readers, max(1, len(files)))
        self.unique_bytes = sum(stamp[2] for stamp in files)
        known = _hash_files(files, self.readers)
        groups = {group: {rel: [stamp[2], known[stamp]] for rel, stamp in entries.items()}
                  for group, entries in self.stamps.items()}
        self.raw = encode(dict(format="sha256-v1", files=groups))
        self.sha256 = hashlib.sha256(self.raw).hexdigest()
        self.confirm()

    def confirm(self):
        if _scan(self.paths) != self.stamps:
            raise RuntimeError("Declared inputs changed during evaluation")

    def check(self, paths):
        if self.paths != paths:
            raise ValueError("Cannot change declared assets in a resident session")
        self.confirm()
