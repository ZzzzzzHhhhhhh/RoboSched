from __future__ import annotations

import hashlib
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from robosched.core import assets


class TestAssets(unittest.TestCase):
    def test_parallel_shards_are_identical_and_read_once(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for index, size in enumerate((0, 5, 99, 256, 4*1024*1024+5)):
                (p/str(index)).write_bytes(bytes([index])*size)
            (p/"other").hardlink_to(p/"1")
            paths = assets.roots([p], [f"shard={p}/2"])
            serial = assets.AssetGuard(paths)
            original = assets._hash
            gate = threading.Barrier(3, timeout=10)
            started = set()
            lock = threading.Lock()

            def read(path, stamp):
                with lock:
                    t = threading.current_thread()
                    first = t not in started
                    started.add(t)
                if first:
                    gate.wait()
                return original(path, stamp)

            with patch.object(assets, "_hash", side_effect=read) as hashed:
                parallel = assets.AssetGuard(paths, readers=3)
                self.assertEqual(hashed.call_count, 5)
            self.assertEqual((parallel.readers, len(started)), (3, 3))
            self.assertFalse(any(t.is_alive() for t in started))
            self.assertEqual(serial.raw, parallel.raw)
            self.assertEqual(serial.sha256, parallel.sha256)
            self.assertEqual(parallel.unique_bytes, sum((p/str(i)).stat().st_size for i in range(5)))
            self.assertEqual(assets.AssetGuard(paths, readers=32).readers, 5)

    def test_parallel_errors_leave_no_result(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            files = assets.roots([root], [])
            (root/"first").write_bytes(b"one")
            (root/"second").write_bytes(b"two")
            for readers in (0, -1, 33, 1.0, True):
                with self.assertRaises(ValueError):
                    assets.AssetGuard(files, readers=readers)
            original = assets._hash

            def mutation(path, stamp):
                result = original(path, stamp)
                if path.name == "first":
                    path.write_bytes(b"modified")
                return result

            with patch.object(assets, "_hash", side_effect=mutation):
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    assets.AssetGuard(files, readers=2)
            with patch.object(assets, "_hash", side_effect=OSError("read failure")):
                with self.assertRaisesRegex(OSError, "read failure"):
                    assets.AssetGuard(files, readers=2)

    def test_relocated_content_and_private_copies_match(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/"a", Path(d)/"b"
            for p in (a, b):
                p.mkdir()
                (p/"tokenizer").write_bytes(b"abc")
                (p/"model").write_bytes(b"w")
            (a/"ref").symlink_to(a/"model")
            (b/"ref").write_bytes(b"w")
            paths = assets.roots([a], [f"extra={a}/model"])
            with patch.object(assets, "_hash", wraps=assets._hash) as h:
                x = assets.AssetGuard(paths)
                x.confirm()
                x.check(paths)
                self.assertEqual(h.call_count, 2)
            y = assets.AssetGuard(assets.roots([b], [f"extra={b}/model"]))
            data = assets.check_manifest(x.raw, y.sha256, paths)
            self.assertEqual(data["files"]["extra"]["."], [1, hashlib.sha256(b"w").hexdigest()])
            for raw, digest, names in ((x.raw, "0"*64, paths), (x.raw, x.sha256, ["extra"]),
                                       (x.raw+b" ", x.sha256, paths)):
                with self.assertRaises(ValueError):
                    assets.check_manifest(raw, digest, names)
            with self.assertRaises(ValueError):
                x.check(y.paths)

    def test_same_size_same_mtime_replacement_is_detected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"file"
            p.write_bytes(b"abcd")
            before = p.stat()
            x = assets.AssetGuard(assets.roots([p], []))
            other = p.with_suffix(".tmp")
            other.write_bytes(b"dcba")
            os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
            other.replace(p)
            with self.assertRaises(RuntimeError):
                x.confirm()
            self.assertNotEqual(assets.AssetGuard(x.paths).sha256, x.sha256)

    def test_invalid_inputs_and_cyclic_links(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for extra in (["no"], ["a="], ["bad name=x"], ["checkpoint-7=f"], ["f=x","f=y"]):
                with self.assertRaises(ValueError):
                    assets.roots([p], extra)
            paths = assets.roots([p], [])
            with self.assertRaises(ValueError):
                assets.AssetGuard(paths)
            (p/"x").write_text("content")
            g = assets.AssetGuard(paths)
            (p/"y").write_text("untracked")
            with self.assertRaises(RuntimeError):
                g.confirm()
            (p/"loop").symlink_to(p, target_is_directory=True)
            with self.assertRaises(ValueError):
                assets.AssetGuard(paths)

    def test_malformed_content_rejected_with_valid_hash(self):
        for key, value in (("../file", [1, "0"*64]), ("./a", [1, "0"*64]),
                           ("file", [True, "0"*64]), ("file", [1, "abc"])):
            raw = assets.encode(dict(format="sha256-v1", files=dict(a={key:value})))
            with self.assertRaises(ValueError):
                assets.check_manifest(raw, hashlib.sha256(raw).hexdigest(), ["a"])
