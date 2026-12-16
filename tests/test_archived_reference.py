"""A retained reference must still be a full fresh run with archived evidence."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from robosched.core.assets import encode

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "examples/libero_sipb"), *sys.path]):
    import evaluate


class SavedReference(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "current"
        self.old = self.root / "old"
        self.out.mkdir()
        self.old.mkdir()
        self.path = self.old / "run" / "reference"
        self.folder = self.path / "eval" / "continuous__libero_all"
        self.folder.mkdir(parents=True)
        self.files = evaluate.evidence(self.path, self.folder) + [self.path / "pool.json"]
        for f in self.files:
            f.write_bytes(b"ok")
        self.cfg = dict(args=dict(checkpoints=["/ckpt"], gpu=2), cpus=[3, 5],
                        protocol=dict(seed=12, assets_sha256="x"), runtime=dict(device_uuid=["gpu-id"]))
        self.report = dict(format="libero-check-v1", reference_digest="verified", episodes=40,
                           checks=dict(trajectory_verified=True, scope="all"))
        self.data = dict(size=1, seed=12, gpu=2, checkpoint=Path("/ckpt"))
        for d in self.old, self.out:
            (d / "sources.json").write_bytes(b"source")
        (self.old / "result.json").write_bytes(encode(self.report))

    def test_allowlist_and_no_links(self):
        (self.folder / "unrelated").write_text("omitted")
        with patch.object(evaluate, "report", return_value=self.report), \
                patch.object(evaluate, "check_reference", return_value=self.cfg) as check, \
                patch.object(evaluate.os, "sched_getaffinity", return_value={3, 5}, create=True), \
                patch.object(evaluate.bench, "protocol", return_value=dict(seed=12)):
            self.assertEqual(evaluate.save_reference(self.old, self.out, **self.data), "verified")
            self.assertEqual(check.call_count, 2)
        self.assertEqual(len([f for f in (self.out/"archive").rglob("*") if f.is_file()]), len(self.files))
        for f in self.files:
            f.unlink()
            saved = self.out/"archive"/f.relative_to(self.path.parent)
            self.assertEqual(saved.read_bytes(), b"ok")
            self.assertFalse(saved.is_symlink())

    def test_reject_old_sample_missing_result_or_archive_chain(self):
        for value in [dict(format="libero-archive-v1"), dict(episodes=80), dict(reference_digest=None),
                      dict(checks=dict(scope="selection", trajectory_verified=False)),
                      dict(checks=dict(scope="all", trajectory_verified=False))]:
            (self.old / "result.json").write_bytes(encode({**self.report, **value}))
            with self.assertRaisesRegex(ValueError, "successful independent"):
                evaluate.save_reference(self.old, self.out, **self.data)
        self.assertFalse((self.out / "archive").exists())

    def test_preflight_rejects_protocol_drift(self):
        with patch.object(evaluate, "report", return_value=self.report), \
                patch.object(evaluate, "check_reference", return_value=self.cfg), \
                patch.object(evaluate.os, "sched_getaffinity", return_value=[5, 3], create=True), \
                patch.object(evaluate.bench, "protocol", return_value=dict(seed=10)):
            for overwrite in [dict(seed=13), dict(gpu=5), dict(checkpoint=Path("/other")), {}]:
                with self.assertRaises(ValueError):
                    evaluate.save_reference(self.old, self.out, **{**self.data, **overwrite})
            (self.out / "sources.json").write_text("another")
            with self.assertRaisesRegex(ValueError, "Software"):
                evaluate.save_reference(self.old, self.out, **self.data)
        self.assertFalse((self.out / "archive").exists())

    def test_fresh_job_constraints(self):
        cfg = dict(args=dict(evaluate.bench.simulation_settings("fresh", "libero_all"),
                             suite="libero_all", tasks="0-9", episodes=1, episode_start=0, controller="stock",
                             mesh_passes="combined", lp_threads=2, render_batch=0, replicas=1, input_stage="serial",
                             input_layout="original", audit_model_inputs=True, record_actions=True,
                             fingerprint_assets=True))
        q = list(range(40))
        with patch.object(evaluate, "seal", return_value="f"), \
                patch.object(evaluate, "read_run", return_value=(cfg, self.folder, q, dict(rule="split"))):
            self.assertEqual(evaluate.check_reference(self.path, 1, "f"), cfg)
            for field, value in dict(fresh_reset=False, input_layout="dense", partition="libero_goal",
                                     selection=[], lp_threads=0, audit_model_inputs=False, episodes=2,
                                     tensor_readers=2).items():
                with patch.dict(cfg["args"], {field: value}), self.assertRaises(ValueError):
                    evaluate.check_reference(self.path, 1, "f")
            q.pop()
            with self.assertRaises(ValueError):
                evaluate.check_reference(self.path, 1, "f")

    def test_source_tree_identity_and_archive_scope(self):
        files = self.root / "code"
        files.mkdir()
        f = files / "x.py"
        with self.assertRaises(ValueError):
            evaluate.source_index(dict(code=files), {})
        f.write_text("first")
        raw = evaluate.source_index(dict(code=files), dict(torch="a"))
        old = self.out/"sources.json"
        old.write_bytes(raw)
        listing = {"software": {".": [len(raw), hashlib.sha256(raw).hexdigest()]}}
        assets = self.path/"assets.json"
        assets.write_text(json.dumps(dict(files=listing)))
        evaluate.verify_software(self.out, self.path, True)
        f.write_text("second")
        old.write_bytes(evaluate.source_index(dict(code=files), dict(torch="a")))
        with self.assertRaises(ValueError):
            evaluate.verify_software(self.out, self.path, True)
        old.unlink()
        assets.write_text(json.dumps(dict(files={})))
        evaluate.verify_software(self.out, self.path, False)
        with self.assertRaises(ValueError):
            evaluate.verify_software(self.out, self.path, True)
