"""Check that the user's command can reproduce each simulation and input control."""
import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    import evaluate
    from compare import bind_software
    from sequence import validate


class Profiles(unittest.TestCase):
    def test_checked_presets(self):
        for name, stage, layout in [
            ("cached", "serial", "original"), ("fused", "serial", "original"),
            ("ahead", "ahead", "original"), ("dense", "serial", "dense"),
            ("isolated", "ahead", "isolated")
        ]:
            baseline = name == "cached"
            p = evaluate.primary(50, 24, name, not baseline, 2, scheduler="split" if baseline else "capacity")
            r = evaluate.rerun(50, 50, 24, [])
            validate([p, r])
            self.assertEqual((p["controller"], p["input_stage"], p["input_layout"]),
                             ("stock" if baseline else "fused", stage, layout))
            self.assertEqual(p["simulation"], "cached" if baseline else "optimized")
            self.assertEqual((r["controller"], r["simulation"]), ("stock", "fresh"))
        with self.assertRaises(ValueError):
            evaluate.primary(50, 24, "cached", True, 2)

    def test_only_an_equal_source_index_may_move(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            content = b'{"format":"libero-sources-v1"}'
            h = hashlib.sha256(content).hexdigest()
            (path/"assets.json").write_text(json.dumps(dict(files=dict(software={".": [len(content), h]}))))
            cfg = dict(args=dict(asset=["data=/a", "software=/b/sources.json"]))
            with self.assertRaises(ValueError):
                bind_software(path, cfg, content + b" ")
            bind_software(path, cfg, content)
            self.assertEqual(cfg["args"]["asset"], ["data=/a", "software=sha256:"+h])
            cfg["args"]["asset"].append("software=/a")
            with self.assertRaises(ValueError):
                bind_software(path, cfg, content)

    def test_subsets_cannot_produce_time_ratios(self):
        with TemporaryDirectory() as d:
            x, y = Path(d)/"x", Path(d)/"y"
            y.mkdir()
            data = dict(checks=dict(scope="selection", trajectory_verified=False))
            (y/"result.json").write_bytes(evaluate.encode(data))
            with patch.object(evaluate, "report", return_value=data):
                with self.assertRaisesRegex(ValueError, "Full independent"):
                    evaluate._compare(y, x, data)
                with self.assertRaisesRegex(ValueError, "independent results"):
                    evaluate.inspect_saved(y, versus=y)
                (y/"result.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "Saved report"):
                    evaluate.inspect_saved(y)
