"""No GPU or simulator dependencies for prefix audit checks."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "examples/libero_sipb"), *sys.path]):
    from check_sim import OBS, audit, cases, first_difference


class PrefixTest(unittest.TestCase):
    def test_interleave_repeated_tasks(self):
        self.assertEqual(cases("3-4,0-0", 48, 2),
                         [(3, 48), (4, 48), (0, 48), (3, 49), (4, 49), (0, 49)])
        for args in [("1-3,3-4", 0, 1), ("0-10", 0, 1), ("0-1", 49, 2), ("0-1", 0, 0)]:
            with self.assertRaises(ValueError):
                cases(*args)

    def test_earliest_change_and_length(self):
        a = [{"x": "a"}, {"x": "b"}]
        self.assertIsNone(first_difference(a, a))
        self.assertEqual(first_difference(a, a[:1]), dict(step=1, fields=["length"]))
        self.assertEqual(first_difference(a, [{}, {"x": "c"}]), dict(step=0, fields=["x"]))

    def test_both_paths_omitting_the_same_frame_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(cases=[(4, 2)], steps=5, chunk=5)
            data = dict(public="a"*64, integration="b"*64)
            trace = [dict(prompt="task", **data)] + [
                dict(done=False, reward="0"*16, action="a"*64, **data) for _ in range(15)]
            row = dict(task=4, episode=2, trace=trace, counters={})

            def save():
                for mode in ("native", "candidate"):
                    (root / f"libero_goal.{mode}.jsonl").write_text(json.dumps(row))

            save()
            with self.assertRaises(ValueError):
                audit(root, "libero_goal", plan)
            trace[10].update({name: "f"*64 for name in OBS})
            save()
            self.assertEqual(audit(root, "libero_goal", plan)["matched"], 1)
            trace[-1].update({name: "unused frame" for name in OBS})
            save()
            with self.assertRaises(ValueError):
                audit(root, "libero_goal", plan)
