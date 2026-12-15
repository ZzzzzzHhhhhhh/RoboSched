"""Packing changes only launch boundaries, with no removed or substituted work."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from robosched.backends.command import load_items_jsonl

HERE = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    import bench
    import sequence
    from bundle import plans
    from compare import check_items


def jobs():
    return [
        dict(name="spatial", suite="libero_spatial", tasks=[1, 3], initial=[4, 6, 0]),
        dict(name="extra", selection=[["libero_spatial", 1, 2], ["libero_10", 1, 4]]),
    ]


class TestBundle(unittest.TestCase):
    def test_nested_products(self):
        separate, (combined,) = plans(jobs())
        self.assertEqual([len(x["selection"]) for x in separate], [6, 2])
        chosen = combined["selection"]
        self.assertEqual(bench.selection_suites(chosen), ("libero_10", "libero_spatial"))
        self.assertEqual(chosen[0], ["libero_spatial", 1, 4])
        self.assertEqual(chosen[-1], ["libero_10", 1, 4])
        self.assertEqual(sum((x["selection"] for x in separate), []), chosen)

    def test_incompatible_or_empty(self):
        for value in [[], [dict(name="a", selection=[])], [dict(name="a", selection=None)],
                      [dict(name="a", selection=[["libero_goal", 0, 0]], episodes=1)],
                      [dict(name="a", suite="libero_all", tasks=[1], initial=[0])],
                      [dict(name="a", suite="libero_goal", tasks=[1, 1], initial=[0])],
                      [dict(name="a", suite="libero_goal", tasks=[1], initial=[])],
                      [dict(name="a", suite="libero_goal", tasks=[1], initial=[1], seed=0)],
                      jobs()+[dict(name="third", selection=[["libero_spatial", 3, 0]])],
                      [jobs()[0], dict(jobs()[1], name="spatial")]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                plans(value)
        for invalid in [["libero_goal", True, 0], ["libero_10", 10, 0], ["libero_10", 1],
                        ["libero_10", 1, 50], ["libero_10", 1, -1], ["libero_goal", 1, 1.0]]:
            with self.subTest(row=invalid), self.assertRaises(ValueError):
                sequence.validate([dict(name="a", selection=[invalid])])

    def test_full_workload(self):
        requests = [dict(name=s, suite=s, tasks=list(range(10)), initial=list(range(50)))
                    for s in bench.HORIZONS]
        cells = plans(requests)[1][0]["selection"]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            bench.write_explicit(path/"merged", ((s, f"task-{t:04d}", e) for s, t, e in cells))
            bench.write_items(path/"rect", "0-9", 0, 50, suites=tuple(bench.HORIZONS))
            self.assertEqual((path/"merged").read_bytes(), (path/"rect").read_bytes())
            self.assertEqual(len(load_items_jsonl(path/"merged")), 2000)

    def test_pair_verifier_reconstructs_selected_set(self):
        cells = plans(jobs())[1][0]["selection"]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"work"
            bench.write_explicit(path, ((s, f"task-{t:04d}", e) for s, t, e in cells))
            items = [dict(x.to_dict(), checkpoint_id="m") for x in load_items_jsonl(path)]
        manifest = dict(suite="libero_all", checkpoints=["m"], checkpoint_paths={"m": "/m"},
                        items=items, total_records=8)
        args = dict(selection=cells, tasks=None, episodes=None, checkpoints=["/m"], seed=1)
        proto = dict(suite="libero_all", max_steps=bench.HORIZONS, seed=1)
        check_items(manifest, args, proto)
        for change in (dict(selection=cells[:-1]), dict(selection=cells[:-1]+cells[:1]),
                       dict(selection=[["libero_10", True, 4]]+cells[:-1]), dict(episodes=1),
                       dict(partition="libero_goal"), dict(tasks="0-1")):
            with self.assertRaises(ValueError):
                check_items(manifest, {**args, **change}, proto)
        other = json.loads(json.dumps(manifest))
        other["items"][0]["payload"]["episode"] = 23
        with self.assertRaises(ValueError):
            check_items(other, args, proto)


if __name__ == "__main__":
    unittest.main()

