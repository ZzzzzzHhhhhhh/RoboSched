import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
with patch.object(sys, "path", [str(EXAMPLES), *sys.path]):
    from recipes import normalize, plan, rank


def choices(n):
    return [dict(name=f"arm{i}", workers=10+i, simulation="optimized" if i else "cached",
                 scheduler="capacity" if i else "split") for i in range(n)]


def times(first, rest):
    return {f"arm{i}": dict(seconds=t, cpu_s=400-i, exact=True)
            for i, t in enumerate([first, *rest])}


class TestRecipes(unittest.TestCase):
    def test_timing_total_does_not_depend_on_addition_order(self):
        blocks = [times(100.0, [100.0]), times(0.1, [0.2]), times(0.2, [0.1])]
        for rows in (blocks, blocks[::-1]):
            report = rank(choices(2), rows)
            self.assertEqual([r["seconds"] for r in report["candidates"]], [100.3, 100.3])
            self.assertEqual(report["selected"], "arm1")

    def test_strict_reference_and_supported_options(self):
        ref, candidate = choices(2)
        self.assertEqual(normalize([ref, candidate])[1]["batch_order"], "fifo")
        for change in (dict(name="arm0"), dict(name="../exec"), dict(scheduler="auto"),
                       dict(input_stage="prefetch"), dict(extra=True), dict(workers=False),
                       dict(controller="fused", simulation="fresh"), dict(mesh_passes="sampled"),
                       dict(lp_threads=-1)):
            with self.subTest(override=change), self.assertRaises(ValueError):
                normalize([ref, candidate | change])
        for items in ([ref], [candidate, ref], [ref, ref | dict(name="duplicate")],
                      [ref | dict(batch_order="remaining"), candidate]):
            with self.assertRaises(ValueError):
                normalize(items)

    def test_position_and_predecessor_balance(self):
        for n in range(2, 9):
            reps = 2 if n % 2 else 1
            rounds = n * reps
            rows = plan(choices(n), 0, 1, rounds)
            self.assertEqual(len(rows), 1 + n * rounds)
            adjacent = Counter()
            positions = Counter()
            for i in range(rounds):
                block = rows[1+i*n:1+(i+1)*n]
                self.assertEqual({r["episode_start"] for r in block}, {i})
                ids = [r["workers"] for r in block]
                adjacent.update(zip(ids, ids[1:]))
                positions.update(enumerate(ids))
            self.assertEqual((len(adjacent), set(adjacent.values())), (n*(n-1), {reps}))
            self.assertEqual((len(positions), set(positions.values())), (n*n, {reps}))
        brief = plan(choices(8), 46, 2, 2)
        self.assertEqual(brief[0]["episode_start"], 0)
        self.assertEqual([r["workers"] for r in brief[1:9]], [r["workers"] for r in brief[9:]][::-1])

    def test_exclude_fastest_if_one_trace_changes(self):
        entries = choices(3)
        entries[1].update(input_stage="ahead", batch_order="drain", controller="fused")
        a, b = times(50, [45, 22]), times(50, [40, 30])
        self.assertEqual(rank(entries, [a, b])["selected"], "arm2")
        b["arm2"]["exact"] = False
        result = rank(entries, [a, b])
        self.assertEqual(result["selected"], "arm1")
        self.assertIsNone(result["candidates"][2]["speedup"])
        self.assertEqual(result["candidates"][2]["failed_blocks"], [1])
        flags = result["recommended_flags"]
        self.assertEqual(dict(zip(flags[::2], flags[1::2]))["--batch-order"], "drain")
        a["arm1"]["exact"] = False
        self.assertEqual(rank(entries, [a, b])["selected"], "arm0")

    def test_threshold_and_incomplete_data(self):
        entries = choices(3)
        a, b = times(50, [30, 31]), times(50, [30, 30])
        self.assertEqual(rank(entries, [a, b])["selected"], "arm1")
        self.assertEqual(rank(entries, [a, b], 2)["selected"], "arm2")
        for blocks in [[a], [a, {}], [a, times(50, [40, float("nan")])]]:
            with self.assertRaises(ValueError):
                rank(entries, blocks)
        b["arm0"]["exact"] = False
        with self.assertRaises(ValueError):
            rank(entries, [a, b])
