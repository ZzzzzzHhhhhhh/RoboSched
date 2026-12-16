"""Exhaustive small-group checks for the optional repeat audit."""
import itertools
import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from robosched.cli.pairs import audit_selection
from robosched.core.spotcheck import decode_rank, miss_probability, sample_ranks, zero_upper

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "examples/libero_sipb"), *sys.path]):
    import evaluate
    import sequence


def table(keys, changed=None):
    manifest = dict(total_records=len(keys), protocol_id="fixed")
    specs = {k: dict(payload=k, expected_results=1, checkpoint_id="ck", group_id="g") for k in keys}
    rows = {(k, "0"): (True, 20) for k in keys}
    proof = {k: dict(inputs="a", actions="b", states="c", public_state="d",
                     exchange_inputs="e", exchange_chunks="f",
                     model_inputs="g" if k[0] != changed else "h") for k in rows}
    return manifest, specs, rows, proof


class SpotCheck(unittest.TestCase):
    def test_all_ranks(self):
        for n in range(1, 10):
            for k in range(1, n+1):
                subsets = list(itertools.combinations(range(n), k))
                self.assertEqual([decode_rank(n, k, i) for i in range(math.comb(n, k))], subsets)
        self.assertEqual(sample_ranks(4, 50, 50), [0]*4)
        for i in (True, -1, 10):
            with self.assertRaises(ValueError):
                decode_rank(5, 2, i)

    def test_every_discrepancy_placement(self):
        for g, n in itertools.product(range(1, 5), range(1, 6)):
            for k in range(1, n+1):
                maxima = [Fraction(0)] * (g*n+1)
                for allocation in itertools.product(range(n+1), repeat=g):
                    p = math.prod(Fraction(math.comb(n-m, k), math.comb(n, k)) for m in allocation)
                    count = sum(allocation)
                    maxima[count] = max(maxima[count], p)
                self.assertEqual(maxima, [miss_probability(g, n, k, i) for i in range(g*n+1)])
                bound = zero_upper(g, n, k)
                self.assertTrue(maxima[bound] > Fraction(1, 20) >= maxima[bound+1])
        self.assertEqual(zero_upper(40, 50, 1), 144)
        self.assertEqual(zero_upper(40, 50, 50), 0)

    def test_check_is_a_separate_job(self):
        first = evaluate.primary(50, 24, "portable", False, 2)
        for k in (1, 3, 50):
            second = evaluate.rerun(50, k, 24, [] if k == 50 else sample_ranks(40, 50, k))
            sequence.validate([first, second])
            if k < 50:
                ids = second["selection"]
                self.assertEqual(len(ids), 40*k)
                self.assertEqual({(s, t) for s, t, _ in ids}, set(evaluate.GROUPS))
            else:
                self.assertEqual(second["episodes"], 50)
        self.assertIsNone(evaluate.rerun(10, 0, 24, []))
        for k in (0, 2, 10, 11):
            with self.assertRaises(ValueError):
                evaluate.rerun(10, k, 24, [0]*39)

    def test_resource_and_priority_switches_are_primary_only(self):
        new = evaluate.primary(1, 24, "direct", False, 2, scheduler="split", worker_nice=6)
        ref = evaluate.rerun(1, 1, 24, [])
        sequence.validate([new, ref])
        self.assertEqual((new["scheduler"], new["worker_nice"]), ("split", 6))
        self.assertNotIn("worker_nice", ref)
        self.assertEqual(ref["input_layout"], "original")
        for kw in [dict(scheduler="auto"), *(dict(worker_nice=k) for k in (-1, True, 20, 1.25))]:
            with self.assertRaises(ValueError):
                evaluate.primary(1, 24, "portable", False, 2, **kw)

    def test_selection_never_becomes_a_full_audit(self):
        base = table(["a", "b", "c"])
        for chosen, ok in [(["c", "a"], True), (["b"], False), (["a", "b", "c"], False)]:
            with patch("robosched.cli.pairs._read", side_effect=[base, table(chosen, "b")]):
                proof = audit_selection(None, None)
            self.assertEqual(proof["selection_verified"], ok)
            self.assertFalse(proof["trajectory_verified"])
            self.assertEqual(proof["unobserved"], 3-len(chosen))
        with patch("robosched.cli.pairs._read", side_effect=[base, base]):
            self.assertTrue(audit_selection(None, None)["trajectory_verified"])
        missing = table(["a", "b"])
        missing[2].pop(("a", "0"))
        for part in (table(["a", "d"]), missing):
            with patch("robosched.cli.pairs._read", side_effect=[base, part]):
                with self.assertRaises(ValueError):
                    audit_selection(None, None)
