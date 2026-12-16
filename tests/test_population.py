"""Fixed-precision pool sizing and the cost of overlap on a return path."""
import unittest
from fractions import Fraction

from robosched.core.population import population, size_pool
from robosched.core.return_schedule import fastest_period
from robosched.serving import SIPBProfilePoint, plan_sipb_pipeline


class SizingTest(unittest.TestCase):
    def test_exhaustive_integer_targets(self):
        for r in (1, 2, 3, 4):
            for b in (1, 3):
                for p, e, gap in ((0, 4, 1), (2, 4, 0), (5, 4, 9), (1, 2, 4)):
                    for overlap in (True, False):
                        for mode in ("fixed", "pooled"):
                            kw = dict(routing=mode, overlap=overlap)
                            rows = [population(k, r, b, p, e, gap, **kw) for k in range(1, 49)]
                            for k, row in enumerate(rows, 1):
                                self.assertLessEqual(row.lower, row.upper)
                                self.assertEqual(row.spacing, max(p, e) if overlap else p+e)
                                self.assertEqual(row.separation, p+e+gap)
                                self.assertEqual(row.lower == Fraction(r*b, row.spacing), k >= row.saturation)
                                if mode == "fixed":
                                    parts = [len(range(lane, k, r)) for lane in range(r)]
                                    rates = [fastest_period(n, b, row.spacing, row.separation-row.spacing)
                                             for n in parts if n]
                                    self.assertEqual(row.lower, sum(Fraction(t.requests, t.ticks) for t in rates))
                                if k > 1:
                                    self.assertGreaterEqual(row.lower, rows[k-2].lower)
                            for cap in (3, 13, 48):
                                for target in (Fraction(1), Fraction(9, 10)):
                                    first = next(x for x in rows if x.lower >= rows[cap-1].lower*target)
                                    self.assertEqual(size_pool(cap, r, b, p, e, gap, target=target, **kw), first)

    def test_overlap_does_not_shorten_individual_round_trip(self):
        serial = population(8, 1, 8, 6, 10, 3)
        piped = population(8, 1, 8, 6, 10, 3, overlap=True)
        self.assertEqual((serial.lower, piped.lower), (Fraction(8, 19),) * 2)
        self.assertEqual((serial.spacing, piped.spacing), (16, 10))
        self.assertEqual(population(16, 1, 8, 6, 10, 3, overlap=True).lower, Fraction(8, 10))

    def test_lock_and_vram(self):
        points = [SIPBProfilePoint(8, 0, 10, 5), SIPBProfilePoint(16, 0, 1, 5)]
        args = dict(sim_chunk_ms=2, action_horizon=1, gpu_vram_gib=40, worker_vram_gib=0.0,
                    max_workers=24, max_replicas=2, canonical_b=8)
        fixed = plan_sipb_pipeline(points, **args)
        shared = plan_sipb_pipeline(points, **args, routing="pooled")
        self.assertEqual((fixed.saturation_workers, shared.saturation_workers), (32, 24))
        self.assertEqual((fixed.predicted_steps_per_s, shared.predicted_steps_per_s), (1333.333, 1600))
        self.assertEqual((fixed.canonical_b, shared.canonical_b), (8, 8))
        self.assertEqual(fixed.workers, 16)
        self.assertEqual(shared.workers, 24)
        args.update(gpu_vram_gib=7.3, worker_vram_gib=.1)
        cap = plan_sipb_pipeline(points, **args)
        self.assertEqual((cap.workers, cap.estimated_vram_gib), (3, 5.3))

    def test_no_fallback_to_different_shape(self):
        pt = SIPBProfilePoint(7, 1, 2, 1)
        base = dict(sim_chunk_ms=3, action_horizon=1, gpu_vram_gib=32)
        for bad in (dict(canonical_b=8), dict(canonical_b=True), dict(routing="fixed"),
                    dict(canonical_b=7, routing="bad"), dict(max_replicas=0), dict(max_workers=0),
                    dict(worker_vram_gib=-3), dict(sim_chunk_ms=float("nan"))):
            with self.assertRaises(ValueError):
                plan_sipb_pipeline([pt], **{**base, **bad})
        for frac in (None, 1.0, Fraction(0), Fraction(2)):
            with self.assertRaises(ValueError):
                size_pool(3, 1, 2, 3, 1, 1, target=frac)

