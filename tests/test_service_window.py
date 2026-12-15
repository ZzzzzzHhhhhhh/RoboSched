import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj

from robosched.serving.microbatch import ServiceWindow, MicroBatchPolicyServer, MicroBatchPolicyClient


def pending(key, arrival, episode="trial"):
    return Obj(client=key, obs=dict(episode_key=episode), arrived=arrival)


class ServiceWindowTest(unittest.TestCase):
    def window(self, gap=0.1):
        w = ServiceWindow(8)
        w.observe([pending(k, 0) for k in range(9)], 0, 0.16)
        w.observe([pending(k, 0.16 + gap) for k in range(9)], 0.16 + gap, 0.32 + gap)
        return w

    def test_short_wait_for_likely_peers_is_worth_the_service_share(self):
        w = self.window()
        now = 0.51
        end = w.deadline([pending(0, now)], now, 0.070)
        self.assertGreaterEqual(end, 0.52 - 1e-8)
        self.assertLessEqual(end, 0.58)

    def test_no_delay_for_single_late_or_absent_peers(self):
        w = self.window()
        for now in (0.42, 0.80):
            self.assertEqual(w.deadline([pending(0, now)], now, 0.07), now)
        self.assertEqual(w.deadline([pending(i, 0.51) for i in range(8)], 0.51, 0.07), 0.51)

    def test_oldest_bound_includes_prior_queue_time(self):
        w = self.window()
        self.assertLessEqual(w.deadline([pending(0, 0.420)], 0.51, 0.070), 0.49 + 1e-9)

    def test_unrelated_episodes_do_not_add_return_samples(self):
        w = self.window()
        w.observe([pending(0, 0.61, episode="next")], 0.61, 0.8)
        self.assertEqual(w.gap_samples, 9)

    def test_request_and_clock_accounting_in_process(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.sock"
            with self.assertRaises(ValueError):
                MicroBatchPolicyServer(list, socket_path=path, service_wait=True)
            server = MicroBatchPolicyServer(lambda batch: [r["x"] for r in batch],
                                             socket_path=path, adaptive_wait=True,
                                             service_wait=True, record_timing=True)
            server.start()
            try:
                with MicroBatchPolicyClient(path) as client:
                    self.assertEqual(client.act({"x": 5})["action"], 5)
                stats = server.stats()
                self.assertTrue(stats["service_wait"])
                [(arrival, opened, start, finish, size)] = stats["batch_timing"]
                self.assertTrue(arrival <= opened <= start <= finish)
                self.assertEqual(size, 1)
            finally:
                server.stop()
