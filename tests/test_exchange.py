"""A batch peer, SHM slot ID, or adapter mutation must not change the request proof."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from robosched.serving.microbatch import MicroBatchPolicyClient, MicroBatchPolicyServer


class ExchangeTest(unittest.TestCase):
    def server(self, model, cls=MicroBatchPolicyServer):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "model.sock"
        srv = cls(model, socket_path=path, max_batch_size=1)
        srv.start()
        self.addCleanup(srv.stop)
        return path

    @unittest.skipUnless(find_spec("numpy"), "requires numpy")
    def test_request_and_entire_response_including_unused_tail(self):
        import numpy as np

        tail = [0.0]

        def model(rows):
            rows[0]["frames"]["wrist"].fill(17)
            return [[[0.5], list(tail)]]

        path = self.server(model)
        pixels = np.zeros((2, 3, 3), dtype=np.uint8)
        with MicroBatchPolicyClient(path) as first, MicroBatchPolicyClient(path) as second:
            def probe(client, array=pixels, step=0):
                data = dict(prompt="测试", step=step, state=[-0.0, 0.125])
                return client.act(data, frames={"wrist": array}, audit_exchange=True)["exchange"]

            ref = probe(first)
            self.assertEqual(ref, probe(second))
            self.assertNotEqual(ref["inputs"], probe(first, step=1)["inputs"])
            self.assertNotEqual(ref["inputs"], probe(first, pixels.reshape(3, 2, 3))["inputs"])
            self.assertNotEqual(ref["inputs"], probe(first, pixels + 1)["inputs"])
            tail[0] = 1.0
            changed = probe(first)
            self.assertEqual(ref["inputs"], changed["inputs"])
            self.assertNotEqual(ref["chunks"], changed["chunks"])
            self.assertNotIn("exchange", first.act({}, frames={"wrist": pixels}))

    def test_in_transit_change_and_nonfinite_values(self):
        class Corrupt(MicroBatchPolicyServer):
            def _materialize_obs(self, req):
                row = super()._materialize_obs(req)
                row["step"] += 1
                return row

        path = self.server(lambda rows: [[0]], Corrupt)
        with MicroBatchPolicyClient(path) as client:
            with self.assertRaisesRegex(ValueError, "frames="):
                client.act({"frames": {}}, audit_exchange=True)
            with self.assertRaises(ValueError):
                client.act({"step": float("nan")}, audit_exchange=True)
            with self.assertRaisesRegex(RuntimeError, "changed in transit"):
                client.act({"step": 3}, audit_exchange=True)
        path = self.server(lambda rows: [[0, float("inf")]])
        with MicroBatchPolicyClient(path) as client:
            with self.assertRaisesRegex(RuntimeError, "range"):
                client.act({}, audit_exchange=True)
