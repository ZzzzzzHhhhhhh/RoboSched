"""Refill, completion, and safe checkpoint boundaries."""

import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from urllib.error import URLError

from robosched.backends.vecenv import (
    AutoRefillVecEnvRunner,
    VecEnvEvalBackend,
    VecStepOutput,
    VectorizedEnvAdapter,
)
from robosched.core.types import WorkItemSpec
from robosched.runtime.agent import run_vecenv_agent
from robosched.runtime.concurrency import RefillWindow
from robosched.runtime.coordinator import CoordinatorState


def item(i, ck="default", length=1):
    return WorkItemSpec(i, str(i), "g", {"h": length}, checkpoint_id=ck)


class Slots(VectorizedEnvAdapter):
    num_envs = 2

    def __init__(self):
        self.left = {}

    def reset_slots(self, slot_indices, items):
        for i, it in zip(slot_indices, items, strict=True):
            self.left[i] = it.payload["h"]
        return [0] * len(items)

    def step_slots(self, active_slots, actions):
        n = len(actions)
        for i in active_slots:
            self.left[i] -= 1
        return VecStepOutput(
            [0] * n, [self.left[i] == 0 for i in active_slots], [True] * n, [1] * n
        )


class TestRefill(TestCase):
    def test_cooldown_never_blocks_drain(self):
        window = RefillWindow()
        self.assertTrue(window.due(1, 0))
        for i, delay in enumerate((0.02, 0.04, 0.08, 0.08)):
            window.observe(1, "wait", i)
            self.assertFalse(window.due(1, i + 0.001))
            self.assertTrue(window.due(1, i + delay))
            self.assertTrue(window.due(2, i))
            self.assertTrue(window.due(0, i))
        window.observe(1, "assign", 4)
        self.assertTrue(window.due(1, 4))

    def test_bounded_static_and_repeated_prefix(self):
        items = [item(i) for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            state = CoordinatorState(
                policy="modulo",
                items=items,
                expected_nodes=1,
                backend=VecEnvEvalBackend(
                    items=items, env_factory=Slots, policy_factory=lambda: None
                ),
                output_dir=Path(tmp),
                lease_timeout_s=0,
                pilot_episodes_per_task=0,
                long_poll_s=0.35,
            )
            try:
                self.assertTrue(
                    state.register_node(
                        {
                            "node_id": "n",
                            "gpu_device": "0",
                            "concurrency": 2,
                            "replicas": 1,
                        }
                    )["batch_complete"]
                )
                state.mark_ready("n")
                first = state.pull_work("n", 1, bounded=True)["items"]
                self.assertEqual(len(first), 1)
                all_items = first + state.pull_work("n", 1)["items"]
                self.assertEqual(len(all_items), 4)
                self.assertEqual(state.pull_work("n", 1, block=False)["action"], "done")
                with (
                    patch.object(
                        state, "_pull_once_locked", return_value={"action": "wait"}
                    ),
                    patch.object(state.work_cv, "wait") as wait,
                ):
                    self.assertEqual(
                        state.pull_work("n", 1, block=False)["action"], "wait"
                    )
                    wait.assert_not_called()
                    state.pull_work("n", 1)
                    wait.assert_called_once()
                rows = [
                    {
                        "item_id": it["item_id"],
                        "group_id": "g",
                        "records": [
                            {
                                "record_id": it["item_id"],
                                "steps": 1,
                                "elapsed_s": 1,
                                "success": True,
                            }
                        ],
                    }
                    for it in all_items
                ]
                with self.assertRaises(ValueError):
                    state.report_many({"node_id": "n", "results": []})
                with self.assertRaises(ValueError):
                    state.report_many(
                        {
                            "node_id": "n",
                            "results": [rows[0], dict(rows[1], item_id="wrong")],
                        }
                    )
                self.assertEqual(len(state.completed_results), 1)
                self.assertTrue(
                    state.report_many({"node_id": "n", "results": rows})["ok"]
                )
                self.assertEqual(len(state.completed_results), 4)
                self.assertEqual(
                    len((Path(tmp) / "completed.jsonl").read_text().splitlines()), 4
                )
            finally:
                state.close()

    def test_bad_slot_shapes_and_mixed_weights(self):
        for batch, error in [
            ([item(1)] * 2, "duplicate"),
            ([item(1), item(2, "b")], "cross-checkpoint"),
            ([item(i) for i in range(3)], "more assigned"),
            ([item(1)], "action count"),
        ]:
            runner = AutoRefillVecEnvRunner(
                env=Slots(),
                act_batch_fn=lambda *a: [],
                pull_items_fn=lambda n, batch=batch: batch,
                report_complete_fn=self.fail,
            )
            with self.assertRaisesRegex(ValueError, error):
                runner.run_until_drained()
        with patch.object(
            Slots, "step_slots", return_value=VecStepOutput([1], [False], [], [1])
        ):
            runner = AutoRefillVecEnvRunner(
                env=Slots(),
                act_batch_fn=lambda *a: [0],
                pull_items_fn=lambda n: [item(0)],
                report_complete_fn=self.fail,
            )
            with self.assertRaisesRegex(ValueError, "step output"):
                runner.run_until_drained()

    def simulate(self, batched=True, fault=False, cancel=False):
        calls = []
        active = ["a"]
        items = [item(0, "a", 3), item(1, "a"), item(2, "b"), item(3, "b")]
        pending = iter([items[:2], [items[2]], [items[3]]])
        seen = []

        def switch(ck, path):
            self.assertEqual(seen, ["1", "0"])
            self.assertEqual((ck, path), ("b", "B"))
            active[0] = ck
            return 0

        def act(obs, live):
            self.assertEqual({it.checkpoint_id for it in live}, set(active))
            return [0] * len(obs)

        def http(url, data, **kwargs):
            kind = url.split("/")[-1]
            if kind == "register":
                return {
                    "initial_checkpoint": "a",
                    "checkpoint_paths": {"b": "B"},
                    "batch_complete": batched,
                }
            if kind == "ready":
                return {"go": True}
            if kind == "pull":
                if fault:
                    raise URLError("disconnected")
                calls.append(data["block"])
                self.assertTrue(data["bounded"])
                batch = next(pending, [])
                return {
                    "action": "assign" if batch else "done",
                    "items": [it.to_dict() for it in batch],
                    "cancel_items": ["2"] if cancel and len(calls) == 2 else [],
                }
            self.assertIn(kind, ("complete", "complete_many"))
            if not batched:
                self.assertEqual(kind, "complete")
            seen.extend(
                [row["item_id"] for row in data["results"]]
                if "results" in data
                else [data["result"]["item_id"]]
            )
            return {"ok": True}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("robosched.runtime.agent.http_json", http),
            patch("robosched.runtime.agent._start_heartbeat_thread"),
        ):
            stats = run_vecenv_agent(
                backend=VecEnvEvalBackend(
                    items=items,
                    env_factory=lambda *a: Slots(),
                    policy_factory=lambda *a: act,
                    switch_ckpt_fn=switch,
                ),
                node_id="n",
                base_url="http://local",
                gpu_device="0",
                concurrency=2,
                replicas=1,
                cpu_cores=None,
                scratch_dir=Path(tmp),
            )
        self.assertEqual(calls[:2], [True, False])
        self.assertEqual(seen, ["1", "0", "3"] if cancel else ["1", "0", "2", "3"])
        return stats

    def test_drain_before_switch(self):
        self.simulate()
        self.simulate(False)
        self.simulate(cancel=True)

    def test_no_false_success_on_network_failure(self):
        with self.assertRaises(URLError):
            self.simulate(fault=True)
