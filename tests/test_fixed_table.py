"""Regression tests for fixed-manifest decisions, WAL replay and delayed outcomes."""

from __future__ import annotations

import itertools
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from robosched.backends.command import (
    CommandBackend,
    build_task_episode_items,
    load_items_jsonl,
)
from robosched.cli.replay import (
    SimNodeSpec,
    simulate_policy,
    simulate_speculative_bias_audit,
)
from robosched.cli.trace_sweep import replay_coordinated
from robosched.core.finite import FinitePairController, PairEvidence, paired_order
from robosched.core.savi import CheckpointSAVIController
from robosched.core.types import WorkItemSpec
from robosched.core.wal import (
    CompletionWAL,
    audit_speculative_parity,
    verify_canonical_integrity,
)
from robosched.runtime.concurrency import ConcurrencyProbe
from robosched.runtime.coordinator import CoordinatorState
from robosched.runtime.coordinator_cli import _expand_items_for_checkpoints


def fixture(g=5, n=15, cks=("first", "second")):
    items = build_task_episode_items([str(i) for i in range(g)], n)
    return _expand_items_for_checkpoints(
        items, {ck: str(i) for i, ck in enumerate(cks)}
    )


def tables(items):
    out = {}
    for it in items:
        out.setdefault(it.checkpoint_id, []).append(it.to_dict())
    return out


def answer(item, ok, progress=0):
    return dict(
        item_id=item["item_id"],
        group_id=item["group_id"],
        records=[
            dict(
                record_id=item["item_id"],
                steps=80,
                elapsed_s=2,
                success=ok,
                progress=progress,
            )
        ],
    )


class TestFixedTable(unittest.TestCase):
    def test_seed_protocol_and_pairing(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "items.jsonl"
            p.write_text(
                '{"task":"x","env_seed":55,"policy_seed":123,"deterministic":false,"max_steps":25}\n'
            )
            item = load_items_jsonl(p)[0]
            self.assertEqual(
                (item.env_seed, item.policy_seed, item.max_steps), (55, 123, 25)
            )
            self.assertFalse(item.deterministic)
            self.assertFalse(WorkItemSpec(0, "i", "g", {}).deterministic)
            with self.assertRaises(ValueError):
                replace(item, deterministic="false")
        items = fixture()
        shuffled = paired_order(items, 41)
        self.assertEqual(shuffled, paired_order(items, 41))
        self.assertNotEqual(shuffled, paired_order(items, 45))
        for a, b in zip(shuffled[:75], shuffled[75:]):
            self.assertEqual(
                (a.payload, a.policy_seed, a.env_seed),
                (b.payload, b.policy_seed, b.env_seed),
            )
        for invalid in (
            items[:-1],
            [replace(items[0], policy_seed=890)] + items[1:],
            [replace(items[0], expected_results=2)] + items[1:],
        ):
            with self.assertRaises(ValueError):
                paired_order(invalid, 41)

    def test_precision_does_not_eliminate(self):
        items = fixture()
        ctrl = CheckpointSAVIController(
            checkpoint_items=tables(items), target_half_width=0.2
        )
        for item in items:
            ctrl.observe(item.checkpoint_id, item.group_id, 1, item_id=item.item_id)
        s = ctrl.summary()
        self.assertEqual(s["precision_stopped"], ["first", "second"])
        self.assertEqual(s["eliminated"], [])
        self.assertEqual(s["decision"], "unresolved")

    def test_prefix_validation(self):
        items = fixture(2, 4)
        ctrl = FinitePairController(checkpoint_items=tables(items))
        it = items[2]
        ctrl.observe("first", it.group_id, 1, item_id=it.item_id)
        self.assertEqual(ctrl.stats["first"].complete_rounds, 0)
        for group, score, iid in [
            (it.group_id, 1, it.item_id),
            ("0", 1, "unknown"),
            ("1", 1, it.item_id),
            ("0", 0.9, items[0].item_id),
        ]:
            with self.assertRaises(ValueError):
                ctrl.observe("first", group, score, item_id=iid)
        self.assertEqual(ctrl.stats["first"].completed_items, 1)

    def test_two_strata_null_enumeration(self):
        seq = [
            tuple(1 if i in inds else -1 for i in range(10))
            for inds in itertools.combinations(range(10), 5)
        ]
        rejects = 0
        for one, two in itertools.product(seq, repeat=2):
            ev = PairEvidence()
            for x, y in zip(one, two):
                pos = int(x > 0) + int(y > 0)
                ev.advance(pos, 2 - pos, 2, 10)
            rejects += int(ev.peak > math.log(20))
        self.assertLessEqual(rejects, 0.05 * len(seq) ** 2)
        self.assertGreater(rejects, 0)

    def test_exact_count_top_two_ties_and_nonwinners(self):
        for values, decision in [
            ((1, 1, 0), "identified"),
            ((1, 1, 1), "tie_at_cutoff"),
        ]:
            entries = fixture(2, 3, ("a", "b", "c"))
            ctrl = FinitePairController(
                checkpoint_items=tables(entries), logical_only=True, top_k=2
            )
            for it in reversed(entries):
                ctrl.observe(
                    it.checkpoint_id,
                    it.group_id,
                    values["abc".index(it.checkpoint_id)],
                    item_id=it.item_id,
                )
            self.assertEqual(ctrl.summary()["decision"], decision)
            self.assertEqual(ctrl.is_pruned("c"), not values[-1])

    def test_replay_inflight_and_winner(self):
        items = fixture(8, 20)
        steps = {
            it.item_id: 100 if it.checkpoint_id == "first" else 300 + int(it.group_id)
            for it in items
        }
        outcomes = {k: v == 100 for k, v in steps.items()}
        args = (
            items,
            steps,
            outcomes,
            [SimNodeSpec("n0", 4, 10), SimNodeSpec("n1", 4, 10)],
        )
        for select in (False, True):
            result = replay_coordinated(
                *args, budget_mode="finite-paired", selection_only=select
            )
            s = result["screening"]
            self.assertEqual(s["retained"], ["first"])
            self.assertEqual(result["completed"] + s["total_saved_items"], len(items))
            self.assertGreater(result["drained"], 0)
            self.assertEqual(s["witnesses"]["second"][0]["rule"], "paired")
            self.assertEqual(s["checkpoints"]["first"]["completed_items"] < 160, select)

    def test_outcome_ordered_extreme_winner_logical(self):
        items = fixture(10, 20)
        ctrl = FinitePairController(checkpoint_items=tables(items), logical_only=True)
        for it in items:
            ok = (it.payload["episode"] >= 4) == (it.checkpoint_id == "first")
            ctrl.observe(it.checkpoint_id, it.group_id, ok, item_id=it.item_id)
            self.assertFalse(ctrl.is_pruned("first"))
        self.assertEqual(ctrl.summary()["retained"], ["first"])


class TestRecovery(unittest.TestCase):
    def test_corrupt_interior_and_torn_tail(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "completed.jsonl"
            log = CompletionWAL(p, async_commit=False)

            def write(i):
                log.append(item_id=i, node_id="g", source="x", result={"r": 1}, t_s=1.0)

            write("a")
            p.write_bytes(p.read_bytes() + b'{"bad":\xf0')
            self.assertEqual(list(log.load_existing()), ["a"])
            write("b")
            self.assertEqual(list(log.load_existing()), ["a", "b"])
            p.write_bytes(b"BAD\n" + p.read_bytes())
            with self.assertRaises(RuntimeError):
                log.load_existing()

    def test_prune_does_not_excuse_invalid_coverage(self):
        for result in (
            {"records": []},
            {"records": [{"success": "false"}]},
            {"item_id": "x", "records": [{"success": True}]},
            {"records": [{"success": True, "cancelled": True}]},
        ):
            out = verify_canonical_integrity(
                canonical_item_ids=["a", "b"],
                completed_results={"a": result},
                expected_total_records=2,
                pruned_item_ids={"b"},
            )
            self.assertFalse(out["coverage_verified"])
        self.assertIsNone(audit_speculative_parity([])["outcome_agreement_rate"])

    def test_resume_rebuild_and_mismatch(self):
        items = fixture(8, 20)
        with tempfile.TemporaryDirectory() as d:
            kwargs = dict(
                policy="cost_aware_rebalance",
                items=items,
                output_dir=Path(d),
                expected_nodes=2,
                backend=CommandBackend(cmd_template="unused", items=items),
                budget_mode="finite-paired",
                pilot_episodes_per_task=0,
                long_poll_s=0.0,
            )
            st = CoordinatorState(**kwargs)
            try:
                for i in ("0", "1"):
                    st.register_node(
                        dict(node_id=i, gpu_device=i, concurrency=1, replicas=1)
                    )
                    st.mark_ready(i)
                for _ in range(60):
                    for i in ("0", "1"):
                        raw = st.pull_work(i, 1)["items"][0]
                        good = raw["checkpoint_id"] == "first"
                        st.report_complete(
                            {"node_id": i, "result": answer(raw, good, int(not good))}
                        )
                    if st.pruned_checkpoints:
                        break
                self.assertEqual(st.pruned_checkpoints, {"second"})
                summary = st.savi.summary()
                saved = set(st.pruned_item_ids)
                self.assertTrue(saved)
            finally:
                st.close()
            manifest = Path(d) / "manifest.json"
            original = manifest.read_bytes()
            with self.assertRaises(ValueError):
                CoordinatorState(**kwargs, resume=True, protocol_id="changed")
            self.assertEqual(original, manifest.read_bytes())
            with self.assertRaises(ValueError):
                CoordinatorState(**kwargs)
            new = CoordinatorState(**kwargs, resume=True)
            try:
                self.assertEqual(summary, new.savi.summary())
                self.assertEqual(new.pruned_item_ids, saved)
                self.assertEqual(new.savi_seed, st.savi_seed)
            finally:
                new.close()

    def test_failure_first_requires_explicit_screening(self):
        items = fixture(1, 3)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "failure_first requires"):
                CoordinatorState(
                    policy="failure_first",
                    items=items,
                    backend=CommandBackend(cmd_template="unused", items=items),
                    output_dir=Path(d),
                    expected_nodes=1,
                )
            self.assertFalse((Path(d) / "manifest.json").exists())

    def test_uniform_checkpoint_batches(self):
        for policy in (
            "modulo",
            "work_stealing",
            "central_fifo",
            "central_lpt",
            "cost_aware_rebalance",
        ):
            items = fixture(1, 3)
            with tempfile.TemporaryDirectory() as d:
                state = CoordinatorState(
                    policy=policy,
                    items=items,
                    backend=CommandBackend(cmd_template="unused", items=items),
                    output_dir=Path(d),
                    expected_nodes=1,
                    pilot_episodes_per_task=0,
                    long_poll_s=0.0,
                )
                try:
                    state.register_node(
                        dict(node_id="x", gpu_device="x", concurrency=6, replicas=1)
                    )
                    state.mark_ready("x")
                    for _ in range(6):
                        resp = state.pull_work("x", 6)
                        if resp["action"] == "done":
                            break
                        self.assertEqual(
                            len({it["checkpoint_id"] for it in resp["items"]}), 1
                        )
                        for it in resp["items"]:
                            state.report_complete(
                                {"node_id": "x", "result": answer(it, True)}
                            )
                    self.assertEqual(state.phase, "complete")
                    self.assertEqual(state.budget_mode, "exact")
                    self.assertIsNone(state.savi)
                    self.assertIsNone(state.failure_first)
                    self.assertEqual(set(state.completed_results), set(state.canonical_item_ids))
                finally:
                    state.close()


class TestPerformanceGuards(unittest.TestCase):
    def test_drift_and_concurrency_integration(self):
        for jobs, node, expected in [
            ([500], SimNodeSpec("n", 1, 10, drift_at_s=10, drift_factor=0.5), 90),
            ([500], SimNodeSpec("n", 1, 10, drift_at_s=10, drift_factor=2), 30),
            ([100, 250], SimNodeSpec("n", 2, 10, batch_b=0.5), 20),
        ]:
            items = [dict(item_id=str(i), group_id="t") for i in range(len(jobs))]
            r = simulate_policy(
                items=items,
                policy="central_fifo",
                node_specs=[node],
                true_steps={str(i): v for i, v in enumerate(jobs)},
            )
            self.assertEqual(r["makespan_s"], expected)
            self.assertGreaterEqual(r["makespan_s"], r["oracle_s"])

    def test_sensitivity_and_pair_direction(self):
        audit = simulate_speculative_bias_audit(redraw_prob=1)
        self.assertGreater(audit["redraw_disagreement"], 0.1)
        self.assertAlmostEqual(
            audit["redraw_race_bias"], audit["unsafe_race_bias"], places=4
        )
        out = audit_speculative_parity(
            [dict(primary_success=True, backup_success=False)]
        )
        self.assertEqual(out["primary_only_successes"], 1)

    def test_concurrency_probe_and_caps(self):
        for faster in (True, False):
            p = ConcurrencyProbe(8)
            clock = 0
            for i in range(160):
                clock += 0.75 if faster and p.target == 6 else 1.0
                p.observe(steps=100, now=clock, remaining=500 - i, ceiling=8)
            self.assertEqual(p.target, 6 if faster else 8)
            self.assertEqual(
                p.observe(steps=100, now=clock + 1, remaining=99, ceiling=0), 0
            )
        p = ConcurrencyProbe(8)
        p.observe(steps=20, now=0, remaining=42, ceiling=8)
        self.assertEqual(p.reason, "short_run")

    def test_screen_requires_parity_speed_and_headroom(self):
        from examples.benchmarks.tune_libero import recommend

        rows = [
            dict(
                case=case,
                scheduler="fifo",
                repeat=r,
                different_success=0,
                different_length=0,
                sampled_free_gib=4,
                paired_process_speedup=10 / s,
                process_s=s,
            )
            for case, s in (("baseline", 10), ("camera", 8))
            for r in range(3)
        ]
        ref = ("baseline", "fifo")
        self.assertEqual(recommend(rows, ref)["chosen"]["case"], "camera")
        self.assertIsNone(recommend(rows, ref, 6)["chosen"])
        rows[-1]["different_success"] = 1
        self.assertEqual(recommend(rows, ref)["chosen"]["case"], "baseline")


class TestCertificateAndRuntime(unittest.TestCase):
    def test_flip_budget_and_strict_cutoff(self):
        # One adversarial flip on each column can erase a two-win lead.
        for gap, expected in ((1, "unresolved"), (2, "unresolved"), (3, "identified")):
            items = fixture(1, 6)
            ctrl = FinitePairController(
                checkpoint_items=tables(items), logical_only=True, max_flips=1
            )
            for item in items:
                ok = item.checkpoint_id == "first" or item.payload["episode"] >= gap
                ctrl.observe(
                    item.checkpoint_id, item.group_id, ok, item_id=item.item_id
                )
            self.assertEqual(ctrl.summary()["decision"], expected)
            self.assertFalse(ctrl.is_pruned("first"))
        with self.assertRaises(ValueError):
            FinitePairController(checkpoint_items=tables(items), max_flips=1)

    def test_priority_reduces_cost_on_repeated_hard_trials(self):
        # One model fails on a superset of the reference's failure set.
        items = fixture(2, 50)
        steps = {i.item_id: 10 for i in items}
        labels = {
            i.item_id: i.payload["episode"]
            >= (10 if i.checkpoint_id == "first" else 12)
            for i in items
        }
        for pilot in (0, 1):
            r = replay_coordinated(
                items,
                steps,
                labels,
                [SimNodeSpec("a", 2, 10)],
                budget_mode="finite-logical",
                policy="failure_first",
                pilot=pilot,
            )
            self.assertEqual(r["screening"]["retained"], ["first"])
            self.assertEqual(
                r["screening"]["checkpoints"]["first"]["completed_items"], 100
            )
            self.assertLess(r["completed"], 200)

    def test_every_binary_completion_is_safe_under_adaptive_order(self):
        # Reveal all failures on the true winner early and successes on others early.
        for labels in itertools.product((0, 1), repeat=9):
            totals = [sum(labels[i : i + 3]) for i in range(0, 9, 3)]
            if len(set(totals)) == 1:
                continue
            best = totals.index(max(totals))
            items = fixture(1, 3, ("a", "b", "c"))
            ctrl = FinitePairController(
                checkpoint_items=tables(items), logical_only=True
            )
            for j in sorted(
                range(9), key=lambda i: labels[i] if i // 3 == best else 1 - labels[i]
            ):
                it = items[j]
                if not ctrl.is_pruned(it.checkpoint_id):
                    ctrl.observe(
                        it.checkpoint_id, it.group_id, labels[j], item_id=it.item_id
                    )
            self.assertEqual(
                ctrl.summary()["retained"],
                [k for k, t in zip("abc", totals) if t == max(totals)],
            )

    def test_nested_checkpoint_change(self):
        from robosched.cli.launcher import checkpoint_stamp

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root / "weights" / "model"
            f.parent.mkdir()
            f.write_bytes(b"first")
            before = checkpoint_stamp(root)
            f.write_bytes(b"second")
            self.assertNotEqual(before, checkpoint_stamp(root))

    def test_openpi_env_and_policy_streams(self):
        from robosched.backends.openpi import OpenPIEpisodeBackend

        seen = []

        class Env:
            def reset(self, seed):
                seen.append(seed)
                return {"policy_seed": -1}

            def step(self, action):
                return {}, 1, True, {"success": True}

        class Client:
            response = {"actions": [5]}

            def infer(self, query):
                seen.append(query["policy_seed"])
                return self.response

        item = WorkItemSpec(0, "i", "g", {}, env_seed=12, policy_seed=45)
        instance = OpenPIEpisodeBackend(
            items=[item],
            env_factory=lambda *_: Env(),
            policy_client_factory=lambda *_: Client(),
        )
        instance.execute_item(
            item, worker_id=0, gpu_device="cpu", scratch_dir=Path(".")
        )
        self.assertEqual(seen, [12, 45])
        Client.response = {"actions": []}
        with self.assertRaises(ValueError):
            instance.execute_item(
                item, worker_id=0, gpu_device="cpu", scratch_dir=Path(".")
            )

    def test_audit_pairs_preserves_flip_direction_and_rejects_seed_change(self):
        from robosched.cli.pairs import audit_pairs

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def run(name, seed, invert):
                rows = [
                    WorkItemSpec(i, str(i), "g", {}, policy_seed=seed) for i in range(3)
                ]
                st = CoordinatorState(
                    policy="central_fifo",
                    items=rows,
                    expected_nodes=1,
                    backend=CommandBackend(cmd_template="unused", items=rows),
                    output_dir=root / name,
                )
                try:
                    st.register_node(
                        dict(node_id="n", gpu_device="cpu", concurrency=3, replicas=1)
                    )
                    st.mark_ready("n")
                    for row in st.pull_work("n", 3)["items"]:
                        st.report_complete(
                            dict(
                                node_id="n",
                                result=answer(row, (row["ordinal"] == 0) ^ invert),
                            )
                        )
                finally:
                    st.close()

            run("left", 2, False)
            run("right", 2, True)
            run("wrong_seed", 3, True)
            s = audit_pairs(root / "left", root / "right")
            self.assertEqual((s["paired"]["lost"], s["paired"]["gained"]), (1, 2))
            with self.assertRaises(ValueError):
                audit_pairs(root / "left", root / "wrong_seed")
