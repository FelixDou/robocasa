"""Unit tests for Step 3A Closed-Loop Recovery-Gated Budget Evaluation."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.xr1_lead_time import eval_closed_loop_recovery_budget as clb


class TestClosedLoopRecoveryBudget(unittest.TestCase):
    def test_exact_finite_budget_dp_matches_closed_form_geometric(self):
        # 50% success taking 50 steps; 50% failure taking 100 steps; R=0.
        # Budget B = 150:
        #   Try 1 succeeds (0.5)
        #   OR Try 1 fails (100 steps, prob 0.5) -> remaining 50 -> Try 2 succeeds (prob 0.5)
        #   Exact P(success <= 150) = 0.5 + 0.5 * 0.5 = 0.75!
        outcomes = [(1, 50), (0, 100)]
        self.assertAlmostEqual(clb.exact_finite_budget_success_prob(outcomes, 49), 0.0, places=9)
        self.assertAlmostEqual(clb.exact_finite_budget_success_prob(outcomes, 50), 0.5, places=9)
        self.assertAlmostEqual(clb.exact_finite_budget_success_prob(outcomes, 149), 0.5, places=9)
        self.assertAlmostEqual(clb.exact_finite_budget_success_prob(outcomes, 150), 0.75, places=9)
        # Early abort of failures at 50 steps -> within B=150 we get 3 tries: 1 - 0.5^3 = 0.875!
        outcomes_early = [(1, 50), (0, 50)]
        self.assertAlmostEqual(clb.exact_finite_budget_success_prob(outcomes_early, 150), 0.875, places=9)
        # With reset overhead R = 25: try 1 fail costs 75 -> rem 75 -> try 2 succ (50<=75) only (0.75)
        self.assertAlmostEqual(
            clb.exact_finite_budget_success_prob(outcomes_early, 150, reset_overhead=25), 0.75, places=9
        )

    def test_vlm_recovery_gate_saves_self_correction_and_aborts_stalled_failure(self):
        steps = np.array([0, 16, 32, 48, 64, 80, 96, 112], dtype=int)
        # Physical alarm fires at step 48 (idx 3) and stays active through idx 7
        alarm_score = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=float)
        cutoff = 0.5

        # Case 1: Active self-correction — VLM logit rises steadily (+2.0 per step) and episode ends at step 112!
        vlm_sc = {"target": np.array([-6.0, -6.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0], dtype=np.float32)}
        gated_sc, diag_sc = clb.apply_vlm_recovery_gate(
            steps, alarm_score, cutoff, vlm_sc, lookback_decisions=2, gate_delta=1.0, max_defer_steps=80
        )
        self.assertIsNone(gated_sc)
        self.assertTrue(diag_sc["saved_by_gate"])

        # Case 2: Persistent failure — VLM logit is flat/falling (-6.0 throughout) -> immediate abort at step 48!
        vlm_pf = {"target": np.array([-6.0, -6.0, -6.0, -6.5, -7.0, -7.0, -7.0, -7.0], dtype=np.float32)}
        gated_pf, diag_pf = clb.apply_vlm_recovery_gate(
            steps, alarm_score, cutoff, vlm_pf, lookback_decisions=2, gate_delta=1.0, max_defer_steps=80
        )
        self.assertEqual(gated_pf, 48)
        self.assertFalse(diag_pf["deferred"])

        # Case 3: Strict causality — mutating VLM logits AFTER step 48 cannot change immediate abort at step 48
        vlm_future = {"target": np.array([-6.0, -6.0, -6.0, -6.5, +100.0, +100.0, +100.0, +100.0], dtype=np.float32)}
        gated_fut, _ = clb.apply_vlm_recovery_gate(
            steps, alarm_score, cutoff, vlm_future, lookback_decisions=2, gate_delta=1.0, max_defer_steps=80
        )
        self.assertEqual(gated_fut, 48)

    def test_evaluate_closed_loop_controller_and_paired_bootstrap(self):
        episodes = [
            {"rollout_id": "s1", "task": "TaskA", "success": True, "num_steps": 400, "horizon": 1000},
            {"rollout_id": "s2", "task": "TaskA", "success": True, "num_steps": 500, "horizon": 1000},
            {"rollout_id": "f1", "task": "TaskA", "success": False, "num_steps": 1000, "horizon": 1000},
            {"rollout_id": "f2", "task": "TaskA", "success": False, "num_steps": 1000, "horizon": 1000},
        ]
        no_mon = {e["rollout_id"]: None for e in episodes}
        good_mon = {"s1": None, "s2": None, "f1": 400, "f2": 500}

        m0 = clb.evaluate_closed_loop_controller(episodes, no_mon, budget_multipliers=(2.0,))
        m1 = clb.evaluate_closed_loop_controller(episodes, good_mon, budget_multipliers=(2.0,))
        self.assertEqual(m0["realized_fpr"], 0.0)
        self.assertEqual(m1["realized_fpr"], 0.0)
        # Unmonitored mean attempt = (400+500+1000+1000)/4 = 725; monitored = (400+500+400+500)/4 = 450
        self.assertAlmostEqual(m0["mean_attempt_steps_macro"], 725.0, places=1)
        self.assertAlmostEqual(m1["mean_attempt_steps_macro"], 450.0, places=1)
        self.assertGreater(m1["macro_throughput_per_hour"], m0["macro_throughput_per_hour"] * 1.5)
        self.assertGreater(m1["macro_budget_sr"]["2.0H"], m0["macro_budget_sr"]["2.0H"])

        pb = clb.paired_closed_loop_bootstrap(episodes, good_mon, no_mon, budget_mult=2.0, n_boot=200)
        self.assertGreater(pb["macro_throughput_rel_gain"], 0.5)
        self.assertEqual(pb["positive_throughput_tasks"], 1)


if __name__ == "__main__":
    unittest.main()
