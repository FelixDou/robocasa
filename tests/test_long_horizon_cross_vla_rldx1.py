"""Unit tests for Step 2 Cross-VLA Zero-Shot Transfer (XR-1 -> RLDX-1)."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.xr1_lead_time import analyze_recovery_pilot6 as pilot6
from scripts.xr1_lead_time import eval_cross_vla_rldx1 as xvla
from scripts.xr1_lead_time import eval_vla_failure_baselines_benchmark18 as vbase


class TestCrossVlaRldx1(unittest.TestCase):
    def test_extract_active_state_56_matches_padded_slots(self):
        arr = np.zeros((5, 240), dtype=np.float32)
        for slot in range(4):
            arr[:, slot * 60 : slot * 60 + 14] = float(slot + 1)
            arr[:, slot * 60 + 14 : (slot + 1) * 60] = 999.0  # ignored padding
        out = xvla.extract_active_state_56(arr)
        self.assertEqual(out.shape, (5, 56))
        for slot in range(4):
            np.testing.assert_array_equal(out[:, slot * 14 : (slot + 1) * 14], float(slot + 1))

    def test_causal_physical_time_augment_aligns_xr1_and_rldx_timescales(self):
        # Linear ramp x(t) = t / 16.0 sampled at XR-1 cadence (replan=16) vs RLDX cadence (replan=8)
        steps_xr1 = np.array([0, 16, 32, 48, 64], dtype=int)
        steps_rldx = np.array([0, 8, 16, 24, 32, 40, 48, 56, 64], dtype=int)
        X_xr1 = (steps_xr1[:, None] / 16.0).astype(np.float32)
        X_rldx = (steps_rldx[:, None] / 16.0).astype(np.float32)

        aug_xr1 = xvla.causal_physical_time_augment(X_xr1, steps_xr1, delta_env_steps=16)
        aug_rldx = xvla.causal_physical_time_augment(X_rldx, steps_rldx, delta_env_steps=16)

        # At t=16, 32, 48, 64, BOTH XR-1 and RLDX produce exact delta = 1.0 (0.80 s lag)!
        for t in (16, 32, 48, 64):
            ix = int(np.flatnonzero(steps_xr1 == t)[0])
            ir = int(np.flatnonzero(steps_rldx == t)[0])
            np.testing.assert_allclose(aug_xr1[ix], aug_rldx[ir], atol=1e-6)

        # Strict causality: mutating the last row must not affect any earlier row
        X_mut = X_rldx.copy()
        X_mut[-1] = 1234.0
        aug_mut = xvla.causal_physical_time_augment(X_mut, steps_rldx, delta_env_steps=16)
        np.testing.assert_array_equal(aug_rldx[:-1], aug_mut[:-1])

    def test_build_policy_invariant_matrix_prefers_w16_and_handles_wrist(self):
        n = 10
        arrays = {
            "state_history": np.ones((n, 240), dtype=np.float32),
            "executed_actions": np.zeros((n, 18), dtype=np.float32),
            "executed_actions_w16": np.full((n, 18), 3.0, dtype=np.float32),
            "siglip_3cam": np.full((n, 3, 1152), 2.0, dtype=np.float32),
        }
        eps = [
            {"start_row": 0, "end_row": 5, "decision_steps": [0, 8, 16, 24, 32]},
            {"start_row": 5, "end_row": 10, "decision_steps": [0, 8, 16, 24, 32]},
        ]
        M = xvla.build_policy_invariant_matrix(arrays, eps, include_wrist=False)
        self.assertEqual(M.shape, (n, 148))
        # Columns 56:74 come from executed_actions_w16 (= 3.0), NOT executed_actions (= 0.0)
        np.testing.assert_array_equal(M[:, 56:74], 3.0)

        Mw = xvla.build_policy_invariant_matrix(arrays, eps, include_wrist=True)
        self.assertEqual(Mw.shape, (n, (56 + 18 + 1152) * 2))

    def test_any_grasp_label_generic_supports_unseen_composite_tasks(self):
        ep_coffee = {
            "task": "PrepareCoffee",
            "start_row": 0,
            "end_row": 4,
            "predicates_at_decisions": {
                "mug_grasped": [False, True, True, False],
                "mug_under_dispenser": [False, False, False, True],
            },
        }
        y, has_gt = xvla.any_grasp_label_generic(ep_coffee)
        self.assertTrue(has_gt)
        np.testing.assert_array_equal(y, np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32))

        ep_lettuce = {
            "task": "WashLettuce",
            "start_row": 0,
            "end_row": 3,
            "predicates_at_decisions": {"water_on": [False, True, True]},
        }
        y2, has_gt2 = xvla.any_grasp_label_generic(ep_lettuce)
        self.assertFalse(has_gt2)
        np.testing.assert_array_equal(y2, np.zeros(3, dtype=np.float32))

    def test_physical_smoothing_and_double_zeroshot_guard(self):
        p = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        b_xr1 = xvla.causal_smooth_and_threshold_physical(p, 0.75, replan_steps=16, smooth_env_steps=32)
        b_rldx = xvla.causal_smooth_and_threshold_physical(p, 0.75, replan_steps=8, smooth_env_steps=32)
        # Window=2 on XR-1 reaches 1.0 at idx=3; Window=4 on RLDX reaches 0.75 at idx=4
        self.assertTrue(bool(b_xr1[3]))
        self.assertFalse(bool(b_rldx[3]))
        self.assertTrue(bool(b_rldx[4]))

        def _fake_ep(rid, task, success, num_steps=400, horizon=1000, miss_on=False):
            ds = np.arange(0, num_steps, 16, dtype=int)
            miss = np.full(len(ds), -np.inf, dtype=float)
            if miss_on:
                miss[len(ds) // 2 :] = np.arange(len(ds) - len(ds) // 2) * 16.0
            return pilot6.EpisodeData(
                rollout_id=rid,
                task=task,
                seed=0,
                success=success,
                horizon=horizon,
                num_steps=num_steps,
                decision_steps=ds,
                decision_stages=["g_stage_0"] * len(ds),
                stage_entries={"g_stage_0": 0},
                stage_durations={"g_stage_0": num_steps} if success else {},
                release_only_age=np.full(len(ds), -np.inf),
                missed_effect_age=miss,
                loss_age=np.full(len(ds), -np.inf),
                placement_delays=[16] if success else [],
                attempts=[],
                losses=[],
                wrong_grasp_events=[],
            )

        train_eps = [_fake_ep(f"tr_{i}", "PreSoakPan", True, num_steps=400 + (i % 5) * 32) for i in range(30)]
        test_overlap = [_fake_ep("te_0", "PreSoakPan", False, num_steps=1000, miss_on=True)]
        with self.assertRaisesRegex(ValueError, "overlapping tasks"):
            xvla.evaluate_cross_vla_transfer_aligned(train_eps, test_overlap, require_disjoint_tasks=True)

        test_disjoint = [
            _fake_ep("te_s", "PrepareCoffee", True, num_steps=480),
            _fake_ep("te_f", "PrepareCoffee", False, num_steps=1000, miss_on=True),
        ]
        out = xvla.evaluate_cross_vla_transfer_aligned(train_eps, test_disjoint, require_disjoint_tasks=True)
        self.assertTrue(out["strictly_disjoint_tasks"])
        self.assertEqual(out["arms"]["full_physical"]["failures_warned"], 1)

    def test_load_raw_stac_scores_runs_exact_stac_on_rldx_replan8(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rollouts").mkdir()
            chunks = np.zeros((6, 16, 12), dtype=np.float32)
            chunks[3:, :, :] = 1.0
            np.savez(root / "rollouts" / "r1.npz", policy_action_chunks=chunks)
            row = {"rollout_id": "r1", "tensor_path": "rollouts/r1.npz"}
            (root / "manifest.jsonl").write_text(json.dumps(row) + "\n")
            eps = [{"rollout_id": "r1", "start_row": 0, "end_row": 6, "replan_steps": 8}]
            stac = vbase.load_raw_stac_scores([root], eps, exec_horizon=16)
            self.assertIn("r1", stac)
            self.assertEqual(stac["r1"].shape, (6,))
            self.assertEqual(stac["r1"][0], 0.0)
            self.assertGreater(stac["r1"][3], 0.0)


if __name__ == "__main__":
    unittest.main()
