"""Local unit tests for Stage 1 (P0a Direct VLM Judge, P0b SOTA Baselines, P2a Calibration)."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.xr1_lead_time import analyze_recovery_pilot6 as pilot6
from scripts.xr1_lead_time import eval_cross_policy_calibration_p2a as p2a
from scripts.xr1_lead_time import eval_sota_vla_baselines_exact360 as p0b
from scripts.xr1_lead_time import eval_vlm_direct_judge as p0a


def _make_fake_ep(rid: str, task: str, success: bool, horizon: int = 800, frac: float = 0.5, stage_name: str = "g_stage_0") -> pilot6.EpisodeData:
    n_steps = int(round(horizon * frac)) if success else horizon
    ds = np.arange(0, n_steps, 16, dtype=int)
    n = len(ds)
    return pilot6.EpisodeData(
        rollout_id=rid,
        task=task,
        seed=0,
        success=success,
        horizon=horizon,
        num_steps=n_steps,
        decision_steps=ds,
        decision_stages=[stage_name] * n,
        stage_entries={stage_name: 0},
        stage_durations={stage_name: n_steps},
        release_only_age=np.full(n, -np.inf, dtype=float),
        missed_effect_age=np.full(n, -np.inf, dtype=float),
        loss_age=np.full(n, -np.inf, dtype=float),
        placement_delays=[10],
        attempts=[],
        losses=[],
        wrong_grasp_events=[],
    )


class TestP0aDirectVlmJudge(unittest.TestCase):
    def test_prompts_and_causal_sliding_mean(self):
        q, inv = p0a.format_direct_judge_prompt("direct_failure_judge", "Put cup in dishwasher.")
        self.assertIn("Put cup in dishwasher.", q)
        self.assertFalse(inv)
        q2, inv2 = p0a.format_direct_judge_prompt("direct_progress_judge", "Put cup in dishwasher.")
        self.assertIn("progress", q2.lower())
        self.assertTrue(inv2)

        # Verify strict causality: perturbing future index t=6 cannot affect output at t<6
        v1 = np.array([1.0, 2.0, 0.0, 1.0, 2.0, 3.0, -50.0, 50.0])
        v2 = v1.copy()
        v2[6:] = 0.0
        s1 = p0a.causal_sliding_mean_running_max(v1, window=4)
        s2 = p0a.causal_sliding_mean_running_max(v2, window=4)
        np.testing.assert_allclose(s1[:6], s2[:6])
        # Non-decreasing
        self.assertTrue(np.all(np.diff(s1) >= -1e-12))

    def test_eval_from_synthetic_judge_bundle(self):
        rng = np.random.default_rng(0)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fdir, jdir, odir = root / "feat", root / "judge", root / "out"
            fdir.mkdir()
            jdir.mkdir()
            eps = []
            j_arrays = {}
            for ti, task in enumerate(("TaskA", "TaskB")):
                for ei in range(20):
                    succ = ei < 12
                    rid = f"{task}_{ei:02d}"
                    horizon = 800
                    n_steps = int(rng.integers(320, 560)) if succ else horizon
                    ds = np.arange(0, n_steps, 16, dtype=int)
                    eps.append(
                        {
                            "rollout_id": rid,
                            "task": task,
                            "seed": ei,
                            "success": succ,
                            "horizon": horizon,
                            "num_steps": n_steps,
                            "decision_steps": ds.tolist(),
                            "start_row": 0,
                            "end_row": len(ds),
                        }
                    )
                    for jname in p0a.DIRECT_JUDGE_PROMPTS:
                        base = -2.0 if succ else 1.5
                        j_arrays[f"{rid}__{jname}__zoh_logit_diff"] = (
                            base + 0.5 * rng.standard_normal(len(ds))
                        ).astype(np.float32)
            (fdir / "perception_index.json").write_text(json.dumps({"episodes": eps}))
            np.savez_compressed(jdir / "vlm_direct_judge_scores.npz", **j_arrays)

            res = p0a.evaluate_direct_judge_scores(
                fdir, jdir, odir, cohort="rldx1", alphas=(0.10,), num_folds=4
            )
            blk = res["by_alpha"]["alpha_0.10"]["all_5fold"]
            self.assertIn("direct_failure_judge__running_max", blk)
            self.assertIn("direct_judge_ensemble_mean__sliding_mean_w4", blk)
            self.assertTrue((odir / "vlm_direct_judge_eval_rldx1.json").exists())


class TestP2aCrossPolicyCalibration(unittest.TestCase):
    def test_non_grasp_task_router(self):
        # Pure fixture task -> False
        self.assertFalse(
            p2a.is_grasp_manipulation_task(
                "Turn on the sink and manuever the spout to wash all locations of the sink basin.",
                ["sink_spout_wash"],
            )
        )
        # All 5 RLDX manipulation tasks -> True
        for instr, preds in (
            ("Pick up the cup and bowl from the counter, place them in the dishwasher, and close the dishwasher door.", ["cup_in_dishwasher", "bowl_in_dishwasher"]),
            ("Pick the pan and sponge and place them into the sink. Then turn on the water.", ["pan_in_sink", "sponge_in_sink"]),
            ("Pick up the sponge from the counter and clean the cutting board by briefly scrubbing.", ["sponge_on_board"]),
            ("Pick up the bowls on the counter and stack them on top of one another in the cabinet.", ["stacked_bowls"]),
            ("Wash the lettuce in the sink.", ["lettuce_in_sink"]),
        ):
            self.assertTrue(p2a.is_grasp_manipulation_task(instr, preds), f"Expected True for: {instr}")

    def test_few_shot_calibration_curve_reduces_fpr_on_slower_target(self):
        rng = np.random.default_rng(7)
        # Source XR-1: fast successes (~0.45H)
        src = [
            _make_fake_ep(f"s_{i:02d}", "SrcTask", True, 800, float(rng.uniform(0.35, 0.55)))
            for i in range(60)
        ] + [
            _make_fake_ep(f"sf_{i:02d}", "SrcTask", False, 800, 1.0)
            for i in range(20)
        ]
        # Target RLDX-1: 1.5x slower successes (~0.70H) + non-grasp fixture task
        tgt = []
        for t in ("ManipTask", "RinseSinkBasin"):
            for i in range(25):
                tgt.append(_make_fake_ep(f"{t}_s_{i:02d}", t, True, 800, float(rng.uniform(0.55, 0.85))))
            for i in range(15):
                tgt.append(_make_fake_ep(f"{t}_f_{i:02d}", t, False, 800, 1.0))

        res = p2a.evaluate_few_shot_cross_policy_calibration(
            src,
            tgt,
            {"ManipTask": True, "RinseSinkBasin": False},
            alphas=(0.10,),
            n_cal_grid=(0, 10, 20),
            num_draws=10,
            seed=0,
        )
        m_naive0 = res["by_alpha"]["alpha_0.10"]["naive_xr1_unrouted"]["N_0"]["realized_fpr"]["mean"]
        m_cal20 = res["by_alpha"]["alpha_0.10"]["non_grasp_routed_speed_scaled"]["N_20"]["realized_fpr"]["mean"]
        # Uncalibrated slower target has severe FPR inflation; N_cal=20 restores conformal FPR control!
        self.assertGreater(m_naive0, 0.35)
        self.assertLess(m_cal20, 0.20)


class TestP0bSotaBaselineLoaders(unittest.TestCase):
    def test_raw_action_chunk_loader_and_rollout_dicts(self):
        with TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            chunks = np.ones((5, 16, 12), dtype=np.float32)
            np.savez_compressed(rdir / "ep0.npz", policy_action_chunks=chunks)
            (rdir / "manifest.jsonl").write_text(
                json.dumps({"rollout_id": "ep0", "safe_feature_path": "ep0.npz"}) + "\n"
            )
            eps = [{"rollout_id": "ep0", "task": "T1", "success": True, "start_row": 0, "end_row": 5, "replan_steps": 8}]
            loaded = p0b.load_raw_action_chunks([rdir], eps, default_replan_steps=8)
            self.assertIn("ep0", loaded)
            self.assertEqual(loaded["ep0"][0].shape, (5, 16, 12))
            self.assertEqual(loaded["ep0"][1], 8)
            dicts = p0b._make_detector_rollout_dicts(eps, np.zeros((5, 16), dtype=np.float32), loaded, default_replan=8)
            self.assertEqual(dicts[0]["replan_steps"], 8)
            self.assertFalse(dicts[0]["failed"])

    def test_numpy_pca_and_kmeans_no_sklearn(self):
        rng = np.random.default_rng(42)
        X_s = rng.normal(0.0, 1.0, size=(200, 32))
        X_f = rng.normal(4.0, 1.0, size=(40, 32))
        rollouts = [
            {"rollout_id": f"s{i}", "failed": False, "features": X_s[i * 20 : (i + 1) * 20]}
            for i in range(10)
        ] + [
            {"rollout_id": "f0", "failed": True, "features": X_f},
        ]
        det = p0b._NumpyPCAKMeansDetector(seed=0, clusters=4, pca_components=8).fit(rollouts)
        sc_s = det.score(rollouts[0])
        sc_f = det.score(rollouts[-1])
        self.assertEqual(sc_s.shape, (20,))
        self.assertGreater(float(sc_f.mean()), float(sc_s.mean()) + 2.0)


if __name__ == "__main__":
    unittest.main()
