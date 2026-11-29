"""Unit tests for the 18-task standard VLA failure-detection baselines evaluator."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.xr1_lead_time import eval_vla_failure_baselines_benchmark18 as vbase


class VLABaselinesTests(unittest.TestCase):
    def test_mahalanobis_pca_and_knn_cosine_separate_ood_shift(self):
        rng = np.random.default_rng(42)
        center_id = np.zeros(32, dtype=np.float32)
        center_id[0] = 4.0
        center_ood = np.zeros(32, dtype=np.float32)
        center_ood[1] = 4.0
        X_fit = center_id + rng.normal(0.0, 0.5, size=(400, 32)).astype(np.float32)
        X_id = center_id + rng.normal(0.0, 0.5, size=(80, 32)).astype(np.float32)
        X_ood = center_ood + rng.normal(0.0, 0.5, size=(80, 32)).astype(np.float32)
        X_eval = np.concatenate([X_id, X_ood], axis=0)

        _, m_ev = vbase.fit_score_mahalanobis_pca(X_fit, X_eval, pca_dim=16, seed=0)
        self.assertGreater(float(m_ev[80:].mean()), float(m_ev[:80].mean()) + 3.0)

        _, k_ev = vbase.fit_score_knn_cosine(X_fit, X_eval, k=5, seed=0)
        self.assertGreater(float(k_ev[80:].mean()), float(k_ev[:80].mean()) + 0.50)

        # Also test wide feature branch (> 2048 dims, e.g. 3-cam SigLIP)
        Xw_fit = rng.normal(0.0, 1.0, size=(120, 2100)).astype(np.float32)
        Xw_ev = np.concatenate(
            [rng.normal(0.0, 1.0, size=(20, 2100)), rng.normal(3.0, 1.0, size=(20, 2100))],
            axis=0,
        ).astype(np.float32)
        _, mw_ev = vbase.fit_score_mahalanobis_pca(Xw_fit, Xw_ev, pca_dim=16, seed=0)
        self.assertGreater(float(mw_ev[20:].mean()), float(mw_ev[:20].mean()) * 2.0)

    def test_calibrate_and_evaluate_preserves_fpr_and_global_floor(self):
        # 60 clean successes (20 fit, 40 cal) + 40 eval successes + 10 eval failures with early OOD spike
        def _ep(rid, task, success, n_dec):
            return {
                "rollout_id": rid,
                "task": task,
                "seed": 0,
                "success": success,
                "horizon": 400,
                "num_steps": n_dec * 16,
                "decision_steps": (np.arange(n_dec, dtype=int) * 16).tolist(),
            }

        fit_succ = [_ep(f"fs_{i}", "T1", True, 16 + (i % 3)) for i in range(20)]
        cal_succ = [_ep(f"cs_{i}", "T1", True, 16 + (i % 3)) for i in range(40)]
        ev_succ = [_ep(f"es_{i}", "T2", True, 16 + (i % 3)) for i in range(40)]
        ev_fail = [_ep(f"ef_{i}", "T2", False, 25) for i in range(10)]
        ev_all = ev_succ + ev_fail

        rng = np.random.default_rng(1)
        s_fs = {e["rollout_id"]: np.maximum.accumulate(rng.uniform(0.0, 1.0, size=len(e["decision_steps"]))) for e in fit_succ}
        s_cs = {e["rollout_id"]: np.maximum.accumulate(rng.uniform(0.0, 1.0, size=len(e["decision_steps"]))) for e in cal_succ}
        s_ev = {}
        for e in ev_succ:
            s_ev[e["rollout_id"]] = np.maximum.accumulate(rng.uniform(0.0, 1.0, size=len(e["decision_steps"])))
        for e in ev_fail:
            arr = np.full(len(e["decision_steps"]), 0.3)
            arr[5:] = 5.0  # strong early OOD spike at step 80
            s_ev[e["rollout_id"]] = np.maximum.accumulate(arr)

        ag, ast, aal, emx = vbase.calibrate_and_evaluate_score_trajectories(
            fit_succ, cal_succ, ev_all, s_fs, s_cs, s_ev, alpha=0.05
        )
        res = vbase._summarize_baseline_alarms(ev_all, ag, ast, aal, emx)
        self.assertEqual(res["episode_max_auroc"], 1.0)
        self.assertLessEqual(res["standalone"]["realized_fpr"], 0.125)
        self.assertEqual(res["aligned_with_global"]["failure_recall"], 1.0)
        self.assertGreater(
            res["aligned_with_global"]["macro_lead_frac"],
            res["global_timer"]["macro_lead_frac"] + 0.30,
        )

    def test_compute_all_baselines_unsupervised_no_leakage_and_causal(self):
        rng = np.random.default_rng(3)
        n_eps = 12
        n_dec = 10
        eps = []
        for i in range(n_eps):
            eps.append(
                {
                    "rollout_id": f"r_{i}",
                    "task": "T1" if i < 6 else "T2",
                    "seed": i,
                    "success": i % 2 == 0,
                    "horizon": 200,
                    "num_steps": n_dec * 16,
                    "start_row": i * n_dec,
                    "end_row": (i + 1) * n_dec,
                    "decision_steps": (np.arange(n_dec, dtype=int) * 16).tolist(),
                }
            )
        N = n_eps * n_dec
        arrays = {
            "dit_last": rng.normal(size=(N, 32)).astype(np.float32),
            "state_history": rng.normal(size=(N, 12)).astype(np.float32),
            "action_chunks": rng.normal(size=(N, 36)).astype(np.float32),
            "executed_actions": rng.normal(size=(N, 18)).astype(np.float32),
        }
        X_streams = {
            "xr1_dit": arrays["dit_last"],
            "proprio_actions": np.concatenate(
                [arrays["state_history"], arrays["action_chunks"], arrays["executed_actions"]], axis=1
            ),
        }
        fit_eps = eps[:6]
        cal_succ = [e for e in eps[6:10] if e["success"]]
        eval_eps = eps[10:]
        res1 = vbase._compute_all_baselines_for_split(
            X_streams, {}, arrays, fit_eps, cal_succ, eval_eps, include_supervised=False, seed=0
        )
        # Strict causality: mutating the last 3 decisions of eval_eps must not alter decisions [0..6]
        arrays_mut = {k: v.copy() for k, v in arrays.items()}
        for e in eval_eps:
            for k in arrays_mut:
                arrays_mut[k][e["start_row"] + 7 : e["end_row"]] = 999.0
        X_mut = {
            "xr1_dit": arrays_mut["dit_last"],
            "proprio_actions": np.concatenate(
                [arrays_mut["state_history"], arrays_mut["action_chunks"], arrays_mut["executed_actions"]], axis=1
            ),
        }
        res2 = vbase._compute_all_baselines_for_split(
            X_mut, {}, arrays_mut, fit_eps, cal_succ, eval_eps, include_supervised=False, seed=0
        )
        for bname in res1:
            for e in eval_eps:
                np.testing.assert_allclose(
                    res1[bname][2][e["rollout_id"]][:7],
                    res2[bname][2][e["rollout_id"]][:7],
                    atol=1e-5,
                )


if __name__ == "__main__":
    unittest.main()
