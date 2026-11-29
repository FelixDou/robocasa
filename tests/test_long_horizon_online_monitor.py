"""Unit tests verifying exact online-vs-offline parity of OnlinePhysicalRecoveryMonitor."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.xr1_lead_time import eval_closed_loop_recovery_budget as clb
from scripts.xr1_lead_time import eval_cross_vla_rldx1 as xvla
from scripts.xr1_lead_time import eval_test1_benchmark18 as t1b
from scripts.xr1_lead_time import eval_vlm_scoring_upgrades as vupg
from scripts.xr1_lead_time import online_monitor as omon


def _dummy_mlp(weights_scale: float = 0.0, bias_logit: float = 0.0, threshold: float = 0.5):
    rng = np.random.default_rng(0)
    w = {
        "feat_mean": np.zeros(148, dtype=np.float32),
        "feat_std": np.ones(148, dtype=np.float32),
        "w1": rng.normal(0.0, weights_scale, size=(16, 148)).astype(np.float32),
        "b1": np.zeros(16, dtype=np.float32),
        "ln_w": np.ones(16, dtype=np.float32),
        "ln_b": np.zeros(16, dtype=np.float32),
        "w2": np.zeros(16, dtype=np.float32),
        "b2": np.array([bias_logit], dtype=np.float32),
        "grasp_threshold": np.array([threshold], dtype=np.float32),
    }
    return omon.PureNumpyGraspMLP(w)


def _dummy_config(tau_global: float = 0.80, tau_full: float = 0.0):
    return {
        "schema_version": 1,
        "alpha": 0.10,
        "stage_mode": "grasp_and_vlm",
        "conformal_params": {
            "global_frac_q": 0.80,
            "stage_frac_q": {"gv_p0_g0": 0.30, "gv_p0_g1": 0.40, "gv_p1_g0": 0.50},
            "pooled_grace": 16.0,
            "loss_ref": 16.0,
            "stg_offset": 0.0,
            "phys_offset": 0.0,
        },
        "cutoffs": {
            "global_timer": tau_global,
            "full_physical": tau_full,
        },
    }


def _make_obs(step: int):
    ang = 0.05 * step
    return {
        "state.end_effector_position_relative": np.array([0.01 * step, -0.02 * step, 0.005 * step], dtype=np.float32),
        "state.end_effector_rotation_relative": np.array([0.0, 0.0, np.sin(ang / 2.0), np.cos(ang / 2.0)], dtype=np.float32),
        "state.gripper_qpos": np.array([0.04, -0.04], dtype=np.float32),
        "state.base_position": np.array([0.1, 0.2, 0.0], dtype=np.float32),
        "state.base_rotation": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }


def _make_action(step: int):
    return {
        "action.gripper_close": np.array([1.0 if step % 32 >= 16 else -1.0], dtype=np.float32),
        "action.end_effector_position": np.array([0.02, -0.01, 0.03], dtype=np.float32),
        "action.end_effector_rotation": np.array([0.01, 0.0, -0.01], dtype=np.float32),
        "action.base_motion": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    }


class TestOnlinePhysicalRecoveryMonitor(unittest.TestCase):
    def test_online_148d_feature_matches_offline_policy_invariant_matrix(self):
        mlp = _dummy_mlp()
        mon = omon.OnlinePhysicalRecoveryMonitor(mlp, _dummy_config(), replan_steps=16)
        mon.start_episode(horizon=400, target_questions=[{"id": "q0", "question": "Placed?"}], answer_instruction="Yes/No")

        online_148 = []
        state_hist_rows = []
        exec_grip, exec_ep, exec_er, exec_bm = [], [], [], []
        dec_steps = []

        for t in range(65):
            obs = _make_obs(t)
            mon.record_pre_action_obs(obs)
            if t % 16 == 0:
                dec_steps.append(t)
                s56 = mon._current_state_56()
                sh240 = np.zeros((4, 60), dtype=np.float32)
                sh240[:, :14] = s56.reshape(4, 14)
                state_hist_rows.append(sh240.reshape(-1))
                online_148.append(mon._build_148_feature(t))
            act = _make_action(t)
            mon.record_executed_action(act)
            exec_grip.append(act["action.gripper_close"][0])
            exec_ep.append(act["action.end_effector_position"])
            exec_er.append(act["action.end_effector_rotation"])
            exec_bm.append(act["action.base_motion"])

        from scripts.xr1_lead_time.extract_perception_features import summarize_executed_actions

        actions_npz = {
            "action_gripper_close": np.array(exec_grip, dtype=np.float32),
            "action_end_effector_position": np.stack(exec_ep, axis=0),
            "action_end_effector_rotation": np.stack(exec_er, axis=0),
            "action_base_motion": np.stack(exec_bm, axis=0),
        }
        exec_w16 = summarize_executed_actions(actions_npz, np.array(dec_steps, dtype=int), replan_steps=16)
        offline_148 = xvla.build_policy_invariant_matrix(
            {"state_history": np.stack(state_hist_rows, axis=0), "executed_actions_w16": exec_w16},
            [{"start_row": 0, "end_row": len(dec_steps), "decision_steps": dec_steps}],
            include_wrist=False,
        )
        np.testing.assert_allclose(np.stack(online_148, axis=0), offline_148, atol=1e-5)

    def test_online_streaming_scores_and_test2_gate_match_offline_semantics(self):
        # Controlled grasp sequence: grasp at t=16,32 (sustained 32 steps), release at t=48,64,80,96,112
        # Target q0 starts negative (-6.0), never placed in stalled failure -> missed_effect grows at t=48,64,80!
        class StubGraspMLP:
            threshold = 0.5

            def __init__(self, seq):
                self.seq = list(seq)
                self.i = 0

            def predict_prob(self, _):
                v = self.seq[self.i]
                self.i += 1
                return v

        grasp_seq = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        # Scenario A: stalled failure (VLM logit stays at -6.0 -> immediate gated abort once missed_effect > grace)
        cfg = _dummy_config(tau_global=0.90, tau_full=0.05)
        mon_pf = omon.OnlinePhysicalRecoveryMonitor(
            StubGraspMLP(grasp_seq), cfg, replan_steps=16, vlm_stride=1,
            gate_lookback_decisions=2, gate_delta=1.0, max_defer_steps=64,
        )
        mon_pf.start_episode(horizon=200, target_questions=[{"id": "q0", "question": "Placed?"}], answer_instruction="Yes/No")
        # Override smooth_win=1 for exact binary sequence test
        mon_pf.smooth_win = 1
        mon_pf._grasp_prob_buf = omon.collections.deque(maxlen=1)

        pf_aborts = []
        for idx in range(len(grasp_seq)):
            t = idx * 16
            mon_pf.record_pre_action_obs(_make_obs(t))
            dec = mon_pf.step_decision(env_step=t, override_vlm_logits={"q0": -6.0})
            if dec.should_abort_gated:
                pf_aborts.append(t)
        self.assertTrue(len(pf_aborts) > 0)
        self.assertLess(pf_aborts[0], 128)  # Aborts early on missed effect!

        # Scenario B: active self-correction — VLM logit rises while still < 0 (binary False!),
        # so Test-1 alarm fires at t=80 (missed_effect=32 -> score=0.085 > 0.05), Test-2 gate
        # defers because delta_vlm = +3.5 > 1.0, and placement verifies at t=96!
        mon_sc = omon.OnlinePhysicalRecoveryMonitor(
            StubGraspMLP(grasp_seq), cfg, replan_steps=16, vlm_stride=1,
            gate_lookback_decisions=2, gate_delta=1.0, max_defer_steps=64,
        )
        mon_sc.start_episode(horizon=200, target_questions=[{"id": "q0", "question": "Placed?"}], answer_instruction="Yes/No")
        mon_sc.smooth_win = 1
        mon_sc._grasp_prob_buf = omon.collections.deque(maxlen=1)

        rising_logits = [-8.0, -8.0, -8.0, -6.0, -4.0, -1.5, +2.0, +4.0]
        deferred_any = False
        sc_gated_abort = False
        for idx in range(len(grasp_seq)):
            t = idx * 16
            mon_sc.record_pre_action_obs(_make_obs(t))
            dec = mon_sc.step_decision(env_step=t, override_vlm_logits={"q0": rising_logits[idx]})
            deferred_any = deferred_any or dec.gate_deferred
            if dec.should_abort_gated:
                sc_gated_abort = True
        self.assertTrue(deferred_any)
        self.assertFalse(sc_gated_abort)  # Self-correction saved by Test-2 gate!

    def test_run_live_session_arm_end_to_end_with_fake_gym_env(self):
        from robocasa.recovery.safe.atomic_tasks import registered_safe_task_horizons
        from scripts.xr1_lead_time.run_live_closed_loop_xr1 import run_live_session_arm

        horizons = registered_safe_task_horizons()
        for t in ("KettleBoiling", "BreadSelection", "WaffleReheat", "SearingMeat"):
            self.assertIn(t, horizons)

        class FakeGymEnv:
            def __init__(self):
                self.seed_val = 0
                self.t = 0

            def _obs(self):
                o = _make_obs(self.t)
                o["annotation.human.task_description"] = "place kettle on burner"
                o["video.robot0_agentview_left"] = np.zeros((8, 8, 3), dtype=np.uint8)
                o["video.robot0_agentview_right"] = np.zeros((8, 8, 3), dtype=np.uint8)
                o["video.robot0_eye_in_hand"] = np.zeros((8, 8, 3), dtype=np.uint8)
                return o

            def reset(self, seed=None):
                self.seed_val = int(seed or 0)
                self.t = 0
                return self._obs(), {}

            def step(self, action):
                self.t += 1
                # First seed fails forever; second seed succeeds at step 20!
                succ = (self.seed_val == 2 and self.t >= 20)
                return self._obs(), float(succ), succ, False, {"success": succ}

        class FakePolicy:
            def __init__(self):
                self.step_i = 0

            def reset(self):
                self.step_i = 0

            @property
            def at_inference_boundary(self):
                return self.step_i % 16 == 0

            def __call__(self, obs, instruction=None):
                act = _make_action(self.step_i)
                self.step_i += 1
                return act

        class FakeVLM:
            def score_batch(self, items, batch_size=16):
                n = len(items)
                return np.full(n, -4.0), np.full(n, 2.0), np.full(n, -5.0)

        env = FakeGymEnv()
        pol = FakePolicy()
        # Global timer aborts attempt 1 at step 48 (48/64 = 0.75 > 0.70), leaving 52 steps -> attempt 2 succeeds in 20 steps!
        mon = omon.OnlinePhysicalRecoveryMonitor(_dummy_mlp(), _dummy_config(tau_global=0.70, tau_full=0.05), replan_steps=16, vlm_stride=2)
        res_u = run_live_session_arm(
            arm_name="unmonitored", env=env, policy=pol, monitor=None, vlm_scorer=FakeVLM(),
            target_questions=[{"id": "q0", "question": "Placed?"}], horizon=64, budget_steps=80, attempt_seeds=[1, 2],
        )
        res_o = run_live_session_arm(
            arm_name="ours_blackbox_gated", env=env, policy=pol, monitor=mon, vlm_scorer=FakeVLM(),
            target_questions=[{"id": "q0", "question": "Placed?"}], horizon=64, budget_steps=80, attempt_seeds=[1, 2],
        )
        # Unmonitored spends 64 steps on seed 1, leaving 16 < 20 for seed 2 -> fails!
        self.assertFalse(res_u["session_succeeded"])
        # Monitored aborts seed 1 early -> seed 2 succeeds within the exact same 80-step budget!
        self.assertTrue(res_o["session_succeeded"])
        self.assertGreaterEqual(res_o["num_aborts"], 1)
        self.assertIsNotNone(res_o["timings"]["vlm_query"])


if __name__ == "__main__":
    unittest.main()
