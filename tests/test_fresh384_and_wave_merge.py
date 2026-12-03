"""Unit tests for Fresh-384 frozen Train-10 confirmation and Wave 1+2 live merger."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.xr1_lead_time import analyze_recovery_pilot6 as pilot6
from scripts.xr1_lead_time import eval_fresh384_confirmation as f384
from scripts.xr1_lead_time import merge_live_closed_loop_waves as mwave


def _make_synthetic_bundle(
    root: Path,
    tasks: tuple[str, ...],
    *,
    per_task: int,
    seed_offset: int,
) -> tuple[Path, Path]:
    """Create minimal synthetic perception bundle + VLM bundle + raw action chunks."""
    rng = np.random.default_rng(seed_offset)
    feat_dir = root / "features"
    vlm_dir = root / "vlm"
    run_dir = root / "run"
    feat_dir.mkdir(parents=True, exist_ok=True)
    vlm_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "actions").mkdir(parents=True, exist_ok=True)

    episodes = []
    vlm_episodes = []
    vlm_arrays: dict[str, np.ndarray] = {}
    proprio_list = []
    action_list = []
    dit_list = []
    row_cursor = 0

    for t_idx, task in enumerate(tasks):
        spec = pilot6.TASK_SPECS[task]
        all_rec_preds = sorted(
            {gp for _, gps, _ in spec["placements"] for gp in gps}
            | {tp for _, _, tp in spec["placements"]}
            | set(spec["hold_conditions"])
            | set(spec["wrong_grasps"])
        )
        grasp_preds = {gp for _, gps, _ in spec["placements"] for gp in gps}
        target_preds = [tp for _, _, tp in spec["placements"]]
        for k in range(per_task):
            succ = (k % 2 == 0)
            rid = f"{task}_{seed_offset}_{k:03d}"
            horizon = 320
            n_steps = 160 if succ else 320
            dec_steps = list(range(0, n_steps, 16))
            n_dec = len(dec_steps)

            # Build recovery_observations with a clean grasp + (targets if succ else missed)
            g_start = 32
            g_end = 64
            base_vals = {p: False for p in all_rec_preds}
            g_vals = {p: (p in grasp_preds) for p in all_rec_preds}
            t_vals = {p: (p in target_preds) for p in all_rec_preds}
            if succ:
                rec_obs = [
                    {"environment_step": 0, "values": dict(base_vals)},
                    {"environment_step": g_start, "values": dict(g_vals)},
                    {"environment_step": g_end, "values": dict(t_vals)},
                    {"environment_step": n_steps, "values": dict(t_vals)},
                ]
            else:
                rec_obs = [
                    {"environment_step": 0, "values": dict(base_vals)},
                    {"environment_step": g_start, "values": dict(g_vals)},
                    {"environment_step": g_end, "values": dict(base_vals)},
                    {"environment_step": n_steps, "values": dict(base_vals)},
                ]

            # State history (240-D) and executed_actions_w16 (18-D) encode grasp cleanly
            state_240 = rng.normal(0.0, 0.05, size=(n_dec, 240)).astype(np.float32)
            act_18 = rng.normal(0.0, 0.05, size=(n_dec, 18)).astype(np.float32)
            dit = rng.normal(0.0, 0.1, size=(n_dec, 32)).astype(np.float32)
            preds_at_dec = {p: [] for p in all_rec_preds}
            for i, st in enumerate(dec_steps):
                g_on = g_start <= st < g_end
                t_on = succ and st >= g_end
                for p in all_rec_preds:
                    if p in grasp_preds:
                        preds_at_dec[p].append(g_on)
                    elif p in target_preds:
                        preds_at_dec[p].append(t_on)
                    else:
                        preds_at_dec[p].append(False)
                if g_on:
                    state_240[i, 0] += 3.0
                    act_18[i, 0] += 3.0
                if not succ and st >= g_end:
                    dit[i, 0] += 0.3

            proprio_list.append(state_240)
            action_list.append(act_18)
            dit_list.append(dit)

            # VLM logits reflect every target predicate cleanly
            for tp in target_preds:
                logits = np.full(n_dec, -2.5, dtype=np.float32)
                if succ:
                    for i, st in enumerate(dec_steps):
                        if st >= g_end:
                            logits[i] = 2.5
                vlm_arrays[f"{rid}__{tp}__zoh_logit_diff"] = logits
            vlm_episodes.append({"rollout_id": rid, "task": task, "predicates": list(target_preds)})

            # Raw actions file for ActProbe loader
            act_path = run_dir / "actions" / f"actions--{rid}.npz"
            np.savez_compressed(
                act_path,
                executed_actions=rng.normal(0.0, 0.1, size=(n_steps, 12)).astype(np.float32),
            )

            episodes.append(
                {
                    "rollout_id": rid,
                    "task": task,
                    "seed": seed_offset + t_idx * 100 + k,
                    "success": succ,
                    "horizon": horizon,
                    "num_steps": n_steps,
                    "replan_steps": 16,
                    "decision_steps": dec_steps,
                    "decision_stages": ["s0"] * n_dec,
                    "start_row": row_cursor,
                    "end_row": row_cursor + n_dec,
                    "recovery_observations": rec_obs,
                    "predicates_at_decisions": preds_at_dec,
                    "segments": [],
                }
            )
            row_cursor += n_dec

    (feat_dir / "perception_index.json").write_text(json.dumps({"episodes": episodes}) + "\n")
    np.savez_compressed(
        feat_dir / "perception_features.npz",
        state_history=np.concatenate(proprio_list, axis=0),
        executed_actions_w16=np.concatenate(action_list, axis=0),
        dit_last=np.concatenate(dit_list, axis=0),
    )
    (vlm_dir / "vlm_destination_index.json").write_text(json.dumps({"episodes": vlm_episodes}) + "\n")
    np.savez_compressed(vlm_dir / "vlm_destination_scores.npz", **vlm_arrays)

    # Manifest for raw action chunk lookup
    with (run_dir / "manifest.jsonl").open("w") as f:
        for ep in episodes:
            f.write(
                json.dumps(
                    {
                        "rollout_id": ep["rollout_id"],
                        "task_name": ep["task"],
                        "actions_path": f"actions/actions--{ep['rollout_id']}.npz",
                    }
                )
                + "\n"
            )
    return feat_dir, vlm_dir


def _make_live_session_record(
    task: str,
    s_idx: int,
    att0_seed: int,
    *,
    u_succ: bool,
    g_succ: bool,
    ip_succ: bool,
    reset_overhead: int = 60,
) -> dict:
    def _arm(succ: bool, steps: int, aborts: int, att0_aborted: bool = False, reprompts: int = 0) -> dict:
        rp_events = (
            [{"outcome": "target_verified_resumed", "latched_before": ["p0"]}] * reprompts
            if reprompts
            else []
        )
        return {
            "session_succeeded": succ,
            "total_env_steps": steps,
            "total_budget_steps": steps + aborts * reset_overhead,
            "total_wall_sec": steps * 0.05,
            "total_monitor_sec": steps * 0.001,
            "num_attempts": 1 + aborts,
            "num_aborts": aborts,
            "total_gate_defers": 1 if reprompts else 0,
            "live_saved_by_gate": 1 if (succ and reprompts) else 0,
            "in_place_reprompt_rescues": 1 if (succ and reprompts) else 0,
            "attempts": [
                {
                    "seed": att0_seed,
                    "succeeded": succ and aborts == 0,
                    "aborted": att0_aborted,
                    "reprompt_events": rp_events,
                }
            ],
            "_raw_timings_ms": {
                "xr1_infer": [12.0],
                "grasp_mlp": [0.05],
                "vlm_query": [35.0],
                "monitor_logic": [0.1],
            },
        }

    return {
        "task": task,
        "session_idx": s_idx,
        "horizon": 600,
        "budget_steps": 1200,
        "budget_mult": 2.0,
        "reset_overhead_steps": reset_overhead,
        "llm_graph_gen_ms": 420.0,
        "arms": {
            "unmonitored": _arm(u_succ, 600 if u_succ else 1200, 0),
            "global_timer": _arm(g_succ, 550 if g_succ else 1100, 0 if g_succ else 1),
            "ours_blackbox_in_place_reprompt": _arm(
                ip_succ, 420 if ip_succ else 1000, 0 if ip_succ else 1, reprompts=1 if ip_succ else 0
            ),
        },
    }


class Fresh384AndWaveMergeTests(unittest.TestCase):
    def test_fresh384_zero_leakage_guard(self):
        a = [{"task": "ArrangeTea", "rollout_id": "r1"}]
        b = [{"task": "ArrangeTea", "rollout_id": "r2"}]
        with self.assertRaisesRegex(ValueError, "Task leakage"):
            f384._assert_zero_leakage(a, b)
        c = [{"task": "KettleBoiling", "rollout_id": "r1"}]
        with self.assertRaisesRegex(ValueError, "Rollout ID leakage"):
            f384._assert_zero_leakage(a, c)

    def test_fresh384_confirmation_end_to_end_synthetic(self):
        train_tasks = ("ArrangeBreadBasket", "DeliverStraw", "GarnishPancake", "MakeIceLemonade")
        fresh_tasks = ("KettleBoiling", "BreadSelection")
        with TemporaryDirectory() as td:
            root = Path(td)
            tr_feat, tr_vlm = _make_synthetic_bundle(root / "train", train_tasks, per_task=16, seed_offset=1000)
            fr_feat, fr_vlm = _make_synthetic_bundle(root / "fresh", fresh_tasks, per_task=10, seed_offset=5000)
            out_dir = root / "out"

            def _numpy_ridge_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray):
                mu = X_tr.mean(axis=0, keepdims=True)
                sd = X_tr.std(axis=0, keepdims=True) + 1e-6
                Xtr = np.hstack([(X_tr - mu) / sd, np.ones((len(X_tr), 1))])
                Xev = np.hstack([(X_ev - mu) / sd, np.ones((len(X_ev), 1))])
                y = y_tr.astype(np.float64) * 2.0 - 1.0
                w = np.linalg.solve(Xtr.T @ Xtr + 1.0 * np.eye(Xtr.shape[1]), Xtr.T @ y)
                sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z * 4.0, -30, 30)))
                return sig(Xtr @ w).astype(np.float32), sig(Xev @ w).astype(np.float32)

            summary = f384.run_fresh384_confirmation(
                train_features_dir=tr_feat,
                fresh_features_dir=fr_feat,
                train_runs=[root / "train" / "run"],
                fresh_runs=[root / "fresh" / "run"],
                output_dir=out_dir,
                train_vlm_specs={"mock_vlm": tr_vlm},
                fresh_vlm_specs={"mock_vlm": fr_vlm},
                train_tasks=train_tasks,
                fresh_tasks=fresh_tasks,
                alphas=(0.05, 0.10),
                reset_overheads=(0, 60),
                skip_sota=True,
                grasp_epochs=15,
                n_boot_cl=20,
                grasp_fit_predict_fn=_numpy_ridge_probe,
            )

            self.assertEqual(summary["train_n_episodes"], 64)
            self.assertEqual(summary["fresh_n_episodes"], 20)
            self.assertIn("no_vlm_grasp_stage_only", summary["models"])
            self.assertIn("mock_vlm", summary["models"])
            self.assertIn("simulator_oracle", summary["models"])
            self.assertGreater(summary["frozen_grasp_transfer"]["macro_auroc"], 0.85)
            self.assertGreater(summary["models"]["mock_vlm"]["perception_fresh384"]["macro_raw_auroc"], 0.90)
            self.assertIsNotNone(summary["models"]["mock_vlm"]["proto2b_frozen_train10"])
            self.assertTrue((out_dir / "fresh384_confirmation_summary.json").is_file())

            # Exercise SOTA summary printer with real ci95_frac schema
            summary_with_sota = dict(summary)
            summary_with_sota["sota_baselines"] = {
                "proto2b_frozen_train10": {
                    "alpha_0.05": {
                        "test1_arms": {
                            "global_timer": {"macro_lead_frac": 0.2, "realized_fpr": 0.05, "failure_recall": 1.0},
                            "fiper_rnd_vla__aligned": {"macro_lead_frac": 0.19, "realized_fpr": 0.05, "failure_recall": 1.0},
                        },
                        "test1_vs_global_timer": {
                            "fiper_rnd_vla__aligned": {"mean_gain_frac": -0.01, "ci95_frac": [-0.04, 0.02]},
                        },
                    }
                }
            }
            f384._print_fresh384_summary(summary_with_sota, out_dir / "fresh384_confirmation_summary.json")

    def test_merge_live_waves_pooled_balanced_and_duplicate_seed_guard(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            w1 = root / "wave1" / "sessions"
            w2 = root / "wave2" / "sessions"
            w1.mkdir(parents=True)
            w2.mkdir(parents=True)

            # Wave 1: 2 sessions per task across 2 tasks
            for s in range(2):
                (w1 / f"KettleBoiling__s{s:02d}.json").write_text(
                    json.dumps(_make_live_session_record("KettleBoiling", s, 4500000 + s, u_succ=(s == 0), g_succ=(s == 0), ip_succ=True))
                )
                (w1 / f"ArrangeTea__s{s:02d}.json").write_text(
                    json.dumps(_make_live_session_record("ArrangeTea", s, 4600000 + s, u_succ=False, g_succ=(s == 0), ip_succ=True))
                )

            # Wave 2: partial run (2 KettleBoiling, 1 ArrangeTea + 1 in-flight .tmp.json)
            for s in range(2):
                (w2 / f"KettleBoiling__s{s:02d}.json").write_text(
                    json.dumps(_make_live_session_record("KettleBoiling", s, 6500000 + s, u_succ=False, g_succ=False, ip_succ=True))
                )
            (w2 / "ArrangeTea__s00.json").write_text(
                json.dumps(_make_live_session_record("ArrangeTea", 0, 6600000, u_succ=False, g_succ=True, ip_succ=True))
            )
            (w2 / "ArrangeTea__s01.tmp.json").write_text("{truncated")

            out_json = root / "merged.json"
            payload = mwave.merge_live_waves(
                [("wave1", root / "wave1"), ("wave2", root / "wave2")],
                output_path=out_json,
            )
            self.assertEqual(payload["pooled"]["num_sessions_total"], 7)
            self.assertEqual(payload["unique_att0_seeds_verified"], 7)
            self.assertEqual(payload["pooled"]["sessions_per_task"], {"ArrangeTea": 3, "KettleBoiling": 4})
            self.assertIsNotNone(payload["balanced_by_task"])
            self.assertEqual(payload["balanced_by_task"]["num_sessions_total"], 6)
            self.assertEqual(payload["per_wave"]["wave1"]["num_sessions_total"], 4)
            self.assertEqual(payload["per_wave"]["wave2"]["num_sessions_total"], 3)
            self.assertEqual(payload["pooled"]["arms"]["ours_blackbox_in_place_reprompt"]["session_successes"], 7)
            self.assertTrue(out_json.is_file())

            # Duplicate seed across waves must raise
            (w2 / "ArrangeTea__s02.json").write_text(
                json.dumps(_make_live_session_record("ArrangeTea", 2, 4600000, u_succ=False, g_succ=False, ip_succ=False))
            )
            with self.assertRaisesRegex(ValueError, "Duplicate live session seed"):
                mwave.merge_live_waves([("wave1", root / "wave1"), ("wave2", root / "wave2")])


if __name__ == "__main__":
    unittest.main()
