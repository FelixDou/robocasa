"""Local unit tests for Stage 4 (P2b) multi-scale / multi-family VLM scaling pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.xr1_lead_time import eval_vlm_scaling_p2b as p2b


def _build_synthetic_features_and_vlm(root: Path) -> tuple[Path, list[tuple[str, Path]], Path]:
    """Create a minimal 2-train + 1-heldout task bundle (36 episodes) with 3 synthetic VLMs."""
    feat_dir = root / "features"
    feat_dir.mkdir(parents=True)

    # Use real TASK_SPECS tasks so pilot6.extract_episode & _vlm_destination_diagnostics work verbatim!
    # Train: DeliverStraw (target: straw_in_glass), KettleBoiling (heldout; target: kettle_on_stove)
    # Wait: pick 2 train + 1 heldout with simple single-target placements!
    tasks_cfg = [
        ("DeliverStraw", "straw_grasped", "straw_in_glass", True),
        ("ArrangeBreadBasket", "bread_grasped", "bread_in_basket", True),
        ("KettleBoiling", "kettle_grasped", "kettle_on_burner", False),
    ]
    all_eps = []
    grasp_cache = {}
    state_rows, exec_rows, dit_rows, wrist_rows, cam3_rows, act_rows = [], [], [], [], [], []
    vlm_specs_data = {
        "weak_vlm": {"noise": 3.0, "scale": 0.6, "lat_ms": 40.0, "all18": True},
        "mid_vlm": {"noise": 1.2, "scale": 2.0, "lat_ms": 120.0, "all18": True},
        "strong_vlm": {"noise": 0.2, "scale": 4.5, "lat_ms": 220.0, "all18": True},
        "heldout_lora_vlm": {"noise": 0.4, "scale": 4.0, "lat_ms": 120.0, "all18": False},
    }
    vlm_idx_by_model: dict[str, list[dict]] = {k: [] for k in vlm_specs_data}
    vlm_arr_by_model: dict[str, dict[str, np.ndarray]] = {k: {} for k in vlm_specs_data}

    rng = np.random.default_rng(7)
    row_cursor = 0
    for task, g_pred, t_pred, is_train in tasks_cfg:
        # 26 successes + 6 failures per task -> enough successes for Proto 2B (>=25 train succ) & 5-fold!
        outcomes = [True] * 26 + [False] * 6
        for ei, succ in enumerate(outcomes):
            rid = f"{task}_ep{ei:02d}"
            horizon = 320
            n_dec = 12 if succ else 20
            dec_steps = [i * 16 for i in range(n_dec)]
            num_steps = dec_steps[-1] + 16
            g_arr = np.zeros(n_dec, dtype=bool)
            t_arr = np.zeros(n_dec, dtype=bool)
            # Grasp at decision 2..4, release at decision 5
            g_arr[2:5] = True
            if succ:
                t_arr[5:] = True
            # Secondary target for ArrangeBreadBasket
            preds_at_dec = {g_pred: g_arr.astype(int).tolist(), t_pred: t_arr.astype(int).tolist()}
            if task == "ArrangeBreadBasket":
                preds_at_dec["basket_grasped"] = np.zeros(n_dec, dtype=int).tolist()
                preds_at_dec["basket_on_dining_counter"] = (t_arr.astype(int)).tolist()

            rec_obs = []
            for d_i, st in enumerate(dec_steps):
                pdict = {g_pred: bool(g_arr[d_i]), t_pred: bool(t_arr[d_i])}
                if task == "ArrangeBreadBasket":
                    pdict["basket_grasped"] = False
                    pdict["basket_on_dining_counter"] = bool(t_arr[d_i])
                rec_obs.append({"environment_step": int(st), "values": pdict})

            all_eps.append(
                {
                    "rollout_id": rid,
                    "task": task,
                    "seed": ei,
                    "success": succ,
                    "horizon": horizon,
                    "num_steps": num_steps,
                    "replan_steps": 16,
                    "start_row": row_cursor,
                    "end_row": row_cursor + n_dec,
                    "decision_steps": dec_steps,
                    "decision_stages": ["s0"] * n_dec,
                    "predicates_at_decisions": preds_at_dec,
                    "recovery_observations": rec_obs,
                    "segments": [],
                }
            )
            grasp_cache[rid] = g_arr.astype(np.uint8)
            row_cursor += n_dec
            state_rows.append(rng.normal(size=(n_dec, 240)).astype(np.float32))
            exec_rows.append(rng.normal(size=(n_dec, 18)).astype(np.float32))
            dit_rows.append(rng.normal(size=(n_dec, 16)).astype(np.float32))
            wrist_rows.append(rng.normal(size=(n_dec, 8)).astype(np.float32))
            cam3_rows.append(rng.normal(size=(n_dec, 8)).astype(np.float32))
            act_rows.append(rng.normal(size=(n_dec, 36)).astype(np.float32))

            pnames = [t_pred] if task != "ArrangeBreadBasket" else ["bread_in_basket", "basket_on_dining_counter"]
            for mname, mcfg in vlm_specs_data.items():
                if (not mcfg["all18"]) and is_train:
                    continue
                vlm_idx_by_model[mname].append({"rollout_id": rid, "task": task, "predicates": pnames})
                for pn in pnames:
                    y_vec = np.asarray(preds_at_dec[pn], dtype=np.float32)
                    ld = (2.0 * y_vec - 1.0) * mcfg["scale"] + rng.normal(0.0, mcfg["noise"], size=n_dec).astype(np.float32)
                    vlm_arr_by_model[mname][f"{rid}__{pn}__zoh_logit_diff"] = ld

    (feat_dir / "perception_index.json").write_text(json.dumps({"episodes": all_eps}))
    np.savez(
        feat_dir / "perception_features.npz",
        state_history=np.concatenate(state_rows, axis=0),
        executed_actions_w16=np.concatenate(exec_rows, axis=0),
        dit_last=np.concatenate(dit_rows, axis=0),
        wrist_siglip=np.concatenate(wrist_rows, axis=0),
        cam3_siglip=np.concatenate(cam3_rows, axis=0),
        action_chunks=np.concatenate(act_rows, axis=0),
    )
    grasp_path = root / "grasp_cache.npz"
    np.savez(grasp_path, **grasp_cache)

    specs: list[tuple[str, Path]] = []
    for mname, mcfg in vlm_specs_data.items():
        mdir = root / mname
        mdir.mkdir(parents=True)
        (mdir / "vlm_destination_index.json").write_text(json.dumps({"episodes": vlm_idx_by_model[mname]}))
        np.savez(mdir / "vlm_destination_scores.npz", **vlm_arr_by_model[mname])
        (mdir / "latency_benchmark.json").write_text(
            json.dumps({"latency": {"mean_ms": mcfg["lat_ms"], "p50_ms": mcfg["lat_ms"], "p95_ms": mcfg["lat_ms"]}})
        )
        specs.append((mname, mdir))
    return feat_dir, specs, grasp_path


class TestP2bVlmScaling(unittest.TestCase):
    def test_evaluate_vlm_scaling_suite_end_to_end_monotonic_perception(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            feat_dir, specs, grasp_path = _build_synthetic_features_and_vlm(root)
            out_dir = root / "out"
            summ = p2b.evaluate_vlm_scaling_suite(
                features_dir=feat_dir,
                vlm_specs=specs,
                output_dir=out_dir,
                train_tasks=("DeliverStraw", "ArrangeBreadBasket"),
                heldout_tasks=("KettleBoiling",),
                alphas=(0.05, 0.10),
                reset_steps=60,
                grasp_cache_path=grasp_path,
            )
            self.assertTrue((out_dir / "p2b_vlm_scaling_summary.json").is_file())
            models = summ["models"]
            self.assertIn("no_vlm_grasp_stage_only", models)
            self.assertIn("simulator_oracle", models)
            self.assertIn("heldout_lora_vlm", models)
            self.assertEqual(models["heldout_lora_vlm"]["coverage"], "heldout8_only")
            self.assertIsNone(models["heldout_lora_vlm"]["perception_all18"])
            self.assertIsNotNone(models["heldout_lora_vlm"]["perception_heldout8"])

            # Perception AUROC must strictly scale weak < mid < strong <= oracle (1.0)
            a_weak = models["weak_vlm"]["perception_all18"]["macro_raw_auroc"]
            a_mid = models["mid_vlm"]["perception_all18"]["macro_raw_auroc"]
            a_strong = models["strong_vlm"]["perception_all18"]["macro_raw_auroc"]
            self.assertLess(a_weak, a_mid)
            self.assertLess(a_mid, a_strong)
            self.assertLessEqual(a_strong, 1.0)

            # Latency & closed-loop R=60 populated
            self.assertEqual(models["weak_vlm"]["latency"]["mean_ms"], 40.0)
            self.assertIsNotNone(models["strong_vlm"]["closed_loop_alpha10_r60"]["full_physical_gated"])
            self.assertEqual(summ["scaling_correlations"]["n_vlm_points"], 3)


if __name__ == "__main__":
    unittest.main()
