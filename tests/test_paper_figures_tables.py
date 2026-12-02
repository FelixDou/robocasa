"""Schema-exact end-to-end unit tests for publication figure & LaTeX table generation."""

from __future__ import annotations

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from scripts.xr1_lead_time.generate_paper_concept_and_method_figures import generate_all_concept_and_method_figures
from scripts.xr1_lead_time.generate_paper_figures_tables import generate_all


def _arm(lead: float, fpr: float = 0.05, rec: float = 1.0) -> dict:
    return {
        "macro_lead_frac": lead,
        "macro_lead_sec": lead * 140.0,
        "realized_fpr": fpr,
        "failure_recall": rec,
    }


def _paired(gain: float, lo: float, hi: float, pos: int = 12, tot: int = 18) -> dict:
    return {
        "mean_gain_frac": gain,
        "mean_gain_sec": gain * 140.0,
        "ci95_frac": [lo, hi],
        "positive_tasks": pos,
        "total_failure_tasks": tot,
    }


def _vla_entry(lead_raw: float, lead_al: float, g: float, rec: float = 0.7, fpr: float = 0.05, pos: int = 8, tot: int = 18) -> dict:
    return {
        "episode_max_auroc": 0.75,
        "global_timer": _arm(g, 0.04, 1.0),
        "standalone": _arm(lead_raw, fpr, rec),
        "aligned_with_global": _arm(lead_al, fpr, 1.0),
        "standalone_minus_global": _paired(lead_raw - g, lead_raw - g - 0.05, lead_raw - g + 0.05, pos, tot),
        "aligned_minus_global": _paired(lead_al - g, lead_al - g - 0.04, lead_al - g + 0.04, pos, tot),
    }


def _rldx_base_entry(lead_raw: float, lead_al: float, g: float, rec: float = 0.25, fpr: float = 0.065) -> dict:
    return {
        "episode_auroc": 0.72,
        "global_timer": _arm(g, fpr, 1.0),
        "standalone": _arm(lead_raw, fpr, rec),
        "aligned_with_G": _arm(lead_al, fpr, rec),
        "standalone_minus_G": _paired(lead_raw - g, -0.05, 0.10, 3, 6),
        "aligned_with_G_minus_G": _paired(lead_al - g, -0.05, 0.11, 3, 6),
    }


def _ours_ev(lead: float, g: float, lo: float, hi: float, arm_k: str = "full_physical", fpr: float = 0.057, rec: float = 1.0, pos: int = 15, tot: int = 18) -> dict:
    return {
        "arms": {"global_timer": _arm(g, 0.036, 1.0), arm_k: _arm(lead, fpr, rec)},
        "paired": {f"{arm_k}_minus_global_timer": _paired(lead - g, lo, hi, pos, tot)},
    }


def _cl_ctrl(fpr: float, tp: float, sr2: float) -> dict:
    return {
        "realized_fpr": fpr,
        "false_aborts": int(round(fpr * 193)),
        "macro_throughput_per_hour": tp,
        "pooled_steps_per_success": round(72000.0 / tp, 1),
        "macro_budget_sr": {
            "1.5H": max(0.0, sr2 - 0.06),
            "2.0H": sr2,
            "3.0H": min(0.99, sr2 + 0.09),
            "5.0H": min(0.995, sr2 + 0.15),
        },
    }


def _cl_pair(gain: float, lo: float, hi: float) -> dict:
    return {
        "macro_throughput_rel_gain": gain,
        "macro_throughput_rel_ci95": [lo, hi],
        "macro_budget_sr_gain": gain * 0.25,
    }


def _build_fixture(root: Path) -> None:
    (root / "oracle_all18_summary.json").write_text(
        json.dumps({"oracle_hierarchy": _ours_ev(0.2854, 0.2195, 0.022, 0.111, fpr=0.057, rec=0.892, pos=14, tot=18)})
    )

    vla_keys = [
        "action_chunk_dispersion__running_max",
        "stac_action_inconsistency__running_max",
        "mahalanobis_proprio_pca32__running_max",
        "mahalanobis_siglip3cam_pca64__running_max",
        "knn_cosine_siglip3cam_k5__running_max",
        "mahalanobis_dit_pca64__running_max",
        "safe_mlp_siglip3cam__running_max",
        "safe_mlp_proprio__running_max",
        "safe_lstm_dit__running_max",
        "safe_mlp_dit__running_max",
    ]
    vla_p1 = {k: _vla_entry(0.10 + 0.02 * i, 0.14 + 0.015 * i, 0.2238, rec=0.63 if "safe" in k else 0.3) for i, k in enumerate(vla_keys)}
    vla_p2b = {k: _vla_entry(0.05 + 0.015 * i, 0.08 + 0.013 * i, 0.1565, rec=0.45 if "safe" in k else 0.2, pos=3, tot=8) for i, k in enumerate(vla_keys)}
    (root / "vla_baselines_benchmark18.json").write_text(
        json.dumps(
            {
                "protocol1_all18_5fold_5pct_fpr": vla_p1,
                "protocol2b_10to8_zero_shot_transfer_5pct_fpr": vla_p2b,
            }
        )
    )

    def _make_t1(grasp_auc: float, lead_a18: float, lead_pb: float) -> dict:
        return {
            "grasp_transfer_10to8": {
                "heldout_pooled_auroc": grasp_auc,
                "heldout_pooled_metrics": {"f1": grasp_auc - 0.20},
            },
            "baseline_placement_transfer_10to8": {
                "siglip_3cam": {"heldout_universal_any_placement_auroc": 0.4562},
                "proprio_actions": {"heldout_universal_any_placement_auroc": 0.5757},
                "xr1_dit": {"heldout_universal_any_placement_auroc": 0.5744},
            },
            "vlm_destination_diagnostics_heldout8": {
                "zeroshot_hand": {"universal_any_placement_auroc": 0.7302, "macro_raw_auroc": 0.7041, "macro_raw_zs_f1": 0.4334},
                "lora10_hand": {"universal_any_placement_auroc": 0.7820, "macro_raw_auroc": 0.8052, "macro_raw_zs_f1": 0.5207},
            },
            "all18_end_to_end_5pct_fpr": {
                "grasp_stage_only_all18_aligned": _ours_ev(0.2355, 0.2134, -0.004, 0.052, fpr=0.042, pos=8, tot=18),
                "zeroshot_hand__gv_raw_hard_verholds__all18_aligned": _ours_ev(lead_a18 - 0.007, 0.2134, 0.021, 0.105, fpr=0.052, pos=14, tot=18),
                "zeroshot_hand__gv_raw_soft_verholds__all18_aligned": _ours_ev(lead_a18, 0.2134, 0.031, 0.113, fpr=0.057, pos=15, tot=18),
            },
            "protocol_b_aligned_zero_shot_transfer_10to8": {
                "univ_grasp_stage_only_no_vlm": _ours_ev(0.2224, 0.1954, 0.001, 0.063, arm_k="stage_clock", fpr=0.026, pos=4, tot=8),
                "llm_graph_zs__grasp_raw_hard_verholds": _ours_ev(lead_pb, 0.1954, 0.002, 0.178, fpr=0.066, pos=6, tot=8),
            },
        }

    (root / "test1_proprio_summary.json").write_text(json.dumps(_make_t1(0.9436, 0.2846, 0.2319)))
    (root / "test1_dit_summary.json").write_text(json.dumps(_make_t1(0.9659, 0.2841, 0.2795)))

    (root / "test2_all18_summary.json").write_text(
        json.dumps(
            {
                "num_tasks": 18,
                "cohort_counts": {
                    "by_task": {f"Task{i}": {"pairs": 2 if i < 5 else 1} for i in range(6)}
                },
                "matched_pairs_summary": {
                    "pre_restore": {
                        "n_valid_pairs": 11,
                        "univariate_wins": {
                            "vlm_logit_delta": {"n_pairs": 11, "self_corr_higher": 11, "sign_test_p": 0.0010, "mean_sc": 7.50, "mean_pf": -5.84},
                            "vlm_logit_delta_onset": {"n_pairs": 11, "self_corr_higher": 11, "sign_test_p": 0.0010, "mean_sc": 6.45, "mean_pf": -5.64},
                            "vlm_logit_last": {"n_pairs": 11, "self_corr_higher": 10, "sign_test_p": 0.0117, "mean_sc": 1.48, "mean_pf": -8.70},
                            "prop_state_drift_conf": {"n_pairs": 11, "self_corr_higher": 10, "sign_test_p": 0.0117, "mean_sc": 8.26, "mean_pf": 4.17},
                            "dit_cos_conf": {"n_pairs": 11, "self_corr_higher": 7, "sign_test_p": 0.5488, "mean_sc": 0.72, "mean_pf": 0.69},
                        },
                        "paired_classifiers": {
                            "visual_vlm_dynamics": {"n_pairs": 11, "loto_pair_wins": 10, "loto_sign_p": 0.0117, "loto_auroc": 0.8926},
                            "fused_continuation": {"n_pairs": 11, "loto_pair_wins": 9, "loto_sign_p": 0.0654, "loto_auroc": 0.7769},
                            "same_input_clock": {"n_pairs": 11, "loto_pair_wins": 8, "loto_sign_p": 0.2266, "loto_auroc": 0.5455},
                        },
                    },
                    "pre_regrasp": {
                        "n_valid_pairs": 11,
                        "univariate_wins": {
                            "vlm_logit_delta": {"n_pairs": 11, "self_corr_higher": 8, "sign_test_p": 0.2266, "mean_sc": 0.89, "mean_pf": -4.86},
                            "vlm_logit_delta_onset": {"n_pairs": 11, "self_corr_higher": 7, "sign_test_p": 0.3438, "mean_sc": 0.45, "mean_pf": -4.10},
                            "vlm_logit_last": {"n_pairs": 11, "self_corr_higher": 7, "sign_test_p": 0.5488, "mean_sc": -2.10, "mean_pf": -6.50},
                            "prop_state_drift_conf": {"n_pairs": 11, "self_corr_higher": 6, "sign_test_p": 1.0000, "mean_sc": 4.20, "mean_pf": 4.00},
                            "dit_cos_conf": {"n_pairs": 11, "self_corr_higher": 9, "sign_test_p": 0.0654, "mean_sc": 0.737, "mean_pf": 0.681},
                        },
                        "paired_classifiers": {
                            "visual_vlm_dynamics": {"n_pairs": 11, "loto_pair_wins": 6, "loto_sign_p": 1.0000, "loto_auroc": 0.6281},
                            "fused_continuation": {"n_pairs": 11, "loto_pair_wins": 7, "loto_sign_p": 0.5488, "loto_auroc": 0.5868},
                            "same_input_clock": {"n_pairs": 11, "loto_pair_wins": 8, "loto_sign_p": 0.2266, "loto_auroc": 0.5868},
                        },
                    },
                }
            }
        )
    )

    def _make_rldx(g: float, boost: float) -> dict:
        return {
            "perception_cross_vla_grasp": {
                "rldx_zeroshot_all_gt": {"auroc": 0.9606, "f1": 0.7467},
                "rldx_zeroshot_unseen_tasks_gt": {"auroc": 0.9257, "f1": 0.7200},
                "rldx_zeroshot_plus_wrist_gt": {"auroc": 0.5520, "f1": 0.3068},
                "rldx_indomain_5fold_upper_bound": {
                    "rldx_indomain_proprio_inv": {"auroc": 0.9695},
                    "rldx_indomain_msat": {"auroc": 0.9705},
                },
                "by_task": {
                    "PreSoakPan": {"unseen_task": False, "auroc": 0.9904, "f1": 0.8294},
                    "LoadDishwasher": {"unseen_task": False, "auroc": 0.9756, "f1": 0.7433},
                    "ScrubCuttingBoard": {"unseen_task": True, "auroc": 0.9377, "f1": 0.7826},
                    "StackBowlsCabinet": {"unseen_task": True, "auroc": 0.9182, "f1": 0.6583},
                },
            },
            "protocol_RA_rldx_5fold_aligned": {
                "xr1_blackbox__grasp_stage_only_no_vlm": _ours_ev(g + boost - 0.008, g, 0.015 if boost > 0.03 else -0.008, 0.091, fpr=0.087, rec=0.905, pos=6, tot=6),
                "xr1_blackbox__llm_zs__grasp_stage": _ours_ev(g + boost - 0.003, g, 0.018 if boost > 0.03 else -0.006, 0.096, fpr=0.065, rec=0.905, pos=5, tot=6),
                "xr1_blackbox__llm_lora10__grasp_stage": _ours_ev(g + boost, g, 0.019 if boost > 0.03 else -0.002, 0.101, fpr=0.065, rec=0.905, pos=5, tot=6),
            },
            "rldx_indomain_vla_baselines": {
                "global_timer": _arm(g, 0.087, 1.0),
                "methods": {
                    "stac_single_exact__running_max": _rldx_base_entry(0.086, 0.083, g + 0.06, rec=0.176),
                    "stac_single_exact__running_mean": _rldx_base_entry(0.160, 0.167, g + 0.06, rec=0.270),
                    "stac_single_exact__cumulative_sum": _rldx_base_entry(0.195, 0.192, g + 0.06, rec=0.622),
                    "safe_mlp_rldx_msat__running_max": _rldx_base_entry(0.137, 0.138, g + 0.06, rec=0.311),
                    "safe_lstm_rldx_msat__running_max": _rldx_base_entry(0.153, 0.153, g + 0.06, rec=0.297),
                    "knn_cosine_rldx_msat_k5__running_max": _rldx_base_entry(0.132, 0.152, g + 0.06, rec=0.230),
                    "safe_mlp_proprio_inv__running_max": _rldx_base_entry(0.079, 0.066, g + 0.06, rec=0.176),
                },
            },
            "xr1_to_rldx_zeroshot_vla_baselines": {
                "safe_mlp_proprio_inv__running_max": _rldx_base_entry(0.152, 0.121, 0.121, rec=0.351),
                "mahalanobis_proprio_inv__running_max": _rldx_base_entry(0.084, 0.040, 0.215, rec=0.176),
                "mahalanobis_siglip3cam__running_max": _rldx_base_entry(0.052, 0.020, 0.240, rec=0.068),
            },
        }

    (root / "cross_vla_rldx1_alpha05.json").write_text(json.dumps(_make_rldx(0.0228, 0.0237)))
    (root / "cross_vla_rldx1_alpha10.json").write_text(json.dumps(_make_rldx(0.0584, 0.0587)))
    (root / "rldx_vlm_predicate_auroc.json").write_text(
        json.dumps({"macro_zs_auroc": 0.8307, "macro_lora_auroc": 0.8587, "predicates": [{"task": "PreSoakPan"}] * 7})
    )

    def _cl_alpha_block(a: float, base_tp: float = 26.19) -> dict:
        ctrls = {
            "global_timer": _cl_ctrl(a, base_tp + 2.5, 0.785),
            "safe_mlp_proprio__raw": _cl_ctrl(a * 0.9, base_tp + 1.8, 0.772),
            "safe_mlp_dit__raw": _cl_ctrl(a * 0.9, base_tp + 3.0, 0.777),
            "ours_blackbox_gv__ungated": _cl_ctrl(a, base_tp + 3.3, 0.798),
            "ours_blackbox_gv__vlm_gate_d0.5": _cl_ctrl(a * 0.8, base_tp + 3.8 + a * 3.0, 0.803),
            "oracle_full__ungated": _cl_ctrl(a * 0.9, base_tp + 4.8, 0.818),
            "oracle_full__vlm_gate_d1.0": _cl_ctrl(a * 0.85, base_tp + 4.5, 0.810),
        }
        return {
            "controllers": ctrls,
            "paired_vs_no_monitor": {k: _cl_pair(0.197 if "vlm_gate" in k else 0.14, 0.095 if "vlm_gate" in k else -0.02, 0.29) for k in ctrls},
            "paired_vs_global_timer": {k: _cl_pair(0.053 if "vlm_gate" in k else 0.02, 0.004 if "vlm_gate" in k else -0.05, 0.164) for k in ctrls if k != "global_timer"},
        }

    rldx_ctrls = {
        "global_timer": _cl_ctrl(0.087, 18.57, 0.574),
        "safe_mlp_rldx_msat__raw": _cl_ctrl(0.065, 19.90, 0.620),
        "stac_single_exact_mean__raw": _cl_ctrl(0.065, 21.14, 0.644),
        "ours_xr1_zeroshot_llm_lora10__ungated": _cl_ctrl(0.065, 20.10, 0.625),
        "ours_xr1_zeroshot_llm_lora10__vlm_gate_d0.5": _cl_ctrl(0.065, 20.10, 0.625),
    }
    (root / "closed_loop_recovery_budget.json").write_text(
        json.dumps(
            {
                "xr1_all18": {
                    "reset_0steps": {
                        "no_monitor": _cl_ctrl(0.0, 26.19, 0.748),
                        "by_alpha": {f"alpha_{a:.2f}": _cl_alpha_block(a) for a in (0.05, 0.10, 0.15, 0.20)},
                    },
                    "reset_60steps": {
                        "no_monitor": _cl_ctrl(0.0, 24.80, 0.746),
                        "by_alpha": {"alpha_0.05": _cl_alpha_block(0.05, 24.8), "alpha_0.10": _cl_alpha_block(0.10, 24.8)},
                    },
                },
                "rldx1_6tasks": {
                    "reset_0steps": {
                        "no_monitor": _cl_ctrl(0.0, 19.60, 0.618),
                        "by_alpha": {
                            "alpha_0.10": {
                                "controllers": rldx_ctrls,
                                "paired_vs_no_monitor": {k: _cl_pair(-0.045 if k == "global_timer" else 0.023, -0.10, 0.12) for k in rldx_ctrls},
                                "paired_vs_global_timer": {k: _cl_pair(0.079, -0.02, 0.18) for k in rldx_ctrls if k != "global_timer"},
                            }
                        },
                    }
                },
            }
        )
    )

    live_tasks = ["BreadSelection", "KettleBoiling", "SearingMeat", "WaffleReheat"]
    (root / "live_closed_loop_summary.json").write_text(
        json.dumps(
            {
                "num_sessions_total": 24,
                "tasks": live_tasks,
                "arms": {
                    "unmonitored": {
                        "sessions": 24, "session_successes": 17, "pooled_session_sr": 0.7083, "macro_session_sr": 0.7083,
                        "macro_throughput_per_hour": 20.56, "pooled_throughput_per_hour": 13.90,
                        "pooled_steps_per_success": 5180.8, "total_wall_sec": 6425.3,
                        "by_task": {
                            "BreadSelection": {"sessions": 6, "session_successes": 3, "throughput_per_hour": 12.5},
                            "KettleBoiling": {"sessions": 6, "session_successes": 6, "throughput_per_hour": 51.2},
                            "SearingMeat": {"sessions": 6, "session_successes": 4, "throughput_per_hour": 8.6},
                            "WaffleReheat": {"sessions": 6, "session_successes": 4, "throughput_per_hour": 9.9},
                        },
                    },
                    "global_timer": {
                        "sessions": 24, "session_successes": 15, "pooled_session_sr": 0.6250, "macro_session_sr": 0.6250,
                        "macro_throughput_per_hour": 16.79, "pooled_throughput_per_hour": 12.13,
                        "pooled_steps_per_success": 5934.6, "total_wall_sec": 6519.5,
                        "by_task": {
                            "BreadSelection": {"sessions": 6, "session_successes": 3, "throughput_per_hour": 12.7},
                            "KettleBoiling": {"sessions": 6, "session_successes": 5, "throughput_per_hour": 37.8},
                            "SearingMeat": {"sessions": 6, "session_successes": 3, "throughput_per_hour": 6.2},
                            "WaffleReheat": {"sessions": 6, "session_successes": 4, "throughput_per_hour": 10.4},
                        },
                    },
                    "ours_blackbox_gated": {
                        "sessions": 24, "session_successes": 18, "pooled_session_sr": 0.7500, "macro_session_sr": 0.7500,
                        "macro_throughput_per_hour": 22.79, "pooled_throughput_per_hour": 15.50,
                        "pooled_steps_per_success": 4643.9, "total_wall_sec": 6635.2,
                        "by_task": {
                            "BreadSelection": {"sessions": 6, "session_successes": 3, "throughput_per_hour": 12.5},
                            "KettleBoiling": {"sessions": 6, "session_successes": 6, "throughput_per_hour": 55.8},
                            "SearingMeat": {"sessions": 6, "session_successes": 4, "throughput_per_hour": 8.6},
                            "WaffleReheat": {"sessions": 6, "session_successes": 5, "throughput_per_hour": 14.3},
                        },
                    },
                },
                "realtime_latency": {
                    "xr1_infer": {"n": 5232, "mean_ms": 379.696, "p50_ms": 387.380, "p95_ms": 534.256},
                    "grasp_mlp": {"n": 5246, "mean_ms": 0.243, "p50_ms": 0.227, "p95_ms": 0.275},
                    "vlm_query": {"n": 2635, "mean_ms": 263.262, "p50_ms": 262.778, "p95_ms": 484.287},
                    "monitor_logic": {"n": 5246, "mean_ms": 0.016, "p50_ms": 0.017, "p95_ms": 0.023},
                    "amortized_monitor_ms_per_800ms_chunk": 131.89,
                    "realtime_budget_fraction_pct": 16.49,
                },
            }
        )
    )

    sdir = root / "live_sessions"
    sdir.mkdir()
    for t in live_tasks:
        for idx in range(6):
            B = 8100 if t == "WaffleReheat" else 4000
            is_rescue = t == "WaffleReheat" and idx == 3
            is_g_kill = t == "SearingMeat" and idx == 1
            rec = {
                "task": t,
                "session_idx": idx,
                "budget_steps": B,
                "arms": {
                    "unmonitored": {"session_succeeded": not is_rescue, "total_env_steps": B if is_rescue else B // 2, "num_aborts": 0},
                    "global_timer": {"session_succeeded": (not is_rescue) and (not is_g_kill), "total_env_steps": B if (is_rescue or is_g_kill) else B // 2, "num_aborts": 1 if is_g_kill else 0},
                    "ours_blackbox_gated": {"session_succeeded": True, "total_env_steps": 6460 if is_rescue else B // 2, "num_aborts": 2 if is_rescue else 0},
                },
            }
            (sdir / f"{t}_s{idx:02d}.json").write_text(json.dumps(rec))


def _build_stage1to4_fixture(root: Path) -> None:
    s14 = root / "stages1to4"
    s14.mkdir(parents=True, exist_ok=True)

    # P0b SOTA baselines (XR-1 & RLDX-1)
    sota_methods = [
        "fiper_rnd_vla__running_max",
        "pca_kmeans_vla__running_max",
        "actprobe_actions__running_max",
        "hide_and_seek_zero_ctrl__running_mean",
        "hide_and_seek_proprio__running_max",
        "hide_and_seek_proprio__running_mean",
        "hide_and_seek_vla__running_max",
    ]
    p0b_a18 = {m: _vla_entry(0.10 + 0.02 * i, 0.14 + 0.015 * i, 0.2238, rec=0.55 if "hide" in m else 0.20) for i, m in enumerate(sota_methods)}
    p0b_2b = {m: _vla_entry(0.08 + 0.02 * i, 0.11 + 0.015 * i, 0.1565, rec=0.50, pos=4, tot=8) for i, m in enumerate(sota_methods)}
    (s14 / "sota_vla_baselines_xr1.json").write_text(
        json.dumps({"by_alpha": {"alpha_0.05": {"all_5fold": p0b_a18, "protocol2b_10to8_zero_shot": p0b_2b}}})
    )
    (s14 / "sota_vla_baselines_rldx1.json").write_text(
        json.dumps({"by_alpha": {"alpha_0.10": {"all_5fold": p0b_a18}}})
    )

    # P0a Direct VLM judge (XR-1 & RLDX-1)
    dj_methods = [
        "direct_judge_ensemble_mean__running_max",
        "direct_judge_ensemble_mean__running_mean",
        "direct_failure_judge__running_max",
        "direct_failure_judge__running_mean",
    ]
    p0a_a18 = {m: _vla_entry(0.14, 0.21, 0.2238, rec=0.33) for m in dj_methods}
    p0a_2b = {m: _vla_entry(0.18, 0.24, 0.1565, rec=0.40, pos=4, tot=8) for m in dj_methods}
    (s14 / "vlm_direct_judge_eval_xr1.json").write_text(
        json.dumps({"by_alpha": {"alpha_0.05": {"all_5fold": p0a_a18, "protocol2b_10to8_zero_shot": p0a_2b}}})
    )
    (s14 / "vlm_direct_judge_eval_rldx1.json").write_text(
        json.dumps({"by_alpha": {"alpha_0.10": {"all_5fold": p0a_a18}}})
    )

    # P2a Cross-policy few-shot calibration
    def _stat(v: float, spread: float = 0.02) -> dict:
        return {"mean": v, "p25": v - spread, "p75": v + spread}

    p2a_by_alpha: dict = {}
    for ak, a_val in (("alpha_0.05", 0.05), ("alpha_0.10", 0.10)):
        p2a_by_alpha[ak] = {}
        for var in ("naive_xr1_unrouted", "non_grasp_routed_raw", "non_grasp_routed_speed_scaled"):
            p2a_by_alpha[ak][var] = {
                f"N_{n}": {
                    "realized_fpr": _stat(0.28 if n == 0 else a_val * 0.8),
                    "global_timer_fpr": _stat(0.56 if n == 0 else a_val * 0.9),
                    "failure_recall": _stat(1.0 if n == 0 else 0.85),
                    "macro_lead_frac": _stat(0.36 if n == 0 else 0.15),
                    "global_timer_lead_frac": _stat(0.42 if n == 0 else 0.10),
                    "gain_vs_global_frac": _stat(-0.06 if n == 0 else 0.048, spread=0.015),
                }
                for n in (0, 10, 15, 20, 25, 30)
            }
    (s14 / "p2a_cross_policy_calibration.json").write_text(json.dumps({"by_alpha": p2a_by_alpha}))

    # P1 & P3 live closed-loop summaries
    p1_tasks = [
        "ArrangeTea", "BreadSelection", "KettleBoiling", "PackIdenticalLunches",
        "SearingMeat", "StackBowlsCabinet", "WaffleReheat", "WashFruitColander",
    ]
    p1_arm_keys = [
        "unmonitored", "global_timer", "grasp_stage_only", "ours_blackbox_ungated",
        "ours_blackbox_fixed_grace", "ours_blackbox_gated", "ours_blackbox_in_place_reprompt",
    ]
    p1_arms = {}
    for idx, ak in enumerate(p1_arm_keys):
        tp = 24.0 + 0.6 * idx
        p1_arms[ak] = {
            "sessions": 64, "session_successes": 45 + (idx % 2), "pooled_session_sr": (45 + (idx % 2)) / 64.0,
            "macro_throughput_per_hour": tp, "pooled_throughput_per_hour": 14.0 + 0.25 * idx,
            "pooled_steps_per_success": 5100.0 - 80.0 * idx, "att0_false_aborts_on_unmon_succ": 0 if idx == 0 else 6,
            "att0_unmon_succ": 31, "total_wall_sec": 16500.0,
            "by_task": {t: {"sessions": 8, "session_successes": 5, "throughput_per_hour": 10.0 + idx} for t in p1_tasks},
        }
    p1_pc = {}
    for ak in p1_arm_keys:
        if ak != "unmonitored":
            p1_pc[f"{ak}__vs__unmonitored"] = {"wins": 18, "losses": 9, "ties": 37, "sign_test_p": 0.052}
        if ak != "global_timer":
            p1_pc[f"{ak}__vs__global_timer"] = {"wins": 14, "losses": 6, "ties": 44, "sign_test_p": 0.031}
    p1_dir = s14 / "xr1_p1_powered_live_test"
    p1_dir.mkdir()
    (p1_dir / "live_closed_loop_summary.json").write_text(
        json.dumps({"schema_version": 2, "num_sessions_total": 64, "reset_overhead_steps": 60, "tasks": p1_tasks, "arms": p1_arms, "paired_contrasts": p1_pc})
    )
    p3_dir = s14 / "xr1_p3_in_place_smoke_test"
    p3_dir.mkdir()
    p3_arms = {k: {**p1_arms[k], "sessions": 12, "session_successes": 7 + i, "total_wall_sec": 2200.0} for i, k in enumerate(("unmonitored", "ours_blackbox_gated", "ours_blackbox_in_place_reprompt"))}
    (p3_dir / "live_closed_loop_summary.json").write_text(
        json.dumps({"schema_version": 2, "num_sessions_total": 12, "reset_overhead_steps": 60, "tasks": p1_tasks[:3], "arms": p3_arms, "paired_contrasts": {"ours_blackbox_in_place_reprompt__vs__unmonitored": {"wins": 7, "losses": 0, "ties": 5, "sign_test_p": 0.0156}}})
    )

    # P2b Multi-scale & multi-family VLM scaling
    p2b_models = {}
    specs = [
        ("no_vlm_grasp_stage_only", None, 0.24, 0.26, 0.03, 0.239, 0.026, 0.075, None, 27.87),
        ("qwen3_vl_2b", (0.724, 0.676), 32.9, 16.7, 2.1, 0.261, 0.048, 0.131, 8, 28.64),
        ("qwen3_vl_4b_zs", (0.733, 0.695), 68.2, 34.3, 4.3, 0.235, 0.022, 0.050, 11, 28.25),
        ("qwen3_vl_8b", (0.724, 0.713), 40.0, 20.3, 2.5, 0.293, 0.079, 0.106, 9, 28.25),
        ("internvl3_8b", (0.711, 0.706), 47.7, 24.1, 3.0, 0.258, 0.045, 0.012, 7, 27.86),
        ("qwen25_vl_7b", (0.691, 0.665), 52.5, 26.5, 3.3, 0.272, 0.059, 0.064, 7, 28.77),
    ]
    for mk, perc, lat_m, lat_a, lat_p, lead18, g18, g2b, t2w, cl_tp in specs:
        p2b_models[mk] = {
            "perception_all18": None if perc is None else {"macro_raw_auroc": perc[0], "macro_post_release_raw_auroc": perc[1]},
            "latency": {"mean_ms": lat_m, "p50_ms": min(lat_m, 38.0), "amortized_ms_per_800ms_chunk_stride2": lat_a, "realtime_budget_pct_stride2": lat_p},
            "test1": {
                "alpha_0.05": {
                    "all18_5fold": _ours_ev(lead18, 0.2134, g18 - 0.04, g18 + 0.04, fpr=0.045, pos=13, tot=18),
                    "proto2b_10to8_zeroshot": _ours_ev(0.1954 + g2b, 0.1954, g2b - 0.08, g2b + 0.08, fpr=0.045, pos=6, tot=8),
                }
            },
            "test2_matched_11": None if t2w is None else {"n_pairs": 11, "vlm_logit_delta": {"sc_gt_pf": t2w}},
            "closed_loop_alpha10_r60": {
                "full_physical_ungated": _cl_ctrl(0.08, cl_tp - 0.2, 0.795),
                "full_physical_gated": _cl_ctrl(0.075, cl_tp, 0.800),
            },
        }
    (s14 / "p2b_vlm_scaling_summary.json").write_text(json.dumps({"models": p2b_models}))


class TestPaperFiguresAndTables(unittest.TestCase):
    def test_end_to_end_generation_and_latex_integrity(self):
        with TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "out"
            data_dir.mkdir()
            _build_fixture(data_dir)

            manifest = generate_all(data_dir, out_dir)
            self.assertEqual(len(manifest["figures"]), 6)
            self.assertEqual(len(manifest["tables"]), 6)
            self.assertEqual(manifest["num_live_sessions_loaded"], 24)

            for stem, paths in manifest["figures"].items():
                self.assertEqual(len(paths), 3, f"Expected pdf/svg/png for {stem}")
                for p in paths:
                    fp = Path(p)
                    self.assertTrue(fp.exists(), f"Missing figure file: {fp}")
                    self.assertGreater(fp.stat().st_size, 1500, f"Empty/tiny figure: {fp}")

            for tkey, p in manifest["tables"].items():
                txt = Path(p).read_text()
                self.assertIn("\\begin{tabular}", txt, f"Missing tabular in {tkey}")
                self.assertIn("\\toprule", txt)
                self.assertIn("\\bottomrule", txt)
                self.assertIsNone(re.search(r"None\\%|\$None|None\)", txt), f"Leaked None into {tkey}")
                self.assertIsNone(re.search(r"(?<![A-Za-z])nan(?![A-Za-z])", txt, re.IGNORECASE), f"Leaked NaN into {tkey}")

    def test_stage1to4_all_10_figures_and_tables(self):
        with TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "out"
            data_dir.mkdir()
            _build_fixture(data_dir)
            _build_stage1to4_fixture(data_dir)

            manifest = generate_all(data_dir, out_dir)
            self.assertEqual(len(manifest["figures"]), 10)
            self.assertEqual(len(manifest["tables"]), 10)

            for num in range(7, 11):
                self.assertIn(f"table{num}", manifest["tables"])
            for stem, paths in manifest["figures"].items():
                self.assertEqual(len(paths), 3, f"Expected pdf/svg/png for {stem}")
                for p in paths:
                    fp = Path(p)
                    self.assertTrue(fp.exists(), f"Missing figure file: {fp}")
                    self.assertGreater(fp.stat().st_size, 1500, f"Empty/tiny figure: {fp}")

            for tkey, p in manifest["tables"].items():
                txt = Path(p).read_text()
                self.assertIn("\\begin{tabular}", txt, f"Missing tabular in {tkey}")
                self.assertIn("\\toprule", txt)
                self.assertIn("\\bottomrule", txt)
                self.assertIsNone(re.search(r"None\\%|\$None|None\)", txt), f"Leaked None into {tkey}")
                self.assertIsNone(re.search(r"(?<![A-Za-z])nan(?![A-Za-z])", txt, re.IGNORECASE), f"Leaked NaN into {tkey}")

            preview_txt = Path(manifest["preview_tex"]).read_text()
            for num in range(1, 11):
                self.assertIn(f"Figure {num}.", preview_txt)
            master_txt = Path(manifest["master_tex"]).read_text()
            self.assertIn("all 10 camera-ready tables", master_txt)

    def test_concept_and_method_figures(self):
        with TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "out"
            data_dir.mkdir()
            _build_fixture(data_dir)
            _build_stage1to4_fixture(data_dir)

            gen = generate_all_concept_and_method_figures(data_dir, out_dir)
            self.assertEqual(len(gen), 5)
            for stem, paths in gen.items():
                self.assertEqual(len(paths), 3, f"Expected pdf/svg/png for {stem}")
                for p in paths:
                    fp = Path(p)
                    self.assertTrue(fp.exists(), f"Missing concept figure: {fp}")
                    self.assertGreater(fp.stat().st_size, 1500, f"Empty concept figure: {fp}")


if __name__ == "__main__":
    unittest.main()
