"""Stage 4 (P2b): Multi-Scale & Multi-Family VLM Perception-to-Monitoring Scaling Law.

Evaluates how visual predicate verification scales across BOTH model capacity within a
family (``Qwen3-VL-2B`` -> ``Qwen3-VL-4B`` -> ``Qwen3-VL-4B-LoRA`` -> ``Qwen3-VL-8B``)
AND genuinely distinct VLM architectures/families (e.g., ``SmolVLM2-2.2B-Instruct``,
``InternVL3-8B-hf``, ``Qwen2.5-VL-7B-Instruct``), anchored by the ``No-VLM`` kinematic
floor (``grasp_stage_only``, 0.24 ms) and the privileged ``Simulator Oracle`` ceiling.

On the EXACT same 360 XR-1 rollouts (18 tasks: 10 Train + 8 Held-Out) and identical
black-box 148-D LOTO grasp predictions (``proprio_actions``), computes for every VLM:
  1. Visual destination predicate AUROC / post-release AUROC / @0.5 F1 (All-18 & Held-Out-8).
  2. Test-1 calibrated lead time (@ 5% and 10% nominal FPR) for BOTH pure VLM
     (``global_plus_phys``, isolating VLM signal without stage clock) AND ``full_physical``
     across Protocol 1 (All-18 5-fold), Protocol 2A (10->8 held-out cal), and
     Protocol 2B (10->8 true zero-shot threshold transfer).
  3. Test-2 exact equal-duration matched-pair self-correction separation (11 pairs across
     8 tasks): ``vlm_logit_delta``, ``vlm_logit_delta_onset``, ``vlm_logit_last`` win rates
     and exact two-sided binomial p-values.
  4. Closed-loop renewal-reward throughput & 2.0H DP budget SR (``alpha = 0.10``, ``R = 60``
     steps = 3.0 s reset overhead), both ungated and ``+Test-2 vlm_gate``.
  5. Exact single-query H100 inference latency (``mean_ms``, ``p50_ms``, ``p95_ms``,
     amortized ``ms / 800 ms`` robot cycle) for the accuracy-vs.-latency Pareto frontier.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any

import numpy as np

from . import analyze_recovery_pilot6 as pilot6
from . import eval_closed_loop_recovery_budget as clb
from . import eval_cross_vla_rldx1 as xvla
from . import eval_test1_benchmark18 as t1b
from . import eval_test2_benchmark18 as t2b
from . import eval_test2_continuation_pilot as t2p


def _spearman_corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return None
    return round(float(np.corrcoef(rx, ry)[0, 1]), 4)


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return round(float(np.corrcoef(x, y)[0, 1]), 4)


def _predict_loto_blackbox_grasp(
    all_episodes: list[dict],
    b_arrays: dict[str, np.ndarray],
    *,
    cache_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Compute (or load cached) strictly LOTO 148-D black-box ``any_object_grasped`` tracks."""
    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as z:
            if all(ep["rollout_id"] in z.files for ep in all_episodes):
                return {ep["rollout_id"]: z[ep["rollout_id"]].astype(bool) for ep in all_episodes}

    import torch
    from . import eval_perception_floor as pfloor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_all = xvla.build_policy_invariant_matrix(b_arrays, all_episodes, include_wrist=False)
    tasks = sorted({e["task"] for e in all_episodes})
    grasp_bool: dict[str, np.ndarray] = {}
    for held_t in tasks:
        tr = [e for e in all_episodes if e["task"] != held_t]
        ev = [e for e in all_episodes if e["task"] == held_t]
        X_tr = np.concatenate([X_all[e["start_row"] : e["end_row"]] for e in tr], axis=0)
        y_tr = np.concatenate([xvla.any_grasp_label_generic(e)[0] for e in tr])
        X_ev = np.concatenate([X_all[e["start_row"] : e["end_row"]] for e in ev], axis=0)
        p_tr, p_ev = pfloor.fit_predict_probe(X_tr, y_tr, X_ev, device=device, hidden_dim=128, epochs=100, seed=0)
        th, _ = xvla._best_f1_threshold(y_tr, p_tr)
        cur = 0
        for ep in ev:
            ln = ep["end_row"] - ep["start_row"]
            grasp_bool[ep["rollout_id"]] = xvla.causal_smooth_and_threshold_physical(
                p_ev[cur : cur + ln], th, replan_steps=int(ep.get("replan_steps") or 16)
            )
            cur += ln

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **{k: v.astype(np.uint8) for k, v in grasp_bool.items()})
    return grasp_bool


def _eval_test2_matched_for_vlm(
    episodes_meta: list[dict],
    b_arrays: dict[str, np.ndarray],
    v_arrays: dict[str, np.ndarray] | None,
) -> dict[str, Any]:
    """Evaluate exact equal-duration Test-2 matched-pair separation for one VLM bundle."""
    meta_by_rid = {e["rollout_id"]: e for e in episodes_meta}
    ep_objs, t2_summary = t2p._build_episode_events(episodes_meta)
    first_by_rid = t2p._event_with_regrasp_info(ep_objs)

    valid = []
    for pair in t2_summary["pairs"]:
        sc_ev = first_by_rid[pair["success_rollout_id"]]
        pf_ev = first_by_rid[pair["failure_rollout_id"]]
        w_res = int(sc_ev["restored_step"] - sc_ev["confirmed_step"])
        f_sc = t2p.extract_window_continuation_features(
            meta_by_rid[sc_ev["rollout_id"]], b_arrays, v_arrays,
            relation=sc_ev["relation"], onset_step=sc_ev["onset_step"],
            confirmed_step=sc_ev["confirmed_step"], window_end_step=sc_ev["restored_step"],
        )
        f_pf = t2p.extract_window_continuation_features(
            meta_by_rid[pf_ev["rollout_id"]], b_arrays, v_arrays,
            relation=pf_ev["relation"], onset_step=pf_ev["onset_step"],
            confirmed_step=pf_ev["confirmed_step"],
            window_end_step=min(pf_ev["num_steps"] + 1, pf_ev["confirmed_step"] + w_res),
        )
        if f_sc is not None and f_pf is not None:
            valid.append((pair["task"], f_sc, f_pf))

    out: dict[str, Any] = {"n_pairs": len(valid)}
    for fn in ("vlm_logit_delta", "vlm_logit_delta_onset", "vlm_logit_last"):
        sc_gt = sum(1 for _, sc, pf in valid if sc[fn] > pf[fn])
        pf_gt = sum(1 for _, sc, pf in valid if pf[fn] > sc[fn])
        n_nt = sc_gt + pf_gt
        p_val = t2b._exact_binomial_two_sided_p(max(sc_gt, pf_gt), n_nt) if n_nt > 0 else None
        out[fn] = {
            "sc_gt_pf": int(sc_gt),
            "pf_gt_sc": int(pf_gt),
            "sign_test_p": round(p_val, 4) if p_val is not None else None,
            "mean_sc": round(float(np.mean([sc[fn] for _, sc, _ in valid])), 3) if valid else None,
            "mean_pf": round(float(np.mean([pf[fn] for _, _, pf in valid])), 3) if valid else None,
        }
    return out


def _build_oracle_episodes(all_episodes: list[dict]) -> list[pilot6.EpisodeData]:
    out = []
    for ep in all_episodes:
        row_like = {
            "rollout_id": ep["rollout_id"],
            "task_name": ep["task"],
            "environment_seed": ep.get("seed", 0),
            "failed": not bool(ep["success"]),
            "rollout_horizon": ep["horizon"],
            "num_environment_steps": ep["num_steps"],
        }
        trace_like = {
            "recovery_observations": ep["recovery_observations"],
            "inference_records": [
                {"environment_step": int(st), "subtask_id": str(sg)}
                for st, sg in zip(ep["decision_steps"], ep["decision_stages"])
            ],
            "segments": ep.get("segments", []),
        }
        out.append(pilot6.extract_episode(row_like, trace_like))
    return out


def _eval_closed_loop_for_vlm(
    episodes_meta: list[dict],
    mon_eps: list[pilot6.EpisodeData],
    raw_ld: dict[str, dict[str, np.ndarray]] | None,
    *,
    alpha: float = 0.10,
    reset_steps: int = 60,
    gate_delta: float = 0.5,
) -> dict[str, Any]:
    """Compute exact 5-fold OOF closed-loop renewal-reward throughput & 2.0H DP budget SR."""
    oof_pack = clb.collect_oof_channel_aligned_alarms_with_gate(
        mon_eps,
        raw_ld or {},
        num_folds=5,
        alpha=alpha,
        lookback_decisions=4,
        gate_deltas=(gate_delta,),
        max_defer_steps=96,
    )
    oof_al = oof_pack["alarms"]
    g_al = oof_al["global_timer"]
    f_al = oof_al["full_physical"]
    no_al = {e["rollout_id"]: None for e in episodes_meta}

    res: dict[str, Any] = {
        "unmonitored": clb.evaluate_closed_loop_controller(
            episodes_meta, no_al, reset_overhead=reset_steps, budget_multipliers=(2.0,)
        ),
        "global_timer": clb.evaluate_closed_loop_controller(
            episodes_meta, g_al, reset_overhead=reset_steps, budget_multipliers=(2.0,)
        ),
        "full_physical_ungated": clb.evaluate_closed_loop_controller(
            episodes_meta, f_al, reset_overhead=reset_steps, budget_multipliers=(2.0,)
        ),
        "ungated_vs_unmonitored": clb.paired_closed_loop_bootstrap(
            episodes_meta, f_al, no_al, reset_overhead=reset_steps, budget_mult=2.0
        ),
        "ungated_vs_global_timer": clb.paired_closed_loop_bootstrap(
            episodes_meta, f_al, g_al, reset_overhead=reset_steps, budget_mult=2.0
        ),
    }

    if raw_ld is not None:
        gkey = f"full_physical__vlm_gate_d{gate_delta:.1f}"
        vlm_gate_al = oof_al[gkey]
        res["full_physical_gated"] = clb.evaluate_closed_loop_controller(
            episodes_meta, vlm_gate_al, reset_overhead=reset_steps, budget_multipliers=(2.0,)
        )
        res["gated_vs_unmonitored"] = clb.paired_closed_loop_bootstrap(
            episodes_meta, vlm_gate_al, no_al, reset_overhead=reset_steps, budget_mult=2.0
        )
        res["gated_vs_global_timer"] = clb.paired_closed_loop_bootstrap(
            episodes_meta, vlm_gate_al, g_al, reset_overhead=reset_steps, budget_mult=2.0
        )
        res["gate_stats"] = oof_pack.get("gate_stats", {})
    return res


def extract_one_vlm_model(
    *,
    tag: str,
    model_dir: Path,
    run_roots: list[Path],
    output_dir: Path,
    decision_stride: int = 2,
    batch_size: int = 16,
    trust_remote_code: bool = False,
    latency_only: bool = False,
    tasks_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Extract VLM destination scores across rollouts + measure single-query H100 latency."""
    from .extract_vlm_destinations import Qwen3VLTernaryScorer, extract_vlm_scores

    model_out = output_dir / tag
    model_out.mkdir(parents=True, exist_ok=True)

    scorer = Qwen3VLTernaryScorer(
        model_dir,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    lat_path = model_out / "latency_benchmark.json"
    if latency_only or not lat_path.is_file():
        lat = scorer.benchmark_single_query_latency(n_warmup=5, n_trials=40)
        lat_payload = {
            "tag": tag,
            "model_dir": str(model_dir),
            "model_class": type(scorer.model).__name__,
            "latency": lat,
        }
        lat_path.write_text(json.dumps(lat_payload, indent=2) + "\n")
        print(
            f"[P2b Latency] {tag:22s} ({type(scorer.model).__name__}) | "
            f"mean={lat['mean_ms']:.2f} ms (p50={lat['p50_ms']:.2f}, p95={lat['p95_ms']:.2f}) | "
            f"amortized/800ms={lat['amortized_ms_per_800ms_chunk_stride2']:.2f} ms ({lat['realtime_budget_pct_stride2']:.1f}%)",
            flush=True,
        )
    else:
        lat_payload = json.loads(lat_path.read_text())

    if not latency_only:
        extract_vlm_scores(
            roots=run_roots,
            output_dir=model_out,
            model_dir=model_dir,
            decision_stride=decision_stride,
            batch_size=batch_size,
            tasks_filter=tasks_filter,
            scorer=scorer,
        )
    return lat_payload


def evaluate_vlm_scaling_suite(
    *,
    features_dir: Path,
    vlm_specs: list[tuple[str, Path]],
    output_dir: Path,
    train_tasks: tuple[str, ...] = pilot6.BENCHMARK18_TRAIN_TASKS,
    heldout_tasks: tuple[str, ...] = pilot6.BENCHMARK18_HELDOUT_TASKS,
    alphas: tuple[float, ...] = (0.05, 0.10),
    reset_steps: int = 60,
    grasp_cache_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate No-VLM floor, every VLM spec, and Simulator Oracle on identical 360 rollouts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    b_index = json.loads((features_dir / "perception_index.json").read_text())
    b_arrays = dict(np.load(features_dir / "perception_features.npz"))
    all_episodes = b_index["episodes"]
    train_set, held_set = set(train_tasks), set(heldout_tasks)
    tr_meta = [e for e in all_episodes if e["task"] in train_set]
    ho_meta = [e for e in all_episodes if e["task"] in held_set]

    loto_grasp = _predict_loto_blackbox_grasp(
        all_episodes, b_arrays, cache_path=grasp_cache_path or (output_dir / "loto_blackbox_grasp_cache.npz")
    )

    results: dict[str, Any] = {}

    # 1. No-VLM Floor (pure black-box 148-D grasp_stage_only, 0.24 ms)
    empty_v_idx = {e["rollout_id"]: {"predicates": []} for e in all_episodes}
    empty_tracks = {"raw": {e["rollout_id"]: {} for e in all_episodes}}
    no_vlm_eps = xvla._build_monitor_episodes(
        all_episodes, loto_grasp, empty_v_idx, empty_tracks, empty_tracks,
        stage_mode="grasp_only", phys_mode="hard_binary", vlm_variant="raw",
    )
    no_vlm_tr = [e for e in no_vlm_eps if e.task in train_set]
    no_vlm_ho = [e for e in no_vlm_eps if e.task in held_set]
    no_vlm_by_alpha = {}
    for a in alphas:
        no_vlm_by_alpha[f"alpha_{a:.2f}"] = {
            "all18_5fold": t1b.evaluate_channel_aligned_split_conformal(no_vlm_eps, num_folds=5, alpha=a),
            "proto2a_heldout8_5fold": t1b.evaluate_channel_aligned_split_conformal(no_vlm_ho, num_folds=5, alpha=a),
            "proto2b_10to8_zeroshot": t1b.evaluate_zero_shot_transfer_aligned(no_vlm_tr, no_vlm_ho, alpha=a),
        }
    results["no_vlm_grasp_stage_only"] = {
        "kind": "floor_no_vlm",
        "coverage": "all18",
        "latency": {
            "mean_ms": 0.24,
            "amortized_ms_per_800ms_chunk_stride2": 0.26,
            "realtime_budget_pct_stride2": 0.03,
        },
        "perception_all18": None,
        "perception_heldout8": None,
        "test1": no_vlm_by_alpha,
        "test2_matched_11": None,
        "closed_loop_alpha10_r60": _eval_closed_loop_for_vlm(
            all_episodes, no_vlm_eps, None, alpha=0.10, reset_steps=reset_steps
        ),
    }

    # 2. Every VLM bundle in vlm_specs
    for tag, vdir in vlm_specs:
        if not (vdir / "vlm_destination_index.json").is_file() or not (vdir / "vlm_destination_scores.npz").is_file():
            print(f"Skipping {tag}: missing vlm_destination_index.json / .npz under {vdir}", flush=True)
            continue
        v_by_rid, v_arr = t1b._load_vlm_bundle(vdir)
        lat_info = None
        for cand_lat in (vdir / "latency_benchmark.json", output_dir / tag / "latency_benchmark.json"):
            if cand_lat.is_file():
                lat_info = json.loads(cand_lat.read_text()).get("latency")
                break

        has_all18 = all(e["rollout_id"] in v_by_rid for e in all_episodes)
        has_ho8 = all(e["rollout_id"] in v_by_rid for e in ho_meta)
        if not has_ho8:
            print(f"Skipping {tag}: incomplete Held-Out-8 coverage ({sum(e['rollout_id'] in v_by_rid for e in ho_meta)}/{len(ho_meta)})", flush=True)
            continue

        target_meta = all_episodes if has_all18 else ho_meta
        pt, bt, raw_ld = t1b._build_vlm_tracks(target_meta, v_by_rid, v_arr, loto_grasp)
        perc_all18 = t1b._vlm_destination_diagnostics(all_episodes, raw_ld, loto_grasp) if has_all18 else None
        perc_ho8 = t1b._vlm_destination_diagnostics(ho_meta, raw_ld, loto_grasp)

        mon_eps = xvla._build_monitor_episodes(
            target_meta, loto_grasp, v_by_rid, pt, bt,
            stage_mode="grasp_and_vlm", phys_mode="hard_binary", vlm_variant="raw",
        )
        mon_tr = [e for e in mon_eps if e.task in train_set]
        mon_ho = [e for e in mon_eps if e.task in held_set]

        t1_by_alpha = {}
        for a in alphas:
            entry: dict[str, Any] = {
                "proto2a_heldout8_5fold": t1b.evaluate_channel_aligned_split_conformal(mon_ho, num_folds=5, alpha=a),
            }
            if has_all18:
                entry["all18_5fold"] = t1b.evaluate_channel_aligned_split_conformal(mon_eps, num_folds=5, alpha=a)
                entry["proto2b_10to8_zeroshot"] = t1b.evaluate_zero_shot_transfer_aligned(mon_tr, mon_ho, alpha=a)
            t1_by_alpha[f"alpha_{a:.2f}"] = entry

        t2_res = _eval_test2_matched_for_vlm(all_episodes, b_arrays, v_arr) if has_all18 else None
        cl_res = (
            _eval_closed_loop_for_vlm(all_episodes, mon_eps, raw_ld, alpha=0.10, reset_steps=reset_steps)
            if has_all18
            else None
        )

        results[tag] = {
            "kind": "vlm",
            "vlm_dir": str(vdir),
            "coverage": "all18" if has_all18 else "heldout8_only",
            "latency": lat_info,
            "perception_all18": (
                {
                    "macro_raw_auroc": perc_all18["macro_raw_auroc"],
                    "universal_any_placement_auroc": perc_all18["universal_any_placement_auroc"],
                    "macro_post_release_raw_auroc": perc_all18["macro_post_release_raw_auroc"],
                    "macro_raw_zs_f1": perc_all18["macro_raw_zs_f1"],
                }
                if perc_all18
                else None
            ),
            "perception_heldout8": {
                "macro_raw_auroc": perc_ho8["macro_raw_auroc"],
                "universal_any_placement_auroc": perc_ho8["universal_any_placement_auroc"],
                "macro_post_release_raw_auroc": perc_ho8["macro_post_release_raw_auroc"],
                "macro_raw_zs_f1": perc_ho8["macro_raw_zs_f1"],
            },
            "test1": t1_by_alpha,
            "test2_matched_11": t2_res,
            "closed_loop_alpha10_r60": cl_res,
        }

    # 3. Privileged Simulator Oracle Ceiling (exact GT grasp + GT destination predicates)
    oracle_eps = _build_oracle_episodes(all_episodes)
    oracle_tr = [e for e in oracle_eps if e.task in train_set]
    oracle_ho = [e for e in oracle_eps if e.task in held_set]
    ora_by_alpha = {}
    for a in alphas:
        ora_by_alpha[f"alpha_{a:.2f}"] = {
            "all18_5fold": t1b.evaluate_channel_aligned_split_conformal(oracle_eps, num_folds=5, alpha=a, use_task_stage=True),
            "proto2a_heldout8_5fold": t1b.evaluate_channel_aligned_split_conformal(oracle_ho, num_folds=5, alpha=a, use_task_stage=True),
            "proto2b_10to8_zeroshot": t1b.evaluate_zero_shot_transfer_aligned(oracle_tr, oracle_ho, alpha=a),
        }
    results["simulator_oracle"] = {
        "kind": "ceiling_oracle",
        "coverage": "all18",
        "latency": None,
        "perception_all18": {"macro_raw_auroc": 1.0, "universal_any_placement_auroc": 1.0, "macro_post_release_raw_auroc": 1.0, "macro_raw_zs_f1": 1.0},
        "perception_heldout8": {"macro_raw_auroc": 1.0, "universal_any_placement_auroc": 1.0, "macro_post_release_raw_auroc": 1.0, "macro_raw_zs_f1": 1.0},
        "test1": ora_by_alpha,
        "test2_matched_11": None,
        "closed_loop_alpha10_r60": _eval_closed_loop_for_vlm(
            all_episodes, oracle_eps, None, alpha=0.10, reset_steps=reset_steps
        ),
    }

    # Scaling correlation across VLM models with All-18 coverage
    vlm_all18_keys = [k for k, v in results.items() if v["kind"] == "vlm" and v["coverage"] == "all18"]
    scaling_corr = {}
    if len(vlm_all18_keys) >= 3:
        aucs = [results[k]["perception_all18"]["macro_raw_auroc"] for k in vlm_all18_keys]
        gpp_leads = [
            100.0 * results[k]["test1"]["alpha_0.05"]["all18_5fold"]["paired"]["global_plus_phys_minus_global_timer"]["mean_gain_frac"]
            for k in vlm_all18_keys
        ]
        fp_leads = [
            100.0 * results[k]["test1"]["alpha_0.05"]["all18_5fold"]["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"]
            for k in vlm_all18_keys
        ]
        cl_tps = [
            results[k]["closed_loop_alpha10_r60"]["full_physical_gated"]["macro_throughput_per_hour"]
            for k in vlm_all18_keys
        ]
        scaling_corr = {
            "n_vlm_points": len(vlm_all18_keys),
            "models": vlm_all18_keys,
            "auroc_vs_all18_global_plus_phys_vsG": {"pearson": _pearson_corr(aucs, gpp_leads), "spearman": _spearman_corr(aucs, gpp_leads)},
            "auroc_vs_all18_full_physical_vsG": {"pearson": _pearson_corr(aucs, fp_leads), "spearman": _spearman_corr(aucs, fp_leads)},
            "auroc_vs_closed_loop_tp_r60": {"pearson": _pearson_corr(aucs, cl_tps), "spearman": _spearman_corr(aucs, cl_tps)},
        }

    summary = {
        "schema_version": 1,
        "n_episodes": len(all_episodes),
        "alphas": list(alphas),
        "reset_steps": int(reset_steps),
        "models": results,
        "scaling_correlations": scaling_corr,
    }
    out_path = output_dir / "p2b_vlm_scaling_summary.json"
    with TemporaryDirectory(dir=output_dir) as tmp:
        staged = Path(tmp) / out_path.name
        staged.write_text(json.dumps(summary, indent=2) + "\n")
        staged.replace(out_path)

    print("\n=== STAGE 4 (P2b): VLM PERCEPTION-TO-MONITORING SCALING SUMMARY (XR-1 360 ROLLOUTS) ===")
    print(f"  {'Model':26s} | {'All18 AUC':9s} | {'HO8 AUC':7s} | {'All18 G+Phys':13s} | {'All18 Full':13s} | {'P2B Full':11s} | {'T2 dVLM':8s} | {'CL TP(R60)':10s} | {'Lat(ms)':8s}")
    for tag, m in results.items():
        a18_auc = f"{m['perception_all18']['macro_raw_auroc']:.4f}" if m["perception_all18"] else "    —    "
        ho8_auc = f"{m['perception_heldout8']['macro_raw_auroc']:.4f}" if m["perception_heldout8"] else "   —   "
        t1_05 = m["test1"].get("alpha_0.05", {})
        if "all18_5fold" in t1_05:
            gpp = 100.0 * t1_05["all18_5fold"]["paired"]["global_plus_phys_minus_global_timer"]["mean_gain_frac"]
            fp = 100.0 * t1_05["all18_5fold"]["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"]
            gpp_s = f"{100.0 * t1_05['all18_5fold']['arms']['global_plus_phys']['macro_lead_frac']:5.2f}({gpp:+5.2f})"
            fp_s = f"{100.0 * t1_05['all18_5fold']['arms']['full_physical']['macro_lead_frac']:5.2f}({fp:+5.2f})"
        else:
            gpp_s = "      —      "
            fp_s = "      —      "
        if "proto2b_10to8_zeroshot" in t1_05:
            p2b_d = 100.0 * t1_05["proto2b_10to8_zeroshot"]["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"]
            p2b_s = f"{100.0 * t1_05['proto2b_10to8_zeroshot']['arms']['full_physical']['macro_lead_frac']:5.2f}({p2b_d:+4.1f})"
        elif "proto2a_heldout8_5fold" in t1_05:
            p2a_d = 100.0 * t1_05["proto2a_heldout8_5fold"]["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"]
            p2b_s = f"2A:{p2a_d:+5.2f}pp"
        else:
            p2b_s = "     —     "
        t2_s = f"{m['test2_matched_11']['vlm_logit_delta']['sc_gt_pf']:2d}/{m['test2_matched_11']['n_pairs']:2d}" if m["test2_matched_11"] else "   —    "
        cl = m["closed_loop_alpha10_r60"]
        if cl is not None:
            cl_arm = cl.get("full_physical_gated") or cl["full_physical_ungated"]
            cl_s = f"{cl_arm['macro_throughput_per_hour']:6.2f}/hr"
        else:
            cl_s = "    —     "
        lat_s = f"{m['latency']['mean_ms']:6.1f}ms" if m["latency"] else "   —    "
        print(f"  {tag:26s} | {a18_auc:9s} | {ho8_auc:7s} | {gpp_s:13s} | {fp_s:13s} | {p2b_s:11s} | {t2_s:8s} | {cl_s:10s} | {lat_s:8s}")
    if scaling_corr:
        print(f"  Scaling correlations ({scaling_corr['n_vlm_points']} VLMs): {scaling_corr}")
    print(f"Wrote: {out_path}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("extract", "latency-only", "eval"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    # extract / latency-only args
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--run", nargs="+", type=Path, default=None)
    parser.add_argument("--decision-stride", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--tasks", nargs="+", default=None)
    # eval args
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--vlm-spec", nargs="+", default=[], help="List of name=dir pairs")
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.10])
    parser.add_argument("--reset-steps", type=int, default=60)
    args = parser.parse_args(argv)

    if args.mode in ("extract", "latency-only"):
        if not args.tag or args.model_dir is None:
            raise ValueError("--tag and --model-dir are required for extract / latency-only")
        if args.mode == "extract" and not args.run:
            raise ValueError("--run is required for --mode extract")
        extract_one_vlm_model(
            tag=args.tag,
            model_dir=args.model_dir,
            run_roots=list(args.run or []),
            output_dir=args.output_dir,
            decision_stride=args.decision_stride,
            batch_size=args.batch_size,
            trust_remote_code=args.trust_remote_code,
            latency_only=(args.mode == "latency-only"),
            tasks_filter=(set(args.tasks) if args.tasks else None),
        )
    else:
        if args.features is None:
            raise ValueError("--features is required for --mode eval")
        specs: list[tuple[str, Path]] = []
        for raw in args.vlm_spec:
            if "=" not in raw:
                raise ValueError(f"Expected name=path in --vlm-spec, got {raw!r}")
            k, v = raw.split("=", 1)
            specs.append((k.strip(), Path(v.strip())))
        evaluate_vlm_scaling_suite(
            features_dir=args.features,
            vlm_specs=specs,
            output_dir=args.output_dir,
            alphas=tuple(args.alphas),
            reset_steps=args.reset_steps,
        )


if __name__ == "__main__":
    main()
