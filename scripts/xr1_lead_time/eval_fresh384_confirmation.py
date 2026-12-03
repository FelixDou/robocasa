"""Strictly Frozen Train-10 -> Fresh-384 Unseen-Seed Confirmation Study.

Evaluates our black-box physical-consequence monitor (No-VLM floor, Qwen3-VL-4B,
Qwen3-VL-8B, etc.), privileged Simulator Oracle, and the unified 2025-2026 SOTA
failure-detection baselines (Global Timer, Hide-and-Seek VLA/Proprio/Zero,
ActProbe, FIPER-RND, PCA-KMeans, optional Direct VLM Judge) on an independent
384-rollout fresh-seed confirmation cohort (48 rollouts/task x all 8 held-out
unseen tasks, seed=5100007).

Zero-leakage guarantees enforced by runtime assertions:
  1. ``train_tasks & fresh_tasks == set()`` (10 Train tasks vs. 8 unseen tasks).
  2. ``train_rollout_ids & fresh_rollout_ids == set()`` (disjoint rollout IDs).
  3. Under **Protocol B (Strictly Frozen Zero-Shot Confirmation)**:
     - The 148-D kinematic grasp MLP and its F1 threshold are fit ONLY on Train-10.
     - Channel alignment offsets, stage duration quantiles, and split-conformal
       cutoffs are fit ONLY on Train-10 successes (ZERO Fresh-384 data touched).
     - All SOTA baselines (PCA, neural probes, RND, K-Means, conformal cutoffs)
       are fit ONLY on Train-10 (ZERO Fresh-384 data touched).
  4. Under **Protocol 2A (5-Fold Fresh-384 Split-Conformal)**:
     - Re-calibrates conformal cutoffs using 5-fold out-of-fold split conformal
       strictly within Fresh-384 (matching Stage 1 / Stage 4 Protocol 2A).
  5. Evaluates BOTH Test-1 lead/FPR/recall, Test-2 equal-duration matched-pair
     self-correction separation on Fresh-384, and closed-loop renewal-reward
     throughput & exact 2.0H DP finite-budget SR at R=0 and R=60 steps.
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
from . import eval_sota_vla_baselines_exact360 as sota
from . import eval_test1_benchmark18 as t1b
from . import eval_vla_failure_baselines_benchmark18 as vbase
from . import eval_vlm_direct_judge as vdj
from . import eval_vlm_scaling_p2b as p2b


SOTA_SELECT = (
    ("hide_and_seek_vla__running_max", "hide_and_seek_vla"),
    ("hide_and_seek_proprio__running_max", "hide_and_seek_proprio"),
    ("hide_and_seek_zero_ctrl__running_mean", "hide_and_seek_zero"),
    ("actprobe_actions__running_max", "actprobe_actions"),
    ("fiper_rnd_vla__running_max", "fiper_rnd_vla"),
    ("pca_kmeans_vla__running_max", "pca_kmeans_vla"),
)

JUDGE_SELECT = (
    ("direct_judge_ensemble_mean__running_max", "direct_vlm_judge_ens"),
    ("direct_failure_judge__running_mean", "direct_vlm_judge_fail"),
)


def _assert_zero_leakage(train_meta: list[dict], fresh_meta: list[dict]) -> None:
    tr_tasks = {e["task"] for e in train_meta}
    fr_tasks = {e["task"] for e in fresh_meta}
    if tr_tasks & fr_tasks:
        raise ValueError(f"Task leakage between Train and Fresh cohorts: {sorted(tr_tasks & fr_tasks)}")
    tr_rids = {e["rollout_id"] for e in train_meta}
    fr_rids = {e["rollout_id"] for e in fresh_meta}
    if tr_rids & fr_rids:
        raise ValueError(f"Rollout ID leakage between Train and Fresh cohorts: {len(tr_rids & fr_rids)} overlaps")


def _fit_predict_frozen_train10_grasp(
    train_meta: list[dict],
    train_arrays: dict[str, np.ndarray],
    fresh_meta: list[dict],
    fresh_arrays: dict[str, np.ndarray],
    *,
    cache_path: Path | None = None,
    epochs: int = 100,
    seed: int = 0,
    device: str = "cpu",
    fit_predict_fn: Any = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Train 148-D black-box grasp MLP strictly on Train-10 and transfer zero-shot to Fresh-384.

    For Train-10 calibration episodes, uses strictly LOTO predictions within Train-10
    so Train-10 conformal thresholds are never fit on in-sample grasp predictions.
    For Fresh-384 episodes, uses the single model fit on all Train-10 episodes.
    """
    if fit_predict_fn is None:
        import torch
        from . import eval_perception_floor as pfloor

        torch_dev = torch.device(device)

        def _default_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return pfloor.fit_predict_probe(
                X_tr, y_tr, X_ev, device=torch_dev, hidden_dim=128, epochs=epochs, seed=seed
            )

        probe_fn = _default_probe
    else:
        probe_fn = fit_predict_fn

    X_tr_all = xvla.build_policy_invariant_matrix(train_arrays, train_meta, include_wrist=False)
    X_fr_all = xvla.build_policy_invariant_matrix(fresh_arrays, fresh_meta, include_wrist=False)

    # 1. Strictly LOTO within Train-10 (for unbiased Train-10 conformal calibration)
    tr_grasp_bool: dict[str, np.ndarray] = {}
    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as z:
            tr_ok = all(f"tr__{e['rollout_id']}" in z.files for e in train_meta)
            fr_ok = all(f"fr__{e['rollout_id']}" in z.files for e in fresh_meta)
            p_ok = all(f"frp__{e['rollout_id']}" in z.files for e in fresh_meta)
            if tr_ok and fr_ok and p_ok:
                tr_grasp_bool = {e["rollout_id"]: z[f"tr__{e['rollout_id']}"].astype(bool) for e in train_meta}
                fr_grasp_bool = {e["rollout_id"]: z[f"fr__{e['rollout_id']}"].astype(bool) for e in fresh_meta}
                fr_probs = {e["rollout_id"]: z[f"frp__{e['rollout_id']}"].astype(np.float32) for e in fresh_meta}
                metrics = _summarize_grasp_transfer(fresh_meta, fr_probs, fr_grasp_bool, threshold=float(z["threshold"][0]))
                return tr_grasp_bool, fr_grasp_bool, metrics

    tr_tasks = sorted({e["task"] for e in train_meta})
    for held_t in tr_tasks:
        sub_tr = [e for e in train_meta if e["task"] != held_t]
        sub_ev = [e for e in train_meta if e["task"] == held_t]
        X_sub_tr = np.concatenate([X_tr_all[e["start_row"] : e["end_row"]] for e in sub_tr], axis=0)
        y_sub_tr = np.concatenate([xvla.any_grasp_label_generic(e)[0] for e in sub_tr])
        X_sub_ev = np.concatenate([X_tr_all[e["start_row"] : e["end_row"]] for e in sub_ev], axis=0)
        p_sub_tr, p_sub_ev = probe_fn(X_sub_tr, y_sub_tr, X_sub_ev)
        th_sub, _ = xvla._best_f1_threshold(y_sub_tr, p_sub_tr)
        cur = 0
        for ep in sub_ev:
            ln = ep["end_row"] - ep["start_row"]
            tr_grasp_bool[ep["rollout_id"]] = xvla.causal_smooth_and_threshold_physical(
                p_sub_ev[cur : cur + ln], th_sub, replan_steps=int(ep.get("replan_steps") or 16)
            )
            cur += ln

    # 2. Single frozen model fit on ALL Train-10 -> zero-shot inference on Fresh-384
    X_fit = np.concatenate([X_tr_all[e["start_row"] : e["end_row"]] for e in train_meta], axis=0)
    y_fit = np.concatenate([xvla.any_grasp_label_generic(e)[0] for e in train_meta])
    X_ev = np.concatenate([X_fr_all[e["start_row"] : e["end_row"]] for e in fresh_meta], axis=0)
    p_fit, p_ev = probe_fn(X_fit, y_fit, X_ev)
    th_frozen, tr_f1 = xvla._best_f1_threshold(y_fit, p_fit)

    fr_grasp_bool: dict[str, np.ndarray] = {}
    fr_probs: dict[str, np.ndarray] = {}
    cur = 0
    for ep in fresh_meta:
        ln = ep["end_row"] - ep["start_row"]
        p_ep = p_ev[cur : cur + ln].astype(np.float32)
        fr_probs[ep["rollout_id"]] = p_ep
        fr_grasp_bool[ep["rollout_id"]] = xvla.causal_smooth_and_threshold_physical(
            p_ep, th_frozen, replan_steps=int(ep.get("replan_steps") or 16)
        )
        cur += ln

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        save_dict: dict[str, np.ndarray] = {"threshold": np.asarray([th_frozen], dtype=np.float32)}
        for k, v in tr_grasp_bool.items():
            save_dict[f"tr__{k}"] = v.astype(np.uint8)
        for k, v in fr_grasp_bool.items():
            save_dict[f"fr__{k}"] = v.astype(np.uint8)
        for k, v in fr_probs.items():
            save_dict[f"frp__{k}"] = v.astype(np.float32)
        np.savez_compressed(cache_path, **save_dict)

    metrics = _summarize_grasp_transfer(fresh_meta, fr_probs, fr_grasp_bool, threshold=float(th_frozen))
    metrics["train10_in_sample_f1"] = round(float(tr_f1), 4)
    return tr_grasp_bool, fr_grasp_bool, metrics


def _summarize_grasp_transfer(
    fresh_meta: list[dict],
    fr_probs: dict[str, np.ndarray],
    fr_bool: dict[str, np.ndarray],
    *,
    threshold: float,
) -> dict[str, Any]:
    y_all, p_all, b_all = [], [], []
    by_task: dict[str, Any] = {}
    tasks = sorted({e["task"] for e in fresh_meta})
    for t in tasks:
        yt, pt, bt = [], [], []
        for ep in fresh_meta:
            if ep["task"] != t:
                continue
            y_ep = xvla.any_grasp_label_generic(ep)[0]
            yt.append(y_ep)
            pt.append(fr_probs[ep["rollout_id"]])
            bt.append(fr_bool[ep["rollout_id"]])
        yc = np.concatenate(yt)
        pc = np.concatenate(pt)
        bc = np.concatenate(bt)
        y_all.append(yc)
        p_all.append(pc)
        b_all.append(bc)
        auc_t = t1b._auroc(yc, pc)
        bm_t = t1b._binary_metrics(yc, bc)
        by_task[t] = {"auroc": round(auc_t, 4) if auc_t is not None else None, **bm_t}
    Y = np.concatenate(y_all)
    P = np.concatenate(p_all)
    B = np.concatenate(b_all)
    auc_all = t1b._auroc(Y, P)
    bm_all = t1b._binary_metrics(Y, B)
    macro_auc = float(np.mean([v["auroc"] for v in by_task.values() if v["auroc"] is not None]))
    macro_f1 = float(np.mean([v["f1"] for v in by_task.values()]))
    return {
        "frozen_threshold": round(float(threshold), 4),
        "pooled_auroc": round(auc_all, 4) if auc_all is not None else None,
        "macro_auroc": round(macro_auc, 4),
        "macro_f1": round(macro_f1, 4),
        **bm_all,
        "by_task": by_task,
    }


def _evaluate_frozen_protocol_b_with_closed_loop(
    train_mon: list[pilot6.EpisodeData],
    fresh_mon: list[pilot6.EpisodeData],
    fresh_meta: list[dict],
    fresh_raw_ld: dict[str, dict[str, np.ndarray]] | None,
    *,
    alphas: tuple[float, ...] = (0.05, 0.10),
    reset_overheads: tuple[int, ...] = (0, 60),
    gate_delta: float = 0.5,
    max_defer_steps: int = 96,
    lookback_decisions: int = 4,
    loss_ref: int = 16,
    n_boot_cl: int = 400,
) -> dict[str, Any]:
    """Strictly frozen Train-10 calibration evaluated directly on Fresh-384 (Test-1 + Closed-Loop)."""
    train_tasks = {e.task for e in train_mon}
    fresh_tasks = {e.task for e in fresh_mon}
    if train_tasks & fresh_tasks:
        raise ValueError(f"Protocol B leakage: overlapping tasks {sorted(train_tasks & fresh_tasks)}")

    train_succ = pilot6._hash_order([e for e in train_mon if e.success], "protoB_al/cal")
    n_total = len(train_succ)
    if n_total < 25:
        raise ValueError(f"Need >= 25 Train-10 successes for Protocol B, got {n_total}")
    n_cal = min(n_total - 10, max(39, math.ceil(n_total * 2 / 3))) if n_total >= 49 else math.ceil(n_total * 2 / 3)
    cal_pool = train_succ[:n_cal]
    fit_pool = train_succ[n_cal:]

    arms = ("global_timer", "stage_clock", "global_plus_phys", "full_physical")
    failures = [e for e in fresh_mon if not e.success]
    empty_alarms = {e["rollout_id"]: None for e in fresh_meta}

    out_by_alpha: dict[str, Any] = {}
    for a in alphas:
        params = t1b._fit_aligned_universal_params(fit_pool, alpha=a, loss_ref=loss_ref, use_task_stage=False)
        cutoffs = {
            arm: pilot6._conformal_threshold(
                [float(np.max(t1b._aligned_channel_scores(ep, params)[arm])) for ep in cal_pool],
                alpha=a,
            )
            for arm in arms
        }
        alarms: dict[str, dict[str, int | None]] = {arm: {} for arm in arms}
        gated_alarms: dict[str, int | None] = {}
        gate_stats = {"succ_saved": 0, "succ_still_fa": 0, "fail_deferred": 0, "fail_missed_by_gate": 0}

        for ep in fresh_mon:
            sc = t1b._aligned_channel_scores(ep, params)
            for arm in arms:
                alarms[arm][ep.rollout_id] = pilot6._alarm_step(ep.decision_steps, sc[arm], cutoffs[arm])
            if fresh_raw_ld is not None:
                v_tracks = fresh_raw_ld.get(ep.rollout_id, {})
                g_step, diag = clb.apply_vlm_recovery_gate(
                    ep.decision_steps,
                    sc["full_physical"],
                    cutoffs["full_physical"],
                    v_tracks,
                    lookback_decisions=lookback_decisions,
                    gate_delta=gate_delta,
                    max_defer_steps=max_defer_steps,
                )
                gated_alarms[ep.rollout_id] = g_step
                if diag["raw_alarm_step"] is not None:
                    if ep.success:
                        if g_step is None:
                            gate_stats["succ_saved"] += 1
                        else:
                            gate_stats["succ_still_fa"] += 1
                    else:
                        if g_step is None:
                            gate_stats["fail_missed_by_gate"] += 1
                        elif diag["deferred"]:
                            gate_stats["fail_deferred"] += 1

        test1_arms = {arm: t1b._summarize_alarm_dict(fresh_mon, alarms[arm]) for arm in arms}
        test1_paired = {
            "stage_clock_minus_global_timer": pilot6._paired_bootstrap_ci(failures, alarms["stage_clock"], alarms["global_timer"]),
            "global_plus_phys_minus_global_timer": pilot6._paired_bootstrap_ci(failures, alarms["global_plus_phys"], alarms["global_timer"]),
            "full_physical_minus_stage_clock": pilot6._paired_bootstrap_ci(failures, alarms["full_physical"], alarms["stage_clock"]),
            "full_physical_minus_global_timer": pilot6._paired_bootstrap_ci(failures, alarms["full_physical"], alarms["global_timer"]),
        }
        if fresh_raw_ld is not None:
            test1_arms["full_physical_gated"] = t1b._summarize_alarm_dict(fresh_mon, gated_alarms)
            test1_paired["full_physical_gated_minus_global_timer"] = pilot6._paired_bootstrap_ci(
                failures, gated_alarms, alarms["global_timer"]
            )

        cl_by_reset: dict[str, Any] = {}
        for R in reset_overheads:
            rkey = f"reset_{R}steps"
            cl_entry: dict[str, Any] = {
                "unmonitored": clb.evaluate_closed_loop_controller(
                    fresh_meta, empty_alarms, reset_overhead=R, budget_multipliers=(1.5, 2.0, 3.0)
                ),
                "global_timer": clb.evaluate_closed_loop_controller(
                    fresh_meta, alarms["global_timer"], reset_overhead=R, budget_multipliers=(1.5, 2.0, 3.0)
                ),
                "full_physical_ungated": clb.evaluate_closed_loop_controller(
                    fresh_meta, alarms["full_physical"], reset_overhead=R, budget_multipliers=(1.5, 2.0, 3.0)
                ),
                "ungated_vs_unmonitored": clb.paired_closed_loop_bootstrap(
                    fresh_meta, alarms["full_physical"], empty_alarms, reset_overhead=R, budget_mult=2.0, n_boot=n_boot_cl, seed=0
                ),
                "ungated_vs_global_timer": clb.paired_closed_loop_bootstrap(
                    fresh_meta, alarms["full_physical"], alarms["global_timer"], reset_overhead=R, budget_mult=2.0, n_boot=n_boot_cl, seed=1
                ),
            }
            if fresh_raw_ld is not None:
                cl_entry["full_physical_gated"] = clb.evaluate_closed_loop_controller(
                    fresh_meta, gated_alarms, reset_overhead=R, budget_multipliers=(1.5, 2.0, 3.0)
                )
                cl_entry["gated_vs_unmonitored"] = clb.paired_closed_loop_bootstrap(
                    fresh_meta, gated_alarms, empty_alarms, reset_overhead=R, budget_mult=2.0, n_boot=n_boot_cl, seed=0
                )
                cl_entry["gated_vs_global_timer"] = clb.paired_closed_loop_bootstrap(
                    fresh_meta, gated_alarms, alarms["global_timer"], reset_overhead=R, budget_mult=2.0, n_boot=n_boot_cl, seed=1
                )
            cl_by_reset[rkey] = cl_entry

        out_by_alpha[f"alpha_{a:.2f}"] = {
            "n_train_fit_successes": len(fit_pool),
            "n_train_cal_successes": len(cal_pool),
            "cutoffs": {k: (round(v, 5) if v is not None else None) for k, v in cutoffs.items()},
            "arms": test1_arms,
            "paired": test1_paired,
            "gate_stats": gate_stats if fresh_raw_ld is not None else None,
            "closed_loop": cl_by_reset,
        }
    return out_by_alpha


def _evaluate_protocol_2a_fresh_5fold(
    fresh_mon: list[pilot6.EpisodeData],
    fresh_meta: list[dict],
    fresh_raw_ld: dict[str, dict[str, np.ndarray]] | None,
    *,
    alphas: tuple[float, ...] = (0.05, 0.10),
    reset_overheads: tuple[int, ...] = (0, 60),
    gate_delta: float = 0.5,
    use_task_stage: bool = False,
    n_boot_cl: int = 400,
) -> dict[str, Any]:
    """5-fold out-of-fold split-conformal evaluation strictly within Fresh-384."""
    empty_alarms = {e["rollout_id"]: None for e in fresh_meta}
    out_by_alpha: dict[str, Any] = {}
    for a in alphas:
        t1_res = t1b.evaluate_channel_aligned_split_conformal(
            fresh_mon, num_folds=5, alpha=a, use_task_stage=use_task_stage
        )
        oof_pack = clb.collect_oof_channel_aligned_alarms_with_gate(
            fresh_mon,
            fresh_raw_ld or {},
            num_folds=5,
            alpha=a,
            lookback_decisions=4,
            gate_deltas=(gate_delta,),
            max_defer_steps=96,
        )
        oof_al = oof_pack["alarms"]
        g_al = oof_al["global_timer"]
        f_al = oof_al["full_physical"]
        gkey = f"full_physical__vlm_gate_d{gate_delta:.1f}"

        cl_by_reset: dict[str, Any] = {}
        for R in reset_overheads:
            rkey = f"reset_{R}steps"
            cl_entry: dict[str, Any] = {
                "unmonitored": clb.evaluate_closed_loop_controller(
                    fresh_meta, empty_alarms, reset_overhead=R, budget_multipliers=(1.5, 2.0, 3.0)
                ),
                "global_timer": clb.evaluate_closed_loop_controller(
                    fresh_meta, g_al, reset_overhead=R, budget_multipliers=(1.5, 2.0, 3.0)
                ),
                "full_physical_ungated": clb.evaluate_closed_loop_controller(
                    fresh_meta, f_al, reset_overhead=R, budget_multipliers=(1.5, 2.0, 3.0)
                ),
                "ungated_vs_unmonitored": clb.paired_closed_loop_bootstrap(
                    fresh_meta, f_al, empty_alarms, reset_overhead=R, budget_mult=2.0, n_boot=n_boot_cl, seed=0
                ),
                "ungated_vs_global_timer": clb.paired_closed_loop_bootstrap(
                    fresh_meta, f_al, g_al, reset_overhead=R, budget_mult=2.0, n_boot=n_boot_cl, seed=1
                ),
            }
            if fresh_raw_ld is not None:
                vlm_al = oof_al[gkey]
                cl_entry["full_physical_gated"] = clb.evaluate_closed_loop_controller(
                    fresh_meta, vlm_al, reset_overhead=R, budget_multipliers=(1.5, 2.0, 3.0)
                )
                cl_entry["gated_vs_unmonitored"] = clb.paired_closed_loop_bootstrap(
                    fresh_meta, vlm_al, empty_alarms, reset_overhead=R, budget_mult=2.0, n_boot=n_boot_cl, seed=0
                )
                cl_entry["gated_vs_global_timer"] = clb.paired_closed_loop_bootstrap(
                    fresh_meta, vlm_al, g_al, reset_overhead=R, budget_mult=2.0, n_boot=n_boot_cl, seed=1
                )
            cl_by_reset[rkey] = cl_entry

        out_by_alpha[f"alpha_{a:.2f}"] = {
            "test1": t1_res,
            "gate_stats": oof_pack.get("gate_stats") if fresh_raw_ld is not None else None,
            "closed_loop": cl_by_reset,
        }
    return out_by_alpha


def _summarize_sota_alarms_block(
    fresh_meta: list[dict],
    fresh_oracle_eps: list[pilot6.EpisodeData],
    alarms_by_method: dict[str, dict[str, int | None]],
    *,
    reset_overheads: tuple[int, ...] = (0, 60),
    n_boot_cl: int = 400,
) -> dict[str, Any]:
    failures = [e for e in fresh_oracle_eps if not e.success]
    g_al = alarms_by_method["global_timer"]
    empty_alarms = {e["rollout_id"]: None for e in fresh_meta}

    t1_arms: dict[str, Any] = {}
    t1_vs_g: dict[str, Any] = {}
    for cname, calarms in sorted(alarms_by_method.items()):
        t1_arms[cname] = t1b._summarize_alarm_dict(fresh_oracle_eps, calarms)
        if cname != "global_timer":
            t1_vs_g[cname] = pilot6._paired_bootstrap_ci(failures, calarms, g_al)

    cl_by_reset: dict[str, Any] = {}
    for R in reset_overheads:
        rkey = f"reset_{R}steps"
        nm = clb.evaluate_closed_loop_controller(fresh_meta, empty_alarms, reset_overhead=R, budget_multipliers=(1.5, 2.0, 3.0))
        ctrls: dict[str, Any] = {}
        vs_nm: dict[str, Any] = {}
        vs_g: dict[str, Any] = {}
        for cname, calarms in sorted(alarms_by_method.items()):
            ctrls[cname] = clb.evaluate_closed_loop_controller(
                fresh_meta, calarms, reset_overhead=R, budget_multipliers=(1.5, 2.0, 3.0)
            )
            vs_nm[cname] = clb.paired_closed_loop_bootstrap(
                fresh_meta, calarms, empty_alarms, budget_mult=2.0, reset_overhead=R, n_boot=n_boot_cl, seed=0
            )
            if cname != "global_timer":
                vs_g[cname] = clb.paired_closed_loop_bootstrap(
                    fresh_meta, calarms, g_al, budget_mult=2.0, reset_overhead=R, n_boot=n_boot_cl, seed=1
                )
        cl_by_reset[rkey] = {
            "unmonitored": nm,
            "controllers": ctrls,
            "paired_vs_unmonitored": vs_nm,
            "paired_vs_global_timer": vs_g,
        }

    return {"test1_arms": t1_arms, "test1_vs_global_timer": t1_vs_g, "closed_loop": cl_by_reset}


def _evaluate_sota_baselines_fresh384(
    train_meta: list[dict],
    train_arrays: dict[str, np.ndarray],
    fresh_meta: list[dict],
    fresh_arrays: dict[str, np.ndarray],
    fresh_oracle_eps: list[pilot6.EpisodeData],
    *,
    train_runs: list[Path],
    fresh_runs: list[Path],
    train_judge_dir: Path | None = None,
    fresh_judge_dir: Path | None = None,
    alphas: tuple[float, ...] = (0.05, 0.10),
    reset_overheads: tuple[int, ...] = (0, 60),
    epochs: int = 80,
    device: str = "cpu",
    n_boot_cl: int = 400,
) -> dict[str, Any]:
    """Evaluate unified SOTA baselines under BOTH Protocol B (frozen Train-10) and Protocol 2A (5-fold Fresh-384)."""
    t0 = time.time()
    X_vla_tr = train_arrays["dit_last"].astype(np.float32)
    X_vla_fr = fresh_arrays["dit_last"].astype(np.float32)
    X_prop_tr = xvla.build_policy_invariant_matrix(train_arrays, train_meta, include_wrist=False)
    X_prop_fr = xvla.build_policy_invariant_matrix(fresh_arrays, fresh_meta, include_wrist=False)

    n_tr_rows = int(X_vla_tr.shape[0])
    X_vla_comb = np.concatenate([X_vla_tr, X_vla_fr], axis=0)
    X_prop_comb = np.concatenate([X_prop_tr, X_prop_fr], axis=0)

    tr_shifted = [dict(e) for e in train_meta]
    fr_shifted = [
        {**e, "start_row": int(e["start_row"]) + n_tr_rows, "end_row": int(e["end_row"]) + n_tr_rows}
        for e in fresh_meta
    ]

    raw_chunks_tr = sota.load_raw_action_chunks(train_runs, train_meta, default_replan_steps=16)
    raw_chunks_fr = sota.load_raw_action_chunks(fresh_runs, fresh_meta, default_replan_steps=16)
    raw_chunks_comb = {**raw_chunks_tr, **raw_chunks_fr}

    judge_tr: dict[str, dict[str, np.ndarray]] = {}
    judge_fr: dict[str, dict[str, np.ndarray]] = {}
    if train_judge_dir is not None and (train_judge_dir / "vlm_direct_judge_scores.npz").is_file():
        j_arr = dict(np.load(train_judge_dir / "vlm_direct_judge_scores.npz"))
        judge_tr = vdj._build_judge_trajectories(train_meta, j_arr, aggregations=("running_max", "running_mean"))
    if fresh_judge_dir is not None and (fresh_judge_dir / "vlm_direct_judge_scores.npz").is_file():
        j_arr = dict(np.load(fresh_judge_dir / "vlm_direct_judge_scores.npz"))
        judge_fr = vdj._build_judge_trajectories(fresh_meta, j_arr, aggregations=("running_max", "running_mean"))

    # --- Protocol B: Strictly frozen Train-10 fit & cal -> Fresh-384 ---
    tr_succ = vbase._hash_order_dicts([e for e in tr_shifted if e["success"]], "fresh384_protoB/cal")
    tr_fail = [e for e in tr_shifted if not e["success"]]
    n_s = len(tr_succ)
    n_cal = min(n_s - 10, max(39, math.ceil(n_s * 2 / 3))) if n_s >= 49 else math.ceil(n_s * 2 / 3)
    cal_succ = tr_succ[:n_cal]
    fit_succ = tr_succ[n_cal:]
    fit_eps = fit_succ + tr_fail

    print(
        f"[Fresh-384 SOTA Protocol B | {device}] fit_eps={len(fit_eps)} "
        f"(succ={len(fit_succ)}, fail={len(tr_fail)}), cal_succ={len(cal_succ)}, eval={len(fr_shifted)}",
        flush=True,
    )
    b_scores_pb = sota._fit_score_sota_for_split(
        X_vla_comb, X_prop_comb, raw_chunks_comb, fit_eps, cal_succ, fr_shifted,
        default_replan=16, epochs=epochs, seed=0, device=device,
    )
    pb_out: dict[str, Any] = {}
    for a in alphas:
        amap: dict[str, dict[str, int | None]] = {}
        g_saved = False
        for src_key, dst_stem in SOTA_SELECT:
            if src_key not in b_scores_pb:
                continue
            s_fs, s_cs, s_ev = b_scores_pb[src_key]
            ag, ast, aal, _ = vbase.calibrate_and_evaluate_score_trajectories(
                fit_succ, cal_succ, fr_shifted, s_fs, s_cs, s_ev, alpha=a
            )
            if not g_saved:
                amap["global_timer"] = ag
                g_saved = True
            amap[f"{dst_stem}__raw"] = ast
            amap[f"{dst_stem}__aligned"] = aal
        for src_key, dst_stem in JUDGE_SELECT:
            if src_key in judge_tr and src_key in judge_fr:
                ag, ast, aal, _ = vbase.calibrate_and_evaluate_score_trajectories(
                    fit_succ, cal_succ, fr_shifted,
                    {e["rollout_id"]: judge_tr[src_key][e["rollout_id"]] for e in fit_succ},
                    {e["rollout_id"]: judge_tr[src_key][e["rollout_id"]] for e in cal_succ},
                    {e["rollout_id"]: judge_fr[src_key][e["rollout_id"]] for e in fr_shifted},
                    alpha=a,
                )
                amap[f"{dst_stem}__raw"] = ast
                amap[f"{dst_stem}__aligned"] = aal
        pb_out[f"alpha_{a:.2f}"] = _summarize_sota_alarms_block(
            fresh_meta, fresh_oracle_eps, amap, reset_overheads=reset_overheads, n_boot_cl=n_boot_cl
        )

    # --- Protocol 2A: 5-Fold split-conformal strictly within Fresh-384 ---
    folds = vbase._stratified_folds(fresh_meta, num_folds=5)
    p2a_alarms: dict[float, dict[str, dict[str, int | None]]] = {a: defaultdict(dict) for a in alphas}
    for f_idx, held in enumerate(folds):
        held_ids = {e["rollout_id"] for e in held}
        tr_all = [e for e in fresh_meta if e["rollout_id"] not in held_ids]
        f_tr_succ = vbase._hash_order_dicts([e for e in tr_all if e["success"]], f"fresh384_p2a/{f_idx}")
        f_tr_fail = [e for e in tr_all if not e["success"]]
        n_fs = len(f_tr_succ)
        n_fcal = min(n_fs - 10, max(39, math.ceil(n_fs * 2 / 3))) if n_fs >= 49 else math.ceil(n_fs * 2 / 3)
        f_cal_succ = f_tr_succ[:n_fcal]
        f_fit_succ = f_tr_succ[n_fcal:]
        f_fit_eps = f_fit_succ + f_tr_fail

        b_scores_f = sota._fit_score_sota_for_split(
            X_vla_fr, X_prop_fr, raw_chunks_fr, f_fit_eps, f_cal_succ, held,
            default_replan=16, epochs=epochs, seed=f_idx, device=device,
        )
        for a in alphas:
            g_saved = False
            for src_key, dst_stem in SOTA_SELECT:
                if src_key not in b_scores_f:
                    continue
                s_fs, s_cs, s_ev = b_scores_f[src_key]
                ag, ast, aal, _ = vbase.calibrate_and_evaluate_score_trajectories(
                    f_fit_succ, f_cal_succ, held, s_fs, s_cs, s_ev, alpha=a
                )
                if not g_saved:
                    p2a_alarms[a]["global_timer"].update(ag)
                    g_saved = True
                p2a_alarms[a][f"{dst_stem}__raw"].update(ast)
                p2a_alarms[a][f"{dst_stem}__aligned"].update(aal)
            for src_key, dst_stem in JUDGE_SELECT:
                if src_key in judge_fr:
                    ag, ast, aal, _ = vbase.calibrate_and_evaluate_score_trajectories(
                        f_fit_succ, f_cal_succ, held,
                        {e["rollout_id"]: judge_fr[src_key][e["rollout_id"]] for e in f_fit_succ},
                        {e["rollout_id"]: judge_fr[src_key][e["rollout_id"]] for e in f_cal_succ},
                        {e["rollout_id"]: judge_fr[src_key][e["rollout_id"]] for e in held},
                        alpha=a,
                    )
                    p2a_alarms[a][f"{dst_stem}__raw"].update(ast)
                    p2a_alarms[a][f"{dst_stem}__aligned"].update(aal)
        print(f"  [Fresh-384 SOTA Protocol 2A] fold {f_idx + 1}/5 done ({time.time() - t0:.1f}s)", flush=True)

    p2a_out: dict[str, Any] = {}
    for a in alphas:
        p2a_out[f"alpha_{a:.2f}"] = _summarize_sota_alarms_block(
            fresh_meta, fresh_oracle_eps, dict(p2a_alarms[a]), reset_overheads=reset_overheads, n_boot_cl=n_boot_cl
        )

    return {
        "proto2b_frozen_train10": pb_out,
        "proto2a_fresh384_5fold": p2a_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_fresh384_confirmation(
    *,
    train_features_dir: Path,
    fresh_features_dir: Path,
    train_runs: list[Path],
    fresh_runs: list[Path],
    output_dir: Path,
    train_vlm_specs: dict[str, Path] | None = None,
    fresh_vlm_specs: dict[str, Path] | None = None,
    train_judge_dir: Path | None = None,
    fresh_judge_dir: Path | None = None,
    train_tasks: tuple[str, ...] = pilot6.BENCHMARK18_TRAIN_TASKS,
    fresh_tasks: tuple[str, ...] = pilot6.BENCHMARK18_HELDOUT_TASKS,
    alphas: tuple[float, ...] = (0.05, 0.10),
    reset_overheads: tuple[int, ...] = (0, 60),
    skip_sota: bool = False,
    epochs: int = 80,
    grasp_epochs: int = 100,
    n_boot_cl: int = 400,
    grasp_fit_predict_fn: Any = None,
) -> dict[str, Any]:
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"

    tr_index = json.loads((train_features_dir / "perception_index.json").read_text())
    tr_arrays = dict(np.load(train_features_dir / "perception_features.npz"))
    fr_index = json.loads((fresh_features_dir / "perception_index.json").read_text())
    fr_arrays = dict(np.load(fresh_features_dir / "perception_features.npz"))

    train_set = set(train_tasks)
    fresh_set = set(fresh_tasks)
    train_meta = [e for e in tr_index["episodes"] if e["task"] in train_set]
    fresh_meta = [e for e in fr_index["episodes"] if e["task"] in fresh_set]
    _assert_zero_leakage(train_meta, fresh_meta)

    fresh_task_counts: dict[str, dict[str, int]] = {}
    for t in sorted({e["task"] for e in fresh_meta}):
        teps = [e for e in fresh_meta if e["task"] == t]
        ns = sum(1 for e in teps if e["success"])
        fresh_task_counts[t] = {"total": len(teps), "successes": ns, "failures": len(teps) - ns}

    print(
        f"=== FRESH-384 FROZEN CONFIRMATION ({device}) ===\n"
        f"  Train-10 (frozen source): {len(train_meta)} rollouts across {len({e['task'] for e in train_meta})} tasks\n"
        f"  Fresh confirmation set:   {len(fresh_meta)} rollouts across {len(fresh_task_counts)} unseen tasks "
        f"(S={sum(v['successes'] for v in fresh_task_counts.values())}, F={sum(v['failures'] for v in fresh_task_counts.values())})",
        flush=True,
    )

    # 1. Universal 148-D black-box grasp detector (strictly fit on Train-10 -> zero-shot on Fresh-384)
    tr_grasp, fr_grasp, grasp_metrics = _fit_predict_frozen_train10_grasp(
        train_meta, tr_arrays, fresh_meta, fr_arrays,
        cache_path=output_dir / "frozen_train10_grasp_cache.npz",
        epochs=grasp_epochs, seed=0, device=device,
        fit_predict_fn=grasp_fit_predict_fn,
    )
    print(
        f"  [Frozen Train-10 148-D Grasp -> Fresh-384] AUROC={grasp_metrics['macro_auroc']:.4f} "
        f"(pooled={grasp_metrics['pooled_auroc']:.4f}), F1={grasp_metrics['f1']:.4f} "
        f"(macro_F1={grasp_metrics['macro_f1']:.4f}, th={grasp_metrics['frozen_threshold']:.3f})",
        flush=True,
    )

    models_out: dict[str, Any] = {}

    # 2. No-VLM floor (pure 148-D black-box grasp_stage_only)
    empty_tr_v = {e["rollout_id"]: {"predicates": []} for e in train_meta}
    empty_fr_v = {e["rollout_id"]: {"predicates": []} for e in fresh_meta}
    empty_tr_t = {"raw": {e["rollout_id"]: {} for e in train_meta}}
    empty_fr_t = {"raw": {e["rollout_id"]: {} for e in fresh_meta}}
    no_vlm_tr = xvla._build_monitor_episodes(
        train_meta, tr_grasp, empty_tr_v, empty_tr_t, empty_tr_t,
        stage_mode="grasp_only", phys_mode="hard_binary", vlm_variant="raw",
    )
    no_vlm_fr = xvla._build_monitor_episodes(
        fresh_meta, fr_grasp, empty_fr_v, empty_fr_t, empty_fr_t,
        stage_mode="grasp_only", phys_mode="hard_binary", vlm_variant="raw",
    )
    models_out["no_vlm_grasp_stage_only"] = {
        "kind": "floor_no_vlm",
        "perception_fresh384": None,
        "test2_matched_fresh384": None,
        "proto2b_frozen_train10": _evaluate_frozen_protocol_b_with_closed_loop(
            no_vlm_tr, no_vlm_fr, fresh_meta, None, alphas=alphas, reset_overheads=reset_overheads, n_boot_cl=n_boot_cl
        ),
        "proto2a_fresh384_5fold": _evaluate_protocol_2a_fresh_5fold(
            no_vlm_fr, fresh_meta, None, alphas=alphas, reset_overheads=reset_overheads, n_boot_cl=n_boot_cl
        ),
    }

    # 3. VLM backbones (each strictly calibrated on Train-10 -> zero-shot on Fresh-384)
    tr_vlm_map = train_vlm_specs or {}
    fr_vlm_map = fresh_vlm_specs or {}
    for tag, fr_vdir in fr_vlm_map.items():
        if not (fr_vdir / "vlm_destination_index.json").is_file() or not (fr_vdir / "vlm_destination_scores.npz").is_file():
            print(f"  [WARN] Skipping {tag}: missing fresh VLM files under {fr_vdir}", flush=True)
            continue
        fr_v_by_rid, fr_v_arr = t1b._load_vlm_bundle(fr_vdir)
        missing_fr = [e["rollout_id"] for e in fresh_meta if e["rollout_id"] not in fr_v_by_rid]
        if missing_fr:
            print(f"  [WARN] Skipping {tag}: missing {len(missing_fr)}/{len(fresh_meta)} fresh rollouts", flush=True)
            continue

        fr_pt, fr_bt, fr_raw_ld = t1b._build_vlm_tracks(fresh_meta, fr_v_by_rid, fr_v_arr, fr_grasp)
        perc_fr = t1b._vlm_destination_diagnostics(fresh_meta, fr_raw_ld, fr_grasp)
        mon_fr = xvla._build_monitor_episodes(
            fresh_meta, fr_grasp, fr_v_by_rid, fr_pt, fr_bt,
            stage_mode="grasp_and_vlm", phys_mode="hard_binary", vlm_variant="raw",
        )
        t2_fr = p2b._eval_test2_matched_for_vlm(fresh_meta, fr_arrays, fr_v_arr)

        pb_res = None
        tr_vdir = tr_vlm_map.get(tag)
        if tr_vdir is not None and (tr_vdir / "vlm_destination_index.json").is_file() and (tr_vdir / "vlm_destination_scores.npz").is_file():
            tr_v_by_rid, tr_v_arr = t1b._load_vlm_bundle(tr_vdir)
            if all(e["rollout_id"] in tr_v_by_rid for e in train_meta):
                tr_pt, tr_bt, _ = t1b._build_vlm_tracks(train_meta, tr_v_by_rid, tr_v_arr, tr_grasp)
                mon_tr = xvla._build_monitor_episodes(
                    train_meta, tr_grasp, tr_v_by_rid, tr_pt, tr_bt,
                    stage_mode="grasp_and_vlm", phys_mode="hard_binary", vlm_variant="raw",
                )
                pb_res = _evaluate_frozen_protocol_b_with_closed_loop(
                    mon_tr, mon_fr, fresh_meta, fr_raw_ld,
                    alphas=alphas, reset_overheads=reset_overheads, n_boot_cl=n_boot_cl,
                )
            else:
                print(f"  [WARN] {tag}: incomplete Train-10 VLM coverage under {tr_vdir}; skipping Protocol B", flush=True)

        p2a_res = _evaluate_protocol_2a_fresh_5fold(
            mon_fr, fresh_meta, fr_raw_ld, alphas=alphas, reset_overheads=reset_overheads, n_boot_cl=n_boot_cl
        )
        models_out[tag] = {
            "kind": "vlm",
            "train_vlm_dir": str(tr_vdir) if tr_vdir is not None else None,
            "fresh_vlm_dir": str(fr_vdir),
            "perception_fresh384": {
                "macro_raw_auroc": perc_fr["macro_raw_auroc"],
                "universal_any_placement_auroc": perc_fr["universal_any_placement_auroc"],
                "macro_post_release_raw_auroc": perc_fr["macro_post_release_raw_auroc"],
                "macro_raw_zs_f1": perc_fr["macro_raw_zs_f1"],
                "by_task": perc_fr.get("by_task"),
            },
            "test2_matched_fresh384": t2_fr,
            "proto2b_frozen_train10": pb_res,
            "proto2a_fresh384_5fold": p2a_res,
        }

    # 4. Privileged Simulator Oracle ceiling
    ora_tr = p2b._build_oracle_episodes(train_meta)
    ora_fr = p2b._build_oracle_episodes(fresh_meta)
    models_out["simulator_oracle"] = {
        "kind": "ceiling_oracle",
        "perception_fresh384": {"macro_raw_auroc": 1.0, "universal_any_placement_auroc": 1.0, "macro_post_release_raw_auroc": 1.0, "macro_raw_zs_f1": 1.0},
        "test2_matched_fresh384": None,
        "proto2b_frozen_train10": _evaluate_frozen_protocol_b_with_closed_loop(
            ora_tr, ora_fr, fresh_meta, None, alphas=alphas, reset_overheads=reset_overheads, n_boot_cl=n_boot_cl
        ),
        "proto2a_fresh384_5fold": _evaluate_protocol_2a_fresh_5fold(
            ora_fr, fresh_meta, None, alphas=alphas, reset_overheads=reset_overheads, use_task_stage=True, n_boot_cl=n_boot_cl
        ),
    }

    # 5. Unified 2025-2026 Published SOTA Baselines
    sota_out = None
    if not skip_sota:
        sota_out = _evaluate_sota_baselines_fresh384(
            train_meta, tr_arrays, fresh_meta, fr_arrays, ora_fr,
            train_runs=train_runs, fresh_runs=fresh_runs,
            train_judge_dir=train_judge_dir, fresh_judge_dir=fresh_judge_dir,
            alphas=alphas, reset_overheads=reset_overheads,
            epochs=epochs, device=device, n_boot_cl=n_boot_cl,
        )

    summary = {
        "schema_version": 1,
        "train_n_episodes": len(train_meta),
        "train_tasks": sorted({e["task"] for e in train_meta}),
        "fresh_n_episodes": len(fresh_meta),
        "fresh_task_counts": fresh_task_counts,
        "alphas": list(alphas),
        "reset_overheads": list(reset_overheads),
        "frozen_grasp_transfer": grasp_metrics,
        "models": models_out,
        "sota_baselines": sota_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = output_dir / "fresh384_confirmation_summary.json"
    with TemporaryDirectory(dir=output_dir) as tmp:
        staged = Path(tmp) / out_path.name
        staged.write_text(json.dumps(summary, indent=2) + "\n")
        staged.replace(out_path)

    _print_fresh384_summary(summary, out_path)
    return summary


def _print_fresh384_summary(summary: dict[str, Any], out_path: Path) -> None:
    n_fr = summary["fresh_n_episodes"]
    print(f"\n=== FRESH-{n_fr} STRICTLY FROZEN CONFIRMATION SUMMARY (Train-10 -> 8 Unseen Tasks) ===")
    print(f"  {'Model':26s} | {'AUC':6s} | {'P2B@5% Full (vs G)':22s} | {'P2B FPR':7s} | {'P2A@5% Full (vs G)':22s} | {'P2B CL10 R60':13s} | {'T2 dVLM':10s}")
    for tag, m in summary["models"].items():
        auc_s = f"{m['perception_fresh384']['macro_raw_auroc']:.4f}" if m.get("perception_fresh384") else "  —   "
        pb = (m.get("proto2b_frozen_train10") or {}).get("alpha_0.05")
        if pb:
            fp = pb["arms"]["full_physical"]
            dv = pb["paired"]["full_physical_minus_global_timer"]
            pb_s = f"{100*fp['macro_lead_frac']:5.2f}({100*dv['mean_gain_frac']:+5.2f}pp)"
            pb_fpr = f"{100*fp['realized_fpr']:5.1f}%"
        else:
            pb_s = "          —           "
            pb_fpr = "   —   "
        p2a = (m.get("proto2a_fresh384_5fold") or {}).get("alpha_0.05")
        if p2a:
            fp2 = p2a["test1"]["arms"]["full_physical"]
            dv2 = p2a["test1"]["paired"]["full_physical_minus_global_timer"]
            p2a_s = f"{100*fp2['macro_lead_frac']:5.2f}({100*dv2['mean_gain_frac']:+5.2f}pp)"
        else:
            p2a_s = "          —           "
        pb10 = (m.get("proto2b_frozen_train10") or {}).get("alpha_0.10", {}).get("closed_loop", {}).get("reset_60steps")
        if pb10:
            cl_arm = pb10.get("full_physical_gated") or pb10["full_physical_ungated"]
            cl_s = f"{cl_arm['macro_throughput_per_hour']:6.2f}/hr"
        else:
            cl_s = "      —      "
        t2 = m.get("test2_matched_fresh384")
        if t2 and t2.get("n_pairs", 0) > 0:
            d = t2["vlm_logit_delta"]
            t2_s = f"{d['sc_gt_pf']:2d}/{t2['n_pairs']:2d} p={d['sign_test_p']:.3f}" if d.get("sign_test_p") is not None else f"{d['sc_gt_pf']:2d}/{t2['n_pairs']:2d}"
        else:
            t2_s = "    —     "
        print(f"  {tag:26s} | {auc_s:6s} | {pb_s:22s} | {pb_fpr:7s} | {p2a_s:22s} | {cl_s:13s} | {t2_s:10s}")

    sota_blk = summary.get("sota_baselines")
    if sota_blk:
        print(f"\n--- Published SOTA Baselines on Fresh-{n_fr} (Strictly Frozen Train-10 -> Fresh-{n_fr}, alpha=0.05) ---")
        pb05 = sota_blk["proto2b_frozen_train10"]["alpha_0.05"]
        for cname, c in pb05["test1_arms"].items():
            dv = pb05["test1_vs_global_timer"].get(cname)
            if dv:
                ci = dv.get("ci95_frac") or [0.0, 0.0]
                d_str = f"{100*dv['mean_gain_frac']:+6.2f}pp [{100*ci[0]:+5.1f},{100*ci[1]:+5.1f}]"
            else:
                d_str = "     (ref)"
            print(
                f"  {cname:32s} | lead={100*c['macro_lead_frac']:5.2f}% | FPR={100*c['realized_fpr']:5.1f}% "
                f"| rec={100*c['failure_recall']:5.1f}% | vsG={d_str}"
            )
    print(f"\nWrote: {out_path} ({summary['elapsed_sec']}s)", flush=True)


def _parse_kv_specs(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected name=path, got {raw!r}")
        k, v = raw.split("=", 1)
        out[k.strip()] = Path(v.strip())
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--fresh-features", type=Path, required=True)
    parser.add_argument("--train-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--fresh-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-vlm-spec", nargs="*", default=[], help="name=dir pairs for Train-10 VLM bundles")
    parser.add_argument("--fresh-vlm-spec", nargs="*", default=[], help="name=dir pairs for Fresh-384 VLM bundles")
    parser.add_argument("--train-judge-dir", type=Path, default=None)
    parser.add_argument("--fresh-judge-dir", type=Path, default=None)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.10])
    parser.add_argument("--reset-overheads", nargs="+", type=int, default=[0, 60])
    parser.add_argument("--skip-sota", action="store_true")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--grasp-epochs", type=int, default=100)
    parser.add_argument("--n-boot-cl", type=int, default=400)
    args = parser.parse_args(argv)

    run_fresh384_confirmation(
        train_features_dir=args.train_features,
        fresh_features_dir=args.fresh_features,
        train_runs=list(args.train_runs),
        fresh_runs=list(args.fresh_runs),
        output_dir=args.output_dir,
        train_vlm_specs=_parse_kv_specs(args.train_vlm_spec),
        fresh_vlm_specs=_parse_kv_specs(args.fresh_vlm_spec),
        train_judge_dir=args.train_judge_dir,
        fresh_judge_dir=args.fresh_judge_dir,
        alphas=tuple(args.alphas),
        reset_overheads=tuple(args.reset_overheads),
        skip_sota=args.skip_sota,
        epochs=args.epochs,
        grasp_epochs=args.grasp_epochs,
        n_boot_cl=args.n_boot_cl,
    )


if __name__ == "__main__":
    main()
