"""Step 2: Cross-VLA Zero-Shot Black-Box Transfer Evaluation (XR-1 -> RLDX-1).

Evaluates whether our black-box decoupled physical-consequence monitor trained
STRICTLY on XR-1's 10 training tasks transfers ZERO-SHOT to a completely different
frozen VLA architecture (``RLWRLD/RLDX-1-FT-RC365``, flow-matching MSAT action
model with ``replan_steps=8, pred_horizon=16``), using:

1. **Zero-shot policy-invariant black-box grasp transfer (XR-1 10-Train -> RLDX-1):**
   - Extracts a 148-D policy-architecture-invariant causal feature stream shared
     bit-for-bit across XR-1 and RLDX-1: active 56-D RoboCasa proprioception
     history (``[t-6, t-4, t-2, t]``) + 18-D executed RoboCasa actions over a
     fixed 16-step (0.80 s) causal window, augmented with a physical-time-aligned
     16-step (0.80 s) causal delta (``i-1`` on XR-1, ``i-2`` on RLDX-1).
   - Also tests adding frozen black-box wrist SigLIP (``env_proprio_exec_plus_wrist``)
     and compares against RLDX-1 in-domain 5-fold black-box and white-box MSAT
     upper bounds.
2. **Protocol R-A (RLDX-1 5-fold channel-aligned split-conformal @ 5% FPR):**
   - Zero RLDX-1 perception training and zero hand-authored task graphs
     (100% automated LLM-generated task graphs from raw ``task_instruction`` +
     zero-shot / XR-1-LoRA ``Qwen3-VL-4B-Instruct``).
3. **Protocol R-B (True Double Zero-Shot Transfer — ZERO RLDX training AND ZERO
   RLDX calibration rollouts!):**
   - Fits grasp MLP, normalized stage durations, pooled placement grace,
     per-channel 95th-percentile offsets, and conformal thresholds STRICTLY on
     XR-1's 10 Train tasks, then deploys untouched to RLDX-1 (reported both on
     all RLDX-1 tasks AND on the strictly unseen-task + unseen-policy subset).
4. **RLDX-1 Standard VLA Failure-Detection Baselines (5% FPR, raw & ``+G_al``):**
   - **Exact official SAFE STAC-Single** (``pred_horizon=16 > replan_steps=8``,
     active on 100% of RLDX-1 rollouts!), action-chunk dispersion, Mahalanobis &
     k-NN OOD on RLDX MSAT / SigLIP / proprio, in-domain RLDX ``SafeMLP`` /
     ``SafeLSTM``, AND zero-shot XR-1 -> RLDX-1 transferred ``SafeMLP`` / OOD
     black-box baselines.
5. **RLDX-1 Test-2 Equal-Duration Self-Correction Check** (when strict matched
   pairs exist on ``TASK_SPECS`` tasks).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from . import analyze_recovery_pilot6 as pilot6
from . import eval_test1_benchmark18 as t1b
from . import eval_vla_failure_baselines_benchmark18 as vbase
from . import eval_vlm_scoring_upgrades as vupg


ACTIVE_STATE_SLOTS = 4
ACTIVE_STATE_STRIDE = 60
ACTIVE_STATE_DIMS = 14


def extract_active_state_56(state_history_240: np.ndarray) -> np.ndarray:
    """Slice the 4x14 = 56 active RoboCasa proprio channels from (N, 240) padded history."""
    arr = np.asarray(state_history_240, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != ACTIVE_STATE_SLOTS * ACTIVE_STATE_STRIDE:
        raise ValueError(f"Expected (N, 240) state_history, got {arr.shape}")
    reshaped = arr.reshape(len(arr), ACTIVE_STATE_SLOTS, ACTIVE_STATE_STRIDE)
    return np.ascontiguousarray(reshaped[:, :, :ACTIVE_STATE_DIMS].reshape(len(arr), -1))


def causal_physical_time_augment(
    X_ep: np.ndarray,
    decision_steps: np.ndarray,
    *,
    delta_env_steps: int = 16,
) -> np.ndarray:
    """Append causal physical-time delta ``x(t) - x(t_prev)`` with fixed env-step lag.

    Ensures identical physical timescale across policies with different replan
    frequencies (e.g., ``j = i - 1`` on XR-1 with ``replan=16`` and ``j = i - 2``
    on RLDX-1 with ``replan=8`` both measure a 16-step = 0.80 s lag).
    """
    X = np.asarray(X_ep, dtype=np.float32)
    steps = np.asarray(decision_steps, dtype=int)
    n = len(X)
    deltas = np.zeros_like(X)
    for i in range(1, n):
        target = int(steps[i]) - int(delta_env_steps)
        j = int(np.searchsorted(steps[:i], target, side="right")) - 1
        if j < 0:
            j = 0
        deltas[i] = X[i] - X[j]
    return np.concatenate([X, deltas], axis=1)


def build_policy_invariant_matrix(
    arrays: dict[str, np.ndarray],
    episodes: list[dict],
    *,
    include_wrist: bool = False,
    delta_env_steps: int = 16,
) -> np.ndarray:
    """Build strictly causal, policy-architecture-invariant black-box feature matrix.

    Combines active 56-D RoboCasa proprio history (``[t-6, t-4, t-2, t]``) +
    18-D executed RoboCasa actions over a fixed 16-step (0.80 s) window
    (``executed_actions_w16`` if stored, else ``executed_actions``), plus
    optional 1152-D frozen SigLIP wrist embedding, augmented with a
    physical-time-aligned ``delta_env_steps`` causal delta.
    """
    state_56 = extract_active_state_56(arrays["state_history"])
    exec_key = "executed_actions_w16" if "executed_actions_w16" in arrays else "executed_actions"
    exec_18 = np.asarray(arrays[exec_key], dtype=np.float32)
    parts = [state_56, exec_18]
    if include_wrist:
        if "siglip_3cam" not in arrays:
            raise ValueError("siglip_3cam not present in bundle")
        parts.append(np.asarray(arrays["siglip_3cam"][:, 2, :], dtype=np.float32))
    raw = np.concatenate(parts, axis=1)

    out = np.empty((len(raw), raw.shape[1] * 2), dtype=np.float32)
    for ep in episodes:
        s, e = int(ep["start_row"]), int(ep["end_row"])
        out[s:e] = causal_physical_time_augment(
            raw[s:e],
            np.asarray(ep["decision_steps"], dtype=int),
            delta_env_steps=delta_env_steps,
        )
    return out


def any_grasp_label_generic(ep: dict) -> tuple[np.ndarray, bool]:
    """Return ``(binary_grasp_array, has_ground_truth_grasp)`` for any composite task."""
    n = int(ep["end_row"]) - int(ep["start_row"])
    preds = ep.get("predicates_at_decisions") or {}
    task = ep["task"]
    y = np.zeros(n, dtype=bool)
    used_keys: list[str] = []
    if task in pilot6.TASK_SPECS:
        for _, gpreds, _ in pilot6.TASK_SPECS[task]["placements"]:
            for gp in gpreds:
                if gp in preds:
                    y |= np.asarray(preds[gp], dtype=bool)
                    used_keys.append(gp)
    if not used_keys:
        for k, vals in sorted(preds.items()):
            if "grasped" in k:
                y |= np.asarray(vals, dtype=bool)
                used_keys.append(k)
    return y.astype(np.float32), bool(used_keys)


def _best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.15, 0.85, 29):
        pred = y_prob >= th
        tp = int(np.sum(pred & (y_true == 1)))
        fp = int(np.sum(pred & (y_true == 0)))
        fn = int(np.sum((~pred) & (y_true == 1)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th, float(best_f1)


def causal_smooth_and_threshold_physical(
    probs: np.ndarray,
    threshold: float,
    *,
    replan_steps: int = 16,
    smooth_env_steps: int = 32,
) -> np.ndarray:
    """Causal moving-average smoothing with constant physical window across replan rates.

    On XR-1 (``replan_steps=16``), ``smooth_env_steps=32`` gives window=2 decisions;
    on RLDX-1 (``replan_steps=8``), it gives window=4 decisions (same 1.6 s span).
    """
    p = np.asarray(probs, dtype=np.float32)
    win = max(1, int(round(float(smooth_env_steps) / max(1, int(replan_steps)))))
    if win <= 1 or len(p) <= 1:
        return p >= float(threshold)
    csum = np.concatenate([[0.0], np.cumsum(p, dtype=np.float64)])
    idx = np.arange(len(p))
    starts = np.maximum(0, idx - win + 1)
    counts = (idx - starts + 1).astype(np.float64)
    avg = (csum[idx + 1] - csum[starts]) / counts
    return avg >= float(threshold)


def evaluate_cross_vla_transfer_aligned(
    train_episodes: list[pilot6.EpisodeData],
    test_episodes: list[pilot6.EpisodeData],
    *,
    alpha: float = 0.05,
    loss_ref: int = 16,
    require_disjoint_tasks: bool = False,
) -> dict:
    """Protocol R-B: Zero-Shot Cross-VLA Channel-Aligned Conformal Transfer.

    Fits global/stage normalized durations, pooled grace, per-channel 95th-percentile
    alignment offsets, and exact finite-sample split-conformal cutoffs STRICTLY on
    ``train_episodes`` successes (XR-1 Train-10; ZERO target-policy episodes touched!)
    and evaluates directly on ``test_episodes`` (RLDX-1).
    """
    train_tasks = {e.task for e in train_episodes}
    test_tasks = {e.task for e in test_episodes}
    overlap = sorted(train_tasks & test_tasks)
    if require_disjoint_tasks and overlap:
        raise ValueError(f"Double zero-shot leakage: overlapping tasks {overlap}")
    if not test_episodes:
        return {"skipped": True, "reason": "no_test_episodes"}

    train_succ = pilot6._hash_order([e for e in train_episodes if e.success], "protoRB_al/cal")
    n_total = len(train_succ)
    if n_total < 25:
        raise ValueError(f"Need >= 25 train successes for Protocol R-B, got {n_total}")
    n_cal = (
        min(n_total - 10, max(39, math.ceil(n_total * 2 / 3)))
        if n_total >= 49
        else math.ceil(n_total * 2 / 3)
    )
    cal_pool = train_succ[:n_cal]
    fit_pool = train_succ[n_cal:]
    params = t1b._fit_aligned_universal_params(
        fit_pool, alpha=alpha, loss_ref=loss_ref, use_task_stage=False
    )

    arms = ("global_timer", "stage_clock", "global_plus_phys", "full_physical")
    cutoffs = {}
    for arm in arms:
        maxima = [float(np.max(t1b._aligned_channel_scores(ep, params)[arm])) for ep in cal_pool]
        cutoffs[arm] = pilot6._conformal_threshold(maxima, alpha=alpha)

    alarms: dict[str, dict[str, int | None]] = {a: {} for a in arms}
    for ep in test_episodes:
        sc = t1b._aligned_channel_scores(ep, params)
        for arm in arms:
            alarms[arm][ep.rollout_id] = pilot6._alarm_step(ep.decision_steps, sc[arm], cutoffs[arm])

    failures = [e for e in test_episodes if not e.success]
    return {
        "n_train_fit_successes": len(fit_pool),
        "n_train_cal_successes": len(cal_pool),
        "n_test_episodes": len(test_episodes),
        "n_test_tasks": len(test_tasks),
        "overlapping_tasks": overlap,
        "strictly_disjoint_tasks": not bool(overlap),
        "global_frac_q": round(params["global_frac_q"], 4),
        "stg_offset": round(params["stg_offset"], 4),
        "phys_offset": round(params["phys_offset"], 4),
        "cutoffs": {k: (round(v, 5) if v is not None else None) for k, v in cutoffs.items()},
        "arms": {a: t1b._summarize_alarm_dict(test_episodes, alarms[a]) for a in arms},
        "paired": {
            "stage_clock_minus_global_timer": pilot6._paired_bootstrap_ci(
                failures, alarms["stage_clock"], alarms["global_timer"]
            ),
            "global_plus_phys_minus_global_timer": pilot6._paired_bootstrap_ci(
                failures, alarms["global_plus_phys"], alarms["global_timer"]
            ),
            "full_physical_minus_stage_clock": pilot6._paired_bootstrap_ci(
                failures, alarms["full_physical"], alarms["stage_clock"]
            ),
            "full_physical_minus_global_timer": pilot6._paired_bootstrap_ci(
                failures, alarms["full_physical"], alarms["global_timer"]
            ),
        },
    }


def _evaluate_zero_shot_baseline_scores(
    xr1_train_eps: list[dict],
    rldx_test_eps: list[dict],
    xr1_scores_by_rid: dict[str, np.ndarray],
    rldx_scores_by_rid: dict[str, np.ndarray],
    *,
    alpha: float = 0.05,
) -> dict:
    """Calibrate baseline standalone & channel-aligned ``+G_al`` strictly on XR-1
    Train-10 successes and deploy untouched to RLDX-1 episodes."""
    train_succ = vbase._hash_order_dicts([e for e in xr1_train_eps if e["success"]], "rldx_zs_base/cal")
    n_total = len(train_succ)
    n_cal = (
        min(n_total - 10, max(39, math.ceil(n_total * 2 / 3)))
        if n_total >= 49
        else max(1, math.ceil(n_total * 2 / 3))
    )
    cal_eps = train_succ[:n_cal]
    fit_eps = train_succ[n_cal:]

    ep_fracs = [float(e["num_steps"]) / float(e["horizon"]) for e in fit_eps]
    g_q = t1b._quantile_upper(ep_fracs, 1.0 - alpha) if ep_fracs else 1.0
    fit_b_max = [float(np.max(xr1_scores_by_rid[e["rollout_id"]])) for e in fit_eps]
    b_off = t1b._quantile_upper(fit_b_max, 1.0 - alpha) if fit_b_max else 0.0

    cal_g = [float(np.max(np.asarray(e["decision_steps"], dtype=float) / float(e["horizon"]))) for e in cal_eps]
    cal_raw = [float(np.max(xr1_scores_by_rid[e["rollout_id"]])) for e in cal_eps]
    cal_al = [
        float(
            np.max(
                np.maximum(
                    np.asarray(e["decision_steps"], dtype=float) / float(e["horizon"])
                    - g_q
                    + 1.0 / float(e["horizon"]),
                    xr1_scores_by_rid[e["rollout_id"]] - b_off,
                )
            )
        )
        for e in cal_eps
    ]
    tau_g = pilot6._conformal_threshold(cal_g, alpha=alpha)
    tau_raw = pilot6._conformal_threshold(cal_raw, alpha=alpha)
    tau_al = pilot6._conformal_threshold(cal_al, alpha=alpha)

    al_g, al_raw, al_comb = {}, {}, {}
    min_eps = [vbase._to_minimal_episode_data(e) for e in rldx_test_eps]
    for ep in rldx_test_eps:
        rid = ep["rollout_id"]
        ds = np.asarray(ep["decision_steps"], dtype=int)
        h = float(ep["horizon"])
        g_raw = ds.astype(float) / h
        g_c = g_raw - g_q + 1.0 / h
        sc = rldx_scores_by_rid[rid]
        al_g[rid] = pilot6._alarm_step(ds, g_raw, tau_g)
        al_raw[rid] = pilot6._alarm_step(ds, sc, tau_raw)
        al_comb[rid] = pilot6._alarm_step(ds, np.maximum(g_c, sc - b_off), tau_al)

    failures = [e for e in min_eps if not e.success]
    y_ep = np.array([0 if e["success"] else 1 for e in rldx_test_eps], dtype=int)
    s_ep = np.array([float(np.max(rldx_scores_by_rid[e["rollout_id"]])) for e in rldx_test_eps], dtype=float)
    return {
        "episode_auroc": t1b._auroc(y_ep, s_ep),
        "global_timer": t1b._summarize_alarm_dict(min_eps, al_g),
        "standalone": t1b._summarize_alarm_dict(min_eps, al_raw),
        "aligned_with_G": t1b._summarize_alarm_dict(min_eps, al_comb),
        "standalone_minus_G": pilot6._paired_bootstrap_ci(failures, al_raw, al_g),
        "aligned_with_G_minus_G": pilot6._paired_bootstrap_ci(failures, al_comb, al_g),
    }


def _build_monitor_episodes(
    episodes: list[dict],
    any_grasp_bool: dict[str, np.ndarray],
    v_by_rid: dict[str, dict],
    prob_tracks: dict[str, dict[str, dict[str, np.ndarray]]],
    bool_tracks: dict[str, dict[str, dict[str, np.ndarray]]],
    *,
    stage_mode: str,
    phys_mode: str = "hard_binary",
    vlm_variant: str = "raw",
    hold_policy: str = "verified_targets_only",
) -> list[pilot6.EpisodeData]:
    out = []
    for ep in episodes:
        rid = ep["rollout_id"]
        replan = int(ep.get("replan_steps") or 16)
        min_g_dec = max(1, int(round(16.0 / max(1, replan))))
        tkeys = list(v_by_rid[rid]["predicates"]) if rid in v_by_rid else []
        out.append(
            t1b.build_arbitrary_target_monitor_episode(
                ep,
                any_grasp_dec=any_grasp_bool[rid],
                target_prob_map=prob_tracks[vlm_variant].get(rid, {}),
                target_bool_map=bool_tracks[vlm_variant].get(rid, {}),
                target_keys=tkeys,
                stage_mode=stage_mode,
                phys_mode=phys_mode,
                hold_policy=hold_policy,
                min_grasp_steps=16,
                latch_steps=16,
                min_grasp_decisions=min_g_dec,
            )
        )
    return out


def _evaluate_rldx_in_domain_baselines(
    rldx_arrays: dict[str, np.ndarray],
    rldx_episodes: list[dict],
    *,
    rldx_raw_runs: list[Path] | None,
    alpha: float = 0.05,
    num_folds: int = 5,
    safe_epochs: int = 35,
    device=None,
) -> dict:
    """5-fold split-conformal standard VLA baselines on RLDX-1 (including exact STAC-Single)."""
    X_msat = np.concatenate(
        [rldx_arrays["dit_last"].astype(np.float32), rldx_arrays["dit_mean"].astype(np.float32)],
        axis=1,
    )
    X_proprio = build_policy_invariant_matrix(rldx_arrays, rldx_episodes, include_wrist=False)
    has_siglip = "siglip_3cam" in rldx_arrays
    X_siglip = (
        rldx_arrays["siglip_3cam"].astype(np.float32).reshape(len(X_msat), -1)
        if has_siglip
        else None
    )

    stac_exact = vbase.load_raw_stac_scores(rldx_raw_runs, rldx_episodes, exec_horizon=8)
    raw_disp = {e["rollout_id"]: vbase.compute_action_chunk_dispersion(rldx_arrays, e) for e in rldx_episodes}
    raw_stac = {
        e["rollout_id"]: (
            stac_exact[e["rollout_id"]]
            if e["rollout_id"] in stac_exact
            else vbase.compute_adjacent_chunk_delta(rldx_arrays, e)
        )
        for e in rldx_episodes
    }

    folds = vbase._stratified_folds(rldx_episodes, num_folds=num_folds)
    min_eps = [vbase._to_minimal_episode_data(e) for e in rldx_episodes]
    oof_global: dict[str, int | None] = {}
    oof_raw: dict[str, dict[str, int | None]] = defaultdict(dict)
    oof_al: dict[str, dict[str, int | None]] = defaultdict(dict)
    oof_ep_max: dict[str, dict[str, float]] = defaultdict(dict)

    for fold_idx, held in enumerate(folds):
        held_ids = {e["rollout_id"] for e in held}
        train_all = [e for e in rldx_episodes if e["rollout_id"] not in held_ids]
        train_succ = vbase._hash_order_dicts(
            [e for e in train_all if e["success"]], f"rldx_base/f{fold_idx}"
        )
        train_fail = vbase._hash_order_dicts(
            [e for e in train_all if not e["success"]], f"rldx_base_f/f{fold_idx}"
        )
        n_s = len(train_succ)
        n_cal = min(n_s - 5, max(19, math.ceil(n_s * 2 / 3))) if n_s >= 25 else max(1, n_s // 2)
        cal_succ = train_succ[:n_cal]
        fit_succ = train_succ[n_cal:]
        fit_sup = fit_succ + train_fail
        eval_eps = cal_succ + held

        def _register_family(prefix: str, fit_tr: dict[str, np.ndarray], ev_tr: dict[str, np.ndarray], aggs: tuple[str, ...]):
            for agg in aggs:
                name = f"{prefix}__{agg}"
                fit_ag = {rid: vbase.aggregate_scores(v, agg) for rid, v in fit_tr.items()}
                ev_ag = {rid: vbase.aggregate_scores(v, agg) for rid, v in ev_tr.items()}
                ep_fracs = [float(e["num_steps"]) / float(e["horizon"]) for e in fit_succ]
                g_q = t1b._quantile_upper(ep_fracs, 1.0 - alpha) if ep_fracs else 1.0
                fit_b_max = [float(np.max(fit_ag[e["rollout_id"]])) for e in fit_succ]
                b_off = t1b._quantile_upper(fit_b_max, 1.0 - alpha) if fit_b_max else 0.0

                cal_g = [float(np.max(np.asarray(e["decision_steps"], dtype=float) / float(e["horizon"]))) for e in cal_succ]
                cal_raw = [float(np.max(ev_ag[e["rollout_id"]])) for e in cal_succ]
                cal_al = [
                    float(
                        np.max(
                            np.maximum(
                                np.asarray(e["decision_steps"], dtype=float) / float(e["horizon"])
                                - g_q
                                + 1.0 / float(e["horizon"]),
                                ev_ag[e["rollout_id"]] - b_off,
                            )
                        )
                    )
                    for e in cal_succ
                ]
                tau_g = pilot6._conformal_threshold(cal_g, alpha=alpha)
                tau_raw = pilot6._conformal_threshold(cal_raw, alpha=alpha)
                tau_al = pilot6._conformal_threshold(cal_al, alpha=alpha)

                for ep in held:
                    rid = ep["rollout_id"]
                    ds = np.asarray(ep["decision_steps"], dtype=int)
                    h = float(ep["horizon"])
                    g_raw = ds.astype(float) / h
                    g_c = g_raw - g_q + 1.0 / h
                    sc = ev_ag[rid]
                    oof_global[rid] = pilot6._alarm_step(ds, g_raw, tau_g)
                    oof_raw[name][rid] = pilot6._alarm_step(ds, sc, tau_raw)
                    oof_al[name][rid] = pilot6._alarm_step(ds, np.maximum(g_c, sc - b_off), tau_al)
                    oof_ep_max[name][rid] = float(np.max(sc))

        # Action baselines (exact STAC-Single + dispersion)
        _register_family(
            "stac_single_exact" if len(stac_exact) == len(rldx_episodes) else "action_inconsistency",
            {e["rollout_id"]: raw_stac[e["rollout_id"]] for e in fit_succ},
            {e["rollout_id"]: raw_stac[e["rollout_id"]] for e in eval_eps},
            ("running_max", "running_mean", "cumulative_sum"),
        )
        _register_family(
            "action_chunk_dispersion",
            {e["rollout_id"]: raw_disp[e["rollout_id"]] for e in fit_succ},
            {e["rollout_id"]: raw_disp[e["rollout_id"]] for e in eval_eps},
            ("running_max", "running_mean"),
        )

        # Unsupervised OOD baselines (success-only fit_succ)
        def _slice_concat(X, eps_list):
            return np.concatenate([X[e["start_row"] : e["end_row"]] for e in eps_list], axis=0)

        def _unslice(vec, eps_list):
            out = {}
            c = 0
            for e in eps_list:
                ln = e["end_row"] - e["start_row"]
                out[e["rollout_id"]] = vec[c : c + ln]
                c += ln
            return out

        for label, Xm, pca_d, do_knn, aggs in (
            ("rldx_msat", X_msat, 64, True, ("running_max", "running_mean", "cumulative_sum")),
            ("proprio_inv", X_proprio, 32, False, ("running_max", "running_mean")),
        ):
            sf, se = vbase.fit_score_mahalanobis_pca(
                _slice_concat(Xm, fit_succ), _slice_concat(Xm, eval_eps), pca_dim=pca_d, seed=fold_idx
            )
            _register_family(f"mahalanobis_{label}_pca{pca_d}", _unslice(sf, fit_succ), _unslice(se, eval_eps), aggs)
            if do_knn:
                kf, ke = vbase.fit_score_knn_cosine(
                    _slice_concat(Xm, fit_succ), _slice_concat(Xm, eval_eps), k=5, seed=fold_idx
                )
                _register_family(f"knn_cosine_{label}_k5", _unslice(kf, fit_succ), _unslice(ke, eval_eps), ("running_max", "running_mean"))

        if X_siglip is not None:
            sf, se = vbase.fit_score_mahalanobis_pca(
                _slice_concat(X_siglip, fit_succ), _slice_concat(X_siglip, eval_eps), pca_dim=64, seed=fold_idx
            )
            _register_family("mahalanobis_siglip3cam_pca64", _unslice(sf, fit_succ), _unslice(se, eval_eps), ("running_max", "running_mean"))
            kf, ke = vbase.fit_score_knn_cosine(
                _slice_concat(X_siglip, fit_succ), _slice_concat(X_siglip, eval_eps), k=5, seed=fold_idx
            )
            _register_family("knn_cosine_siglip3cam_k5", _unslice(kf, fit_succ), _unslice(ke, eval_eps), ("running_max", "running_mean"))

        # Supervised SAFE baselines on RLDX-1 (fit strictly on fit_sup, disjoint from cal_succ!)
        sup_specs = [
            ("safe_mlp_rldx_msat", X_msat, "mlp", False),
            ("safe_lstm_rldx_msat", X_msat, "lstm", False),
            ("safe_mlp_proprio_inv", X_proprio, "mlp", False),
        ]
        if X_siglip is not None:
            sup_specs.append(("safe_mlp_siglip3cam", X_siglip, "mlp", False))

        for sname, Xm, mtype, cum_mlp in sup_specs:
            f_tr, e_tr = vbase._fit_predict_safe_model(
                Xm, fit_sup, eval_eps, model_type=mtype, cumulative_mlp=cum_mlp,
                epochs=safe_epochs, seed=fold_idx, device=device,
            )
            f_succ = {e["rollout_id"]: f_tr[e["rollout_id"]] for e in fit_succ}
            _register_family(sname, f_succ, e_tr, ("running_max",))

    failures = [e for e in min_eps if not e.success]
    y_ep = np.array([0 if e["success"] else 1 for e in rldx_episodes], dtype=int)
    methods = {}
    for name in sorted(oof_raw):
        s_ep = np.array([oof_ep_max[name][e["rollout_id"]] for e in rldx_episodes], dtype=float)
        methods[name] = {
            "episode_auroc": t1b._auroc(y_ep, s_ep),
            "standalone": t1b._summarize_alarm_dict(min_eps, oof_raw[name]),
            "aligned_with_G": t1b._summarize_alarm_dict(min_eps, oof_al[name]),
            "standalone_minus_G": pilot6._paired_bootstrap_ci(failures, oof_raw[name], oof_global),
            "aligned_with_G_minus_G": pilot6._paired_bootstrap_ci(failures, oof_al[name], oof_global),
        }
    return {
        "stac_exact_rollouts": len(stac_exact),
        "total_rollouts": len(rldx_episodes),
        "global_timer": t1b._summarize_alarm_dict(min_eps, oof_global),
        "methods": methods,
    }


def run_cross_vla_rldx1(
    *,
    xr1_features_dir: Path,
    xr1_vlm_zs_dir: Path | None,
    rldx_features_dir: Path,
    rldx_vlm_llm_zs_dir: Path,
    rldx_vlm_llm_lora_dir: Path | None,
    rldx_raw_runs: list[Path] | None,
    output_dir: Path,
    grasp_hidden_dim: int = 128,
    grasp_epochs: int = 100,
    safe_epochs: int = 35,
    num_folds: int = 5,
    alpha: float = 0.05,
    xr1_train_tasks: tuple[str, ...] = pilot6.BENCHMARK18_TRAIN_TASKS,
) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output_dir}")

    import torch
    from . import eval_perception_floor as pfloor

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    xr1_idx = json.loads((xr1_features_dir / "perception_index.json").read_text())
    xr1_arr = dict(np.load(xr1_features_dir / "perception_features.npz"))
    xr1_all_eps = xr1_idx["episodes"]
    xr1_train_set = set(xr1_train_tasks)
    xr1_train_eps = [e for e in xr1_all_eps if e["task"] in xr1_train_set]
    if not xr1_train_eps:
        raise RuntimeError(f"No XR-1 training episodes found for tasks {sorted(xr1_train_set)}")

    rldx_idx = json.loads((rldx_features_dir / "perception_index.json").read_text())
    rldx_arr = dict(np.load(rldx_features_dir / "perception_features.npz"))
    rldx_eps = rldx_idx["episodes"]
    rldx_tasks = sorted({e["task"] for e in rldx_eps})
    unseen_tasks = [t for t in rldx_tasks if t not in xr1_train_set]
    n_succ = sum(1 for e in rldx_eps if e["success"])
    n_fail = len(rldx_eps) - n_succ
    print(
        f"Cross-VLA Transfer (XR-1 Train-{len(xr1_train_set)}={len(xr1_train_eps)} -> "
        f"RLDX-1={len(rldx_eps)} [{n_succ}S/{n_fail}F], {len(rldx_tasks)} tasks, "
        f"{len(unseen_tasks)} unseen | {device})"
    )

    # ------------------------------------------------------------------
    # 1. Zero-shot Cross-VLA Universal Grasp Perception Transfer
    # ------------------------------------------------------------------
    X_xr1_inv = build_policy_invariant_matrix(xr1_arr, xr1_all_eps, include_wrist=False)
    X_rldx_inv = build_policy_invariant_matrix(rldx_arr, rldx_eps, include_wrist=False)

    X_tr_g = np.concatenate([X_xr1_inv[e["start_row"] : e["end_row"]] for e in xr1_train_eps], axis=0)
    y_tr_g = np.concatenate([any_grasp_label_generic(e)[0] for e in xr1_train_eps])
    X_ev_g = np.concatenate([X_rldx_inv[e["start_row"] : e["end_row"]] for e in rldx_eps], axis=0)

    p_tr_g, p_rldx_g = pfloor.fit_predict_probe(
        X_tr_g, y_tr_g, X_ev_g, device=device, hidden_dim=grasp_hidden_dim, epochs=grasp_epochs, seed=0
    )
    grasp_th, _ = _best_f1_threshold(y_tr_g, p_tr_g)

    rldx_grasp_prob: dict[str, np.ndarray] = {}
    rldx_grasp_bool: dict[str, np.ndarray] = {}
    cur = 0
    for ep in rldx_eps:
        ln = ep["end_row"] - ep["start_row"]
        pr = p_rldx_g[cur : cur + ln]
        rldx_grasp_prob[ep["rollout_id"]] = pr
        rldx_grasp_bool[ep["rollout_id"]] = causal_smooth_and_threshold_physical(
            pr, grasp_th, replan_steps=int(ep.get("replan_steps") or 8)
        )
        cur += ln

    # Optional black-box wrist+proprio ablation
    wrist_transfer_diag = None
    rldx_grasp_bool_wrist: dict[str, np.ndarray] | None = None
    if "siglip_3cam" in xr1_arr and "siglip_3cam" in rldx_arr:
        X_xr1_w = build_policy_invariant_matrix(xr1_arr, xr1_all_eps, include_wrist=True)
        X_rldx_w = build_policy_invariant_matrix(rldx_arr, rldx_eps, include_wrist=True)
        Xw_tr = np.concatenate([X_xr1_w[e["start_row"] : e["end_row"]] for e in xr1_train_eps], axis=0)
        Xw_ev = np.concatenate([X_rldx_w[e["start_row"] : e["end_row"]] for e in rldx_eps], axis=0)
        pw_tr, pw_ev = pfloor.fit_predict_probe(
            Xw_tr, y_tr_g, Xw_ev, device=device, hidden_dim=grasp_hidden_dim, epochs=grasp_epochs, seed=0
        )
        th_w, _ = _best_f1_threshold(y_tr_g, pw_tr)
        rldx_grasp_bool_wrist = {}
        yw_list, pw_list, pbw_list = [], [], []
        c = 0
        for ep in rldx_eps:
            ln = ep["end_row"] - ep["start_row"]
            pr = pw_ev[c : c + ln]
            pb = causal_smooth_and_threshold_physical(pr, th_w, replan_steps=int(ep.get("replan_steps") or 8))
            rldx_grasp_bool_wrist[ep["rollout_id"]] = pb
            yg, has_gt = any_grasp_label_generic(ep)
            if has_gt:
                yw_list.append(yg)
                pw_list.append(pr)
                pbw_list.append(pb)
            c += ln
        if yw_list:
            yw_all = np.concatenate(yw_list)
            pw_all = np.concatenate(pw_list)
            pbw_all = np.concatenate(pbw_list)
            wrist_transfer_diag = {
                "auroc": t1b._auroc(yw_all, pw_all),
                "threshold_from_xr1": round(th_w, 3),
                **_binary_summary(yw_all, pbw_all),
            }

    # Evaluate zero-shot grasp transfer on all RLDX tasks with ground-truth grasp predicates
    grasp_by_task = {}
    y_gt_all, p_gt_all, b_gt_all = [], [], []
    y_unseen_all, p_unseen_all, b_unseen_all = [], [], []
    for task in rldx_tasks:
        teps = [e for e in rldx_eps if e["task"] == task]
        yt_l, pt_l, bt_l = [], [], []
        for ep in teps:
            yg, has_gt = any_grasp_label_generic(ep)
            if has_gt:
                yt_l.append(yg)
                pt_l.append(rldx_grasp_prob[ep["rollout_id"]])
                bt_l.append(rldx_grasp_bool[ep["rollout_id"]])
        if yt_l:
            yt = np.concatenate(yt_l)
            pt = np.concatenate(pt_l)
            bt = np.concatenate(bt_l)
            y_gt_all.append(yt)
            p_gt_all.append(pt)
            b_gt_all.append(bt)
            if task not in xr1_train_set:
                y_unseen_all.append(yt)
                p_unseen_all.append(pt)
                b_unseen_all.append(bt)
            grasp_by_task[task] = {
                "unseen_task": task not in xr1_train_set,
                "n_decisions": int(len(yt)),
                "pos_rate": round(float(yt.mean()), 4),
                "auroc": t1b._auroc(yt, pt),
                **_binary_summary(yt, bt),
            }

    # RLDX-1 in-domain 5-fold grasp upper bounds (black-box proprio_inv vs white-box MSAT)
    rldx_indomain_grasp = {}
    gt_rldx_eps = [e for e in rldx_eps if any_grasp_label_generic(e)[1]]
    if len(gt_rldx_eps) >= num_folds:
        X_rldx_msat = np.concatenate(
            [rldx_arr["dit_last"].astype(np.float32), rldx_arr["dit_mean"].astype(np.float32)], axis=1
        )
        gt_folds = vbase._stratified_folds(gt_rldx_eps, num_folds=num_folds)
        for stream_name, Xm in (("rldx_indomain_proprio_inv", X_rldx_inv), ("rldx_indomain_msat", X_rldx_msat)):
            oof_y, oof_p = [], []
            for fi, held in enumerate(gt_folds):
                hids = {e["rollout_id"] for e in held}
                tr = [e for e in gt_rldx_eps if e["rollout_id"] not in hids]
                if not tr:
                    continue
                Xtr = np.concatenate([Xm[e["start_row"] : e["end_row"]] for e in tr], axis=0)
                ytr = np.concatenate([any_grasp_label_generic(e)[0] for e in tr])
                Xhe = np.concatenate([Xm[e["start_row"] : e["end_row"]] for e in held], axis=0)
                yhe = np.concatenate([any_grasp_label_generic(e)[0] for e in held])
                _, phe = pfloor.fit_predict_probe(
                    Xtr, ytr, Xhe, device=device, hidden_dim=grasp_hidden_dim, epochs=grasp_epochs, seed=fi
                )
                oof_y.append(yhe)
                oof_p.append(phe)
            if oof_y:
                rldx_indomain_grasp[stream_name] = {
                    "auroc": t1b._auroc(np.concatenate(oof_y), np.concatenate(oof_p)),
                }

    perception_summary = {
        "stream": "env_proprio_exec_w16_148d",
        "xr1_train_threshold": round(grasp_th, 3),
        "rldx_zeroshot_all_gt": (
            {
                "auroc": t1b._auroc(np.concatenate(y_gt_all), np.concatenate(p_gt_all)),
                **_binary_summary(np.concatenate(y_gt_all), np.concatenate(b_gt_all)),
            }
            if y_gt_all
            else None
        ),
        "rldx_zeroshot_unseen_tasks_gt": (
            {
                "auroc": t1b._auroc(np.concatenate(y_unseen_all), np.concatenate(p_unseen_all)),
                **_binary_summary(np.concatenate(y_unseen_all), np.concatenate(b_unseen_all)),
            }
            if y_unseen_all
            else None
        ),
        "rldx_zeroshot_plus_wrist_gt": wrist_transfer_diag,
        "rldx_indomain_5fold_upper_bound": rldx_indomain_grasp,
        "by_task": grasp_by_task,
    }
    print(
        f"  Zero-shot XR-1->RLDX grasp (148-D black-box): "
        f"all={perception_summary['rldx_zeroshot_all_gt']} | "
        f"unseen={perception_summary['rldx_zeroshot_unseen_tasks_gt']}"
    )

    # Leak-free LOTO grasp on XR-1 Train-10 (for Protocol R-B calibration strictly on XR-1!)
    xr1_loto_grasp_bool: dict[str, np.ndarray] = {}
    for held_task in sorted(xr1_train_set):
        sub_tr = [e for e in xr1_train_eps if e["task"] != held_task]
        sub_ev = [e for e in xr1_train_eps if e["task"] == held_task]
        if not sub_ev:
            continue
        Xs_tr = np.concatenate([X_xr1_inv[e["start_row"] : e["end_row"]] for e in sub_tr], axis=0)
        ys_tr = np.concatenate([any_grasp_label_generic(e)[0] for e in sub_tr])
        Xs_ev = np.concatenate([X_xr1_inv[e["start_row"] : e["end_row"]] for e in sub_ev], axis=0)
        ps_tr, ps_ev = pfloor.fit_predict_probe(
            Xs_tr, ys_tr, Xs_ev, device=device, hidden_dim=grasp_hidden_dim, epochs=grasp_epochs, seed=1
        )
        th_s, _ = _best_f1_threshold(ys_tr, ps_tr)
        c2 = 0
        for ep in sub_ev:
            ln = ep["end_row"] - ep["start_row"]
            xr1_loto_grasp_bool[ep["rollout_id"]] = causal_smooth_and_threshold_physical(
                ps_ev[c2 : c2 + ln], th_s, replan_steps=int(ep.get("replan_steps") or 16)
            )
            c2 += ln

    # ------------------------------------------------------------------
    # 2. Load Automated LLM-Graph VLM Scores on RLDX-1 (+ XR-1 ZS VLM for Proto R-B)
    # ------------------------------------------------------------------
    v_llm_zs_idx, v_llm_zs_arr = t1b._load_vlm_bundle(rldx_vlm_llm_zs_dir)
    pt_zs, bt_zs, _ = t1b._build_vlm_tracks(rldx_eps, v_llm_zs_idx, v_llm_zs_arr, rldx_grasp_bool)

    v_llm_lora_idx = v_llm_lora_arr = pt_lora = bt_lora = None
    if rldx_vlm_llm_lora_dir is not None and (rldx_vlm_llm_lora_dir / "vlm_destination_index.json").exists():
        v_llm_lora_idx, v_llm_lora_arr = t1b._load_vlm_bundle(rldx_vlm_llm_lora_dir)
        pt_lora, bt_lora, _ = t1b._build_vlm_tracks(rldx_eps, v_llm_lora_idx, v_llm_lora_arr, rldx_grasp_bool)

    xr1_v_idx = xr1_v_arr = xr1_pt = xr1_bt = None
    if xr1_vlm_zs_dir is not None and (xr1_vlm_zs_dir / "vlm_destination_index.json").exists():
        xr1_v_idx, xr1_v_arr = t1b._load_vlm_bundle(xr1_vlm_zs_dir)
        xr1_pt, xr1_bt, _ = t1b._build_vlm_tracks(xr1_train_eps, xr1_v_idx, xr1_v_arr, xr1_loto_grasp_bool)

    # ------------------------------------------------------------------
    # 3. Protocol R-A (RLDX-1 5-Fold Channel-Aligned) & Protocol R-B (XR-1 -> RLDX-1 True Zero-Shot)
    # ------------------------------------------------------------------
    monitor_configs: list[tuple[str, list[pilot6.EpisodeData], list[pilot6.EpisodeData] | None]] = []

    # Grasp-only stage clock (ZERO VLM)
    rldx_gonly = _build_monitor_episodes(
        rldx_eps, rldx_grasp_bool, {}, defaultdict(dict), defaultdict(dict),
        stage_mode="grasp_only", hold_policy="placement_only",
    )
    xr1_gonly = _build_monitor_episodes(
        xr1_train_eps, xr1_loto_grasp_bool, {}, defaultdict(dict), defaultdict(dict),
        stage_mode="grasp_only", hold_policy="placement_only",
    )
    monitor_configs.append(("xr1_blackbox__grasp_stage_only_no_vlm", rldx_gonly, xr1_gonly))

    if rldx_grasp_bool_wrist is not None:
        rldx_gonly_w = _build_monitor_episodes(
            rldx_eps, rldx_grasp_bool_wrist, {}, defaultdict(dict), defaultdict(dict),
            stage_mode="grasp_only", hold_policy="placement_only",
        )
        monitor_configs.append(("xr1_blackbox_wrist__grasp_stage_only_no_vlm", rldx_gonly_w, None))

    # Automated LLM-graph Base ZS VLM
    for stg_name, stg_mode in (("grasp_stage", "grasp_only"), ("gv_stage", "grasp_and_vlm"), ("nostage", "none")):
        rldx_m = _build_monitor_episodes(
            rldx_eps, rldx_grasp_bool, v_llm_zs_idx, pt_zs, bt_zs,
            stage_mode=stg_mode, phys_mode="hard_binary", vlm_variant="raw",
        )
        xr1_m = (
            _build_monitor_episodes(
                xr1_train_eps, xr1_loto_grasp_bool, xr1_v_idx, xr1_pt, xr1_bt,
                stage_mode=stg_mode, phys_mode="hard_binary", vlm_variant="raw",
            )
            if xr1_v_idx is not None
            else None
        )
        monitor_configs.append((f"xr1_blackbox__llm_zs__{stg_name}", rldx_m, xr1_m))

        if rldx_grasp_bool_wrist is not None and stg_name in ("grasp_stage", "gv_stage"):
            rldx_mw = _build_monitor_episodes(
                rldx_eps, rldx_grasp_bool_wrist, v_llm_zs_idx, pt_zs, bt_zs,
                stage_mode=stg_mode, phys_mode="hard_binary", vlm_variant="raw",
            )
            monitor_configs.append((f"xr1_blackbox_wrist__llm_zs__{stg_name}", rldx_mw, None))

    # Automated LLM-graph XR-1 10-Train LoRA VLM
    if v_llm_lora_idx is not None:
        for stg_name, stg_mode in (("grasp_stage", "grasp_only"), ("gv_stage", "grasp_and_vlm"), ("nostage", "none")):
            rldx_m = _build_monitor_episodes(
                rldx_eps, rldx_grasp_bool, v_llm_lora_idx, pt_lora, bt_lora,
                stage_mode=stg_mode, phys_mode="hard_binary", vlm_variant="raw",
            )
            xr1_m = (
                _build_monitor_episodes(
                    xr1_train_eps, xr1_loto_grasp_bool, xr1_v_idx, xr1_pt, xr1_bt,
                    stage_mode=stg_mode, phys_mode="hard_binary", vlm_variant="raw",
                )
                if xr1_v_idx is not None
                else None
            )
            monitor_configs.append((f"xr1_blackbox__llm_lora10__{stg_name}", rldx_m, xr1_m))

    proto_ra_aligned = {}
    proto_rb_all = {}
    proto_rb_unseen_only = {}
    unseen_set = set(unseen_tasks)

    for cfg_name, rldx_m, xr1_m in monitor_configs:
        proto_ra_aligned[cfg_name] = t1b.evaluate_channel_aligned_split_conformal(
            rldx_m, num_folds=num_folds, alpha=alpha, use_task_stage=False
        )
        if xr1_m is not None:
            proto_rb_all[cfg_name] = evaluate_cross_vla_transfer_aligned(
                xr1_m, rldx_m, alpha=alpha, require_disjoint_tasks=False
            )
            rldx_unseen_m = [e for e in rldx_m if e.task in unseen_set]
            if rldx_unseen_m:
                proto_rb_unseen_only[cfg_name] = evaluate_cross_vla_transfer_aligned(
                    xr1_m, rldx_unseen_m, alpha=alpha, require_disjoint_tasks=True
                )

    # Simulator oracle + Test-2 SC event audit on RLDX tasks present in pilot6.TASK_SPECS
    oracle_rldx_eps = []
    for ep in rldx_eps:
        if ep["task"] in pilot6.TASK_SPECS and ep.get("recovery_observations"):
            row_like = {
                "rollout_id": ep["rollout_id"],
                "task_name": ep["task"],
                "environment_seed": ep["seed"],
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
            oracle_rldx_eps.append(pilot6.extract_episode(row_like, trace_like))
    oracle_rldx_summary = None
    if oracle_rldx_eps and sum(e.success for e in oracle_rldx_eps) >= 10:
        oracle_rldx_summary = {
            "tasks": sorted({e.task for e in oracle_rldx_eps}),
            "n_episodes": len(oracle_rldx_eps),
            "aligned_5fold": t1b.evaluate_channel_aligned_split_conformal(
                oracle_rldx_eps, num_folds=num_folds, alpha=alpha, use_task_stage=False
            ),
            "test2_event_audit": pilot6.build_test2_pairs(oracle_rldx_eps),
        }

    # ------------------------------------------------------------------
    # 4. RLDX-1 Standard VLA Baselines (in-domain 5-fold + XR-1->RLDX zero-shot!)
    # ------------------------------------------------------------------
    rldx_indomain_baselines = _evaluate_rldx_in_domain_baselines(
        rldx_arr,
        rldx_eps,
        rldx_raw_runs=rldx_raw_runs,
        alpha=alpha,
        num_folds=num_folds,
        safe_epochs=safe_epochs,
        device=device,
    )

    # Zero-shot XR-1 -> RLDX-1 black-box VLA baselines (trained & calibrated strictly on XR-1 Train-10!)
    xr1_to_rldx_baselines = {}
    xr1_tr_succ = [e for e in xr1_train_eps if e["success"]]
    xr1_tr_fail = [e for e in xr1_train_eps if not e["success"]]
    xr1_tr_s_ord = vbase._hash_order_dicts(xr1_tr_succ, "rldx_zs_base/fit")
    n_xs = len(xr1_tr_s_ord)
    n_xcal = min(n_xs - 10, max(39, math.ceil(n_xs * 2 / 3))) if n_xs >= 49 else max(1, math.ceil(n_xs * 2 / 3))
    xr1_fit_succ = xr1_tr_s_ord[n_xcal:]
    xr1_fit_sup = xr1_fit_succ + xr1_tr_fail

    def _concat_for(X, eps_list):
        return np.concatenate([X[e["start_row"] : e["end_row"]] for e in eps_list], axis=0)

    def _unslice_for(vec, eps_list):
        d = {}
        c = 0
        for e in eps_list:
            ln = e["end_row"] - e["start_row"]
            d[e["rollout_id"]] = vec[c : c + ln]
            c += ln
        return d

    # 4a. Unsupervised OOD XR-1 -> RLDX-1 (proprio_inv & siglip_3cam)
    sf_p, se_p = vbase.fit_score_mahalanobis_pca(
        _concat_for(X_xr1_inv, xr1_fit_succ),
        np.concatenate([_concat_for(X_xr1_inv, xr1_train_eps), _concat_for(X_rldx_inv, rldx_eps)], axis=0),
        pca_dim=32,
        seed=0,
    )
    n_xr1_rows = sum(e["end_row"] - e["start_row"] for e in xr1_train_eps)
    xr1_maha_p = {k: vbase.aggregate_scores(v, "running_max") for k, v in _unslice_for(se_p[:n_xr1_rows], xr1_train_eps).items()}
    rldx_maha_p = {k: vbase.aggregate_scores(v, "running_max") for k, v in _unslice_for(se_p[n_xr1_rows:], rldx_eps).items()}
    xr1_to_rldx_baselines["mahalanobis_proprio_inv__running_max"] = _evaluate_zero_shot_baseline_scores(
        xr1_train_eps, rldx_eps, xr1_maha_p, rldx_maha_p, alpha=alpha
    )

    if "siglip_3cam" in xr1_arr and "siglip_3cam" in rldx_arr:
        X_xr1_sig = xr1_arr["siglip_3cam"].astype(np.float32).reshape(len(X_xr1_inv), -1)
        X_rldx_sig = rldx_arr["siglip_3cam"].astype(np.float32).reshape(len(X_rldx_inv), -1)
        _, se_s = vbase.fit_score_mahalanobis_pca(
            _concat_for(X_xr1_sig, xr1_fit_succ),
            np.concatenate([_concat_for(X_xr1_sig, xr1_train_eps), _concat_for(X_rldx_sig, rldx_eps)], axis=0),
            pca_dim=64,
            seed=0,
        )
        xr1_maha_s = {k: vbase.aggregate_scores(v, "running_max") for k, v in _unslice_for(se_s[:n_xr1_rows], xr1_train_eps).items()}
        rldx_maha_s = {k: vbase.aggregate_scores(v, "running_max") for k, v in _unslice_for(se_s[n_xr1_rows:], rldx_eps).items()}
        xr1_to_rldx_baselines["mahalanobis_siglip3cam__running_max"] = _evaluate_zero_shot_baseline_scores(
            xr1_train_eps, rldx_eps, xr1_maha_s, rldx_maha_s, alpha=alpha
        )

    # 4b. Supervised SafeMLP XR-1 -> RLDX-1 (proprio_inv & siglip_3cam)
    def _fit_xr1_eval_rldx_safe_mlp(X_xr1, X_rldx):
        X_joint = np.concatenate([X_xr1, X_rldx], axis=0)
        off = len(X_xr1)
        rldx_shifted = [
            {**e, "start_row": e["start_row"] + off, "end_row": e["end_row"] + off}
            for e in rldx_eps
        ]
        _, ev_all = vbase._fit_predict_safe_model(
            X_joint, xr1_fit_sup, xr1_train_eps + rldx_shifted,
            model_type="mlp", cumulative_mlp=False, epochs=safe_epochs, seed=0, device=device,
        )
        xr1_sc = {e["rollout_id"]: vbase.aggregate_scores(ev_all[e["rollout_id"]], "running_max") for e in xr1_train_eps}
        rldx_sc = {e["rollout_id"]: vbase.aggregate_scores(ev_all[e["rollout_id"]], "running_max") for e in rldx_eps}
        return _evaluate_zero_shot_baseline_scores(xr1_train_eps, rldx_eps, xr1_sc, rldx_sc, alpha=alpha)

    xr1_to_rldx_baselines["safe_mlp_proprio_inv__running_max"] = _fit_xr1_eval_rldx_safe_mlp(X_xr1_inv, X_rldx_inv)
    if "siglip_3cam" in xr1_arr and "siglip_3cam" in rldx_arr:
        xr1_to_rldx_baselines["safe_mlp_siglip3cam__running_max"] = _fit_xr1_eval_rldx_safe_mlp(
            xr1_arr["siglip_3cam"].astype(np.float32).reshape(len(X_xr1_inv), -1),
            rldx_arr["siglip_3cam"].astype(np.float32).reshape(len(X_rldx_inv), -1),
        )

    # ------------------------------------------------------------------
    # Save & Print Crisp Summary
    # ------------------------------------------------------------------
    payload = {
        "schema_version": 1,
        "elapsed_sec": round(time.time() - t0, 1),
        "xr1_train_tasks": sorted(xr1_train_set),
        "rldx_tasks": rldx_tasks,
        "rldx_unseen_tasks": unseen_tasks,
        "rldx_counts": {
            "total": len(rldx_eps),
            "successes": n_succ,
            "failures": n_fail,
            "by_task": {
                t: {
                    "successes": sum(1 for e in rldx_eps if e["task"] == t and e["success"]),
                    "failures": sum(1 for e in rldx_eps if e["task"] == t and not e["success"]),
                }
                for t in rldx_tasks
            },
        },
        "perception_cross_vla_grasp": perception_summary,
        "protocol_RA_rldx_5fold_aligned": proto_ra_aligned,
        "protocol_RB_xr1_to_rldx_zeroshot_all": proto_rb_all,
        "protocol_RB_xr1_to_rldx_double_zeroshot_unseen_tasks": proto_rb_unseen_only,
        "rldx_indomain_vla_baselines": rldx_indomain_baselines,
        "xr1_to_rldx_zeroshot_vla_baselines": xr1_to_rldx_baselines,
        "rldx_oracle_task_specs_subset": oracle_rldx_summary,
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged = Path(tmp) / "out"
        staged.mkdir()
        (staged / "cross_vla_rldx1_results.json").write_text(json.dumps(payload, indent=2) + "\n")
        staged.rename(output_dir)

    _print_summary(payload)
    return payload


def _binary_summary(y_true: np.ndarray, pred_bool: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(pred_bool, dtype=bool)
    tp = int(np.sum(p & (y == 1)))
    fp = int(np.sum(p & (y == 0)))
    fn = int(np.sum((~p) & (y == 1)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def _print_summary(res: dict) -> None:
    print("\n=== STEP 2: CROSS-VLA ZERO-SHOT TRANSFER (XR-1 -> RLDX-1) ===")
    c = res["rldx_counts"]
    print(f"RLDX-1 dataset: {c['total']} rollouts ({c['successes']}S/{c['failures']}F) across {len(res['rldx_tasks'])} tasks ({len(res['rldx_unseen_tasks'])} unseen)")
    for t, tc in sorted(c["by_task"].items()):
        tag = "UNSEEN" if t in res["rldx_unseen_tasks"] else "SEEN  "
        print(f"  [{tag}] {t:24s} {tc['successes']:2d}S / {tc['failures']:2d}F")

    print("\n--- 1. Zero-Shot Grasp Transfer (XR-1 Train-10 -> RLDX-1) ---")
    pg = res["perception_cross_vla_grasp"]
    if pg["rldx_zeroshot_all_gt"]:
        print(f"  All GT tasks   : AUROC={pg['rldx_zeroshot_all_gt']['auroc']:.4f} F1={pg['rldx_zeroshot_all_gt']['f1']:.4f}")
    if pg["rldx_zeroshot_unseen_tasks_gt"]:
        print(f"  Unseen GT tasks: AUROC={pg['rldx_zeroshot_unseen_tasks_gt']['auroc']:.4f} F1={pg['rldx_zeroshot_unseen_tasks_gt']['f1']:.4f}")
    if pg["rldx_zeroshot_plus_wrist_gt"]:
        print(f"  +Wrist SigLIP  : AUROC={pg['rldx_zeroshot_plus_wrist_gt']['auroc']:.4f} F1={pg['rldx_zeroshot_plus_wrist_gt']['f1']:.4f}")
    for k, v in pg["rldx_indomain_5fold_upper_bound"].items():
        print(f"  Upper bound ({k}): AUROC={v['auroc']:.4f}")

    def _print_proto(title: str, block: dict):
        if not block:
            return
        print(f"\n--- {title} ---")
        first = next(iter(block.values()))
        g = first["arms"]["global_timer"]
        print(f"  {'global_timer (G)':44s} lead={100*g['macro_lead_frac']:5.2f}% ({g['macro_lead_sec']:4.1f}s) FPR={100*g['realized_fpr']:4.1f}% rec={100*g['failure_recall']:5.1f}%")
        for name, d in block.items():
            f = d["arms"]["full_physical"]
            p = d["paired"]["full_physical_minus_global_timer"]
            print(
                f"  {name:44s} lead={100*f['macro_lead_frac']:5.2f}% ({f['macro_lead_sec']:4.1f}s) "
                f"FPR={100*f['realized_fpr']:4.1f}% rec={100*f['failure_recall']:5.1f}% | "
                f"vsG={100*p['mean_gain_frac']:+6.2f}pp ({p['mean_gain_sec']:+5.1f}s) "
                f"[{100*p['ci95_frac'][0]:+5.1f},{100*p['ci95_frac'][1]:+5.1f}] "
                f"pos={p['positive_tasks']}/{p['total_failure_tasks']}"
            )

    _print_proto("2. Protocol R-A: RLDX-1 5-Fold Channel-Aligned (ZERO RLDX training, Auto LLM-graph)", res["protocol_RA_rldx_5fold_aligned"])
    _print_proto("3A. Protocol R-B: True Zero-Shot XR-1 -> RLDX-1 (ALL tasks, ZERO RLDX cal)", res["protocol_RB_xr1_to_rldx_zeroshot_all"])
    _print_proto("3B. Protocol R-B: Strict Double Zero-Shot (UNSEEN tasks + UNSEEN policy)", res["protocol_RB_xr1_to_rldx_double_zeroshot_unseen_tasks"])

    print(
        f"\n--- 4A. RLDX-1 In-Domain VLA Baselines (5-Fold @ 5% FPR | "
        f"STAC exact={res['rldx_indomain_vla_baselines']['stac_exact_rollouts']}/{res['rldx_indomain_vla_baselines']['total_rollouts']}) ---"
    )
    g0 = res["rldx_indomain_vla_baselines"]["global_timer"]
    print(f"  {'global_timer (G)':44s} lead={100*g0['macro_lead_frac']:5.2f}% ({g0['macro_lead_sec']:4.1f}s) FPR={100*g0['realized_fpr']:4.1f}% rec={100*g0['failure_recall']:5.1f}%")
    for name, m in res["rldx_indomain_vla_baselines"]["methods"].items():
        r = m["standalone"]
        a = m["aligned_with_G"]
        pa = m["aligned_with_G_minus_G"]
        auc_s = f"{m['episode_auroc']:.3f}" if m["episode_auroc"] is not None else "  —  "
        print(
            f"  {name:44s} AUC={auc_s} | raw={100*r['macro_lead_frac']:5.2f}% (FPR={100*r['realized_fpr']:4.1f}% rec={100*r['failure_recall']:4.1f}%) | "
            f"+G_al={100*a['macro_lead_frac']:5.2f}% vsG={100*pa['mean_gain_frac']:+6.2f}pp [{100*pa['ci95_frac'][0]:+5.1f},{100*pa['ci95_frac'][1]:+5.1f}]"
        )

    print("\n--- 4B. Zero-Shot XR-1 -> RLDX-1 Transferred VLA Baselines ---")
    for name, m in res["xr1_to_rldx_zeroshot_vla_baselines"].items():
        r = m["standalone"]
        a = m["aligned_with_G"]
        pa = m["aligned_with_G_minus_G"]
        auc_s = f"{m['episode_auroc']:.3f}" if m["episode_auroc"] is not None else "  —  "
        print(
            f"  {name:44s} AUC={auc_s} | raw={100*r['macro_lead_frac']:5.2f}% (FPR={100*r['realized_fpr']:4.1f}% rec={100*r['failure_recall']:4.1f}%) | "
            f"+G_al={100*a['macro_lead_frac']:5.2f}% vsG={100*pa['mean_gain_frac']:+6.2f}pp [{100*pa['ci95_frac'][0]:+5.1f},{100*pa['ci95_frac'][1]:+5.1f}]"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xr1-features", type=Path, required=True)
    parser.add_argument("--xr1-vlm-zs", type=Path, default=None)
    parser.add_argument("--rldx-features", type=Path, required=True)
    parser.add_argument("--rldx-vlm-llm-zs", type=Path, required=True)
    parser.add_argument("--rldx-vlm-llm-lora", type=Path, default=None)
    parser.add_argument("--rldx-raw-runs", type=Path, nargs="*", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grasp-hidden-dim", type=int, default=128)
    parser.add_argument("--grasp-epochs", type=int, default=100)
    parser.add_argument("--safe-epochs", type=int, default=35)
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args(argv)
    run_cross_vla_rldx1(
        xr1_features_dir=args.xr1_features,
        xr1_vlm_zs_dir=args.xr1_vlm_zs,
        rldx_features_dir=args.rldx_features,
        rldx_vlm_llm_zs_dir=args.rldx_vlm_llm_zs,
        rldx_vlm_llm_lora_dir=args.rldx_vlm_llm_lora,
        rldx_raw_runs=args.rldx_raw_runs,
        output_dir=args.output,
        grasp_hidden_dim=args.grasp_hidden_dim,
        grasp_epochs=args.grasp_epochs,
        safe_epochs=args.safe_epochs,
        num_folds=args.num_folds,
        alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
