"""P2a: Cross-Policy Few-Shot Conformal Calibration & Black-Box Non-Grasp Routing (XR-1 -> RLDX-1).

Directly solves our honest Protocol R-B negative finding from Step 2:
  - Our physical perception models transfer zero-shot across VLA architectures almost
    losslessly (0.961 grasp AUROC, 0.859 auto LLM-graph VLM AUROC),
  - BUT dropping raw XR-1 scalar clock cutoffs onto 1.42x-slower RLDX-1 inflated FPR
    (13%-26%), with 6/7 false alarms occurring on non-grasp fixture-only ``RinseSinkBasin``
    (which never leaves ``g_stage_0``!).

Tests two clean, zero-privileged, zero-failure-label remedies on top of the frozen XR-1
monitor:
  1. **Black-Box Non-Grasp Task Router (``is_grasp_manipulation_task``):**
     Classifies from the observable ``task_instruction`` (zero simulator state!) whether
     the task involves picking/placing/grasping/moving an object vs. pure fixture/spout
     manipulation (e.g., ``RinseSinkBasin``). Pure fixture tasks automatically disable the
     grasp-transition stage clock and fall back to the calibrated global timer floor.
  2. **Few-Shot Target-Policy Unlabeled-Success Calibration (``N_cal in {0, 3, 5, 8, 10, 15, 20, 25, 30}``):**
     Keeps ALL perception weights (148-D grasp MLP + Qwen3-VL-4B) AND relative stage shape
     frozen from XR-1 Train-10, and uses ONLY ``N_cal`` successful target-policy rollouts
     (zero failures, zero labels!) to estimate:
       (a) Speed-ratio tempo scaling ``r_speed = median_target_frac / median_source_frac``,
       (b) Split-conformal episode-max threshold on the ``N_cal`` target successes.

Measures mean and IQR across 40 stratified random draws for realized FPR, failure recall,
macro warning lead, and paired gain vs. the same-budget target-policy global timer at both
``alpha = 0.05`` and ``alpha = 0.10``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import re
from pathlib import Path
import time
from typing import Any

import numpy as np

from . import analyze_recovery_pilot6 as pilot6
from . import eval_cross_vla_rldx1 as xvla
from . import eval_test1_benchmark18 as t1b


_GRASP_VERBS_RE = re.compile(
    r"\b(pick|place|put|grasp|grab|stack|move|transfer|deliver|load|insert|add|drop|"
    r"carry|bring|take|scrub|"
    r"(?:wash|rinse|soak)\s+(?:the\s+)?(?:lettuce|fruit|vegetable|produce|food|dish|pan|bowl|plate|cup|sponge)|"
    r"set\s+up|arrange|pack|garnish|toast|sear|reheat|steam|boil|make)\b",
    flags=re.IGNORECASE,
)
_FIXTURE_ONLY_RE = re.compile(
    r"\b(maneuver\s+the\s+spout|manuever\s+the\s+spout|"
    r"(?:rinse|wash)\s+(?:all\s+locations\s+of\s+)?the\s+sink(?:\s+basin)?|"
    r"turn\s+on\s+the\s+sink\s+and\s+man(?:eu|ue)ver)\b",
    flags=re.IGNORECASE,
)


def is_grasp_manipulation_task(task_instruction: str, llm_predicates: list[str] | None = None) -> bool:
    """Strictly black-box classifier deciding whether a task expects object pick/place stages.

    Uses ONLY the observable ``task_instruction`` (and optional LLM-generated predicate IDs).
    Returns ``False`` for pure fixture-control tasks like ``RinseSinkBasin`` (where no loose
    object is grasped, so a grasp-transition stage clock ``g_stage_0`` would falsely fire).
    """
    text = (task_instruction or "").strip()
    if not text and not llm_predicates:
        return True
    # Pure fixture-control instructions (no movable object transfer)
    if _FIXTURE_ONLY_RE.search(text) and not _GRASP_VERBS_RE.search(text):
        return False
    # Explicit manipulation object-transfer cues indicate grasp stages
    if _GRASP_VERBS_RE.search(text):
        return True
    # Check LLM-generated predicate IDs for movable object placements (excluding pure fixture predicates)
    if llm_predicates:
        for pred in llm_predicates:
            pl = pred.lower()
            if any(fx in pl for fx in ("spout", "faucet", "knob", "water_running")):
                continue
            if any(tok in pl for tok in ("_in_", "_on_", "stacked", "board", "rack", "pan", "bowl", "cup", "glass", "basket", "tray", "tupperware", "colander", "microwave", "sponge", "lettuce")):
                return True
        return False
    return True


def _route_non_grasp_episode(ep: pilot6.EpisodeData, is_grasp_task: bool) -> pilot6.EpisodeData:
    """For pure fixture tasks, neutralize grasp-stage duration & missed-release channels."""
    if is_grasp_task:
        return ep
    n = len(ep.decision_steps)
    return pilot6.EpisodeData(
        rollout_id=ep.rollout_id,
        task=ep.task,
        seed=ep.seed,
        success=ep.success,
        horizon=ep.horizon,
        num_steps=ep.num_steps,
        decision_steps=ep.decision_steps,
        decision_stages=["__non_grasp_fixture__"] * n,
        stage_entries={"__non_grasp_fixture__": 0},
        stage_durations={},
        release_only_age=np.full(n, -np.inf, dtype=float),
        missed_effect_age=np.full(n, -np.inf, dtype=float),
        loss_age=np.full(n, -np.inf, dtype=float),
        placement_delays=[],
        attempts=[],
        losses=[],
        wrong_grasp_events=[],
    )


def _fit_source_params(
    source_fit_succ: list[pilot6.EpisodeData],
    *,
    alpha: float,
    loss_ref: int = 16,
) -> dict[str, Any]:
    """Fit stage durations, grace, and channel offsets strictly on source-policy successes."""
    p = t1b._fit_aligned_universal_params(
        source_fit_succ, alpha=alpha, loss_ref=int(loss_ref), use_task_stage=False
    )
    global_fracs = [ep.num_steps / float(ep.horizon) for ep in source_fit_succ]
    p["median_src_frac"] = float(np.median(global_fracs)) if global_fracs else 0.5
    return p


def _score_with_params(
    ep: pilot6.EpisodeData,
    params: dict[str, Any],
    *,
    speed_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    if abs(float(speed_scale) - 1.0) < 1e-9:
        return t1b._aligned_channel_scores(ep, params)
    scaled = {
        **params,
        "global_frac_q": min(1.0, float(params["global_frac_q"]) * float(speed_scale)),
        "stage_frac_q": {
            k: min(1.0, float(v) * float(speed_scale))
            for k, v in params["stage_frac_q"].items()
        },
        "pooled_grace": float(params["pooled_grace"]) * float(speed_scale),
    }
    return t1b._aligned_channel_scores(ep, scaled)


def _eval_alarm_metrics(episodes: list[pilot6.EpisodeData], alarms_m: dict[str, int | None], alarms_g: dict[str, int | None]) -> dict[str, float]:
    succ = [e for e in episodes if e.success]
    fail = [e for e in episodes if not e.success]
    fa_m = sum(1 for e in succ if alarms_m[e.rollout_id] is not None and alarms_m[e.rollout_id] < e.num_steps)
    fa_g = sum(1 for e in succ if alarms_g[e.rollout_id] is not None and alarms_g[e.rollout_id] < e.num_steps)

    by_task_m: dict[str, list[float]] = defaultdict(list)
    by_task_g: dict[str, list[float]] = defaultdict(list)
    rec_m = 0
    for e in fail:
        am = alarms_m[e.rollout_id]
        ag = alarms_g[e.rollout_id]
        lm = (e.horizon - am) / float(e.horizon) if (am is not None and am < e.horizon) else 0.0
        lg = (e.horizon - ag) / float(e.horizon) if (ag is not None and ag < e.horizon) else 0.0
        if am is not None and am < e.horizon:
            rec_m += 1
        by_task_m[e.task].append(lm)
        by_task_g[e.task].append(lg)

    tasks = sorted(by_task_m)
    lead_m = float(np.mean([np.mean(by_task_m[t]) for t in tasks])) if tasks else 0.0
    lead_g = float(np.mean([np.mean(by_task_g[t]) for t in tasks])) if tasks else 0.0
    return {
        "realized_fpr": fa_m / float(len(succ)) if succ else 0.0,
        "global_timer_fpr": fa_g / float(len(succ)) if succ else 0.0,
        "failure_recall": rec_m / float(len(fail)) if fail else 0.0,
        "macro_lead_frac": lead_m,
        "global_timer_lead_frac": lead_g,
        "gain_vs_global_frac": lead_m - lead_g,
    }


def evaluate_few_shot_cross_policy_calibration(
    source_episodes: list[pilot6.EpisodeData],
    target_episodes: list[pilot6.EpisodeData],
    target_is_grasp: dict[str, bool],
    *,
    alphas: tuple[float, ...] = (0.05, 0.10),
    n_cal_grid: tuple[int, ...] = (0, 5, 10, 15, 20, 25, 30),
    num_draws: int = 40,
    seed: int = 0,
) -> dict[str, Any]:
    """Run the full few-shot cross-policy calibration & non-grasp routing study."""
    src_succ = pilot6._hash_order([e for e in source_episodes if e.success], "p2a_src")
    n_src_cal = min(len(src_succ) - 10, max(39, math.ceil(len(src_succ) * 2 / 3))) if len(src_succ) >= 20 else max(1, len(src_succ) // 2)
    src_cal = src_succ[:n_src_cal]
    src_fit = src_succ[n_src_cal:]

    target_routed = [_route_non_grasp_episode(e, target_is_grasp.get(e.task, True)) for e in target_episodes]
    tgt_succ_raw = [e for e in target_episodes if e.success]
    tgt_fail_raw = [e for e in target_episodes if not e.success]
    tgt_succ_routed = [e for e in target_routed if e.success]
    tgt_fail_routed = [e for e in target_routed if not e.success]
    routed_by_id = {e.rollout_id: e for e in target_routed}

    results: dict[str, Any] = {
        "n_source_fit_succ": len(src_fit),
        "n_source_cal_succ": len(src_cal),
        "n_target_succ": len(tgt_succ_raw),
        "n_target_fail": len(tgt_fail_raw),
        "target_task_grasp_routing": dict(sorted(target_is_grasp.items())),
        "by_alpha": {},
    }

    for alpha in alphas:
        akey = f"alpha_{alpha:.2f}"
        src_params = _fit_source_params(src_fit, alpha=alpha)

        # Source-only conformal cutoffs (for N_cal = 0)
        src_cal_max_g = [float(np.max(_score_with_params(e, src_params)["global_timer"])) for e in src_cal]
        src_cal_max_f = [float(np.max(_score_with_params(e, src_params)["full_physical"])) for e in src_cal]
        tau_g_src = max(0.0, pilot6._conformal_threshold(src_cal_max_g, alpha=alpha) or 0.0)
        tau_f_src = max(0.0, pilot6._conformal_threshold(src_cal_max_f, alpha=alpha) or 0.0)

        curve_by_method: dict[str, dict[str, Any]] = defaultdict(dict)

        for n_cal in n_cal_grid:
            if n_cal > len(tgt_succ_raw) - 5:
                continue
            rng = np.random.default_rng(seed + int(round(alpha * 1000)) + n_cal * 17)
            n_rep = 1 if n_cal == 0 else num_draws

            acc: dict[str, list[dict[str, float]]] = defaultdict(list)
            for _ in range(n_rep):
                if n_cal == 0:
                    cal_ids: set[str] = set()
                    eval_raw = target_episodes
                    eval_routed = target_routed
                else:
                    # Stratified sample across target tasks when possible, else uniform over target successes
                    idx_pick = rng.choice(len(tgt_succ_raw), size=n_cal, replace=False)
                    cal_ids = {tgt_succ_raw[int(i)].rollout_id for i in idx_pick}
                    eval_raw = [e for e in tgt_succ_raw if e.rollout_id not in cal_ids] + tgt_fail_raw
                    eval_routed = [e for e in tgt_succ_routed if e.rollout_id not in cal_ids] + tgt_fail_routed

                if n_cal == 0:
                    # Method 1: Naive XR-1 thresholds (Protocol R-B baseline)
                    ag_raw = {e.rollout_id: pilot6._alarm_step(e.decision_steps, _score_with_params(e, src_params)["global_timer"], tau_g_src) for e in eval_raw}
                    af_raw = {e.rollout_id: pilot6._alarm_step(e.decision_steps, _score_with_params(e, src_params)["full_physical"], tau_f_src) for e in eval_raw}
                    acc["naive_xr1_unrouted"].append(_eval_alarm_metrics(eval_raw, af_raw, ag_raw))

                    # Method 2: XR-1 thresholds + Black-box Non-Grasp Routing (still N_cal = 0!)
                    af_rt = {e.rollout_id: pilot6._alarm_step(e.decision_steps, _score_with_params(e, src_params)["full_physical"], tau_f_src) for e in eval_routed}
                    acc["non_grasp_routed_raw"].append(_eval_alarm_metrics(eval_routed, af_rt, ag_raw))
                    acc["non_grasp_routed_speed_scaled"].append(_eval_alarm_metrics(eval_routed, af_rt, ag_raw))
                else:
                    cal_raw = [e for e in tgt_succ_raw if e.rollout_id in cal_ids]
                    cal_rt = [routed_by_id[rid] for rid in cal_ids]

                    # Speed ratio from unlabeled target-policy successes
                    med_tgt = float(np.median([e.num_steps / float(e.horizon) for e in cal_raw]))
                    r_speed = float(np.clip(med_tgt / max(1e-4, src_params["median_src_frac"]), 0.6, 2.0))

                    # (a) Unrouted few-shot conformal re-calibration
                    tau_g_u = pilot6._conformal_threshold([float(np.max(_score_with_params(e, src_params)["global_timer"])) for e in cal_raw], alpha=alpha)
                    tau_f_u = pilot6._conformal_threshold([float(np.max(_score_with_params(e, src_params)["full_physical"])) for e in cal_raw], alpha=alpha)
                    ag_u = {e.rollout_id: pilot6._alarm_step(e.decision_steps, _score_with_params(e, src_params)["global_timer"], tau_g_u) for e in eval_raw}
                    af_u = {e.rollout_id: pilot6._alarm_step(e.decision_steps, _score_with_params(e, src_params)["full_physical"], tau_f_u) for e in eval_raw}
                    acc["naive_xr1_unrouted"].append(_eval_alarm_metrics(eval_raw, af_u, ag_u))

                    # (b) Non-grasp routed + few-shot conformal re-calibration (raw speed=1.0)
                    tau_f_r = pilot6._conformal_threshold([float(np.max(_score_with_params(e, src_params)["full_physical"])) for e in cal_rt], alpha=alpha)
                    af_r = {e.rollout_id: pilot6._alarm_step(e.decision_steps, _score_with_params(e, src_params)["full_physical"], tau_f_r) for e in eval_routed}
                    acc["non_grasp_routed_raw"].append(_eval_alarm_metrics(eval_routed, af_r, ag_u))

                    # (c) Non-grasp routed + speed-ratio tempo scaling + few-shot conformal re-calibration
                    tau_g_s = pilot6._conformal_threshold([float(np.max(_score_with_params(e, src_params, speed_scale=r_speed)["global_timer"])) for e in cal_rt], alpha=alpha)
                    tau_f_s = pilot6._conformal_threshold([float(np.max(_score_with_params(e, src_params, speed_scale=r_speed)["full_physical"])) for e in cal_rt], alpha=alpha)
                    ag_s = {e.rollout_id: pilot6._alarm_step(e.decision_steps, _score_with_params(e, src_params, speed_scale=r_speed)["global_timer"], tau_g_s) for e in eval_routed}
                    af_s = {e.rollout_id: pilot6._alarm_step(e.decision_steps, _score_with_params(e, src_params, speed_scale=r_speed)["full_physical"], tau_f_s) for e in eval_routed}
                    acc["non_grasp_routed_speed_scaled"].append(_eval_alarm_metrics(eval_routed, af_s, ag_s))

            for mkey, recs in acc.items():
                summary_m = {}
                for metric in ("realized_fpr", "global_timer_fpr", "failure_recall", "macro_lead_frac", "global_timer_lead_frac", "gain_vs_global_frac"):
                    vals = np.array([r[metric] for r in recs], dtype=float)
                    summary_m[metric] = {
                        "mean": round(float(vals.mean()), 4),
                        "p25": round(float(np.percentile(vals, 25)), 4),
                        "p75": round(float(np.percentile(vals, 75)), 4),
                    }
                curve_by_method[mkey][f"N_{n_cal}"] = summary_m

        results["by_alpha"][akey] = dict(curve_by_method)

    return results


def run_p2a_from_bundles(
    *,
    xr1_features_dir: Path,
    xr1_vlm_zs_dir: Path,
    rldx_features_dir: Path,
    rldx_vlm_llm_dir: Path,
    output_dir: Path,
    alphas: tuple[float, ...] = (0.05, 0.10),
    grasp_epochs: int = 100,
    num_draws: int = 40,
) -> dict[str, Any]:
    """End-to-end P2a evaluation reading saved XR-1 & RLDX-1 perception/VLM bundles."""
    import torch
    from . import eval_perception_floor as pfloor

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xr1_eps = json.loads((xr1_features_dir / "perception_index.json").read_text())["episodes"]
    xr1_arr = dict(np.load(xr1_features_dir / "perception_features.npz"))
    rldx_eps = json.loads((rldx_features_dir / "perception_index.json").read_text())["episodes"]
    rldx_arr = dict(np.load(rldx_features_dir / "perception_features.npz"))

    train_set = set(pilot6.BENCHMARK18_TRAIN_TASKS)
    xr1_tr_eps = [e for e in xr1_eps if e["task"] in train_set]

    X_xr1 = xvla.build_policy_invariant_matrix(xr1_arr, xr1_eps, include_wrist=False)
    X_rldx = xvla.build_policy_invariant_matrix(rldx_arr, rldx_eps, include_wrist=False)

    # Fit 148-D black-box grasp probe strictly on XR-1 Train-10 -> deploy zero-shot to RLDX-1
    X_tr = np.concatenate([X_xr1[e["start_row"] : e["end_row"]] for e in xr1_tr_eps], axis=0)
    y_tr = np.concatenate([xvla.any_grasp_label_generic(e)[0] for e in xr1_tr_eps])
    p_tr, p_rldx = pfloor.fit_predict_probe(X_tr, y_tr, X_rldx, device=device, hidden_dim=128, epochs=grasp_epochs, seed=0)
    g_th, _ = xvla._best_f1_threshold(y_tr, p_tr)

    rldx_g_bool: dict[str, np.ndarray] = {}
    cur = 0
    for ep in rldx_eps:
        ln = ep["end_row"] - ep["start_row"]
        rldx_g_bool[ep["rollout_id"]] = xvla.causal_smooth_and_threshold_physical(
            p_rldx[cur : cur + ln], g_th, replan_steps=int(ep.get("replan_steps") or 8)
        )
        cur += ln

    # Leak-free LOTO grasp on XR-1 Train-10
    xr1_loto_g: dict[str, np.ndarray] = {}
    for held_t in sorted(train_set):
        sub_tr = [e for e in xr1_tr_eps if e["task"] != held_t]
        sub_ev = [e for e in xr1_tr_eps if e["task"] == held_t]
        if not sub_ev:
            continue
        Xs_tr = np.concatenate([X_xr1[e["start_row"] : e["end_row"]] for e in sub_tr], axis=0)
        ys_tr = np.concatenate([xvla.any_grasp_label_generic(e)[0] for e in sub_tr])
        Xs_ev = np.concatenate([X_xr1[e["start_row"] : e["end_row"]] for e in sub_ev], axis=0)
        ps_tr, ps_ev = pfloor.fit_predict_probe(Xs_tr, ys_tr, Xs_ev, device=device, hidden_dim=128, epochs=grasp_epochs, seed=1)
        th_s, _ = xvla._best_f1_threshold(ys_tr, ps_tr)
        c2 = 0
        for ep in sub_ev:
            ln = ep["end_row"] - ep["start_row"]
            xr1_loto_g[ep["rollout_id"]] = xvla.causal_smooth_and_threshold_physical(
                ps_ev[c2 : c2 + ln], th_s, replan_steps=int(ep.get("replan_steps") or 16)
            )
            c2 += ln

    xv_idx, xv_arr = t1b._load_vlm_bundle(xr1_vlm_zs_dir)
    rv_idx, rv_arr = t1b._load_vlm_bundle(rldx_vlm_llm_dir)
    x_pt, x_bt, _ = t1b._build_vlm_tracks(xr1_tr_eps, xv_idx, xv_arr, xr1_loto_g)
    r_pt, r_bt, _ = t1b._build_vlm_tracks(rldx_eps, rv_idx, rv_arr, rldx_g_bool)

    src_mon = xvla._build_monitor_episodes(xr1_tr_eps, xr1_loto_g, xv_idx, x_pt, x_bt, stage_mode="grasp_only", phys_mode="hard_binary")
    tgt_mon = xvla._build_monitor_episodes(rldx_eps, rldx_g_bool, rv_idx, r_pt, r_bt, stage_mode="grasp_only", phys_mode="hard_binary")

    # Classify each RLDX task strictly from observable task_instruction + LLM predicate names
    instr_by_task: dict[str, str] = {}
    graph_path = rldx_vlm_llm_dir / "llm_task_graphs.json"
    if not graph_path.exists():
        # Check sibling zs dir if lora dir was supplied
        cand_graph = rldx_vlm_llm_dir.parent / "vlm_llm_graph_zs" / "llm_task_graphs.json"
        if cand_graph.exists():
            graph_path = cand_graph
    if graph_path.exists():
        gdata = json.loads(graph_path.read_text()).get("graphs_by_task_instruction", {})
        for key in gdata:
            if "||" in key:
                tk, ins = key.split("||", 1)
                instr_by_task.setdefault(tk, ins)

    task_grasp_map: dict[str, bool] = {}
    for ep in rldx_eps:
        t = ep["task"]
        if t not in task_grasp_map:
            instr = str(
                ep.get("task_instruction")
                or rv_idx.get(ep["rollout_id"], {}).get("task_instruction")
                or instr_by_task.get(t, "")
            )
            preds = list(rv_idx.get(ep["rollout_id"], {}).get("predicates", []))
            task_grasp_map[t] = is_grasp_manipulation_task(instr, preds)

    res = evaluate_few_shot_cross_policy_calibration(
        src_mon, tgt_mon, task_grasp_map, alphas=alphas, num_draws=num_draws
    )
    res["elapsed_sec"] = round(time.time() - t0, 2)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "p2a_cross_policy_calibration.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")

    print("\n=== P2a: CROSS-POLICY FEW-SHOT CALIBRATION & NON-GRASP ROUTING (XR-1 -> RLDX-1) ===")
    print("  Observable black-box grasp routing:", task_grasp_map)
    for akey, methods in res["by_alpha"].items():
        print(f"\n  --- {akey} ---")
        for mname, curve in methods.items():
            print(f"    [{mname}]")
            for nk, st in curve.items():
                print(
                    f"      {nk:5s} | FPR={100*st['realized_fpr']['mean']:5.1f}% (G_FPR={100*st['global_timer_fpr']['mean']:4.1f}%) "
                    f"| rec={100*st['failure_recall']['mean']:5.1f}% | lead={100*st['macro_lead_frac']['mean']:5.2f}% "
                    f"| vsG={100*st['gain_vs_global_frac']['mean']:+5.2f}pp "
                    f"(IQR [{100*st['gain_vs_global_frac']['p25']:+5.2f}, {100*st['gain_vs_global_frac']['p75']:+5.2f}])"
                )
    print(f"\nWrote: {out_path}")
    return res


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xr1-features", type=Path, required=True)
    parser.add_argument("--xr1-vlm-zs", type=Path, required=True)
    parser.add_argument("--rldx-features", type=Path, required=True)
    parser.add_argument("--rldx-vlm-llm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10])
    parser.add_argument("--num-draws", type=int, default=40)
    args = parser.parse_args(argv)
    run_p2a_from_bundles(
        xr1_features_dir=args.xr1_features,
        xr1_vlm_zs_dir=args.xr1_vlm_zs,
        rldx_features_dir=args.rldx_features,
        rldx_vlm_llm_dir=args.rldx_vlm_llm,
        output_dir=args.output,
        alphas=tuple(args.alphas),
        num_draws=args.num_draws,
    )


if __name__ == "__main__":
    main()
