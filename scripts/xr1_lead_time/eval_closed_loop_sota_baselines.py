"""Exact Closed-Loop Renewal & Finite-Budget DP Evaluation for Stage-1 SOTA Baselines.

Extends ``eval_closed_loop_recovery_budget.py`` (Fig 5 / Table 5) with the exact same
Stage-1 published 2025-2026 VLA failure baselines (Hide-and-Seek + Zero control,
ActProbe, FIPER-RND, PCA-KMeans) and Direct VLM-as-Failure-Judge (cached Qwen3-VL-4B
scores) so Fig 1, Fig 3, Fig 5, and Fig 7 share a unified baseline suite.

Uses 100% identical 5-fold splits, split-conformal thresholds, renewal throughput,
exact DP finite-budget success probabilities (1.5H, 2.0H, 3.0H, 5.0H), and
task-clustered paired bootstrap 95% CIs as ``eval_closed_loop_recovery_budget.py``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from . import eval_closed_loop_recovery_budget as clb
from . import eval_cross_vla_rldx1 as xvla
from . import eval_sota_vla_baselines_exact360 as sota
from . import eval_vla_failure_baselines_benchmark18 as vbase
from . import eval_vlm_direct_judge as vdj


def _eval_cohort_closed_loop(
    bundle_dir: Path,
    *,
    run_roots: list[Path] | None,
    judge_dir: Path | None,
    cohort: str,
    alphas: tuple[float, ...],
    reset_overheads: tuple[int, ...],
    num_folds: int = 5,
    epochs: int = 80,
) -> dict[str, Any]:
    import torch

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    b_index = json.loads((bundle_dir / "perception_index.json").read_text())
    b_arrays = dict(np.load(bundle_dir / "perception_features.npz"))
    episodes = b_index["episodes"]

    X_vla = b_arrays["dit_last"].astype(np.float32)
    X_prop = xvla.build_policy_invariant_matrix(b_arrays, episodes, include_wrist=False)
    default_replan = 16 if cohort == "xr1" else 8
    raw_chunks = sota.load_raw_action_chunks(run_roots, episodes, default_replan_steps=default_replan)

    judge_trajs: dict[str, dict[str, np.ndarray]] = {}
    if judge_dir is not None and (judge_dir / "vlm_direct_judge_scores.npz").exists():
        j_arr = dict(np.load(judge_dir / "vlm_direct_judge_scores.npz"))
        judge_trajs = vdj._build_judge_trajectories(
            episodes, j_arr, aggregations=("running_max", "running_mean")
        )

    print(
        f"[Closed-Loop SOTA {cohort.upper()} | {device}] eps={len(episodes)} "
        f"chunks={len(raw_chunks)} judge_methods={len(judge_trajs)} alphas={alphas}",
        flush=True,
    )

    # Selected canonical operating methods matching Fig 1 / Fig 3 / Table 7
    sota_select = (
        ("hide_and_seek_vla__running_max", "hide_and_seek_vla"),
        ("hide_and_seek_proprio__running_max", "hide_and_seek_proprio"),
        ("hide_and_seek_zero_ctrl__running_mean", "hide_and_seek_zero"),
        ("actprobe_actions__running_max", "actprobe_actions"),
        ("fiper_rnd_vla__running_max", "fiper_rnd_vla"),
        ("pca_kmeans_vla__running_max", "pca_kmeans_vla"),
    )
    judge_select = (
        ("direct_judge_ensemble_mean__running_max", "direct_vlm_judge_ens"),
        ("direct_failure_judge__running_mean", "direct_vlm_judge_fail"),
    )

    folds = vbase._stratified_folds(episodes, num_folds=num_folds)
    alarms_by_alpha: dict[float, dict[str, dict[str, int | None]]] = {
        a: defaultdict(dict) for a in alphas
    }

    for f_idx, held in enumerate(folds):
        held_ids = {e["rollout_id"] for e in held}
        tr_all = [e for e in episodes if e["rollout_id"] not in held_ids]
        tr_succ = vbase._hash_order_dicts([e for e in tr_all if e["success"]], f"p1_cal/{f_idx}")
        tr_fail = [e for e in tr_all if not e["success"]]
        n_s = len(tr_succ)
        n_cal = min(n_s - 5, max(19, math.ceil(n_s * 2 / 3))) if n_s >= 25 else max(1, n_s // 2)
        cal_succ = tr_succ[:n_cal]
        fit_succ = tr_succ[n_cal:]
        fit_eps = fit_succ + tr_fail

        b_scores = sota._fit_score_sota_for_split(
            X_vla, X_prop, raw_chunks, fit_eps, cal_succ, held,
            default_replan=default_replan, epochs=epochs, seed=f_idx, device=device,
        )

        for a in alphas:
            g_saved = False
            for src_key, dst_stem in sota_select:
                if src_key not in b_scores:
                    continue
                s_fs, s_cs, s_ev = b_scores[src_key]
                ag, ast, aal, _ = vbase.calibrate_and_evaluate_score_trajectories(
                    fit_succ, cal_succ, held, s_fs, s_cs, s_ev, alpha=a
                )
                if not g_saved:
                    alarms_by_alpha[a]["global_timer"].update(ag)
                    g_saved = True
                alarms_by_alpha[a][f"{dst_stem}__raw"].update(ast)
                alarms_by_alpha[a][f"{dst_stem}__aligned"].update(aal)

            for src_key, dst_stem in judge_select:
                if src_key not in judge_trajs:
                    continue
                tmap = judge_trajs[src_key]
                ag, ast, aal, _ = vbase.calibrate_and_evaluate_score_trajectories(
                    fit_succ,
                    cal_succ,
                    held,
                    {e["rollout_id"]: tmap[e["rollout_id"]] for e in fit_succ},
                    {e["rollout_id"]: tmap[e["rollout_id"]] for e in cal_succ},
                    {e["rollout_id"]: tmap[e["rollout_id"]] for e in held},
                    alpha=a,
                )
                alarms_by_alpha[a][f"{dst_stem}__raw"].update(ast)
                alarms_by_alpha[a][f"{dst_stem}__aligned"].update(aal)

        print(f"  [{cohort.upper()}] fold {f_idx + 1}/{num_folds} done ({time.time() - t0:.1f}s)", flush=True)

    empty_alarms = {e["rollout_id"]: None for e in episodes}
    out_by_reset: dict[str, Any] = {}
    for R in reset_overheads:
        rkey = f"reset_{R}steps"
        nm = clb.evaluate_closed_loop_controller(episodes, empty_alarms, reset_overhead=R)
        by_alpha_out: dict[str, Any] = {}
        for a in alphas:
            akey = f"alpha_{a:.2f}"
            amap = alarms_by_alpha[a]
            g_alarms = amap["global_timer"]
            ctrls: dict[str, Any] = {}
            vs_nm: dict[str, Any] = {}
            vs_g: dict[str, Any] = {}
            for cname, calarms in sorted(amap.items()):
                ctrls[cname] = clb.evaluate_closed_loop_controller(
                    episodes, calarms, reset_overhead=R
                )
                vs_nm[cname] = clb.paired_closed_loop_bootstrap(
                    episodes, calarms, empty_alarms, budget_mult=2.0, reset_overhead=R, n_boot=400, seed=0
                )
                if cname != "global_timer":
                    vs_g[cname] = clb.paired_closed_loop_bootstrap(
                        episodes, calarms, g_alarms, budget_mult=2.0, reset_overhead=R, n_boot=400, seed=1
                    )
            by_alpha_out[akey] = {
                "controllers": ctrls,
                "paired_vs_no_monitor": vs_nm,
                "paired_vs_global_timer": vs_g,
            }
        out_by_reset[rkey] = {"no_monitor": nm, "by_alpha": by_alpha_out}
    return out_by_reset


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xr1-bundle", type=Path, required=True)
    parser.add_argument("--xr1-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--xr1-judge-dir", type=Path, default=None)
    parser.add_argument("--rldx-bundle", type=Path, default=None)
    parser.add_argument("--rldx-runs", type=Path, nargs="+", default=None)
    parser.add_argument("--rldx-judge-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args(argv)

    t0 = time.time()
    payload: dict[str, Any] = {
        "schema_version": 1,
        "xr1_all18": _eval_cohort_closed_loop(
            args.xr1_bundle,
            run_roots=args.xr1_runs,
            judge_dir=args.xr1_judge_dir,
            cohort="xr1",
            alphas=(0.05, 0.10, 0.15, 0.20),
            reset_overheads=(0, 60),
            epochs=args.epochs,
        ),
    }
    if args.rldx_bundle is not None:
        payload["rldx1_6tasks"] = _eval_cohort_closed_loop(
            args.rldx_bundle,
            run_roots=args.rldx_runs,
            judge_dir=args.rldx_judge_dir,
            cohort="rldx1",
            alphas=(0.05, 0.10),
            reset_overheads=(0,),
            epochs=args.epochs,
        )
    payload["elapsed_sec"] = round(time.time() - t0, 2)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")

    # Compact console summary
    for ck in ("xr1_all18", "rldx1_6tasks"):
        if ck not in payload:
            continue
        r0 = payload[ck]["reset_0steps"]
        nm = r0["no_monitor"]
        print(f"\n=== CLOSED-LOOP SOTA SUMMARY ({ck}, R=0, alpha=0.10) | Unmon={nm['macro_throughput_per_hour']:.2f}/hr 2H={100*nm['macro_budget_sr']['2.0H']:.1f}% ===")
        ab = r0["by_alpha"]["alpha_0.10"]
        for cname, c in ab["controllers"].items():
            pn = ab["paired_vs_no_monitor"][cname]
            print(
                f"  {cname:34s} | FPR={100*c['realized_fpr']:4.1f}% rec={100*c['failure_abort_recall']:5.1f}% "
                f"| TP={c['macro_throughput_per_hour']:5.2f}/hr ({100*pn['macro_throughput_rel_gain']:+5.1f}%) "
                f"| 2.0H={100*c['macro_budget_sr']['2.0H']:5.1f}%"
            )
    print(f"\nDone in {payload['elapsed_sec']}s -> {args.output}")


if __name__ == "__main__":
    main()
