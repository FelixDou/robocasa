"""P0b: Exact Published 2025-2026 VLA Baselines on the EXACT 360 XR-1 & 120 RLDX-1 Cohorts.

Reuses the repository's official implementations in ``robocasa.recovery.safe.baselines.detectors``:
  - ``HideAndSeekDetector`` (Park et al. 2026): LSTM with inter-trajectory peak-margin +
    intra-trajectory onset losses on white-box VLA latents (``dit_last`` / ``rldx_msat``)
    AND on black-box ``proprio_inv``.
  - ``HideAndSeekZeroDetector``: elapsed-time-only LSTM control.
  - ``HideAndSeekFirstDetector``: initial-frame-repeated LSTM control.
  - ``ActProbeDetector`` (Huang et al. 2026): LSTM on action-chunk magnitude (+ overlapping
    temporal consistency error on RLDX-1 where ``pred_horizon=16 > replan=8``) + task ID.
  - ``RNDDetector`` (FIPER / FAIL-Detect): success-only Random Network Distillation OOD on
    white-box VLA latents AND black-box ``proprio_inv``.
  - ``PCAKMeansDetector`` (SAFE / VLA-FAIL): success-only PCA-KMeans clustering OOD.

Evaluated under 100% identical folds, split-conformal thresholds, standalone (``raw``) and
channel-aligned global floor (``+G_al``), and task-clustered paired bootstrap 95% CIs as
``eval_vla_failure_baselines_benchmark18.py``:
  - XR-1 Protocol 1 (All-18, 360 rollouts, 5-fold @ 5% FPR)
  - XR-1 Protocol 2A (10-Train -> 8-Held-Out, held-out 5-fold cal @ 5% FPR)
  - XR-1 Protocol 2B (True Zero-Shot 10-Train -> 8-Held-Out, ZERO held-out data @ 5% FPR)
  - RLDX-1 (120 rollouts, 5-fold @ 5% AND @ 10% nominal FPR)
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

from robocasa.recovery.safe.baselines.detectors import (
    ActProbeDetector,
    HideAndSeekDetector,
    HideAndSeekFirstDetector,
    HideAndSeekZeroDetector,
    PCAKMeansDetector,
    RNDDetector,
)
from . import analyze_recovery_pilot6 as pilot6
from . import eval_cross_vla_rldx1 as xvla
from . import eval_vla_failure_baselines_benchmark18 as vbase


def load_raw_action_chunks(
    run_roots: list[Path] | None,
    episodes: list[dict],
    default_replan_steps: int = 16,
) -> dict[str, tuple[np.ndarray, int]]:
    """Load exact recorded ``policy_action_chunks`` ``(D, H, A)`` + ``replan_steps`` per rollout."""
    if not run_roots:
        return {}
    manifests = []
    for r in run_roots:
        if (r / "manifest.jsonl").exists():
            manifests.append(r / "manifest.jsonl")
        else:
            manifests.extend(sorted(r.glob("shard*/manifest.jsonl")))
    path_by_rid: dict[str, Path] = {}
    for mp in manifests:
        base = mp.parent
        for line in mp.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tp = row.get("safe_feature_path") or row.get("tensor_path")
            if tp:
                path_by_rid[row["rollout_id"]] = base / tp

    out: dict[str, tuple[np.ndarray, int]] = {}
    for ep in episodes:
        rid = ep["rollout_id"]
        fp = path_by_rid.get(rid)
        if fp is None or not fp.is_file():
            continue
        with np.load(fp, allow_pickle=False) as payload:
            if "policy_action_chunks" not in payload.files:
                continue
            chunks = np.asarray(payload["policy_action_chunks"], dtype=np.float64)
        n_dec = int(ep["end_row"]) - int(ep["start_row"])
        replan = int(ep.get("replan_steps") or default_replan_steps)
        if chunks.ndim == 3 and len(chunks) == n_dec and np.all(np.isfinite(chunks)):
            out[rid] = (chunks, replan)
    return out


def _make_detector_rollout_dicts(
    episodes: list[dict],
    X_feat: np.ndarray,
    raw_chunks: dict[str, tuple[np.ndarray, int]],
    default_replan: int,
) -> list[dict[str, Any]]:
    rows = []
    for ep in episodes:
        rid = ep["rollout_id"]
        s0, e0 = int(ep["start_row"]), int(ep["end_row"])
        ac = raw_chunks.get(rid)
        rows.append(
            {
                "rollout_id": rid,
                "task_name": ep["task"],
                "failed": not bool(ep["success"]),
                "features": np.asarray(X_feat[s0:e0], dtype=np.float64),
                "actions": ac[0] if ac is not None else None,
                "replan_steps": ac[1] if ac is not None else int(ep.get("replan_steps") or default_replan),
            }
        )
    return rows


def _fit_score_sota_for_split(
    X_vla: np.ndarray,
    X_prop: np.ndarray,
    raw_chunks: dict[str, tuple[np.ndarray, int]],
    fit_eps: list[dict],
    cal_succ: list[dict],
    eval_eps: list[dict],
    *,
    default_replan: int = 16,
    epochs: int = 80,
    seed: int = 0,
    device: str = "cpu",
    aggregations: tuple[str, ...] = ("running_max", "running_mean"),
) -> dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]]:
    """Fit all published SOTA baselines strictly on ``fit_eps`` and score fit_succ/cal_succ/eval_eps."""
    fit_succ = [e for e in fit_eps if e["success"]]
    unique_all = list({e["rollout_id"]: e for e in fit_eps + cal_succ + eval_eps}.values())
    all_vla = {r["rollout_id"]: r for r in _make_detector_rollout_dicts(unique_all, X_vla, raw_chunks, default_replan)}
    all_prop = {r["rollout_id"]: r for r in _make_detector_rollout_dicts(unique_all, X_prop, raw_chunks, default_replan)}

    fit_vla = [all_vla[e["rollout_id"]] for e in fit_eps]
    fit_prop = [all_prop[e["rollout_id"]] for e in fit_eps]
    has_actions_all = all(all_vla[e["rollout_id"]]["actions"] is not None for e in unique_all)

    detector_specs: list[tuple[str, Any, dict[str, dict]]] = [
        (
            "hide_and_seek_vla",
            HideAndSeekDetector(seed=seed, epochs=epochs, hidden_dim=128, pca_components=128, device=device),
            all_vla,
        ),
        (
            "hide_and_seek_proprio",
            HideAndSeekDetector(seed=seed, epochs=epochs, hidden_dim=128, pca_components=64, device=device),
            all_prop,
        ),
        (
            "hide_and_seek_zero_ctrl",
            HideAndSeekZeroDetector(seed=seed, epochs=epochs, hidden_dim=64, device=device),
            all_vla,
        ),
        (
            "hide_and_seek_first_ctrl",
            HideAndSeekFirstDetector(seed=seed, epochs=epochs, hidden_dim=128, pca_components=128, device=device),
            all_vla,
        ),
        (
            "fiper_rnd_vla",
            RNDDetector(seed=seed, epochs=epochs, hidden_dim=128, output_dim=64, pca_components=128, device=device),
            all_vla,
        ),
        (
            "fiper_rnd_proprio",
            RNDDetector(seed=seed, epochs=epochs, hidden_dim=128, output_dim=32, pca_components=64, device=device),
            all_prop,
        ),
        (
            "pca_kmeans_vla",
            PCAKMeansDetector(seed=seed, clusters=32, pca_components=64),
            all_vla,
        ),
    ]
    if has_actions_all:
        detector_specs.append(
            (
                "actprobe_actions",
                ActProbeDetector(seed=seed, epochs=epochs, hidden_dim=64, device=device),
                all_vla,
            )
        )

    out: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for dname, det, pool_map in detector_specs:
        fit_rows = fit_prop if pool_map is all_prop else fit_vla
        det.fit(fit_rows)
        raw_scores = {
            e["rollout_id"]: np.asarray(det.score(pool_map[e["rollout_id"]]), dtype=np.float64)
            for e in unique_all
        }
        for agg in aggregations:
            s_fs = {e["rollout_id"]: vbase.aggregate_scores(raw_scores[e["rollout_id"]], agg) for e in fit_succ}
            s_cs = {e["rollout_id"]: vbase.aggregate_scores(raw_scores[e["rollout_id"]], agg) for e in cal_succ}
            s_ev = {e["rollout_id"]: vbase.aggregate_scores(raw_scores[e["rollout_id"]], agg) for e in eval_eps}
            out[f"{dname}__{agg}"] = (s_fs, s_cs, s_ev)
    return out


def run_sota_vla_baselines(
    bundle_dir: Path,
    output_dir: Path,
    *,
    run_roots: list[Path] | None = None,
    cohort: str = "xr1",
    alphas: tuple[float, ...] = (0.05,),
    num_folds: int = 5,
    epochs: int = 80,
    train_tasks: tuple[str, ...] = pilot6.BENCHMARK18_TRAIN_TASKS,
    heldout_tasks: tuple[str, ...] = pilot6.BENCHMARK18_HELDOUT_TASKS,
) -> dict[str, Any]:
    """Run exact Hide-and-Seek, ActProbe, FIPER-RND, and PCA-KMeans on XR-1 (360) or RLDX-1 (120)."""
    import torch

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    b_index = json.loads((bundle_dir / "perception_index.json").read_text())
    b_arrays = dict(np.load(bundle_dir / "perception_features.npz"))
    all_episodes = b_index["episodes"]

    X_vla = b_arrays["dit_last"].astype(np.float32)
    X_prop = xvla.build_policy_invariant_matrix(b_arrays, all_episodes, include_wrist=False)
    default_replan = 16 if cohort == "xr1" else 8
    raw_chunks = load_raw_action_chunks(run_roots, all_episodes, default_replan_steps=default_replan)
    print(
        f"P0b SOTA Baselines ({cohort.upper()} | {device}): {len(all_episodes)} eps | "
        f"raw_action_chunks={len(raw_chunks)}/{len(all_episodes)} | epochs={epochs}",
        flush=True,
    )

    # --- 5-Fold All-Cohort Evaluation (supports multiple alphas without retraining!) ---
    folds = vbase._stratified_folds(all_episodes, num_folds=num_folds)
    oof_by_alpha: dict[float, dict[str, dict]] = {
        a: defaultdict(lambda: {"g": {}, "st": {}, "al": {}, "mx": {}}) for a in alphas
    }
    for f_idx, held in enumerate(folds):
        held_ids = {e["rollout_id"] for e in held}
        tr_all = [e for e in all_episodes if e["rollout_id"] not in held_ids]
        tr_succ = vbase._hash_order_dicts([e for e in tr_all if e["success"]], f"p1_cal/{f_idx}")
        tr_fail = [e for e in tr_all if not e["success"]]
        n_s = len(tr_succ)
        n_cal = min(n_s - 5, max(19, math.ceil(n_s * 2 / 3))) if n_s >= 25 else max(1, n_s // 2)
        cal_succ = tr_succ[:n_cal]
        fit_succ = tr_succ[n_cal:]
        fit_eps = fit_succ + tr_fail

        b_scores = _fit_score_sota_for_split(
            X_vla, X_prop, raw_chunks, fit_eps, cal_succ, held,
            default_replan=default_replan, epochs=epochs, seed=f_idx, device=device,
        )
        for a in alphas:
            for bname, (s_fs, s_cs, s_ev) in b_scores.items():
                ag, ast, aal, emx = vbase.calibrate_and_evaluate_score_trajectories(
                    fit_succ, cal_succ, held, s_fs, s_cs, s_ev, alpha=a
                )
                oof_by_alpha[a][bname]["g"].update(ag)
                oof_by_alpha[a][bname]["st"].update(ast)
                oof_by_alpha[a][bname]["al"].update(aal)
                oof_by_alpha[a][bname]["mx"].update(emx)
        print(f"  [{cohort.upper()} All 5-Fold] fold {f_idx + 1}/{num_folds} done ({time.time() - t0:.1f}s)", flush=True)

    by_alpha: dict[str, Any] = {}
    for a in alphas:
        by_alpha[f"alpha_{a:.2f}"] = {
            "all_5fold": {
                bname: vbase._summarize_baseline_alarms(all_episodes, d["g"], d["st"], d["al"], d["mx"])
                for bname, d in sorted(oof_by_alpha[a].items())
            }
        }

    # --- XR-1 Strict 10-Train -> 8-Held-Out Unseen Tasks (Protocol 2A & 2B) ---
    if cohort == "xr1":
        tr_set, ho_set = set(train_tasks), set(heldout_tasks)
        tr_eps = [e for e in all_episodes if e["task"] in tr_set]
        ho_eps = [e for e in all_episodes if e["task"] in ho_set]
        if tr_eps and ho_eps:
            tr_succ10 = vbase._hash_order_dicts([e for e in tr_eps if e["success"]], "p2b_cal")
            tr_fail10 = [e for e in tr_eps if not e["success"]]
            n_cal10 = min(len(tr_succ10) - 10, max(39, math.ceil(len(tr_succ10) * 2 / 3))) if len(tr_succ10) >= 20 else max(1, len(tr_succ10) // 2)
            cal_succ10 = tr_succ10[:n_cal10]
            fit_succ10 = tr_succ10[n_cal10:]
            fit_eps10 = fit_succ10 + tr_fail10
            b_10to8 = _fit_score_sota_for_split(
                X_vla, X_prop, raw_chunks, fit_eps10, cal_succ10, ho_eps,
                default_replan=default_replan, epochs=epochs, seed=17, device=device,
            )
            folds8 = vbase._stratified_folds(ho_eps, num_folds=num_folds)
            for a in alphas:
                akey = f"alpha_{a:.2f}"
                p2b = {}
                p2a = {}
                for bname, (s_fs, s_cs, s_ho) in sorted(b_10to8.items()):
                    ag, ast, aal, emx = vbase.calibrate_and_evaluate_score_trajectories(
                        fit_succ10, cal_succ10, ho_eps, s_fs, s_cs, s_ho, alpha=a
                    )
                    p2b[bname] = vbase._summarize_baseline_alarms(ho_eps, ag, ast, aal, emx)

                    ag_a, ast_a, aal_a, emx_a = {}, {}, {}, {}
                    for f_idx, held8 in enumerate(folds8):
                        h_ids = {e["rollout_id"] for e in held8}
                        tr8_s = vbase._hash_order_dicts(
                            [e for e in ho_eps if e["success"] and e["rollout_id"] not in h_ids], f"p2a/{f_idx}"
                        )
                        n_c8 = min(len(tr8_s) - 5, max(19, math.ceil(len(tr8_s) * 2 / 3))) if len(tr8_s) >= 25 else max(1, len(tr8_s) // 2)
                        c8, f8 = tr8_s[:n_c8], tr8_s[n_c8:]
                        ag8, ast8, aal8, emx8 = vbase.calibrate_and_evaluate_score_trajectories(
                            f8, c8, held8,
                            {e["rollout_id"]: s_ho[e["rollout_id"]] for e in f8},
                            {e["rollout_id"]: s_ho[e["rollout_id"]] for e in c8},
                            {e["rollout_id"]: s_ho[e["rollout_id"]] for e in held8},
                            alpha=a,
                        )
                        ag_a.update(ag8)
                        ast_a.update(ast8)
                        aal_a.update(aal8)
                        emx_a.update(emx8)
                    p2a[bname] = vbase._summarize_baseline_alarms(ho_eps, ag_a, ast_a, aal_a, emx_a)
                by_alpha[akey]["protocol2a_10to8_heldout_cal"] = p2a
                by_alpha[akey]["protocol2b_10to8_zero_shot"] = p2b

    payload = {
        "schema_version": 1,
        "cohort": cohort,
        "num_episodes": len(all_episodes),
        "raw_action_chunks_loaded": len(raw_chunks),
        "epochs": epochs,
        "elapsed_sec": round(time.time() - t0, 2),
        "by_alpha": by_alpha,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"sota_vla_baselines_{cohort}.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")

    def _print_blk(title: str, res: dict[str, dict]):
        print(f"\n=== {title} ===")
        g = next(iter(res.values()))["global_timer"]
        print(
            f"  {'global_timer (G)':38s} AUC=  —   | "
            f"lead={100*g['macro_lead_frac']:5.2f}% ({g['macro_lead_sec']:4.1f}s) "
            f"FPR={100*g['realized_fpr']:4.1f}% rec={100*g['failure_recall']:5.1f}%"
        )
        for mname, r in res.items():
            st, al = r["standalone"], r["aligned_with_global"]
            vst, val = r["standalone_minus_global"], r["aligned_minus_global"]
            ci_a = val["ci95_frac"]
            print(
                f"  {mname:38s} AUC={r['episode_max_auroc']:.3f} | "
                f"raw={100*st['macro_lead_frac']:5.2f}% (FPR={100*st['realized_fpr']:4.1f}% rec={100*st['failure_recall']:4.1f}% vsG={100*vst['mean_gain_frac']:+5.2f}pp) | "
                f"+G_al={100*al['macro_lead_frac']:5.2f}% FPR={100*al['realized_fpr']:4.1f}% "
                f"vsG={100*val['mean_gain_frac']:+5.2f}pp [{100*ci_a[0]:+5.1f},{100*ci_a[1]:+5.1f}] "
                f"pos={val['positive_tasks']}/{val['total_failure_tasks']}"
            )

    for akey, blk in by_alpha.items():
        _print_blk(f"P0b SOTA BASELINES ({cohort.upper()} {akey}) - ALL 5-FOLD", blk["all_5fold"])
        if "protocol2b_10to8_zero_shot" in blk:
            _print_blk(f"P0b SOTA BASELINES ({cohort.upper()} {akey}) - PROTO 2B ZERO-SHOT", blk["protocol2b_10to8_zero_shot"])
    print(f"\nDone in {payload['elapsed_sec']}s -> {out_path}")
    return payload


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--run", type=Path, nargs="+", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=("xr1", "rldx1"), default="xr1")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05])
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args(argv)
    run_sota_vla_baselines(
        args.bundle,
        args.output,
        run_roots=args.run,
        cohort=args.cohort,
        alphas=tuple(args.alphas),
        num_folds=args.num_folds,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
