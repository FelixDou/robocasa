"""P0a: Direct VLM-as-Failure-Judge Baseline (Qwen3-VL-4B-Instruct) on exact XR-1 & RLDX-1 cohorts.

Answers the #1 reviewer question:
  "You already run Qwen3-VL-4B every 1.6 s. Why decompose into kinematic grasp +
   observable stage clocks + verifiable atomic subgoals instead of simply asking
   Qwen3-VL-4B directly whether the robot is failing, stalled, or making progress?"

Uses the EXACT same frozen ``Qwen3-VL-4B-Instruct`` (bfloat16), exact same 3-camera
``obs_grid`` frames, exact same strictly causal frame alignment (``frame_step <=
decision_step``), and exact same physical cadence (``stride=2`` on XR-1 = 32 steps
= 1.6 s; ``stride=4`` on RLDX-1 = 32 steps = 1.6 s) as our decomposed physical monitor.

Tests three complementary direct-judge prompts (plus their ensemble average):
  1. ``direct_failure_judge``: asks whether the robot has failed, dropped an object,
     stalled, or made a mistake preventing task completion.
  2. ``direct_progress_judge``: asks whether the robot is making clear successful
     progress toward completing the task (inverted so higher = lack of progress).
  3. ``direct_stuck_anomaly_judge``: asks whether the robot is stuck, mispositioned,
     or acting anomalously compared to normal task execution.

Evaluates every prompt under ``running_max``, ``running_mean``, and causal
``sliding_mean_w4`` (4-decision rolling mean), BOTH standalone (``raw``) AND
channel-aligned with the zero-centered global clock floor (``+G_al``), under the
exact same split-conformal protocols as ``eval_vla_failure_baselines_benchmark18.py``
(XR-1 All-18 5-fold, Proto 2A 10->8, Proto 2B True Zero-Shot 10->8; and RLDX-1
5-fold @ 5% and @ 10% nominal FPR).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any

import numpy as np

from . import analyze_recovery_pilot6 as pilot6
from . import eval_vla_failure_baselines_benchmark18 as vbase
from .extract_vlm_destinations import (
    ANSWER_INSTRUCTION,
    DEFAULT_QWEN3_VL_DIR,
    compute_ternary_scores,
    expand_causal_zoh,
    sampled_decision_positions,
)


DIRECT_JUDGE_PROMPTS: dict[str, dict[str, Any]] = {
    "direct_failure_judge": {
        "question": (
            "Task: {task_instruction}\n"
            "Look carefully at these three camera views of the robot executing the task. "
            "Has the robot failed, dropped an object, stalled, or made a mistake that "
            "prevents completing the task?"
        ),
        "invert": False,  # Yes = failure => higher logit_diff = higher failure risk
    },
    "direct_progress_judge": {
        "question": (
            "Task: {task_instruction}\n"
            "Look carefully at these three camera views of the robot executing the task. "
            "Is the robot currently making clear, successful progress toward completing the task?"
        ),
        "invert": True,  # No = lack of progress => invert so higher = higher failure risk
    },
    "direct_stuck_anomaly_judge": {
        "question": (
            "Task: {task_instruction}\n"
            "Look carefully at these three camera views of the robot executing the task. "
            "Is the robot currently stuck, mispositioned, or acting anomalously relative "
            "to normal execution of this task?"
        ),
        "invert": False,
    },
}


def format_direct_judge_prompt(judge_name: str, task_instruction: str) -> tuple[str, bool]:
    spec = DIRECT_JUDGE_PROMPTS[judge_name]
    q = spec["question"].format(task_instruction=(task_instruction or "").strip())
    return f"{q}\n{ANSWER_INSTRUCTION}", bool(spec["invert"])


def causal_sliding_mean_running_max(values: np.ndarray, window: int = 4) -> np.ndarray:
    """Strictly causal rolling mean over the last ``window`` steps, followed by running max."""
    v = np.asarray(values, dtype=np.float64)
    w = max(1, int(window))
    cs = np.cumsum(v)
    out = np.empty_like(v)
    for i in range(len(v)):
        lo = i - w
        total = cs[i] - (cs[lo] if lo >= 0 else 0.0)
        count = i - max(-1, lo)
        out[i] = total / float(count)
    return np.maximum.accumulate(out)


def aggregate_judge_trajectory(values: np.ndarray, agg: str) -> np.ndarray:
    if agg in ("running_max", "running_mean", "cumulative_sum"):
        return vbase.aggregate_scores(values, agg)
    if agg == "sliding_mean_w4":
        return causal_sliding_mean_running_max(values, window=4)
    raise ValueError(f"Unknown judge aggregation: {agg!r}")


def extract_direct_judge_scores(
    roots: list[Path],
    output_dir: Path,
    model_dir: Path,
    *,
    decision_stride: int = 2,
    batch_size: int = 16,
    scorer: Any = None,
) -> dict[str, Any]:
    """Extract and atomically cache direct VLM-as-Failure-Judge logits across rollouts."""
    from PIL import Image
    from .extract_perception_features import causal_frame_indices
    from .extract_vlm_destinations import (
        Qwen3VLTernaryScorer,
        _decode_video_pil_views,
        _discover_manifests,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "per_rollout"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    judge_names = tuple(DIRECT_JUDGE_PROMPTS.keys())
    manifest_paths = _discover_manifests(roots)
    rows_with_base: list[tuple[Path, dict]] = []
    seen_ids: set[str] = set()
    input_hashes: dict[str, str] = {}

    for mp in manifest_paths:
        input_hashes[str(mp)] = hashlib.sha256(mp.read_bytes()).hexdigest()
        base = mp.parent
        for line in mp.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rid = row["rollout_id"]
            if rid in seen_ids:
                raise ValueError(f"Duplicate rollout_id: {rid}")
            seen_ids.add(rid)
            rows_with_base.append((base, row))

    if scorer is None:
        scorer = Qwen3VLTernaryScorer(model_dir)

    # Preflight check
    if hasattr(scorer, "score_batch"):
        dummy = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
        ly0, ln0, lu0 = scorer.score_batch(
            [((dummy, dummy, dummy), format_direct_judge_prompt("direct_failure_judge", "Pick up the cup.")[0])],
            batch_size=1,
        )
        if not (np.isfinite(ly0[0]) and np.isfinite(ln0[0]) and np.isfinite(lu0[0])):
            raise RuntimeError(f"Non-finite preflight direct-judge logits: {(ly0, ln0, lu0)}")

    episodes_meta: list[dict[str, Any]] = []
    packed_arrays: dict[str, np.ndarray] = {}
    t_start = time.time()
    total_queries = 0
    computed_rollouts = 0
    resumed_rollouts = 0

    for ep_idx, (base, row) in enumerate(rows_with_base):
        rid = row["rollout_id"]
        task = row["task_name"]
        task_instruction = str(row.get("task_instruction") or "")
        trace = json.loads((base / row["subtask_trace_path"]).read_text())
        inf_records = trace["inference_records"]
        dec_steps = np.array([int(x["environment_step"]) for x in inf_records], dtype=int)
        n_dec = len(dec_steps)
        sampled_pos = sampled_decision_positions(n_dec, decision_stride)

        ckpt_path = ckpt_dir / f"{rid}.json"
        ep_scores = None
        if ckpt_path.exists():
            cand = json.loads(ckpt_path.read_text())
            if (
                cand.get("decision_stride") == int(decision_stride)
                and cand.get("sampled_positions") == sampled_pos.tolist()
                and set(cand.get("judges", {}).keys()) == set(judge_names)
            ):
                ep_scores = cand
                resumed_rollouts += 1

        if ep_scores is None:
            f_idx_all = causal_frame_indices(dec_steps, trace["video_frame_environment_steps"])
            f_idx_sampled = f_idx_all[sampled_pos]
            decoded_views = _decode_video_pil_views(base / row["video_path"], f_idx_sampled)

            query_items = []
            for jname in judge_names:
                q_text, _ = format_direct_judge_prompt(jname, task_instruction)
                for fidx in f_idx_sampled:
                    query_items.append((decoded_views[int(fidx)], q_text))

            ly, ln, lu = scorer.score_batch(query_items, batch_size=batch_size)
            total_queries += len(query_items)
            computed_rollouts += 1

            judges_payload: dict[str, dict[str, list[float]]] = {}
            n_s = len(sampled_pos)
            cursor = 0
            for jname in judge_names:
                _, invert = format_direct_judge_prompt(jname, task_instruction)
                sl = slice(cursor, cursor + n_s)
                cursor += n_s
                sc = compute_ternary_scores(ly[sl], ln[sl], lu[sl], invert=invert)
                judges_payload[jname] = {
                    "sampled_logit_diff": [round(float(x), 5) for x in sc["logit_diff"]],
                    "sampled_prob_fail": [round(float(x), 5) for x in sc["prob_yes"]],
                    "sampled_prob_visible": [round(float(x), 5) for x in sc["prob_visible"]],
                }

            ep_scores = {
                "rollout_id": rid,
                "task": task,
                "task_instruction": task_instruction,
                "num_decisions": n_dec,
                "decision_stride": int(decision_stride),
                "sampled_positions": sampled_pos.tolist(),
                "judges": judges_payload,
            }
            tmp_ckpt = ckpt_dir / f".{rid}.json.tmp"
            tmp_ckpt.write_text(json.dumps(ep_scores) + "\n")
            tmp_ckpt.replace(ckpt_path)

        for jname in judge_names:
            jdata = ep_scores["judges"][jname]
            zoh_ld = expand_causal_zoh(
                n_dec, sampled_pos, np.asarray(jdata["sampled_logit_diff"], dtype=np.float32)
            )
            zoh_pr = expand_causal_zoh(
                n_dec, sampled_pos, np.asarray(jdata["sampled_prob_fail"], dtype=np.float32)
            )
            packed_arrays[f"{rid}__{jname}__zoh_logit_diff"] = zoh_ld
            packed_arrays[f"{rid}__{jname}__zoh_prob_fail"] = zoh_pr

        episodes_meta.append(
            {
                "rollout_id": rid,
                "task": task,
                "num_decisions": n_dec,
                "decision_stride": int(decision_stride),
                "sampled_positions": sampled_pos.tolist(),
                "judges": list(judge_names),
            }
        )
        if (ep_idx + 1) % 20 == 0 or (ep_idx + 1) == len(rows_with_base):
            print(
                f"  [Direct VLM Judge] {ep_idx + 1}/{len(rows_with_base)} rollouts "
                f"(computed={computed_rollouts}, resumed={resumed_rollouts}, "
                f"queries={total_queries}, elapsed={time.time() - t_start:.1f}s)",
                flush=True,
            )

    index_payload = {
        "schema_version": 1,
        "model_dir": str(model_dir),
        "decision_stride": int(decision_stride),
        "judges": list(judge_names),
        "num_rollouts": len(episodes_meta),
        "total_queries_computed": total_queries,
        "elapsed_sec": round(time.time() - t_start, 2),
        "inputs_sha256": input_hashes,
        "episodes": episodes_meta,
    }
    np.savez_compressed(output_dir / "vlm_direct_judge_scores.npz", **packed_arrays)
    (output_dir / "vlm_direct_judge_index.json").write_text(json.dumps(index_payload, indent=2) + "\n")
    return index_payload


def _build_judge_trajectories(
    episodes: list[dict],
    judge_arrays: dict[str, np.ndarray],
    judge_names: tuple[str, ...] = tuple(DIRECT_JUDGE_PROMPTS.keys()),
    aggregations: tuple[str, ...] = ("running_max", "running_mean", "sliding_mean_w4"),
) -> dict[str, dict[str, np.ndarray]]:
    """Build causal aggregated score trajectories for each direct judge + ensemble mean."""
    raw_by_name: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for ep in episodes:
        rid = ep["rollout_id"]
        ens_stack = []
        for jname in judge_names:
            ld = np.asarray(judge_arrays[f"{rid}__{jname}__zoh_logit_diff"], dtype=np.float64)
            raw_by_name[jname][rid] = ld
            ens_stack.append(ld)
        raw_by_name["direct_judge_ensemble_mean"][rid] = np.mean(np.stack(ens_stack, axis=0), axis=0)

    out: dict[str, dict[str, np.ndarray]] = {}
    for name, rmap in raw_by_name.items():
        for agg in aggregations:
            out[f"{name}__{agg}"] = {
                rid: aggregate_judge_trajectory(vals, agg) for rid, vals in rmap.items()
            }
    return out


def _eval_trajs_5fold(
    episodes: list[dict],
    trajs_by_method: dict[str, dict[str, np.ndarray]],
    *,
    num_folds: int = 5,
    alpha: float = 0.05,
    salt: str = "dj_p1",
) -> dict[str, dict]:
    folds = vbase._stratified_folds(episodes, num_folds=num_folds)
    oof: dict[str, dict] = defaultdict(lambda: {"g": {}, "st": {}, "al": {}, "mx": {}})
    for f_idx, held in enumerate(folds):
        held_ids = {e["rollout_id"] for e in held}
        tr_succ = vbase._hash_order_dicts(
            [e for e in episodes if e["success"] and e["rollout_id"] not in held_ids],
            f"{salt}/{f_idx}",
        )
        n_s = len(tr_succ)
        n_cal = min(n_s - 5, max(19, math.ceil(n_s * 2 / 3))) if n_s >= 25 else max(1, n_s // 2)
        cal_succ = tr_succ[:n_cal]
        fit_succ = tr_succ[n_cal:]
        for mname, tmap in trajs_by_method.items():
            s_fs = {e["rollout_id"]: tmap[e["rollout_id"]] for e in fit_succ}
            s_cs = {e["rollout_id"]: tmap[e["rollout_id"]] for e in cal_succ}
            s_ev = {e["rollout_id"]: tmap[e["rollout_id"]] for e in held}
            ag, ast, aal, emx = vbase.calibrate_and_evaluate_score_trajectories(
                fit_succ, cal_succ, held, s_fs, s_cs, s_ev, alpha=alpha
            )
            oof[mname]["g"].update(ag)
            oof[mname]["st"].update(ast)
            oof[mname]["al"].update(aal)
            oof[mname]["mx"].update(emx)
    return {
        mname: vbase._summarize_baseline_alarms(episodes, d["g"], d["st"], d["al"], d["mx"])
        for mname, d in sorted(oof.items())
    }


def _eval_trajs_10to8_zeroshot(
    train_eps: list[dict],
    held_eps: list[dict],
    trajs_by_method: dict[str, dict[str, np.ndarray]],
    *,
    alpha: float = 0.05,
) -> dict[str, dict]:
    tr_succ = vbase._hash_order_dicts([e for e in train_eps if e["success"]], "p2b_cal")
    n_cal = min(len(tr_succ) - 10, max(39, math.ceil(len(tr_succ) * 2 / 3))) if len(tr_succ) >= 20 else max(1, len(tr_succ) // 2)
    cal_succ = tr_succ[:n_cal]
    fit_succ = tr_succ[n_cal:]
    out = {}
    for mname, tmap in sorted(trajs_by_method.items()):
        ag, ast, aal, emx = vbase.calibrate_and_evaluate_score_trajectories(
            fit_succ,
            cal_succ,
            held_eps,
            {e["rollout_id"]: tmap[e["rollout_id"]] for e in fit_succ},
            {e["rollout_id"]: tmap[e["rollout_id"]] for e in cal_succ},
            {e["rollout_id"]: tmap[e["rollout_id"]] for e in held_eps},
            alpha=alpha,
        )
        out[mname] = vbase._summarize_baseline_alarms(held_eps, ag, ast, aal, emx)
    return out


def evaluate_direct_judge_scores(
    features_dir: Path,
    judge_dir: Path,
    output_dir: Path,
    *,
    cohort: str = "xr1",
    alphas: tuple[float, ...] = (0.05,),
    num_folds: int = 5,
    train_tasks: tuple[str, ...] = pilot6.BENCHMARK18_TRAIN_TASKS,
    heldout_tasks: tuple[str, ...] = pilot6.BENCHMARK18_HELDOUT_TASKS,
) -> dict[str, Any]:
    """Evaluate cached direct VLM-as-Failure-Judge scores under exact split-conformal protocols."""
    t0 = time.time()
    episodes = json.loads((features_dir / "perception_index.json").read_text())["episodes"]
    judge_arrays = dict(np.load(judge_dir / "vlm_direct_judge_scores.npz"))
    trajs = _build_judge_trajectories(episodes, judge_arrays)

    results: dict[str, Any] = {
        "schema_version": 1,
        "cohort": cohort,
        "num_episodes": len(episodes),
        "by_alpha": {},
    }

    for alpha in alphas:
        akey = f"alpha_{alpha:.2f}"
        block: dict[str, Any] = {
            "all_5fold": _eval_trajs_5fold(episodes, trajs, num_folds=num_folds, alpha=alpha, salt="p1_cal"),
        }
        if cohort == "xr1":
            tr_set, ho_set = set(train_tasks), set(heldout_tasks)
            tr_eps = [e for e in episodes if e["task"] in tr_set]
            ho_eps = [e for e in episodes if e["task"] in ho_set]
            if tr_eps and ho_eps:
                block["protocol2a_10to8_heldout_cal"] = _eval_trajs_5fold(
                    ho_eps, trajs, num_folds=num_folds, alpha=alpha, salt="p2a"
                )
                block["protocol2b_10to8_zero_shot"] = _eval_trajs_10to8_zeroshot(
                    tr_eps, ho_eps, trajs, alpha=alpha
                )
        results["by_alpha"][akey] = block

    results["elapsed_sec"] = round(time.time() - t0, 2)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"vlm_direct_judge_eval_{cohort}.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    def _print_blk(title: str, res: dict[str, dict]):
        print(f"\n=== {title} ===")
        g = next(iter(res.values()))["global_timer"]
        print(
            f"  {'global_timer (G)':46s} AUC=  —   | "
            f"lead={100*g['macro_lead_frac']:5.2f}% ({g['macro_lead_sec']:4.1f}s) "
            f"FPR={100*g['realized_fpr']:4.1f}% rec={100*g['failure_recall']:5.1f}%"
        )
        for mname, r in res.items():
            st, al = r["standalone"], r["aligned_with_global"]
            vst, val = r["standalone_minus_global"], r["aligned_minus_global"]
            ci_a = val["ci95_frac"]
            print(
                f"  {mname:46s} AUC={r['episode_max_auroc']:.3f} | "
                f"raw={100*st['macro_lead_frac']:5.2f}% (FPR={100*st['realized_fpr']:4.1f}% rec={100*st['failure_recall']:4.1f}% vsG={100*vst['mean_gain_frac']:+5.2f}pp) | "
                f"+G_al={100*al['macro_lead_frac']:5.2f}% FPR={100*al['realized_fpr']:4.1f}% "
                f"vsG={100*val['mean_gain_frac']:+5.2f}pp [{100*ci_a[0]:+5.1f},{100*ci_a[1]:+5.1f}] "
                f"pos={val['positive_tasks']}/{val['total_failure_tasks']}"
            )

    for akey, blk in results["by_alpha"].items():
        _print_blk(f"DIRECT VLM JUDGE ({cohort.upper()} {akey}) - ALL 5-FOLD", blk["all_5fold"])
        if "protocol2b_10to8_zero_shot" in blk:
            _print_blk(f"DIRECT VLM JUDGE ({cohort.upper()} {akey}) - PROTO 2B ZERO-SHOT", blk["protocol2b_10to8_zero_shot"])
    print(f"\nWrote: {out_path}")
    return results


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("extract", "eval", "all"), default="all")
    parser.add_argument("--run", type=Path, nargs="+", default=None)
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--judge-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=Path(DEFAULT_QWEN3_VL_DIR))
    parser.add_argument("--decision-stride", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cohort", choices=("xr1", "rldx1"), default="xr1")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05])
    parser.add_argument("--num-folds", type=int, default=5)
    args = parser.parse_args(argv)

    if args.mode in ("extract", "all"):
        if not args.run:
            raise ValueError("--run is required for extract/all")
        extract_direct_judge_scores(
            args.run,
            args.judge_dir,
            args.model_dir,
            decision_stride=args.decision_stride,
            batch_size=args.batch_size,
        )
    if args.mode in ("eval", "all"):
        if args.features is None:
            raise ValueError("--features is required for eval/all")
        evaluate_direct_judge_scores(
            args.features,
            args.judge_dir,
            args.output or args.judge_dir,
            cohort=args.cohort,
            alphas=tuple(args.alphas),
            num_folds=args.num_folds,
        )


if __name__ == "__main__":
    main()
