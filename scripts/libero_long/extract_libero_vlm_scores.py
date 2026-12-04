"""Unified zero-shot VLM BDDL subgoal & Direct Failure Judge extractor for LIBERO-10.

Decodes each synchronized 512x256 side-by-side LIBERO-10 rollout video ONCE and
computes single-forward-pass ``Yes`` / ``No`` / ``Unknown`` log-probabilities for:
  1. Every BDDL goal predicate in ``ep["goal_specs"]`` (strictly zero-shot,
     auto-generated from raw BDDL atoms via ``libero_specs.py``), AND
  2. All three Direct VLM-as-Failure-Judge prompts (``direct_failure_judge``,
     ``direct_progress_judge``, ``direct_stuck_anomaly_judge``) on the exact same
     2-camera tabletop + wrist views and identical physical cadence.

Supports multi-GPU sharding (``--shard-idx`` / ``--num-shards``), atomic
per-rollout checkpoints under ``<output>/per_rollout/`` (safely resumable), and
``--merge-only`` to emit a single ``vlm_scores.npz`` + ``vlm_index.json`` plus
exact ``batch_size=1`` single-query GPU latency stats.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any

import numpy as np
from PIL import Image

from . import libero_specs as lspec


DEFAULT_QWEN3_VL_DIR = (
    "/gs/bs/tga-shinoda/felid/robocasa_checkpoints/lingbot_vla_v2/downloads/Qwen3-VL-4B-Instruct"
)

LIBERO_SYSTEM_PROMPT = (
    "You are a precise visual state verifier for a tabletop manipulation robot. "
    "You are shown two synchronized camera views from the exact same moment: "
    "a third-person table view and a close-up wrist camera view. "
    "Answer the question strictly based on what is visually present right now."
)

LIBERO_ANSWER_INSTRUCTION = (
    "Answer with a single word: Yes, No, or Unknown "
    "(answer Unknown only if the relevant object and destination are both out of view in both cameras)."
)

LIBERO_DIRECT_JUDGE_PROMPTS: dict[str, dict[str, Any]] = {
    "direct_failure_judge": {
        "question": (
            "Task: {task_instruction}\n"
            "Look carefully at these two synchronized tabletop robot camera views (table view and wrist view). "
            "Has the robot failed, dropped an object, stalled, or made a mistake that "
            "prevents completing the task?"
        ),
        "invert": False,  # Yes = failure => higher logit_diff = higher failure risk
    },
    "direct_progress_judge": {
        "question": (
            "Task: {task_instruction}\n"
            "Look carefully at these two synchronized tabletop robot camera views (table view and wrist view). "
            "Is the robot currently making clear, successful progress toward completing the task?"
        ),
        "invert": True,  # No = lack of progress => invert so higher = higher failure risk
    },
    "direct_stuck_anomaly_judge": {
        "question": (
            "Task: {task_instruction}\n"
            "Look carefully at these two synchronized tabletop robot camera views (table view and wrist view). "
            "Is the robot currently stuck, mispositioned, or acting anomalously relative "
            "to normal execution of this task?"
        ),
        "invert": False,
    },
}


# ---------------------------------------------------------------------------
# Pure NumPy causal alignment & ternary logit scoring helpers (zero cv2 dep)
# ---------------------------------------------------------------------------


def causal_frame_indices(decision_steps: np.ndarray, video_frame_steps: list[int]) -> np.ndarray:
    """Map each policy decision step ``t`` to the latest video frame index with step <= t."""
    if not video_frame_steps:
        raise ValueError("video_frame_environment_steps is empty")
    fsteps = np.asarray(video_frame_steps, dtype=int)
    indices = np.empty(len(decision_steps), dtype=int)
    for i, t in enumerate(decision_steps):
        pos = int(np.searchsorted(fsteps, int(t), side="right")) - 1
        indices[i] = max(0, pos)
    return indices


def sampled_decision_positions(num_decisions: int, decision_stride: int) -> np.ndarray:
    """Return sorted unique decision indices to query, always including 0 and ``num_decisions - 1``."""
    if num_decisions <= 0:
        return np.array([], dtype=int)
    stride = max(1, int(decision_stride))
    pos = list(range(0, num_decisions, stride))
    if pos[-1] != num_decisions - 1:
        pos.append(num_decisions - 1)
    return np.asarray(pos, dtype=int)


def expand_causal_zoh(
    num_decisions: int,
    sampled_positions: np.ndarray,
    sampled_values: np.ndarray,
) -> np.ndarray:
    """Expand sampled decision values to all ``num_decisions`` via strictly causal zero-order hold."""
    if num_decisions == 0:
        return np.zeros((0,), dtype=np.float32)
    pos = np.asarray(sampled_positions, dtype=int)
    vals = np.asarray(sampled_values, dtype=np.float32)
    if len(pos) == 0 or pos[0] != 0:
        raise ValueError("sampled_positions must be non-empty and start at 0 for causal ZOH")
    if len(pos) != len(vals):
        raise ValueError("sampled_positions and sampled_values length mismatch")
    out = np.empty(num_decisions, dtype=np.float32)
    for j, start in enumerate(pos):
        end = int(pos[j + 1]) if j + 1 < len(pos) else num_decisions
        out[int(start) : end] = vals[j]
    return out


def compute_ternary_scores(
    logit_yes: np.ndarray,
    logit_no: np.ndarray,
    logit_unk: np.ndarray,
    *,
    invert: bool = False,
) -> dict[str, np.ndarray]:
    """Compute Yes-vs-No logit diff, conditional probability, and Unknown probability."""
    ly = np.asarray(logit_yes, dtype=np.float64)
    ln = np.asarray(logit_no, dtype=np.float64)
    lu = np.asarray(logit_unk, dtype=np.float64)
    if invert:
        ly, ln = ln, ly

    logit_diff = ly - ln
    prob_yes_given_yn = np.where(
        logit_diff >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(logit_diff, -40.0, 40.0))),
        np.exp(np.clip(logit_diff, -40.0, 40.0)) / (1.0 + np.exp(np.clip(logit_diff, -40.0, 40.0))),
    )
    stacked = np.stack([ly, ln, lu], axis=-1)
    m = stacked.max(axis=-1, keepdims=True)
    ex = np.exp(np.clip(stacked - m, -60.0, 0.0))
    probs3 = ex / ex.sum(axis=-1, keepdims=True)
    p_unk = probs3[..., 2]
    return {
        "logit_diff": logit_diff.astype(np.float32),
        "prob_yes": prob_yes_given_yn.astype(np.float32),
        "prob_visible": (1.0 - p_unk).astype(np.float32),
        "prob_unknown": p_unk.astype(np.float32),
    }


def format_libero_goal_prompt(
    spec: dict[str, Any],
    *,
    task_instruction: str = "",
    prompt_version: str = "v1",
) -> str:
    """Format a deterministic LIBERO BDDL goal spec into our 2-view ternary Yes/No/Unknown prompt."""
    ver = str(prompt_version).strip().lower()
    if ver == "v2" and spec.get("bddl_atom"):
        q = lspec.bddl_predicate_question(
            spec["bddl_atom"], task_instruction=task_instruction, prompt_version="v2"
        )
    else:
        q = str(spec["question"]).strip()
    if q.endswith("Answer strictly Yes or No."):
        q = q[: -len("Answer strictly Yes or No.")].strip()
    return f"{q}\n{LIBERO_ANSWER_INSTRUCTION}"


def format_libero_direct_judge_prompt(judge_name: str, task_instruction: str) -> tuple[str, bool]:
    spec = LIBERO_DIRECT_JUDGE_PROMPTS[judge_name]
    q = spec["question"].format(task_instruction=(task_instruction or "").strip())
    return f"{q}\n{LIBERO_ANSWER_INSTRUCTION}", bool(spec["invert"])


def split_libero_2cam_bgr(bgr_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a 512x256 side-by-side BGR LIBERO frame into RGB ``(table_view, wrist_view)``."""
    rgb = np.ascontiguousarray(bgr_frame[..., ::-1])
    h, w, _ = rgb.shape
    if w % 2 != 0:
        raise ValueError(f"Expected 2-view horizontal LIBERO frame, got shape {rgb.shape}")
    half = w // 2
    return rgb[:, :half], rgb[:, half:]


def decode_libero_video_pil_views(
    video_path: Path,
    frame_indices: np.ndarray,
) -> dict[int, tuple[Image.Image, Image.Image]]:
    """Decode only the needed frames sequentially and return RGB PIL ``(table_view, wrist_view)``."""
    import cv2

    needed = set(int(x) for x in frame_indices)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open LIBERO video: {video_path}")
    decoded: dict[int, tuple[Image.Image, Image.Image]] = {}
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in needed:
                table_rgb, wrist_rgb = split_libero_2cam_bgr(bgr)
                decoded[idx] = (Image.fromarray(table_rgb), Image.fromarray(wrist_rgb))
            idx += 1
    finally:
        cap.release()
    missing = needed - set(decoded)
    if missing:
        raise RuntimeError(f"Video {video_path} missing requested frames: {sorted(missing)[:5]}")
    return decoded


def load_libero_2cam_vlm_scorer(model_dir: Path | str, *, max_pixels: int = 256 * 256):
    """Instantiate a 2-view (Table + Wrist) Qwen3-VL ternary Yes/No/Unknown scorer on GPU."""
    from scripts.xr1_lead_time.extract_vlm_destinations import Qwen3VLTernaryScorer

    class _Libero2CamScorer(Qwen3VLTernaryScorer):
        def _build_messages(self, views: tuple[Image.Image, Image.Image], question: str) -> list[dict]:  # type: ignore[override]
            table_im, wrist_im = views
            return [
                {"role": "system", "content": [{"type": "text", "text": LIBERO_SYSTEM_PROMPT}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Table view:"},
                        {"type": "image", "image": table_im},
                        {"type": "text", "text": "Wrist view:"},
                        {"type": "image", "image": wrist_im},
                        {"type": "text", "text": question},
                    ],
                },
            ]

        def _prepare_batch(self, items: list[tuple[tuple[Image.Image, Image.Image], str]]):  # type: ignore[override]
            batch_msgs = [self._build_messages(views, question) for views, question in items]
            try:
                return self.processor.apply_chat_template(
                    batch_msgs,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    padding=True,
                )
            except Exception:
                text_msgs = [
                    [
                        {"role": "system", "content": [{"type": "text", "text": LIBERO_SYSTEM_PROMPT}]},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Table view:"},
                                {"type": "image"},
                                {"type": "text", "text": "Wrist view:"},
                                {"type": "image"},
                                {"type": "text", "text": question},
                            ],
                        },
                    ]
                    for _, question in items
                ]
                texts = [
                    self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    for msgs in text_msgs
                ]
                nested_images = [list(views) for views, _ in items]
                try:
                    return self.processor(
                        text=texts,
                        images=nested_images,
                        padding=True,
                        return_tensors="pt",
                    )
                except Exception:
                    flat_images = [im for views, _ in items for im in views]
                    return self.processor(
                        text=texts,
                        images=flat_images,
                        padding=True,
                        return_tensors="pt",
                    )

        def benchmark_single_query_latency(
            self,
            *,
            n_warmup: int = 5,
            n_trials: int = 40,
            decision_stride: int = 4,
            replan_steps: int = 5,
        ) -> dict[str, float]:
            import torch

            rng = np.random.default_rng(0)
            dummy_views = (
                Image.fromarray(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)),
                Image.fromarray(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)),
            )
            prompt = f"Is the alphabet soup can currently placed inside the basket?\n{LIBERO_ANSWER_INSTRUCTION}"
            item = [(dummy_views, prompt)]
            for _ in range(max(1, int(n_warmup))):
                self.score_batch(item, batch_size=1)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            times_ms: list[float] = []
            for _ in range(max(5, int(n_trials))):
                t0 = time.perf_counter()
                self.score_batch(item, batch_size=1)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            arr = np.asarray(times_ms, dtype=np.float64)
            mean_ms = float(arr.mean())
            cycle_ms = float(decision_stride * replan_steps) * 50.0
            return {
                "n_trials": int(len(arr)),
                "mean_ms": round(mean_ms, 3),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "query_period_ms": round(cycle_ms, 1),
                "realtime_budget_pct_per_goal": round(100.0 * mean_ms / max(1.0, cycle_ms), 2),
            }

    return _Libero2CamScorer(model_dir, max_pixels=max_pixels)


def _score_rollout_checkpoint(
    ep: dict[str, Any],
    scorer: Any,
    *,
    decision_stride: int,
    batch_size: int,
    include_direct_judge: bool,
    prompt_version: str = "v1",
    log_shapes: bool = False,
    frame_decoder=None,
) -> dict[str, np.ndarray]:
    """Run strictly causal VLM scoring for one LIBERO-10 rollout and return flat array dict."""
    rid = str(ep["rollout_id"])
    dec_steps = np.asarray(ep["decision_steps"], dtype=int)
    n_dec = len(dec_steps)
    vframe_steps = ep.get("video_frame_environment_steps") or []
    frame_indices = causal_frame_indices(dec_steps, vframe_steps)

    sampled_pos = sampled_decision_positions(n_dec, decision_stride=decision_stride)
    sampled_fidx = frame_indices[sampled_pos]
    decoder_fn = frame_decoder if frame_decoder is not None else decode_libero_video_pil_views
    decoded = decoder_fn(Path(ep["video_path"]), sampled_fidx)

    goal_specs = ep.get("goal_specs") or []
    task_instruction = str(ep.get("task_instruction") or "")
    judge_names = tuple(LIBERO_DIRECT_JUDGE_PROMPTS.keys()) if include_direct_judge else ()

    items: list[tuple[tuple[Image.Image, Image.Image], str]] = []
    meta_map: list[tuple[str, str, int]] = []  # (kind, name, sampled_idx_k)

    for k, pos in enumerate(sampled_pos):
        views = decoded[int(frame_indices[pos])]
        for spec in goal_specs:
            items.append(
                (
                    views,
                    format_libero_goal_prompt(
                        spec, task_instruction=task_instruction, prompt_version=prompt_version
                    ),
                )
            )
            meta_map.append(("goal", str(spec["predicate_id"]), k))
        for jname in judge_names:
            jprompt, _ = format_libero_direct_judge_prompt(jname, task_instruction)
            items.append((views, jprompt))
            meta_map.append(("judge", jname, k))

    ly, ln, lu = scorer.score_batch(items, batch_size=batch_size, log_shapes=log_shapes)

    n_samp = len(sampled_pos)
    goal_buckets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        str(spec["predicate_id"]): (
            np.empty(n_samp, dtype=np.float32),
            np.empty(n_samp, dtype=np.float32),
            np.empty(n_samp, dtype=np.float32),
        )
        for spec in goal_specs
    }
    judge_buckets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = {
        jname: (
            np.empty(n_samp, dtype=np.float32),
            np.empty(n_samp, dtype=np.float32),
            np.empty(n_samp, dtype=np.float32),
            bool(LIBERO_DIRECT_JUDGE_PROMPTS[jname]["invert"]),
        )
        for jname in judge_names
    }

    for i_item, (kind, name, k) in enumerate(meta_map):
        if kind == "goal":
            by, bn, bu = goal_buckets[name]
            by[k] = ly[i_item]
            bn[k] = ln[i_item]
            bu[k] = lu[i_item]
        else:
            by, bn, bu, _ = judge_buckets[name]
            by[k] = ly[i_item]
            bn[k] = ln[i_item]
            bu[k] = lu[i_item]

    out: dict[str, np.ndarray] = {}
    for pid, (by, bn, bu) in goal_buckets.items():
        sc = compute_ternary_scores(by, bn, bu, invert=False)
        out[f"{rid}::{pid}::p_yes_cond"] = expand_causal_zoh(n_dec, sampled_pos, sc["prob_yes"])
        out[f"{rid}::{pid}::logit_diff"] = expand_causal_zoh(n_dec, sampled_pos, sc["logit_diff"])
        out[f"{rid}::{pid}::p_unk"] = expand_causal_zoh(n_dec, sampled_pos, sc["prob_unknown"])

    for jname, (by, bn, bu, inv) in judge_buckets.items():
        sc = compute_ternary_scores(by, bn, bu, invert=inv)
        out[f"{rid}::judge::{jname}::logit_diff"] = expand_causal_zoh(n_dec, sampled_pos, sc["logit_diff"])
        out[f"{rid}::judge::{jname}::p_fail"] = expand_causal_zoh(n_dec, sampled_pos, sc["prob_yes"])

    return out


def extract_libero_vlm_dataset(
    bundle_dir: Path,
    output_dir: Path,
    model_dir: Path | None,
    *,
    decision_stride: int = 4,
    batch_size: int = 16,
    include_direct_judge: bool = True,
    prompt_version: str = "v1",
    reuse_judge_from: Path | None = None,
    shard_idx: int = 0,
    num_shards: int = 1,
    merge_only: bool = False,
    benchmark_latency: bool = True,
    max_seed: int | None = None,
    scorer: Any = None,
    frame_decoder=None,
) -> dict[str, Any]:
    """Extract and atomically cache zero-shot BDDL goal + Direct Judge VLM scores on LIBERO-10."""
    ver = str(prompt_version).strip().lower()
    if ver not in ("v1", "v2"):
        raise ValueError(f"Unsupported prompt_version={prompt_version!r}; expected 'v1' or 'v2'")
    run_direct_judge_gpu = bool(include_direct_judge) and (reuse_judge_from is None)

    index_path = bundle_dir / "perception_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Bundle perception_index.json not found: {index_path}")
    b_index = json.loads(index_path.read_text())
    episodes: list[dict[str, Any]] = list(b_index["episodes"])
    if max_seed is not None:
        episodes = [e for e in episodes if int(e.get("seed", 0)) < int(max_seed)]

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "per_rollout"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    latency_stats: dict[str, Any] | None = None
    t0 = time.time()

    if not merge_only:
        if scorer is None:
            if model_dir is None:
                raise ValueError("--model-dir is required unless --merge-only is set")
            scorer = load_libero_2cam_vlm_scorer(model_dir)

        if hasattr(scorer, "score_batch"):
            dummy = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
            ly0, ln0, lu0 = scorer.score_batch(
                [((dummy, dummy), f"Is the mug on the plate?\n{LIBERO_ANSWER_INSTRUCTION}")],
                batch_size=1,
            )
            if not (np.isfinite(ly0[0]) and np.isfinite(ln0[0]) and np.isfinite(lu0[0])):
                raise RuntimeError(f"Non-finite preflight VLM logits: {(ly0, ln0, lu0)}")

        if benchmark_latency and shard_idx == 0 and hasattr(scorer, "benchmark_single_query_latency"):
            replan0 = int(episodes[0].get("replan_steps", 5)) if episodes else 5
            latency_stats = scorer.benchmark_single_query_latency(
                decision_stride=decision_stride, replan_steps=replan0
            )
            (output_dir / "latency_stats.json").write_text(json.dumps(latency_stats, indent=2) + "\n")
            print(f"Latency benchmark (2-cam batch=1): {latency_stats}", flush=True)

        shard_eps = [ep for i, ep in enumerate(episodes) if i % int(num_shards) == int(shard_idx)]
        done_count = 0
        resumed_count = 0
        logged_shapes = False
        for local_i, ep in enumerate(shard_eps):
            rid = str(ep["rollout_id"])
            ckpt_file = ckpt_dir / f"{rid}.npz"
            if ckpt_file.is_file():
                resumed_count += 1
                continue
            arrays = _score_rollout_checkpoint(
                ep,
                scorer,
                decision_stride=decision_stride,
                batch_size=batch_size,
                include_direct_judge=run_direct_judge_gpu,
                prompt_version=ver,
                log_shapes=(not logged_shapes),
                frame_decoder=frame_decoder,
            )
            logged_shapes = True
            tmp_npz = ckpt_dir / f"{rid}.tmp.npz"
            np.savez_compressed(tmp_npz, **arrays)
            tmp_npz.replace(ckpt_file)
            done_count += 1
            if done_count % 20 == 0 or (local_i + 1) == len(shard_eps):
                rate = done_count / max(1e-6, time.time() - t0)
                print(
                    f"[shard {shard_idx}/{num_shards}] {local_i + 1}/{len(shard_eps)} "
                    f"(computed={done_count}, resumed={resumed_count}, {rate:.2f} eps/s, "
                    f"elapsed={time.time() - t0:.1f}s)",
                    flush=True,
                )

    if num_shards > 1 and not merge_only:
        return {
            "mode": "shard_complete",
            "shard_idx": int(shard_idx),
            "num_shards": int(num_shards),
            "output_dir": str(output_dir),
        }

    missing = [str(ep["rollout_id"]) for ep in episodes if not (ckpt_dir / f"{ep['rollout_id']}.npz").is_file()]
    if missing:
        raise FileNotFoundError(
            f"Cannot merge VLM scores: {len(missing)}/{len(episodes)} rollout checkpoints missing "
            f"(first 5: {missing[:5]})"
        )

    bundle_sha = hashlib.sha256(index_path.read_bytes()).hexdigest()
    reused_judge_arrays: dict[str, np.ndarray] = {}
    if reuse_judge_from is not None:
        ref_dir = Path(reuse_judge_from)
        ref_idx = json.loads((ref_dir / "vlm_index.json").read_text())
        if ref_idx.get("bundle_index_sha256") != bundle_sha:
            raise ValueError(
                f"Cannot reuse direct-judge arrays from {ref_dir}: bundle_index_sha256 mismatch"
            )
        if int(ref_idx.get("decision_stride", -1)) != int(decision_stride):
            raise ValueError(
                f"Cannot reuse direct-judge arrays from {ref_dir}: decision_stride "
                f"{ref_idx.get('decision_stride')} != {decision_stride}"
            )
        with np.load(ref_dir / "vlm_scores.npz", allow_pickle=False) as zref:
            for k in zref.files:
                if "::judge::" in k:
                    reused_judge_arrays[k] = zref[k].astype(np.float32)
        if not reused_judge_arrays:
            raise ValueError(f"No ::judge:: arrays found in {ref_dir / 'vlm_scores.npz'}")

    packed: dict[str, np.ndarray] = {}
    ep_meta_out: list[dict[str, Any]] = []
    has_judge_any = bool(run_direct_judge_gpu or reused_judge_arrays)
    for ep in episodes:
        rid = str(ep["rollout_id"])
        with np.load(ckpt_dir / f"{rid}.npz", allow_pickle=False) as z:
            for k in z.files:
                packed[k] = z[k].astype(np.float32)
        if reused_judge_arrays:
            for jname in LIBERO_DIRECT_JUDGE_PROMPTS:
                for suf in ("logit_diff", "p_fail"):
                    jk = f"{rid}::judge::{jname}::{suf}"
                    if jk in reused_judge_arrays:
                        packed[jk] = reused_judge_arrays[jk]
        ep_meta_out.append(
            {
                "rollout_id": rid,
                "task": str(ep["task"]),
                "seed": int(ep.get("seed", 0)),
                "success": bool(ep["success"]),
                "num_decisions": len(ep["decision_steps"]),
                "goal_predicates": [str(s["predicate_id"]) for s in (ep.get("goal_specs") or [])],
                "judge_prompts": list(LIBERO_DIRECT_JUDGE_PROMPTS.keys()) if has_judge_any else [],
            }
        )

    if latency_stats is None and (output_dir / "latency_stats.json").is_file():
        latency_stats = json.loads((output_dir / "latency_stats.json").read_text())

    index_payload = {
        "schema_version": 1,
        "benchmark": "libero_10",
        "prompt_version": ver,
        "bundle_dir": str(bundle_dir.resolve()),
        "bundle_index_sha256": bundle_sha,
        "model_dir": str(model_dir) if model_dir is not None else None,
        "decision_stride": int(decision_stride),
        "include_direct_judge": bool(has_judge_any),
        "reused_judge_from": str(reuse_judge_from) if reuse_judge_from is not None else None,
        "num_episodes": len(ep_meta_out),
        "num_arrays": len(packed),
        "latency_stats": latency_stats,
        "episodes": ep_meta_out,
    }

    with TemporaryDirectory(dir=output_dir) as tmp:
        staged_npz = Path(tmp) / "vlm_scores.npz"
        staged_json = Path(tmp) / "vlm_index.json"
        np.savez_compressed(staged_npz, **packed)
        staged_json.write_text(json.dumps(index_payload) + "\n")
        staged_npz.replace(output_dir / "vlm_scores.npz")
        staged_json.replace(output_dir / "vlm_index.json")

    print(
        f"Merged LIBERO-10 VLM bundle: {len(ep_meta_out)} episodes, {len(packed)} arrays "
        f"in {time.time() - t0:.1f}s -> {output_dir}",
        flush=True,
    )
    return index_payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Path to LIBERO-10 bundle/ directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for VLM scores")
    parser.add_argument("--model-dir", type=Path, default=Path(DEFAULT_QWEN3_VL_DIR))
    parser.add_argument("--decision-stride", type=int, default=4, help="Query VLM every S decisions (4 x 5 steps = 1.0s)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-direct-judge", action="store_true")
    parser.add_argument("--prompt-version", choices=("v1", "v2"), default="v1")
    parser.add_argument(
        "--reuse-judge-from",
        type=Path,
        default=None,
        help="Optional existing VLM output dir to copy unchanged ::judge:: arrays from during merge",
    )
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--no-latency-bench", action="store_true")
    parser.add_argument("--max-seed", type=int, default=None)
    args = parser.parse_args(argv)

    extract_libero_vlm_dataset(
        args.bundle,
        args.output,
        None if args.merge_only else args.model_dir,
        decision_stride=int(args.decision_stride),
        batch_size=int(args.batch_size),
        include_direct_judge=not bool(args.no_direct_judge),
        prompt_version=str(args.prompt_version),
        reuse_judge_from=args.reuse_judge_from,
        shard_idx=int(args.shard_idx),
        num_shards=int(args.num_shards),
        merge_only=bool(args.merge_only),
        benchmark_latency=not bool(args.no_latency_bench),
        max_seed=args.max_seed,
    )


if __name__ == "__main__":
    main()
