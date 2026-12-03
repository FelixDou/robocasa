"""Synchronized LIBERO-10 (LIBERO-Long) rollout collector and perception bundle builder.

Runs a frozen LeRobot VLA policy (``pi0`` or ``pi05``) on the official 10-task
``LIBERO-10`` benchmark (50 official initial states per task = 500 rollouts),
recording per-episode synchronized artifacts aligned 1-to-1 with our RoboCasa
monitoring bundle schema:

  - ``videos/video--{rollout_id}.mp4``: 512x256 side-by-side RGB video
    (left: third-person ``agentview``, right: ``robot0_eye_in_hand`` wrist view),
    oriented upright (180-deg LIBERO flip already applied).
  - ``rollouts/{rollout_id}.npz``:
      * ``inference_environment_steps`` (D,) int32
      * ``policy_action_chunks``        (D, H, 7) float32 (full unnormalized chunks for STAC-Single / ActProbe)
      * ``dit_first``, ``dit_mean``, ``dit_last`` (D, 1024) float16 (action-expert hidden states)
      * ``auxiliary__observation_state_history`` (D, 240) float32 (4 causal slots x 60, active 14 dims/slot)
      * ``franka_state_history``        (D, 96) float32 (4 causal slots x full 24-D Franka proprio)
      * ``executed_actions_raw``        (T, 7) float32
      * ``executed_actions``            (D, 18) float32 (causal over replan window)
      * ``executed_actions_w16``        (D, 18) float32 (causal over fixed 16-step = 0.80 s window)
  - ``subtasks/{rollout_id}.json``:
      * ``goal_specs`` (deterministic BDDL atoms + zero-shot VLM yes/no questions)
      * ``recovery_observations`` (exact contact grasps + BDDL goal predicates + task_success)
      * ``inference_records``, ``segments``, ``video_frame_environment_steps``
  - ``manifest.jsonl``: one atomic JSON record appended per completed rollout.

Also provides ``--mode build-bundle`` to merge shard manifests into a single
``bundle/perception_index.json`` + ``bundle/perception_features.npz`` (optionally
encoding frozen SigLIP visual embeddings with ``--with-siglip``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any

import numpy as np

from . import libero_specs as lspec


DEFAULT_LIBERO_ROOT = Path("/gs/fs/tga-shinoda/felid/RoboCerebra/LIBERO")
DEFAULT_CHECKPOINTS: dict[str, str] = {
    "pi0": "lerobot/pi0_libero_finetuned_v044",
    "pi05": "lerobot/pi05_libero_finetuned_v044",
}
DEFAULT_PALIGEMMA_SNAPSHOT = Path(
    "/gs/bs/tga-shinoda/felid/hf_home/hub/models--google--paligemma-3b-pt-224/"
    "snapshots/35e4f46485b4d07967e7e9935bc3786aad50687c"
)
DEFAULT_SIGLIP_WEIGHTS = Path(
    "/gs/bs/tga-shinoda/felid/hf_home/hub/models--lerobot--pi0_libero_finetuned_v044/"
    "snapshots/45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f/model.safetensors"
)

ACTIVE_STATE_SLOTS = 4
ACTIVE_STATE_STRIDE = 60
ACTIVE_STATE_DIMS = 14
FRANKA_SLOT_DIMS = 24
LIBERO_DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


# ---------------------------------------------------------------------------
# Pure deterministic feature & serialization helpers (tested without GPU/sim)
# ---------------------------------------------------------------------------


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternion to 3-D axis-angle vector (exact robosuite convention)."""
    q = np.asarray(quat, dtype=np.float64).reshape(-1)
    if q.shape[0] != 4:
        raise ValueError(f"Expected 4-element quaternion, got shape {q.shape}")
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if math.isclose(den, 0.0, abs_tol=1e-12):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(w)) / den).astype(np.float32)


def build_policy_state_8(obs: dict[str, Any]) -> np.ndarray:
    """Build standard 8-D LIBERO policy state: eef_pos(3) + axisangle(3) + gripper_qpos(2)."""
    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3)
    axis = quat2axisangle(obs["robot0_eef_quat"])
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2)
    return np.concatenate([eef_pos, axis, grip], axis=0).astype(np.float32)


def build_franka_proprio_slot(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Extract strictly physical, non-privileged Franka proprioception at one step.

    Returns:
      - ``slot_14`` (14,) float32: ``eef_pos(3), axisangle(3), gripper_qpos(2),
        gripper_qvel(2), joint_pos[1, 3, 5, 6](4)`` — maps into the 4x14=56 active
        channels of ``state_history (D, 240)``.
      - ``full_24`` (24,) float32: ``eef_pos(3), axisangle(3), gripper_qpos(2),
        gripper_qvel(2), joint_pos(7), joint_vel(7)``.
    """
    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3)
    axis = quat2axisangle(obs["robot0_eef_quat"])
    g_qpos = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2)
    g_qvel = np.asarray(
        obs.get("robot0_gripper_qvel", np.zeros(2, dtype=np.float32)), dtype=np.float32
    ).reshape(2)
    j_pos = np.asarray(
        obs.get("robot0_joint_pos", np.zeros(7, dtype=np.float32)), dtype=np.float32
    ).reshape(7)
    j_vel = np.asarray(
        obs.get("robot0_joint_vel", np.zeros(7, dtype=np.float32)), dtype=np.float32
    ).reshape(7)
    slot_14 = np.concatenate(
        [eef_pos, axis, g_qpos, g_qvel, j_pos[[1, 3, 5, 6]]], axis=0
    ).astype(np.float32)
    full_24 = np.concatenate(
        [eef_pos, axis, g_qpos, g_qvel, j_pos, j_vel], axis=0
    ).astype(np.float32)
    return slot_14, full_24


def pack_state_history_240(history_slots_14: list[np.ndarray], step: int) -> np.ndarray:
    """Pack causal 4-slot proprio history ``[t-6, t-4, t-2, t]`` into ``(240,)`` float32."""
    if not history_slots_14:
        return np.zeros(ACTIVE_STATE_SLOTS * ACTIVE_STATE_STRIDE, dtype=np.float32)
    out = np.zeros((ACTIVE_STATE_SLOTS, ACTIVE_STATE_STRIDE), dtype=np.float32)
    max_idx = len(history_slots_14) - 1
    for slot_idx, lag in enumerate((6, 4, 2, 0)):
        idx = min(max_idx, max(0, int(step) - lag))
        out[slot_idx, :ACTIVE_STATE_DIMS] = history_slots_14[idx]
    return out.reshape(-1)


def pack_franka_history_96(history_full_24: list[np.ndarray], step: int) -> np.ndarray:
    """Pack full causal 4-slot 24-D Franka proprio ``[t-6, t-4, t-2, t]`` into ``(96,)`` float32."""
    if not history_full_24:
        return np.zeros(ACTIVE_STATE_SLOTS * FRANKA_SLOT_DIMS, dtype=np.float32)
    out = np.zeros((ACTIVE_STATE_SLOTS, FRANKA_SLOT_DIMS), dtype=np.float32)
    max_idx = len(history_full_24) - 1
    for slot_idx, lag in enumerate((6, 4, 2, 0)):
        idx = min(max_idx, max(0, int(step) - lag))
        out[slot_idx] = history_full_24[idx]
    return out.reshape(-1)


def summarize_libero_executed_actions(
    actions_raw: np.ndarray,
    decision_steps: np.ndarray,
    window: int,
) -> np.ndarray:
    """Strictly causal 18-D summary of executed 7-D LIBERO actions over ``[max(0, t - window), t)``.

    Layout mirrors RoboCasa's 18-D ``executed_actions``:
      - ``[0:5]``   gripper command: mean, min, max, last, delta
      - ``[5:9]``   EEF position delta: mean(3), mean L2 norm(1)
      - ``[9:13]``  EEF rotation delta: mean(3), mean L2 norm(1)
      - ``[13:18]`` tabletop execution stats: EEF pos std(3), sum |delta grip|(1), full action norm mean(1)
    """
    raw = np.asarray(actions_raw, dtype=np.float32)
    steps = np.asarray(decision_steps, dtype=int)
    out = np.zeros((len(steps), 18), dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] < 7 or len(raw) == 0:
        return out
    w = max(1, int(window))
    for i, t in enumerate(steps):
        end = min(len(raw), int(t))
        if end <= 0:
            continue
        start = max(0, end - w)
        seg = raw[start:end]
        if len(seg) == 0:
            continue
        ep = seg[:, 0:3]
        er = seg[:, 3:6]
        g = seg[:, 6]
        out[i, 0] = float(g.mean())
        out[i, 1] = float(g.min())
        out[i, 2] = float(g.max())
        out[i, 3] = float(g[-1])
        out[i, 4] = float(g[-1] - g[0])
        out[i, 5:8] = ep.mean(axis=0)
        out[i, 8] = float(np.linalg.norm(ep, axis=1).mean())
        out[i, 9:12] = er.mean(axis=0)
        out[i, 12] = float(np.linalg.norm(er, axis=1).mean())
        out[i, 13:16] = ep.std(axis=0)
        out[i, 16] = float(np.abs(np.diff(g)).sum()) if len(g) > 1 else 0.0
        out[i, 17] = float(np.linalg.norm(seg[:, :7], axis=1).mean())
    return out


def summarize_action_chunks(chunks: np.ndarray) -> np.ndarray:
    """Summarize predicted action chunks ``(D, H, A)`` into ``(D, 3 * A)`` float32."""
    c = np.asarray(chunks, dtype=np.float32)
    return np.concatenate([c.mean(axis=1), c.std(axis=1), c[:, -1, :] - c[:, 0, :]], axis=1)


def compress_recovery_observations(
    step_values: list[tuple[int, dict[str, bool]]],
) -> list[dict[str, Any]]:
    """Compress per-step predicate snapshots into RoboCasa's sparse change-point list.

    Always keeps the first entry (step 0) and any step where any predicate flips.
    Compatible with ``analyze_recovery_pilot6.expand_recovery_series``.
    """
    if not step_values:
        return []
    out: list[dict[str, Any]] = []
    prev: dict[str, bool] | None = None
    for step, vals in step_values:
        clean = {str(k): bool(v) for k, v in sorted(vals.items())}
        if prev is None or clean != prev:
            out.append({"environment_step": int(step), "values": clean})
            prev = clean
    return out


def build_subgoal_stage_id(
    pred_values: dict[str, bool],
    goal_specs: list[dict[str, Any]],
) -> str:
    """Deterministic progress stage ID from current BDDL goal satisfaction count."""
    n_total = len(goal_specs)
    n_done = sum(1 for spec in goal_specs if bool(pred_values.get(spec["predicate_id"], False)))
    if n_total > 0 and n_done >= n_total:
        return "complete"
    return f"subgoal_{n_done}_of_{n_total}"


def build_segments_from_step_stages(step_stages: list[tuple[int, str]]) -> list[dict[str, Any]]:
    """Build contiguous ``[{subtask_id, start_step, end_step}]`` segments from per-step stages."""
    if not step_stages:
        return []
    segments: list[dict[str, Any]] = []
    cur_stage = step_stages[0][1]
    cur_start = int(step_stages[0][0])
    last_step = cur_start
    for step, st in step_stages[1:]:
        s = int(step)
        if st != cur_stage:
            segments.append({"subtask_id": cur_stage, "start_step": cur_start, "end_step": s})
            cur_stage = st
            cur_start = s
        last_step = s
    segments.append({"subtask_id": cur_stage, "start_step": cur_start, "end_step": last_step})
    return segments


def make_rollout_id(task_idx: int, init_idx: int, task_name: str, model_family: str = "pi0") -> str:
    short = lspec.LIBERO10_SHORT_NAMES.get(task_name, f"Task{task_idx:02d}")
    return f"libero10_{model_family}_t{int(task_idx):02d}_s{int(init_idx):02d}_{short}"


def write_libero_config(libero_root: Path, config_dir: Path) -> Path:
    """Write a valid LIBERO ``config.yaml`` pointing to ``libero_root/libero/libero``."""
    base = libero_root / "libero" / "libero"
    if not (base / "bddl_files").is_dir():
        raise FileNotFoundError(f"LIBERO bddl_files directory not found under {base}")
    config_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = config_dir / "config.yaml"
    cfg_text = (
        f"benchmark_root: {base}\n"
        f"bddl_files: {base / 'bddl_files'}\n"
        f"init_states: {base / 'init_files'}\n"
        f"datasets: {base / 'datasets'}\n"
        f"assets: {base / 'assets'}\n"
    )
    cfg_path.write_text(cfg_text)
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    return cfg_path


def _write_rgb_video(video_path: Path, frames_rgb: list[np.ndarray], fps: int = 20) -> None:
    """Write upright RGB uint8 frames to MP4 atomically (imageio H.264 with cv2 fallback)."""
    video_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = video_path.with_name(video_path.stem + ".tmp.mp4")
    if tmp_path.exists():
        tmp_path.unlink()
    try:
        import imageio.v2 as imageio

        with imageio.get_writer(
            str(tmp_path),
            fps=int(fps),
            codec="libx264",
            quality=7,
            macro_block_size=16,
            ffmpeg_log_level="error",
        ) as writer:
            for frame in frames_rgb:
                writer.append_data(np.ascontiguousarray(frame, dtype=np.uint8))
    except Exception:
        import cv2

        h, w, _ = frames_rgb[0].shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_path), fourcc, float(fps), (w, h))
        try:
            for frame in frames_rgb:
                writer.write(cv2.cvtColor(np.ascontiguousarray(frame, dtype=np.uint8), cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
    tmp_path.replace(video_path)


# ---------------------------------------------------------------------------
# LeRobot pi0 / pi05 runtime loader & hidden-state hook
# ---------------------------------------------------------------------------


def _patch_torch_load_weights_only_false() -> None:
    """Patch torch.load so LIBERO init_states pickle files load under PyTorch >= 2.6."""
    import torch

    if getattr(torch.load, "_libero_weights_only_patched", False):
        return
    orig_load = torch.load

    def _wrapped(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    _wrapped._libero_weights_only_patched = True  # type: ignore[attr-defined]
    torch.load = _wrapped


def _move_to_device(obj: Any, device) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device) for v in obj)
    return obj


def _find_action_out_proj(policy) -> Any:
    """Locate the action-expert output projection linear layer for hidden-state capture."""
    candidates = [
        getattr(getattr(policy, "model", None), "action_out_proj", None),
        getattr(policy, "action_out_proj", None),
    ]
    for mod in candidates:
        if mod is not None:
            return mod
    for name, mod in policy.named_modules():
        if name.endswith("action_out_proj"):
            return mod
    raise RuntimeError(f"Could not find action_out_proj module on {type(policy).__name__}")


def load_lerobot_policy(
    model_family: str,
    checkpoint: str,
    device_str: str = "cuda",
    *,
    disable_compile: bool = False,
) -> dict[str, Any]:
    """Load LeRobot ``pi0`` or ``pi05`` policy, processors, and ``action_out_proj`` hook."""
    import torch
    from lerobot.policies.factory import make_pre_post_processors

    family = str(model_family).strip().lower()
    if family == "pi0":
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy as PolicyCls
    elif family == "pi05":
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy as PolicyCls
    else:
        raise ValueError(f"Unsupported model_family={model_family!r}; expected 'pi0' or 'pi05'")

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    t0 = time.time()
    policy = PolicyCls.from_pretrained(checkpoint)
    policy = policy.to(device).eval()

    if disable_compile and hasattr(policy, "model") and hasattr(policy.model, "sample_actions"):
        orig_sa = getattr(policy.model.sample_actions, "_orig_mod", None)
        if orig_sa is not None:
            policy.model.sample_actions = orig_sa
            print("Disabled torch.compile wrapper on sample_actions (--no-compile)")

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=checkpoint,
    )

    hook_buf: dict[str, np.ndarray | None] = {"last_hidden": None}
    action_proj = _find_action_out_proj(policy)

    def _capture_hook(_module, inputs, _output):
        if inputs and isinstance(inputs[0], torch.Tensor):
            # Capture the final denoising step input (1, H, D_expert) as float32 on CPU
            hook_buf["last_hidden"] = inputs[0].detach().float().cpu().numpy()

    hook_handle = action_proj.register_forward_hook(_capture_hook)

    input_features = dict(getattr(policy.config, "input_features", {}) or {})
    chunk_size = int(getattr(policy.config, "chunk_size", 50))
    print(
        f"Loaded {family} checkpoint={checkpoint} on {device} in {time.time() - t0:.1f}s "
        f"(chunk_size={chunk_size}, inputs={sorted(input_features.keys())})"
    )
    return {
        "family": family,
        "checkpoint": checkpoint,
        "device": device,
        "policy": policy,
        "preprocessor": preprocessor,
        "postprocessor": postprocessor,
        "input_features": input_features,
        "chunk_size": chunk_size,
        "hook_buf": hook_buf,
        "hook_handle": hook_handle,
    }


def _build_lerobot_raw_batch(
    runtime: dict[str, Any],
    full_img_rgb: np.ndarray,
    wrist_img_rgb: np.ndarray,
    state_8: np.ndarray,
    task_language: str,
) -> dict[str, Any]:
    """Build unbatched float32 [0, 1] CHW observation dict for LeRobot pi0/pi05 preprocessor."""
    import torch

    def _to_chw_float01(img: np.ndarray) -> torch.Tensor:
        arr = np.ascontiguousarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    t_full = _to_chw_float01(full_img_rgb)
    t_wrist = _to_chw_float01(wrist_img_rgb)
    t_state = torch.from_numpy(np.ascontiguousarray(state_8, dtype=np.float32))

    batch: dict[str, Any] = {"task": str(task_language).strip()}
    visual_keys: list[str] = []
    state_keys: list[str] = []

    for feat_name, feat_spec in runtime["input_features"].items():
        if ".images." in feat_name and "empty_camera_" in feat_name:
            shape = getattr(feat_spec, "shape", None)
            if shape is None and isinstance(feat_spec, dict):
                shape = feat_spec.get("shape")
            shape_t = tuple(int(d) for d in shape) if shape is not None else tuple(t_full.shape)
            batch[feat_name] = torch.zeros(shape_t, dtype=torch.float32)
        elif ".images." in feat_name:
            visual_keys.append(feat_name)
        elif feat_name.startswith("observation.state") or feat_name.endswith(".state"):
            state_keys.append(feat_name)

    if not visual_keys:
        visual_keys = ["observation.images.image", "observation.images.image2"]
    if not state_keys:
        state_keys = ["observation.state"]

    sources = [t_full, t_wrist]
    for idx, k in enumerate(visual_keys):
        batch[k] = sources[idx] if idx < len(sources) else sources[-1]
    for k in state_keys:
        batch[k] = t_state
    return batch


def predict_chunk_and_hidden(
    runtime: dict[str, Any],
    full_img_rgb: np.ndarray,
    wrist_img_rgb: np.ndarray,
    state_8: np.ndarray,
    task_language: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run one policy chunk inference and return ``(chunk (H, 7), dit_first, dit_mean, dit_last)``."""
    import torch

    raw_batch = _build_lerobot_raw_batch(runtime, full_img_rgb, wrist_img_rgb, state_8, task_language)
    proc_batch = _move_to_device(runtime["preprocessor"](raw_batch), runtime["device"])

    runtime["hook_buf"]["last_hidden"] = None
    with torch.inference_mode():
        chunk_t = runtime["policy"].predict_action_chunk(proc_batch)

    if chunk_t.ndim == 2:
        chunk_t = chunk_t.unsqueeze(0)
    horizon = int(chunk_t.shape[1])
    post = runtime["postprocessor"]
    steps_np = []
    for k in range(horizon):
        out_k = post(chunk_t[:, k])
        if isinstance(out_k, dict):
            out_k = out_k.get("action", next(iter(out_k.values())))
        a_k = out_k.detach().cpu().float().numpy().reshape(-1)
        steps_np.append(a_k)
    chunk_np = np.stack(steps_np, axis=0).astype(np.float32)

    h = runtime["hook_buf"]["last_hidden"]
    if h is None:
        raise RuntimeError(
            "action_out_proj forward hook did not fire during predict_action_chunk! "
            "Check torch.compile / module path."
        )
    # h has shape (1, H, D) or (H, D)
    if h.ndim == 3:
        h2 = h[0]
    elif h.ndim == 2:
        h2 = h
    else:
        raise RuntimeError(f"Unexpected action_out_proj input shape: {h.shape}")
    dit_first = h2[0].astype(np.float16)
    dit_mean = h2.mean(axis=0).astype(np.float16)
    dit_last = h2[-1].astype(np.float16)
    return chunk_np, dit_first, dit_mean, dit_last


# ---------------------------------------------------------------------------
# Environment predicate & image helpers
# ---------------------------------------------------------------------------


def _orient_libero_images(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return upright (full_rgb, wrist_rgb) uint8 (256, 256, 3) images."""
    full = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1], dtype=np.uint8)
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1], dtype=np.uint8)
    return full, wrist


def _evaluate_libero_predicates(
    env,
    goal_specs: list[dict[str, Any]],
) -> dict[str, bool]:
    """Evaluate exact contact grasps + BDDL goal predicates + task_success live."""
    sim_env = env.env
    gripper = sim_env.robots[0].gripper
    vals: dict[str, bool] = {}

    any_grasped = False
    for obj_name in sorted(sim_env.objects_dict.keys()):
        g = bool(sim_env._check_grasp(gripper, sim_env.objects_dict[obj_name]))
        vals[f"{obj_name}_grasped"] = g
        if g:
            any_grasped = True
    vals["any_object_grasped"] = any_grasped

    for spec in goal_specs:
        vals[spec["predicate_id"]] = bool(sim_env._eval_predicate(spec["bddl_atom"]))

    # Standard upstream LIBERO BDDLBaseDomain._check_success() is the conjunction of all
    # goal_state atoms. Using _eval_predicate directly avoids RoboCerebra's customized
    # _check_success(monitor_dict) signature on Kitchen/Study environments.
    vals["task_success"] = bool(goal_specs) and all(
        vals[spec["predicate_id"]] for spec in goal_specs
    )
    return vals


# ---------------------------------------------------------------------------
# Collection loop
# ---------------------------------------------------------------------------


def _load_completed_rollout_ids(manifest_path: Path) -> set[str]:
    done: set[str] = set()
    if not manifest_path.is_file():
        return done
    base = manifest_path.parent
    for line in manifest_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = row.get("rollout_id")
        if not rid:
            continue
        if (
            (base / row["video_path"]).is_file()
            and (base / row["tensor_path"]).is_file()
            and (base / row["subtask_trace_path"]).is_file()
        ):
            done.add(str(rid))
    return done


def collect_rollouts(args: argparse.Namespace) -> None:
    libero_root = Path(args.libero_root)
    if str(libero_root) not in sys.path:
        sys.path.insert(0, str(libero_root))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "videos").mkdir(exist_ok=True)
    (out_dir / "rollouts").mkdir(exist_ok=True)
    (out_dir / "subtasks").mkdir(exist_ok=True)

    cfg_dir = out_dir / ".libero_cfg"
    write_libero_config(libero_root, cfg_dir)
    _patch_torch_load_weights_only_false()

    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    checkpoint = args.checkpoint or DEFAULT_CHECKPOINTS[args.model_family]
    runtime = load_lerobot_policy(
        args.model_family,
        checkpoint,
        device_str=args.device,
        disable_compile=bool(args.no_compile),
    )

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    task_indices = [int(x) for x in args.task_indices]
    for ti in task_indices:
        if ti < 0 or ti >= suite.n_tasks:
            raise ValueError(f"Invalid task index {ti}; valid range is 0..{suite.n_tasks - 1}")

    manifest_path = out_dir / "manifest.jsonl"
    completed_ids = _load_completed_rollout_ids(manifest_path) if args.resume else set()
    if completed_ids:
        print(f"Resuming: found {len(completed_ids)} already-completed rollouts in {manifest_path}")

    replan_steps = int(args.replan_steps)
    max_steps = int(args.max_steps)
    wait_steps = int(args.wait_steps)
    video_stride = max(1, int(args.video_stride))

    t_all = time.time()
    n_run = 0
    n_succ = 0
    task_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    try:
        for task_idx in task_indices:
            task = suite.get_task(task_idx)
            task_name = str(task.name)
            task_lang = str(task.language)
            bddl_file = suite.get_task_bddl_file_path(task_idx)
            init_states = suite.get_task_init_states(task_idx)
            n_init_states = len(init_states)
            n_eps = int(args.num_rollouts)

            # Check if every rollout for this task is already complete before creating MuJoCo env
            pending_inits = []
            for init_idx in range(n_eps):
                rid = make_rollout_id(task_idx, init_idx, task_name, args.model_family)
                if rid not in completed_ids:
                    pending_inits.append(init_idx)
            if not pending_inits:
                print(f"[Task {task_idx}] {task_name}: all {n_eps} rollouts already complete, skipping.")
                continue

            print(
                f"\n=== [Task {task_idx}] {lspec.LIBERO10_SHORT_NAMES.get(task_name, task_name)} "
                f"| {len(pending_inits)}/{n_eps} pending | lang={task_lang!r} ==="
            )
            env = OffScreenRenderEnv(
                bddl_file_name=bddl_file,
                camera_heights=256,
                camera_widths=256,
            )
            try:
                goal_specs = lspec.extract_goal_specs(
                    env.env.parsed_problem["goal_state"], task_instruction=task_lang
                )

                for init_idx in pending_inits:
                    rid = make_rollout_id(task_idx, init_idx, task_name, args.model_family)
                    t_ep = time.time()

                    import torch

                    torch.manual_seed(1000 * int(task_idx) + int(init_idx))
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(1000 * int(task_idx) + int(init_idx))

                    env.seed(0)
                    env.reset()
                    official_init_idx = int(init_idx) % n_init_states
                    repeat_idx = int(init_idx) // n_init_states
                    obs = env.set_init_state(init_states[official_init_idx])

                    # Official LIBERO settling period
                    for _ in range(wait_steps):
                        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

                    reset_fn = getattr(runtime["policy"], "reset", None)
                    if callable(reset_fn):
                        reset_fn()

                    # Step 0 state, predicates, and frame
                    full_rgb, wrist_rgb = _orient_libero_images(obs)
                    slot_14, full_24 = build_franka_proprio_slot(obs)
                    slots_14_hist: list[np.ndarray] = [slot_14]
                    full_24_hist: list[np.ndarray] = [full_24]

                    preds_0 = _evaluate_libero_predicates(env, goal_specs)
                    step_pred_log: list[tuple[int, dict[str, bool]]] = [(0, preds_0)]
                    step_stage_log: list[tuple[int, str]] = [
                        (0, build_subgoal_stage_id(preds_0, goal_specs))
                    ]

                    video_frames: list[np.ndarray] = [np.concatenate([full_rgb, wrist_rgb], axis=1)]
                    video_frame_steps: list[int] = [0]

                    dec_steps_list: list[int] = []
                    inf_records: list[dict[str, Any]] = []
                    chunks_list: list[np.ndarray] = []
                    dit_first_list: list[np.ndarray] = []
                    dit_mean_list: list[np.ndarray] = []
                    dit_last_list: list[np.ndarray] = []
                    state_hist_list: list[np.ndarray] = []
                    franka_hist_list: list[np.ndarray] = []
                    exec_actions_raw: list[np.ndarray] = []

                    step = 0
                    success = bool(preds_0["task_success"])
                    grasped_steps = 1 if preds_0["any_object_grasped"] else 0

                    while step < max_steps and not success:
                        cur_preds = step_pred_log[-1][1]
                        cur_stage = step_stage_log[-1][1]
                        state_8 = build_policy_state_8(obs)

                        chunk_np, dit_first, dit_mean, dit_last = predict_chunk_and_hidden(
                            runtime, full_rgb, wrist_rgb, state_8, task_lang
                        )

                        dec_idx = len(dec_steps_list)
                        dec_steps_list.append(step)
                        inf_records.append(
                            {
                                "decision_index": dec_idx,
                                "environment_step": int(step),
                                "subtask_id": cur_stage,
                            }
                        )
                        chunks_list.append(chunk_np)
                        dit_first_list.append(dit_first)
                        dit_mean_list.append(dit_mean)
                        dit_last_list.append(dit_last)
                        state_hist_list.append(pack_state_history_240(slots_14_hist, step))
                        franka_hist_list.append(pack_franka_history_96(full_24_hist, step))

                        n_exec = min(replan_steps, len(chunk_np), max_steps - step)
                        for k in range(n_exec):
                            act = chunk_np[k].astype(np.float32)
                            exec_actions_raw.append(act)
                            obs, _, _done, _info = env.step(act.tolist())
                            step += 1

                            full_rgb, wrist_rgb = _orient_libero_images(obs)
                            s14, f24 = build_franka_proprio_slot(obs)
                            slots_14_hist.append(s14)
                            full_24_hist.append(f24)

                            p_now = _evaluate_libero_predicates(env, goal_specs)
                            step_pred_log.append((step, p_now))
                            step_stage_log.append((step, build_subgoal_stage_id(p_now, goal_specs)))
                            if p_now["any_object_grasped"]:
                                grasped_steps += 1

                            success = bool(p_now["task_success"])
                            record_frame = (
                                (step % video_stride == 0)
                                or (step % replan_steps == 0)
                                or success
                                or (step >= max_steps)
                            )
                            if record_frame and video_frame_steps[-1] != step:
                                video_frames.append(np.concatenate([full_rgb, wrist_rgb], axis=1))
                                video_frame_steps.append(step)

                            if success or step >= max_steps:
                                break

                    dec_steps_arr = np.asarray(dec_steps_list, dtype=np.int32)
                    chunks_arr = np.stack(chunks_list, axis=0).astype(np.float32)
                    raw_act_arr = (
                        np.stack(exec_actions_raw, axis=0).astype(np.float32)
                        if exec_actions_raw
                        else np.zeros((0, 7), dtype=np.float32)
                    )
                    exec_replan = summarize_libero_executed_actions(raw_act_arr, dec_steps_arr, replan_steps)
                    exec_w16 = summarize_libero_executed_actions(raw_act_arr, dec_steps_arr, 16)

                    rel_video = f"videos/video--{rid}.mp4"
                    rel_npz = f"rollouts/{rid}.npz"
                    rel_trace = f"subtasks/{rid}.json"

                    _write_rgb_video(out_dir / rel_video, video_frames, fps=20)

                    tmp_npz = out_dir / f"rollouts/{rid}.tmp.npz"
                    np.savez_compressed(
                        tmp_npz,
                        inference_environment_steps=dec_steps_arr,
                        policy_action_chunks=chunks_arr,
                        dit_first=np.stack(dit_first_list, axis=0).astype(np.float16),
                        dit_mean=np.stack(dit_mean_list, axis=0).astype(np.float16),
                        dit_last=np.stack(dit_last_list, axis=0).astype(np.float16),
                        auxiliary__observation_state_history=np.stack(state_hist_list, axis=0).astype(
                            np.float32
                        ),
                        franka_state_history=np.stack(franka_hist_list, axis=0).astype(np.float32),
                        executed_actions_raw=raw_act_arr,
                        executed_actions=exec_replan,
                        executed_actions_w16=exec_w16,
                    )
                    tmp_npz.replace(out_dir / rel_npz)

                    rec_obs = compress_recovery_observations(step_pred_log)
                    segments = build_segments_from_step_stages(step_stage_log)
                    final_preds = step_pred_log[-1][1]
                    goal_final = {
                        spec["predicate_id"]: bool(final_preds.get(spec["predicate_id"], False))
                        for spec in goal_specs
                    }

                    trace_payload = {
                        "rollout_id": rid,
                        "benchmark": "libero_10",
                        "task_idx": int(task_idx),
                        "task_name": task_name,
                        "task_short_name": lspec.LIBERO10_SHORT_NAMES.get(task_name, task_name),
                        "task_instruction": task_lang,
                        "model_family": args.model_family,
                        "checkpoint": checkpoint,
                        "init_state_idx": int(init_idx),
                        "official_init_state_idx": official_init_idx,
                        "repeat_idx": repeat_idx,
                        "replan_steps": replan_steps,
                        "horizon": max_steps,
                        "num_environment_steps": int(step),
                        "success": bool(success),
                        "goal_specs": goal_specs,
                        "inference_records": inf_records,
                        "segments": segments,
                        "video_frame_environment_steps": video_frame_steps,
                        "recovery_observations": rec_obs,
                    }
                    tmp_trace = out_dir / f"subtasks/{rid}.tmp.json"
                    tmp_trace.write_text(json.dumps(trace_payload) + "\n")
                    tmp_trace.replace(out_dir / rel_trace)

                    elapsed = time.time() - t_ep
                    manifest_row = {
                        "rollout_id": rid,
                        "benchmark": "libero_10",
                        "task_idx": int(task_idx),
                        "task_name": task_name,
                        "task_short_name": lspec.LIBERO10_SHORT_NAMES.get(task_name, task_name),
                        "task_instruction": task_lang,
                        "model_family": args.model_family,
                        "checkpoint": checkpoint,
                        "environment_seed": int(init_idx),
                        "official_init_state_idx": official_init_idx,
                        "repeat_idx": repeat_idx,
                        "failed": not bool(success),
                        "success": bool(success),
                        "rollout_horizon": max_steps,
                        "num_environment_steps": int(step),
                        "replan_steps": replan_steps,
                        "num_decisions": len(dec_steps_list),
                        "grasped_steps": int(grasped_steps),
                        "goal_satisfied_final": goal_final,
                        "video_path": rel_video,
                        "subtask_trace_path": rel_trace,
                        "tensor_path": rel_npz,
                        "safe_feature_path": rel_npz,
                        "action_path": rel_npz,
                        "elapsed_sec": round(float(elapsed), 2),
                    }
                    with manifest_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(manifest_row) + "\n")
                        mf.flush()

                    n_run += 1
                    n_succ += int(success)
                    task_stats[task_name][0] += int(success)
                    task_stats[task_name][1] += 1
                    print(
                        f"  [{rid}] {'SUCCESS' if success else 'FAIL   '} | "
                        f"steps={step:3d}/{max_steps} dec={len(dec_steps_list):3d} "
                        f"grasped={grasped_steps:3d} goals={list(goal_final.values())} "
                        f"({elapsed:.1f}s) [running SR: {n_succ}/{n_run} = {100.0*n_succ/n_run:.1f}%]"
                    )
            finally:
                env.close()
    finally:
        runtime["hook_handle"].remove()

    print(
        f"\nShard complete: {n_run} rollouts collected ({n_succ} S / {n_run - n_succ} F, "
        f"SR={100.0 * n_succ / max(1, n_run):.1f}%) in {time.time() - t_all:.1f}s -> {out_dir}"
    )


# ---------------------------------------------------------------------------
# Bundle builder (merges shards -> perception_index.json + perception_features.npz)
# ---------------------------------------------------------------------------


def _expand_recovery_series(history: list[dict[str, Any]], num_steps: int, predicate: str) -> np.ndarray:
    arr = np.zeros(int(num_steps) + 1, dtype=bool)
    for idx, item in enumerate(history):
        start = int(item["environment_step"])
        end = int(history[idx + 1]["environment_step"]) if idx + 1 < len(history) else int(num_steps) + 1
        arr[start:end] = bool(item["values"].get(predicate, False))
    return arr


def _causal_frame_indices(decision_steps: np.ndarray, video_frame_steps: list[int]) -> np.ndarray:
    if not video_frame_steps:
        raise ValueError("video_frame_environment_steps is empty")
    fsteps = np.asarray(video_frame_steps, dtype=int)
    indices = np.empty(len(decision_steps), dtype=int)
    for i, t in enumerate(decision_steps):
        pos = int(np.searchsorted(fsteps, int(t), side="right")) - 1
        indices[i] = max(0, pos)
    return indices


def _encode_libero_video_siglip(
    video_path: Path,
    frame_indices: np.ndarray,
    model,
    device,
    dtype,
    image_size: int = 224,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode side-by-side 2-camera video into ``siglip_2cam (D, 2, H)`` and ``siglip_3cam (D, 3, H)``.

    ``siglip_3cam`` stores ``[agentview, agentview, wrist]`` so index 2 is always the wrist view,
    matching RoboCasa's ``siglip_3cam[:, 2, :]`` convention.
    """
    import cv2
    import torch

    def _prep(img_rgb: np.ndarray) -> np.ndarray:
        resized = cv2.resize(img_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        return np.transpose(arr, (2, 0, 1))

    needed = set(int(x) for x in frame_indices)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    decoded: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in needed:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                w = rgb.shape[1]
                half = w // 2
                decoded[idx] = (_prep(rgb[:, :half]), _prep(rgb[:, half:]))
            idx += 1
    finally:
        cap.release()

    missing = needed - set(decoded)
    if missing:
        raise RuntimeError(f"Video {video_path} missing requested frames: {sorted(missing)[:5]}")

    unique_sorted = sorted(needed)
    flat_imgs = []
    for fidx in unique_sorted:
        flat_imgs.extend(decoded[fidx])
    flat_arr = np.stack(flat_imgs, axis=0)  # (2*U, 3, H, W)

    emb_chunks = []
    with torch.no_grad():
        for start in range(0, len(flat_arr), batch_size):
            batch = torch.from_numpy(flat_arr[start : start + batch_size]).to(device=device, dtype=dtype)
            vec = model(pixel_values=batch).last_hidden_state.mean(dim=1)
            emb_chunks.append(vec.float().cpu().numpy().astype(np.float16))
    per_unique = np.concatenate(emb_chunks, axis=0).reshape(len(unique_sorted), 2, -1)
    u_map = {fidx: i for i, fidx in enumerate(unique_sorted)}
    s2 = np.stack([per_unique[u_map[int(fidx)]] for fidx in frame_indices], axis=0)
    # Channel 0: agentview, Channel 1: agentview, Channel 2: wrist (matches RoboCasa wrist=2)
    s3 = np.stack([s2[:, 0, :], s2[:, 0, :], s2[:, 1, :]], axis=1)
    return s2, s3


def build_bundle(
    run_roots: list[Path],
    output_dir: Path,
    *,
    with_siglip: bool = False,
    vision_snapshot: Path | None = None,
    vision_weights: Path | None = None,
    batch_size: int = 128,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Merge shard manifests into a verified ``perception_index.json`` + ``perception_features.npz``."""
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"Bundle directory already exists (pass --overwrite to replace): {output_dir}")

    manifest_paths: list[Path] = []
    for r in run_roots:
        if (r / "manifest.jsonl").is_file():
            manifest_paths.append(r / "manifest.jsonl")
        else:
            manifest_paths.extend(sorted(r.glob("shard*/manifest.jsonl")))
    if not manifest_paths:
        raise FileNotFoundError(f"No manifest.jsonl found under {[str(r) for r in run_roots]}")

    model = None
    image_size = 224
    dtype = None
    device = None
    if with_siglip:
        import torch
        from scripts.xr1_lead_time.extract_perception_features import load_siglip_vision_tower

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        snap = vision_snapshot or DEFAULT_PALIGEMMA_SNAPSHOT
        wts = vision_weights or DEFAULT_SIGLIP_WEIGHTS
        model, image_size, dtype = load_siglip_vision_tower(snap, device, vision_weights=wts)

    episodes_meta: list[dict[str, Any]] = []
    dit_first_list: list[np.ndarray] = []
    dit_mean_list: list[np.ndarray] = []
    dit_last_list: list[np.ndarray] = []
    state_list: list[np.ndarray] = []
    franka_list: list[np.ndarray] = []
    chunk_sum_list: list[np.ndarray] = []
    exec_act_list: list[np.ndarray] = []
    exec_act_w16_list: list[np.ndarray] = []
    siglip2_list: list[np.ndarray] = []
    siglip3_list: list[np.ndarray] = []

    seen_ids: set[str] = set()
    input_hashes: dict[str, str] = {}
    offset = 0
    t0 = time.time()

    per_task_counts: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "succ": 0, "fail": 0, "steps_succ": [], "steps_fail": [], "grasped": []}
    )

    for mp in sorted(manifest_paths):
        base = mp.parent
        input_hashes[str(mp)] = hashlib.sha256(mp.read_bytes()).hexdigest()
        rows = [json.loads(line) for line in mp.read_text().splitlines() if line.strip()]
        for row in rows:
            rid = str(row["rollout_id"])
            if rid in seen_ids:
                raise ValueError(f"Duplicate rollout_id across manifests: {rid}")
            seen_ids.add(rid)

            video_file = base / row["video_path"]
            tensor_file = base / row["tensor_path"]
            trace_file = base / row["subtask_trace_path"]
            for p_chk in (video_file, tensor_file, trace_file):
                if not p_chk.is_file():
                    raise FileNotFoundError(f"Missing artifact for {rid}: {p_chk}")

            trace = json.loads(trace_file.read_text())
            with np.load(tensor_file, allow_pickle=False) as npz:
                dec_steps = np.asarray(npz["inference_environment_steps"], dtype=int)
                chunks = np.asarray(npz["policy_action_chunks"], dtype=np.float32)
                dit_first = np.asarray(npz["dit_first"], dtype=np.float16)
                dit_mean = np.asarray(npz["dit_mean"], dtype=np.float16)
                dit_last = np.asarray(npz["dit_last"], dtype=np.float16)
                state_hist = np.asarray(npz["auxiliary__observation_state_history"], dtype=np.float32)
                franka_hist = np.asarray(npz["franka_state_history"], dtype=np.float32)
                exec_act = np.asarray(npz["executed_actions"], dtype=np.float32)
                exec_w16 = np.asarray(npz["executed_actions_w16"], dtype=np.float32)

            inf_records = trace["inference_records"]
            trace_dec = np.asarray([int(x["environment_step"]) for x in inf_records], dtype=int)
            if not np.array_equal(dec_steps, trace_dec):
                raise ValueError(f"{rid}: inference_environment_steps mismatch between trace and npz")

            n_dec = len(dec_steps)
            n_steps = int(row["num_environment_steps"])
            replan = int(row["replan_steps"])
            task = str(row["task_name"])
            success = bool(row["success"])

            dit_first_list.append(dit_first)
            dit_mean_list.append(dit_mean)
            dit_last_list.append(dit_last)
            state_list.append(state_hist)
            franka_list.append(franka_hist)
            chunk_sum_list.append(summarize_action_chunks(chunks))
            exec_act_list.append(exec_act)
            exec_act_w16_list.append(exec_w16)

            if with_siglip:
                f_idx = _causal_frame_indices(dec_steps, trace["video_frame_environment_steps"])
                s2, s3 = _encode_libero_video_siglip(
                    video_file, f_idx, model, device, dtype, image_size=image_size, batch_size=batch_size
                )
                siglip2_list.append(s2)
                siglip3_list.append(s3)

            hist = trace.get("recovery_observations") or []
            if hist:
                pred_names = sorted(hist[0]["values"].keys())
                series = {p: _expand_recovery_series(hist, n_steps, p) for p in pred_names}
                pred_at_dec = {p: [bool(series[p][int(t)]) for t in dec_steps] for p in pred_names}
            else:
                pred_at_dec = {}

            episodes_meta.append(
                {
                    "rollout_id": rid,
                    "benchmark": "libero_10",
                    "task_idx": int(row["task_idx"]),
                    "task": task,
                    "task_short_name": str(row.get("task_short_name") or lspec.LIBERO10_SHORT_NAMES.get(task, task)),
                    "task_instruction": str(row.get("task_instruction") or ""),
                    "model_family": str(row.get("model_family") or ""),
                    "checkpoint": str(row.get("checkpoint") or ""),
                    "seed": int(row["environment_seed"]),
                    "success": success,
                    "horizon": int(row["rollout_horizon"]),
                    "num_steps": n_steps,
                    "replan_steps": replan,
                    "start_row": offset,
                    "end_row": offset + n_dec,
                    "decision_steps": dec_steps.tolist(),
                    "decision_stages": [str(x["subtask_id"]) for x in inf_records],
                    "goal_specs": trace.get("goal_specs", []),
                    "predicates_at_decisions": pred_at_dec,
                    "segments": trace.get("segments", []),
                    "recovery_observations": hist,
                    "video_path": str(video_file.resolve()),
                    "tensor_path": str(tensor_file.resolve()),
                    "video_frame_environment_steps": trace.get("video_frame_environment_steps", []),
                }
            )
            offset += n_dec

            st = per_task_counts[task]
            st["n"] += 1
            st["grasped"].append(int(row.get("grasped_steps", 0)))
            if success:
                st["succ"] += 1
                st["steps_succ"].append(n_steps)
            else:
                st["fail"] += 1
                st["steps_fail"].append(n_steps)

    if not episodes_meta:
        raise RuntimeError("Found zero rollouts across input manifests!")

    arrays: dict[str, np.ndarray] = {
        "dit_first": np.concatenate(dit_first_list, axis=0),
        "dit_mean": np.concatenate(dit_mean_list, axis=0),
        "dit_last": np.concatenate(dit_last_list, axis=0),
        "state_history": np.concatenate(state_list, axis=0).astype(np.float32),
        "franka_state_history": np.concatenate(franka_list, axis=0).astype(np.float32),
        "action_chunks": np.concatenate(chunk_sum_list, axis=0).astype(np.float32),
        "executed_actions": np.concatenate(exec_act_list, axis=0).astype(np.float32),
        "executed_actions_w16": np.concatenate(exec_act_w16_list, axis=0).astype(np.float32),
    }
    if siglip2_list:
        arrays["siglip_2cam"] = np.concatenate(siglip2_list, axis=0)
        arrays["siglip_3cam"] = np.concatenate(siglip3_list, axis=0)

    total_n = len(episodes_meta)
    total_succ = sum(1 for e in episodes_meta if e["success"])
    task_summary = {}
    for task_name in lspec.LIBERO10_TASKS:
        if task_name in per_task_counts:
            d = per_task_counts[task_name]
            task_summary[task_name] = {
                "short_name": lspec.LIBERO10_SHORT_NAMES[task_name],
                "split": "train5" if task_name in lspec.LIBERO10_TRAIN5_TASKS else "heldout5",
                "n": d["n"],
                "success": d["succ"],
                "fail": d["fail"],
                "sr": round(d["succ"] / max(1, d["n"]), 4),
                "mean_steps_succ": round(float(np.mean(d["steps_succ"])), 1) if d["steps_succ"] else None,
                "mean_steps_fail": round(float(np.mean(d["steps_fail"])), 1) if d["steps_fail"] else None,
                "mean_grasped_steps": round(float(np.mean(d["grasped"])), 1) if d["grasped"] else 0.0,
            }

    index_payload = {
        "schema_version": 1,
        "benchmark": "libero_10",
        "num_episodes": total_n,
        "num_success": total_succ,
        "num_fail": total_n - total_succ,
        "overall_sr": round(total_succ / max(1, total_n), 4),
        "num_tasks": len(task_summary),
        "num_decisions": offset,
        "with_siglip": bool(with_siglip),
        "array_shapes": {k: list(v.shape) for k, v in arrays.items()},
        "task_summary": task_summary,
        "inputs_sha256": input_hashes,
        "episodes": episodes_meta,
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged = Path(tmp) / "bundle"
        staged.mkdir()
        np.savez(staged / "perception_features.npz", **arrays)
        (staged / "perception_index.json").write_text(json.dumps(index_payload) + "\n")
        (staged / "dataset_health_summary.json").write_text(
            json.dumps({k: v for k, v in index_payload.items() if k != "episodes"}, indent=2) + "\n"
        )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        staged.rename(output_dir)

    print(
        f"\nBuilt LIBERO-10 bundle: {total_n} rollouts ({total_succ} S / {total_n - total_succ} F, "
        f"SR={100.0 * total_succ / max(1, total_n):.1f}%), {offset} decisions in {time.time() - t0:.1f}s -> {output_dir}"
    )
    for tname, info in task_summary.items():
        print(
            f"  [{info['split']:8s}] {info['short_name']:20s}: "
            f"{info['success']:2d}/{info['n']:2d} ({100.0*info['sr']:5.1f}%) | "
            f"succ_steps={info['mean_steps_succ']} fail_steps={info['mean_steps_fail']} "
            f"grasped={info['mean_grasped_steps']}"
        )
    return index_payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("collect", "build-bundle"), required=True)

    # Collection options
    parser.add_argument("--model-family", choices=("pi0", "pi05"), default="pi0")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--libero-root", type=Path, default=DEFAULT_LIBERO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--task-indices", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--num-rollouts", type=int, default=50)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=520)
    parser.add_argument("--wait-steps", type=int, default=10)
    parser.add_argument("--video-stride", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--resume", action="store_true")

    # Bundle options
    parser.add_argument("--run", type=Path, nargs="+", default=None)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--with-siglip", action="store_true")
    parser.add_argument("--vision-snapshot", type=Path, default=DEFAULT_PALIGEMMA_SNAPSHOT)
    parser.add_argument("--vision-weights", type=Path, default=DEFAULT_SIGLIP_WEIGHTS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    if args.mode == "collect":
        if args.output_dir is None:
            parser.error("--output-dir is required for --mode collect")
        collect_rollouts(args)
    else:
        if not args.run or args.bundle_dir is None:
            parser.error("--run and --bundle-dir are required for --mode build-bundle")
        build_bundle(
            args.run,
            args.bundle_dir,
            with_siglip=bool(args.with_siglip),
            vision_snapshot=args.vision_snapshot,
            vision_weights=args.vision_weights,
            batch_size=int(args.batch_size),
            overwrite=bool(args.overwrite),
        )


if __name__ == "__main__":
    main()
