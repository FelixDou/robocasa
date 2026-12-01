"""Deployable strictly causal online physical-consequence + Test-2 VLM recovery monitor.

Zero privileged simulator state, zero white-box policy latents, zero target-task
labels:
  1. ``fit_deployable_online_bundle`` trains the 148-D policy-invariant black-box
     ``any_object_grasped`` MLP and calibrates channel-aligned conformal thresholds
     STRICTLY on XR-1's 10 training tasks, exporting a compact pure-NumPy-runnable
     checkpoint (``online_monitor_weights.npz`` + ``online_monitor_config.json``).
  2. ``OnlinePhysicalRecoveryMonitor`` streams real-time RoboCasa observations,
     executed actions, and 3-camera RGB frames online alongside any frozen VLA,
     executing the grasp MLP in ~0.05 ms (pure NumPy), querying ``Qwen3-VL-4B``
     at ``vlm_stride`` decisions on LLM-generated task-graph questions, updating
     the causal stage/missed-effect/hold-loss state machine, and gating physical
     aborts with the strictly causal Test-2 ``vlm_logit_delta`` recovery progress
     gate.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any

import numpy as np

from . import analyze_recovery_pilot6 as pilot6
from . import eval_cross_vla_rldx1 as xvla
from . import eval_test1_benchmark18 as t1b


def _quat_xyzw_to_axis_angle(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    if q.shape == (3,):
        return q.astype(np.float32)
    if q.shape != (4,):
        raise ValueError(f"Expected 3D axis-angle or 4D xyzw quaternion, got {q.shape}")
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.zeros(3, dtype=np.float32)
    q = q / norm
    if q[3] < 0:
        q = -q
    xyz = q[:3]
    sin_half = float(np.linalg.norm(xyz))
    if sin_half < 1e-12:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * math.atan2(sin_half, float(np.clip(q[3], -1.0, 1.0)))
    return (xyz / sin_half * angle).astype(np.float32)


def obs_to_proprio_14(obs: dict[str, Any]) -> np.ndarray:
    """Extract 14-D RoboCasa proprio vector bit-for-bit identical to XR-1/RLDX."""
    state = np.concatenate(
        [
            np.asarray(obs["state.end_effector_position_relative"], dtype=np.float32).reshape(-1),
            _quat_xyzw_to_axis_angle(obs["state.end_effector_rotation_relative"]),
            np.asarray(obs["state.gripper_qpos"], dtype=np.float32).reshape(-1),
            np.asarray(obs["state.base_position"], dtype=np.float32).reshape(-1),
            _quat_xyzw_to_axis_angle(obs["state.base_rotation"]),
        ]
    ).astype(np.float32)
    if state.shape != (14,):
        raise ValueError(f"Expected 14-D proprio state, got {state.shape}")
    return state


def action_dict_to_components(action: dict[str, Any]) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize a RoboCasa Gym executed action dict into ``(grip, eef_pos, eef_rot, base)``."""
    grip = float(np.asarray(action.get("action.gripper_close", 0.0), dtype=np.float32).reshape(-1)[0])
    eef_pos = np.asarray(action.get("action.end_effector_position", np.zeros(3)), dtype=np.float32).reshape(3)
    eef_rot = np.asarray(action.get("action.end_effector_rotation", np.zeros(3)), dtype=np.float32).reshape(3)
    base = np.asarray(action.get("action.base_motion", np.zeros(4)), dtype=np.float32).reshape(4)
    return grip, eef_pos, eef_rot, base


def summarize_exec_window_18(
    exec_history: collections.deque[tuple[float, np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Summarize last <=16 executed RoboCasa actions into exact 18-D feature vector."""
    out = np.zeros(18, dtype=np.float32)
    if not exec_history:
        return out
    g = np.array([x[0] for x in exec_history], dtype=np.float32)
    ep = np.stack([x[1] for x in exec_history], axis=0)
    er = np.stack([x[2] for x in exec_history], axis=0)
    bm = np.stack([x[3] for x in exec_history], axis=0)
    out[0] = float(g.mean())
    out[1] = float(g.min())
    out[2] = float(g.max())
    out[3] = float(g[-1])
    out[4] = float(g[-1] - g[0])
    out[5:8] = ep.mean(axis=0)
    out[8] = float(np.linalg.norm(ep, axis=1).mean())
    out[9:12] = er.mean(axis=0)
    out[12] = float(np.linalg.norm(er, axis=1).mean())
    out[13:17] = bm.mean(axis=0)
    out[17] = float(np.linalg.norm(bm, axis=1).mean())
    return out


def _gelu_exact(x: np.ndarray) -> np.ndarray:
    """Exact GELU matching ``torch.nn.GELU()`` (``0.5 * x * (1 + erf(x / sqrt(2)))``)."""
    # Vectorized math.erf via float64 for exact parity with PyTorch GELU
    inv_sqrt2 = 0.7071067811865475
    xf = np.asarray(x, dtype=np.float64)
    erf_v = np.fromiter((math.erf(v * inv_sqrt2) for v in xf.ravel()), dtype=np.float64, count=xf.size).reshape(xf.shape)
    return (0.5 * xf * (1.0 + erf_v)).astype(np.float32)


def _sigmoid_scalar(x: float) -> float:
    xc = max(-40.0, min(40.0, float(x)))
    if xc >= 0.0:
        return 1.0 / (1.0 + math.exp(-xc))
    e = math.exp(xc)
    return e / (1.0 + e)


class PureNumpyGraspMLP:
    """Pure-NumPy inference runtime for the trained 148-D universal grasp MLP (~0.04 ms)."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.mean = np.asarray(weights["feat_mean"], dtype=np.float32).reshape(-1)
        self.std = np.asarray(weights["feat_std"], dtype=np.float32).reshape(-1)
        self.w1 = np.asarray(weights["w1"], dtype=np.float32)  # (H, D)
        self.b1 = np.asarray(weights["b1"], dtype=np.float32)  # (H,)
        self.ln_w = np.asarray(weights["ln_w"], dtype=np.float32)  # (H,)
        self.ln_b = np.asarray(weights["ln_b"], dtype=np.float32)  # (H,)
        self.w2 = np.asarray(weights["w2"], dtype=np.float32).reshape(-1)  # (H,)
        self.b2 = float(np.asarray(weights["b2"], dtype=np.float32).reshape(-1)[0])
        self.threshold = float(np.asarray(weights["grasp_threshold"], dtype=np.float32).reshape(-1)[0])

    def predict_prob(self, x_148: np.ndarray) -> float:
        x = (np.asarray(x_148, dtype=np.float32).reshape(-1) - self.mean) / self.std
        h = self.w1 @ x + self.b1
        mu = float(h.mean())
        var = float(((h - mu) ** 2).mean())
        h = (h - mu) / math.sqrt(var + 1e-5) * self.ln_w + self.ln_b
        h = _gelu_exact(h)
        logit = float(self.w2 @ h) + self.b2
        return _sigmoid_scalar(logit)


def fit_deployable_online_bundle(
    *,
    xr1_features_dir: Path,
    xr1_vlm_zs_dir: Path,
    output_dir: Path,
    alpha: float = 0.10,
    stage_mode: str = "grasp_and_vlm",
    train_tasks: tuple[str, ...] = pilot6.BENCHMARK18_TRAIN_TASKS,
    hidden_dim: int = 128,
    epochs: int = 100,
    seed: int = 0,
) -> dict:
    """Train the 148-D black-box grasp MLP & fit channel-aligned conformal thresholds
    STRICTLY on ``train_tasks`` (XR-1 Train-10; ZERO held-out task leakage!)."""
    import torch
    import torch.nn as nn
    from . import eval_perception_floor as pfloor

    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    xr1_idx = json.loads((xr1_features_dir / "perception_index.json").read_text())
    xr1_arr = dict(np.load(xr1_features_dir / "perception_features.npz"))
    all_eps = xr1_idx["episodes"]
    train_set = set(train_tasks)
    train_eps = [e for e in all_eps if e["task"] in train_set]
    if not train_eps:
        raise RuntimeError(f"No XR-1 training episodes found for {sorted(train_set)}")

    X_all = xvla.build_policy_invariant_matrix(xr1_arr, all_eps, include_wrist=False)
    X_tr = np.concatenate([X_all[e["start_row"] : e["end_row"]] for e in train_eps], axis=0)
    y_tr = np.concatenate([xvla.any_grasp_label_generic(e)[0] for e in train_eps])

    mean = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    std = X_tr.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std < 1e-5, 1.0, std).astype(np.float32)

    Xt = torch.from_numpy((X_tr - mean) / std).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    n_pos = int(y_tr.sum())
    n_neg = len(y_tr) - n_pos

    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(Xt.shape[1], hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(hidden_dim, 1),
    ).to(device)
    pos_weight = torch.tensor([min(10.0, max(0.2, n_neg / max(1, n_pos)))], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    net.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(net(Xt).squeeze(-1), yt)
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        p_tr = torch.sigmoid(net(Xt).squeeze(-1)).cpu().numpy()
    grasp_th, tr_f1 = xvla._best_f1_threshold(y_tr, p_tr)

    # Leak-free LOTO grasp on Train-10 for calibrating conformal thresholds on Train-10 successes
    loto_grasp: dict[str, np.ndarray] = {}
    for held_task in sorted(train_set):
        sub_tr = [e for e in train_eps if e["task"] != held_task]
        sub_ev = [e for e in train_eps if e["task"] == held_task]
        if not sub_ev:
            continue
        Xs_tr = np.concatenate([X_all[e["start_row"] : e["end_row"]] for e in sub_tr], axis=0)
        ys_tr = np.concatenate([xvla.any_grasp_label_generic(e)[0] for e in sub_tr])
        Xs_ev = np.concatenate([X_all[e["start_row"] : e["end_row"]] for e in sub_ev], axis=0)
        ps_tr, ps_ev = pfloor.fit_predict_probe(
            Xs_tr, ys_tr, Xs_ev, device=device, hidden_dim=hidden_dim, epochs=epochs, seed=1
        )
        th_s, _ = xvla._best_f1_threshold(ys_tr, ps_tr)
        c = 0
        for ep in sub_ev:
            ln = ep["end_row"] - ep["start_row"]
            loto_grasp[ep["rollout_id"]] = xvla.causal_smooth_and_threshold_physical(
                ps_ev[c : c + ln], th_s, replan_steps=int(ep.get("replan_steps") or 16)
            )
            c += ln

    v_idx, v_arr = t1b._load_vlm_bundle(xr1_vlm_zs_dir)
    pt, bt, _ = t1b._build_vlm_tracks(train_eps, v_idx, v_arr, loto_grasp)
    train_mon_eps = xvla._build_monitor_episodes(
        train_eps, loto_grasp, v_idx, pt, bt,
        stage_mode=stage_mode, phys_mode="hard_binary", vlm_variant="raw",
    )
    train_succ = pilot6._hash_order([e for e in train_mon_eps if e.success], "online_bundle/cal")
    n_total = len(train_succ)
    n_cal = min(n_total - 10, max(39, math.ceil(n_total * 2 / 3))) if n_total >= 49 else math.ceil(n_total * 2 / 3)
    cal_pool = train_succ[:n_cal]
    fit_pool = train_succ[n_cal:]
    params = t1b._fit_aligned_universal_params(fit_pool, alpha=alpha, loss_ref=16, use_task_stage=False)

    cutoffs = {}
    for arm in ("global_timer", "stage_clock", "global_plus_phys", "full_physical"):
        maxima = [float(np.max(t1b._aligned_channel_scores(ep, params)[arm])) for ep in cal_pool]
        cutoffs[arm] = pilot6._conformal_threshold(maxima, alpha=alpha)

    # Also fit a pure ZERO-VLM grasp-stage-only clock on the exact same fit/cal split
    # so live ablation studies can run ``grasp_stage_only`` with zero VLM overhead.
    train_grasp_only_eps = xvla._build_monitor_episodes(
        train_eps, loto_grasp, v_idx, pt, bt,
        stage_mode="grasp_only", phys_mode="hard_binary", vlm_variant="raw",
    )
    go_by_rid = {e.rollout_id: e for e in train_grasp_only_eps}
    cal_pool_go = [go_by_rid[e.rollout_id] for e in cal_pool]
    fit_pool_go = [go_by_rid[e.rollout_id] for e in fit_pool]
    params_go = t1b._fit_aligned_universal_params(fit_pool_go, alpha=alpha, loss_ref=16, use_task_stage=False)
    go_maxima = [float(np.max(t1b._aligned_channel_scores(ep, params_go)["stage_clock"])) for ep in cal_pool_go]
    cutoffs["grasp_stage_only"] = pilot6._conformal_threshold(go_maxima, alpha=alpha)

    weights_np = {
        "feat_mean": mean.reshape(-1),
        "feat_std": std.reshape(-1),
        "w1": net[0].weight.detach().cpu().numpy().astype(np.float32),
        "b1": net[0].bias.detach().cpu().numpy().astype(np.float32),
        "ln_w": net[1].weight.detach().cpu().numpy().astype(np.float32),
        "ln_b": net[1].bias.detach().cpu().numpy().astype(np.float32),
        "w2": net[4].weight.detach().cpu().numpy().astype(np.float32),
        "b2": net[4].bias.detach().cpu().numpy().astype(np.float32),
        "grasp_threshold": np.array([grasp_th], dtype=np.float32),
    }
    config = {
        "schema_version": 1,
        "alpha": float(alpha),
        "stage_mode": stage_mode,
        "train_tasks": sorted(train_set),
        "n_train_episodes": len(train_eps),
        "n_fit_successes": len(fit_pool),
        "n_cal_successes": len(cal_pool),
        "grasp_train_f1": round(float(tr_f1), 4),
        "grasp_threshold": round(float(grasp_th), 4),
        "conformal_params": {
            "global_frac_q": float(params["global_frac_q"]),
            "stage_frac_q": {k: float(v) for k, v in params["stage_frac_q"].items()},
            "pooled_grace": float(params["pooled_grace"]),
            "loss_ref": float(params["loss_ref"]),
            "stg_offset": float(params["stg_offset"]),
            "phys_offset": float(params["phys_offset"]),
        },
        "grasp_only_conformal_params": {
            "global_frac_q": float(params_go["global_frac_q"]),
            "stage_frac_q": {k: float(v) for k, v in params_go["stage_frac_q"].items()},
            "stg_offset": float(params_go["stg_offset"]),
        },
        "cutoffs": {k: (float(v) if v is not None else None) for k, v in cutoffs.items()},
    }

    with TemporaryDirectory(dir=output_dir) as tmp:
        staged = Path(tmp)
        np.savez(staged / "online_monitor_weights.npz", **weights_np)
        (staged / "online_monitor_config.json").write_text(json.dumps(config, indent=2) + "\n")
        (staged / "online_monitor_weights.npz").replace(output_dir / "online_monitor_weights.npz")
        (staged / "online_monitor_config.json").replace(output_dir / "online_monitor_config.json")

    print(
        f"Saved deployable online bundle -> {output_dir} "
        f"(alpha={alpha:.2f}, stage={stage_mode}, grasp_th={grasp_th:.3f}, "
        f"tau_G={cutoffs['global_timer']:.4f}, tau_full={cutoffs['full_physical']:.4f})"
    )
    return config


@dataclass
class OnlineDecision:
    env_step: int
    decision_idx: int
    stage_id: str
    grasp_prob: float
    any_grasp: bool
    vlm_queried: bool
    vlm_logits: dict[str, float]
    vlm_probs_ema: dict[str, float]
    missed_effect_age: float
    loss_age: float
    score_global: float
    score_full_physical: float
    should_abort_global: bool
    should_abort_ungated: bool
    should_abort_gated: bool
    gate_deferred: bool
    gate_delta_vlm: float | None
    grasp_mlp_ms: float
    vlm_ms: float
    monitor_logic_ms: float
    score_grasp_stage_only: float = -math.inf
    should_abort_grasp_stage_only: bool = False
    should_abort_fixed_grace: bool = False
    fixed_grace_deferred: bool = False
    alarm_target_id: str | None = None
    latched_targets: tuple[str, ...] = ()


class OnlinePhysicalRecoveryMonitor:
    """Strictly causal streaming online physical monitor + Test-2 VLM recovery gate."""

    def __init__(
        self,
        grasp_mlp: PureNumpyGraspMLP,
        config: dict[str, Any],
        *,
        replan_steps: int = 16,
        vlm_stride: int = 2,
        vlm_ema_alpha: float = 0.65,
        min_grasp_steps: int = 16,
        latch_steps: int = 16,
        gate_lookback_decisions: int = 4,
        gate_delta: float = 0.5,
        max_defer_steps: int = 96,
        fixed_grace_steps: int = 48,
    ):
        self.grasp_mlp = grasp_mlp
        self.config = config
        self.params = config["conformal_params"]
        self.grasp_only_params = config.get("grasp_only_conformal_params") or {}
        self.cutoffs = config["cutoffs"]
        self.stage_mode = str(config.get("stage_mode", "grasp_and_vlm"))
        self.replan_steps = int(replan_steps)
        self.vlm_stride = max(1, int(vlm_stride))
        self.vlm_ema_alpha = float(vlm_ema_alpha)
        self.min_grasp_steps = int(min_grasp_steps)
        self.latch_steps = int(latch_steps)
        self.min_grasp_decisions = max(1, int(round(16.0 / max(1, self.replan_steps))))
        self.smooth_win = max(1, int(round(32.0 / max(1, self.replan_steps))))
        self.gate_lookback = max(1, int(gate_lookback_decisions))
        self.gate_delta = float(gate_delta)
        self.max_defer_steps = int(max_defer_steps)
        self.fixed_grace_steps = max(0, int(fixed_grace_steps))
        self.horizon = 1200
        self.target_ids: list[str] = []
        self.target_prompts: list[str] = []
        self._reset_state()

    @classmethod
    def from_bundle_dir(cls, bundle_dir: Path, **kwargs) -> "OnlinePhysicalRecoveryMonitor":
        cfg = json.loads((bundle_dir / "online_monitor_config.json").read_text())
        with np.load(bundle_dir / "online_monitor_weights.npz", allow_pickle=False) as w:
            mlp = PureNumpyGraspMLP({k: w[k] for k in w.files})
        return cls(mlp, cfg, **kwargs)

    def _reset_state(self) -> None:
        self._state_queue: collections.deque[np.ndarray] = collections.deque(maxlen=7)
        self._exec_queue: collections.deque[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = collections.deque(maxlen=16)
        self._raw74_history: list[tuple[int, np.ndarray]] = []
        self._grasp_prob_buf: collections.deque[float] = collections.deque(maxlen=self.smooth_win)
        self._decision_idx = 0

        # VLM ZOH + causal EMA state
        self._last_vlm_logits: dict[str, float] = {}
        self._vlm_ema: dict[str, float] = {}
        self._vlm_logit_history: dict[str, list[float]] = {}

        # Stage clock state
        self._latched_stage_t: dict[str, bool] = {}
        self._consec_stage_t: dict[str, int] = {}
        self._consec_g = 0
        self._grasped_in_phase = False
        self._prev_n_placed = 0
        self._stage_entries: dict[str, int] = {}

        # Pure zero-VLM grasp-only stage clock state
        self._g_only_consec = 0
        self._g_only_grasped = False
        self._g_only_entries: dict[str, int] = {}

        # Sustained grasp release -> missed-effect streaming tracker
        self._prev_step = 0
        self._cur_grasp_start: int | None = None
        self._grasp_start_unsat: list[str] = []
        self._active_release_end: int | None = None
        self._active_release_unsat: list[str] = []

        # Verified-target hold-loss streaming tracker (never pre-latched at step 0)
        self._hold_latched: dict[str, bool] = {}
        self._hold_true_steps: dict[str, int] = {}
        self._hold_loss_start: dict[str, int | None] = {}

        # Test-2 defer state & blind fixed-grace state
        self._defer_start_step: int | None = None

    def notify_in_place_recovery_verified(self, env_step: int, target_id: str) -> None:
        """Reset transient alarm/stage timers cleanly after an in-place subgoal verifies."""
        t_step = int(env_step)
        if target_id in self._latched_stage_t:
            self._latched_stage_t[target_id] = True
            self._hold_latched[target_id] = True
            self._hold_loss_start[target_id] = None
        self._prev_n_placed = sum(self._latched_stage_t.values())
        self._grasped_in_phase = False
        self._consec_g = 0
        self._cur_grasp_start = None
        self._grasp_start_unsat = []
        self._active_release_end = None
        self._active_release_unsat = []
        self._defer_start_step = None
        # Anchor next phase entry cleanly at recovery completion step
        next_sid = f"gv_p{self._prev_n_placed}_g0" if self.stage_mode == "grasp_and_vlm" else "g_stage_0"
        self._stage_entries[next_sid] = t_step

    def start_episode(
        self,
        *,
        horizon: int,
        target_questions: list[dict[str, str]],
        answer_instruction: str,
    ) -> None:
        self.horizon = int(horizon)
        self.target_ids = [str(item["id"]) for item in target_questions]
        self.target_prompts = [f"{item['question']}\n{answer_instruction}" for item in target_questions]
        self._reset_state()
        for tid in self.target_ids:
            self._last_vlm_logits[tid] = -5.0
            self._vlm_ema[tid] = 0.0
            self._vlm_logit_history[tid] = []
            self._latched_stage_t[tid] = False
            self._consec_stage_t[tid] = 0
            self._hold_latched[tid] = False
            self._hold_true_steps[tid] = 0
            self._hold_loss_start[tid] = None

    def record_pre_action_obs(self, obs: dict[str, Any]) -> None:
        """Append 14-D proprio vector on every environment step before action execution."""
        self._state_queue.append(obs_to_proprio_14(obs))

    def record_executed_action(self, action: dict[str, Any]) -> None:
        """Append executed RoboCasa action after ``env.step(action)``."""
        self._exec_queue.append(action_dict_to_components(action))

    def _current_state_56(self) -> np.ndarray:
        items = list(self._state_queue)
        if not items:
            return np.zeros(56, dtype=np.float32)
        indices = [max(0, len(items) - 1 - (3 - idx) * 2) for idx in range(4)]
        return np.concatenate([items[i] for i in indices], axis=0).astype(np.float32)

    def _build_148_feature(self, env_step: int) -> np.ndarray:
        raw74 = np.concatenate([self._current_state_56(), summarize_exec_window_18(self._exec_queue)], axis=0)
        if not self._raw74_history:
            delta74 = np.zeros_like(raw74)
        else:
            target_t = int(env_step) - 16
            prev_raw = self._raw74_history[0][1]
            for ts, vec in self._raw74_history:
                if ts <= target_t:
                    prev_raw = vec
                else:
                    break
            delta74 = raw74 - prev_raw
        self._raw74_history.append((int(env_step), raw74))
        return np.concatenate([raw74, delta74], axis=0)

    def step_decision(
        self,
        *,
        env_step: int,
        pil_views: tuple[Any, Any, Any] | None = None,
        vlm_scorer: Any = None,
        override_vlm_logits: dict[str, float] | None = None,
    ) -> OnlineDecision:
        """Run one strictly causal decision-time monitoring update and return abort flags."""
        t_step = int(env_step)
        d_idx = self._decision_idx

        # 1. Pure-NumPy 148-D universal grasp MLP (~0.04 ms)
        t0_g = time.perf_counter()
        feat_148 = self._build_148_feature(t_step)
        g_prob = self.grasp_mlp.predict_prob(feat_148)
        self._grasp_prob_buf.append(g_prob)
        any_grasp = (sum(self._grasp_prob_buf) / len(self._grasp_prob_buf)) >= self.grasp_mlp.threshold
        grasp_mlp_ms = (time.perf_counter() - t0_g) * 1000.0

        # 2. Live Qwen3-VL-4B verification every vlm_stride decisions (causal ZOH in between)
        vlm_queried = False
        vlm_ms = 0.0
        if override_vlm_logits is not None:
            for tid in self.target_ids:
                if tid in override_vlm_logits:
                    self._last_vlm_logits[tid] = float(override_vlm_logits[tid])
            vlm_queried = True
        elif self.target_ids and vlm_scorer is not None and pil_views is not None and (d_idx % self.vlm_stride == 0):
            t0_v = time.perf_counter()
            items = [(pil_views, prompt) for prompt in self.target_prompts]
            ly, ln, _ = vlm_scorer.score_batch(items, batch_size=max(1, len(items)))
            for idx_q, tid in enumerate(self.target_ids):
                self._last_vlm_logits[tid] = float(ly[idx_q] - ln[idx_q])
            vlm_ms = (time.perf_counter() - t0_v) * 1000.0
            vlm_queried = True

        # 3. Causal EMA, stage clock, missed-effect, hold-loss, conformal score, & Test-2 gate
        t0_m = time.perf_counter()
        target_bool: dict[str, bool] = {}
        for tid in self.target_ids:
            ld = self._last_vlm_logits[tid]
            self._vlm_logit_history[tid].append(ld)
            p_raw = _sigmoid_scalar(ld)
            if d_idx == 0:
                self._vlm_ema[tid] = p_raw
            else:
                self._vlm_ema[tid] = self.vlm_ema_alpha * p_raw + (1.0 - self.vlm_ema_alpha) * self._vlm_ema[tid]
            target_bool[tid] = self._vlm_ema[tid] >= 0.5

        # 3a. Observable stage clock
        include_vlm = self.stage_mode == "grasp_and_vlm"
        if self.stage_mode == "none":
            sid = "single_stage"
        else:
            if include_vlm:
                for tid in self.target_ids:
                    if target_bool[tid]:
                        self._consec_stage_t[tid] += 1
                        if self._consec_stage_t[tid] >= 2:
                            self._latched_stage_t[tid] = True
                    else:
                        self._consec_stage_t[tid] = 0
            n_placed = sum(self._latched_stage_t.values()) if include_vlm else 0
            if n_placed > self._prev_n_placed:
                self._grasped_in_phase = False
                self._consec_g = 0
                self._prev_n_placed = n_placed
            if any_grasp:
                self._consec_g += 1
                if self._consec_g >= self.min_grasp_decisions:
                    self._grasped_in_phase = True
            else:
                self._consec_g = 0
            sid = f"gv_p{n_placed}_g{int(self._grasped_in_phase)}" if include_vlm else f"g_stage_{int(self._grasped_in_phase)}"
        if sid not in self._stage_entries:
            self._stage_entries[sid] = t_step

        # 3b. Sustained grasp -> release -> missed-effect age (strictly causal)
        dt = max(0, t_step - self._prev_step) if d_idx > 0 else 0
        if self.target_ids:
            if any_grasp:
                # Active grasp resets any prior unverified release timer
                self._active_release_end = None
                self._active_release_unsat = []
                if self._cur_grasp_start is None:
                    self._cur_grasp_start = t_step
                    self._grasp_start_unsat = [tid for tid in self.target_ids if not target_bool[tid]]
            else:
                if self._cur_grasp_start is not None:
                    run_len = t_step - self._cur_grasp_start
                    if run_len >= self.min_grasp_steps and self._grasp_start_unsat:
                        if not any(target_bool[tid] for tid in self._grasp_start_unsat):
                            self._active_release_end = t_step
                            self._active_release_unsat = list(self._grasp_start_unsat)
                    self._cur_grasp_start = None
                    self._grasp_start_unsat = []
                elif self._active_release_end is not None:
                    if any(target_bool[tid] for tid in self._active_release_unsat):
                        self._active_release_end = None
                        self._active_release_unsat = []

        missed_effect_age = (
            float(t_step - self._active_release_end)
            if self._active_release_end is not None
            else -math.inf
        )

        # 3c. Verified-target hold-loss age (never pre-latched at step 0)
        loss_age = -math.inf
        if d_idx > 0:
            for tid in self.target_ids:
                val = target_bool[tid]
                if not self._hold_latched[tid]:
                    if val:
                        self._hold_true_steps[tid] += dt
                        if self._hold_true_steps[tid] >= self.latch_steps:
                            self._hold_latched[tid] = True
                    else:
                        self._hold_true_steps[tid] = 0
                else:
                    if not val:
                        if self._hold_loss_start[tid] is None:
                            self._hold_loss_start[tid] = t_step
                        cur_la = float(t_step - self._hold_loss_start[tid])
                        if cur_la > loss_age:
                            loss_age = cur_la
                    else:
                        self._hold_loss_start[tid] = None

        # 3c-bis. Pure zero-VLM grasp-only stage clock (always updated; zero VLM dependency)
        if any_grasp:
            self._g_only_consec += 1
            if self._g_only_consec >= self.min_grasp_decisions:
                self._g_only_grasped = True
        else:
            self._g_only_consec = 0
        g_only_sid = f"g_stage_{int(self._g_only_grasped)}"
        if g_only_sid not in self._g_only_entries:
            self._g_only_entries[g_only_sid] = t_step

        # 3d. Channel-aligned conformal monitor score
        h = float(self.horizon)
        g_raw = t_step / h
        g_c = g_raw - self.params["global_frac_q"] + 1.0 / h
        sq = self.params["stage_frac_q"].get(sid)
        stg_ex = (
            float(t_step - self._stage_entries[sid]) / h - sq + 1.0 / h - self.params["stg_offset"]
            if sq is not None
            else -math.inf
        )
        miss_term = (missed_effect_age - self.params["pooled_grace"] + 1.0) / h
        loss_term = (loss_age - self.params["loss_ref"] + 1.0) / h
        phys = max(miss_term, loss_term) - self.params["phys_offset"]
        full_physical = max(g_c, stg_ex, phys)

        # Pure zero-VLM grasp_stage_only score
        go_p = self.grasp_only_params
        go_g_q = float(go_p.get("global_frac_q", self.params["global_frac_q"]))
        go_g_c = g_raw - go_g_q + 1.0 / h
        go_sq_map = go_p.get("stage_frac_q") or {}
        go_sq = go_sq_map.get(g_only_sid)
        if go_sq is None:
            fallback_key = "gv_p0_g1" if self._g_only_grasped else "gv_p0_g0"
            go_sq = self.params["stage_frac_q"].get(g_only_sid, self.params["stage_frac_q"].get(fallback_key))
        go_offset = float(go_p.get("stg_offset", self.params["stg_offset"]))
        go_stg_ex = (
            float(t_step - self._g_only_entries[g_only_sid]) / h - float(go_sq) + 1.0 / h - go_offset
            if go_sq is not None
            else -math.inf
        )
        score_grasp_stage_only = max(go_g_c, go_stg_ex)

        tau_g = self.cutoffs.get("global_timer")
        tau_full = self.cutoffs.get("full_physical")
        tau_go = self.cutoffs.get("grasp_stage_only", self.cutoffs.get("stage_clock"))
        abort_global = bool(tau_g is not None and g_raw > tau_g)
        abort_ungated = bool(tau_full is not None and full_physical > tau_full)
        abort_grasp_stage_only = bool(tau_go is not None and score_grasp_stage_only > tau_go)

        # 3e. Strictly causal Test-2 VLM recovery-progress gate + blind fixed-grace control
        abort_gated = False
        gate_deferred = False
        abort_fixed_grace = False
        fixed_grace_deferred = False
        gate_delta_vlm: float | None = None
        if not abort_ungated:
            self._defer_start_step = None
        else:
            if self._defer_start_step is None:
                self._defer_start_step = t_step
            elapsed_defer = t_step - self._defer_start_step
            if elapsed_defer < self.fixed_grace_steps:
                fixed_grace_deferred = True
                abort_fixed_grace = False
            else:
                abort_fixed_grace = True

            if self.target_ids and self.max_defer_steps > 0:
                j = max(0, d_idx - self.gate_lookback)
                gate_delta_vlm = max(
                    self._vlm_logit_history[tid][d_idx] - self._vlm_logit_history[tid][j]
                    for tid in self.target_ids
                )
                if gate_delta_vlm > self.gate_delta and elapsed_defer < self.max_defer_steps:
                    gate_deferred = True
                    abort_gated = False
                else:
                    abort_gated = True
            else:
                abort_gated = True

        # 3f. Identify the exact unverified physical subgoal target (for P3 in-place recovery)
        alarm_target_id: str | None = None
        for tid in self.target_ids:
            if self._hold_loss_start.get(tid) is not None:
                alarm_target_id = tid
                break
        if alarm_target_id is None and self._active_release_unsat:
            for tid in self._active_release_unsat:
                if not target_bool.get(tid, False):
                    alarm_target_id = tid
                    break
        if alarm_target_id is None:
            for tid in self.target_ids:
                if not target_bool.get(tid, False):
                    alarm_target_id = tid
                    break
        latched_targets = tuple(tid for tid in self.target_ids if self._latched_stage_t.get(tid, False))

        monitor_logic_ms = (time.perf_counter() - t0_m) * 1000.0
        self._prev_step = t_step
        self._decision_idx += 1

        return OnlineDecision(
            env_step=t_step,
            decision_idx=d_idx,
            stage_id=sid,
            grasp_prob=g_prob,
            any_grasp=any_grasp,
            vlm_queried=vlm_queried,
            vlm_logits=dict(self._last_vlm_logits),
            vlm_probs_ema=dict(self._vlm_ema),
            missed_effect_age=missed_effect_age,
            loss_age=loss_age,
            score_global=g_raw,
            score_full_physical=full_physical,
            should_abort_global=abort_global,
            should_abort_ungated=abort_ungated,
            should_abort_gated=abort_gated,
            gate_deferred=gate_deferred,
            gate_delta_vlm=gate_delta_vlm,
            grasp_mlp_ms=grasp_mlp_ms,
            vlm_ms=vlm_ms,
            monitor_logic_ms=monitor_logic_ms,
            score_grasp_stage_only=score_grasp_stage_only,
            should_abort_grasp_stage_only=abort_grasp_stage_only,
            should_abort_fixed_grace=abort_fixed_grace,
            fixed_grace_deferred=fixed_grace_deferred,
            alarm_target_id=alarm_target_id,
            latched_targets=latched_targets,
        )
