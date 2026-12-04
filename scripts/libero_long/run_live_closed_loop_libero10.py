"""Live Online Closed-Loop MuJoCo LIBERO-10 Execution & Recovery Benchmark.

Runs genuine paired budget-constrained closed-loop sessions LIVE in MuJoCo
``LIBERO-10`` with a frozen LeRobot VLA policy (``pi0`` or ``pi05`` on GPU 0)
and a live dedicated-GPU zero-shot VLM microservice (``serve_libero_vlm.py`` on
GPU 1):
  - **ZERO privileged simulator state** read by any monitor at runtime.
  - **ZERO white-box policy latents** used by any monitor.
  - **Pure-NumPy 148-D Franka grasp MLP** (~0.05 ms/decision) + strictly causal
    ``soft_ema`` physical-consequence state machine + Test-2 VLM recovery gate
    matching ``eval_libero10_benchmark.py`` mathematically.
  - **Fresh disjoint flow-matching seeds** (``seed_base = 50000``) paired across
    all selected arms on identical initial states & retry streams under fixed
    budget ``B = budget_mult * horizon`` (default ``2.0H = 1,040`` steps) and
    physical reset overhead ``R = 60`` steps (``3.0 s``).

Modes:
  1. ``--mode calibrate`` (run in ``xiaomi_robotics_1_robocasa365``):
     Fits the 148-D Franka grasp MLP strictly on ``--grasp-bundle`` Train-5 and
     calibrates split-conformal cutoffs (``global_timer``, ``no_vlm_grasp_stage``,
     ``full_physical``, ``direct_vlm_judge``) at ``--alpha`` (default ``0.10``),
     exporting ``libero_online_weights.npz`` + ``libero_online_config.json``.
  2. ``--mode run`` (run in ``robocerebra-pi0``):
     Executes paired live sessions across selectable arms:
       - ``unmonitored``: standard frozen VLA (no early aborts)
       - ``global_timer``: conformal global timer ``G``
       - ``direct_vlm_judge``: live 3-prompt Direct VLM-as-Failure-Judge ensemble
       - ``no_vlm_grasp_stage``: 148-D black-box grasp stage clock ONLY (zero VLM)
       - ``ours_bb_vlm_ungated``: 148-D grasp MLP + live zero-shot VLM BDDL monitor
       - ``ours_bb_vlm_gated``: full Test-1 + Test-2 ``vlm_logit_delta`` recovery gate
"""

from __future__ import annotations

import argparse
import collections
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any

import numpy as np
from PIL import Image

from . import collect_libero10_rollouts as clib
from . import libero_specs as lspec
from .extract_libero_vlm_scores import (
    LIBERO_DIRECT_JUDGE_PROMPTS,
    format_libero_direct_judge_prompt,
    format_libero_goal_prompt,
)
from .serve_libero_vlm import LiberoVLMHTTPClient


CONTROL_HZ = 20.0
STEPS_PER_HOUR = CONTROL_HZ * 3600.0

ALL_LIVE_ARMS: tuple[str, ...] = (
    "unmonitored",
    "global_timer",
    "direct_vlm_judge",
    "no_vlm_grasp_stage",
    "ours_bb_vlm_ungated",
    "ours_bb_vlm_gated",
)
DEFAULT_LIVE_ARMS: tuple[str, ...] = ALL_LIVE_ARMS
BDDL_VLM_ARMS = frozenset({"ours_bb_vlm_ungated", "ours_bb_vlm_gated"})
JUDGE_VLM_ARMS = frozenset({"direct_vlm_judge"})

# Physical constants matched identically to eval_libero10_benchmark.py (20 Hz)
LIBERO_MIN_GRASP_STEPS = 15
LIBERO_LATCH_STEPS = 15
LIBERO_LOSS_REF = 15
LIBERO_SMOOTH_ENV_STEPS = 20
LIBERO_CLEAR_THRESHOLD = 0.70
LIBERO_VLM_EMA_ALPHA = 0.65
LIBERO_GATE_LOOKBACK_STEPS = 60
LIBERO_GATE_DELTA = 1.0
LIBERO_GATE_MAX_DEFER_STEPS = 80


# ---------------------------------------------------------------------------
# Pure-NumPy 148-D Grasp MLP (zero PyTorch dependency at runtime)
# ---------------------------------------------------------------------------


def _gelu_exact(x: np.ndarray) -> np.ndarray:
    inv_sqrt2 = 0.7071067811865475
    xf = np.asarray(x, dtype=np.float64)
    erf_v = np.fromiter(
        (math.erf(v * inv_sqrt2) for v in xf.ravel()), dtype=np.float64, count=xf.size
    ).reshape(xf.shape)
    return (0.5 * xf * (1.0 + erf_v)).astype(np.float32)


def _sigmoid_scalar(x: float) -> float:
    xc = max(-40.0, min(40.0, float(x)))
    if xc >= 0.0:
        return 1.0 / (1.0 + math.exp(-xc))
    e = math.exp(xc)
    return e / (1.0 + e)


class PureNumpyGraspMLP:
    """Pure-NumPy inference runtime for the trained 148-D Franka grasp MLP (~0.04 ms)."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.mean = np.asarray(weights["feat_mean"], dtype=np.float32).reshape(-1)
        self.std = np.asarray(weights["feat_std"], dtype=np.float32).reshape(-1)
        self.w1 = np.asarray(weights["w1"], dtype=np.float32)
        self.b1 = np.asarray(weights["b1"], dtype=np.float32)
        self.ln_w = np.asarray(weights["ln_w"], dtype=np.float32)
        self.ln_b = np.asarray(weights["ln_b"], dtype=np.float32)
        self.w2 = np.asarray(weights["w2"], dtype=np.float32).reshape(-1)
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


# ---------------------------------------------------------------------------
# Strictly Causal Online LIBERO-10 Monitor (bit-exact with offline evaluator)
# ---------------------------------------------------------------------------


@dataclass
class LiberoOnlineDecision:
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
    score_grasp_stage_only: float
    score_full_physical: float
    score_direct_judge: float
    should_abort_global: bool
    should_abort_grasp_stage_only: bool
    should_abort_ungated: bool
    should_abort_gated: bool
    should_abort_direct_judge: bool
    gate_deferred: bool
    gate_delta_vlm: float | None
    grasp_mlp_ms: float
    vlm_rtt_ms: float
    vlm_server_ms: float
    monitor_logic_ms: float


class LiberoOnlineMonitor:
    """Strictly causal streaming online monitor for LIBERO-10 (Franka Panda, 20 Hz)."""

    def __init__(
        self,
        grasp_mlp: PureNumpyGraspMLP,
        config: dict[str, Any],
        *,
        replan_steps: int = 5,
        vlm_stride: int = 4,
        prompt_version: str | None = None,
    ):
        self.grasp_mlp = grasp_mlp
        self.config = config
        self.params = config["conformal_params"]
        self.grasp_only_params = config.get("grasp_only_conformal_params") or {}
        self.cutoffs = config["cutoffs"]
        self.replan_steps = max(1, int(replan_steps))
        self.vlm_stride = max(1, int(vlm_stride))
        self.prompt_version = str(prompt_version or config.get("prompt_version", "v2"))

        self.clear_threshold = float(config.get("clear_threshold", LIBERO_CLEAR_THRESHOLD))
        self.vlm_ema_alpha = float(config.get("vlm_ema_alpha", LIBERO_VLM_EMA_ALPHA))
        self.min_grasp_steps = int(config.get("min_grasp_steps", LIBERO_MIN_GRASP_STEPS))
        self.latch_steps = int(config.get("latch_steps", LIBERO_LATCH_STEPS))
        self.min_grasp_decisions = max(1, int(round(self.min_grasp_steps / float(self.replan_steps))))
        self.smooth_win = max(1, int(round(LIBERO_SMOOTH_ENV_STEPS / float(self.replan_steps))))
        self.gate_lookback = max(1, int(round(LIBERO_GATE_LOOKBACK_STEPS / float(self.replan_steps))))
        self.gate_delta = float(config.get("gate_delta", LIBERO_GATE_DELTA))
        self.max_defer_steps = int(config.get("max_defer_steps", LIBERO_GATE_MAX_DEFER_STEPS))

        self.horizon = 520
        self.target_ids: list[str] = []
        self.target_prompts: list[str] = []
        self.judge_specs: list[tuple[str, str, bool]] = []
        self._reset_state()

    @classmethod
    def from_calib_dir(cls, calib_dir: Path, **kwargs: Any) -> "LiberoOnlineMonitor":
        cfg = json.loads((calib_dir / "libero_online_config.json").read_text())
        with np.load(calib_dir / "libero_online_weights.npz", allow_pickle=False) as w:
            mlp = PureNumpyGraspMLP({k: w[k] for k in w.files})
        return cls(mlp, cfg, **kwargs)

    def _reset_state(self) -> None:
        self._slots_14: list[np.ndarray] = []
        self._exec_actions: list[np.ndarray] = []
        self._raw74_history: list[tuple[int, np.ndarray]] = []
        self._grasp_prob_buf: collections.deque[float] = collections.deque(maxlen=self.smooth_win)
        self._decision_idx = 0
        self._prev_step = 0

        # VLM ZOH + causal EMA state
        self._last_vlm_logits: dict[str, float] = {}
        self._vlm_ema: dict[str, float] = {}
        self._vlm_logit_history: dict[str, list[float]] = {}

        # Direct VLM Judge ensemble sliding_mean_w4 state
        self._last_judge_ens: float = 0.0
        self._judge_window: collections.deque[float] = collections.deque(maxlen=4)
        self._judge_running_max: float = -math.inf

        # Grasp+VLM stage clock
        self._latched_stage_t: dict[str, bool] = {}
        self._consec_stage_t: dict[str, int] = {}
        self._consec_g = 0
        self._grasped_in_phase = False
        self._prev_n_placed = 0
        self._stage_entries: dict[str, int] = {}

        # Pure zero-VLM grasp-only stage clock
        self._g_only_consec = 0
        self._g_only_grasped = False
        self._g_only_entries: dict[str, int] = {}

        # Sustained grasp -> release -> soft_ema missed-effect accumulator
        self._cur_grasp_start: int | None = None
        self._grasp_start_unsat: list[str] = []
        self._active_release_end: int | None = None
        self._active_release_unsat: list[str] = []
        self._release_best_p: float = 0.0
        self._release_cum_ev: float = 0.0
        self._release_prev_t: int = 0

        # Verified-target hold-loss tracker (never pre-latched at step 0)
        self._hold_latched: dict[str, bool] = {}
        self._hold_true_steps: dict[str, int] = {}
        self._hold_loss_start: dict[str, int | None] = {}

        # Test-2 recovery gate state
        self._defer_start_step: int | None = None

    def start_episode(
        self,
        *,
        horizon: int,
        goal_specs: list[dict[str, Any]],
        task_instruction: str,
    ) -> None:
        self.horizon = int(horizon)
        self.target_ids = [str(s["predicate_id"]) for s in goal_specs]
        self.target_prompts = [
            format_libero_goal_prompt(
                s, task_instruction=task_instruction, prompt_version=self.prompt_version
            )
            for s in goal_specs
        ]
        self.judge_specs = []
        for jname in LIBERO_DIRECT_JUDGE_PROMPTS:
            jp, inv = format_libero_direct_judge_prompt(jname, task_instruction)
            self.judge_specs.append((jname, jp, inv))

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
        """Record 14-D Franka proprio slot at step t before action execution."""
        slot_14, _ = clib.build_franka_proprio_slot(obs)
        self._slots_14.append(slot_14)

    def record_pre_action_slot14(self, slot_14: np.ndarray) -> None:
        """Direct 14-D slot ingestion helper (useful for unit tests)."""
        self._slots_14.append(np.asarray(slot_14, dtype=np.float32).reshape(14))

    def record_executed_action(self, action_7d: np.ndarray) -> None:
        """Record 7-D executed LIBERO action after ``env.step(action)``."""
        self._exec_actions.append(np.asarray(action_7d, dtype=np.float32).reshape(7))

    def _build_148_feature(self, env_step: int) -> np.ndarray:
        """Build exact 148-D Franka feature matching ``eval_cross_vla_rldx1.build_policy_invariant_matrix``."""
        packed_240 = clib.pack_state_history_240(self._slots_14, env_step)
        state_56 = packed_240.reshape(4, 60)[:, :14].reshape(-1).astype(np.float32)

        if self._exec_actions:
            raw_act = np.stack(self._exec_actions, axis=0)
            exec_18 = clib.summarize_libero_executed_actions(
                raw_act, np.array([len(self._exec_actions)], dtype=int), window=16
            )[0]
        else:
            exec_18 = np.zeros(18, dtype=np.float32)

        raw74 = np.concatenate([state_56, exec_18], axis=0).astype(np.float32)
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
        return np.concatenate([raw74, delta74], axis=0).astype(np.float32)

    def step_decision(
        self,
        *,
        env_step: int,
        pil_views: tuple[Image.Image, Image.Image] | None = None,
        vlm_scorer: Any = None,
        query_bddl_vlm: bool = True,
        query_direct_judge: bool = False,
        override_vlm_logits: dict[str, float] | None = None,
        override_judge_ens: float | None = None,
    ) -> LiberoOnlineDecision:
        """Run one strictly causal decision-time update and return abort flags."""
        t_step = int(env_step)
        d_idx = self._decision_idx

        # 1. Pure-NumPy 148-D Franka grasp MLP (~0.04 ms)
        t0_g = time.perf_counter()
        feat_148 = self._build_148_feature(t_step)
        g_prob = self.grasp_mlp.predict_prob(feat_148)
        self._grasp_prob_buf.append(g_prob)
        any_grasp = (sum(self._grasp_prob_buf) / float(len(self._grasp_prob_buf))) >= self.grasp_mlp.threshold
        grasp_mlp_ms = (time.perf_counter() - t0_g) * 1000.0

        # 2. Live VLM scoring every vlm_stride decisions (causal ZOH in between)
        vlm_queried = False
        vlm_rtt_ms = 0.0
        vlm_server_ms = 0.0

        if override_vlm_logits is not None:
            for tid in self.target_ids:
                if tid in override_vlm_logits:
                    self._last_vlm_logits[tid] = float(override_vlm_logits[tid])
            vlm_queried = True

        if override_judge_ens is not None:
            self._last_judge_ens = float(override_judge_ens)
            vlm_queried = True

        need_live_bddl = (
            query_bddl_vlm
            and override_vlm_logits is None
            and bool(self.target_ids)
            and vlm_scorer is not None
            and pil_views is not None
            and (d_idx % self.vlm_stride == 0)
        )
        need_live_judge = (
            query_direct_judge
            and override_judge_ens is None
            and bool(self.judge_specs)
            and vlm_scorer is not None
            and pil_views is not None
            and (d_idx % self.vlm_stride == 0)
        )

        if need_live_bddl or need_live_judge:
            questions: list[str] = []
            n_bddl = 0
            if need_live_bddl:
                questions.extend(self.target_prompts)
                n_bddl = len(self.target_prompts)
            if need_live_judge:
                questions.extend(jp for _, jp, _ in self.judge_specs)

            t0_v = time.perf_counter()
            items = [(pil_views, q) for q in questions]
            ly, ln, _ = vlm_scorer.score_batch(items, batch_size=max(1, len(items)))
            vlm_rtt_ms = (time.perf_counter() - t0_v) * 1000.0
            vlm_server_ms = float(getattr(vlm_scorer, "last_server_infer_ms", vlm_rtt_ms))
            vlm_queried = True

            if need_live_bddl:
                for q_i, tid in enumerate(self.target_ids):
                    self._last_vlm_logits[tid] = float(ly[q_i] - ln[q_i])
            if need_live_judge:
                j_diffs = []
                for j_i, (_, _, inv) in enumerate(self.judge_specs):
                    idx_j = n_bddl + j_i
                    diff = float(ln[idx_j] - ly[idx_j]) if inv else float(ly[idx_j] - ln[idx_j])
                    j_diffs.append(diff)
                self._last_judge_ens = float(sum(j_diffs) / max(1, len(j_diffs)))

        # 3. Causal state machines (soft_ema, stage clock, missed-effect, hold-loss, judge, Test-2 gate)
        t0_m = time.perf_counter()

        # 3a. Direct VLM judge sliding_mean_w4 (exact match to eval_libero10_benchmark._aggregate_score_trajectory)
        if query_direct_judge or override_judge_ens is not None:
            self._judge_window.append(self._last_judge_ens)
            w_mean = sum(self._judge_window) / float(len(self._judge_window))
            if w_mean > self._judge_running_max:
                self._judge_running_max = w_mean
        score_direct_judge = self._judge_running_max

        # 3b. BDDL VLM EMA + binary threshold
        target_raw_bool: dict[str, bool] = {}
        for tid in self.target_ids:
            ld = self._last_vlm_logits[tid]
            self._vlm_logit_history[tid].append(ld)
            p_raw = _sigmoid_scalar(ld)
            if d_idx == 0:
                self._vlm_ema[tid] = p_raw
            else:
                self._vlm_ema[tid] = (
                    self.vlm_ema_alpha * p_raw + (1.0 - self.vlm_ema_alpha) * self._vlm_ema[tid]
                )
            target_raw_bool[tid] = p_raw >= 0.5

        # 3c. Grasp+VLM stage clock (soft_ema clear_threshold=0.70, 2 consecutive decisions)
        for tid in self.target_ids:
            if self._vlm_ema[tid] >= self.clear_threshold:
                self._consec_stage_t[tid] += 1
                if self._consec_stage_t[tid] >= 2:
                    self._latched_stage_t[tid] = True
            else:
                self._consec_stage_t[tid] = 0
        n_placed = sum(self._latched_stage_t.values())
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
        sid = f"gv_p{n_placed}_g{int(self._grasped_in_phase)}"
        if sid not in self._stage_entries:
            self._stage_entries[sid] = t_step

        # 3d. Sustained grasp -> release -> soft_ema missed-effect age
        dt = max(0, t_step - self._prev_step) if d_idx > 0 else 0
        if self.target_ids:
            if any_grasp:
                self._active_release_end = None
                self._active_release_unsat = []
                if self._cur_grasp_start is None:
                    self._cur_grasp_start = t_step
                    self._grasp_start_unsat = [
                        tid for tid in self.target_ids if self._vlm_ema[tid] < self.clear_threshold
                    ]
            else:
                if self._cur_grasp_start is not None:
                    run_len = t_step - self._cur_grasp_start
                    if run_len >= self.min_grasp_steps and self._grasp_start_unsat:
                        self._active_release_end = t_step
                        self._active_release_unsat = list(self._grasp_start_unsat)
                        self._release_best_p = max(
                            self._vlm_ema[tid] for tid in self._active_release_unsat
                        )
                        self._release_cum_ev = 0.0
                        self._release_prev_t = t_step
                    self._cur_grasp_start = None
                    self._grasp_start_unsat = []
                elif self._active_release_end is not None:
                    p_now = max(self._vlm_ema[tid] for tid in self._active_release_unsat)
                    if p_now > self._release_best_p:
                        self._release_best_p = p_now
                    step_dt = max(0, t_step - self._release_prev_t)
                    deficit = max(0.0, 1.0 - self._release_best_p / max(1e-3, self.clear_threshold))
                    self._release_cum_ev += float(step_dt) * deficit
                    self._release_prev_t = t_step

        missed_effect_age = self._release_cum_ev if self._active_release_end is not None else -math.inf

        # 3e. Verified-target hold-loss age (never pre-latched at step 0)
        loss_age = -math.inf
        if d_idx > 0:
            for tid in self.target_ids:
                val = target_raw_bool[tid]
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

        # 3f. Pure zero-VLM grasp-only stage clock
        if any_grasp:
            self._g_only_consec += 1
            if self._g_only_consec >= self.min_grasp_decisions:
                self._g_only_grasped = True
        else:
            self._g_only_consec = 0
        g_only_sid = f"g_stage_{int(self._g_only_grasped)}"
        if g_only_sid not in self._g_only_entries:
            self._g_only_entries[g_only_sid] = t_step

        # 3g. Channel-aligned conformal monitor scores
        h = float(self.horizon)
        g_raw = t_step / h
        g_c = g_raw - float(self.params["global_frac_q"]) + 1.0 / h
        sq = self.params["stage_frac_q"].get(sid)
        stg_ex = (
            float(t_step - self._stage_entries[sid]) / h
            - float(sq)
            + 1.0 / h
            - float(self.params["stg_offset"])
            if sq is not None
            else -math.inf
        )
        miss_term = (missed_effect_age - float(self.params["pooled_grace"]) + 1.0) / h
        loss_term = (loss_age - float(self.params["loss_ref"]) + 1.0) / h
        phys = max(miss_term, loss_term) - float(self.params["phys_offset"])
        full_physical = max(g_c, stg_ex, phys)

        # Pure zero-VLM grasp-stage-only score
        go_p = self.grasp_only_params
        go_g_q = float(go_p.get("global_frac_q", self.params["global_frac_q"]))
        go_g_c = g_raw - go_g_q + 1.0 / h
        go_sq_map = go_p.get("stage_frac_q") or {}
        go_sq = go_sq_map.get(g_only_sid)
        if go_sq is None:
            fb_k = "gv_p0_g1" if self._g_only_grasped else "gv_p0_g0"
            go_sq = self.params["stage_frac_q"].get(g_only_sid, self.params["stage_frac_q"].get(fb_k))
        go_offset = float(go_p.get("stg_offset", self.params["stg_offset"]))
        go_stg_ex = (
            float(t_step - self._g_only_entries[g_only_sid]) / h - float(go_sq) + 1.0 / h - go_offset
            if go_sq is not None
            else -math.inf
        )
        score_grasp_stage_only = max(go_g_c, go_stg_ex)

        tau_g = self.cutoffs.get("global_timer")
        tau_go = self.cutoffs.get("no_vlm_grasp_stage")
        tau_full = self.cutoffs.get("full_physical")
        tau_dj = self.cutoffs.get("direct_vlm_judge")

        abort_global = bool(tau_g is not None and g_raw > float(tau_g))
        abort_go = bool(tau_go is not None and score_grasp_stage_only > float(tau_go))
        abort_ungated = bool(tau_full is not None and full_physical > float(tau_full))
        abort_dj = bool(tau_dj is not None and score_direct_judge > float(tau_dj))

        # 3h. Strictly causal Test-2 VLM recovery-progress gate
        abort_gated = False
        gate_deferred = False
        gate_delta_vlm: float | None = None
        if not abort_ungated:
            self._defer_start_step = None
        else:
            if self._defer_start_step is None:
                self._defer_start_step = t_step
            elapsed_defer = t_step - self._defer_start_step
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

        monitor_logic_ms = (time.perf_counter() - t0_m) * 1000.0
        self._prev_step = t_step
        self._decision_idx += 1

        return LiberoOnlineDecision(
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
            score_grasp_stage_only=score_grasp_stage_only,
            score_full_physical=full_physical,
            score_direct_judge=score_direct_judge,
            should_abort_global=abort_global,
            should_abort_grasp_stage_only=abort_go,
            should_abort_ungated=abort_ungated,
            should_abort_gated=abort_gated,
            should_abort_direct_judge=abort_dj,
            gate_deferred=gate_deferred,
            gate_delta_vlm=gate_delta_vlm,
            grasp_mlp_ms=grasp_mlp_ms,
            vlm_rtt_ms=vlm_rtt_ms,
            vlm_server_ms=vlm_server_ms,
            monitor_logic_ms=monitor_logic_ms,
        )


# ---------------------------------------------------------------------------
# Offline Calibration Mode (--mode calibrate, runs in xiaomi_robotics_1 env)
# ---------------------------------------------------------------------------


def calibrate_libero_online_bundle(
    *,
    grasp_bundle_dir: Path,
    cal_bundle_dir: Path,
    cal_vlm_dir: Path,
    output_dir: Path,
    alpha: float = 0.10,
    cal_split: str = "train5",
    prompt_version: str = "v2",
    hidden_dim: int = 128,
    epochs: int = 100,
    seed: int = 0,
    device_str: str = "cuda",
) -> dict[str, Any]:
    """Train 148-D Franka grasp MLP on ``grasp_bundle_dir`` Train-5 & fit frozen conformal cutoffs."""
    import torch
    import torch.nn as nn

    from scripts.libero_long import eval_libero10_benchmark as elb
    from scripts.xr1_lead_time import analyze_recovery_pilot6 as pilot6
    from scripts.xr1_lead_time import eval_cross_vla_rldx1 as xvla
    from scripts.xr1_lead_time import eval_perception_floor as pfloor
    from scripts.xr1_lead_time import eval_test1_benchmark18 as t1b

    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")

    # 1. Train deployed 148-D Franka grasp MLP STRICTLY on Train-5 of grasp_bundle_dir
    g_eps_all, g_arr, _ = elb.load_libero_bundle(grasp_bundle_dir)
    train5_set = set(lspec.LIBERO10_TRAIN5_TASKS)
    heldout5_set = set(lspec.LIBERO10_HELDOUT5_TASKS)
    g_train_eps = [e for e in g_eps_all if e["task"] in train5_set]
    if not g_train_eps:
        raise RuntimeError(f"No Train-5 episodes found in {grasp_bundle_dir}")

    Xg_all = xvla.build_policy_invariant_matrix(g_arr, g_eps_all, include_wrist=False)
    Xg_tr = np.concatenate([Xg_all[e["start_row"] : e["end_row"]] for e in g_train_eps], axis=0)
    yg_tr = np.concatenate([xvla.any_grasp_label_generic(e)[0] for e in g_train_eps])

    mean = Xg_tr.mean(axis=0, keepdims=True).astype(np.float32)
    std = Xg_tr.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std < 1e-5, 1.0, std).astype(np.float32)

    Xt = torch.from_numpy((Xg_tr - mean) / std).to(device)
    yt = torch.from_numpy(yg_tr.astype(np.float32)).to(device)
    n_pos = int(yg_tr.sum())
    n_neg = len(yg_tr) - n_pos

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
    grasp_th, tr_f1 = xvla._best_f1_threshold(yg_tr, p_tr)

    # 2. Load calibration episodes + VLM arrays
    c_eps_all, c_arr, _ = elb.load_libero_bundle(cal_bundle_dir)
    Xc_all = xvla.build_policy_invariant_matrix(c_arr, c_eps_all, include_wrist=False)

    split_key = str(cal_split).strip().lower()
    if split_key == "train5":
        cal_eps = [e for e in c_eps_all if e["task"] in train5_set]
    elif split_key == "heldout5":
        cal_eps = [e for e in c_eps_all if e["task"] in heldout5_set]
    elif split_key == "all10":
        cal_eps = list(c_eps_all)
    else:
        raise ValueError(f"Unsupported cal_split={cal_split!r}; expected train5, heldout5, or all10")

    same_bundle = grasp_bundle_dir.resolve() == cal_bundle_dir.resolve()

    # Leak-free out-of-task grasp predictions on cal_eps:
    # - On Train-5 of same bundle: LOTO within Train-5 so grasp threshold/scores are out-of-task.
    # - On Held-Out-5 or cross-policy bundle: directly predict with deployed Train-5 grasp MLP!
    cal_grasp_bool: dict[str, np.ndarray] = {}
    if same_bundle and any(e["task"] in train5_set for e in cal_eps):
        for held_task in sorted(train5_set):
            sub_tr = [e for e in g_train_eps if e["task"] != held_task]
            sub_ev = [e for e in cal_eps if e["task"] == held_task]
            if not sub_ev:
                continue
            Xs_tr = np.concatenate([Xg_all[e["start_row"] : e["end_row"]] for e in sub_tr], axis=0)
            ys_tr = np.concatenate([xvla.any_grasp_label_generic(e)[0] for e in sub_tr])
            Xs_ev = np.concatenate([Xc_all[e["start_row"] : e["end_row"]] for e in sub_ev], axis=0)
            ps_tr, ps_ev = pfloor.fit_predict_probe(
                Xs_tr, ys_tr, Xs_ev, device=device, hidden_dim=hidden_dim, epochs=epochs, seed=1
            )
            th_s, _ = xvla._best_f1_threshold(ys_tr, ps_tr)
            c = 0
            for ep in sub_ev:
                ln = ep["end_row"] - ep["start_row"]
                cal_grasp_bool[ep["rollout_id"]] = xvla.causal_smooth_and_threshold_physical(
                    ps_ev[c : c + ln],
                    th_s,
                    replan_steps=int(ep.get("replan_steps") or 5),
                    smooth_env_steps=LIBERO_SMOOTH_ENV_STEPS,
                )
                c += ln

    # Remaining episodes (Held-Out-5 or cross-policy) use the frozen deployed Train-5 MLP
    rem_eps = [e for e in cal_eps if e["rollout_id"] not in cal_grasp_bool]
    if rem_eps:
        X_rem = np.concatenate([Xc_all[e["start_row"] : e["end_row"]] for e in rem_eps], axis=0)
        with torch.no_grad():
            p_rem = torch.sigmoid(
                net(torch.from_numpy((X_rem - mean) / std).to(device)).squeeze(-1)
            ).cpu().numpy()
        c = 0
        for ep in rem_eps:
            ln = ep["end_row"] - ep["start_row"]
            cal_grasp_bool[ep["rollout_id"]] = xvla.causal_smooth_and_threshold_physical(
                p_rem[c : c + ln],
                grasp_th,
                replan_steps=int(ep.get("replan_steps") or 5),
                smooth_env_steps=LIBERO_SMOOTH_ENV_STEPS,
            )
            c += ln

    v_idx = json.loads((cal_vlm_dir / "vlm_index.json").read_text())
    with np.load(cal_vlm_dir / "vlm_scores.npz", allow_pickle=False) as z:
        v_arr = {k: z[k].astype(np.float32) for k in z.files}

    # Build full_physical & grasp_only monitor episodes on cal_eps
    mon_full_eps = elb.build_libero_monitor_episodes(
        cal_eps, cal_grasp_bool, vlm_arrays=v_arr, stage_mode="grasp_and_vlm", clear_threshold=LIBERO_CLEAR_THRESHOLD
    )
    mon_go_eps = elb.build_libero_monitor_episodes(
        cal_eps, cal_grasp_bool, vlm_arrays=None, stage_mode="grasp_only", clear_threshold=LIBERO_CLEAR_THRESHOLD
    )

    succ_full = pilot6._hash_order([e for e in mon_full_eps if e.success], f"libero_live_cal/{split_key}")
    n_succ = len(succ_full)
    if n_succ < 10:
        raise RuntimeError(f"Insufficient calibration successes ({n_succ}) in split={split_key!r}")
    n_cal = max(min(n_succ - 5, math.ceil(n_succ * 2 / 3)), min(n_succ // 2, 19))
    cal_pool = succ_full[:n_cal]
    fit_pool = succ_full[n_cal:] or cal_pool

    params_full = t1b._fit_aligned_universal_params(
        fit_pool, alpha=alpha, loss_ref=LIBERO_LOSS_REF, use_task_stage=False
    )
    cutoffs: dict[str, float | None] = {}
    for arm in ("global_timer", "stage_clock", "global_plus_phys", "full_physical"):
        maxima = [float(np.max(t1b._aligned_channel_scores(e, params_full)[arm])) for e in cal_pool]
        cutoffs[arm] = pilot6._conformal_threshold(maxima, alpha=alpha)

    # Pure zero-VLM grasp_stage_only calibration on exact same fit/cal split
    go_by_rid = {e.rollout_id: e for e in mon_go_eps}
    cal_pool_go = [go_by_rid[e.rollout_id] for e in cal_pool]
    fit_pool_go = [go_by_rid[e.rollout_id] for e in fit_pool]
    params_go = t1b._fit_aligned_universal_params(
        fit_pool_go, alpha=alpha, loss_ref=LIBERO_LOSS_REF, use_task_stage=False
    )
    go_maxima = [float(np.max(t1b._aligned_channel_scores(e, params_go)["stage_clock"])) for e in cal_pool_go]
    cutoffs["no_vlm_grasp_stage"] = pilot6._conformal_threshold(go_maxima, alpha=alpha)

    # Direct VLM Judge ensemble sliding_mean_w4 calibration on exact same cal_pool
    dj_maxima: list[float] = []
    for ep in cal_pool:
        rid = ep.rollout_id
        tracks = []
        for jname in LIBERO_DIRECT_JUDGE_PROMPTS:
            jk = f"{rid}::judge::{jname}::logit_diff"
            if jk in v_arr:
                tracks.append(v_arr[jk])
        if len(tracks) == len(LIBERO_DIRECT_JUDGE_PROMPTS):
            ens = np.mean(np.stack(tracks, axis=0), axis=0)
            traj = elb._aggregate_score_trajectory(ens, "sliding_mean_w4")
            dj_maxima.append(float(np.max(traj)))
    cutoffs["direct_vlm_judge"] = (
        pilot6._conformal_threshold(dj_maxima, alpha=alpha) if len(dj_maxima) >= 5 else None
    )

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
        "benchmark": "libero_10",
        "alpha": float(alpha),
        "cal_split": split_key,
        "prompt_version": str(prompt_version),
        "grasp_bundle_dir": str(grasp_bundle_dir.resolve()),
        "cal_bundle_dir": str(cal_bundle_dir.resolve()),
        "cal_vlm_dir": str(cal_vlm_dir.resolve()),
        "vlm_decision_stride": int(v_idx.get("decision_stride", 4)),
        "clear_threshold": float(LIBERO_CLEAR_THRESHOLD),
        "vlm_ema_alpha": float(LIBERO_VLM_EMA_ALPHA),
        "min_grasp_steps": int(LIBERO_MIN_GRASP_STEPS),
        "latch_steps": int(LIBERO_LATCH_STEPS),
        "gate_delta": float(LIBERO_GATE_DELTA),
        "max_defer_steps": int(LIBERO_GATE_MAX_DEFER_STEPS),
        "n_grasp_train_episodes": len(g_train_eps),
        "n_cal_total_episodes": len(cal_eps),
        "n_fit_successes": len(fit_pool),
        "n_cal_successes": len(cal_pool),
        "grasp_train_f1": round(float(tr_f1), 4),
        "grasp_threshold": round(float(grasp_th), 4),
        "conformal_params": {
            "global_frac_q": float(params_full["global_frac_q"]),
            "stage_frac_q": {k: float(v) for k, v in params_full["stage_frac_q"].items()},
            "pooled_grace": float(params_full["pooled_grace"]),
            "loss_ref": float(params_full["loss_ref"]),
            "stg_offset": float(params_full["stg_offset"]),
            "phys_offset": float(params_full["phys_offset"]),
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
        np.savez(staged / "libero_online_weights.npz", **weights_np)
        (staged / "libero_online_config.json").write_text(json.dumps(config, indent=2) + "\n")
        (staged / "libero_online_weights.npz").replace(output_dir / "libero_online_weights.npz")
        (staged / "libero_online_config.json").replace(output_dir / "libero_online_config.json")

    print(
        f"Saved LIBERO-10 online calibration -> {output_dir}\n"
        f"  split={split_key}, alpha={alpha:.2f}, grasp_th={grasp_th:.3f} (F1={tr_f1:.3f}), "
        f"n_fit={len(fit_pool)}, n_cal={len(cal_pool)}\n"
        f"  cutoffs={config['cutoffs']}",
        flush=True,
    )
    return config


# ---------------------------------------------------------------------------
# Statistical Summary & Exact Paired Sign-Test / Bootstrap Aggregation
# ---------------------------------------------------------------------------


def _comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    return math.factorial(n) // (math.factorial(k) * math.factorial(n - k))


def exact_two_sided_sign_p(wins: int, losses: int) -> float:
    n = int(wins) + int(losses)
    if n == 0:
        return 1.0
    k = min(int(wins), int(losses))
    tail = sum(_comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def _percentile_summary(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def paired_session_contrast(
    records: list[dict[str, Any]],
    arm_a: str,
    arm_b: str,
    *,
    num_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired exact win-loss-tie + task-stratified bootstrap for ``arm_a - arm_b``."""
    wins = losses = ties = 0
    sr_wins = sr_losses = 0
    for r in records:
        a = r["arms"][arm_a]
        b = r["arms"][arm_b]
        sa, sb = bool(a["session_succeeded"]), bool(b["session_succeeded"])
        ba = int(a["total_budget_steps"])
        bb = int(b["total_budget_steps"])
        if sa and not sb:
            wins += 1
            sr_wins += 1
        elif sb and not sa:
            losses += 1
            sr_losses += 1
        elif sa and sb:
            if ba < bb:
                wins += 1
            elif ba > bb:
                losses += 1
            else:
                ties += 1
        else:
            ties += 1

    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        by_task[str(r["task"])].append(r)
    tasks = sorted(by_task)

    def _metrics(sample_by_task: dict[str, list[dict[str, Any]]]) -> tuple[float, float, float]:
        sr_diffs = []
        tot_sa = tot_sb = tot_ba = tot_bb = 0
        tp_pcts = []
        for t in tasks:
            recs = sample_by_task[t]
            n = len(recs)
            sa = sum(1 for x in recs if x["arms"][arm_a]["session_succeeded"])
            sb = sum(1 for x in recs if x["arms"][arm_b]["session_succeeded"])
            ba = sum(int(x["arms"][arm_a]["total_budget_steps"]) for x in recs)
            bb = sum(int(x["arms"][arm_b]["total_budget_steps"]) for x in recs)
            tot_sa += sa
            tot_sb += sb
            tot_ba += ba
            tot_bb += bb
            sr_diffs.append((sa - sb) / float(n))
            tpa = (STEPS_PER_HOUR * sa / ba) if ba > 0 else 0.0
            tpb = (STEPS_PER_HOUR * sb / bb) if bb > 0 else 0.0
            if tpb > 1e-9:
                tp_pcts.append(100.0 * (tpa - tpb) / tpb)
        pool_tpa = (STEPS_PER_HOUR * tot_sa / tot_ba) if tot_ba > 0 else 0.0
        pool_tpb = (STEPS_PER_HOUR * tot_sb / tot_bb) if tot_bb > 0 else 0.0
        pool_pct = 100.0 * (pool_tpa - pool_tpb) / pool_tpb if pool_tpb > 1e-9 else 0.0
        return (
            float(np.mean(sr_diffs)) if sr_diffs else 0.0,
            float(np.mean(tp_pcts)) if tp_pcts else 0.0,
            float(pool_pct),
        )

    pt_sr, pt_mtp, pt_ptp = _metrics(by_task)
    rng = np.random.default_rng(seed)
    boot_sr = np.empty(num_boot, dtype=np.float64)
    boot_mtp = np.empty(num_boot, dtype=np.float64)
    boot_ptp = np.empty(num_boot, dtype=np.float64)
    for bi in range(num_boot):
        samp = {}
        for t in tasks:
            recs = by_task[t]
            idx = rng.integers(0, len(recs), size=len(recs))
            samp[t] = [recs[int(i)] for i in idx]
        boot_sr[bi], boot_mtp[bi], boot_ptp[bi] = _metrics(samp)

    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sr_wins": sr_wins,
        "sr_losses": sr_losses,
        "sign_test_p": round(exact_two_sided_sign_p(wins, losses), 4),
        "mcnemar_sr_p": round(exact_two_sided_sign_p(sr_wins, sr_losses), 4),
        "macro_sr_diff_pp": round(100.0 * pt_sr, 2),
        "macro_sr_diff_ci95_pp": [
            round(100.0 * float(np.percentile(boot_sr, 2.5)), 2),
            round(100.0 * float(np.percentile(boot_sr, 97.5)), 2),
        ],
        "pooled_tp_gain_pct": round(pt_ptp, 2),
        "pooled_tp_gain_ci95_pct": [
            round(float(np.percentile(boot_ptp, 2.5)), 2),
            round(float(np.percentile(boot_ptp, 97.5)), 2),
        ],
        "macro_tp_gain_pct": round(pt_mtp, 2),
        "macro_tp_gain_ci95_pct": [
            round(float(np.percentile(boot_mtp, 2.5)), 2),
            round(float(np.percentile(boot_mtp, 97.5)), 2),
        ],
    }


def _truncate_arm_to_budget(
    arm_rec: dict[str, Any],
    *,
    budget_steps: int,
    reset_overhead_steps: int,
) -> tuple[bool, int, int]:
    """Strictly causal truncation of a recorded live session arm to a smaller budget ``B``."""
    rem = int(budget_steps)
    used = 0
    aborts = 0
    succeeded = False
    for ai, att in enumerate(arm_rec.get("attempts") or []):
        if ai > 0 and reset_overhead_steps > 0:
            if rem <= reset_overhead_steps:
                break
            rem -= int(reset_overhead_steps)
            used += int(reset_overhead_steps)
        st = int(att.get("env_steps", arm_rec.get("total_env_steps", 0)))
        if st <= rem:
            used += st
            rem -= st
            if att.get("aborted"):
                aborts += 1
            if att.get("succeeded"):
                succeeded = True
                break
        else:
            used += rem
            rem = 0
            break
    return succeeded, used, aborts


def aggregate_live_session_records(
    records: list[dict[str, Any]],
    arms: tuple[str, ...],
    *,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate atomic per-session JSON records into the complete live benchmark summary."""
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        by_task[str(r["task"])].append(r)
    tasks = sorted(by_task)

    horizon = int(meta.get("horizon", 520))
    budget_steps = int(meta.get("budget_steps", 2 * horizon))
    reset_overhead = int(meta.get("reset_overhead_steps", 60))
    nested_mults = [m for m in (1.5, 2.0, 3.0) if int(round(m * horizon)) <= budget_steps]

    arms_out: dict[str, Any] = {}
    nested_budgets_out: dict[str, dict[str, Any]] = {}
    all_policy_ms: list[float] = []
    all_env_ms: list[float] = []
    all_grasp_ms: list[float] = []
    all_vlm_rtt_ms: list[float] = []
    all_vlm_srv_ms: list[float] = []
    all_logic_ms: list[float] = []

    for arm in arms:
        n_sess = len(records)
        n_succ = sum(1 for r in records if r["arms"][arm]["session_succeeded"])
        tot_env = sum(int(r["arms"][arm]["total_env_steps"]) for r in records)
        tot_rst = sum(int(r["arms"][arm]["total_reset_steps"]) for r in records)
        tot_bud = sum(int(r["arms"][arm]["total_budget_steps"]) for r in records)
        tot_aborts = sum(int(r["arms"][arm]["num_aborts"]) for r in records)
        tot_wall = sum(float(r["arms"][arm]["wall_sec"]) for r in records)

        # Exact Attempt-0 false-abort audit against paired unmonitored arm
        att0_unmon_succ = 0
        att0_false_aborts = 0
        if "unmonitored" in arms:
            for r in records:
                u_atts = r["arms"]["unmonitored"].get("attempts") or []
                a_atts = r["arms"][arm].get("attempts") or []
                if u_atts and u_atts[0].get("succeeded"):
                    att0_unmon_succ += 1
                    if a_atts and a_atts[0].get("aborted"):
                        att0_false_aborts += 1

        task_summary: dict[str, Any] = {}
        task_tps: list[float] = []
        task_srs: list[float] = []
        for t in tasks:
            trecs = by_task[t]
            ts = sum(1 for r in trecs if r["arms"][arm]["session_succeeded"])
            tb = sum(int(r["arms"][arm]["total_budget_steps"]) for r in trecs)
            ta = sum(int(r["arms"][arm]["num_aborts"]) for r in trecs)
            tp = (STEPS_PER_HOUR * ts / tb) if tb > 0 else 0.0
            sr = ts / float(len(trecs))
            task_tps.append(tp)
            task_srs.append(sr)
            task_summary[t] = {
                "short_name": lspec.LIBERO10_SHORT_NAMES.get(t, t),
                "sessions": len(trecs),
                "session_successes": ts,
                "session_sr": round(sr, 4),
                "total_budget_steps": tb,
                "total_aborts": ta,
                "throughput_per_hour": round(tp, 2),
            }

        for r in records:
            lat = r["arms"][arm].get("latency_samples") or {}
            all_policy_ms.extend(lat.get("policy_infer_ms") or [])
            all_env_ms.extend(lat.get("env_step_ms") or [])
            all_grasp_ms.extend(lat.get("grasp_mlp_ms") or [])
            all_vlm_rtt_ms.extend(lat.get("vlm_rtt_ms") or [])
            all_vlm_srv_ms.extend(lat.get("vlm_server_ms") or [])
            all_logic_ms.extend(lat.get("monitor_logic_ms") or [])

        pool_tp = (STEPS_PER_HOUR * n_succ / tot_bud) if tot_bud > 0 else 0.0
        steps_per_succ = (tot_bud / float(n_succ)) if n_succ > 0 else None
        arms_out[arm] = {
            "sessions": n_sess,
            "session_successes": n_succ,
            "pooled_session_sr": round(n_succ / max(1, n_sess), 4),
            "macro_session_sr": round(float(np.mean(task_srs)) if task_srs else 0.0, 4),
            "pooled_throughput_per_hour": round(pool_tp, 2),
            "macro_throughput_per_hour": round(float(np.mean(task_tps)) if task_tps else 0.0, 2),
            "pooled_steps_per_success": round(steps_per_succ, 1) if steps_per_succ is not None else None,
            "total_env_steps": tot_env,
            "total_reset_steps": tot_rst,
            "total_budget_steps": tot_bud,
            "total_aborts": tot_aborts,
            "att0_unmon_succ": att0_unmon_succ,
            "att0_false_aborts": att0_false_aborts,
            "att0_false_abort_rate": round(att0_false_aborts / max(1, att0_unmon_succ), 4)
            if att0_unmon_succ > 0
            else None,
            "total_wall_sec": round(tot_wall, 1),
            "by_task": task_summary,
        }

    # Exact causal nested budget summaries (1.5H, 2.0H, 3.0H <= budget_steps)
    for mult in nested_mults:
        b_sub = int(round(mult * horizon))
        b_key = f"{mult:.1f}H"
        sub_recs: list[dict[str, Any]] = []
        for r in records:
            sub_arms = {}
            for arm in arms:
                s_ok, s_bud, s_ab = _truncate_arm_to_budget(
                    r["arms"][arm], budget_steps=b_sub, reset_overhead_steps=reset_overhead
                )
                sub_arms[arm] = {
                    "session_succeeded": s_ok,
                    "total_budget_steps": s_bud,
                    "num_aborts": s_ab,
                }
            sub_recs.append({"task": r["task"], "arms": sub_arms})

        arm_stats: dict[str, Any] = {}
        for arm in arms:
            ns = sum(1 for r in sub_recs if r["arms"][arm]["session_succeeded"])
            tb = sum(int(r["arms"][arm]["total_budget_steps"]) for r in sub_recs)
            by_t_tp = []
            for t in tasks:
                tr = [r for r in sub_recs if r["task"] == t]
                ts = sum(1 for r in tr if r["arms"][arm]["session_succeeded"])
                ttb = sum(int(r["arms"][arm]["total_budget_steps"]) for r in tr)
                by_t_tp.append((STEPS_PER_HOUR * ts / ttb) if ttb > 0 else 0.0)
            arm_stats[arm] = {
                "session_successes": ns,
                "sessions": len(sub_recs),
                "pooled_session_sr": round(ns / max(1, len(sub_recs)), 4),
                "pooled_throughput_per_hour": round((STEPS_PER_HOUR * ns / tb) if tb > 0 else 0.0, 2),
                "macro_throughput_per_hour": round(float(np.mean(by_t_tp)) if by_t_tp else 0.0, 2),
            }
        contrasts_sub: dict[str, Any] = {}
        if "unmonitored" in arms:
            for arm in arms:
                if arm != "unmonitored":
                    contrasts_sub[f"{arm}__vs__unmonitored"] = paired_session_contrast(
                        sub_recs, arm, "unmonitored"
                    )
        if "global_timer" in arms:
            for arm in arms:
                if arm != "global_timer":
                    contrasts_sub[f"{arm}__vs__global_timer"] = paired_session_contrast(
                        sub_recs, arm, "global_timer"
                    )
        nested_budgets_out[b_key] = {
            "budget_steps": b_sub,
            "arms": arm_stats,
            "paired_contrasts": contrasts_sub,
        }

    paired_contrasts: dict[str, Any] = {}
    if "unmonitored" in arms:
        for arm in arms:
            if arm != "unmonitored":
                paired_contrasts[f"{arm}__vs__unmonitored"] = paired_session_contrast(
                    records, arm, "unmonitored"
                )
    if "global_timer" in arms:
        for arm in arms:
            if arm != "global_timer":
                paired_contrasts[f"{arm}__vs__global_timer"] = paired_session_contrast(
                    records, arm, "global_timer"
                )

    vlm_stride = int(meta.get("vlm_stride", 4))
    replan_steps = int(meta.get("replan_steps", 5))
    cycle_ms = float(replan_steps) * 50.0  # 250 ms per replan chunk at 20 Hz
    g_mean = float(np.mean(all_grasp_ms)) if all_grasp_ms else 0.0
    m_mean = float(np.mean(all_logic_ms)) if all_logic_ms else 0.0
    v_rtt_mean = float(np.mean(all_vlm_rtt_ms)) if all_vlm_rtt_ms else 0.0
    amort_ms = g_mean + m_mean + v_rtt_mean / float(max(1, vlm_stride))

    return {
        "schema_version": 2,
        "benchmark": "libero_10_live_closed_loop",
        **meta,
        "num_sessions_total": len(records),
        "tasks": tasks,
        "arms": arms_out,
        "paired_contrasts": paired_contrasts,
        "nested_budgets": nested_budgets_out,
        "realtime_latency": {
            "policy_infer": _percentile_summary(all_policy_ms),
            "env_step": _percentile_summary(all_env_ms),
            "grasp_mlp": _percentile_summary(all_grasp_ms),
            "vlm_rtt": _percentile_summary(all_vlm_rtt_ms),
            "vlm_server": _percentile_summary(all_vlm_srv_ms),
            "monitor_logic": _percentile_summary(all_logic_ms),
            "amortized_monitor_ms_per_chunk": round(amort_ms, 3),
            "chunk_period_ms": round(cycle_ms, 1),
            "realtime_budget_pct": round(100.0 * amort_ms / max(1.0, cycle_ms), 2),
        },
    }


# ---------------------------------------------------------------------------
# Live MuJoCo Paired Session Runner (--mode run, runs in robocerebra-pi0)
# ---------------------------------------------------------------------------


def run_single_live_session_arm(
    *,
    arm_name: str,
    env: Any,
    init_states: Any,
    policy_runtime: dict[str, Any],
    goal_specs: list[dict[str, Any]],
    task_lang: str,
    monitor: LiberoOnlineMonitor | None,
    vlm_scorer: Any,
    horizon: int,
    budget_steps: int,
    replan_steps: int,
    wait_steps: int,
    attempt_plan: list[tuple[int, int]],
    reset_overhead_steps: int = 60,
    max_latency_samples: int = 200,
    initial_attempt0: dict[str, Any] | None = None,
    initial_latency_samples: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Execute one complete budget-constrained live MuJoCo session for ``arm_name``.

    When ``initial_attempt0`` is provided (exact Common-Random-Numbers shared Attempt 0),
    Attempt 0 uses the exact shared live rollout outcome up to the arm's first causal
    alarm (zero EGL/CUDA drift before abort), and any unfinished arm proceeds live to
    Attempts 1, 2, ... in MuJoCo until success or budget exhaustion.
    """
    import torch

    if arm_name not in ALL_LIVE_ARMS:
        raise ValueError(f"Unknown arm_name={arm_name!r}; expected one of {ALL_LIVE_ARMS}")

    query_bddl = arm_name in BDDL_VLM_ARMS
    query_judge = arm_name in JUDGE_VLM_ARMS
    uses_monitor = arm_name != "unmonitored"

    rem_budget = int(budget_steps)
    total_env_steps = 0
    total_reset_steps = 0
    num_aborts = 0
    session_succeeded = False
    attempts_log: list[dict[str, Any]] = []

    init_lat = initial_latency_samples or {}
    pol_ms: list[float] = list(init_lat.get("policy_infer_ms") or [])[:max_latency_samples]
    env_ms: list[float] = list(init_lat.get("env_step_ms") or [])[:max_latency_samples]
    grasp_ms: list[float] = list(init_lat.get("grasp_mlp_ms") or [])[:max_latency_samples]
    vlm_rtt_ms: list[float] = list(init_lat.get("vlm_rtt_ms") or [])[:max_latency_samples]
    vlm_srv_ms: list[float] = list(init_lat.get("vlm_server_ms") or [])[:max_latency_samples]
    logic_ms: list[float] = list(init_lat.get("monitor_logic_ms") or [])[:max_latency_samples]

    t_sess0 = time.perf_counter()
    start_attempt_idx = 0

    if initial_attempt0 is not None:
        a0 = dict(initial_attempt0)
        attempts_log.append(a0)
        total_env_steps += int(a0["env_steps"])
        rem_budget -= int(a0["env_steps"])
        if a0.get("aborted"):
            num_aborts += 1
        if a0.get("succeeded"):
            session_succeeded = True
            return {
                "arm": arm_name,
                "session_succeeded": True,
                "total_env_steps": int(total_env_steps),
                "total_reset_steps": 0,
                "total_budget_steps": int(total_env_steps),
                "num_attempts": 1,
                "num_aborts": 0,
                "wall_sec": round(float(a0.get("wall_sec", 0.0)), 2),
                "attempts": attempts_log,
                "latency_samples": {
                    "policy_infer_ms": pol_ms,
                    "env_step_ms": env_ms,
                    "grasp_mlp_ms": grasp_ms,
                    "vlm_rtt_ms": vlm_rtt_ms,
                    "vlm_server_ms": vlm_srv_ms,
                    "monitor_logic_ms": logic_ms,
                },
            }
        start_attempt_idx = 1

    for attempt_idx in range(start_attempt_idx, len(attempt_plan)):
        official_init_idx, torch_seed = attempt_plan[attempt_idx]
        if rem_budget <= 0:
            break
        if attempt_idx > 0 and reset_overhead_steps > 0:
            if rem_budget <= reset_overhead_steps:
                break
            rem_budget -= int(reset_overhead_steps)
            total_reset_steps += int(reset_overhead_steps)

        max_steps_this = min(int(horizon), rem_budget)
        torch.manual_seed(int(torch_seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(torch_seed))

        env.seed(0)
        env.reset()
        obs = env.set_init_state(init_states[int(official_init_idx)])
        for _ in range(int(wait_steps)):
            obs, _, _, _ = env.step(clib.LIBERO_DUMMY_ACTION)

        reset_fn = getattr(policy_runtime["policy"], "reset", None)
        if callable(reset_fn):
            reset_fn()

        full_rgb, wrist_rgb = clib._orient_libero_images(obs)
        if uses_monitor and monitor is not None:
            monitor.start_episode(
                horizon=int(horizon),
                goal_specs=goal_specs,
                task_instruction=task_lang,
            )
            monitor.record_pre_action_obs(obs)

        preds_0 = clib._evaluate_libero_predicates(env, goal_specs)
        step = 0
        succeeded = bool(preds_0["task_success"])
        aborted = False
        abort_step: int | None = None
        defer_count = 0

        while step < max_steps_this and not succeeded:
            # 1. Online causal monitor decision (BEFORE policy inference — zero future leakage)
            if uses_monitor and monitor is not None:
                views_pil = (
                    (Image.fromarray(full_rgb), Image.fromarray(wrist_rgb))
                    if (query_bddl or query_judge)
                    else None
                )
                dec = monitor.step_decision(
                    env_step=step,
                    pil_views=views_pil,
                    vlm_scorer=vlm_scorer if (query_bddl or query_judge) else None,
                    query_bddl_vlm=query_bddl,
                    query_direct_judge=query_judge,
                )
                if len(grasp_ms) < max_latency_samples:
                    grasp_ms.append(round(dec.grasp_mlp_ms, 3))
                    logic_ms.append(round(dec.monitor_logic_ms, 3))
                if dec.vlm_queried and len(vlm_rtt_ms) < max_latency_samples:
                    vlm_rtt_ms.append(round(dec.vlm_rtt_ms, 3))
                    vlm_srv_ms.append(round(dec.vlm_server_ms, 3))
                if dec.gate_deferred:
                    defer_count += 1

                if arm_name == "global_timer":
                    trig = dec.should_abort_global
                elif arm_name == "direct_vlm_judge":
                    trig = dec.should_abort_direct_judge
                elif arm_name == "no_vlm_grasp_stage":
                    trig = dec.should_abort_grasp_stage_only
                elif arm_name == "ours_bb_vlm_ungated":
                    trig = dec.should_abort_ungated
                elif arm_name == "ours_bb_vlm_gated":
                    trig = dec.should_abort_gated
                else:
                    trig = False

                if trig:
                    aborted = True
                    abort_step = int(step)
                    num_aborts += 1
                    break

            # 2. Frozen VLA chunk prediction
            state_8 = clib.build_policy_state_8(obs)
            t0_p = time.perf_counter()
            chunk_np, _, _, _ = clib.predict_chunk_and_hidden(
                policy_runtime, full_rgb, wrist_rgb, state_8, task_lang
            )
            if len(pol_ms) < max_latency_samples:
                pol_ms.append(round((time.perf_counter() - t0_p) * 1000.0, 3))

            # 3. Execute replan_steps in MuJoCo
            n_exec = min(int(replan_steps), len(chunk_np), max_steps_this - step)
            for k in range(n_exec):
                act = chunk_np[k].astype(np.float32)
                t0_e = time.perf_counter()
                obs, _, _done, _info = env.step(act.tolist())
                if len(env_ms) < max_latency_samples:
                    env_ms.append(round((time.perf_counter() - t0_e) * 1000.0, 3))
                step += 1
                full_rgb, wrist_rgb = clib._orient_libero_images(obs)
                if uses_monitor and monitor is not None:
                    monitor.record_executed_action(act)
                    monitor.record_pre_action_obs(obs)

                p_now = clib._evaluate_libero_predicates(env, goal_specs)
                if bool(p_now["task_success"]):
                    succeeded = True
                    break

        total_env_steps += int(step)
        rem_budget -= int(step)
        attempts_log.append(
            {
                "attempt_idx": int(attempt_idx),
                "official_init_idx": int(official_init_idx),
                "torch_seed": int(torch_seed),
                "env_steps": int(step),
                "succeeded": bool(succeeded),
                "aborted": bool(aborted),
                "abort_step": abort_step,
                "gate_defer_decisions": int(defer_count),
            }
        )
        if succeeded:
            session_succeeded = True
            break

    wall_sec = time.perf_counter() - t_sess0
    return {
        "arm": arm_name,
        "session_succeeded": bool(session_succeeded),
        "total_env_steps": int(total_env_steps),
        "total_reset_steps": int(total_reset_steps),
        "total_budget_steps": int(total_env_steps + total_reset_steps),
        "num_attempts": len(attempts_log),
        "num_aborts": int(num_aborts),
        "wall_sec": round(wall_sec, 2),
        "attempts": attempts_log,
        "latency_samples": {
            "policy_infer_ms": pol_ms,
            "env_step_ms": env_ms,
            "grasp_mlp_ms": grasp_ms,
            "vlm_rtt_ms": vlm_rtt_ms,
            "vlm_server_ms": vlm_srv_ms,
            "monitor_logic_ms": logic_ms,
        },
    }


def _build_shared_attempt0_outcomes(
    *,
    arms: tuple[str, ...],
    official_init_idx: int,
    torch_seed: int,
    final_step: int,
    unmonitored_succeeded: bool,
    first_abort_step: dict[str, int | None],
    defer_counts: dict[str, int],
    wall_sec: float,
) -> dict[str, dict[str, Any]]:
    """Construct exact CRN Attempt-0 records for all arms from a shared live Attempt-0 trajectory."""
    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        ab_step = None if arm == "unmonitored" else first_abort_step.get(arm)
        if ab_step is not None:
            out[arm] = {
                "attempt_idx": 0,
                "official_init_idx": int(official_init_idx),
                "torch_seed": int(torch_seed),
                "env_steps": int(ab_step),
                "succeeded": False,
                "aborted": True,
                "abort_step": int(ab_step),
                "gate_defer_decisions": int(defer_counts.get(arm, 0)),
                "wall_sec": round(float(wall_sec), 2),
            }
        else:
            out[arm] = {
                "attempt_idx": 0,
                "official_init_idx": int(official_init_idx),
                "torch_seed": int(torch_seed),
                "env_steps": int(final_step),
                "succeeded": bool(unmonitored_succeeded),
                "aborted": False,
                "abort_step": None,
                "gate_defer_decisions": int(defer_counts.get(arm, 0)),
                "wall_sec": round(float(wall_sec), 2),
            }
    return out


def run_shared_live_attempt0(
    *,
    arms: tuple[str, ...],
    env: Any,
    init_states: Any,
    policy_runtime: dict[str, Any],
    goal_specs: list[dict[str, Any]],
    task_lang: str,
    monitor: LiberoOnlineMonitor,
    vlm_scorer: Any,
    horizon: int,
    budget_steps: int,
    replan_steps: int,
    wait_steps: int,
    official_init_idx: int,
    torch_seed: int,
    max_latency_samples: int = 200,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, list[float]]]]:
    """Run Attempt 0 ONCE live in MuJoCo for exact Common-Random-Numbers pairing across all arms.

    Because no monitor modifies any policy action prior to firing its first abort, evaluating
    all monitors causally on the identical live Attempt-0 execution is mathematically exact CRN
    pairing, eliminates EGL/CUDA drift between identical pre-abort trajectories, guarantees exact
    Attempt-0 false-abort auditing, and cuts live runtime nearly in half.
    """
    import torch

    need_bddl = any(a in BDDL_VLM_ARMS for a in arms)
    need_judge = any(a in JUDGE_VLM_ARMS for a in arms)
    max_steps_0 = min(int(horizon), int(budget_steps))

    torch.manual_seed(int(torch_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(torch_seed))

    env.seed(0)
    env.reset()
    obs = env.set_init_state(init_states[int(official_init_idx)])
    for _ in range(int(wait_steps)):
        obs, _, _, _ = env.step(clib.LIBERO_DUMMY_ACTION)

    reset_fn = getattr(policy_runtime["policy"], "reset", None)
    if callable(reset_fn):
        reset_fn()

    full_rgb, wrist_rgb = clib._orient_libero_images(obs)
    monitor.start_episode(horizon=int(horizon), goal_specs=goal_specs, task_instruction=task_lang)
    monitor.record_pre_action_obs(obs)

    preds_0 = clib._evaluate_libero_predicates(env, goal_specs)
    step = 0
    succeeded = bool(preds_0["task_success"])
    first_abort: dict[str, int | None] = {a: None for a in arms}
    defer_counts: dict[str, int] = {a: 0 for a in arms}

    pol_ms: list[float] = []
    env_ms: list[float] = []
    grasp_ms: list[float] = []
    bddl_rtt_ms: list[float] = []
    bddl_srv_ms: list[float] = []
    logic_ms: list[float] = []

    t0 = time.perf_counter()
    d_idx = 0

    while step < max_steps_0 and not succeeded:
        override_vlm: dict[str, float] | None = None
        override_judge: float | None = None

        if vlm_scorer is not None and (d_idx % monitor.vlm_stride == 0):
            views_pil = (Image.fromarray(full_rgb), Image.fromarray(wrist_rgb))
            if need_bddl and monitor.target_prompts:
                t_vb = time.perf_counter()
                ly, ln, _ = vlm_scorer.score_batch(
                    [(views_pil, q) for q in monitor.target_prompts],
                    batch_size=len(monitor.target_prompts),
                )
                rtt = (time.perf_counter() - t_vb) * 1000.0
                srv = float(getattr(vlm_scorer, "last_server_infer_ms", rtt))
                if len(bddl_rtt_ms) < max_latency_samples:
                    bddl_rtt_ms.append(round(rtt, 3))
                    bddl_srv_ms.append(round(srv, 3))
                override_vlm = {
                    tid: float(ly[i] - ln[i]) for i, tid in enumerate(monitor.target_ids)
                }
            if need_judge and monitor.judge_specs:
                j_prompts = [jp for _, jp, _ in monitor.judge_specs]
                ly_j, ln_j, _ = vlm_scorer.score_batch(
                    [(views_pil, q) for q in j_prompts],
                    batch_size=len(j_prompts),
                )
                j_diffs = [
                    float(ln_j[i] - ly_j[i]) if inv else float(ly_j[i] - ln_j[i])
                    for i, (_, _, inv) in enumerate(monitor.judge_specs)
                ]
                override_judge = float(sum(j_diffs) / max(1, len(j_diffs)))

        dec = monitor.step_decision(
            env_step=step,
            query_bddl_vlm=False,
            query_direct_judge=False,
            override_vlm_logits=override_vlm,
            override_judge_ens=override_judge,
        )
        if len(grasp_ms) < max_latency_samples:
            grasp_ms.append(round(dec.grasp_mlp_ms, 3))
            logic_ms.append(round(dec.monitor_logic_ms, 3))

        if first_abort.get("ours_bb_vlm_gated") is None and dec.gate_deferred:
            defer_counts["ours_bb_vlm_gated"] = defer_counts.get("ours_bb_vlm_gated", 0) + 1

        trig_map = {
            "global_timer": dec.should_abort_global,
            "direct_vlm_judge": dec.should_abort_direct_judge,
            "no_vlm_grasp_stage": dec.should_abort_grasp_stage_only,
            "ours_bb_vlm_ungated": dec.should_abort_ungated,
            "ours_bb_vlm_gated": dec.should_abort_gated,
        }
        for arm in arms:
            if arm != "unmonitored" and first_abort[arm] is None and trig_map.get(arm, False):
                first_abort[arm] = int(step)

        state_8 = clib.build_policy_state_8(obs)
        t0_p = time.perf_counter()
        chunk_np, _, _, _ = clib.predict_chunk_and_hidden(
            policy_runtime, full_rgb, wrist_rgb, state_8, task_lang
        )
        if len(pol_ms) < max_latency_samples:
            pol_ms.append(round((time.perf_counter() - t0_p) * 1000.0, 3))

        n_exec = min(int(replan_steps), len(chunk_np), max_steps_0 - step)
        for k in range(n_exec):
            act = chunk_np[k].astype(np.float32)
            t0_e = time.perf_counter()
            obs, _, _done, _info = env.step(act.tolist())
            if len(env_ms) < max_latency_samples:
                env_ms.append(round((time.perf_counter() - t0_e) * 1000.0, 3))
            step += 1
            full_rgb, wrist_rgb = clib._orient_libero_images(obs)
            monitor.record_executed_action(act)
            monitor.record_pre_action_obs(obs)

            p_now = clib._evaluate_libero_predicates(env, goal_specs)
            if bool(p_now["task_success"]):
                succeeded = True
                break
        d_idx += 1

    wall_sec = time.perf_counter() - t0
    att0_by_arm = _build_shared_attempt0_outcomes(
        arms=arms,
        official_init_idx=official_init_idx,
        torch_seed=torch_seed,
        final_step=step,
        unmonitored_succeeded=succeeded,
        first_abort_step=first_abort,
        defer_counts=defer_counts,
        wall_sec=wall_sec,
    )
    lat_by_arm: dict[str, dict[str, list[float]]] = {}
    for arm in arms:
        lat_by_arm[arm] = {
            "policy_infer_ms": list(pol_ms) if arm == "unmonitored" else [],
            "env_step_ms": list(env_ms) if arm == "unmonitored" else [],
            "grasp_mlp_ms": list(grasp_ms) if arm == "ours_bb_vlm_gated" else [],
            "vlm_rtt_ms": list(bddl_rtt_ms) if arm == "ours_bb_vlm_gated" else [],
            "vlm_server_ms": list(bddl_srv_ms) if arm == "ours_bb_vlm_gated" else [],
            "monitor_logic_ms": list(logic_ms) if arm == "ours_bb_vlm_gated" else [],
        }
    return att0_by_arm, lat_by_arm


def _resolve_task_indices(task_split: str, explicit_indices: list[int] | None) -> list[int]:
    if explicit_indices:
        return [int(x) for x in explicit_indices]
    sk = str(task_split).strip().lower()
    if sk == "heldout5":
        return [lspec.LIBERO10_TASKS.index(t) for t in lspec.LIBERO10_HELDOUT5_TASKS]
    if sk == "train5":
        return [lspec.LIBERO10_TASKS.index(t) for t in lspec.LIBERO10_TRAIN5_TASKS]
    if sk == "all10":
        return list(range(len(lspec.LIBERO10_TASKS)))
    raise ValueError(f"Unsupported task_split={task_split!r}; expected heldout5, train5, or all10")


def run_live_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sess_dir = out_dir / "sessions"
    sess_dir.mkdir(exist_ok=True)

    arms = tuple(args.arms)
    for a in arms:
        if a not in ALL_LIVE_ARMS:
            raise ValueError(f"Unknown arm {a!r}; expected subset of {ALL_LIVE_ARMS}")

    calib_dir = Path(args.calib_dir)
    calib_cfg = json.loads((calib_dir / "libero_online_config.json").read_text())
    prompt_version = str(args.prompt_version or calib_cfg.get("prompt_version", "v2"))
    horizon = int(args.max_steps)
    budget_steps = int(round(float(args.budget_mult) * horizon))
    replan_steps = int(args.replan_steps)
    vlm_stride = int(args.vlm_stride)
    reset_overhead = int(args.reset_overhead_steps)
    n_sessions_per_task = int(args.sessions_per_task)
    task_indices = _resolve_task_indices(args.task_split, args.task_indices)

    meta = {
        "model_family": str(args.model_family),
        "checkpoint": str(args.checkpoint or clib.DEFAULT_CHECKPOINTS[args.model_family]),
        "calib_dir": str(calib_dir.resolve()),
        "cal_split": calib_cfg.get("cal_split"),
        "alpha": calib_cfg.get("alpha"),
        "prompt_version": prompt_version,
        "task_split": str(args.task_split),
        "sessions_per_task": n_sessions_per_task,
        "horizon": horizon,
        "budget_mult": float(args.budget_mult),
        "budget_steps": budget_steps,
        "reset_overhead_steps": reset_overhead,
        "replan_steps": replan_steps,
        "vlm_stride": vlm_stride,
        "seed_base": int(args.seed_base),
        "same_init_on_retry": bool(args.same_init_on_retry),
        "shared_attempt0_crn": not bool(args.no_shared_attempt0),
        "arms_order": list(arms),
    }

    if not args.merge_only:
        libero_root = Path(args.libero_root)
        if str(libero_root) not in sys.path:
            sys.path.insert(0, str(libero_root))
        clib.write_libero_config(libero_root, out_dir / ".libero_cfg")
        clib._patch_torch_load_weights_only_false()

        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv

        needs_vlm = any(a in BDDL_VLM_ARMS or a in JUDGE_VLM_ARMS for a in arms)
        vlm_client: LiberoVLMHTTPClient | None = None
        if needs_vlm:
            if not args.vlm_url:
                raise ValueError("--vlm-url is required when running VLM-enabled arms")
            vlm_client = LiberoVLMHTTPClient(args.vlm_url, timeout=90.0)
            hinfo = vlm_client.health()
            print(f"Verified live VLM HTTP server at {args.vlm_url}: {hinfo}", flush=True)

        monitor = LiberoOnlineMonitor.from_calib_dir(
            calib_dir,
            replan_steps=replan_steps,
            vlm_stride=vlm_stride,
            prompt_version=prompt_version,
        )
        policy_runtime = clib.load_lerobot_policy(
            args.model_family,
            meta["checkpoint"],
            device_str=args.device,
            disable_compile=bool(args.no_compile),
        )

        suite = benchmark.get_benchmark_dict()["libero_10"]()
        all_jobs = [(ti, s_idx) for ti in task_indices for s_idx in range(n_sessions_per_task)]
        shard_jobs = [
            job for i, job in enumerate(all_jobs) if i % int(args.num_shards) == int(args.shard_idx)
        ]

        # Group shard_jobs by task_idx so MuJoCo env is built once per task
        by_ti: dict[int, list[int]] = collections.defaultdict(list)
        for ti, s_idx in shard_jobs:
            by_ti[ti].append(s_idx)

        max_attempts = max(4, int(math.ceil(budget_steps / 80.0)) + 2)
        t_start = time.time()
        completed_new = 0

        try:
            for ti in sorted(by_ti):
                task = suite.get_task(ti)
                task_name = str(task.name)
                short = lspec.LIBERO10_SHORT_NAMES.get(task_name, f"Task{ti:02d}")
                task_lang = str(task.language)
                bddl_file = suite.get_task_bddl_file_path(ti)
                init_states = suite.get_task_init_states(ti)
                n_init = len(init_states)

                pending_sessions = []
                for s_idx in by_ti[ti]:
                    sf = sess_dir / f"{short}_s{s_idx:02d}.json"
                    if sf.is_file():
                        continue
                    pending_sessions.append(s_idx)
                if not pending_sessions:
                    print(f"[Task {ti} {short}] All {len(by_ti[ti])} sessions cached, skipping.", flush=True)
                    continue

                print(
                    f"\n=== [Task {ti} {short}] Running {len(pending_sessions)}/{len(by_ti[ti])} "
                    f"paired live sessions ({len(arms)} arms, B={budget_steps}, R={reset_overhead}) ===",
                    flush=True,
                )
                env = OffScreenRenderEnv(
                    bddl_file_name=bddl_file, camera_heights=256, camera_widths=256
                )
                try:
                    goal_specs = lspec.extract_goal_specs(
                        env.env.parsed_problem["goal_state"],
                        task_instruction=task_lang,
                        prompt_version=prompt_version,
                    )
                    for s_idx in pending_sessions:
                        attempt_plan: list[tuple[int, int]] = []
                        base_init = (int(args.init_offset) + int(s_idx)) % n_init
                        for att_i in range(max_attempts):
                            init_i = (
                                base_init
                                if args.same_init_on_retry
                                else (base_init + 17 * att_i) % n_init
                            )
                            t_seed = int(args.seed_base) + 1000 * int(ti) + 20 * int(s_idx) + int(att_i)
                            attempt_plan.append((init_i, t_seed))

                        t_s = time.time()
                        arm_results: dict[str, Any] = {}
                        shared_att0: dict[str, dict[str, Any]] | None = None
                        shared_lat: dict[str, dict[str, list[float]]] | None = None
                        if not bool(args.no_shared_attempt0):
                            shared_att0, shared_lat = run_shared_live_attempt0(
                                arms=arms,
                                env=env,
                                init_states=init_states,
                                policy_runtime=policy_runtime,
                                goal_specs=goal_specs,
                                task_lang=task_lang,
                                monitor=monitor,
                                vlm_scorer=vlm_client,
                                horizon=horizon,
                                budget_steps=budget_steps,
                                replan_steps=replan_steps,
                                wait_steps=int(args.wait_steps),
                                official_init_idx=attempt_plan[0][0],
                                torch_seed=attempt_plan[0][1],
                            )

                        for arm_name in arms:
                            arm_results[arm_name] = run_single_live_session_arm(
                                arm_name=arm_name,
                                env=env,
                                init_states=init_states,
                                policy_runtime=policy_runtime,
                                goal_specs=goal_specs,
                                task_lang=task_lang,
                                monitor=monitor if arm_name != "unmonitored" else None,
                                vlm_scorer=vlm_client,
                                horizon=horizon,
                                budget_steps=budget_steps,
                                replan_steps=replan_steps,
                                wait_steps=int(args.wait_steps),
                                attempt_plan=attempt_plan,
                                reset_overhead_steps=reset_overhead,
                                initial_attempt0=(
                                    shared_att0[arm_name] if shared_att0 is not None else None
                                ),
                                initial_latency_samples=(
                                    shared_lat[arm_name] if shared_lat is not None else None
                                ),
                            )

                        rec = {
                            "task_idx": int(ti),
                            "task": task_name,
                            "short_name": short,
                            "session_idx": int(s_idx),
                            "budget_steps": int(budget_steps),
                            "reset_overhead_steps": int(reset_overhead),
                            "attempt_plan": [
                                {"official_init_idx": int(i), "torch_seed": int(sd)}
                                for i, sd in attempt_plan
                            ],
                            "arms": arm_results,
                        }
                        sf = sess_dir / f"{short}_s{s_idx:02d}.json"
                        tmp_sf = sess_dir / f"{short}_s{s_idx:02d}.tmp.json"
                        tmp_sf.write_text(json.dumps(rec, indent=2) + "\n")
                        tmp_sf.replace(sf)
                        completed_new += 1

                        compact = " | ".join(
                            f"{a[:10]}={'S' if arm_results[a]['session_succeeded'] else 'F'}"
                            f"({arm_results[a]['total_budget_steps']}st,{arm_results[a]['num_aborts']}ab)"
                            for a in arms
                        )
                        print(
                            f"  [{short} s{s_idx:02d}] {compact} ({time.time() - t_s:.1f}s)",
                            flush=True,
                        )
                finally:
                    env.close()
        finally:
            if policy_runtime.get("hook_handle") is not None:
                policy_runtime["hook_handle"].remove()

        print(
            f"Shard {args.shard_idx}/{args.num_shards} finished ({completed_new} new sessions "
            f"in {time.time() - t_start:.1f}s).",
            flush=True,
        )
        if int(args.num_shards) > 1:
            return {"mode": "shard_complete", "shard_idx": int(args.shard_idx)}

    # Merge all available session JSONs and write live_closed_loop_summary.json
    records = [json.loads(p.read_text()) for p in sorted(sess_dir.glob("*_s*.json")) if not p.name.endswith(".tmp.json")]
    if not records:
        raise RuntimeError(f"No completed session JSONs found under {sess_dir}")

    summary = aggregate_live_session_records(records, arms, meta=meta)
    tmp_sum = out_dir / "live_closed_loop_summary.tmp.json"
    tmp_sum.write_text(json.dumps(summary, indent=2) + "\n")
    tmp_sum.replace(out_dir / "live_closed_loop_summary.json")

    print("\n================ LIBERO-10 LIVE CLOSED-LOOP SUMMARY ================", flush=True)
    for arm in arms:
        st = summary["arms"][arm]
        print(
            f"  {arm:22s} | SR={st['session_successes']:3d}/{st['sessions']:3d} "
            f"({100*st['pooled_session_sr']:5.1f}%) | "
            f"PoolTP={st['pooled_throughput_per_hour']:6.2f}/hr | "
            f"MacroTP={st['macro_throughput_per_hour']:6.2f}/hr | "
            f"Aborts={st['total_aborts']:3d} | Att0FA={st['att0_false_aborts']}/{st['att0_unmon_succ']}",
            flush=True,
        )
    print("--- Paired Contrasts ---", flush=True)
    for ck, cv in summary["paired_contrasts"].items():
        print(
            f"  {ck:42s} | W-L-T={cv['wins']}-{cv['losses']}-{cv['ties']} (p={cv['sign_test_p']:.4f}) | "
            f"PoolTP={cv['pooled_tp_gain_pct']:+.2f}% {cv['pooled_tp_gain_ci95_pct']} | "
            f"MacroTP={cv['macro_tp_gain_pct']:+.2f}% | MacroSR={cv['macro_sr_diff_pp']:+.2f}pp",
            flush=True,
        )
    for bk, bv in (summary.get("nested_budgets") or {}).items():
        print(f"--- Nested Causal Budget {bk} (B={bv['budget_steps']}) ---", flush=True)
        for arm in arms:
            st = bv["arms"][arm]
            print(
                f"  {arm:22s} | SR={st['session_successes']:3d}/{st['sessions']:3d} "
                f"({100*st['pooled_session_sr']:5.1f}%) | PoolTP={st['pooled_throughput_per_hour']:6.2f}/hr | "
                f"MacroTP={st['macro_throughput_per_hour']:6.2f}/hr",
                flush=True,
            )
    print(f"Latency: {summary['realtime_latency']}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("calibrate", "run"), required=True)

    # Calibrate arguments
    parser.add_argument("--grasp-bundle", type=Path, default=None)
    parser.add_argument("--cal-bundle", type=Path, default=None)
    parser.add_argument("--cal-vlm", type=Path, default=None)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--cal-split", choices=("train5", "heldout5", "all10"), default="train5")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)

    # Shared / Run arguments
    parser.add_argument("--calib-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-version", choices=("v1", "v2"), default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model-family", choices=("pi0", "pi05"), default="pi0")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--libero-root", type=Path, default=clib.DEFAULT_LIBERO_ROOT)
    parser.add_argument("--vlm-url", type=str, default=None)
    parser.add_argument("--task-split", choices=("heldout5", "train5", "all10"), default="heldout5")
    parser.add_argument("--task-indices", type=int, nargs="*", default=None)
    parser.add_argument("--sessions-per-task", type=int, default=16)
    parser.add_argument("--arms", type=str, nargs="+", default=list(DEFAULT_LIVE_ARMS))
    parser.add_argument("--max-steps", type=int, default=520)
    parser.add_argument("--budget-mult", type=float, default=2.0)
    parser.add_argument("--reset-overhead-steps", type=int, default=60)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--vlm-stride", type=int, default=4)
    parser.add_argument("--wait-steps", type=int, default=10)
    parser.add_argument("--seed-base", type=int, default=50000)
    parser.add_argument("--init-offset", type=int, default=0)
    parser.add_argument("--same-init-on-retry", action="store_true")
    parser.add_argument("--no-shared-attempt0", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "calibrate":
        if not (args.grasp_bundle and args.cal_bundle and args.cal_vlm):
            parser.error("--mode calibrate requires --grasp-bundle, --cal-bundle, and --cal-vlm")
        calibrate_libero_online_bundle(
            grasp_bundle_dir=args.grasp_bundle,
            cal_bundle_dir=args.cal_bundle,
            cal_vlm_dir=args.cal_vlm,
            output_dir=args.output_dir,
            alpha=float(args.alpha),
            cal_split=str(args.cal_split),
            prompt_version=str(args.prompt_version or "v2"),
            hidden_dim=int(args.hidden_dim),
            epochs=int(args.epochs),
            device_str=str(args.device),
        )
    else:
        if args.calib_dir is None:
            parser.error("--mode run requires --calib-dir")
        run_live_benchmark(args)


if __name__ == "__main__":
    main()
