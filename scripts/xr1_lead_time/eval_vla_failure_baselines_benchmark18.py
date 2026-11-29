"""Standard VLA failure-detection baselines on the 18-task (360-rollout) benchmark.

Evaluates canonical VLA failure detectors on the exact same synchronized 360-rollout
bundle (``perception_features.npz`` + optional raw rollout dirs for exact SAFE
STAC-Single action-chunk inconsistency) under the exact same 5% nominal FPR
split-conformal protocols as our physical-consequence monitor (Section 12):

1. **Unsupervised / success-only OOD & action-inconsistency baselines**
   (fitted strictly on ``fit_pool`` successful episodes; disjoint ``cal_pool``):
   - ``stac_single`` (official SAFE temporal action-chunk inconsistency; falls back
     to adjacent-chunk L2 delta if raw ``policy_action_chunks`` are not supplied)
   - ``action_chunk_dispersion`` (within-chunk action variance / spread)
   - ``mahalanobis_dit_pca64`` (PCA-64 Mahalanobis distance in XR-1 DiT space)
   - ``knn_cosine_dit_k5`` (cosine k-NN distance in XR-1 DiT space)
   - ``mahalanobis_siglip3cam_pca64`` (PCA-64 visual OOD in 3-cam SigLIP space)
   - ``knn_cosine_siglip3cam_k5`` (cosine k-NN visual OOD in 3-cam SigLIP space)
   - ``mahalanobis_proprio_pca32`` (black-box kinematic/proprio OOD)
   Each evaluated under causal ``running_max`` and ``running_mean`` (plus
   ``cumulative_sum`` on ``mahalanobis_dit`` / ``stac_single`` to expose
   elapsed-time accumulation effects transparently).

2. **Supervised SAFE failure classifiers** (``SafeMLP``, cumulative ``SafeMLP``,
   and ``SafeLSTM`` from ``robocasa.recovery.safe.models``, trained strictly on
   ``fit_pool`` episode labels with zero overlap with conformal ``cal_pool``):
   - ``safe_mlp_dit``, ``safe_mlp_cum_dit``, ``safe_lstm_dit``
   - ``safe_mlp_siglip3cam``, ``safe_mlp_proprio``, ``safe_mlp_all_fused``

3. **Three apples-to-apples 5% FPR protocols** (every baseline evaluated BOTH
   standalone AND channel-aligned with the zero-centered global clock floor):
   - **All-18-Task 5-Fold Split-Conformal** (360 rollouts, 193S / 167F)
   - **Protocol 2A (10-Train → 8-Held-Out Unseen Tasks, 5-fold cal within Held-Out-8)**
   - **Protocol 2B (True Zero-Shot Transfer: fit AND calibrate strictly on 10 Train tasks,
     ZERO held-out data even for calibration!)**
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

import numpy as np

from robocasa.recovery.safe.offline_detector_baselines import aggregate_scores, stac_single
from . import analyze_recovery_pilot6 as pilot6
from . import eval_test1_benchmark18 as t1b


def _episode_id_hash(rid: str, salt: str) -> bytes:
    return hashlib.sha256(f"vla-base-v1/{salt}/{rid}".encode()).digest()


def _hash_order_dicts(episodes: list[dict], salt: str) -> list[dict]:
    return sorted(episodes, key=lambda e: _episode_id_hash(e["rollout_id"], salt))


def _stratified_folds(episodes: list[dict], num_folds: int = 5) -> list[list[dict]]:
    groups: dict[tuple[bool, str], list[dict]] = defaultdict(list)
    for ep in episodes:
        groups[(bool(ep["success"]), ep["task"])].append(ep)
    folds: list[list[dict]] = [[] for _ in range(num_folds)]
    offset = 0
    for key in sorted(groups):
        for ep in sorted(
            groups[key],
            key=lambda e: hashlib.sha256(f"pilot6-v1/fold/{e['rollout_id']}".encode()).digest(),
        ):
            folds[offset % num_folds].append(ep)
            offset += 1
    return folds


def _to_minimal_episode_data(ep: dict) -> pilot6.EpisodeData:
    ds = np.asarray(ep["decision_steps"], dtype=int)
    n = len(ds)
    return pilot6.EpisodeData(
        rollout_id=ep["rollout_id"],
        task=ep["task"],
        seed=int(ep.get("seed", 0)),
        success=bool(ep["success"]),
        horizon=int(ep["horizon"]),
        num_steps=int(ep["num_steps"]),
        decision_steps=ds,
        decision_stages=["s0"] * n,
        stage_entries={"s0": 0},
        stage_durations={},
        release_only_age=np.full(n, -np.inf, dtype=float),
        missed_effect_age=np.full(n, -np.inf, dtype=float),
        loss_age=np.full(n, -np.inf, dtype=float),
        placement_delays=[],
        attempts=[],
        losses=[],
        wrong_grasp_events=[],
    )


def fit_score_mahalanobis_pca(
    X_fit: np.ndarray,
    X_eval: np.ndarray,
    *,
    pca_dim: int = 64,
    reg: float = 1e-3,
    max_fit_rows: int = 30000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy PCA-regularized Mahalanobis distance fitted strictly on ``X_fit``."""
    Xf = np.asarray(X_fit, dtype=np.float32)
    Xe = np.asarray(X_eval, dtype=np.float32)
    if len(Xf) > max_fit_rows:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(Xf), size=max_fit_rows, replace=False))
        Xf_sub = Xf[idx]
    else:
        Xf_sub = Xf

    mu = Xf_sub.mean(axis=0, keepdims=True)
    sd = np.maximum(Xf_sub.std(axis=0, keepdims=True), 1e-5)
    Zf_sub = ((Xf_sub - mu) / sd).astype(np.float64)

    # Economy SVD via covariance when D <= N or direct SVD on Zf_sub
    k = int(min(pca_dim, Zf_sub.shape[0] - 1, Zf_sub.shape[1]))
    if k < 1:
        return np.zeros(len(Xf), dtype=np.float32), np.zeros(len(Xe), dtype=np.float32)
    if Zf_sub.shape[1] <= 2048:
        cov = (Zf_sub.T @ Zf_sub) / max(1, len(Zf_sub) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1][:k]
        V = eigvecs[:, order].astype(np.float32)
        lam = np.maximum(eigvals[order], 0.0).astype(np.float32) + float(reg)
    else:
        # Random-projection / Gram fallback for wide features (e.g., 3456-d 3-cam SigLIP)
        rng = np.random.default_rng(seed)
        oversamp = min(Zf_sub.shape[1], k + 16)
        omega = rng.standard_normal((Zf_sub.shape[1], oversamp))
        Y = Zf_sub @ omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        B = Q.T @ Zf_sub
        _, s, vt = np.linalg.svd(B, full_matrices=False)
        V = vt[:k].T.astype(np.float32)
        lam = ((s[:k] ** 2) / max(1, len(Zf_sub) - 1)).astype(np.float32) + float(reg)

    inv_sqrt_lam = (1.0 / np.sqrt(lam)).astype(np.float32)

    def _dist(X_in: np.ndarray) -> np.ndarray:
        out = np.empty(len(X_in), dtype=np.float32)
        bs = 8192
        for s0 in range(0, len(X_in), bs):
            z = (X_in[s0 : s0 + bs] - mu) / sd
            proj = (z @ V) * inv_sqrt_lam
            out[s0 : s0 + bs] = np.sqrt(np.sum(proj * proj, axis=1))
        return out

    return _dist(Xf), _dist(Xe)


def fit_score_knn_cosine(
    X_fit: np.ndarray,
    X_eval: np.ndarray,
    *,
    k: int = 5,
    max_bank_rows: int = 12000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy cosine k-NN OOD distance (``1 - mean_top_k_cos``) fitted on ``X_fit``."""
    Xf = np.asarray(X_fit, dtype=np.float32)
    Xe = np.asarray(X_eval, dtype=np.float32)
    if len(Xf) > max_bank_rows:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(Xf), size=max_bank_rows, replace=False))
        bank = Xf[idx]
    else:
        bank = Xf

    def _l2_norm(A: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(A, axis=1, keepdims=True)
        return A / np.maximum(n, 1e-6)

    B = _l2_norm(bank)  # (M, D)
    k_eff = max(1, min(int(k), len(B)))

    def _score(X_in: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        U = _l2_norm(X_in)
        out = np.empty(len(U), dtype=np.float32)
        bs = 512
        k_q = min(len(B), k_eff + (1 if exclude_self else 0))
        for s0 in range(0, len(U), bs):
            sims = U[s0 : s0 + bs] @ B.T  # (b, M)
            if k_q < len(B):
                part = np.partition(sims, len(B) - k_q, axis=1)[:, -k_q:]
            else:
                part = sims
            part_sorted = np.sort(part, axis=1)[:, ::-1]
            top_k = part_sorted[:, 1 : 1 + k_eff] if (exclude_self and part_sorted.shape[1] > k_eff) else part_sorted[:, :k_eff]
            out[s0 : s0 + bs] = 1.0 - np.mean(top_k, axis=1)
        return out

    return _score(Xf, exclude_self=True), _score(Xe, exclude_self=False)


def compute_action_chunk_dispersion(arrays: dict[str, np.ndarray], ep: dict) -> np.ndarray:
    """Strictly causal within-chunk action std norm at each policy decision."""
    s0, e0 = int(ep["start_row"]), int(ep["end_row"])
    ch = arrays["action_chunks"][s0:e0].astype(np.float32)
    a_dim = ch.shape[1] // 3
    ch_std = ch[:, a_dim : 2 * a_dim]
    return np.linalg.norm(ch_std, axis=1).astype(np.float64)


def compute_adjacent_chunk_delta(arrays: dict[str, np.ndarray], ep: dict) -> np.ndarray:
    """Strictly causal adjacent predicted-chunk L2 discontinuity (fallback if STAC unavailable)."""
    s0, e0 = int(ep["start_row"]), int(ep["end_row"])
    ch = arrays["action_chunks"][s0:e0].astype(np.float32)
    a_dim = ch.shape[1] // 3
    ch_mean = ch[:, :a_dim]
    out = np.zeros(len(ch_mean), dtype=np.float64)
    if len(ch_mean) > 1:
        out[1:] = np.linalg.norm(ch_mean[1:] - ch_mean[:-1], axis=1)
    return out


def load_raw_stac_scores(
    run_roots: list[Path] | None,
    episodes: list[dict],
    exec_horizon: int = 16,
) -> dict[str, np.ndarray]:
    """Load exact official SAFE ``stac_single`` trajectories from raw rollout feature NPZs."""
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

    stac_by_rid: dict[str, np.ndarray] = {}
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
        ep_exec = int(ep.get("replan_steps") or exec_horizon)
        if chunks.ndim == 3 and len(chunks) == n_dec and chunks.shape[1] > ep_exec:
            stac_by_rid[rid] = stac_single(chunks, ep_exec)
    return stac_by_rid


def _fit_predict_safe_model(
    X_all: np.ndarray,
    fit_eps: list[dict],
    eval_eps: list[dict],
    *,
    model_type: str = "mlp",
    cumulative_mlp: bool = False,
    hidden_dim: int = 256,
    num_layers: int = 2,
    epochs: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    seed: int = 0,
    device=None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Train official SAFE ``SafeMLP`` / cumulative ``SafeMLP`` / ``SafeLSTM`` on ``fit_eps``."""
    import torch
    from robocasa.recovery.safe.models import ModelConfig, make_model, masked_binary_cross_entropy

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fit_mat = np.concatenate([X_all[e["start_row"] : e["end_row"]] for e in fit_eps], axis=0)
    mu = fit_mat.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(fit_mat.std(axis=0, keepdims=True), 1e-5).astype(np.float32)

    def _pack_episodes(eps_list: list[dict]):
        seqs = [((X_all[e["start_row"] : e["end_row"]] - mu) / sd).astype(np.float32) for e in eps_list]
        lengths = np.array([len(s) for s in seqs], dtype=np.int64)
        max_len = int(lengths.max())
        d = seqs[0].shape[1]
        X_pad = np.zeros((len(seqs), max_len, d), dtype=np.float32)
        mask = np.zeros((len(seqs), max_len), dtype=np.float32)
        for i, s in enumerate(seqs):
            X_pad[i, : len(s)] = s
            mask[i, : len(s)] = 1.0
        labels = np.array([0.0 if e["success"] else 1.0 for e in eps_list], dtype=np.float32)
        return X_pad, lengths, mask, labels

    X_tr, L_tr, M_tr, y_tr = _pack_episodes(fit_eps)
    n_fail = float(y_tr.sum())
    n_succ = float(len(y_tr) - n_fail)
    if n_fail == 0 or n_succ == 0:
        c = float(n_fail > 0)
        return (
            {e["rollout_id"]: np.full(e["end_row"] - e["start_row"], c, dtype=np.float64) for e in fit_eps},
            {e["rollout_id"]: np.full(e["end_row"] - e["start_row"], c, dtype=np.float64) for e in eval_eps},
        )

    torch.manual_seed(seed)
    cfg = ModelConfig(
        model_type=model_type,
        input_dim=int(X_tr.shape[2]),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=0.15 if model_type == "lstm" else 0.0,
        cumulative_mlp=cumulative_mlp,
    )
    model = make_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    Xt = torch.from_numpy(X_tr).to(device)
    Lt = torch.from_numpy(L_tr).to(device)
    Mt = torch.from_numpy(M_tr).to(device)
    yt = torch.from_numpy(y_tr).to(device)
    # Class-balanced weights matching official SAFE training
    w_succ = len(y_tr) / (2.0 * n_succ)
    w_fail = len(y_tr) / (2.0 * n_fail)

    batch_size = 32
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(len(fit_eps))
        for b0 in range(0, len(fit_eps), batch_size):
            idx = perm[b0 : b0 + batch_size]
            opt.zero_grad(set_to_none=True)
            scores = model(Xt[idx], Lt[idx])
            if cumulative_mlp:
                # Official SAFE cumulative MLP outputs cumulative sum; apply BCE on sigmoid(score - 1) or
                # match official SAFE: supervise per-step sigmoid outputs before cumsum during training!
                # Wait: SafeMLP(cumulative=True) returns torch.cumsum(sigmoid(...)), which can exceed 1.0,
                # so BCE cannot be called directly on cumsum > 1! Train on step sigmoid, evaluate cumsum.
                raw_step = model.projector(Xt[idx]).squeeze(-1)
                loss = masked_binary_cross_entropy(raw_step, yt[idx], Mt[idx], class_weights=(w_succ, w_fail))
            else:
                loss = masked_binary_cross_entropy(scores, yt[idx], Mt[idx], class_weights=(w_succ, w_fail))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    def _predict_dict(eps_list: list[dict]) -> dict[str, np.ndarray]:
        Xp, Lp, _, _ = _pack_episodes(eps_list)
        out = {}
        with torch.no_grad():
            for b0 in range(0, len(eps_list), 64):
                xb = torch.from_numpy(Xp[b0 : b0 + 64]).to(device)
                lb = torch.from_numpy(Lp[b0 : b0 + 64]).to(device)
                sc = model(xb, lb).cpu().numpy()
                for j, ep in enumerate(eps_list[b0 : b0 + 64]):
                    out[ep["rollout_id"]] = sc[j, : int(Lp[b0 + j])].astype(np.float64)
        return out

    res_fit = _predict_dict(fit_eps)
    res_ev = _predict_dict(eval_eps)
    del model, Xt, Lt, Mt, yt
    return res_fit, res_ev


def calibrate_and_evaluate_score_trajectories(
    fit_succ: list[dict],
    cal_succ: list[dict],
    eval_eps: list[dict],
    scores_fit_succ: dict[str, np.ndarray],
    scores_cal_succ: dict[str, np.ndarray],
    scores_eval: dict[str, np.ndarray],
    *,
    alpha: float = 0.05,
) -> tuple[dict[str, int | None], dict[str, int | None], dict[str, int | None], dict[str, float]]:
    """Calibrate one causal score trajectory strictly on ``fit_succ`` + disjoint ``cal_succ``.

    Returns ``(alarms_global, alarms_standalone, alarms_aligned_with_G, eval_ep_max_scores)``.
    """
    ep_fracs = [float(e["num_steps"]) / float(e["horizon"]) for e in fit_succ]
    global_frac_q = t1b._quantile_upper(ep_fracs, 1.0 - alpha) if ep_fracs else 1.0

    # Fit-pool 95th-percentile quantile & scale of the baseline score for exact channel alignment!
    fit_maxima = [float(np.max(scores_fit_succ[e["rollout_id"]])) for e in fit_succ]
    s_q95 = t1b._quantile_upper(fit_maxima, 1.0 - alpha) if fit_maxima else 0.0
    s_med = float(np.median(fit_maxima)) if fit_maxima else 0.0
    # Match IQR/tail scale to excess-horizon fraction (~0.25) so neither channel dominates
    s_scale = max(1e-4, abs(s_q95 - s_med))

    def _g_raw(ep: dict) -> np.ndarray:
        return np.asarray(ep["decision_steps"], dtype=float) / float(ep["horizon"])

    def _g_centered(ep: dict) -> np.ndarray:
        h = float(ep["horizon"])
        return np.asarray(ep["decision_steps"], dtype=float) / h - global_frac_q + 1.0 / h

    def _aligned(ep: dict, s_arr: np.ndarray) -> np.ndarray:
        # Align 95th percentile on fit_succ to 0.0 and normalize excess to ~0.25 horizon scale
        s_norm = (np.asarray(s_arr, dtype=float) - s_q95) / (4.0 * s_scale)
        return np.maximum(_g_centered(ep), s_norm)

    # Exact finite-sample split-conformal cutoffs on disjoint cal_succ
    g_max = [float(np.max(_g_raw(e))) for e in cal_succ]
    st_max = [float(np.max(scores_cal_succ[e["rollout_id"]])) for e in cal_succ]
    al_max = [float(np.max(_aligned(e, scores_cal_succ[e["rollout_id"]]))) for e in cal_succ]

    def _conf_raw(maxima: list[float]) -> float | None:
        n = len(maxima)
        if n == 0:
            return None
        rank = math.ceil((1.0 - alpha) * (n + 1))
        if rank > n:
            return None
        return float(sorted(maxima)[rank - 1])

    tau_g = pilot6._conformal_threshold(g_max, alpha=alpha)
    tau_st = _conf_raw(st_max)
    tau_al = pilot6._conformal_threshold(al_max, alpha=alpha)

    alarms_g: dict[str, int | None] = {}
    alarms_st: dict[str, int | None] = {}
    alarms_al: dict[str, int | None] = {}
    ep_max: dict[str, float] = {}
    for ep in eval_eps:
        rid = ep["rollout_id"]
        ds = np.asarray(ep["decision_steps"], dtype=int)
        s_arr = np.asarray(scores_eval[rid], dtype=float)
        alarms_g[rid] = pilot6._alarm_step(ds, _g_raw(ep), tau_g)
        alarms_st[rid] = pilot6._alarm_step(ds, s_arr, tau_st)
        alarms_al[rid] = pilot6._alarm_step(ds, _aligned(ep, s_arr), tau_al)
        ep_max[rid] = float(np.max(s_arr))
    return alarms_g, alarms_st, alarms_al, ep_max


def _summarize_baseline_alarms(
    episodes: list[dict],
    alarms_g: dict[str, int | None],
    alarms_st: dict[str, int | None],
    alarms_al: dict[str, int | None],
    ep_max: dict[str, float],
) -> dict:
    ep_objs = [_to_minimal_episode_data(e) for e in episodes]
    failures = [e for e in ep_objs if not e.success]
    y_ep = np.array([0 if e["success"] else 1 for e in episodes], dtype=int)
    s_ep = np.array([ep_max[e["rollout_id"]] for e in episodes], dtype=float)
    return {
        "episode_max_auroc": round(t1b._auroc(y_ep, s_ep) or 0.5, 4),
        "global_timer": t1b._summarize_alarm_dict(ep_objs, alarms_g),
        "standalone": t1b._summarize_alarm_dict(ep_objs, alarms_st),
        "aligned_with_global": t1b._summarize_alarm_dict(ep_objs, alarms_al),
        "standalone_minus_global": pilot6._paired_bootstrap_ci(failures, alarms_st, alarms_g),
        "aligned_minus_global": pilot6._paired_bootstrap_ci(failures, alarms_al, alarms_g),
    }


def _compute_all_baselines_for_split(
    X_streams: dict[str, np.ndarray],
    raw_stac: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    fit_eps: list[dict],
    cal_succ: list[dict],
    eval_eps: list[dict],
    *,
    include_supervised: bool = True,
    seed: int = 0,
    device=None,
) -> dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]]:
    """Fit every baseline strictly on ``fit_eps`` (OOD on ``fit_succ`` only) and return
    ``{baseline_name: (fit_succ_scores, cal_succ_scores, eval_scores)}``.
    """
    fit_succ = [e for e in fit_eps if e["success"]]
    all_target = fit_succ + cal_succ + eval_eps
    unique_target = list({e["rollout_id"]: e for e in all_target}.values())

    out: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]] = {}

    def _register_raw_trajs(base_name: str, raw_by_rid: dict[str, np.ndarray], aggs: tuple[str, ...]):
        for agg in aggs:
            agg_by_rid = {rid: aggregate_scores(arr, agg) for rid, arr in raw_by_rid.items()}
            name = f"{base_name}__{agg}"
            out[name] = (
                {e["rollout_id"]: agg_by_rid[e["rollout_id"]] for e in fit_succ},
                {e["rollout_id"]: agg_by_rid[e["rollout_id"]] for e in cal_succ},
                {e["rollout_id"]: agg_by_rid[e["rollout_id"]] for e in eval_eps},
            )

    # 1. Zero-training action-inconsistency & dispersion baselines
    stac_raw = {
        e["rollout_id"]: (
            raw_stac[e["rollout_id"]]
            if e["rollout_id"] in raw_stac
            else compute_adjacent_chunk_delta(arrays, e)
        )
        for e in unique_target
    }
    disp_raw = {e["rollout_id"]: compute_action_chunk_dispersion(arrays, e) for e in unique_target}
    _register_raw_trajs("stac_action_inconsistency", stac_raw, ("running_max", "running_mean", "cumulative_sum"))
    _register_raw_trajs("action_chunk_dispersion", disp_raw, ("running_max", "running_mean"))

    # 2. Success-only OOD embedding baselines (fitted STRICTLY on fit_succ!)
    def _unpack_rows(eps_list: list[dict], vec: np.ndarray) -> dict[str, np.ndarray]:
        d = {}
        cur = 0
        for e in eps_list:
            ln = int(e["end_row"]) - int(e["start_row"])
            d[e["rollout_id"]] = vec[cur : cur + ln].astype(np.float64)
            cur += ln
        return d

    ood_specs = [
        ("mahalanobis_dit_pca64", "xr1_dit", "mahalanobis", 64, ("running_max", "running_mean", "cumulative_sum")),
        ("knn_cosine_dit_k5", "xr1_dit", "knn", 5, ("running_max", "running_mean")),
        ("mahalanobis_proprio_pca32", "proprio_actions", "mahalanobis", 32, ("running_max", "running_mean")),
    ]
    if "siglip_3cam" in X_streams:
        ood_specs.extend(
            [
                ("mahalanobis_siglip3cam_pca64", "siglip_3cam", "mahalanobis", 64, ("running_max", "running_mean")),
                ("knn_cosine_siglip3cam_k5", "siglip_3cam", "knn", 5, ("running_max", "running_mean")),
            ]
        )

    other_eps = [e for e in unique_target if e["rollout_id"] not in {x["rollout_id"] for x in fit_succ}]
    for name, strm, kind, param, aggs in ood_specs:
        X = X_streams[strm]
        X_fs = np.concatenate([X[e["start_row"] : e["end_row"]] for e in fit_succ], axis=0)
        X_ot = np.concatenate([X[e["start_row"] : e["end_row"]] for e in other_eps], axis=0)
        if kind == "mahalanobis":
            s_fs, s_ot = fit_score_mahalanobis_pca(X_fs, X_ot, pca_dim=param, seed=seed)
        else:
            s_fs, s_ot = fit_score_knn_cosine(X_fs, X_ot, k=param, seed=seed)
        raw_map = {}
        raw_map.update(_unpack_rows(fit_succ, s_fs))
        raw_map.update(_unpack_rows(other_eps, s_ot))
        _register_raw_trajs(name, raw_map, aggs)

    # 3. Supervised SAFE models (SafeMLP, cumulative SafeMLP, SafeLSTM)
    if include_supervised:
        sup_specs = [
            ("safe_mlp_dit", "xr1_dit", "mlp", False, ("running_max", "running_mean")),
            ("safe_mlp_cum_dit", "xr1_dit", "mlp", True, ("running_max",)),
            ("safe_lstm_dit", "xr1_dit", "lstm", False, ("running_max", "running_mean")),
            ("safe_mlp_proprio", "proprio_actions", "mlp", False, ("running_max", "running_mean")),
        ]
        if "siglip_3cam" in X_streams:
            sup_specs.extend(
                [
                    ("safe_mlp_siglip3cam", "siglip_3cam", "mlp", False, ("running_max", "running_mean")),
                    ("safe_mlp_all_fused", "all_fused", "mlp", False, ("running_max", "running_mean")),
                ]
            )
        eval_union = list({e["rollout_id"]: e for e in cal_succ + eval_eps}.values())
        for name, strm, mtype, cum, aggs in sup_specs:
            fit_sc, ev_sc = _fit_predict_safe_model(
                X_streams[strm],
                fit_eps,
                eval_union,
                model_type=mtype,
                cumulative_mlp=cum,
                seed=seed,
                device=device,
            )
            raw_map = {}
            for e in fit_succ:
                raw_map[e["rollout_id"]] = fit_sc[e["rollout_id"]]
            for e in eval_union:
                raw_map[e["rollout_id"]] = ev_sc[e["rollout_id"]]
            _register_raw_trajs(name, raw_map, aggs)

    return out


def run_vla_failure_baselines_benchmark18(
    bundle_dir: Path,
    output_dir: Path,
    *,
    run_roots: list[Path] | None = None,
    num_folds: int = 5,
    alpha: float = 0.05,
    train_tasks: tuple[str, ...] = pilot6.BENCHMARK18_TRAIN_TASKS,
    heldout_tasks: tuple[str, ...] = pilot6.BENCHMARK18_HELDOUT_TASKS,
) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output_dir}")

    import torch
    from . import eval_perception_floor as pfloor

    t0 = time.time()
    b_index = json.loads((bundle_dir / "perception_index.json").read_text())
    b_arrays = dict(np.load(bundle_dir / "perception_features.npz"))
    all_episodes = b_index["episodes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build raw feature matrices (without temporal delta bloat for OOD; standard causal streams)
    X_streams: dict[str, np.ndarray] = {
        "xr1_dit": b_arrays["dit_last"].astype(np.float32),
        "proprio_actions": np.concatenate(
            [
                b_arrays["state_history"].astype(np.float32),
                b_arrays["action_chunks"].astype(np.float32),
                b_arrays["executed_actions"].astype(np.float32),
            ],
            axis=1,
        ),
    }
    if "siglip_3cam" in b_arrays:
        vis = b_arrays["siglip_3cam"].astype(np.float32).reshape(len(X_streams["xr1_dit"]), -1)
        X_streams["siglip_3cam"] = vis
        X_streams["all_fused"] = np.concatenate(
            [vis, X_streams["proprio_actions"], X_streams["xr1_dit"]], axis=1
        )

    raw_stac = load_raw_stac_scores(run_roots, all_episodes, exec_horizon=16)
    print(
        f"Loaded {len(all_episodes)} episodes ({device}) | exact STAC-Single loaded for {len(raw_stac)}/{len(all_episodes)} rollouts"
    )

    # --- Protocol 1: All-18-Task 5-Fold Split-Conformal (360 rollouts) ---
    folds18 = _stratified_folds(all_episodes, num_folds=num_folds)
    oof18: dict[str, dict] = defaultdict(lambda: {"g": {}, "st": {}, "al": {}, "mx": {}})
    for f_idx, held in enumerate(folds18):
        held_ids = {e["rollout_id"] for e in held}
        tr_all = [e for e in all_episodes if e["rollout_id"] not in held_ids]
        tr_succ = _hash_order_dicts([e for e in tr_all if e["success"]], f"p1_cal/{f_idx}")
        tr_fail = [e for e in tr_all if not e["success"]]
        n_cal = min(len(tr_succ) - 10, max(39, math.ceil(len(tr_succ) * 2 / 3)))
        cal_succ = tr_succ[:n_cal]
        fit_succ = tr_succ[n_cal:]
        fit_eps = fit_succ + tr_fail

        b_scores = _compute_all_baselines_for_split(
            X_streams, raw_stac, b_arrays, fit_eps, cal_succ, held, seed=f_idx, device=device
        )
        for bname, (s_fs, s_cs, s_ev) in b_scores.items():
            ag, ast, aal, emx = calibrate_and_evaluate_score_trajectories(
                fit_succ, cal_succ, held, s_fs, s_cs, s_ev, alpha=alpha
            )
            oof18[bname]["g"].update(ag)
            oof18[bname]["st"].update(ast)
            oof18[bname]["al"].update(aal)
            oof18[bname]["mx"].update(emx)
        print(f"  [Protocol 1 All-18] finished fold {f_idx + 1}/{num_folds} ({time.time() - t0:.1f}s)")

    all18_results = {
        bname: _summarize_baseline_alarms(all_episodes, d["g"], d["st"], d["al"], d["mx"])
        for bname, d in sorted(oof18.items())
    }

    # --- Protocol 2: Strict 10-Train -> 8-Held-Out Unseen Tasks ---
    train_set, held_set = set(train_tasks), set(heldout_tasks)
    train_eps = [e for e in all_episodes if e["task"] in train_set]
    held_eps = [e for e in all_episodes if e["task"] in held_set]
    tr_succ10 = _hash_order_dicts([e for e in train_eps if e["success"]], "p2b_cal")
    tr_fail10 = [e for e in train_eps if not e["success"]]
    n_cal10 = min(len(tr_succ10) - 10, max(39, math.ceil(len(tr_succ10) * 2 / 3)))
    cal_succ10 = tr_succ10[:n_cal10]
    fit_succ10 = tr_succ10[n_cal10:]
    fit_eps10 = fit_succ10 + tr_fail10

    b_scores_10to8 = _compute_all_baselines_for_split(
        X_streams, raw_stac, b_arrays, fit_eps10, cal_succ10, held_eps, seed=17, device=device
    )

    # Protocol 2B: True Zero-Shot Transfer (fit AND calibrate strictly on 10 Train tasks!)
    proto2b_results = {}
    for bname, (s_fs, s_cs, s_ho) in sorted(b_scores_10to8.items()):
        ag, ast, aal, emx = calibrate_and_evaluate_score_trajectories(
            fit_succ10, cal_succ10, held_eps, s_fs, s_cs, s_ho, alpha=alpha
        )
        proto2b_results[bname] = _summarize_baseline_alarms(held_eps, ag, ast, aal, emx)

    # Protocol 2A: Trained on 10 Train tasks, 5-fold split-conformal calibrated within Held-Out-8
    folds8 = _stratified_folds(held_eps, num_folds=num_folds)
    proto2a_results = {}
    for bname, (_, _, s_ho) in sorted(b_scores_10to8.items()):
        ag_all, ast_all, aal_all, emx_all = {}, {}, {}, {}
        for f_idx, held8 in enumerate(folds8):
            h_ids = {e["rollout_id"] for e in held8}
            tr8_succ = _hash_order_dicts([e for e in held_eps if e["success"] and e["rollout_id"] not in h_ids], f"p2a/{f_idx}")
            n_c8 = min(len(tr8_succ) - 5, max(19, math.ceil(len(tr8_succ) * 2 / 3)))
            c8 = tr8_succ[:n_c8]
            f8 = tr8_succ[n_c8:]
            ag, ast, aal, emx = calibrate_and_evaluate_score_trajectories(
                f8, c8, held8,
                {e["rollout_id"]: s_ho[e["rollout_id"]] for e in f8},
                {e["rollout_id"]: s_ho[e["rollout_id"]] for e in c8},
                {e["rollout_id"]: s_ho[e["rollout_id"]] for e in held8},
                alpha=alpha,
            )
            ag_all.update(ag)
            ast_all.update(ast)
            aal_all.update(aal)
            emx_all.update(emx)
        proto2a_results[bname] = _summarize_baseline_alarms(held_eps, ag_all, ast_all, aal_all, emx_all)

    summary = {
        "schema_version": 1,
        "bundle_dir": str(bundle_dir),
        "exact_stac_count": len(raw_stac),
        "num_episodes": len(all_episodes),
        "elapsed_sec": round(time.time() - t0, 2),
        "protocol1_all18_5fold_5pct_fpr": all18_results,
        "protocol2a_10to8_heldout_cal_5pct_fpr": proto2a_results,
        "protocol2b_10to8_zero_shot_transfer_5pct_fpr": proto2b_results,
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged = Path(tmp) / "out"
        staged.mkdir()
        (staged / "vla_baselines_benchmark18.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.rename(output_dir)

    def _print_table(title: str, res: dict[str, dict]):
        print(f"\n=== {title} ===")
        first = next(iter(res.values()))
        g = first["global_timer"]
        print(
            f"  {'global_timer (G)':44s} AUC=  —   | "
            f"lead={g['macro_lead_frac']*100:5.2f}% ({g['macro_lead_sec']:4.1f}s) "
            f"FPR={g['realized_fpr']*100:4.1f}% rec={g['failure_recall']*100:5.1f}%"
        )
        for bname, r in res.items():
            st = r["standalone"]
            al = r["aligned_with_global"]
            vst = r["standalone_minus_global"]
            val = r["aligned_minus_global"]
            ci_a = val["ci95_frac"]
            print(
                f"  {bname:44s} AUC={r['episode_max_auroc']:.3f} | "
                f"raw={st['macro_lead_frac']*100:5.2f}% (FPR={st['realized_fpr']*100:4.1f}% vsG={vst['mean_gain_frac']*100:+5.2f}pp) | "
                f"+G_al={al['macro_lead_frac']*100:5.2f}% ({al['macro_lead_sec']:4.1f}s) "
                f"FPR={al['realized_fpr']*100:4.1f}% rec={al['failure_recall']*100:5.1f}% "
                f"vsG={val['mean_gain_frac']*100:+5.2f}pp [{ci_a[0]*100:+5.1f},{ci_a[1]*100:+5.1f}] "
                f"pos={val['positive_tasks']}/{val['total_failure_tasks']}"
            )

    _print_table("PROTOCOL 1: ALL 18 TASKS (360 ROLLOUTS, 5-FOLD SPLIT-CONFORMAL @ 5% FPR)", all18_results)
    _print_table("PROTOCOL 2A: 10-TRAIN -> 8-HELDOUT UNSEEN (HELD-OUT 5-FOLD CAL @ 5% FPR)", proto2a_results)
    _print_table("PROTOCOL 2B: 10-TRAIN -> 8-HELDOUT TRUE ZERO-SHOT TRANSFER (10-TRAIN CAL ONLY)", proto2b_results)
    print(f"\nDone in {time.time() - t0:.1f}s -> {output_dir / 'vla_baselines_benchmark18.json'}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--run", type=Path, nargs="+", default=None, help="Optional raw rollout dirs for exact SAFE STAC-Single")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args(argv)
    run_vla_failure_baselines_benchmark18(
        args.bundle,
        args.output,
        run_roots=args.run,
        num_folds=args.num_folds,
        alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
