"""Generate publication-ready vector figures (PDF/SVG + 300-DPI PNG previews)
and camera-ready ``booktabs`` LaTeX tables directly from archived evaluation JSONs.

Reads canonical JSON summaries packaged by ``scripts/package_paper_eval_jsons.sh``:
  - ``oracle_all18_summary.json``
  - ``test1_proprio_summary.json``
  - ``test1_dit_summary.json``
  - ``test2_all18_summary.json``
  - ``vla_baselines_benchmark18.json``
  - ``closed_loop_recovery_budget.json``
  - ``cross_vla_rldx1_alpha05.json``
  - ``cross_vla_rldx1_alpha10.json``
  - ``live_closed_loop_summary.json`` (+ optional ``live_sessions/*.json``)
  - Optional: ``rldx_vlm_predicate_auroc.json``, ``completion_quantiles.json``

Usage:
    python -m scripts.xr1_lead_time.generate_paper_figures_tables \\
        --data-dir reports/paper_physical_monitor/data \\
        --out-dir reports/paper_physical_monitor
    cd reports/paper_physical_monitor
    pdflatex -halt-on-error figures_and_tables.tex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from .generate_paper_stages1to4_assets import generate_stage1to4_assets, load_stage1to4_data


# Okabe-Ito / Tol colorblind-safe publication palette
C_OURS = "#005AB5"         # Deep royal blue (primary black-box monitor)
C_OURS_ALT = "#008080"     # Deep teal (secondary / DiT-grasp / VLM-LoRA)
C_ORACLE = "#1B7837"       # Forest green (privileged simulator ceiling)
C_GLOBAL = "#4A5568"       # Slate charcoal (global timer G)
C_WHITEBOX = "#D55E00"     # Vermilion (white-box SAFE / DiT)
C_BLACKBOX_B = "#CC79A7"   # Muted plum (black-box SAFE / STAC)
C_AMBER = "#E69F00"        # Warm amber (STAC / highlights)
C_OOD = "#7F8C8D"          # Cool muted gray (OOD / action baselines)
C_LIGHT_BG = "#F7FAFC"
C_RESCUE = "#2E8B57"
C_FAIL = "#C0392B"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "axes.labelweight": "normal",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#D0D7DE",
            "grid.color": "#CBD5E0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "svg", "png"):
        out = fig_dir / f"{stem}.{ext}"
        kw: dict[str, Any] = {"bbox_inches": "tight", "pad_inches": 0.08}
        if ext == "png":
            kw["dpi"] = 300
        fig.savefig(out, **kw)
        paths.append(str(out))
    plt.close(fig)
    return paths


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required input JSON not found: {path}")
    return json.loads(path.read_text())


def _load_opt_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def _fmt_signed_pp(v_frac: float, bold: bool = False) -> str:
    val = 100.0 * float(v_frac)
    sign = "+" if val >= 0 else "-"
    core = f"${sign}{abs(val):.2f}$"
    return f"{{\\boldmath{core}}}" if bold else core


def _fmt_signed_pct(v_frac: float, bold: bool = False) -> str:
    val = 100.0 * float(v_frac)
    sign = "+" if val >= 0 else "-"
    core = f"${sign}{abs(val):.1f}\\%$"
    return f"{{\\boldmath{core}}}" if bold else core


def _fmt_ci_pp(ci: list[float], bold: bool = False) -> str:
    lo, hi = 100.0 * float(ci[0]), 100.0 * float(ci[1])
    # Retain a small bound's sign when one decimal would display it as zero.
    bounds = [f"{v:+.3g}" if 0 < abs(v) < 0.05 else f"{v:+.1f}" for v in (lo, hi)]
    core = f"$[{bounds[0]},\\, {bounds[1]}]$"
    return f"{{\\boldmath{core}}}" if bold else core


def _fmt_ci_pct(ci: list[float], bold: bool = False) -> str:
    lo, hi = 100.0 * float(ci[0]), 100.0 * float(ci[1])
    s_lo = "+" if lo >= 0 else "-"
    s_hi = "+" if hi >= 0 else "-"
    core = f"$[{s_lo}{abs(lo):.1f},\\, {s_hi}{abs(hi):.1f}]\\%$"
    return f"{{\\boldmath{core}}}" if bold else core


def _pick_first_key(d: dict[str, Any], candidates: tuple[str, ...]) -> tuple[str, Any] | tuple[None, None]:
    for k in candidates:
        if k in d:
            return k, d[k]
    return None, None


# =============================================================================
# FIGURE 1: XR-1 Main Test-1 Forest Plot (All-18 + Protocol 2B True Zero-Shot)
# =============================================================================
def build_fig1_xr1_lead_baselines(
    data: dict[str, Any], fig_dir: Path
) -> list[str]:
    vla = data["vla_baselines"]
    t1p = data["test1_proprio"]
    t1d = data["test1_dit"]
    ora = data["oracle_all18"]

    p1 = vla["protocol1_all18_5fold_5pct_fpr"]
    p2b = vla["protocol2b_10to8_zero_shot_transfer_5pct_fpr"]

    def _entry_vla(block: dict, key: str, label: str, cat: str, mode: str = "aligned_with_global") -> dict | None:
        if key not in block:
            return None
        r = block[key]
        arm = r[mode]
        diff_key = "aligned_minus_global" if mode == "aligned_with_global" else "standalone_minus_global"
        diff = r[diff_key]
        return {
            "label": label,
            "cat": cat,
            "gain_pp": 100.0 * float(diff["mean_gain_frac"]),
            "ci_lo": 100.0 * float(diff["ci95_frac"][0]),
            "ci_hi": 100.0 * float(diff["ci95_frac"][1]),
            "lead_pct": 100.0 * float(arm["macro_lead_frac"]),
            "rec_pct": 100.0 * float(arm["failure_recall"]),
            "fpr_pct": 100.0 * float(arm["realized_fpr"]),
            "pos": f"{diff['positive_tasks']}/{diff['total_failure_tasks']}",
        }

    def _entry_ours(ev: dict, arm_key: str, label: str, cat: str) -> dict:
        arm = ev["arms"][arm_key]
        diff = ev["paired"][f"{arm_key}_minus_global_timer"]
        return {
            "label": label,
            "cat": cat,
            "gain_pp": 100.0 * float(diff["mean_gain_frac"]),
            "ci_lo": 100.0 * float(diff["ci95_frac"][0]),
            "ci_hi": 100.0 * float(diff["ci95_frac"][1]),
            "lead_pct": 100.0 * float(arm["macro_lead_frac"]),
            "rec_pct": 100.0 * float(arm["failure_recall"]),
            "fpr_pct": 100.0 * float(arm["realized_fpr"]),
            "pos": f"{diff['positive_tasks']}/{diff['total_failure_tasks']}",
        }

    # Panel A rows (All-18, 360 rollouts) — unified baseline suite when Stage-1 JSONs present
    s14 = data.get("s14") or {}
    p0b_x = (s14.get("p0b_xr1") or {}).get("by_alpha", {}).get("alpha_0.05", {})
    p0a_x = (s14.get("p0a_xr1") or {}).get("by_alpha", {}).get("alpha_0.05", {})
    p2b_s14 = (s14.get("p2b") or {}).get("models", {})
    p0b_a18 = p0b_x.get("all_5fold", {})
    p0a_a18 = p0a_x.get("all_5fold", {})
    p0b_2b = p0b_x.get("protocol2b_10to8_zero_shot", {})
    p0a_2b = p0a_x.get("protocol2b_10to8_zero_shot", {})

    rows_a: list[dict] = []
    for src, k, lbl, cat, mode in (
        (p0b_a18, "fiper_rnd_vla__running_max", "FIPER-RND (VLA OOD, raw)", "ood", "standalone"),
        (p0b_a18, "pca_kmeans_vla__running_max", "PCA-KMeans (VLA OOD +G)", "ood", "aligned_with_global"),
        (p1, "knn_cosine_siglip3cam_k5__running_max", "k-NN SigLIP (+G)", "ood", "aligned_with_global"),
        (p1, "mahalanobis_proprio_pca32__running_max", "Mahalanobis Proprio (+G)", "ood", "aligned_with_global"),
        (p1, "action_chunk_dispersion__running_max", "Action Dispersion (+G)", "ood", "aligned_with_global"),
        (p1, "mahalanobis_dit_pca64__running_max", "Mahalanobis DiT (+G)", "ood", "aligned_with_global"),
        (p1, "stac_action_inconsistency__running_max", "Action Inconsistency (+G)", "ood", "aligned_with_global"),
        (p0b_a18, "actprobe_actions__running_max", "ActProbe (Actions +G)", "ood", "aligned_with_global"),
        (p0a_a18, "direct_judge_ensemble_mean__running_max", "Direct VLM Judge (4B, raw)", "vlm_judge", "standalone"),
        (p0a_a18, "direct_failure_judge__running_mean", "Direct VLM Judge (4B, +G)", "vlm_judge", "aligned_with_global"),
        (p1, "safe_mlp_siglip3cam__running_max", "SafeMLP SigLIP (+G)", "bb_safe", "aligned_with_global"),
        (p1, "safe_mlp_proprio__running_max", "SafeMLP Proprio (+G)", "bb_safe", "aligned_with_global"),
        (p0b_a18, "hide_and_seek_proprio__running_max", "Hide-and-Seek Proprio (+G)", "bb_safe", "aligned_with_global"),
        (p1, "safe_lstm_dit__running_max", "SafeLSTM DiT (raw, WB)", "wb_safe", "standalone"),
        (p1, "safe_mlp_dit__running_max", "SafeMLP DiT (raw, WB)", "wb_safe", "standalone"),
        (p0b_a18, "hide_and_seek_vla__running_max", "Hide-and-Seek VLA (raw, WB)", "wb_safe", "standalone"),
    ):
        e = _entry_vla(src, k, lbl, cat, mode)
        if e is not None:
            rows_a.append(e)

    a18_p = t1p.get("all18_end_to_end_5pct_fpr", {})
    a18_d = t1d.get("all18_end_to_end_5pct_fpr", {})
    if "grasp_stage_only_all18_aligned" in a18_p:
        rows_a.append(
            _entry_ours(a18_p["grasp_stage_only_all18_aligned"], "full_physical", "Ours: Grasp Stage Only (0-VLM)", "ours_alt")
        )
    if "zeroshot_hand__gv_raw_hard_verholds__all18_aligned" in a18_d:
        rows_a.append(
            _entry_ours(a18_d["zeroshot_hand__gv_raw_hard_verholds__all18_aligned"], "full_physical", "Ours: DiT Grasp + Qwen3-4B ZS", "ours_alt")
        )
    if "zeroshot_hand__gv_raw_soft_verholds__all18_aligned" in a18_p:
        rows_a.append(
            _entry_ours(a18_p["zeroshot_hand__gv_raw_soft_verholds__all18_aligned"], "full_physical", "Ours: Black-Box + Qwen3-4B ZS", "ours")
        )
    elif "zeroshot_hand__gv_raw_hard_verholds__all18_aligned" in a18_p:
        rows_a.append(
            _entry_ours(a18_p["zeroshot_hand__gv_raw_hard_verholds__all18_aligned"], "full_physical", "Ours: Black-Box + Qwen3-4B ZS", "ours")
        )
    if "qwen3_vl_8b" in p2b_s14:
        m8_a18 = p2b_s14["qwen3_vl_8b"]["test1"]["alpha_0.05"]["all18_5fold"]
        rows_a.append(_entry_ours(m8_a18, "full_physical", "Ours: Black-Box + Qwen3-8B ZS", "ours"))

    ora_gain = 100.0 * float(ora["oracle_hierarchy"]["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"])
    ora_lead = 100.0 * float(ora["oracle_hierarchy"]["arms"]["full_physical"]["macro_lead_frac"])

    # Panel B rows (Protocol 2B: True Zero-Shot 10-Train -> 8-Held-Out, ZERO held-out data)
    rows_b: list[dict] = []
    for src, k, lbl, cat, mode in (
        (p0b_2b, "fiper_rnd_vla__running_max", "FIPER-RND (VLA OOD, raw)", "ood", "standalone"),
        (p0b_2b, "pca_kmeans_vla__running_max", "PCA-KMeans (VLA OOD +G)", "ood", "aligned_with_global"),
        (p2b, "knn_cosine_siglip3cam_k5__running_max", "k-NN SigLIP (+G)", "ood", "aligned_with_global"),
        (p2b, "mahalanobis_proprio_pca32__running_max", "Mahalanobis Proprio (+G)", "ood", "aligned_with_global"),
        (p2b, "action_chunk_dispersion__running_max", "Action Dispersion (+G)", "ood", "aligned_with_global"),
        (p2b, "mahalanobis_dit_pca64__running_max", "Mahalanobis DiT (+G)", "ood", "aligned_with_global"),
        (p0b_2b, "actprobe_actions__running_max", "ActProbe (Actions +G)", "ood", "aligned_with_global"),
        (p0a_2b, "direct_judge_ensemble_mean__running_max", "Direct VLM Judge (4B, raw)", "vlm_judge", "standalone"),
        (p0a_2b, "direct_failure_judge__running_mean", "Direct VLM Judge (4B, +G)", "vlm_judge", "aligned_with_global"),
        (p2b, "safe_mlp_siglip3cam__running_max", "SafeMLP SigLIP (+G)", "bb_safe", "aligned_with_global"),
        (p2b, "safe_mlp_proprio__running_max", "SafeMLP Proprio (+G)", "bb_safe", "aligned_with_global"),
        (p0b_2b, "hide_and_seek_proprio__running_max", "Hide-and-Seek Proprio (+G)", "bb_safe", "aligned_with_global"),
        (p2b, "safe_lstm_dit__running_max", "SafeLSTM DiT (raw, WB)", "wb_safe", "standalone"),
        (p2b, "safe_mlp_dit__running_max", "SafeMLP DiT (+G, WB)", "wb_safe", "aligned_with_global"),
        (p0b_2b, "hide_and_seek_vla__running_max", "Hide-and-Seek VLA (WB)*", "wb_safe", "standalone"),
    ):
        e = _entry_vla(src, k, lbl, cat, mode)
        if e is not None:
            rows_b.append(e)

    pb_p = t1p.get("protocol_b_aligned_zero_shot_transfer_10to8", {})
    pb_d = t1d.get("protocol_b_aligned_zero_shot_transfer_10to8", {})
    if "univ_grasp_stage_only_no_vlm" in pb_p:
        rows_b.append(
            _entry_ours(pb_p["univ_grasp_stage_only_no_vlm"], "stage_clock", "Ours: Black-Box Grasp Stage", "ours_alt")
        )
    if "llm_graph_zs__grasp_raw_hard_verholds" in pb_p:
        rows_b.append(
            _entry_ours(pb_p["llm_graph_zs__grasp_raw_hard_verholds"], "full_physical", "Ours: Black-Box + Qwen3-4B ZS", "ours")
        )
    if "qwen3_vl_8b" in p2b_s14:
        m8_2b = p2b_s14["qwen3_vl_8b"]["test1"]["alpha_0.05"]["proto2b_10to8_zeroshot"]
        rows_b.append(_entry_ours(m8_2b, "full_physical", "Ours: Black-Box + Qwen3-8B ZS", "ours"))
    if "llm_graph_zs__grasp_raw_hard_verholds" in pb_d:
        rows_b.append(
            _entry_ours(pb_d["llm_graph_zs__grasp_raw_hard_verholds"], "full_physical", "Ours: DiT Grasp + Qwen3-4B ZS", "ours_alt")
        )

    cat_colors = {
        "ood": C_OOD,
        "vlm_judge": C_FAIL,
        "bb_safe": C_BLACKBOX_B,
        "wb_safe": C_WHITEBOX,
        "ours_alt": C_OURS_ALT,
        "ours": C_OURS,
    }
    cat_markers = {
        "ood": "o",
        "vlm_judge": "X",
        "bb_safe": "s",
        "wb_safe": "^",
        "ours_alt": "D",
        "ours": "D",
    }

    fig_h = 6.9 if p0b_a18 else 5.5
    fig, axes = plt.subplots(1, 2, figsize=(15.8, fig_h), gridspec_kw={"wspace": 0.54})

    def _plot_forest(
        ax: plt.Axes,
        rows: list[dict],
        title: str,
        data_xlim: tuple[float, float],
        xticks: list[int],
        oracle_x: float | None = None,
    ):
        y = np.arange(len(rows))
        # Extend right edge inside axes for a dedicated non-overlapping metric column!
        span = data_xlim[1] - data_xlim[0]
        full_xlim = (data_xlim[0], data_xlim[1] + 0.56 * span)
        sep_x = data_xlim[1] + 0.02 * span
        txt_x = data_xlim[1] + 0.05 * span

        ax.axvline(0.0, color=C_GLOBAL, linestyle="--", linewidth=1.1, zorder=1)
        ax.axvline(sep_x, color="#CBD5E0", linestyle="-", linewidth=0.8, zorder=1)
        if oracle_x is not None:
            ax.axvline(oracle_x, color=C_ORACLE, linestyle=":", linewidth=1.5, zorder=1)
            ax.text(
                oracle_x + 0.4,
                0.25,
                f"Oracle\n(+{oracle_x:.1f} pp)",
                color=C_ORACLE,
                fontsize=7.5,
                fontweight="bold",
                va="bottom",
            )
        ax.grid(axis="x", zorder=0)
        for idx, r in enumerate(rows):
            col = cat_colors[r["cat"]]
            mk = cat_markers[r["cat"]]
            is_ours = r["cat"] in ("ours", "ours_alt")
            sig = r["ci_lo"] > 0
            if is_ours:
                ax.axhspan(idx - 0.42, idx + 0.42, color="#EBF4FF" if r["cat"] == "ours" else "#E6FFFA", zorder=0, alpha=0.85)
            lw = 2.1 if is_ours else 1.35
            ms = 6.5 if is_ours else 5.2
            ax.plot([r["ci_lo"], r["ci_hi"]], [idx, idx], color=col, linewidth=lw, zorder=2, solid_capstyle="round")
            ax.plot(
                r["gain_pp"],
                idx,
                marker=mk,
                markersize=ms,
                color=col if (sig or is_ours) else "white",
                markeredgecolor=col,
                markeredgewidth=1.4,
                zorder=3,
            )
            ann = f"{r['gain_pp']:+5.1f} pp  ({r['rec_pct']:.0f}% / {r['fpr_pct']:.1f}%)"
            ax.text(
                txt_x,
                idx,
                ann,
                va="center",
                ha="left",
                fontsize=7.4,
                fontweight="bold" if sig else "normal",
                color=col if sig else "#333333",
            )
        # Subtle header for the right-hand stats column
        ax.text(
            txt_x,
            len(rows) - 0.12,
            "$\\Delta$ vs $G$  (Rec / FPR)",
            va="bottom",
            ha="left",
            fontsize=7.3,
            fontweight="bold",
            color="#4A5568",
        )
        ax.set_yticks(y)
        ax.set_yticklabels([r["label"] for r in rows], fontsize=8.2)
        for tick_lbl, r in zip(ax.get_yticklabels(), rows):
            if r["cat"] in ("ours", "ours_alt"):
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color(cat_colors[r["cat"]])
        ax.set_xlim(full_xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(-0.65, len(rows) + 0.25)
        ax.set_xlabel("Paired lead gain vs. same-split timer $G$ (pp, 95% CI)")
        ax.set_title(title, pad=10)

    _plot_forest(
        axes[0],
        rows_a,
        "(a) XR-1: 18 tasks, 360 rollouts (5-fold, 5% nominal FPR)",
        (-22.0, 20.0) if p0b_a18 else (-17.0, 20.5),
        [-20, -15, -10, -5, 0, 5, 10, 15, 20] if p0b_a18 else [-15, -10, -5, 0, 5, 10, 15, 20],
        oracle_x=ora_gain,
    )
    _plot_forest(
        axes[1],
        rows_b,
        "(b) True Zero-Shot Transfer: 10-Train → 8 Unseen Tasks",
        (-20.0, 33.5) if p0b_2b else (-18.0, 20.5),
        [-15, -5, 0, 5, 15, 25, 30] if p0b_2b else [-15, -10, -5, 0, 5, 10, 15, 20],
        oracle_x=None,
    )

    legend_handles = [
        mpatches.Patch(color=C_OURS, label="Ours (100% Black-Box)"),
        mpatches.Patch(color=C_OURS_ALT, label="Ours (DiT Grasp / 0-VLM)"),
        mpatches.Patch(color=C_WHITEBOX, label="White-Box Fail-Sup. (SAFE / Hide&Seek)"),
        mpatches.Patch(color=C_BLACKBOX_B, label="Black-Box Fail-Sup. (SAFE / Hide&Seek)"),
        mpatches.Patch(color=C_FAIL, label="Direct VLM-as-Failure-Judge (4B)"),
        mpatches.Patch(color=C_OOD, label="OOD / Action Probes (FIPER, PCA, ActProbe, STAC)"),
        plt.Line2D([0], [0], color=C_ORACLE, linestyle=":", linewidth=1.6, label=f"Privileged Sim. Oracle ({ora_lead:.1f}% lead)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, -0.03),
        ncol=4,
        fontsize=8.2,
    )
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.17, top=0.90)
    return _save_fig(fig, fig_dir, "fig1_xr1_lead_baselines")


# =============================================================================
# FIGURE 2: Mechanistic Perception Dissociation & Zero-Shot Cross-VLA Grasp
# =============================================================================
def build_fig2_perception_and_cross_vla_grasp(
    data: dict[str, Any], fig_dir: Path
) -> list[str]:
    t1p = data["test1_proprio"]
    t1d = data["test1_dit"]
    xvla = data["rldx_alpha10"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.35), gridspec_kw={"wspace": 0.28})

    # --- Panel A: XR-1 10-Train -> 8-Held-Out Dissociation ---
    ax = axes[0]
    g_prop = float(t1p["grasp_transfer_10to8"]["heldout_pooled_auroc"])
    g_dit = float(t1d["grasp_transfer_10to8"]["heldout_pooled_auroc"])
    b_place = t1p.get("baseline_placement_transfer_10to8", {})
    p_sig = b_place["siglip_3cam"]["heldout_universal_any_placement_auroc"]
    p_prop = b_place["proprio_actions"]["heldout_universal_any_placement_auroc"]
    p_dit = b_place["xr1_dit"]["heldout_universal_any_placement_auroc"]
    v_diag = t1p.get("vlm_destination_diagnostics_heldout8", {})
    p_vlm_zs = v_diag["zeroshot_hand"]["universal_any_placement_auroc"]
    p_vlm_lora = v_diag["lora10_hand"]["universal_any_placement_auroc"]
    p_vlm_lora_macro = v_diag["lora10_hand"]["macro_raw_auroc"]

    labels_a = [
        "SigLIP\n3-Cam",
        "Proprio\n(Black-Box)",
        "XR-1 DiT\n(White-Box)",
        "Qwen3-VL\nZero-Shot",
        "Qwen3-VL\n10-Tr LoRA",
    ]
    x = np.arange(len(labels_a))
    grasp_vals = [np.nan, g_prop, g_dit, np.nan, np.nan]
    place_vals = [p_sig, p_prop, p_dit, p_vlm_zs, p_vlm_lora]
    w = 0.34

    ax.axhline(0.50, color="#888888", linestyle="--", linewidth=0.9, zorder=1)
    ax.grid(axis="y", zorder=0)
    for i in range(len(labels_a)):
        if not np.isnan(grasp_vals[i]):
            ax.bar(x[i] - w / 2, grasp_vals[i], w, color=C_OURS, edgecolor="#1A365D", linewidth=0.7, zorder=2, label="Universal Grasp AUROC" if i == 1 else None)
            ax.text(x[i] - w / 2, grasp_vals[i] + 0.014, f"{grasp_vals[i]:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_OURS)
            ax.bar(x[i] + w / 2, place_vals[i], w, color=C_WHITEBOX, edgecolor="#7B2D00", linewidth=0.7, zorder=2, label="Universal Placement AUROC" if i == 1 else None)
            ax.text(x[i] + w / 2, place_vals[i] + 0.014, f"{place_vals[i]:.3f}", ha="center", va="bottom", fontsize=7.8, color="#7B2D00")
        else:
            col = C_OOD if i == 0 else C_OURS_ALT
            ec = "#4A5568" if i == 0 else "#004D4D"
            ax.bar(x[i], place_vals[i], w * 1.15, color=col, edgecolor=ec, linewidth=0.7, zorder=2, label="VLM Placement AUROC" if i == 3 else None)
            if i == 4:
                ax.text(x[i], place_vals[i] - 0.025, f"{place_vals[i]:.3f}", ha="center", va="top", fontsize=7.8, fontweight="bold", color="white")
            else:
                ax.text(x[i], place_vals[i] + 0.014, f"{place_vals[i]:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if i >= 3 else "normal", color=ec)
    # Mark macro per-target LoRA AUROC cleanly above bar
    ax.scatter([4], [p_vlm_lora_macro], marker="D", s=48, color="#FFD700", edgecolor="#004D4D", linewidth=1.1, zorder=4, label=f"LoRA Macro Target ({p_vlm_lora_macro:.3f})")
    ax.text(4, p_vlm_lora_macro + 0.020, f"{p_vlm_lora_macro:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#004D4D")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.2)
    ax.set_ylim(0.38, 1.18)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Zero-Shot Unseen-Task AUROC")
    ax.set_title("(a) Perception Dissociation (XR-1: 10-Train → 8 Unseen)", pad=8)
    ax.legend(loc="upper center", fontsize=7.3, ncol=2, columnspacing=1.0)

    # --- Panel B: Zero-Shot Cross-VLA Grasp Transfer (XR-1 Train-10 -> RLDX-1) ---
    ax2 = axes[1]
    pg = xvla["perception_cross_vla_grasp"]
    by_t = pg.get("by_task", {})
    bars_lbl, bars_val, bars_col, bars_hatch = [], [], [], []

    if pg.get("rldx_zeroshot_plus_wrist_gt"):
        bars_lbl.append("+Wrist\nSigLIP")
        bars_val.append(float(pg["rldx_zeroshot_plus_wrist_gt"]["auroc"]))
        bars_col.append(C_OOD)
        bars_hatch.append("//")

    for tname in ("PreSoakPan", "LoadDishwasher", "ScrubCuttingBoard", "StackBowlsCabinet"):
        if tname in by_t:
            short = {
                "PreSoakPan": "PreSoak\nPan\n(Seen)",
                "LoadDishwasher": "Load\nDishw.\n(Seen)",
                "ScrubCuttingBoard": "Scrub\nBoard\n(Unseen)",
                "StackBowlsCabinet": "Stack\nBowls\n(Unseen)",
            }[tname]
            bars_lbl.append(short)
            bars_val.append(float(by_t[tname]["auroc"]))
            bars_col.append(C_OURS_ALT if by_t[tname].get("unseen_task") else C_OURS)
            bars_hatch.append("")

    if pg.get("rldx_zeroshot_all_gt"):
        bars_lbl.append("All 4 GT\nPooled")
        bars_val.append(float(pg["rldx_zeroshot_all_gt"]["auroc"]))
        bars_col.append("#003D82")
        bars_hatch.append("")

    xb = np.arange(len(bars_lbl))
    ax2.axhline(0.50, color="#888888", linestyle="--", linewidth=0.9, zorder=1)
    ax2.grid(axis="y", zorder=0)
    ub = pg.get("rldx_indomain_5fold_upper_bound", {})
    if "rldx_indomain_msat" in ub:
        ub_msat = float(ub["rldx_indomain_msat"]["auroc"])
        ax2.axhline(ub_msat, color=C_ORACLE, linestyle=":", linewidth=1.6, zorder=3, label=f"RLDX In-Domain White-Box MSAT ({ub_msat:.3f})")
    if "rldx_indomain_proprio_inv" in ub:
        ub_prop = float(ub["rldx_indomain_proprio_inv"]["auroc"])
        ax2.axhline(ub_prop, color=C_AMBER, linestyle="-.", linewidth=1.2, zorder=3, label=f"RLDX In-Domain Black-Box ({ub_prop:.3f})")

    for i, (val, col, ht) in enumerate(zip(bars_val, bars_col, bars_hatch)):
        ax2.bar(xb[i], val, 0.58, color=col, edgecolor="#1A202C", linewidth=0.75, hatch=ht, zorder=2)
        ax2.text(xb[i], val - 0.024, f"{val:.3f}", ha="center", va="top", fontsize=7.9, fontweight="bold", color="white",
                 bbox={"facecolor": col, "edgecolor": "none", "pad": 0.5}, zorder=4)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(bars_lbl, fontsize=7.8)
    ax2.set_ylim(0.38, 1.16)
    ax2.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_ylabel("Zero-Shot Cross-VLA Grasp AUROC")
    ax2.set_title("(b) Cross-VLA Zero-Shot Grasp Transfer (XR-1 → RLDX-1)", pad=8)
    ax2.legend(loc="upper center", fontsize=7.3, ncol=1)

    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.17, top=0.90)
    return _save_fig(fig, fig_dir, "fig2_perception_and_cross_vla_grasp")


# =============================================================================
# FIGURE 3: Step 2 Cross-VLA RLDX-1 End-to-End vs. Exact STAC-Single & Baselines
# =============================================================================
def build_fig3_rldx1_cross_vla_and_stac(
    data: dict[str, Any], fig_dir: Path
) -> list[str]:
    r10 = data["rldx_alpha10"]
    ra = r10["protocol_RA_rldx_5fold_aligned"]
    inb = r10["rldx_indomain_vla_baselines"]["methods"]
    zsb = r10["xr1_to_rldx_zeroshot_vla_baselines"]

    rows: list[dict] = []

    def _add_base(src: dict, key: str, label: str, cat: str, use_raw: bool = False):
        if key not in src:
            return
        m = src[key]
        arm = m["standalone"] if use_raw else m["aligned_with_G"]
        diff = m["standalone_minus_G"] if use_raw else m["aligned_with_G_minus_G"]
        rows.append(
            {
                "label": label,
                "cat": cat,
                "gain_pp": 100.0 * float(diff["mean_gain_frac"]),
                "ci_lo": 100.0 * float(diff["ci95_frac"][0]),
                "ci_hi": 100.0 * float(diff["ci95_frac"][1]),
                "lead_pct": 100.0 * float(arm["macro_lead_frac"]),
                "rec_pct": 100.0 * float(arm["failure_recall"]),
                "fpr_pct": 100.0 * float(arm["realized_fpr"]),
            }
        )

    _add_base(zsb, "mahalanobis_siglip3cam__running_max", "ZS XR-1→RLDX Mahalanobis SigLIP", "zs_base")
    _add_base(zsb, "mahalanobis_proprio_inv__running_max", "ZS XR-1→RLDX Mahalanobis Proprio", "zs_base")
    _add_base(zsb, "safe_mlp_proprio_inv__running_max", "ZS XR-1→RLDX SafeMLP Proprio", "zs_base")

    # Unified Stage-1 published SOTA + Direct VLM Judge on exact 120 RLDX-1 rollouts
    s14 = data.get("s14") or {}
    p0b_r = (s14.get("p0b_rldx1") or {}).get("by_alpha", {}).get("alpha_0.10", {}).get("all_5fold", {})
    p0a_r = (s14.get("p0a_rldx1") or {}).get("by_alpha", {}).get("alpha_0.10", {}).get("all_5fold", {})

    def _add_s14(src: dict, key: str, label: str, cat: str, use_raw: bool = True):
        if key not in src:
            return
        m = src[key]
        arm = m["standalone"] if use_raw else m["aligned_with_global"]
        diff = m["standalone_minus_global"] if use_raw else m["aligned_minus_global"]
        rows.append(
            {
                "label": label,
                "cat": cat,
                "gain_pp": 100.0 * float(diff["mean_gain_frac"]),
                "ci_lo": 100.0 * float(diff["ci95_frac"][0]),
                "ci_hi": 100.0 * float(diff["ci95_frac"][1]),
                "lead_pct": 100.0 * float(arm["macro_lead_frac"]),
                "rec_pct": 100.0 * float(arm["failure_recall"]),
                "fpr_pct": 100.0 * float(arm["realized_fpr"]),
            }
        )

    _add_s14(p0b_r, "pca_kmeans_vla__running_max", "In-Domain PCA-KMeans (MSAT OOD)", "zs_base", use_raw=True)
    _add_s14(p0b_r, "fiper_rnd_vla__running_max", "In-Domain FIPER-RND (MSAT OOD)", "zs_base", use_raw=True)
    _add_s14(p0b_r, "actprobe_actions__running_max", "In-Domain ActProbe (Actions 16>8)", "stac", use_raw=True)
    _add_s14(p0a_r, "direct_failure_judge__running_max", "Direct VLM Judge (Qwen3-4B, raw)", "vlm_judge", use_raw=True)
    _add_base(inb, "safe_mlp_proprio_inv__running_max", "In-Domain RLDX SafeMLP Proprio", "in_bb")
    _add_s14(p0b_r, "hide_and_seek_proprio__running_mean", "In-Domain Hide-and-Seek Proprio (BB)", "in_bb", use_raw=True)
    _add_base(inb, "safe_mlp_rldx_msat__running_max", "In-Domain RLDX SafeMLP MSAT (WB)", "in_wb")
    _add_base(inb, "safe_lstm_rldx_msat__running_max", "In-Domain RLDX SafeLSTM MSAT (WB)", "in_wb")
    _add_base(inb, "knn_cosine_rldx_msat_k5__running_max", "In-Domain RLDX k-NN MSAT (WB)", "in_wb")
    _add_s14(p0b_r, "hide_and_seek_vla__running_max", "In-Domain Hide-and-Seek VLA (WB)", "in_wb", use_raw=True)
    _add_base(inb, "stac_single_exact__running_max", "Exact STAC-Single (16>8, max)", "stac")
    _add_base(inb, "stac_single_exact__running_mean", "Exact STAC-Single (16>8, mean)", "stac")
    _add_base(inb, "stac_single_exact__cumulative_sum", "Exact STAC-Single (16>8, cumsum)", "stac")

    for key, label, cat in (
        ("xr1_blackbox__grasp_stage_only_no_vlm", "Ours ZS: Grasp Stage Only (0-VLM)", "ours_alt"),
        ("xr1_blackbox__llm_zs__grasp_stage", "Ours ZS: Auto LLM-Graph (Base VLM)", "ours_alt"),
        ("xr1_blackbox__llm_lora10__grasp_stage", "Ours ZS: Auto LLM-Graph (XR-1 LoRA)", "ours"),
    ):
        if key in ra:
            d = ra[key]
            arm = d["arms"]["full_physical"]
            diff = d["paired"]["full_physical_minus_global_timer"]
            rows.append(
                {
                    "label": label,
                    "cat": cat,
                    "gain_pp": 100.0 * float(diff["mean_gain_frac"]),
                    "ci_lo": 100.0 * float(diff["ci95_frac"][0]),
                    "ci_hi": 100.0 * float(diff["ci95_frac"][1]),
                    "lead_pct": 100.0 * float(arm["macro_lead_frac"]),
                    "rec_pct": 100.0 * float(arm["failure_recall"]),
                    "fpr_pct": 100.0 * float(arm["realized_fpr"]),
                }
            )

    cat_col = {
        "zs_base": C_OOD,
        "vlm_judge": C_FAIL,
        "in_bb": C_BLACKBOX_B,
        "in_wb": C_WHITEBOX,
        "stac": C_AMBER,
        "ours_alt": C_OURS_ALT,
        "ours": C_OURS,
    }
    cat_mk = {
        "zs_base": "x",
        "vlm_judge": "X",
        "in_bb": "s",
        "in_wb": "^",
        "stac": "P",
        "ours_alt": "D",
        "ours": "D",
    }

    fig_h3 = 6.7 if p0b_r else 5.35
    fig, axes = plt.subplots(1, 2, figsize=(14.8, fig_h3), gridspec_kw={"width_ratios": [1.54, 1.0], "wspace": 0.24})

    # Panel A: Forest Plot with dedicated in-axes metric column (zero bleed into Panel B)
    ax = axes[0]
    y = np.arange(len(rows))
    ax.axvline(0.0, color=C_GLOBAL, linestyle="--", linewidth=1.1, zorder=1)
    ax.axvline(18.5, color="#CBD5E0", linestyle="-", linewidth=0.8, zorder=1)
    ax.grid(axis="x", zorder=0)
    for idx, r in enumerate(rows):
        col = cat_col[r["cat"]]
        mk = cat_mk[r["cat"]]
        sig = r["ci_lo"] > 0
        is_ours = r["cat"] in ("ours", "ours_alt")
        if is_ours:
            ax.axhspan(idx - 0.42, idx + 0.42, color="#EBF4FF" if r["cat"] == "ours" else "#E6FFFA", zorder=0, alpha=0.85)
        ax.plot([r["ci_lo"], r["ci_hi"]], [idx, idx], color=col, linewidth=2.1 if is_ours else 1.35, zorder=2, solid_capstyle="round")
        ax.plot(
            r["gain_pp"],
            idx,
            marker=mk,
            markersize=6.6 if is_ours else 5.5,
            color=col if (sig or mk == "x") else "white",
            markeredgecolor=col,
            markeredgewidth=1.4,
            zorder=3,
        )
        star = " ★" if sig else ""
        ax.text(
            19.8,
            idx,
            f"{r['gain_pp']:+5.1f} pp ({r['rec_pct']:.0f}% / {r['fpr_pct']:.1f}%){star}",
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold" if sig else "normal",
            color=col if sig else "#333333",
        )
    ax.text(
        19.8,
        len(rows) - 0.12,
        "$\\Delta$ vs $G$ (Rec / FPR)",
        va="bottom",
        ha="left",
        fontsize=7.3,
        fontweight="bold",
        color="#4A5568",
    )
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=8.0)
    for tl, r in zip(ax.get_yticklabels(), rows):
        if r["cat"] in ("ours", "ours_alt"):
            tl.set_fontweight("bold")
            tl.set_color(cat_col[r["cat"]])
    ax.set_xlim(-28.5, 43.0)
    ax.set_xticks([-25, -20, -15, -10, -5, 0, 5, 10, 15])
    ax.set_ylim(-0.65, len(rows) + 0.25)
    ax.set_xlabel("Paired lead gain vs. same-split timer $G$ (pp, 95% CI; ★ = lower bound > 0)")
    ax.set_title("(a) RLDX-1 warning lead (120 rollouts, 10% nominal FPR)", pad=10)

    # Panel B: Failure Recall vs. Same-Split Paired Gain vs G (apples-to-apples!)
    ax2 = axes[1]
    ax2.grid(True, zorder=0)
    ax2.axhline(0.0, color=C_GLOBAL, linestyle="--", linewidth=1.1, zorder=1, label="Global Timer $G$ (0.0 pp)")

    # The forest plot identifies all variants. Label representative scatter points
    # directly and keep the two negative transferred baselines in the plotted range.
    label_offsets = {
        "Ours ZS: Auto LLM-Graph (XR-1 LoRA)": ("Ours (LLM+LoRA)", -10, 28, "right"),
        "Exact STAC-Single (16>8, cumsum)": ("STAC cumsum", -16, 12, "right"),
        "In-Domain Hide-and-Seek VLA (WB)": ("Hide&Seek VLA", 7, 6, "left"),
        "Direct VLM Judge (Qwen3-4B, raw)": ("Direct VLM Judge", 7, 10, "left"),
        "In-Domain RLDX SafeMLP Proprio": ("SafeMLP proprio", -8, -13, "right"),
        "ZS XR-1→RLDX Mahalanobis SigLIP": ("Mahalanobis SigLIP", 7, 5, "left"),
        "ZS XR-1→RLDX Mahalanobis Proprio": ("Mahalanobis proprio", -7, -11, "right"),
    }
    for r in rows:
        col = cat_col[r["cat"]]
        mk = cat_mk[r["cat"]]
        sig = r["ci_lo"] > 0
        if mk == "x":
            ax2.scatter(r["rec_pct"], r["gain_pp"], marker=mk, s=55, color=col, linewidth=1.5, zorder=3)
        else:
            ax2.scatter(
                r["rec_pct"],
                r["gain_pp"],
                marker=mk,
                s=92 if sig else 56,
                facecolor=col if sig else "white",
                edgecolor=col,
                linewidth=1.5,
                zorder=4 if sig else 3,
            )
        if r["label"] in label_offsets:
            short, dx, dy, ha = label_offsets[r["label"]]
            ax2.annotate(
                short,
                (r["rec_pct"], r["gain_pp"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=7.2,
                fontweight="bold" if sig else "normal",
                color=col if sig else "#333333",
                arrowprops={"arrowstyle": "-", "color": col, "lw": 0.7},
            )

    ax2.set_xlim(0, 107)
    ax2.margins(y=0.18)
    ax2.set_xlabel("Failure Warning Recall (%)")
    ax2.set_ylabel("Same-Split Paired Gain vs. Global Timer $G$ (pp)")
    ax2.set_title("(b) Recall vs. Paired Gain Tradeoff on RLDX-1", pad=10)
    ax2.legend(loc="lower center", fontsize=7.6)

    handles = [
        mpatches.Patch(color=C_OURS, label="Transferred LoRA monitor"),
        mpatches.Patch(color=C_OURS_ALT, label="Grasp / base VLM monitors"),
        mpatches.Patch(color=C_AMBER, label="Action Probes (STAC / ActProbe)"),
        mpatches.Patch(color=C_WHITEBOX, label="In-Domain RLDX White-Box (SAFE / Hide&Seek)"),
        mpatches.Patch(color=C_BLACKBOX_B, label="In-Domain RLDX Black-Box"),
        mpatches.Patch(color=C_FAIL, label="Direct VLM Judge (4B)"),
        mpatches.Patch(color=C_OOD, label="OOD / Transferred Baselines"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, -0.025), ncol=4, fontsize=7.6)
    fig.subplots_adjust(left=0.21, right=0.985, bottom=0.17, top=0.90)
    return _save_fig(fig, fig_dir, "fig3_rldx1_cross_vla_and_stac")


# =============================================================================
# FIGURE 4: Test-2 Equal-Duration Matched Pairs & Closed-Loop VLM Recovery Gate
# =============================================================================
def build_fig4_test2_self_correction_and_gate(
    data: dict[str, Any], fig_dir: Path
) -> list[str]:
    t2 = data["test2_all18"]
    cl = data["closed_loop"]["xr1_all18"]["reset_0steps"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.65), gridspec_kw={"wspace": 0.30})

    # --- Panel A: Test-2 Equal-Duration Matched Pairs (n=11, pre_restore) ---
    ax = axes[0]
    mp = t2["matched_pairs_summary"]["pre_restore"]
    uni = mp["univariate_wins"]
    clf = mp["paired_classifiers"]
    n_pairs = int(mp["n_valid_pairs"])
    n_tasks = sum(counts["pairs"] > 0 for counts in t2["cohort_counts"]["by_task"].values())

    feat_specs = [
        ("prop_state_drift_conf", "Proprio State Drift"),
        ("vlm_logit_last", "VLM Final Logit"),
        ("vlm_logit_delta_onset", "VLM Logit $\\Delta$ (onset)"),
        ("vlm_logit_delta", "VLM Logit $\\Delta$ (window)"),
    ]
    y = np.arange(len(feat_specs))
    h = 0.34
    sc_vals = [float(uni[k]["mean_sc"]) for k, _ in feat_specs]
    pf_vals = [float(uni[k]["mean_pf"]) for k, _ in feat_specs]

    ax.axvline(0.0, color="#555555", linestyle="-", linewidth=0.9, zorder=1)
    ax.grid(axis="x", zorder=0)
    ax.barh(y + h / 2, sc_vals, h, color=C_RESCUE, edgecolor="#1B4332", linewidth=0.7, label="Self-Corrected Success (SC)", zorder=2)
    ax.barh(y - h / 2, pf_vals, h, color=C_FAIL, edgecolor="#641E16", linewidth=0.7, label="Persistent Failure (PF)", zorder=2)

    for idx, (k, _) in enumerate(feat_specs):
        u = uni[k]
        wins = int(u["self_corr_higher"])
        pval = u["sign_test_p"]
        p_txt = f"{wins}/{n_pairs} (p={pval:.4f})" if pval is not None else f"{wins}/{n_pairs}"
        x_pos = max(sc_vals[idx], pf_vals[idx], 0.0) + 0.35
        ax.text(x_pos, idx, p_txt, va="center", ha="left", fontsize=7.8, fontweight="bold" if (pval is not None and pval <= 0.02) else "normal", color="#1A202C")

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in feat_specs], fontsize=8.4)
    ax.set_xlim(-10.8, 16.5)
    ax.set_ylim(-0.65, 4.15)
    ax.set_xlabel("Mean Signal Value over Equal-Duration Mistake Window")
    ax.set_title(f"(a) Test-2 Matched Pairs (n={n_pairs}, {n_tasks} Tasks, Pre-Restore)", pad=8)
    ax.legend(loc="upper center", ncol=2, fontsize=7.5, columnspacing=1.0)

    # Compact inset callout placed in empty bottom-left whitespace (next to positive Proprio Drift bars!)
    vlm_loto = float(clf.get("visual_vlm_dynamics", {}).get("loto_auroc", 0.0))
    fused_loto = float(clf.get("fused_continuation", {}).get("loto_auroc", 0.0))
    clk_loto = float(clf.get("same_input_clock", {}).get("loto_auroc", 0.0))
    box_txt = (
        "Unseen-Task LOTO AUROC:\n"
        f"• VLM Dynamics:  {vlm_loto:.3f}\n"
        f"• Fused Contin.:   {fused_loto:.3f}\n"
        f"• Clock Control:   {clk_loto:.3f}"
    )
    ax.text(
        0.025,
        0.04,
        box_txt,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": C_OURS, "linewidth": 0.9},
    )

    # --- Panel B: Step 3A Closed-Loop Realized FPR vs. Throughput (Test-1 + Test-2 Gate) ---
    ax2 = axes[1]
    nm_tp = float(cl["no_monitor"]["macro_throughput_per_hour"])
    ax2.axhline(nm_tp, color="#666666", linestyle="--", linewidth=1.1, zorder=1, label=f"Unmonitored ({nm_tp:.2f}/hr)")
    ax2.grid(True, zorder=0)

    alphas_order = ["alpha_0.05", "alpha_0.10", "alpha_0.15", "alpha_0.20"]
    alphas_avail = [a for a in alphas_order if a in cl["by_alpha"]]

    def _trace(ctrl_key: str) -> tuple[list[float], list[float]]:
        xs, ys = [], []
        for ak in alphas_avail:
            c = cl["by_alpha"][ak]["controllers"].get(ctrl_key)
            if c is not None:
                xs.append(100.0 * float(c["realized_fpr"]))
                ys.append(float(c["macro_throughput_per_hour"]))
        return xs, ys

    curves = [
        ("global_timer", "Global Timer ($G$)", C_GLOBAL, "s", "--"),
        ("safe_mlp_dit__raw", "SafeMLP DiT (raw, WB)", C_WHITEBOX, "^", ":"),
        ("ours_blackbox_gv__ungated", "Ours Black-Box (Test-1 ungated)", C_OURS_ALT, "o", "-."),
        ("ours_blackbox_gv__vlm_gate_d0.5", "Ours Black-Box + Test-2 VLM Gate", C_OURS, "D", "-"),
        ("oracle_full__ungated", "Simulator Oracle (ceiling)", C_ORACLE, "*", ":"),
    ]
    for ckey, lbl, col, mk, ls in curves:
        xs, ys = _trace(ckey)
        if xs:
            highlight = ckey == "ours_blackbox_gv__vlm_gate_d0.5"
            ax2.plot(xs, ys, color=col, linestyle=ls, marker=mk,
                     markersize=6.2 if highlight else 5.2, linewidth=2.2 if highlight else 1.4,
                     label=lbl, zorder=4 if highlight else 3)

    for ak, offset in (("alpha_0.10", (-62, 24)), ("alpha_0.20", (-52, 54))):
        block = cl["by_alpha"].get(ak, {})
        controllers = block.get("controllers", {})
        gate = controllers.get("ours_blackbox_gv__vlm_gate_d0.5")
        ungated = controllers.get("ours_blackbox_gv__ungated")
        if gate is None or ungated is None:
            continue
        point = (100 * gate["realized_fpr"], gate["macro_throughput_per_hour"])
        start = (100 * ungated["realized_fpr"], ungated["macro_throughput_per_hour"])
        avoided = ungated["false_aborts"] - gate["false_aborts"]
        note = f"α = {ak.split('_')[1]}\n{avoided}/{ungated['false_aborts']} false aborts avoided"
        ax2.annotate("", xy=point, xytext=start,
                     arrowprops={"arrowstyle": "->", "color": C_OURS, "lw": 1.4, "connectionstyle": "arc3,rad=0.22"})
        ax2.annotate(note, xy=point, xytext=offset, textcoords="offset points", fontsize=7.3,
                     color=C_OURS, arrowprops={"arrowstyle": "->", "color": C_OURS, "lw": 0.9},
                     bbox={"boxstyle": "round,pad=0.25", "facecolor": "#EBF4FF", "edgecolor": C_OURS, "lw": 0.7})

    ax2.set_xlabel("Realized False-Abort Rate on Successes (%)")
    ax2.set_ylabel("Closed-Loop Throughput (Successes / Hour)")
    ax2.set_title("(b) Estimated throughput with the VLM recovery gate", pad=8)
    ax2.set_xlim(1.5, 24.0)
    ax2.set_ylim(25.5, 33.6)
    ax2.legend(loc="lower right", fontsize=7.3)

    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.14, top=0.90)
    return _save_fig(fig, fig_dir, "fig4_test2_self_correction_and_gate")


# =============================================================================
# FIGURE 5: Step 3A Exact Finite-Budget Curves & Reset-Overhead Robustness
# =============================================================================
def build_fig5_closed_loop_budget_and_reset(
    data: dict[str, Any], fig_dir: Path
) -> list[str]:
    cl = data["closed_loop"]
    xr0 = cl["xr1_all18"]["reset_0steps"]
    xr60 = cl["xr1_all18"].get("reset_60steps")
    rldx0 = (cl.get("rldx1_6tasks") or {}).get("reset_0steps")

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.45), gridspec_kw={"wspace": 0.28})

    # --- Panel A: Exact DP Finite-Budget Success Rate P(Success <= B) @ alpha=0.10 ---
    ax = axes[0]
    ax.grid(True, zorder=0)
    budgets = ["1.5H", "2.0H", "3.0H", "5.0H"]
    bx = np.array([1.5, 2.0, 3.0, 5.0])

    nm_sr = [100.0 * float(xr0["no_monitor"]["macro_budget_sr"][b]) for b in budgets]
    ax.plot(bx, nm_sr, color="#666666", linestyle="--", marker="o", markersize=4.8, linewidth=1.4, label="Unmonitored Policy", zorder=2)

    a10 = xr0["by_alpha"]["alpha_0.10"]["controllers"]
    cl_sota = data.get("closed_loop_sota") or {}
    sota_xr0_a10 = (cl_sota.get("xr1_all18") or {}).get("reset_0steps", {}).get("by_alpha", {}).get("alpha_0.10", {})
    sota_a10_c = sota_xr0_a10.get("controllers", {})
    specs_a = [
        ("global_timer", "Global Timer ($G$)", C_GLOBAL, "s", "--", a10),
        ("fiper_rnd_vla__raw", "FIPER-RND (VLA OOD)", C_OOD, "v", ":", sota_a10_c),
        ("direct_vlm_judge_ens__raw", "Direct VLM Judge (4B)", C_FAIL, "X", ":", sota_a10_c),
        ("actprobe_actions__aligned", "ActProbe (+G)", C_AMBER, "P", "-.", sota_a10_c),
        ("safe_mlp_dit__raw", "SafeMLP DiT (raw, WB)", C_WHITEBOX, "^", ":", a10),
        ("hide_and_seek_vla__raw", "Hide-and-Seek VLA (WB)", C_BLACKBOX_B, "h", "-.", sota_a10_c),
        ("ours_blackbox_gv__vlm_gate_d0.5", "Ours Black-Box + Test-2 Gate", C_OURS, "D", "-", a10),
        ("oracle_full__vlm_gate_d1.0", "Sim. Oracle + Gate (ceiling)", C_ORACLE, "*", ":", a10),
    ]
    for ckey, lbl, col, mk, ls, src in specs_a:
        if ckey in src:
            ys = [100.0 * float(src[ckey]["macro_budget_sr"][b]) for b in budgets]
            ax.plot(bx, ys, color=col, linestyle=ls, marker=mk, markersize=6.2 if "ours" in ckey else 5.0, linewidth=2.3 if "ours" in ckey else 1.4, label=lbl, zorder=4 if "ours" in ckey else 3)

    if "ours_blackbox_gv__vlm_gate_d0.5" in a10:
        sr_2h_ours = 100.0 * float(a10["ours_blackbox_gv__vlm_gate_d0.5"]["macro_budget_sr"]["2.0H"])
        sr_2h_nm = nm_sr[1]
        ax.annotate(
            f"2.0H: {sr_2h_ours:.1f}%\n({sr_2h_ours - sr_2h_nm:+.1f} pp)",
            xy=(2.0, sr_2h_ours),
            xytext=(2.35, sr_2h_ours - 7.5),
            fontsize=7.8,
            fontweight="bold",
            color=C_OURS,
            arrowprops={"arrowstyle": "->", "color": C_OURS, "lw": 1.1},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#EBF4FF", "edgecolor": C_OURS, "lw": 0.8},
        )

    ax.set_xticks(bx)
    ax.set_xticklabels(budgets)
    ax.set_ylim(63, 98)
    ax.set_xlabel("Fixed Wall-Clock Execution Budget $B$ (Multiple of Horizon $H$)")
    ax.set_ylabel("Exact Finite-Budget Success Rate $P(\\mathrm{Success} \\leq B)$ (%)")
    ax.set_title("(a) Exact Analytical Finite-Budget Success Rate (XR-1 All-18, $\\alpha=0.10$)", pad=8)
    ax.legend(loc="lower right", fontsize=6.9)

    # --- Panel B: Relative Throughput Gain vs. Unmonitored (R=0 vs R=60 & RLDX-1) ---
    ax2 = axes[1]
    ax2.axhline(0.0, color="#444444", linestyle="-", linewidth=0.9, zorder=1)
    ax2.grid(axis="y", zorder=0)

    groups = []
    # Group 1: XR-1 R=0 (alpha=0.10)
    p0 = xr0["by_alpha"]["alpha_0.10"]["paired_vs_no_monitor"]
    sota_p0 = sota_xr0_a10.get("paired_vs_no_monitor", {})
    g1_items = [
        ("Global Timer", p0["global_timer"], C_GLOBAL),
        ("SafeMLP DiT", p0["safe_mlp_dit__raw"], C_WHITEBOX),
    ]
    if "direct_vlm_judge_ens__raw" in sota_p0:
        g1_items.append(("Direct VLM Judge", sota_p0["direct_vlm_judge_ens__raw"], C_FAIL))
    if "hide_and_seek_vla__raw" in sota_p0:
        g1_items.append(("Hide&Seek VLA", sota_p0["hide_and_seek_vla__raw"], C_BLACKBOX_B))
    g1_items.append(("Ours + Gate", p0["ours_blackbox_gv__vlm_gate_d0.5"], C_OURS))
    groups.append(("XR-1, gated monitor\n(R = 0 steps)", g1_items))

    # Group 2: XR-1 R=60 (3.0s reset, alpha=0.10)
    if xr60 and "alpha_0.10" in xr60["by_alpha"]:
        p60 = xr60["by_alpha"]["alpha_0.10"]["paired_vs_no_monitor"]
        sota_p60 = (cl_sota.get("xr1_all18") or {}).get("reset_60steps", {}).get("by_alpha", {}).get("alpha_0.10", {}).get("paired_vs_no_monitor", {})
        g2_items = [
            ("Global Timer", p60["global_timer"], C_GLOBAL),
            ("SafeMLP DiT", p60["safe_mlp_dit__raw"], C_WHITEBOX),
        ]
        if "direct_vlm_judge_ens__raw" in sota_p60:
            g2_items.append(("Direct VLM Judge", sota_p60["direct_vlm_judge_ens__raw"], C_FAIL))
        if "hide_and_seek_vla__raw" in sota_p60:
            g2_items.append(("Hide&Seek VLA", sota_p60["hide_and_seek_vla__raw"], C_BLACKBOX_B))
        g2_items.append(("Ours + Gate", p60["ours_blackbox_gv__vlm_gate_d0.5"], C_OURS))
        groups.append(("XR-1, gated monitor\n(R = 60 steps / 3 s)", g2_items))

    # Group 3: RLDX-1 6-task (alpha=0.10, zero RLDX training)
    if rldx0 and "alpha_0.10" in rldx0["by_alpha"]:
        pr = rldx0["by_alpha"]["alpha_0.10"]["paired_vs_no_monitor"]
        sota_pr = (cl_sota.get("rldx1_6tasks") or {}).get("reset_0steps", {}).get("by_alpha", {}).get("alpha_0.10", {}).get("paired_vs_no_monitor", {})
        r_ours_key = "ours_xr1_zeroshot_llm_lora10__ungated"
        if r_ours_key not in pr:
            r_ours_key = "ours_xr1_zeroshot_llm_lora10__vlm_gate_d0.5"
        r_safe_key = "safe_mlp_rldx_msat__raw"
        g3_items = [
            ("Global Timer", pr["global_timer"], C_GLOBAL),
            ("SafeMLP MSAT", pr[r_safe_key], C_WHITEBOX),
        ]
        if "direct_vlm_judge_ens__raw" in sota_pr:
            g3_items.append(("Direct VLM Judge", sota_pr["direct_vlm_judge_ens__raw"], C_FAIL))
        if "hide_and_seek_vla__raw" in sota_pr:
            g3_items.append(("Hide&Seek VLA", sota_pr["hide_and_seek_vla__raw"], C_BLACKBOX_B))
        g3_items.append(("Ours ZS", pr[r_ours_key], C_OURS))
        groups.append(
            ("RLDX-1, transferred monitor\n(" + ("ungated" if r_ours_key.endswith("__ungated") else "gated") + ", R = 0 steps)", g3_items)
        )

    gx = np.arange(len(groups))
    max_items = max(len(g[1]) for g in groups)
    bw = 0.78 / max_items
    seen_lbl = set()
    for gi, (g_lbl, items) in enumerate(groups):
        n_it = len(items)
        for bi, (name, stat, col) in enumerate(items):
            pos = gx[gi] + (bi - (n_it - 1) / 2.0) * bw
            val = 100.0 * float(stat["macro_throughput_rel_gain"])
            lo = 100.0 * float(stat["macro_throughput_rel_ci95"][0])
            hi = 100.0 * float(stat["macro_throughput_rel_ci95"][1])
            err_lo = max(0.0, val - lo)
            err_hi = max(0.0, hi - val)
            leg_lbl = None
            canon = {
                "Global Timer": "Global Timer ($G$)",
                "SafeMLP DiT": "White-Box SafeMLP (DiT / MSAT)",
                "SafeMLP MSAT": "White-Box SafeMLP (DiT / MSAT)",
                "Direct VLM Judge": "Direct VLM Judge (Qwen3-4B)",
                "Hide&Seek VLA": "White-Box Hide-and-Seek VLA",
                "Ours + Gate": "Physical monitor (Ours)",
                "Ours ZS": "Physical monitor (Ours)",
            }[name]
            if canon not in seen_lbl:
                leg_lbl = canon
                seen_lbl.add(canon)
            ax2.bar(pos, val, bw * 0.92, color=col, edgecolor="#1A202C", linewidth=0.7, zorder=2, label=leg_lbl)
            ax2.errorbar(pos, val, yerr=[[err_lo], [err_hi]], fmt="none", ecolor="#1A202C", elinewidth=1.1, capsize=2.8, zorder=3)
            if val >= 0:
                ax2.text(pos, hi + 1.3, f"{val:+.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold" if col == C_OURS else "normal", color=col)
            else:
                ax2.text(pos, lo - 1.5, f"{val:+.1f}%", ha="center", va="top", fontsize=7.4, color=col)

    ax2.set_xticks(gx)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax2.set_ylabel("Throughput Gain vs. Unmonitored (%, 95% CI)")
    ax2.set_title("(b) Reset-Overhead Robustness & Cross-VLA Closed-Loop Gain", pad=8)
    ax2.set_ylim(-26, 62 if max_items > 3 else 49)
    ax2.legend(loc="upper center", ncol=2 if max_items > 3 else 1, fontsize=7.0 if max_items > 3 else 7.4)

    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.15, top=0.90)
    return _save_fig(fig, fig_dir, "fig5_closed_loop_budget_and_reset")


# =============================================================================
# FIGURE 6: Step 3B Live Online Closed-Loop XR-1 + Qwen3-VL & Real-Time Latency
# =============================================================================
def _false_abort(session: dict, arm_key: str) -> bool:
    reference = session["arms"]["unmonitored"]
    arm = session["arms"][arm_key]
    if not reference["session_succeeded"] or not arm["num_aborts"]:
        return False
    if not arm["session_succeeded"]:
        return True
    reference_attempts = reference.get("attempts", [])
    arm_attempts = arm.get("attempts", [])
    return bool(reference_attempts and arm_attempts and reference_attempts[0].get("succeeded")
                and arm_attempts[0].get("aborted"))


def build_fig6_live_online_closed_loop_and_latency(
    data: dict[str, Any], fig_dir: Path
) -> list[str]:
    live = data["live_summary"]
    sessions = data.get("live_sessions", [])
    arms = live["arms"]
    tasks = live["tasks"]
    lat = live["realtime_latency"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.45), gridspec_kw={"width_ratios": [1.15, 1.15, 1.05], "wspace": 0.44})

    # --- Panel A: Per-Task & Overall Live Throughput + Session SR ---
    ax = axes[0]
    ax.grid(axis="y", zorder=0)
    short_map = {
        "BreadSelection": "Bread\nSel.",
        "KettleBoiling": "Kettle\nBoil.",
        "SearingMeat": "Searing\nMeat",
        "WaffleReheat": "Waffle\nReheat",
    }
    x_lbls = [short_map.get(t, t) for t in tasks] + ["Macro\nOverall"]
    x = np.arange(len(x_lbls))
    bw = 0.26

    arm_specs = [
        ("unmonitored", "Unmonitored", "#718096"),
        ("global_timer", "Global Timer ($G$)", C_WHITEBOX),
        ("ours_blackbox_gated", "Ours Live (Black-Box)", C_OURS),
    ]
    for ai, (akey, albl, col) in enumerate(arm_specs):
        vals = [float(arms[akey]["by_task"][t]["throughput_per_hour"]) for t in tasks]
        vals.append(float(arms[akey]["macro_throughput_per_hour"]))
        srs = [
            f"{arms[akey]['by_task'][t]['session_successes']}/{arms[akey]['by_task'][t]['sessions']}"
            for t in tasks
        ] + [f"{arms[akey]['session_successes']}/{arms[akey]['sessions']}"]
        pos = x + (ai - 1) * bw
        ax.bar(pos, vals, bw * 0.92, color=col, edgecolor="#1A202C", linewidth=0.7, label=albl, zorder=2)
        for px, pv, sr_s in zip(pos, vals, srs):
            ax.text(px, pv + 0.9, sr_s, ha="center", va="bottom", rotation=90, fontsize=7.0, fontweight="bold" if akey == "ours_blackbox_gated" else "normal", color="#1A202C")

    ax.axvline(len(tasks) - 0.5, color="#A0AEC0", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbls, fontsize=8.0)
    ax.margins(y=0.22)
    ax.set_ylabel("Live Throughput (Successes / Hour)")
    ax.set_title(f"(a) Live throughput ({live['num_sessions_total']} paired sessions)", pad=8)
    ax.legend(loc="upper right", fontsize=7.4)

    # --- Panel B: Exact Paired Session-Level Step Savings ---
    ax2 = axes[1]
    ax2.grid(axis="y", zorder=0)

    if sessions:
        ax2.axhline(0.0, color="#444444", linewidth=0.9, zorder=1)
        # Order sessions by task then session index
        ordered = sorted(sessions, key=lambda r: (tasks.index(r["task"]), r["session_idx"]))
        n_reference_success = sum(r["arms"]["unmonitored"]["session_succeeded"] for r in ordered)
        n_timer_fa = sum(_false_abort(r, "global_timer") for r in ordered)
        n_ours_fa = sum(_false_abort(r, "ours_blackbox_gated") for r in ordered)
        # Compute paired delta = (unmon_steps - arm_steps) / budget_steps * 100
        # Mark rescues & false aborts!
        g_deltas, o_deltas = [], []
        o_wins = o_losses = o_ties = 0
        for rec in ordered:
            B = float(rec["budget_steps"])
            u = rec["arms"]["unmonitored"]
            g = rec["arms"]["global_timer"]
            o = rec["arms"]["ours_blackbox_gated"]
            # Positive = fewer steps than unmonitored OR turned fail into success
            du_g = 100.0 * (float(u["total_env_steps"]) - float(g["total_env_steps"])) / B
            du_o = 100.0 * (float(u["total_env_steps"]) - float(o["total_env_steps"])) / B
            g_deltas.append(du_g)
            o_deltas.append(du_o)

            # Classify paired outcome for Ours
            if (o["session_succeeded"] and not u["session_succeeded"]) or (
                o["session_succeeded"] == u["session_succeeded"] and o["total_env_steps"] < u["total_env_steps"]
            ):
                o_wins += 1
            elif (not o["session_succeeded"] and u["session_succeeded"]) or (
                o["session_succeeded"] == u["session_succeeded"] and o["total_env_steps"] > u["total_env_steps"]
            ):
                o_losses += 1
            else:
                o_ties += 1

        # Mark paired changes and false aborts using the same rule as Table 6.
        for idx, rec in enumerate(ordered):
            u_rec = rec["arms"]["unmonitored"]
            o_rec = rec["arms"]["ours_blackbox_gated"]
            u_s = u_rec["session_succeeded"]
            o_s = o_rec["session_succeeded"]
            g_is_fa = _false_abort(rec, "global_timer")

            ax2.scatter(
                idx - 0.16,
                g_deltas[idx],
                marker="x" if g_is_fa else "s",
                s=44 if g_is_fa else 20,
                color=C_FAIL if g_is_fa else C_WHITEBOX,
                linewidth=1.7 if g_is_fa else 0.9,
                alpha=0.92,
                zorder=4 if g_is_fa else 3,
                label=(f"$G$ false abort ({n_timer_fa}/{n_reference_success})" if g_is_fa else "$G$ step saving"),
            )
            if o_deltas[idx] != 0.0:
                ax2.vlines(idx + 0.16, 0, o_deltas[idx], color=C_OURS, linewidth=2.0, zorder=3)
            ax2.scatter(
                idx + 0.16,
                o_deltas[idx],
                marker="*" if (o_s and not u_s) else "D",
                s=120 if (o_s and not u_s) else 28,
                color=C_RESCUE if (o_s and not u_s) else C_OURS,
                edgecolor="#1A202C" if (o_s and not u_s) else C_OURS,
                linewidth=0.7,
                zorder=5 if (o_s and not u_s) else 4,
                label=("Ours live rescue (F→S)" if (o_s and not u_s) else "Ours step saving"),
            )
            if o_s and not u_s:
                ax2.annotate(
                    f"{rec['task']} s{rec['session_idx']:02d}\nFailure → success",
                    xy=(idx + 0.16, o_deltas[idx]),
                    xytext=(-8, 13),
                    textcoords="offset points",
                    ha="right",
                    fontsize=7.2,
                    fontweight="bold",
                    color=C_RESCUE,
                    arrowprops={"arrowstyle": "->", "color": C_RESCUE, "lw": 1.1},
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#E6FFFA", "edgecolor": C_RESCUE, "lw": 0.7},
                )

        # Task dividers
        present_tasks = list(dict.fromkeys(rec["task"] for rec in ordered))
        sizes = [sum(rec["task"] == task for rec in ordered) for task in present_tasks]
        ends = np.cumsum(sizes) - 0.5
        for edge in ends[:-1]:
            ax2.axvline(edge, color="#CBD5E0", linestyle=":", linewidth=0.9)
        ax2.set_xticks(ends - np.array(sizes) / 2)
        ax2.set_xticklabels([short_map.get(t, t) for t in present_tasks], fontsize=7.6)
        ax2.margins(y=0.23)
        ax2.text(
            0.03,
            0.96,
            f"{o_wins} wins, {o_losses} losses, {o_ties} ties\n{n_ours_fa}/{n_reference_success} false aborts",
            transform=ax2.transAxes,
            ha="left",
            va="top",
            fontsize=7.4,
            fontweight="bold",
            color=C_OURS,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#EBF4FF", "edgecolor": C_OURS, "lw": 0.8},
        )
        # Deduplicate legend
        h_all, l_all = ax2.get_legend_handles_labels()
        dedup = {}
        for hh, ll in zip(h_all, l_all):
            if ll not in dedup:
                dedup[ll] = hh
        ax2.legend(dedup.values(), dedup.keys(), loc="lower right", fontsize=6.9)
        ax2.set_ylabel("Steps saved vs. unmonitored (% of budget)")
        ax2.set_title(f"(b) Paired step savings ({len(ordered)} sessions)", pad=8)
    else:
        # Fallback: show aggregate steps/success bar comparison when individual sessions aren't unpacked
        arm_k = ("unmonitored", "global_timer", "ours_blackbox_gated")
        vals = [float(arms[k]["pooled_steps_per_success"]) for k in arm_k]
        ax2.bar([0, 1, 2], vals, color=["#718096", C_WHITEBOX, C_OURS], edgecolor="#1A202C", width=0.55)
        ax2.set_xticks([0, 1, 2])
        ax2.set_xticklabels(["Unmon.", "Global $G$", "Ours Live"])
        ax2.set_ylabel("Pooled Env Steps / Success")
        ax2.set_title("(b) Pooled steps per success", pad=8)

    # --- Panel C: Real-Time H100 Control Cycle Latency Budget (800 ms chunk) ---
    ax3 = axes[2]
    ax3.grid(axis="x", zorder=0)

    xr1_ms = float(lat["xr1_infer"]["mean_ms"])
    vlm_ms = float(lat["vlm_query"]["mean_ms"])
    vlm_amort = 0.5 * vlm_ms
    mlp_ms = float(lat["grasp_mlp"]["mean_ms"])
    log_ms = float(lat["monitor_logic"]["mean_ms"])
    tot_sync = xr1_ms + vlm_amort + mlp_ms + log_ms
    headroom = max(0.0, 800.0 - tot_sync)

    # Top bar: 800 ms cycle budget decomposition with inline segment labels
    y_cyc = 3.2
    ax3.barh(y_cyc, xr1_ms, height=0.58, color="#718096", edgecolor="#1A202C", lw=0.7)
    ax3.barh(y_cyc, vlm_amort, left=xr1_ms, height=0.58, color=C_OURS, edgecolor="#1A202C", lw=0.7)
    ax3.barh(y_cyc, mlp_ms + log_ms, left=xr1_ms + vlm_amort, height=0.58, color=C_AMBER, edgecolor="#1A202C", lw=0.7)
    ax3.barh(y_cyc, headroom, left=tot_sync, height=0.58, color="#EDF2F7", edgecolor="#A0AEC0", lw=0.7, hatch="..")
    ax3.text(xr1_ms * 0.5, y_cyc, f"XR-1\n{xr1_ms:.0f} ms", ha="center", va="center", fontsize=7.1, fontweight="bold", color="white")
    ax3.text(xr1_ms + vlm_amort * 0.5, y_cyc, f"VLM/2\n{vlm_amort:.0f} ms", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white")
    ax3.text(tot_sync + headroom * 0.5, y_cyc, f"Free\n{headroom:.0f} ms", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#4A5568")
    ax3.vlines(800.0, y_cyc - 0.39, y_cyc + 0.32, color=C_FAIL, linestyle="--", linewidth=1.2, zorder=4)
    ax3.text(800.0 - 8, y_cyc + 0.36, "800 ms Cycle\n(20 Hz × 16)", ha="right", va="bottom", fontsize=7.2, fontweight="bold", color=C_FAIL)

    # Lower horizontal bars: individual component mean & p95 latency
    comp_rows = [
        ("Monitor Logic", log_ms, float(lat["monitor_logic"]["p95_ms"]), C_AMBER),
        ("148-D Grasp MLP", mlp_ms, float(lat["grasp_mlp"]["p95_ms"]), C_OURS_ALT),
        ("Qwen3-VL-4B (1 call)", vlm_ms, float(lat["vlm_query"]["p95_ms"]), C_OURS),
        ("XR-1 Inference", xr1_ms, float(lat["xr1_infer"]["p95_ms"]), "#718096"),
    ]
    y_comp = np.array([0.0, 0.72, 1.44, 2.16])
    for yc, (clbl, mn, p95, col) in zip(y_comp, comp_rows):
        ax3.barh(yc, mn, height=0.44, color=col, edgecolor="#1A202C", lw=0.65, zorder=2)
        ax3.plot([mn, p95], [yc, yc], color="#1A202C", lw=1.2, zorder=3)
        ax3.scatter([p95], [yc], marker="|", s=40, color="#1A202C", zorder=3)
        txt = f"{mn:.3f} ms (p95 {p95:.3f})" if mn < 1.0 else f"{mn:.1f} ms (p95 {p95:.0f})"
        ax3.text(max(mn, p95) + 12, yc, txt, va="center", ha="left", fontsize=7.3, fontweight="bold" if col in (C_OURS, C_OURS_ALT) else "normal")

    ax3.set_yticks(list(y_comp) + [y_cyc])
    ax3.set_yticklabels([c[0] for c in comp_rows] + ["800 ms Cycle\n(Amortized)"], fontsize=7.9)
    ax3.set_xlim(0, 865)
    ax3.set_ylim(-0.45, 4.15)
    ax3.set_title("(c) Mean latency per 800 ms cycle", pad=8)

    # Measured end-to-end wall time, including synchronous monitor inference.
    u_ws = float(arms["unmonitored"]["total_wall_sec"]) / max(1, int(arms["unmonitored"]["session_successes"]))
    o_ws = float(arms["ours_blackbox_gated"]["total_wall_sec"]) / max(1, int(arms["ours_blackbox_gated"]["session_successes"]))
    pct_diff = 100.0 * (o_ws - u_ws) / u_ws
    ax3.set_xlabel(f"H100 latency (ms; bar = mean, tick = p95)\n"
                   f"Wall time/success: {o_ws:.1f} s vs. {u_ws:.1f} s unmonitored ({pct_diff:+.1f}%)")

    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.15, top=0.90)
    return _save_fig(fig, fig_dir, "fig6_live_online_closed_loop_and_latency")


# =============================================================================
# CAMERA-READY BOOKTABS LATEX TABLES
# =============================================================================
def _write_table(tab_dir: Path, filename: str, content: str) -> str:
    tab_dir.mkdir(parents=True, exist_ok=True)
    out = tab_dir / filename
    out.write_text(content.strip() + "\n")
    return str(out)


def _timer_cells(timer: dict) -> str:
    return (f"{100*timer['macro_lead_frac']:.2f}\\% & "
            f"{100*timer['realized_fpr']:.1f}\\% / {100*timer['failure_recall']:.0f}\\% & "
            "$0.00$ & ---")


def generate_table1_xr1(data: dict[str, Any], tab_dir: Path) -> str:
    vla = data["vla_baselines"]
    t1p = data["test1_proprio"]
    t1d = data["test1_dit"]
    ora = data["oracle_all18"]

    p1 = vla["protocol1_all18_5fold_5pct_fpr"]
    p2b = vla["protocol2b_10to8_zero_shot_transfer_5pct_fpr"]
    a18_p = t1p["all18_end_to_end_5pct_fpr"]
    a18_d = t1d["all18_end_to_end_5pct_fpr"]
    pb_p = t1p["protocol_b_aligned_zero_shot_transfer_10to8"]
    pb_d = t1d["protocol_b_aligned_zero_shot_transfer_10to8"]

    g1 = next(iter(p1.values()))["global_timer"]
    g2b = next(iter(p2b.values()))["global_timer"]

    def _vla_cells(blk: dict, key: str, mode: str) -> str:
        if key not in blk:
            return "--- & --- & --- & ---"
        r = blk[key]
        a = r[mode]
        d = r["aligned_minus_global" if mode == "aligned_with_global" else "standalone_minus_global"]
        sig = float(d["ci95_frac"][0]) > 0
        return (
            f"{100*a['macro_lead_frac']:.2f}\\% & {100*a['realized_fpr']:.1f}\\% / {100*a['failure_recall']:.0f}\\% & "
            f"{_fmt_signed_pp(d['mean_gain_frac'], sig)} & {_fmt_ci_pp(d['ci95_frac'], sig)}"
        )

    def _ours_cells(ev: dict, arm_k: str, bold: bool = False) -> str:
        a = ev["arms"][arm_k]
        d = ev["paired"][f"{arm_k}_minus_global_timer"]
        sig = float(d["ci95_frac"][0]) > 0
        ld = f"\\textbf{{{100*a['macro_lead_frac']:.2f}\\%}}" if bold else f"{100*a['macro_lead_frac']:.2f}\\%"
        return (
            f"{ld} & {100*a['realized_fpr']:.1f}\\% / {100*a['failure_recall']:.0f}\\% & "
            f"{_fmt_signed_pp(d['mean_gain_frac'], sig)} & {_fmt_ci_pp(d['ci95_frac'], sig)}"
        )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{\textbf{XR-1 warning lead at 5\% nominal false-positive rate (FPR).} Left, five-fold evaluation on 18 tasks (360 rollouts). Right, transfer from 10 training tasks to eight unseen tasks. Lead is a percentage of the task horizon. Each gain is paired against the timer $G$ for its evaluation split. Bold gains have a strictly positive lower 95\% task-bootstrap confidence bound.}",
        r"\label{tab:xr1_main_test1}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{llcccc|cccc}",
        r"\toprule",
        r" & & \multicolumn{4}{c|}{\textbf{All 18 Tasks (360 Rollouts, 5-Fold)}} & \multicolumn{4}{c}{\textbf{Proto 2B True Zero-Shot (10$\to$8 Unseen)}} \\",
        r"\textbf{Method} & \textbf{Access} & \textbf{Lead} & \textbf{FPR / Rec} & \textbf{$\Delta$ vs.\ $G$} & \textbf{95\% CI (pp)} & \textbf{Lead} & \textbf{FPR / Rec} & \textbf{$\Delta$ vs.\ $G$} & \textbf{95\% CI (pp)} \\",
        r"\midrule",
        f"Timer $G$ (VLA baselines) & Time only & {_timer_cells(g1)} & {_timer_cells(g2b)} \\\\",
        r"\midrule",
    ]
    vla_rows = [
        ("Action Dispersion ($+G_{\\text{al}}$)", "Black-box", "action_chunk_dispersion__running_max", "aligned_with_global"),
        ("Action Inconsistency ($+G_{\\text{al}}$)", "Black-box", "stac_action_inconsistency__running_max", "aligned_with_global"),
        ("Mahalanobis Proprio ($+G_{\\text{al}}$)", "Black-box", "mahalanobis_proprio_pca32__running_max", "aligned_with_global"),
        ("Mahalanobis SigLIP ($+G_{\\text{al}}$)", "Black-box", "mahalanobis_siglip3cam_pca64__running_max", "aligned_with_global"),
        ("Mahalanobis DiT ($+G_{\\text{al}}$)", "White-box", "mahalanobis_dit_pca64__running_max", "aligned_with_global"),
        ("SafeMLP SigLIP ($+G_{\\text{al}}$)", "Black-box", "safe_mlp_siglip3cam__running_max", "aligned_with_global"),
        ("SafeMLP Proprio ($+G_{\\text{al}}$)", "Black-box", "safe_mlp_proprio__running_max", "aligned_with_global"),
        ("SafeLSTM DiT (raw)", "White-box", "safe_lstm_dit__running_max", "standalone"),
        ("SafeMLP DiT (raw)", "White-box", "safe_mlp_dit__running_max", "standalone"),
        ("SafeMLP DiT ($+G_{\\text{al}}$)", "White-box", "safe_mlp_dit__running_max", "aligned_with_global"),
    ]
    for lbl, acc, key, mode in vla_rows:
        lines.append(f"{lbl} & {acc} & {_vla_cells(p1, key, mode)} & {_vla_cells(p2b, key, mode)} \\\\")

    # Unified Stage-1 published SOTA + Direct VLM Judge rows (when present)
    s14 = data.get("s14") or {}
    p0b_x = (s14.get("p0b_xr1") or {}).get("by_alpha", {}).get("alpha_0.05", {})
    p0a_x = (s14.get("p0a_xr1") or {}).get("by_alpha", {}).get("alpha_0.05", {})
    p2b_s14 = (s14.get("p2b") or {}).get("models", {})
    if p0b_x.get("all_5fold") and p0b_x.get("protocol2b_10to8_zero_shot"):
        s1_p1, s1_2b = p0b_x["all_5fold"], p0b_x["protocol2b_10to8_zero_shot"]
        lines.append(r"\midrule")
        for lbl, acc, key, mode in (
            ("FIPER-RND (VLA OOD, raw)", "White-box", "fiper_rnd_vla__running_max", "standalone"),
            ("PCA-KMeans (VLA OOD, $+G_{\\text{al}}$)", "White-box", "pca_kmeans_vla__running_max", "aligned_with_global"),
            ("ActProbe (Actions, $+G_{\\text{al}}$)", "Black-box", "actprobe_actions__running_max", "aligned_with_global"),
            ("Hide-and-Seek-Zero (step-count ctrl)", "All-zero", "hide_and_seek_zero_ctrl__running_mean", "standalone"),
            ("Hide-and-Seek Proprio ($+G_{\\text{al}}$)", "Black-box", "hide_and_seek_proprio__running_max", "aligned_with_global"),
            ("Hide-and-Seek VLA (raw)", "White-box", "hide_and_seek_vla__running_max", "standalone"),
        ):
            lines.append(f"{lbl} & {acc} & {_vla_cells(s1_p1, key, mode)} & {_vla_cells(s1_2b, key, mode)} \\\\")
    if p0a_x.get("all_5fold") and p0a_x.get("protocol2b_10to8_zero_shot"):
        d_p1, d_2b = p0a_x["all_5fold"], p0a_x["protocol2b_10to8_zero_shot"]
        lines.append(f"Direct VLM Judge (Qwen3-4B, raw best) & Black-box & {_vla_cells(d_p1, 'direct_judge_ensemble_mean__running_max', 'standalone')} & {_vla_cells(d_2b, 'direct_judge_ensemble_mean__running_max', 'standalone')} \\\\")
        lines.append(f"Direct VLM Judge (Qwen3-4B, $+G_{{\\text{{al}}}}$ best) & Black-box & {_vla_cells(d_p1, 'direct_failure_judge__running_mean', 'aligned_with_global')} & {_vla_cells(d_2b, 'direct_failure_judge__running_mean', 'aligned_with_global')} \\\\")

    lines.append(r"\midrule")
    monitor_g1 = a18_p["grasp_stage_only_all18_aligned"]["arms"]["global_timer"]
    monitor_g2 = pb_p["univ_grasp_stage_only_no_vlm"]["arms"]["global_timer"]
    lines.append(f"Timer $G$ (physical monitors) & Time only & {_timer_cells(monitor_g1)} & {_timer_cells(monitor_g2)} \\\\")
    # Ours rows
    k_bb_a18 = "zeroshot_hand__gv_raw_soft_verholds__all18_aligned"
    if k_bb_a18 not in a18_p:
        k_bb_a18 = "zeroshot_hand__gv_raw_hard_verholds__all18_aligned"
    lines.append(
        f"\\textbf{{Ours: Grasp Stage Only (no VLM)}} & Black-box & "
        f"{_ours_cells(a18_p['grasp_stage_only_all18_aligned'], 'full_physical')} & "
        f"{_ours_cells(pb_p['univ_grasp_stage_only_no_vlm'], 'stage_clock')} \\\\"
    )
    lines.append(
        f"\\textbf{{Ours: Black-Box Proprio + Qwen3-4B ZS}} & \\textbf{{Black-box}} & "
        f"{_ours_cells(a18_p[k_bb_a18], 'full_physical', bold=True)} & "
        f"{_ours_cells(pb_p['llm_graph_zs__grasp_raw_hard_verholds'], 'full_physical')} \\\\"
    )
    if "qwen3_vl_8b" in p2b_s14:
        m8_a18 = p2b_s14["qwen3_vl_8b"]["test1"]["alpha_0.05"]["all18_5fold"]
        m8_2b = p2b_s14["qwen3_vl_8b"]["test1"]["alpha_0.05"]["proto2b_10to8_zeroshot"]
        lines.append(
            f"\\textbf{{Ours: Black-Box Proprio + Qwen3-8B ZS}} & \\textbf{{Black-box}} & "
            f"{_ours_cells(m8_a18, 'full_physical', bold=True)} & "
            f"{_ours_cells(m8_2b, 'full_physical', bold=True)} \\\\"
        )
    lines.append(
        f"\\textbf{{Ours: DiT Grasp + Qwen3-4B ZS}} & DiT + VLM & "
        f"{_ours_cells(a18_d['zeroshot_hand__gv_raw_hard_verholds__all18_aligned'], 'full_physical', bold=True)} & "
        f"{_ours_cells(pb_d['llm_graph_zs__grasp_raw_hard_verholds'], 'full_physical', bold=True)} \\\\"
    )
    lines.append(r"\midrule")
    oracle_g = ora["oracle_hierarchy"]["arms"]["global_timer"]
    lines.append(f"Timer $G$ (oracle split) & Time only & {_timer_cells(oracle_g)} & --- & --- & --- & --- \\\\")
    oa = ora["oracle_hierarchy"]["arms"]["full_physical"]
    od = ora["oracle_hierarchy"]["paired"]["full_physical_minus_global_timer"]
    lines.append(
        f"Simulator Oracle (privileged ceiling) & Full sim & "
        f"{100*oa['macro_lead_frac']:.2f}\\% & {100*oa['realized_fpr']:.1f}\\% / {100*oa['failure_recall']:.0f}\\% & "
        f"{_fmt_signed_pp(od['mean_gain_frac'], od['ci95_frac'][0] > 0)} & {_fmt_ci_pp(od['ci95_frac'], od['ci95_frac'][0] > 0)} & --- & --- & --- & --- \\\\"
    )
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    return _write_table(tab_dir, "table1_xr1_all18_and_zeroshot.tex", "\n".join(lines))


def generate_table2_perception(data: dict[str, Any], tab_dir: Path) -> str:
    t1p = data["test1_proprio"]
    t1d = data["test1_dit"]
    xvla = data["rldx_alpha10"]
    rvlm = data.get("rldx_vlm_auroc")

    pg = xvla["perception_cross_vla_grasp"]
    b_place = t1p.get("baseline_placement_transfer_10to8", {})
    v_diag = t1p.get("vlm_destination_diagnostics_heldout8", {})

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{\textbf{Grasp and placement perception on unseen tasks and across policies.} Part A evaluates transfer from ten XR-1 training tasks to eight held-out tasks. Part B evaluates grasp on RLDX-1. The in-domain RLDX-1 rows provide reference scores. AUROC measures ranking performance. F1 is reported where available.}",
        r"\label{tab:perception_transfer}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"\textbf{Setting \& stream} & \textbf{Target Predicate} & \textbf{AUROC} & \textbf{F1} \\",
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{Part A: XR-1 10-Train $\to$ 8 Unseen Tasks (Mechanistic Dissociation)}} \\",
        f"\\texttt{{proprio\\_actions}} MLP-128 (black-box) & Universal Grasp & \\textbf{{{t1p['grasp_transfer_10to8']['heldout_pooled_auroc']:.4f}}} & {t1p['grasp_transfer_10to8']['heldout_pooled_metrics']['f1']:.4f} \\\\",
        f"\\texttt{{xr1\\_dit}} MLP-128 (white-box) & Universal Grasp & \\textbf{{{t1d['grasp_transfer_10to8']['heldout_pooled_auroc']:.4f}}} & {t1d['grasp_transfer_10to8']['heldout_pooled_metrics']['f1']:.4f} \\\\",
        f"\\texttt{{siglip\\_3cam}} MLP-128 & Universal Placement & {b_place['siglip_3cam']['heldout_universal_any_placement_auroc']:.4f} & --- \\\\",
        f"\\texttt{{proprio\\_actions}} MLP-128 & Universal Placement & {b_place['proprio_actions']['heldout_universal_any_placement_auroc']:.4f} & --- \\\\",
        f"\\texttt{{xr1\\_dit}} MLP-128 & Universal Placement & {b_place['xr1_dit']['heldout_universal_any_placement_auroc']:.4f} & --- \\\\",
        f"Base Zero-Shot Qwen3-VL-4B (0 training) & Universal / Macro Dest. & {v_diag['zeroshot_hand']['universal_any_placement_auroc']:.4f} / {v_diag['zeroshot_hand']['macro_raw_auroc']:.4f} & {v_diag['zeroshot_hand']['macro_raw_zs_f1']:.4f} \\\\",
        f"10-Train LoRA Qwen3-VL-4B (unseen tasks) & Universal / Macro Dest. & \\textbf{{{v_diag['lora10_hand']['universal_any_placement_auroc']:.4f} / {v_diag['lora10_hand']['macro_raw_auroc']:.4f}}} & \\textbf{{{v_diag['lora10_hand']['macro_raw_zs_f1']:.4f}}} \\\\",
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{Part B: Cross-VLA Zero-Shot Transfer (XR-1 Train-10 $\to$ RLDX-1, Zero RLDX Training)}} \\",
    ]
    if pg.get("rldx_zeroshot_all_gt"):
        a = pg["rldx_zeroshot_all_gt"]
        lines.append(f"\\textbf{{148-D Policy-Invariant Kinematics (All 4 GT)}} & Universal Grasp & \\textbf{{{a['auroc']:.4f}}} & \\textbf{{{a['f1']:.4f}}} \\\\")
    by_t = pg.get("by_task", {})
    for tname, tag in (
        ("PreSoakPan", "seen task"),
        ("LoadDishwasher", "seen task"),
        ("ScrubCuttingBoard", "unseen task + unseen policy"),
        ("StackBowlsCabinet", "unseen task + unseen policy"),
    ):
        if tname in by_t:
            bt = by_t[tname]
            lines.append(f"\\quad \\texttt{{{tname}}} ({tag}) & Universal Grasp & {bt['auroc']:.4f} & {bt['f1']:.4f} \\\\")
    if pg.get("rldx_zeroshot_unseen_tasks_gt"):
        u = pg["rldx_zeroshot_unseen_tasks_gt"]
        lines.append(f"\\quad \\textbf{{Double Zero-Shot Pooled (Unseen Tasks)}} & Universal Grasp & \\textbf{{{u['auroc']:.4f}}} & {u['f1']:.4f} \\\\")
    if pg.get("rldx_zeroshot_plus_wrist_gt"):
        w = pg["rldx_zeroshot_plus_wrist_gt"]
        lines.append(f"Ablation: 148-D + Wrist SigLIP (2,452-D) & Universal Grasp & {w['auroc']:.4f} & {w['f1']:.4f} \\\\")
    ub = pg.get("rldx_indomain_5fold_upper_bound", {})
    if "rldx_indomain_proprio_inv" in ub:
        lines.append(f"Upper Bound: RLDX In-Domain Black-Box (5-fold) & Universal Grasp & {ub['rldx_indomain_proprio_inv']['auroc']:.4f} & --- \\\\")
    if "rldx_indomain_msat" in ub:
        lines.append(f"Upper Bound: RLDX In-Domain White-Box MSAT & Universal Grasp & {ub['rldx_indomain_msat']['auroc']:.4f} & --- \\\\")
    if rvlm and rvlm.get("macro_zs_auroc") is not None and len(rvlm.get("predicates", [])) >= 5:
        lines.append(f"Auto LLM-Graph Qwen3-VL-4B (Base ZS) & Macro Dest. ({len(rvlm['predicates'])} preds) & {rvlm['macro_zs_auroc']:.4f} & --- \\\\")
        if rvlm.get("macro_lora_auroc") is not None:
            lines.append(f"Auto LLM-Graph Qwen3-VL-4B (XR-1 Train-10 LoRA) & Macro Dest. ({len(rvlm['predicates'])} preds) & \\textbf{{{rvlm['macro_lora_auroc']:.4f}}} & --- \\\\")

    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    return _write_table(tab_dir, "table2_perception_and_cross_vla.tex", "\n".join(lines))


def generate_table3_rldx1(data: dict[str, Any], tab_dir: Path) -> str:
    r05 = data["rldx_alpha05"]
    r10 = data["rldx_alpha10"]

    def _ours_c(r: dict, key: str, bold: bool = False) -> str:
        d = r["protocol_RA_rldx_5fold_aligned"][key]
        a = d["arms"]["full_physical"]
        p = d["paired"]["full_physical_minus_global_timer"]
        sig = float(p["ci95_frac"][0]) > 0
        ld = f"\\textbf{{{100*a['macro_lead_frac']:.2f}\\%}}" if (bold or sig) else f"{100*a['macro_lead_frac']:.2f}\\%"
        return (
            f"{ld} & {100*a['realized_fpr']:.1f}\\% / {100*a['failure_recall']:.0f}\\% & "
            f"{_fmt_signed_pp(p['mean_gain_frac'], sig)} & {_fmt_ci_pp(p['ci95_frac'], sig)}"
        )

    def _base_c(r: dict, section: str, key: str, mode: str = "aligned_with_G") -> str:
        src = r[section]["methods"] if section == "rldx_indomain_vla_baselines" else r[section]
        if key not in src:
            return "--- & --- & --- & ---"
        m = src[key]
        a = m[mode]
        p = m["aligned_with_G_minus_G" if mode == "aligned_with_G" else "standalone_minus_G"]
        sig = float(p["ci95_frac"][0]) > 0
        return (
            f"{100*a['macro_lead_frac']:.2f}\\% & {100*a['realized_fpr']:.1f}\\% / {100*a['failure_recall']:.0f}\\% & "
            f"{_fmt_signed_pp(p['mean_gain_frac'], sig)} & {_fmt_ci_pp(p['ci95_frac'], sig)}"
        )

    g05 = next(iter(r05["protocol_RA_rldx_5fold_aligned"].values()))["arms"]["global_timer"]
    g10 = next(iter(r10["protocol_RA_rldx_5fold_aligned"].values()))["arms"]["global_timer"]

    zg05 = r05["xr1_to_rldx_zeroshot_vla_baselines"]["safe_mlp_proprio_inv__running_max"]["global_timer"]
    zg10 = r10["xr1_to_rldx_zeroshot_vla_baselines"]["safe_mlp_proprio_inv__running_max"]["global_timer"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{\textbf{Warning lead on RLDX-1 (120 rollouts, six tasks, four unseen during XR-1 training).} Gains are percentage points of the task horizon relative to each group's paired timer $G$. The physical monitors transfer XR-1 weights and use five-fold RLDX-1 calibration. Bold gains indicate a positive lower 95\% confidence bound.}",
        r"\label{tab:rldx1_cross_vla}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{llcccc|cccc}",
        r"\toprule",
        r" & & \multicolumn{4}{c|}{\textbf{@ 5\% Nominal FPR}} & \multicolumn{4}{c}{\textbf{@ 10\% Nominal FPR}} \\",
        r"\textbf{Method on RLDX-1} & \textbf{RLDX data use} & \textbf{Lead} & \textbf{FPR / Rec} & \textbf{$\Delta$ vs.\ $G$} & \textbf{95\% CI} & \textbf{Lead} & \textbf{FPR / Rec} & \textbf{$\Delta$ vs.\ $G$} & \textbf{95\% CI} \\",
        r"\midrule",
        f"Timer $G$ (in-domain baselines) & Cal only & {_timer_cells(r05['rldx_indomain_vla_baselines']['global_timer'])} & {_timer_cells(r10['rldx_indomain_vla_baselines']['global_timer'])} \\\\",
        r"\midrule",
        f"Exact STAC-Single ($16>8$, max, $+G_{{\\text{{al}}}}$) & Cal only & {_base_c(r05, 'rldx_indomain_vla_baselines', 'stac_single_exact__running_max')} & {_base_c(r10, 'rldx_indomain_vla_baselines', 'stac_single_exact__running_max')} \\\\",
        f"Exact STAC-Single ($16>8$, mean, $+G_{{\\text{{al}}}}$) & Cal only & {_base_c(r05, 'rldx_indomain_vla_baselines', 'stac_single_exact__running_mean')} & {_base_c(r10, 'rldx_indomain_vla_baselines', 'stac_single_exact__running_mean')} \\\\",
        f"Exact STAC-Single ($16>8$, cumsum, $+G_{{\\text{{al}}}}$) & Cal only & {_base_c(r05, 'rldx_indomain_vla_baselines', 'stac_single_exact__cumulative_sum')} & {_base_c(r10, 'rldx_indomain_vla_baselines', 'stac_single_exact__cumulative_sum')} \\\\",
        f"In-Domain SafeMLP MSAT (white-box) & In-domain & {_base_c(r05, 'rldx_indomain_vla_baselines', 'safe_mlp_rldx_msat__running_max')} & {_base_c(r10, 'rldx_indomain_vla_baselines', 'safe_mlp_rldx_msat__running_max')} \\\\",
        f"In-Domain SafeLSTM MSAT (white-box) & In-domain & {_base_c(r05, 'rldx_indomain_vla_baselines', 'safe_lstm_rldx_msat__running_max')} & {_base_c(r10, 'rldx_indomain_vla_baselines', 'safe_lstm_rldx_msat__running_max')} \\\\",
        f"In-Domain k-NN MSAT (white-box) & In-domain & {_base_c(r05, 'rldx_indomain_vla_baselines', 'knn_cosine_rldx_msat_k5__running_max')} & {_base_c(r10, 'rldx_indomain_vla_baselines', 'knn_cosine_rldx_msat_k5__running_max')} \\\\",
        f"In-Domain SafeMLP Proprio (black-box) & In-domain & {_base_c(r05, 'rldx_indomain_vla_baselines', 'safe_mlp_proprio_inv__running_max')} & {_base_c(r10, 'rldx_indomain_vla_baselines', 'safe_mlp_proprio_inv__running_max')} \\\\",
    ]
    # Append unified Stage-1 SOTA + Direct VLM Judge rows on exact 120 RLDX-1 rollouts
    s14 = data.get("s14") or {}
    p0b_r = (s14.get("p0b_rldx1") or {}).get("by_alpha", {})
    p0a_r = (s14.get("p0a_rldx1") or {}).get("by_alpha", {})

    def _s14_c(by_a: dict, akey: str, key: str, mode: str = "standalone") -> str:
        blk = by_a.get(akey, {}).get("all_5fold", {})
        if key not in blk:
            return "--- & --- & --- & ---"
        m = blk[key]
        a = m[mode]
        p = m["standalone_minus_global" if mode == "standalone" else "aligned_minus_global"]
        sig = float(p["ci95_frac"][0]) > 0
        return (
            f"{100*a['macro_lead_frac']:.2f}\\% & {100*a['realized_fpr']:.1f}\\% / {100*a['failure_recall']:.0f}\\% & "
            f"{_fmt_signed_pp(p['mean_gain_frac'], sig)} & {_fmt_ci_pp(p['ci95_frac'], sig)}"
        )

    if p0b_r.get("alpha_0.10", {}).get("all_5fold"):
        for lbl, duse, key, mode in (
            ("In-Domain FIPER-RND (MSAT OOD)", "In-domain", "fiper_rnd_vla__running_max", "standalone"),
            ("In-Domain PCA-KMeans (MSAT OOD)", "In-domain", "pca_kmeans_vla__running_max", "standalone"),
            ("In-Domain ActProbe (Actions $16>8$)", "In-domain", "actprobe_actions__running_max", "standalone"),
            ("In-Domain Hide-and-Seek-Zero (ctrl)", "In-domain", "hide_and_seek_zero_ctrl__running_mean", "standalone"),
            ("In-Domain Hide-and-Seek Proprio (BB)", "In-domain", "hide_and_seek_proprio__running_mean", "standalone"),
            ("In-Domain Hide-and-Seek VLA (WB)", "In-domain", "hide_and_seek_vla__running_max", "standalone"),
        ):
            lines.append(f"{lbl} & {duse} & {_s14_c(p0b_r, 'alpha_0.05', key, mode)} & {_s14_c(p0b_r, 'alpha_0.10', key, mode)} \\\\")
    if p0a_r.get("alpha_0.10", {}).get("all_5fold"):
        lines.append(f"Direct VLM Judge (Qwen3-4B, raw) & Cal only & {_s14_c(p0a_r, 'alpha_0.05', 'direct_failure_judge__running_max', 'standalone')} & {_s14_c(p0a_r, 'alpha_0.10', 'direct_failure_judge__running_max', 'standalone')} \\\\")

    lines += [
        r"\midrule",
        f"Timer $G$ (transferred baselines) & None & {_timer_cells(zg05)} & {_timer_cells(zg10)} \\\\",
        f"ZS XR-1$\\to$RLDX SafeMLP Proprio & None & {_base_c(r05, 'xr1_to_rldx_zeroshot_vla_baselines', 'safe_mlp_proprio_inv__running_max')} & {_base_c(r10, 'xr1_to_rldx_zeroshot_vla_baselines', 'safe_mlp_proprio_inv__running_max')} \\\\",
        f"ZS XR-1$\\to$RLDX Mahalanobis Proprio & None & {_base_c(r05, 'xr1_to_rldx_zeroshot_vla_baselines', 'mahalanobis_proprio_inv__running_max')} & {_base_c(r10, 'xr1_to_rldx_zeroshot_vla_baselines', 'mahalanobis_proprio_inv__running_max')} \\\\",
        r"\midrule",
        f"Timer $G$ (physical monitors) & Cal only & {_timer_cells(g05)} & {_timer_cells(g10)} \\\\",
        f"\\textbf{{Ours ZS: Grasp Stage Only (no VLM)}} & Cal only & {_ours_c(r05, 'xr1_blackbox__grasp_stage_only_no_vlm')} & {_ours_c(r10, 'xr1_blackbox__grasp_stage_only_no_vlm', True)} \\\\",
        f"\\textbf{{Ours ZS: Auto LLM-Graph (Base VLM)}} & Cal only & {_ours_c(r05, 'xr1_blackbox__llm_zs__grasp_stage')} & {_ours_c(r10, 'xr1_blackbox__llm_zs__grasp_stage', True)} \\\\",
        f"\\textbf{{Ours ZS: Auto LLM-Graph (XR-1 LoRA)}} & Cal only & {_ours_c(r05, 'xr1_blackbox__llm_lora10__grasp_stage', True)} & {_ours_c(r10, 'xr1_blackbox__llm_lora10__grasp_stage', True)} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    return _write_table(tab_dir, "table3_rldx1_cross_vla_end2end.tex", "\n".join(lines))


def generate_table4_test2(data: dict[str, Any], tab_dir: Path) -> str:
    t2 = data["test2_all18"]
    pr = t2["matched_pairs_summary"]["pre_restore"]
    rg = t2["matched_pairs_summary"]["pre_regrasp"]
    n = int(pr["n_valid_pairs"])

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\caption{{\textbf{{Equal-duration mistake windows in the {t2['num_tasks']}-task XR-1 benchmark.}} The pre-restore analysis contains {n} matched pairs. Signal rows give mean values for self-corrected successes (SC) and persistent failures (PF), followed by the number of pairs with a higher SC value and the sign-test $p$. Classifier rows give held-out pair wins and leave-one-task-out (LOTO) AUROC.}}",
        r"\label{tab:test2_matched_pairs}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{lcc|cc}",
        r"\toprule",
        r" & \multicolumn{2}{c|}{\textbf{Pre-Restore Window}} & \multicolumn{2}{c}{\textbf{Pre-Regrasp Window}} \\",
        r"\textbf{Signal / Classifier} & \textbf{SC vs.\ PF (Wins, $p$)} & \textbf{LOTO AUC} & \textbf{SC vs.\ PF (Wins, $p$)} & \textbf{LOTO AUC} \\",
        r"\midrule",
    ]
    for fn, lbl in (
        ("vlm_logit_delta", "\\textbf{VLM Logit $\\Delta$ (window, ZS)}"),
        ("vlm_logit_delta_onset", "\\textbf{VLM Logit $\\Delta$ (onset, ZS)}"),
        ("vlm_logit_last", "VLM Final Logit (ZS)"),
        ("prop_state_drift_conf", "Proprio State Drift (BB)"),
        ("dit_cos_conf", "DiT Cosine Continuity (WB)"),
    ):
        u1 = pr["univariate_wins"].get(fn)
        u2 = rg["univariate_wins"].get(fn)
        c1 = f"${u1['mean_sc']:+.2f}$ vs.\\ ${u1['mean_pf']:+.2f}$ ({u1['self_corr_higher']}/{u1['n_pairs']}, $p={u1['sign_test_p']:.4f}$)" if u1 else "---"
        c2 = f"${u2['mean_sc']:+.2f}$ vs.\\ ${u2['mean_pf']:+.2f}$ ({u2['self_corr_higher']}/{u2['n_pairs']}, $p={u2['sign_test_p']:.4f}$)" if u2 else "---"
        lines.append(f"{lbl} & {c1} & --- & {c2} & --- \\\\")
    lines.append(r"\midrule")
    for gn, lbl in (
        ("visual_vlm_dynamics", "\\textbf{VLM Dynamics Classifier}"),
        ("fused_continuation", "Fused Continuation Classifier"),
        ("same_input_clock", "Same-Input Clock Control"),
    ):
        p1 = pr["paired_classifiers"].get(gn)
        p2 = rg["paired_classifiers"].get(gn)
        c1 = f"{p1['loto_pair_wins']}/{p1['n_pairs']} ($p={p1['loto_sign_p']:.4f}$)" if p1 else "---"
        a1 = f"\\textbf{{{p1['loto_auroc']:.4f}}}" if (p1 and gn == "visual_vlm_dynamics") else (f"{p1['loto_auroc']:.4f}" if p1 else "---")
        c2 = f"{p2['loto_pair_wins']}/{p2['n_pairs']} ($p={p2['loto_sign_p']:.4f}$)" if p2 else "---"
        a2 = f"{p2['loto_auroc']:.4f}" if p2 else "---"
        lines.append(f"{lbl} & {c1} & {a1} & {c2} & {a2} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    return _write_table(tab_dir, "table4_test2_matched_pairs.tex", "\n".join(lines))


def generate_table5_closed_loop_step3a(data: dict[str, Any], tab_dir: Path) -> str:
    cl = data["closed_loop"]
    xr0 = cl["xr1_all18"]["reset_0steps"]
    xr60 = cl["xr1_all18"].get("reset_60steps")
    rldx0 = (cl.get("rldx1_6tasks") or {}).get("reset_0steps")

    def _row(blk: dict, ak: str, ckey: str, lbl: str, bold: bool = False) -> str:
        ab = blk["by_alpha"][ak]
        m = ab["controllers"][ckey]
        pn = ab["paired_vs_no_monitor"][ckey]
        pg = ab["paired_vs_global_timer"].get(ckey)
        vs_n = f"{_fmt_signed_pct(pn['macro_throughput_rel_gain'], bold)} {_fmt_ci_pct(pn['macro_throughput_rel_ci95'], bold)}"
        if pg is None:
            vs_g = "baseline $G$"
        else:
            sig_g = float(pg["macro_throughput_rel_ci95"][0]) > 0
            vs_g = f"{_fmt_signed_pct(pg['macro_throughput_rel_gain'], sig_g)} {_fmt_ci_pct(pg['macro_throughput_rel_ci95'], sig_g)}"
        tp_s = f"\\textbf{{{m['macro_throughput_per_hour']:.2f}}}" if bold else f"{m['macro_throughput_per_hour']:.2f}"
        sr_s = f"\\textbf{{{100*m['macro_budget_sr']['2.0H']:.1f}\\%}}" if bold else f"{100*m['macro_budget_sr']['2.0H']:.1f}\\%"
        a_num = ak.replace("alpha_", "")
        return f"{lbl} & ${a_num}$ & {100*m['realized_fpr']:.1f}\\% & {tp_s} & {vs_n} & {sr_s} & {vs_g} \\\\"

    nm = xr0["no_monitor"]
    cl_sota = data.get("closed_loop_sota") or {}
    sota_xr0 = cl_sota.get("xr1_all18", {}).get("reset_0steps")
    sota_rldx0 = cl_sota.get("rldx1_6tasks", {}).get("reset_0steps")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{\textbf{Estimated throughput and finite-budget success on XR-1 and RLDX-1.} Throughput is measured in successes per hour under the renewal model. Success rate (SR) uses a budget of two task horizons. Relative throughput gains are averaged over paired tasks and are shown with 95\% intervals. $R$ denotes reset overhead in steps.}",
        r"\label{tab:closed_loop_step3a}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Controller} & $\alpha$ & \textbf{FPR} & \textbf{Succ / hr} & \textbf{$\Delta$ vs.\ Unmon.\ (95\% CI)} & \textbf{2.0H SR} & \textbf{$\Delta$ vs.\ $G$ (95\% CI)} \\",
        r"\midrule",
        f"Unmonitored XR-1 Policy ($R=0$) & --- & 0.0\\% & {nm['macro_throughput_per_hour']:.2f} & baseline ({nm['pooled_steps_per_success']:.0f} st/S) & {100*nm['macro_budget_sr']['2.0H']:.1f}\\% & --- \\\\",
        r"\midrule",
        _row(xr0, "alpha_0.05", "global_timer", "Global Timer ($G$)"),
        _row(xr0, "alpha_0.05", "safe_mlp_proprio__raw", "SafeMLP Proprio (BB)"),
        _row(xr0, "alpha_0.05", "safe_mlp_dit__raw", "SafeMLP DiT (WB)"),
        _row(xr0, "alpha_0.05", "ours_blackbox_gv__ungated", "\\textbf{Ours Black-Box (Test-1)}", bold=True),
        r"\midrule",
        _row(xr0, "alpha_0.10", "global_timer", "Global Timer ($G$)"),
        _row(xr0, "alpha_0.10", "safe_mlp_dit__raw", "SafeMLP DiT (raw, WB)"),
    ]
    if sota_xr0 and "alpha_0.10" in sota_xr0.get("by_alpha", {}):
        for ck, lbl in (
            ("fiper_rnd_vla__raw", "FIPER-RND (VLA OOD, raw)"),
            ("pca_kmeans_vla__aligned", "PCA-KMeans (VLA OOD, $+G_{\\text{al}}$)"),
            ("actprobe_actions__aligned", "ActProbe (Actions, $+G_{\\text{al}}$)"),
            ("direct_vlm_judge_ens__raw", "Direct VLM Judge (Qwen3-4B, raw)"),
            ("hide_and_seek_vla__raw", "Hide-and-Seek VLA (raw, WB)"),
        ):
            if ck in sota_xr0["by_alpha"]["alpha_0.10"]["controllers"]:
                lines.append(_row(sota_xr0, "alpha_0.10", ck, lbl))
    lines += [
        _row(xr0, "alpha_0.10", "ours_blackbox_gv__ungated", "Ours Black-Box (ungated)"),
        _row(xr0, "alpha_0.10", "ours_blackbox_gv__vlm_gate_d0.5", "\\textbf{Ours Black-Box + Test-2 VLM Gate ($d=0.5$)}", bold=True),
    ]
    if xr60 and "alpha_0.10" in xr60["by_alpha"]:
        lines.append(_row(xr60, "alpha_0.10", "ours_blackbox_gv__vlm_gate_d0.5", "\\textbf{Ours Black-Box + Gate ($R=60$ = 3.0s reset)}", bold=True))
    if "oracle_full__vlm_gate_d1.0" in xr0["by_alpha"]["alpha_0.10"]["controllers"]:
        lines.append(_row(xr0, "alpha_0.10", "oracle_full__vlm_gate_d1.0", "Simulator Oracle + Gate (ceiling)"))
    if "alpha_0.20" in xr0["by_alpha"]:
        lines.append(r"\midrule")
        lines.append(_row(xr0, "alpha_0.20", "global_timer", "Global Timer ($G$)"))
        lines.append(_row(xr0, "alpha_0.20", "ours_blackbox_gv__ungated", "Ours Black-Box (ungated)"))
        lines.append(_row(xr0, "alpha_0.20", "ours_blackbox_gv__vlm_gate_d0.5", "\\textbf{Ours Black-Box + Test-2 VLM Gate ($d=0.5$)}", bold=True))
    if rldx0 and "alpha_0.10" in rldx0["by_alpha"]:
        nm_r = rldx0["no_monitor"]
        lines.append(r"\midrule")
        lines.append(f"Unmonitored RLDX-1 Policy (6 tasks, $R=0$) & --- & 0.0\\% & {nm_r['macro_throughput_per_hour']:.2f} & baseline ({nm_r['pooled_steps_per_success']:.0f} st/S) & {100*nm_r['macro_budget_sr']['2.0H']:.1f}\\% & --- \\\\")
        lines.append(_row(rldx0, "alpha_0.10", "global_timer", "RLDX-1 Global Timer ($G$)"))
        if sota_rldx0 and "alpha_0.10" in sota_rldx0.get("by_alpha", {}):
            for ck, lbl in (
                ("fiper_rnd_vla__raw", "RLDX-1 FIPER-RND (MSAT OOD)"),
                ("actprobe_actions__raw", "RLDX-1 ActProbe (Actions $16>8$)"),
                ("direct_vlm_judge_ens__raw", "RLDX-1 Direct VLM Judge (4B)"),
                ("hide_and_seek_vla__raw", "RLDX-1 Hide-and-Seek VLA (WB)"),
            ):
                if ck in sota_rldx0["by_alpha"]["alpha_0.10"]["controllers"]:
                    lines.append(_row(sota_rldx0, "alpha_0.10", ck, lbl))
        if "stac_single_exact_mean__raw" in rldx0["by_alpha"]["alpha_0.10"]["controllers"]:
            lines.append(_row(rldx0, "alpha_0.10", "stac_single_exact_mean__raw", "RLDX-1 Exact STAC-Single (mean)"))
        rk = "ours_xr1_zeroshot_llm_lora10__ungated"
        if rk not in rldx0["by_alpha"]["alpha_0.10"]["controllers"]:
            rk = "ours_xr1_zeroshot_llm_lora10__vlm_gate_d0.5"
        lines.append(_row(rldx0, "alpha_0.10", rk, "\\textbf{RLDX-1 Ours Zero-Shot (XR-1$\\to$RLDX)}", bold=True))

    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    return _write_table(tab_dir, "table5_closed_loop_budget_step3a.tex", "\n".join(lines))


def generate_table6_live_step3b(data: dict[str, Any], tab_dir: Path) -> str:
    live = data["live_summary"]
    arms = live["arms"]
    lat = live["realtime_latency"]
    sessions = data.get("live_sessions", [])

    n_unmon_succ = sum(r["arms"]["unmonitored"]["session_succeeded"] for r in sessions)
    fa_counts = {arm: sum(_false_abort(r, arm) for r in sessions) for arm in arms}

    def _arm_row(ak: str, lbl: str, bold: bool = False) -> str:
        a = arms[ak]
        ws = float(a["total_wall_sec"]) / max(1, int(a["session_successes"]))
        fa_str = f"{fa_counts[ak]}/{n_unmon_succ}" if sessions else "---"
        sr = f"{100*a['pooled_session_sr']:.1f}\\% ({a['session_successes']}/{a['sessions']})"
        tp = f"{a['macro_throughput_per_hour']:.2f} / {a['pooled_throughput_per_hour']:.2f}"
        st = f"{a['pooled_steps_per_success']:,.1f}"
        wc = f"{ws:.1f}\\,s/S"
        if bold:
            sr, tp, st, fa_str, wc = (f"\\textbf{{{x}}}" for x in (sr, tp, st, fa_str, wc))
        return f"{lbl} & {sr} & {tp} & {st} & {fa_str} & {wc} \\\\"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\caption{{\textbf{{Live closed-loop XR-1 execution and H100 latency.}} Each of the {live['num_sessions_total']} paired sessions used the same starting conditions across three arms on {len(live['tasks'])} unseen tasks. The execution budget was two task horizons. Throughput uses environment steps at 20\,Hz. Wall time per success includes synchronous inference. The VLM cycle share averages one query over two 800\,ms chunks.}}",
        r"\label{tab:live_step3b}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Live arm ($B=2.0H$)} & \textbf{Session SR} & \textbf{Macro / Pooled (S/hr)} & \textbf{Steps / Succ} & \textbf{False Aborts} & \textbf{Sync Wall-Clock} \\",
        r"\midrule",
        _arm_row("unmonitored", "Unmonitored Frozen XR-1"),
        _arm_row("global_timer", "Global Timer ($G$, Train-10 $\\alpha=0.05$)"),
        _arm_row("ours_blackbox_gated", "\\textbf{Ours Live (148-D MLP + Auto LLM-Graph VLM + Gate)}", bold=True),
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Live Real-Time Inference Latency on H100 (16-step / 800\,ms robot chunk, \textnormal{\texttt{vlm\_stride=2}})}} \\",
        r"\textbf{Live Component} & \textbf{Calls ($n$)} & \textbf{Mean (ms)} & \textbf{p50 (ms)} & \textbf{p95 (ms)} & \textbf{Cycle Share} \\",
        r"\midrule",
    ]
    for ck, clbl, share in (
        ("xr1_infer", "Frozen XR-1 Policy Inference", f"{100*lat['xr1_infer']['mean_ms']/800.0:.1f}\\%"),
        ("grasp_mlp", "\\textbf{148-D Black-Box Grasp MLP (pure NumPy)}", f"{100*lat['grasp_mlp']['mean_ms']/800.0:.3f}\\%"),
        ("monitor_logic", "\\textbf{Streaming Conformal + Gate Logic}", f"{100*lat['monitor_logic']['mean_ms']/800.0:.4f}\\%"),
        ("vlm_query", "\\textbf{Live Qwen3-VL-4B-Instruct (\\texttt{bfloat16}, /2 amortized)}", f"{100*0.5*lat['vlm_query']['mean_ms']/800.0:.1f}\\%"),
    ):
        s = lat[ck]
        fmt = ".3f" if s["mean_ms"] < 1.0 else ".1f"
        lines.append(
            f"{clbl} & {s['n']:,} & {s['mean_ms']:{fmt}} & {s['p50_ms']:{fmt}} & {s['p95_ms']:{fmt}} & {share} \\\\"
        )
    if "amortized_monitor_ms_per_800ms_chunk" in lat:
        lines.append(
            f"\\textbf{{Total Amortized Monitor Overhead}} & --- & \\textbf{{{lat['amortized_monitor_ms_per_800ms_chunk']:.2f}}} & --- & --- & \\textbf{{{lat['realtime_budget_fraction_pct']:.2f}\\%}} \\\\"
        )

    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    return _write_table(tab_dir, "table6_live_closed_loop_and_latency_step3b.tex", "\n".join(lines))


# =============================================================================
# MASTER RUNNER
# =============================================================================
def _write_preview(
    out_dir: Path,
    figures: dict[str, list[str]],
    tables: dict[str, str],
    extra_titles: list[tuple[int, str]] | None = None,
) -> Path:
    """Make each archived figure and its corresponding table readable on one page."""
    entries: list[tuple[int, str]] = [
        (1, "XR-1 warning lead"),
        (2, "Grasp and placement perception"),
        (3, "Warning lead after transfer to RLDX-1"),
        (4, "Self-correction and the recovery gate"),
        (5, "Finite execution budgets and reset costs"),
        (6, "Live execution and inference latency"),
    ]
    if extra_titles:
        entries.extend(extra_titles)
    pages = []
    # Prepend optional conceptual/eye-catch/method figures if generated in out_dir/figures/
    concept_specs = [
        ("fig0a_eyecatch_motionstream", "Hero Figure 1 (Version A: MotionStream Layout + SCALE Property Strip)"),
        ("fig0b_eyecatch_hideandseek", "Hero Figure 1 (Version B: Hide-and-Seek Filmstrip Adaptation)"),
        ("fig0c_eyecatch_original", "Hero Figure 1 (Version C: Original 3-Column Editorial + Live Signal Dashboard)"),
        ("fig_motivation_terminal_label_flaw", "Problem Motivation: Why Episode-Level y=0 Labeling Fails in Long-Horizon Tasks"),
        ("fig_method_overview", "Method Overview: Four-Stage Black-Box Physical-Progress Monitoring Loop"),
        ("fig_method_detailed", "Method Detailed: Mathematical Pipeline and Soft-First Recovery FSM"),
    ]
    for stem, ctitle in concept_specs:
        pdf_p = out_dir / "figures" / f"{stem}.pdf"
        if pdf_p.exists():
            pages.append("\n".join([
                rf"{{\Large\sffamily\bfseries {ctitle}\par}}",
                r"\bigskip",
                rf"\noindent\makebox[\linewidth]{{\includegraphics[width=\linewidth,height=.82\textheight,keepaspectratio]{{{pdf_p.relative_to(out_dir).as_posix()}}}}}",
            ]))

    for number, title in entries:
        figure = next(Path(files[0]) for key, files in figures.items() if key.startswith(f"fig{number}_"))
        table = Path(tables[f"table{number}"])
        pages.append("\n".join([
            rf"{{\Large\sffamily\bfseries Figure {number}.\enspace {title}\par}}",
            r"\medskip",
            rf"\noindent\makebox[\linewidth]{{\includegraphics[width=\linewidth,height=.43\textheight,keepaspectratio]{{{figure.relative_to(out_dir).as_posix()}}}}}",
            r"\par\bigskip",
            rf"\input{{{table.relative_to(out_dir).as_posix()}}}",
        ]))
    preamble = r"""\documentclass[10pt]{article}
\usepackage[paperwidth=12in,paperheight=10in,margin=.5in]{geometry}
\usepackage{amsmath,booktabs,graphicx}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\belowcaptionskip}{6pt}
% Place the manuscript floats directly below the matching plots in this preview.
\makeatletter
\renewenvironment{table}[1][]{\par\def\@captype{table}}{\par}
\renewenvironment{table*}[1][]{\par\def\@captype{table}}{\par}
\makeatother
\begin{document}
"""
    path = out_dir / "figures_and_tables.tex"
    path.write_text(preamble + "\n\\clearpage\n".join(pages) + "\n\\end{document}\n")
    return path


def generate_all(data_dir: Path, out_dir: Path) -> dict[str, Any]:
    _configure_style()
    data: dict[str, Any] = {
        "oracle_all18": _load_json(data_dir / "oracle_all18_summary.json"),
        "test1_proprio": _load_json(data_dir / "test1_proprio_summary.json"),
        "test1_dit": _load_json(data_dir / "test1_dit_summary.json"),
        "test2_all18": _load_json(data_dir / "test2_all18_summary.json"),
        "vla_baselines": _load_json(data_dir / "vla_baselines_benchmark18.json"),
        "closed_loop": _load_json(data_dir / "closed_loop_recovery_budget.json"),
        "rldx_alpha05": _load_json(data_dir / "cross_vla_rldx1_alpha05.json"),
        "rldx_alpha10": _load_json(data_dir / "cross_vla_rldx1_alpha10.json"),
        "live_summary": _load_json(data_dir / "live_closed_loop_summary.json"),
        "rldx_vlm_auroc": _load_opt_json(data_dir / "rldx_vlm_predicate_auroc.json"),
        "completion_quantiles": _load_opt_json(data_dir / "completion_quantiles.json"),
    }
    data["s14"] = load_stage1to4_data(data_dir)
    cl_sota_matches = sorted((data_dir / "stages1to4").glob("**/closed_loop_sota_baselines.json")) if (data_dir / "stages1to4").is_dir() else []
    data["closed_loop_sota"] = (
        json.loads(cl_sota_matches[-1].read_text())
        if cl_sota_matches
        else _load_opt_json(data_dir / "closed_loop_sota_baselines.json")
    )
    sess_dir = data_dir / "live_sessions"
    data["live_sessions"] = (
        [json.loads(p.read_text()) for p in sorted(sess_dir.glob("*.json"))]
        if sess_dir.is_dir()
        else []
    )

    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"

    figures = {
        "fig1_xr1_lead_baselines": build_fig1_xr1_lead_baselines(data, fig_dir),
        "fig2_perception_and_cross_vla_grasp": build_fig2_perception_and_cross_vla_grasp(data, fig_dir),
        "fig3_rldx1_cross_vla_and_stac": build_fig3_rldx1_cross_vla_and_stac(data, fig_dir),
        "fig4_test2_self_correction_and_gate": build_fig4_test2_self_correction_and_gate(data, fig_dir),
        "fig5_closed_loop_budget_and_reset": build_fig5_closed_loop_budget_and_reset(data, fig_dir),
        "fig6_live_online_closed_loop_and_latency": build_fig6_live_online_closed_loop_and_latency(data, fig_dir),
    }

    tables = {
        "table1": generate_table1_xr1(data, tab_dir),
        "table2": generate_table2_perception(data, tab_dir),
        "table3": generate_table3_rldx1(data, tab_dir),
        "table4": generate_table4_test2(data, tab_dir),
        "table5": generate_table5_closed_loop_step3a(data, tab_dir),
        "table6": generate_table6_live_step3b(data, tab_dir),
    }

    s14_figs, s14_tabs, s14_meta = generate_stage1to4_assets(data, data_dir, fig_dir, tab_dir)
    figures.update(s14_figs)
    tables.update(s14_tabs)

    # Master convenience TeX include file
    master_tex = [
        f"% Auto-generated master include for all {len(tables)} camera-ready tables (requires amsmath, booktabs & graphicx).",
        *[f"\\input{{tables/{Path(p).name}}}" for p in tables.values()],
    ]
    master_path = _write_table(tab_dir, "all_tables_include.tex", "\n".join(master_tex))
    preview = _write_preview(out_dir, figures, tables, extra_titles=s14_meta)

    manifest = {
        "schema_version": 1,
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "num_live_sessions_loaded": len(data["live_sessions"]),
        "figures": figures,
        "tables": tables,
        "master_tex": master_path,
        "preview_tex": str(preview),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Generated {len(figures)} multi-panel vector figures (PDF/SVG/PNG) -> {fig_dir}")
    print(f"Generated {len(tables)} booktabs LaTeX tables -> {tab_dir}")
    return manifest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    report_dir = Path(__file__).resolve().parents[2] / "reports" / "paper_physical_monitor"
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=report_dir / "data",
        help="Directory containing unpacked paper_eval_jsons_bundle JSONs.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=report_dir,
        help="Output directory for figures/ and tables/.",
    )
    args = parser.parse_args(argv)
    generate_all(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
