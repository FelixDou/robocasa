"""Generate publication-ready conceptual, eye-catch, motivation, and method figures.

Builds five high-resolution vector figures (PDF/SVG + 300-DPI PNG) grounded in real
RoboCasa camera stills and verified evaluation JSONs:
  1. ``fig0a_eyecatch_motionstream``: Hero Figure 1 (MotionStream ICLR'26 Oral layout
     + SCALE property bar): Prior vs. Ours paradigm contrast + 3 headline capability panels.
  2. ``fig0b_eyecatch_hideandseek``: Hero Figure 1 (Hide-and-Seek NeurIPS'26 filmstrip
     layout, original adaptation): real BreadSelection rollout contrast showing terminal
     y=0 contamination vs. observable physical-progress decomposition & in-place recovery.
  3. ``fig_motivation_terminal_label_flaw``: Empirical proof that episode-level y=0
     labeling corrupts long-horizon manipulation (98/167 = 58.7% failed rollouts complete
     1-5 verified subtasks; 4,617/30,082 decisions poisoned; KettleBoiling seed 2900413
     timeline; Hide-and-Seek-Zero step-counting artifact).
  4. ``fig_method_overview``: High-level 4-stage system overview of the black-box
     physical-progress monitor and soft-first recovery loop.
  5. ``fig_method_detailed``: Exact mathematical and algorithmic blueprint (148-D causal
     kinematics, frozen VLM ternary logit margin, 4 aligned conformal clocks, split-
     conformal quantile bound, Test-2 visual recovery gate, and ZOH-guarded in-place FSM).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# Consistent publication palette (matches generate_paper_figures_tables.py)
INK = "#1A202C"
MUTED = "#4A5568"
FAINT = "#CBD5E0"
LIGHT_BG = "#F8FAFC"
WHITE = "#FFFFFF"

C_OURS = "#005AB5"        # Royal blue (primary black-box monitor)
C_OURS_BG = "#EBF4FF"
C_TEAL = "#0B7A75"        # Deep teal (in-place recovery / Qwen3-8B / verified progress)
C_TEAL_BG = "#E6FFFA"
C_ORACLE = "#1B7837"      # Forest green (success / verified check)
C_ORACLE_BG = "#F0FFF4"
C_WHITEBOX = "#D55E00"    # Vermilion (white-box baselines)
C_WARN_BG = "#FFF5F0"
C_FAIL = "#C0392B"        # Crimson (failure / terminal y=0 / alarm)
C_FAIL_BG = "#FFF0F0"
C_AMBER = "#D97706"       # Warm amber (fault onset / 0-VLM)
C_AMBER_BG = "#FFFBEB"
C_PURPLE = "#6B46C1"      # Conformal / Qwen2.5
C_PURPLE_BG = "#FAF5FF"
C_GRAY = "#718096"
C_GRAY_BG = "#EDF2F7"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 8.8,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for ext in ("pdf", "svg", "png"):
        out = out_dir / f"{stem}.{ext}"
        kw: dict[str, Any] = {"bbox_inches": "tight", "pad_inches": 0.08, "facecolor": WHITE}
        if ext == "png":
            kw["dpi"] = 300
        fig.savefig(out, **kw)
        paths.append(str(out))
    plt.close(fig)
    return paths


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = LIGHT_BG,
    ec: str = FAINT,
    lw: float = 1.0,
    ls: str = "-",
    pad: float = 0.012,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={pad * 1.6}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = INK,
    lw: float = 1.4,
    ls: str = "-",
    rad: float = 0.0,
    ms: float = 11.0,
    zorder: int = 5,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=lw,
            linestyle=ls,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def _load_crop(path: Path, box: tuple[int, int, int, int] | None = None) -> np.ndarray | None:
    if not path.is_file():
        return None
    with Image.open(path) as im:
        im = im.convert("RGB")
        if box is not None:
            im = im.crop(box)
        return np.asarray(im)


def _place_img(
    ax: plt.Axes,
    img: np.ndarray | None,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    ec: str = "#CBD5E0",
    lw: float = 1.2,
    zorder: int = 4,
    fallback_text: str = "",
) -> None:
    if img is not None:
        ax.imshow(img, extent=(x, x + w, y, y + h), aspect="auto", interpolation="lanczos", zorder=zorder)
    else:
        ax.add_patch(Rectangle((x, y), w, h, facecolor="#E2E8F0", edgecolor=ec, lw=lw, zorder=zorder))
        if fallback_text:
            ax.text(x + w / 2, y + h / 2, fallback_text, ha="center", va="center", fontsize=7.0, color=MUTED, zorder=zorder + 1)
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=ec, lw=lw, zorder=zorder + 2))


def _load_metrics(data_dir: Path) -> dict[str, Any]:
    """Load real verified metrics from local JSON summaries with clean fallbacks."""
    out: dict[str, Any] = {}
    def _rd(p: Path) -> dict | None:
        return json.loads(p.read_text()) if p.is_file() else None

    out["t1p"] = _rd(data_dir / "test1_proprio_summary.json")
    s14 = data_dir / "stages1to4"
    for key, pat in (
        ("p0a_x", "**/vlm_direct_judge_eval_xr1.json"),
        ("p0b_x", "**/sota_vla_baselines_xr1.json"),
        ("p2a", "**/p2a_cross_policy_calibration.json"),
        ("p1", "**/xr1_p1_powered_live_*/live_closed_loop_summary.json"),
        ("p2b", "**/p2b_vlm_scaling_summary.json"),
    ):
        matches = sorted(s14.glob(pat)) if s14.is_dir() else []
        out[key] = json.loads(matches[-1].read_text()) if matches else None
    return out


# =============================================================================
# FIGURE 1 (VERSION A): MotionStream Layout (ICLR'26 Oral) + SCALE Property Bar
# =============================================================================
def build_fig0a_eyecatch_motionstream(data_dir: Path, out_dir: Path) -> list[str]:
    m = _load_metrics(data_dir)
    stills_dir = data_dir / "method_stills"
    manus_dir = data_dir.parent / "manuscript_figures" / "source"

    fig = plt.figure(figsize=(13.8, 5.75), facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(0, 13.8), ylim=(0, 5.75))
    ax.set_axis_off()

    # Main Title Banner
    ax.text(
        0.18, 5.52,
        "Monitoring Observable Physical Progress for Long-Horizon VLA Manipulation",
        fontsize=12.6, fontweight="bold", color=INK, ha="left", va="center",
    )
    ax.text(
        13.62, 5.52,
        "Black-Box · Zero Failure Labels · Cross-VLA · Real-Time",
        fontsize=8.3, fontweight="bold", color=C_TEAL, ha="right", va="center",
    )
    ax.plot([0.18, 13.62], [5.31, 5.31], color=INK, lw=1.0)

    # Vertical dashed divider separating Left (Prior vs Ours) and Right (3 Capability Panels)
    ax.plot([6.52, 6.52], [0.68, 5.18], color="#94A3B8", lw=1.2, ls="--", zorder=2)

    # -------------------------------------------------------------------------
    # LEFT TOP: PRIOR PARADIGM (White-Box / Terminal-0 Monitors)
    # -------------------------------------------------------------------------
    _rbox(ax, 0.22, 3.22, 6.08, 1.94, fc="#FFF8F6", ec="#E2B4A6", lw=1.1, pad=0.04)
    ax.text(0.36, 4.98, "PRIOR PARADIGM: Internal-Latent & Terminal-Label Monitors", fontsize=8.8, fontweight="bold", color=C_FAIL, va="center")

    # Boxes inside Prior
    _rbox(ax, 0.36, 4.02, 1.72, 0.72, fc=WHITE, ec="#D99B8A", lw=0.9, pad=0.03)
    ax.text(1.22, 4.50, "White-Box VLA", fontsize=7.8, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(1.22, 4.21, "Private DiT / MSAT\nlatents + action head", fontsize=6.7, color=MUTED, ha="center", va="center")

    _rbox(ax, 0.36, 3.32, 1.72, 0.56, fc="#FEE2E2", ec=C_FAIL, lw=0.9, pad=0.03)
    ax.text(1.22, 3.69, "Terminal Label y = 0", fontsize=7.5, fontweight="bold", color=C_FAIL, ha="center", va="center")
    ax.text(1.22, 3.45, "Broadcast to all steps", fontsize=6.6, color="#7F1D1D", ha="center", va="center")

    _arrow(ax, 2.14, 4.38, 2.50, 4.10, color=C_FAIL, lw=1.3)
    _arrow(ax, 2.14, 3.60, 2.50, 3.88, color=C_FAIL, lw=1.3)

    _rbox(ax, 2.54, 3.55, 1.32, 0.88, fc="#FDE8E8", ec=C_FAIL, lw=1.1, pad=0.03)
    ax.text(3.20, 4.16, "Supervised /\nOOD Detector", fontsize=7.6, fontweight="bold", color=C_FAIL, ha="center", va="center")
    ax.text(3.20, 3.74, "SAFE, FIPER,\nHide&Seek", fontsize=6.5, color="#7F1D1D", ha="center", va="center")

    _arrow(ax, 3.92, 4.00, 4.22, 4.00, color=C_FAIL, lw=1.3)

    # 3 crisp failure bullets on right side of Prior panel
    fail_items = [
        ("✗ Mislabels 58.7% failed eps", "Completed early subtasks → y=0"),
        ("✗ Policy & failure lock-in", "Needs 60–134 fails/policy; breaks on shift"),
        ("✗ Blind hard resets", "Discards finished work; late timeouts"),
    ]
    for idx, (h_txt, sub_txt) in enumerate(fail_items):
        yy = 4.62 - idx * 0.55
        ax.text(4.28, yy, h_txt, fontsize=7.3, fontweight="bold", color=C_FAIL, va="center")
        ax.text(4.36, yy - 0.21, sub_txt, fontsize=6.4, color="#6B342E", va="center")

    # Horizontal dashed contrast divider on left side
    ax.plot([0.22, 6.32], [3.03, 3.03], color="#94A3B8", lw=1.1, ls="--", zorder=2)

    # -------------------------------------------------------------------------
    # LEFT BOTTOM: OURS (Black-Box Observable Physical-Progress Monitor)
    # -------------------------------------------------------------------------
    _rbox(ax, 0.22, 0.76, 6.08, 2.12, fc="#F0F7FF", ec=C_OURS, lw=1.3, pad=0.04)
    ax.text(0.36, 2.71, "OURS: Streaming Black-Box Physical-Progress Monitor", fontsize=8.9, fontweight="bold", color=C_OURS, va="center")
    ax.text(6.18, 2.71, "2.1–3.3% of 800 ms cycle", fontsize=7.3, fontweight="bold", color=C_TEAL, ha="right", va="center")

    # Real 3-camera mini thumbnail (BreadSelection)
    img_3cam = _load_crop(stills_dir / "bread_selection_f528.png")
    _place_img(ax, img_3cam, 0.36, 1.88, 1.68, 0.58, ec=C_OURS, lw=1.0, fallback_text="3-Camera Views")
    ax.text(1.20, 1.76, "3-Camera RGB + Instruction", fontsize=6.5, fontweight="bold", color=INK, ha="center", va="center")

    _rbox(ax, 0.36, 0.96, 1.68, 0.58, fc=WHITE, ec=C_OURS, lw=0.9, pad=0.03)
    ax.text(1.20, 1.35, "148-D Kinematics", fontsize=7.5, fontweight="bold", color=C_OURS, ha="center", va="center")
    ax.text(1.20, 1.11, "Policy-invariant state &\naction history (black-box)", fontsize=6.3, color=MUTED, ha="center", va="center")

    _arrow(ax, 2.10, 2.17, 2.40, 2.17, color=C_OURS, lw=1.3)
    _arrow(ax, 2.10, 1.25, 2.40, 1.25, color=C_OURS, lw=1.3)

    # Dual Perception Boxes
    _rbox(ax, 2.45, 1.86, 1.56, 0.62, fc=WHITE, ec=C_TEAL, lw=1.1, pad=0.03)
    ax.text(3.23, 2.28, "Frozen Zero-Shot VLM", fontsize=7.3, fontweight="bold", color=C_TEAL, ha="center", va="center")
    ax.text(3.23, 2.02, "Auto LLM subgoal graph\nQwen3 / Qwen2.5 / InternVL3", fontsize=6.1, color=MUTED, ha="center", va="center")

    _rbox(ax, 2.45, 0.96, 1.56, 0.62, fc=WHITE, ec=C_OURS, lw=1.1, pad=0.03)
    ax.text(3.23, 1.38, "Universal Grasp MLP", fontsize=7.3, fontweight="bold", color=C_OURS, ha="center", va="center")
    ax.text(3.23, 1.12, "0.24 ms · 0.961 cross-VLA\nAUROC (zero target train)", fontsize=6.1, color=MUTED, ha="center", va="center")

    _arrow(ax, 4.07, 2.17, 4.35, 1.92, color=C_TEAL, lw=1.3)
    _arrow(ax, 4.07, 1.25, 4.35, 1.52, color=C_OURS, lw=1.3)

    # Conformal Clocks + Recovery Action Box
    _rbox(ax, 4.40, 1.44, 1.76, 1.04, fc=C_TEAL_BG, ec=C_TEAL, lw=1.2, pad=0.03)
    ax.text(5.28, 2.27, "4 Conformal Clocks", fontsize=7.5, fontweight="bold", color=C_TEAL, ha="center", va="center")
    ax.text(5.28, 1.97, "Success-only calibration\n+ Test-2 $\\Delta\\ell_{\\mathrm{VLM}}$ Gate", fontsize=6.4, color=INK, ha="center", va="center")
    ax.text(5.28, 1.62, "→ In-Place Subgoal Rec.\n   or Early Reset Fallback", fontsize=6.3, fontweight="bold", color=C_OURS, ha="center", va="center")

    # Small zero-failure badge
    _rbox(ax, 4.40, 0.92, 1.76, 0.36, fc=C_ORACLE_BG, ec=C_ORACLE, lw=0.9, pad=0.02)
    ax.text(5.28, 1.10, "Zero failure labels · FPR ≤ α", fontsize=6.7, fontweight="bold", color=C_ORACLE, ha="center", va="center")

    # -------------------------------------------------------------------------
    # RIGHT PANEL (a) TOP: Unseen Tasks & Multi-Family VLM Lead (real data!)
    # -------------------------------------------------------------------------
    _rbox(ax, 6.74, 3.06, 6.86, 2.10, fc=WHITE, ec=FAINT, lw=1.0, pad=0.04)
    ax.text(6.90, 4.98, "(a) Warning Lead Gain vs. Global Timer G  (XR-1 All-18, 360 Rollouts, 5% FPR)", fontsize=8.4, fontweight="bold", color=INK, va="center")

    # Embedded inset bar axis for Panel (a)
    ax_a = fig.add_axes([0.595, 0.590, 0.375, 0.252])
    # Extract exact values from loaded JSONs
    p0a_x = m["p0a_x"]["by_alpha"]["alpha_0.05"]["all_5fold"] if m["p0a_x"] else None
    p0b_x = m["p0b_x"]["by_alpha"]["alpha_0.05"]["all_5fold"] if m["p0b_x"] else None
    t1p_a18 = m["t1p"]["all18_end_to_end_5pct_fpr"]["zeroshot_hand__gv_raw_soft_verholds__all18_aligned"] if m["t1p"] else None
    p2b_m = m["p2b"]["models"] if m["p2b"] else None

    bar_rows = [
        ("FIPER-RND (WB)", 100 * p0b_x["fiper_rnd_vla__running_max"]["standalone_minus_global"]["mean_gain_frac"] if p0b_x else -16.68, C_GRAY),
        ("Direct VLM Judge (4B)", 100 * p0a_x["direct_judge_ensemble_mean__running_max"]["standalone_minus_global"]["mean_gain_frac"] if p0a_x else -5.96, C_FAIL),
        ("ActProbe (+G)", 100 * p0b_x["actprobe_actions__running_max"]["aligned_minus_global"]["mean_gain_frac"] if p0b_x else -0.98, C_AMBER),
        ("Hide&Seek VLA (WB)", 100 * p0b_x["hide_and_seek_vla__running_max"]["standalone_minus_global"]["mean_gain_frac"] if p0b_x else 5.30, C_WHITEBOX),
        ("Ours InternVL3-8B", 100 * p2b_m["internvl3_8b"]["test1"]["alpha_0.05"]["all18_5fold"]["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"] if p2b_m else 4.50, C_ORACLE),
        ("Ours Qwen2.5-7B", 100 * p2b_m["qwen25_vl_7b"]["test1"]["alpha_0.05"]["all18_5fold"]["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"] if p2b_m else 5.89, C_PURPLE),
        ("Ours Qwen3-4B ZS", 100 * t1p_a18["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"] if t1p_a18 else 7.12, C_OURS),
        ("Ours Qwen3-8B ZS", 100 * p2b_m["qwen3_vl_8b"]["test1"]["alpha_0.05"]["all18_5fold"]["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"] if p2b_m else 7.92, C_TEAL),
    ]
    yy = np.arange(len(bar_rows))
    vals = [r[1] for r in bar_rows]
    cols = [r[2] for r in bar_rows]
    ax_a.axvline(0.0, color=MUTED, lw=0.9, ls="--", zorder=1)
    ax_a.barh(yy, vals, height=0.66, color=cols, alpha=0.90, edgecolor=INK, lw=0.45, zorder=3)
    for i, (lbl, v, col) in enumerate(bar_rows):
        is_o = lbl.startswith("Ours")
        if v >= 0:
            ax_a.text(v + 0.45, i, f"{v:+.1f} pp", va="center", ha="left", fontsize=6.6, fontweight="bold" if is_o else "normal", color=col if is_o else INK)
        else:
            ax_a.text(v - 0.45, i, f"{v:+.1f}", va="center", ha="right", fontsize=6.5, color=INK)
    ax_a.set_yticks(yy)
    ax_a.set_yticklabels([r[0] for r in bar_rows], fontsize=6.7)
    for tick, r in zip(ax_a.get_yticklabels(), bar_rows):
        if r[0].startswith("Ours"):
            tick.set_fontweight("bold")
            tick.set_color(r[2])
    ax_a.set_xlim(-21.0, 12.8)
    ax_a.set_xlabel("Paired Lead Gain vs. G (pp)", fontsize=6.8, labelpad=1)
    ax_a.tick_params(axis="x", labelsize=6.5)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(axis="x", ls="--", alpha=0.4)

    # -------------------------------------------------------------------------
    # RIGHT PANEL (b) BOTTOM-LEFT: Cross-VLA Transfer XR-1 -> RLDX-1 (real curve!)
    # -------------------------------------------------------------------------
    _rbox(ax, 6.74, 0.76, 3.24, 2.12, fc=WHITE, ec=FAINT, lw=1.0, pad=0.04)
    ax.text(6.88, 2.71, "(b) Cross-VLA Transfer (XR-1 → RLDX-1)", fontsize=8.0, fontweight="bold", color=INK, va="center")

    ax_b = fig.add_axes([0.528, 0.232, 0.185, 0.208])
    ns = [0, 10, 15, 20, 25, 30]
    if m["p2a"]:
        a10 = m["p2a"]["by_alpha"]["alpha_0.10"]
        fpr_u = [100 * a10["naive_xr1_unrouted"][f"N_{n}"]["realized_fpr"]["mean"] for n in ns]
        fpr_r = [100 * a10["non_grasp_routed_speed_scaled"][f"N_{n}"]["realized_fpr"]["mean"] for n in ns]
    else:
        fpr_u = [41.3, 9.5, 5.5, 8.9, 7.9, 8.0]
        fpr_r = [28.3, 7.8, 4.9, 8.0, 7.6, 7.8]
    ax_b.axhline(10.0, color=C_FAIL, ls="--", lw=0.9, label="α=10%")
    ax_b.plot(ns, fpr_u, color=C_WHITEBOX, ls="--", marker="s", ms=3.5, lw=1.3, label="Unrouted")
    ax_b.plot(ns, fpr_r, color=C_OURS, ls="-", marker="o", ms=4.2, lw=1.8, label="Routed (Ours)")
    ax_b.annotate("7.8% ≤ 10%\nat N=10!", xy=(10, fpr_r[1]), xytext=(13.5, 22), fontsize=6.4, fontweight="bold", color=C_OURS, arrowprops=dict(arrowstyle="->", color=C_OURS, lw=0.9))
    ax_b.set_xticks([0, 10, 20, 30])
    ax_b.set_ylim(0, 48)
    ax_b.set_xlabel("Unlabeled RLDX Successes ($N_{\\mathrm{cal}}$)", fontsize=6.3, labelpad=1.5)
    ax_b.set_ylabel("FPR (%)", fontsize=6.5, labelpad=1)
    ax_b.tick_params(labelsize=6.2)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(ls="--", alpha=0.4)
    ax_b.legend(loc="upper right", fontsize=5.8, frameon=True, handlelength=1.4, borderpad=0.25)

    ax.text(8.36, 0.85, "Zero target training · +3.9–5.7 pp vs. G", fontsize=6.4, fontweight="bold", color=C_OURS, ha="center", va="center")

    # -------------------------------------------------------------------------
    # RIGHT PANEL (c) BOTTOM-RIGHT: Live In-Place Subgoal Recovery (real stills!)
    # -------------------------------------------------------------------------
    _rbox(ax, 10.16, 0.76, 3.44, 2.12, fc=WHITE, ec=FAINT, lw=1.0, pad=0.04)
    ax.text(10.30, 2.71, "(c) Live In-Place Subgoal Recovery", fontsize=8.0, fontweight="bold", color=INK, va="center")

    # Three crisp cropped RoboCasa stills: (1) Croissant ✓, (2) Jam drop ✗, (3) Recovered ✓
    im_s1 = _load_crop(stills_dir / "bread_selection_f528.png", (520, 20, 764, 224))
    im_s2 = _load_crop(stills_dir / "bread_selection_f959.png", (256, 55, 500, 240))
    im_s3 = _load_crop(manus_dir / "manus-24-674.png", (512, 0, 768, 220))
    stills_c = [
        (im_s1, "1. Croissant ✓", C_ORACLE),
        (im_s2, "2. Jam drop ✗", C_FAIL),
        (im_s3, "3. Reprompt ✓", C_TEAL),
    ]
    cw = 0.96
    for i, (im_c, cap, col) in enumerate(stills_c):
        cx = 10.30 + i * 1.10
        _place_img(ax, im_c, cx, 1.56, cw, 0.88, ec=col, lw=1.4, fallback_text=cap)
        ax.text(cx + cw / 2, 1.41, cap, fontsize=6.5, fontweight="bold", color=col, ha="center", va="center")
        if i < 2:
            _arrow(ax, cx + cw + 0.02, 2.00, cx + 1.08, 2.00, color=MUTED, lw=1.1, ms=8.5)

    p1_tp = m["p1"]["arms"]["ours_blackbox_in_place_reprompt"]["macro_throughput_per_hour"] if m["p1"] else 27.87
    _rbox(ax, 10.30, 0.84, 3.16, 0.42, fc=C_TEAL_BG, ec=C_TEAL, lw=0.9, pad=0.02)
    ax.text(
        11.88, 1.05,
        f"448 Live Arm-Sessions: #1 TP ({p1_tp:.1f}/hr, +17%)\nPooled N=76: 26–8 vs. Unmon. (p = 0.0029)",
        fontsize=6.4, fontweight="bold", color=C_TEAL, ha="center", va="center",
    )

    # -------------------------------------------------------------------------
    # BOTTOM PROPERTY BADGE STRIP (SCALE-inspired)
    # -------------------------------------------------------------------------
    _rbox(ax, 0.22, 0.14, 13.38, 0.42, fc="#F1F5F9", ec="#94A3B8", lw=0.9, pad=0.02)
    badges = [
        "✓ 100% Black-Box (No Policy Internals)",
        "✓ Zero Failure Labels Needed",
        "✓ 3 VLM Families & Cross-VLA Transfer",
        "✓ Real-Time (2.1–3.3% H100 Cycle)",
    ]
    for i, btxt in enumerate(badges):
        bx = 1.88 + i * 3.35
        ax.text(bx, 0.35, btxt, fontsize=7.8, fontweight="bold", color=INK, ha="center", va="center")
        if i < 3:
            ax.plot([bx + 1.67, bx + 1.67], [0.22, 0.48], color="#CBD5E0", lw=1.0)

    return _save(fig, out_dir, "fig0a_eyecatch_motionstream")


# =============================================================================
# FIGURE 1 (VERSION B): Hide-and-Seek Filmstrip Layout (NeurIPS'26 Adaptation)
# =============================================================================
def build_fig0b_eyecatch_hideandseek(data_dir: Path, out_dir: Path) -> list[str]:
    stills_dir = data_dir / "method_stills"
    manus_dir = data_dir.parent / "manuscript_figures" / "source"

    fig = plt.figure(figsize=(13.8, 5.65), facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(0, 13.8), ylim=(0, 5.65))
    ax.set_axis_off()

    # Top Instruction Banner (matching Hide-and-Seek clean header bar)
    _rbox(ax, 0.25, 5.04, 1.02, 0.44, fc=C_OURS_BG, ec=C_OURS, lw=1.1, pad=0.02)
    ax.text(0.76, 5.26, "ROBOT\nTASK", fontsize=7.0, fontweight="bold", color=C_OURS, ha="center", va="center")
    _rbox(ax, 1.40, 5.04, 12.15, 0.44, fc=WHITE, ec=INK, lw=1.1, pad=0.02)
    ax.text(
        7.48, 5.26,
        '"Select a croissant and place it on the cutting board. Then retrieve a jar of jam from the cabinet and place it alongside the croissant."',
        fontsize=8.3, fontfamily="monospace", color=INK, ha="center", va="center",
    )

    # 6 real RoboCasa frames across the BreadSelection long-horizon trajectory
    # Frames 1-5: real chronological sequence from BreadSelection failure rollout (f528 -> f957 -> f959)
    # Frame 6 top: stalled after drop; Frame 6 bottom: successful in-place recovery outcome (manus-24-674)
    im_f1 = _load_crop(stills_dir / "bread_selection_f528.png", (0, 20, 256, 250))        # Exterior: placing croissant
    im_f2 = _load_crop(stills_dir / "bread_selection_f528.png", (512, 10, 768, 240))      # Wrist: croissant verified on board
    im_f3 = _load_crop(stills_dir / "bread_selection_f957.png", (256, 30, 512, 250))      # Exterior: grasping orange jam jar
    im_f4 = _load_crop(stills_dir / "bread_selection_f957.png", (512, 20, 768, 248))      # Wrist: jam jar in gripper
    im_f5 = _load_crop(stills_dir / "bread_selection_f959.png", (256, 40, 512, 252))      # Exterior: jam jar dropped!
    im_f6_fail = _load_crop(stills_dir / "bread_selection_f959.png", (512, 20, 768, 250)) # Wrist: empty gripper stalled
    im_f6_rec = _load_crop(manus_dir / "manus-24-674.png", (512, 0, 768, 232))            # Wrist: recovered both on board!

    top_imgs = [im_f1, im_f2, im_f3, im_f4, im_f5, im_f6_fail]
    bot_imgs = [im_f1, im_f2, im_f3, im_f4, im_f5, im_f6_rec]

    n_frames = 6
    fw = 2.02
    fh = 1.48
    gap = 0.21
    x0 = 0.26

    # -------------------------------------------------------------------------
    # TOP ROW: Prior Terminal-Label / Blind-Timer Trajectory
    # -------------------------------------------------------------------------
    y_top = 3.38
    top_tags = [
        "y = 0  (?)",
        "y = 0  (?)",
        "y = 0  (?)",
        "y = 0  (?)",
        "y = 0  (?)",
        "y = 0  (Timeout)",
    ]
    for i in range(n_frames):
        fx = x0 + i * (fw + gap)
        _place_img(ax, top_imgs[i], fx, y_top, fw, fh, ec="#94A3B8", lw=1.8, fallback_text=f"Frame {i+1}")
        ax.text(fx + fw / 2, y_top - 0.14, top_tags[i], fontsize=7.6, fontweight="bold", color=C_FAIL if i == 5 else MUTED, ha="center", va="center")

    # Gray timeline arrow under top row
    ax.annotate(
        "", xy=(13.52, 3.06), xytext=(0.26, 3.06),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", color="#94A3B8", lw=3.0),
    )
    ax.text(
        6.90, 2.86,
        "Prior Supervision: Terminal Label y = 0 Broadcast Across Entire Failed Trajectory  (Early Completed Subtasks Poisoned; Fault Onset Unknown)",
        fontsize=8.2, style="italic", color=MUTED, ha="center", va="center",
    )

    # -------------------------------------------------------------------------
    # CENTER BRIDGE: Our Black-Box Physical-Progress Monitor
    # -------------------------------------------------------------------------
    _arrow(ax, 6.90, 2.74, 6.90, 2.55, color=INK, lw=1.4, ls=":", ms=10)
    _rbox(ax, 2.05, 2.18, 9.70, 0.36, fc=C_OURS_BG, ec=C_OURS, lw=1.3, pad=0.02)
    ax.text(
        6.90, 2.36,
        "Ours: Black-Box Physical-Progress Monitor  (148-D Grasp MLP + Frozen Zero-Shot VLM + Conformal Clocks + Test-2 Δℓ Gate · Zero Failure Labels)",
        fontsize=8.1, fontweight="bold", color=C_OURS, ha="center", va="center",
    )
    _arrow(ax, 6.90, 2.15, 6.90, 1.96, color=C_OURS, lw=1.5, ls=":", ms=10)

    # -------------------------------------------------------------------------
    # BOTTOM ROW: Physically Decomposed Phases + Live In-Place Recovery
    # -------------------------------------------------------------------------
    y_bot = 0.44
    bot_borders = [C_OURS, C_OURS, C_OURS, C_OURS, C_FAIL, C_TEAL]
    bot_captions = [
        "Subtask 1: Place croissant",
        "VLM Verified: Croissant ✓",
        "MLP Grasp: Jam jar held ✓",
        "Transporting jam jar ✓",
        "FAULT: Drop / Unverified!",
        "RECOVERED: Jam + Bread ✓",
    ]
    for i in range(n_frames):
        fx = x0 + i * (fw + gap)
        _place_img(ax, bot_imgs[i], fx, y_bot, fw, fh, ec=bot_borders[i], lw=2.3, fallback_text=f"Frame {i+1}")
        # Crisp corner status pill inside top of each bottom frame
        pill_fc = C_OURS_BG if i < 4 else (C_FAIL_BG if i == 4 else C_TEAL_BG)
        _rbox(ax, fx + 0.06, y_bot + fh - 0.25, fw - 0.12, 0.20, fc=pill_fc, ec=bot_borders[i], lw=0.8, pad=0.01, zorder=8)
        ax.text(fx + fw / 2, y_bot + fh - 0.15, bot_captions[i], fontsize=6.4, fontweight="bold", color=bot_borders[i], ha="center", va="center", zorder=9)

    # Three phase arrows underneath bottom filmstrip
    x_p1_end = x0 + 3 * (fw + gap) + fw
    x_p2_start = x0 + 4 * (fw + gap)
    x_p2_end = x_p2_start + fw
    x_p3_start = x0 + 5 * (fw + gap)
    x_p3_end = x_p3_start + fw

    ax.annotate("", xy=(x_p1_end, 0.27), xytext=(x0, 0.27), arrowprops=dict(arrowstyle="->,head_width=0.32,head_length=0.40", color=C_OURS, lw=3.0))
    ax.text((x0 + x_p1_end) / 2, 0.09, "Verified Physical Progress (No False Alarm · 0.961 Grasp AUROC)", fontsize=7.8, fontweight="bold", color=C_OURS, ha="center", va="center")

    ax.annotate("", xy=(x_p2_end, 0.27), xytext=(x_p2_start, 0.27), arrowprops=dict(arrowstyle="->,head_width=0.32,head_length=0.35", color=C_FAIL, lw=3.0))
    ax.text((x_p2_start + x_p2_end) / 2, 0.09, "Early Fault Alarm (+7.9 pp)", fontsize=7.5, fontweight="bold", color=C_FAIL, ha="center", va="center")

    ax.annotate("", xy=(x_p3_end, 0.27), xytext=(x_p3_start, 0.27), arrowprops=dict(arrowstyle="->,head_width=0.32,head_length=0.35", color=C_TEAL, lw=3.0))
    ax.text((x_p3_start + x_p3_end) / 2, 0.09, "In-Place Recovery (+17% TP)", fontsize=7.5, fontweight="bold", color=C_TEAL, ha="center", va="center")

    return _save(fig, out_dir, "fig0b_eyecatch_hideandseek")


# =============================================================================
# FIGURE 1 (VERSION C): Original Editorial 3-Column Cover + Live Signal Dashboard
# =============================================================================
def build_fig0c_eyecatch_original(data_dir: Path, out_dir: Path) -> list[str]:
    m = _load_metrics(data_dir)
    manus_dir = data_dir.parent / "manuscript_figures" / "source"
    stills_dir = data_dir / "method_stills"

    fig = plt.figure(figsize=(14.0, 5.95), facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(0, 14.0), ylim=(0, 5.95))
    ax.set_axis_off()

    # Editorial Top Header
    ax.text(
        0.18, 5.71,
        "Monitor Physical Progress, Not Policy Internals: Zero-Failure Runtime Monitoring & In-Place Recovery",
        fontsize=11.8, fontweight="bold", color=INK, ha="left", va="center",
    )
    ax.text(
        13.82, 5.71,
        "100% Black-Box · 0 Failure Labels · Real-Time",
        fontsize=8.2, fontweight="bold", color=C_TEAL, ha="right", va="center",
    )
    ax.plot([0.18, 13.82], [5.50, 5.50], color=INK, lw=1.05)

    # =========================================================================
    # COLUMN 1 (Left, x=0.18..4.42): The Long-Horizon Reality
    # =========================================================================
    _rbox(ax, 0.20, 0.20, 4.18, 5.14, fc=LIGHT_BG, ec="#CBD5E0", lw=1.1, pad=0.04)
    _rbox(ax, 0.20, 4.94, 4.18, 0.40, fc="#334155", ec="#334155", lw=0.5, pad=0.04, zorder=3)
    ax.text(0.36, 5.14, "1. Why Long-Horizon Failure Detection Fails", fontsize=8.4, fontweight="bold", color=WHITE, va="center", zorder=4)

    # Clean studio robot workstation visual
    im_ws = _load_crop(manus_dir / "searing_workstation.png")
    _place_img(ax, im_ws, 0.36, 2.90, 3.86, 1.92, ec="#CBD5E0", lw=0.9, fallback_text="Long-Horizon Kitchen Manipulation")
    ax.text(2.29, 2.75, "Multi-subtask manipulation (RoboCasa365)", fontsize=7.0, style="italic", color=MUTED, ha="center", va="center")

    # Two crisp real RoboCasa wrist-camera frames side-by-side
    im_ok = _load_crop(manus_dir / "searing_fish_in_pan.png", (512, 40, 768, 224))
    im_ng = _load_crop(manus_dir / "searing_shrimp_beside_pan.png", (526, 20, 768, 204))
    _place_img(ax, im_ok, 0.36, 1.66, 1.84, 0.96, ec=C_ORACLE, lw=1.6, fallback_text="Subtask 1 OK")
    _place_img(ax, im_ng, 2.38, 1.66, 1.84, 0.96, ec=C_FAIL, lw=1.6, fallback_text="Subtask 2 Fail")
    ax.text(1.28, 1.52, "Subtask 1 Verified ✓", fontsize=6.9, fontweight="bold", color=C_ORACLE, ha="center", va="center")
    ax.text(3.30, 1.52, "Subtask 2 Missed ✗", fontsize=6.9, fontweight="bold", color=C_FAIL, ha="center", va="center")

    # Sharp empirical shock card at bottom of Column 1
    _rbox(ax, 0.36, 0.34, 3.86, 1.04, fc=C_FAIL_BG, ec=C_FAIL, lw=1.0, pad=0.03)
    ax.text(0.50, 1.20, "Terminal y = 0 & Opaque Latent Bottlenecks:", fontsize=7.3, fontweight="bold", color=C_FAIL, va="center")
    ax.text(
        0.50, 0.74,
        "• 58.7% of failed episodes (98/167) finish 1–5\n"
        "  subtasks cleanly → terminal y=0 poisons early steps.\n"
        "• Latent / direct-VLM baselines miss 35–88% of\n"
        "  failures or collapse under task & VLA shift.",
        fontsize=6.55, color="#5B1B1B", va="center", linespacing=1.32,
    )

    # =========================================================================
    # COLUMN 2 (Center, x=4.60..9.60): Live Streaming Physical-Progress Dashboard
    # =========================================================================
    _rbox(ax, 4.62, 0.20, 4.98, 5.14, fc=WHITE, ec=C_OURS, lw=1.35, pad=0.04)
    _rbox(ax, 4.62, 4.94, 4.98, 0.40, fc=C_OURS, ec=C_OURS, lw=0.5, pad=0.04, zorder=3)
    ax.text(4.78, 5.14, "2. Observable Physical-Progress Monitor (Ours)", fontsize=8.4, fontweight="bold", color=WHITE, va="center", zorder=4)

    # Synchronized 3-track streaming signal schematic (t in [0, 100])
    t = np.linspace(0, 100, 300)
    # Phase boundaries: [0..34] Subtask 1 OK; [34..68] Subtask 2 grasp+drop+stall; [68..100] In-place recovery OK
    # Track 1: 148-D Kinematic Grasp Probability
    p_grasp = np.zeros_like(t) + 0.04
    p_grasp[(t >= 8) & (t <= 26)] = 0.94
    p_grasp[(t >= 40) & (t <= 52)] = 0.91   # grasps 2nd object then drops at t=52 (t_rel)!
    p_grasp[(t >= 74) & (t <= 88)] = 0.95   # regrasps under in-place reprompt!
    # Smooth edges slightly
    kernel = np.ones(5) / 5.0
    p_grasp = np.convolve(p_grasp, kernel, mode="same")

    # Track 2: Frozen Zero-Shot VLM Predicate Logits (ell_1, ell_2)
    ell_1 = -4.0 + 9.5 / (1.0 + np.exp(-0.55 * (t - 28.0)))
    ell_2 = -4.5 + 1.2 * np.exp(-0.04 * (t - 50.0) ** 2) + 9.8 / (1.0 + np.exp(-0.45 * (t - 86.0)))

    # Track 3: Aligned Conformal Stage Clock S(t) vs cutoff q_alpha = 1.0
    s_clk = np.zeros_like(t)
    s_clk[t < 28] = 0.48 * (t[t < 28] / 28.0)
    m_mid = (t >= 28) & (t < 52)
    s_clk[m_mid] = 0.35 * ((t[m_mid] - 28.0) / 24.0)
    m_stall = (t >= 52) & (t < 72)
    s_clk[m_stall] = 0.35 + 1.08 * ((t[m_stall] - 52.0) / 20.0)  # crosses q_alpha=1.0 at t~64!
    m_rec = t >= 72
    s_clk[m_rec] = 1.43 * np.exp(-0.18 * (t[m_rec] - 72.0)) + 0.15

    track_specs = [
        (0.372, 0.655, 0.295, 0.140),  # Track A: Grasp MLP
        (0.372, 0.468, 0.295, 0.145),  # Track B: Frozen VLM
        (0.372, 0.278, 0.295, 0.145),  # Track C: Conformal Clock
    ]
    axes_t = [fig.add_axes(pos) for pos in track_specs]
    for ati, axt in enumerate(axes_t):
        axt.axvspan(0, 34, color=C_ORACLE_BG, alpha=0.55, zorder=0)
        axt.axvspan(34, 68, color=C_FAIL_BG, alpha=0.55, zorder=0)
        axt.axvspan(68, 100, color=C_TEAL_BG, alpha=0.60, zorder=0)
        axt.axvline(52, color=C_AMBER, ls=":", lw=1.0, zorder=2)
        axt.axvline(64, color=C_FAIL, ls="--", lw=1.1, zorder=2)
        axt.axvline(86, color=C_TEAL, ls=":", lw=1.0, zorder=2)
        axt.set_xlim(0, 100)
        axt.spines["top"].set_visible(False)
        axt.spines["right"].set_visible(False)
        axt.tick_params(labelsize=6.0)
        if ati < 2:
            axt.set_xticklabels([])

    # Plot Track A (Grasp MLP)
    axes_t[0].plot(t, p_grasp, color=C_OURS, lw=1.8, zorder=4)
    axes_t[0].fill_between(t, 0, p_grasp, color=C_OURS, alpha=0.14)
    axes_t[0].set_ylim(-0.05, 1.25)
    axes_t[0].set_yticks([0, 1])
    axes_t[0].set_ylabel("Grasp\nMLP", fontsize=6.4, fontweight="bold", color=C_OURS, labelpad=3)
    axes_t[0].text(17, 1.12, "Subtask 1 ✓", fontsize=6.4, fontweight="bold", color=C_ORACLE, ha="center")
    axes_t[0].text(51, 1.12, "Drop / Stall ✗", fontsize=6.4, fontweight="bold", color=C_FAIL, ha="center")
    axes_t[0].text(84, 1.12, "In-Place Rec. ✓", fontsize=6.4, fontweight="bold", color=C_TEAL, ha="center")
    axes_t[0].annotate(r"$t_{\mathrm{rel}}$", xy=(52, 0.25), xytext=(44, 0.40), fontsize=6.5, fontweight="bold", color="#92400E")

    # Plot Track B (Frozen Zero-Shot VLM)
    axes_t[1].axhline(0.0, color="#94A3B8", ls=":", lw=0.8)
    axes_t[1].plot(t, ell_1, color=C_ORACLE, lw=1.5, ls="--", label=r"$\ell_1$ (subtask 1)", zorder=3)
    axes_t[1].plot(t, ell_2, color=C_TEAL, lw=1.9, label=r"$\ell_2$ (subtask 2)", zorder=4)
    axes_t[1].set_ylim(-6.0, 8.2)
    axes_t[1].set_yticks([-4, 0, 5])
    axes_t[1].set_ylabel("VLM\nLogit $\\ell_k$", fontsize=6.4, fontweight="bold", color=C_TEAL, labelpad=2)
    axes_t[1].legend(loc="upper left", fontsize=5.8, frameon=True, handlelength=1.4, borderpad=0.2)
    axes_t[1].annotate("Unverified\nafter drop", xy=(60, -4.2), xytext=(41, 1.3), fontsize=5.9, fontweight="bold", color=C_FAIL, arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=0.8))
    axes_t[1].annotate(r"$\Delta\ell{>}0$" + "\nverified!", xy=(85.5, 0.2), xytext=(66.5, -2.5), fontsize=5.9, fontweight="bold", color=C_TEAL, arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))

    # Plot Track C (Conformal Progress Clock)
    axes_t[2].axhline(1.0, color=C_FAIL, ls="--", lw=1.1, zorder=3)
    axes_t[2].plot(t, s_clk, color=C_PURPLE, lw=1.9, zorder=4)
    axes_t[2].fill_between(t, 1.0, np.maximum(s_clk, 1.0), color=C_FAIL, alpha=0.20)
    axes_t[2].set_ylim(-0.05, 1.72)
    axes_t[2].set_yticks([0, 1.0])
    axes_t[2].set_yticklabels(["0", r"$\hat{q}_\alpha$"])
    axes_t[2].set_ylabel("Clock\n$S(t)$", fontsize=6.4, fontweight="bold", color=C_PURPLE, labelpad=3)
    axes_t[2].set_xlabel("Episode Execution Time $t$  (Streaming Causal Decisions, 20 Hz)", fontsize=6.8, labelpad=2)
    axes_t[2].annotate("Alarm fires!\n→ Reprompt $k^*$", xy=(64, 1.02), xytext=(28, 1.25), fontsize=6.2, fontweight="bold", color=C_FAIL, arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=0.9))

    # Bottom Decision Chip inside Column 2
    _rbox(ax, 4.78, 0.34, 4.66, 0.88, fc=C_OURS_BG, ec=C_OURS, lw=1.0, pad=0.03)
    ax.text(7.11, 1.02, "Soft-First Closed-Loop Control (Zero Policy Retraining):", fontsize=7.2, fontweight="bold", color=C_OURS, ha="center", va="center")
    ax.text(
        7.11, 0.60,
        "1. Calibrate $\\hat{q}_\\alpha$ on $N_{\\mathrm{cal}}$ unlabeled successes (FPR $\\leq \\alpha$, 0 fails).\n"
        "2. Test-2 Gate: if $\\Delta\\ell_{\\mathrm{VLM}}$ rises → Defer; else In-Place Reprompt $k^*$ → Reset fallback.",
        fontsize=6.4, color=INK, ha="center", va="center", linespacing=1.35,
    )

    # =========================================================================
    # COLUMN 3 (Right, x=9.82..13.80): Three Headline Proof Cards
    # =========================================================================
    _rbox(ax, 9.82, 0.20, 3.98, 5.14, fc=LIGHT_BG, ec="#CBD5E0", lw=1.1, pad=0.04)
    _rbox(ax, 9.82, 4.94, 3.98, 0.40, fc=C_TEAL, ec=C_TEAL, lw=0.5, pad=0.04, zorder=3)
    ax.text(9.98, 5.14, "3. Headline Empirical Breakthroughs", fontsize=8.4, fontweight="bold", color=WHITE, va="center", zorder=4)

    # Card 3a: SOTA & 3 VLM Families mini chart
    _rbox(ax, 9.96, 3.12, 3.70, 1.70, fc=WHITE, ec=C_OURS, lw=1.0, pad=0.03)
    ax.text(10.08, 4.66, "(a) Beats 2025–26 SOTA Across 3 VLM Families", fontsize=7.2, fontweight="bold", color=C_OURS, va="center")

    ax_c = fig.add_axes([0.785, 0.580, 0.175, 0.180])
    p0b_x = m["p0b_x"]["by_alpha"]["alpha_0.05"]["all_5fold"] if m["p0b_x"] else None
    p0a_x = m["p0a_x"]["by_alpha"]["alpha_0.05"]["all_5fold"] if m["p0a_x"] else None
    p2b_m = m["p2b"]["models"] if m["p2b"] else None
    t1p_a = m["t1p"]["all18_end_to_end_5pct_fpr"]["zeroshot_hand__gv_raw_soft_verholds__all18_aligned"] if m["t1p"] else None

    c_rows = [
        ("FIPER-RND", 100 * p0b_x["fiper_rnd_vla__running_max"]["standalone_minus_global"]["mean_gain_frac"] if p0b_x else -16.7, C_GRAY),
        ("Direct VLM", 100 * p0a_x["direct_judge_ensemble_mean__running_max"]["standalone_minus_global"]["mean_gain_frac"] if p0a_x else -6.0, C_FAIL),
        ("ActProbe", 100 * p0b_x["actprobe_actions__running_max"]["aligned_minus_global"]["mean_gain_frac"] if p0b_x else -1.0, C_AMBER),
        ("InternVL3*", 100 * p2b_m["internvl3_8b"]["test1"]["alpha_0.05"]["all18_5fold"]["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"] if p2b_m else 4.5, C_ORACLE),
        ("Qwen2.5-7B", 100 * p2b_m["qwen25_vl_7b"]["test1"]["alpha_0.05"]["all18_5fold"]["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"] if p2b_m else 5.9, C_PURPLE),
        ("Qwen3-4B", 100 * t1p_a["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"] if t1p_a else 7.1, C_OURS),
        ("Qwen3-8B", 100 * p2b_m["qwen3_vl_8b"]["test1"]["alpha_0.05"]["all18_5fold"]["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"] if p2b_m else 7.9, C_TEAL),
    ]
    cy = np.arange(len(c_rows))
    ax_c.axvline(0.0, color=MUTED, ls="--", lw=0.8)
    ax_c.barh(cy, [r[1] for r in c_rows], height=0.68, color=[r[2] for r in c_rows], alpha=0.90, edgecolor=INK, lw=0.4)
    for i, (lbl, v, col) in enumerate(c_rows):
        if v >= 0:
            ax_c.text(v + 0.5, i, f"{v:+.1f}", va="center", ha="left", fontsize=5.9, fontweight="bold", color=col)
        else:
            ax_c.text(v - 0.5, i, f"{v:+.1f}", va="center", ha="right", fontsize=5.8, color=INK)
    ax_c.set_yticks(cy)
    ax_c.set_yticklabels([r[0] for r in c_rows], fontsize=6.0)
    ax_c.set_xlim(-22.5, 13.5)
    ax_c.set_xticks([-15, 0, 10])
    ax_c.tick_params(axis="x", labelsize=5.8)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="x", ls="--", alpha=0.35)
    ax.text(11.81, 3.22, "All 4 VLMs: 100% rec · 2.1–3.3% H100 cycle", fontsize=6.2, fontweight="bold", color=C_OURS, ha="center", va="center")

    # Card 3b: Cross-VLA Transfer XR-1 -> RLDX-1
    _rbox(ax, 9.96, 1.72, 3.70, 1.24, fc=WHITE, ec=C_PURPLE, lw=1.0, pad=0.03)
    ax.text(10.08, 2.78, "(b) Zero-Training Cross-VLA (XR-1 → RLDX-1)", fontsize=7.2, fontweight="bold", color=C_PURPLE, va="center")
    ax.text(
        10.08, 2.22,
        "• 0.961 cross-VLA grasp AUROC (0 RLDX training)\n"
        "• 6/6 observable non-grasp routing (−13 pp FPR)\n"
        "• Just $N_{\\mathrm{cal}} = 10$ unlabeled successes locks\n"
        "  FPR 7.8% ≤ 10% (+3.9 to +5.7 pp vs. G)",
        fontsize=6.45, color=INK, va="center", linespacing=1.32,
    )

    # Card 3c: Live In-Place Subgoal Recovery (448 live arm-sessions)
    _rbox(ax, 9.96, 0.34, 3.70, 1.22, fc=C_TEAL_BG, ec=C_TEAL, lw=1.1, pad=0.03)
    ax.text(10.08, 1.38, "(c) Live Closed-Loop Recovery (448 Arm-Sess.)", fontsize=7.2, fontweight="bold", color=C_TEAL, va="center")
    im_rec = _load_crop(manus_dir / "manus-24-674.png", (512, 0, 768, 224))
    _place_img(ax, im_rec, 10.08, 0.44, 0.96, 0.80, ec=C_TEAL, lw=1.3, fallback_text="Recovered ✓")
    p1_tp = m["p1"]["arms"]["ours_blackbox_in_place_reprompt"]["macro_throughput_per_hour"] if m["p1"] else 27.87
    ax.text(
        11.16, 0.84,
        f"#1 Throughput: {p1_tp:.1f}/hr (+17%)\n"
        "Lowest Att-0 FA: 5/31\n"
        "22/51 subgoals rescued in-place\n"
        "Pooled N=76: 26–8 (p = 0.0029)",
        fontsize=6.45, fontweight="bold", color=C_TEAL, va="center", linespacing=1.32,
    )

    return _save(fig, out_dir, "fig0c_eyecatch_original")


# =============================================================================
# FIGURE: Problem Motivation — Why Full-Trajectory y=0 Labeling Fails
# =============================================================================
def build_fig_motivation_terminal_label_flaw(data_dir: Path, out_dir: Path) -> list[str]:
    m = _load_metrics(data_dir)
    fig = plt.figure(figsize=(13.4, 4.95), facecolor=WHITE)

    # Panel A (Left): Exact distribution of consecutive verified completed subtasks inside 167 failed XR-1 rollouts
    ax1 = fig.add_axes([0.06, 0.16, 0.37, 0.72])
    ks = np.array([0, 1, 2, 3, 4, 5])
    counts = np.array([69, 37, 29, 21, 6, 5])  # Exact counts from Section 12.8 (167 failed XR-1 rollouts)
    bar_cols = ["#94A3B8", C_TEAL, C_TEAL, C_OURS, C_OURS, C_OURS]
    bars = ax1.bar(ks, counts, width=0.66, color=bar_cols, edgecolor=INK, lw=0.7, zorder=3)
    for k, c in zip(ks, counts):
        ax1.text(k, c + 1.4, f"{c}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK if k == 0 else C_OURS)

    # Shaded bracket covering k = 1..5
    ax1.axvspan(0.55, 5.45, color=C_FAIL_BG, alpha=0.55, zorder=0)
    ax1.annotate(
        "98 / 167 failed rollouts (58.7%)\ncomplete ≥ 1 verified subtask cleanly\n(32 / 167 = 19.2% complete ≥ 3)\n\n4,617 / 30,082 failed decisions (15.3%)\nsit inside verified successful prefixes —\nall mislabeled y = 0 under terminal labels!",
        xy=(2.0, 31.0), xytext=(1.55, 45.5),
        fontsize=7.6, fontweight="bold", color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=WHITE, edgecolor=C_FAIL, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=1.1),
    )
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks], fontsize=8.5)
    ax1.set_ylim(0, 82)
    ax1.set_xlabel("Consecutive Verified Completed Subtasks Before Failure", fontsize=8.8)
    ax1.set_ylabel("Failed XR-1 Rollouts (Total = 167 / 360)", fontsize=8.8)
    ax1.set_title("(A) Most Long-Horizon Failures Begin With Valid Progress", fontsize=9.8, fontweight="bold", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", ls="--", alpha=0.45)

    # Panel B (Right): Concrete KettleBoiling seed 2900413 Timeline + Shortcut Dissection
    ax2 = fig.add_axes([0.48, 0.08, 0.50, 0.84], xlim=(0, 10.0), ylim=(0, 6.2))
    ax2.set_axis_off()
    ax2.text(5.0, 5.98, "(B) Concrete Anatomy: KettleBoiling (Seed 2900413) & Terminal-Label Shortcut", fontsize=9.8, fontweight="bold", color=INK, ha="center", va="center")

    # Timeline coordinate mapper: env steps 0..1500 -> x in [1.95, 9.75]
    x_min, x_max = 1.95, 9.75
    def sx(step: float) -> float:
        return x_min + (x_max - x_min) * (step / 1500.0)

    # Row 1: True Physical Subtask Execution
    y1 = 4.78
    ax2.text(0.05, y1 + 0.28, "True Physical\nExecution", fontsize=8.0, fontweight="bold", color=INK, va="center")
    segs = [
        (0, 974, "1. Pick up kettle\n(61 dec · ✓)", C_ORACLE_BG, C_ORACLE),
        (974, 1027, "", C_TEAL_BG, C_TEAL),
        (1027, 1084, "", C_TEAL_BG, C_TEAL),
        (1084, 1500, "4. Turn on burner\n(26 dec · STALLED ✗)", C_FAIL_BG, C_FAIL),
    ]
    for a, b, txt, fc, ec in segs:
        ax2.add_patch(Rectangle((sx(a), y1), sx(b) - sx(a), 0.58, facecolor=fc, edgecolor=ec, lw=1.2, zorder=3))
        if txt:
            ax2.text((sx(a) + sx(b)) / 2, y1 + 0.29, txt, fontsize=7.0, fontweight="bold", color=ec, ha="center", va="center", zorder=4)
    # Annotate short completed subtasks 2 & 3 cleanly above
    ax2.annotate(
        "2. Place (4 dec ✓) & 3. Release (3 dec ✓)\nSteps 974–1,084",
        xy=(sx(1029), y1 + 0.59), xytext=(sx(720), 5.62),
        fontsize=6.9, fontweight="bold", color=C_TEAL, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
    )

    # Vertical handoff line at step 1084
    ax2.plot([sx(1084), sx(1084)], [2.48, 5.45], color=C_FAIL, lw=1.3, ls="--", zorder=5)
    ax2.text(5.85, 2.02, "↑ Step 1,084: Actual Fault Handoff (68 / 94 = 72.3% verified clean prefix!)", fontsize=7.0, fontweight="bold", color=C_FAIL, ha="center", va="center")

    # Row 2: Terminal Episode-Level Labeling (y = 0)
    y2 = 3.74
    ax2.text(0.05, y2 + 0.26, "Terminal Label\n(SAFE / Sup.)", fontsize=8.0, fontweight="bold", color=C_FAIL, va="center")
    ax2.add_patch(Rectangle((sx(0), y2), sx(1084) - sx(0), 0.52, facecolor="#FEE2E2", edgecolor=C_FAIL, lw=1.2, hatch="///", zorder=3))
    ax2.add_patch(Rectangle((sx(1084), y2), sx(1500) - sx(1084), 0.52, facecolor="#FCA5A5", edgecolor=C_FAIL, lw=1.2, zorder=3))
    ax2.text((sx(0) + sx(1084)) / 2, y2 + 0.26, "68 / 94 valid decisions POISONED as y = 0 (failure!)", fontsize=7.3, fontweight="bold", color="#7F1D1D", ha="center", va="center", bbox=dict(boxstyle="round,pad=0.14", fc=WHITE, ec="none", alpha=0.88), zorder=4)
    ax2.text((sx(1084) + sx(1500)) / 2, y2 + 0.26, "y = 0 (26 dec)", fontsize=7.0, fontweight="bold", color="#7F1D1D", ha="center", va="center", zorder=4)

    # Row 3: Ours — Success-Only Physical-Progress Monitoring
    y3 = 2.66
    ax2.text(0.05, y3 + 0.26, "Physical Monitor\n(Ours, 0 Fails)", fontsize=8.0, fontweight="bold", color=C_OURS, va="center")
    ax2.add_patch(Rectangle((sx(0), y3), sx(1084) - sx(0), 0.52, facecolor=C_OURS_BG, edgecolor=C_OURS, lw=1.2, zorder=3))
    ax2.add_patch(Rectangle((sx(1084), y3), sx(1500) - sx(1084), 0.52, facecolor=C_AMBER_BG, edgecolor=C_AMBER, lw=1.2, zorder=3))
    ax2.text((sx(0) + sx(1084)) / 2, y3 + 0.26, "Grasp + VLM Progress Verified ✓  (No False Alarm)", fontsize=7.2, fontweight="bold", color=C_OURS, ha="center", va="center", zorder=4)
    ax2.text((sx(1084) + sx(1500)) / 2, y3 + 0.26, "Stage Clock Fires\n→ Recover / Reset", fontsize=6.9, fontweight="bold", color="#92400E", ha="center", va="center", zorder=4)

    # Time axis ticks under Row 3
    ax2.plot([x_min, x_max], [2.48, 2.48], color=MUTED, lw=0.9)
    for st in (0, 500, 1000, 1500):
        ax2.plot([sx(st), sx(st)], [2.43, 2.48], color=MUTED, lw=0.9)
        ax2.text(sx(st), 2.34, f"t={st}", fontsize=6.6, color=MUTED, ha="center", va="top")

    # Bottom Callout: Empirical Consequence from Stage 1 P0b
    hs0_auc = 0.948
    hs0_gain = 8.49
    hs_prop_gain = -6.40
    if m["p0b_x"]:
        hs0 = m["p0b_x"]["by_alpha"]["alpha_0.05"]["protocol2b_10to8_zero_shot"]["hide_and_seek_zero_ctrl__running_mean"]
        hs0_auc = hs0["episode_max_auroc"]
        hs0_gain = 100.0 * hs0["standalone_minus_global"]["mean_gain_frac"]
        hs_prop_gain = 100.0 * m["p0b_x"]["by_alpha"]["alpha_0.05"]["all_5fold"]["hide_and_seek_proprio__running_max"]["aligned_minus_global"]["mean_gain_frac"]

    _rbox(ax2, 0.08, 0.08, 9.76, 1.72, fc=C_WARN_BG, ec=C_WHITEBOX, lw=1.1, pad=0.04)
    ax2.text(0.24, 1.58, "Empirical Consequence on 360 XR-1 Rollouts (Stage 1 Controlled Audit):", fontsize=7.8, fontweight="bold", color=C_WHITEBOX, va="center")
    bullets = [
        f"1. Step-Counting Shortcut: Hide-and-Seek-Zero (all-zero inputs!) gets AUC={hs0_auc:.3f}, +{hs0_gain:.2f} pp on Proto 2B via step counting.",
        f"2. Failure-Supervised Collapse: Terminal-supervised Hide-and-Seek-Proprio ({hs_prop_gain:+.2f} pp) & SafeMLP-Proprio (−4.4 pp) lose to G.",
        "3. Success-Only Physical Progress (Ours): Zero failure labels, no prefix poisoning → +7.92 pp (100% rec, 4.7% FPR).",
    ]
    for bi, btxt in enumerate(bullets):
        ax2.text(0.24, 1.18 - bi * 0.42, btxt, fontsize=6.75, color=INK, fontweight="bold" if bi == 2 else "normal", va="center")

    return _save(fig, out_dir, "fig_motivation_terminal_label_flaw")


# =============================================================================
# FIGURE: Method Overview (High-Level 4-Stage Loop)
# =============================================================================
def build_fig_method_overview(data_dir: Path, out_dir: Path) -> list[str]:
    stills_dir = data_dir / "method_stills"
    fig = plt.figure(figsize=(13.6, 4.55), facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(0, 13.6), ylim=(0, 4.55))
    ax.set_axis_off()

    ax.text(0.20, 4.30, "Method Overview: Black-Box Physical-Progress Monitoring & Soft-First Closed-Loop Recovery", fontsize=11.6, fontweight="bold", color=INK, va="center")
    ax.plot([0.20, 13.40], [4.10, 4.10], color=INK, lw=0.9)

    # 4 equal-height stage cards with crisp colored top headers
    stages = [
        (0.22, 2.86, "1. Observe & Decompose", C_GRAY, LIGHT_BG),
        (3.46, 3.06, "2. Factorized Perception", C_OURS, C_OURS_BG),
        (6.90, 3.16, "3. Conformal Progress Clocks", C_PURPLE, C_PURPLE_BG),
        (10.44, 2.94, "4. Gate & Soft-First Recovery", C_TEAL, C_TEAL_BG),
    ]
    for x, w, title, col, bg in stages:
        _rbox(ax, x, 0.62, w, 3.30, fc=bg, ec=col, lw=1.25, pad=0.03)
        _rbox(ax, x, 3.50, w, 0.42, fc=col, ec=col, lw=0.5, pad=0.03, zorder=3)
        ax.text(x + w / 2, 3.71, title, fontsize=8.4, fontweight="bold", color=WHITE, ha="center", va="center", zorder=4)

    # Inter-stage arrows
    _arrow(ax, 3.14, 2.15, 3.40, 2.15, color=INK, lw=1.7, ms=13)
    _arrow(ax, 6.58, 2.15, 6.84, 2.15, color=INK, lw=1.7, ms=13)
    _arrow(ax, 10.12, 2.15, 10.38, 2.15, color=INK, lw=1.7, ms=13)

    # Stage 1 content
    im3 = _load_crop(stills_dir / "bread_selection_f528.png")
    _place_img(ax, im3, 0.36, 2.58, 2.58, 0.78, ec=MUTED, lw=0.9, fallback_text="3-Camera RGB")
    ax.text(1.65, 2.43, "3-Camera RGB (2 Ext. + Wrist)", fontsize=7.0, fontweight="bold", color=INK, ha="center", va="center")

    _rbox(ax, 0.36, 1.56, 2.58, 0.72, fc=WHITE, ec=FAINT, lw=0.9, pad=0.02)
    ax.text(1.65, 2.07, "148-D Policy-Invariant State", fontsize=7.4, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(1.65, 1.77, "4-step causal EEF, gripper, base\n& executed action deltas (black-box)", fontsize=6.5, color=MUTED, ha="center", va="center")

    _rbox(ax, 0.36, 0.76, 2.58, 0.66, fc=WHITE, ec=FAINT, lw=0.9, pad=0.02)
    ax.text(1.65, 1.24, "Auto LLM Task Graph (1×/task)", fontsize=7.3, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(1.65, 0.96, "Atomic goal questions $\\{q_1 \\dots q_K\\}$\n+ observable non-grasp routing", fontsize=6.4, color=MUTED, ha="center", va="center")

    # Stage 2 content (Dual decoupled streams)
    _rbox(ax, 3.60, 2.18, 2.78, 1.18, fc=WHITE, ec=C_TEAL, lw=1.1, pad=0.02)
    ax.text(4.99, 3.16, "Frozen Zero-Shot VLM", fontsize=8.0, fontweight="bold", color=C_TEAL, ha="center", va="center")
    ax.text(4.99, 2.84, "Qwen3-VL / Qwen2.5-VL / InternVL3\nLogit margin $\\ell_k(t) = z_{\\mathrm{yes}} - z_{\\mathrm{no}}$", fontsize=6.6, color=INK, ha="center", va="center")
    ax.text(4.99, 2.38, "stride = 2 (1.6 s) · 2.1–3.3% H100 cycle", fontsize=6.4, fontweight="bold", color=C_TEAL, ha="center", va="center")

    _rbox(ax, 3.60, 0.80, 2.78, 1.18, fc=WHITE, ec=C_OURS, lw=1.1, pad=0.02)
    ax.text(4.99, 1.78, "Universal Grasp MLP-128", fontsize=8.0, fontweight="bold", color=C_OURS, ha="center", va="center")
    ax.text(4.99, 1.46, "Pure NumPy · 0.24 ms / chunk\nTrained once on XR-1 Train-10 only", fontsize=6.6, color=INK, ha="center", va="center")
    ax.text(4.99, 1.00, "0.944 unseen tasks · 0.961 cross-VLA", fontsize=6.5, fontweight="bold", color=C_OURS, ha="center", va="center")

    # Stage 3 content (4 clocks + split conformal)
    cues = [
        ("$c_G$: Elapsed Time", "Fraction of episode horizon $t / H$", C_GRAY),
        ("$c_S$: Stage Duration", "Time in current (verified, grasp) stage", C_OURS),
        ("$c_M$: Missing Effect", "Post-release stall w/o new target ✓", C_AMBER),
        ("$c_L$: Lost Effect", "Previously verified target regressed", C_FAIL),
    ]
    for ci, (cname, cdesc, ccol) in enumerate(cues):
        cy = 3.12 - ci * 0.46
        _rbox(ax, 7.04, cy - 0.16, 2.88, 0.36, fc=WHITE, ec=ccol, lw=0.95, pad=0.015)
        ax.text(7.14, cy + 0.06, cname, fontsize=7.0, fontweight="bold", color=ccol, va="center")
        ax.text(7.14, cy - 0.08, cdesc, fontsize=6.1, color=MUTED, va="center")

    _rbox(ax, 7.04, 0.76, 2.88, 0.68, fc=WHITE, ec=C_PURPLE, lw=1.1, pad=0.02)
    ax.text(8.48, 1.24, "Split-Conformal Cutoff $\\hat{q}_\\alpha$", fontsize=7.5, fontweight="bold", color=C_PURPLE, ha="center", va="center")
    ax.text(8.48, 0.94, "$N_{\\mathrm{cal}}$ unlabeled successes (0 fails!)\nAlarm if $\\max_c z_c(t) > \\hat{q}_\\alpha$ (FPR $\\leq \\alpha$)", fontsize=6.3, color=INK, ha="center", va="center")

    # Stage 4 content (Test-2 Gate + Soft Recovery vs Reset)
    _rbox(ax, 10.58, 2.66, 2.66, 0.68, fc=WHITE, ec=C_TEAL, lw=1.1, pad=0.02)
    ax.text(11.91, 3.14, "Test-2 Visual Recovery Gate", fontsize=7.5, fontweight="bold", color=C_TEAL, ha="center", va="center")
    ax.text(11.91, 2.84, "Is causal $\\Delta\\ell_{\\mathrm{VLM}}$ rising in 96-step\ngrace window?  (11/11 matched pairs)", fontsize=6.3, color=INK, ha="center", va="center")

    _arrow(ax, 11.20, 2.62, 11.20, 2.34, color=C_ORACLE, lw=1.2, ms=9)
    _arrow(ax, 12.60, 2.62, 12.60, 2.34, color=C_FAIL, lw=1.2, ms=9)
    ax.text(11.08, 2.48, "Yes", fontsize=6.4, fontweight="bold", color=C_ORACLE, ha="right", va="center")
    ax.text(12.70, 2.48, "No", fontsize=6.4, fontweight="bold", color=C_FAIL, ha="left", va="center")

    _rbox(ax, 10.58, 1.76, 1.24, 0.54, fc=C_ORACLE_BG, ec=C_ORACLE, lw=1.0, pad=0.02)
    ax.text(11.20, 2.11, "Defer Abort", fontsize=7.1, fontweight="bold", color=C_ORACLE, ha="center", va="center")
    ax.text(11.20, 1.89, "Let self-corr.\nfinish", fontsize=6.1, color=INK, ha="center", va="center")

    _rbox(ax, 11.98, 1.76, 1.26, 0.54, fc=C_AMBER_BG, ec=C_AMBER, lw=1.0, pad=0.02)
    ax.text(12.61, 2.11, "In-Place Rec.", fontsize=7.1, fontweight="bold", color="#92400E", ha="center", va="center")
    ax.text(12.61, 1.89, "Reprompt failed\nsubgoal $k^*$", fontsize=6.1, color=INK, ha="center", va="center")

    _arrow(ax, 12.61, 1.72, 12.61, 1.40, color=C_FAIL, lw=1.1, ls="--", ms=9)
    ax.text(12.67, 1.56, "Still stalled", fontsize=5.9, color=C_FAIL, ha="left", va="center")

    _rbox(ax, 10.58, 0.76, 2.66, 0.58, fc=C_FAIL_BG, ec=C_FAIL, lw=1.0, pad=0.02)
    ax.text(11.91, 1.16, "Fallback: Early Hard Reset", fontsize=7.3, fontweight="bold", color=C_FAIL, ha="center", va="center")
    ax.text(11.91, 0.90, "Pay reset R, retry within budget B", fontsize=6.2, color=INK, ha="center", va="center")

    # Closed-loop feedback arrow along bottom back to Stage 1
    ax.plot([11.91, 11.91, 1.65], [0.62, 0.24, 0.24], color=C_TEAL, lw=1.35, ls="-", zorder=3)
    _arrow(ax, 1.65, 0.24, 1.65, 0.59, color=C_TEAL, lw=1.35, ms=11)
    ax.text(
        6.80, 0.35,
        "Closed-Loop Execution Feedback (Frozen Black-Box VLA Policy Unmodified — Receives Either Original Instruction, Focused Subgoal Prompt, or Fresh Reset)",
        fontsize=7.2, fontweight="bold", color=C_TEAL, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=WHITE, edgecolor=C_TEAL, lw=0.8),
    )

    return _save(fig, out_dir, "fig_method_overview")


# =============================================================================
# FIGURE: Method Detailed Architecture & Exact Mathematical Pipeline
# =============================================================================
def build_fig_method_detailed(data_dir: Path, out_dir: Path) -> list[str]:
    fig = plt.figure(figsize=(14.0, 6.75), facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(0, 14.0), ylim=(0, 6.75))
    ax.set_axis_off()

    ax.text(0.20, 6.52, "Detailed Pipeline: Factorized Perception, Conformal Physical Clocks, and Soft-First Recovery FSM", fontsize=11.6, fontweight="bold", color=INK, va="center")
    ax.plot([0.20, 13.80], [6.34, 6.34], color=INK, lw=1.0)

    # =========================================================================
    # ZONE A (Top-Left): Inputs & Factorized Perception Equations
    # =========================================================================
    _rbox(ax, 0.20, 3.06, 6.50, 3.12, fc=LIGHT_BG, ec=C_OURS, lw=1.2, pad=0.04)
    _rbox(ax, 0.20, 5.80, 6.50, 0.38, fc=C_OURS, ec=C_OURS, lw=0.5, pad=0.04, zorder=3)
    ax.text(0.38, 5.99, "A. Black-Box Streaming Perception (Mechanistic Dissociation: Kinematics vs. Semantics)", fontsize=8.5, fontweight="bold", color=WHITE, va="center", zorder=4)

    # Branch 1: Kinematic Grasp
    _rbox(ax, 0.36, 4.52, 2.38, 1.12, fc=WHITE, ec=C_OURS, lw=1.0, pad=0.03)
    ax.text(1.55, 5.45, "148-D Policy-Invariant State", fontsize=7.6, fontweight="bold", color=C_OURS, ha="center", va="center")
    ax.text(
        1.55, 4.96,
        r"$x_t^{\mathrm{inv}} = [\mathbf{s}_{t-3:t}^{\mathrm{eef,grip,base}},\ \Delta \mathbf{a}_{t-16:t}^{\mathrm{exec}}]$"
        "\nCausal 4-step history + 0.8 s\nexecuted actions (no wrist RGB)",
        fontsize=6.5, color=INK, ha="center", va="center",
    )

    _arrow(ax, 2.80, 5.08, 3.16, 5.08, color=C_OURS, lw=1.3)

    _rbox(ax, 3.22, 4.52, 3.30, 1.12, fc=C_OURS_BG, ec=C_OURS, lw=1.0, pad=0.03)
    ax.text(4.87, 5.45, "Universal Grasp MLP-128 (0.24 ms)", fontsize=7.6, fontweight="bold", color=C_OURS, ha="center", va="center")
    ax.text(
        4.87, 4.96,
        r"$\hat{p}_{\mathrm{grasp}}(t) = \sigma(f_\theta(x_t^{\mathrm{inv}})) \in [0,1]$"
        "\nHysteresis grasp latch $\\hat{g}_t \\in \\{0,1\\}$\nRelease event $t_{\\mathrm{rel}}$ on $1 \\to 0$ transition",
        fontsize=6.6, color=INK, ha="center", va="center",
    )

    # Branch 2: Zero-Shot VLM Destination Verifier
    _rbox(ax, 0.36, 3.22, 2.38, 1.14, fc=WHITE, ec=C_TEAL, lw=1.0, pad=0.03)
    ax.text(1.55, 4.18, "3-Cam Grid + Auto LLM Graph", fontsize=7.5, fontweight="bold", color=C_TEAL, ha="center", va="center")
    ax.text(
        1.55, 3.68,
        "Instruction $I \\to \\mathrm{LLM} \\to \\{q_1,\\dots,q_K\\}$\n"
        "Observable routing: $u_{\\mathrm{grasp}}(I) \\in \\{0,1\\}$\n"
        "Strict causal frame $f_t \\leq t$, stride $S{=}2$",
        fontsize=6.5, color=INK, ha="center", va="center",
    )

    _arrow(ax, 2.80, 3.79, 3.16, 3.79, color=C_TEAL, lw=1.3)

    _rbox(ax, 3.22, 3.22, 3.30, 1.14, fc=C_TEAL_BG, ec=C_TEAL, lw=1.0, pad=0.03)
    ax.text(4.87, 4.18, "Frozen Zero-Shot VLM (bfloat16)", fontsize=7.6, fontweight="bold", color=C_TEAL, ha="center", va="center")
    ax.text(
        4.87, 3.68,
        r"$\ell_k(t) = z_{\mathrm{yes}}(q_k, o_t) - z_{\mathrm{no}}(q_k, o_t)$"
        "\n"
        r"$\hat{p}_k(t) = \sigma(\ell_k(t)),\quad v_k(t) = \mathbf{1}[\hat{p}_k(t) \geq \gamma]$"
        "\nCausal ZOH between queries (16.7–26.5 ms/cyc)",
        fontsize=6.6, color=INK, ha="center", va="center",
    )

    # =========================================================================
    # ZONE B (Top-Right): 4 Conformal Physical Clocks & Calibration Math
    # =========================================================================
    _rbox(ax, 7.00, 3.06, 6.80, 3.12, fc=LIGHT_BG, ec=C_PURPLE, lw=1.2, pad=0.04)
    _rbox(ax, 7.00, 5.80, 6.80, 0.38, fc=C_PURPLE, ec=C_PURPLE, lw=0.5, pad=0.04, zorder=3)
    ax.text(7.18, 5.99, "B. Stage-Conditioned Physical Clocks & Zero-Failure Split-Conformal Calibration", fontsize=8.5, fontweight="bold", color=WHITE, va="center", zorder=4)

    _arrow(ax, 6.75, 4.62, 6.96, 4.62, color=INK, lw=1.6, ms=12)

    # 4 Explicit Clock Formula Box
    _rbox(ax, 7.16, 4.30, 6.48, 1.36, fc=WHITE, ec=C_PURPLE, lw=1.0, pad=0.03)
    ax.text(7.30, 5.49, "Four Normalized Physical-Progress Clocks (Computed Causally at Every Decision Step t):", fontsize=7.4, fontweight="bold", color=C_PURPLE, va="center")
    eqs = [
        (r"1. Elapsed horizon:   $c_G(t) = t / H$", r"2. Stage duration:    $c_S(t) = (t - t_{\mathrm{stage}}(n_v, \hat{g}_t)) / H$"),
        (r"3. Missing effect:    $c_M(t) = \frac{t - t_{\mathrm{rel}}}{H}\,\mathbf{1}[\Delta n_v{=}0 \wedge u_{\mathrm{grasp}}]$", r"4. Lost effect:         $c_L(t) = \frac{t - t_{\mathrm{lost}}}{H}\,\mathbf{1}[v_k: 1 \to 0]$"),
    ]
    for ri, (eL, eR) in enumerate(eqs):
        ey = 5.06 - ri * 0.46
        ax.text(7.32, ey, eL, fontsize=7.0, color=INK, va="center")
        ax.text(10.48, ey, eR, fontsize=7.0, color=INK, va="center")

    # Channel Alignment + Split-Conformal Calibration Box
    _rbox(ax, 7.16, 3.22, 3.12, 0.94, fc=C_PURPLE_BG, ec=C_PURPLE, lw=1.0, pad=0.03)
    ax.text(8.72, 3.98, "Channel-Aligned Risk Score", fontsize=7.3, fontweight="bold", color=C_PURPLE, ha="center", va="center")
    ax.text(
        8.72, 3.55,
        r"$z_c(t) = (c(t) - q_{0.5,c}^{\mathrm{fit}}) / \mathrm{IQR}_c^{\mathrm{fit}}$"
        "\n"
        r"$S(t) = \max_{c \in \mathcal{C}(I)}\, z_c(t)$",
        fontsize=6.9, color=INK, ha="center", va="center",
    )

    _arrow(ax, 10.33, 3.69, 10.55, 3.69, color=C_PURPLE, lw=1.3)

    _rbox(ax, 10.60, 3.22, 3.04, 0.94, fc=C_ORACLE_BG, ec=C_ORACLE, lw=1.0, pad=0.03)
    ax.text(12.12, 3.98, "Split-Conformal Cutoff (0 Fails)", fontsize=7.3, fontweight="bold", color=C_ORACLE, ha="center", va="center")
    ax.text(
        12.12, 3.55,
        r"$M_i = \max_t S^{(i)}(t),\ i=1\dots N_{\mathrm{cal}}$"
        "\n"
        r"$\hat{q}_\alpha = Q_{\lceil(1-\alpha)(N_{\mathrm{cal}}+1)\rceil/N_{\mathrm{cal}}}(\{M_i\})$",
        fontsize=6.8, color=INK, ha="center", va="center",
    )

    # Arrow from Zone B down into Zone C
    _arrow(ax, 10.40, 3.02, 10.40, 2.74, color=INK, lw=1.6, ms=12)

    # =========================================================================
    # ZONE C (Bottom Full-Width): Closed-Loop Recovery FSM (Test-2 + In-Place + Reset)
    # =========================================================================
    _rbox(ax, 0.20, 0.18, 13.60, 2.52, fc=LIGHT_BG, ec=C_TEAL, lw=1.25, pad=0.04)
    _rbox(ax, 0.20, 2.32, 13.60, 0.38, fc=C_TEAL, ec=C_TEAL, lw=0.5, pad=0.04, zorder=3)
    ax.text(0.38, 2.51, "C. Strictly Causal Test-2 Self-Correction Gate & Soft-First In-Place Subgoal Recovery FSM (Closed-Loop Budget B)", fontsize=8.5, fontweight="bold", color=WHITE, va="center", zorder=4)

    # Node 1: Threshold Trigger
    _rbox(ax, 0.38, 1.06, 2.02, 1.02, fc=WHITE, ec=C_PURPLE, lw=1.1, pad=0.03)
    ax.text(1.39, 1.88, "1. Alarm Trigger", fontsize=7.6, fontweight="bold", color=C_PURPLE, ha="center", va="center")
    ax.text(1.39, 1.44, r"$S(t) > \hat{q}_\alpha$ ?" "\nIf No → Continue\nnormal VLA step", fontsize=6.7, color=INK, ha="center", va="center")

    _arrow(ax, 2.46, 1.57, 2.84, 1.57, color=C_FAIL, lw=1.4)
    ax.text(2.65, 1.73, "Yes", fontsize=6.6, fontweight="bold", color=C_FAIL, ha="center")

    # Node 2: Test-2 Visual Recovery Gate
    _rbox(ax, 2.90, 0.92, 3.12, 1.24, fc=C_OURS_BG, ec=C_OURS, lw=1.1, pad=0.03)
    ax.text(4.46, 1.98, "2. Test-2 Visual Recovery Gate", fontsize=7.6, fontweight="bold", color=C_OURS, ha="center", va="center")
    ax.text(
        4.46, 1.42,
        r"$\Delta\ell_{\mathrm{VLM}}(t) = \max_k [\ell_k(t) - \ell_k(t - 4)]$"
        "\n"
        r"Check $\Delta\ell_{\mathrm{VLM}}(t) > d\ \wedge\ t - t_{\mathrm{alarm}} < 96$"
        "\n(Separates self-correction vs. persistent stall)",
        fontsize=6.5, color=INK, ha="center", va="center",
    )

    # Defer branch below Node 2
    _arrow(ax, 4.46, 0.88, 4.46, 0.62, color=C_ORACLE, lw=1.3, ms=10)
    ax.text(4.56, 0.76, "Yes (rising)", fontsize=6.4, fontweight="bold", color=C_ORACLE, ha="left", va="center")
    _rbox(ax, 2.90, 0.28, 3.12, 0.30, fc=C_ORACLE_BG, ec=C_ORACLE, lw=0.95, pad=0.02)
    ax.text(4.46, 0.43, "DEFER ABORT: Let VLA self-correct uninterrupted", fontsize=6.6, fontweight="bold", color=C_ORACLE, ha="center", va="center")

    # Stalled branch -> Node 3 (In-Place Subgoal Recovery)
    _arrow(ax, 6.08, 1.57, 6.50, 1.57, color=C_AMBER, lw=1.4)
    ax.text(6.29, 1.73, "No /\nExpired", fontsize=6.2, fontweight="bold", color="#92400E", ha="center")

    _rbox(ax, 6.56, 0.92, 3.56, 1.24, fc=C_AMBER_BG, ec=C_AMBER, lw=1.15, pad=0.03)
    ax.text(8.34, 1.98, "3. Soft In-Place Subgoal Reprompt (Preserve State)", fontsize=7.4, fontweight="bold", color="#92400E", ha="center", va="center")
    ax.text(
        8.34, 1.42,
        "Identify first unverified subgoal $k^*$ (if prior latched)\n"
        "Inject focused prompt $I_{k^*}$ to frozen VLA (no reset!)\n"
        "ZOH-guarded exit: 2 distinct VLM frames w/ $\\hat{p}_{k^*}{\\geq}0.65$,\n"
        "$\\neg\\hat{g}_t$, and $\\Delta t_{\\mathrm{rep}} \\geq 96$ steps",
        fontsize=6.3, color=INK, ha="center", va="center",
    )

    # Verified branch below Node 3
    _arrow(ax, 8.34, 0.88, 8.34, 0.62, color=C_TEAL, lw=1.3, ms=10)
    ax.text(8.44, 0.76, "Verified ✓", fontsize=6.4, fontweight="bold", color=C_TEAL, ha="left", va="center")
    _rbox(ax, 6.56, 0.28, 3.56, 0.30, fc=C_TEAL_BG, ec=C_TEAL, lw=0.95, pad=0.02)
    ax.text(8.34, 0.43, "SUBGOAL RESCUED: Restore full instruction I & continue", fontsize=6.5, fontweight="bold", color=C_TEAL, ha="center", va="center")

    # Fallback branch -> Node 4 (Hard Reset)
    _arrow(ax, 10.18, 1.57, 10.88, 1.57, color=C_FAIL, lw=1.4)
    ax.text(10.53, 1.79, "Timeout /\nNo prior", fontsize=6.0, fontweight="bold", color=C_FAIL, ha="center", va="center")

    _rbox(ax, 10.94, 0.92, 2.68, 1.24, fc=C_FAIL_BG, ec=C_FAIL, lw=1.15, pad=0.03)
    ax.text(12.28, 1.98, "4. Fallback Early Reset", fontsize=7.6, fontweight="bold", color=C_FAIL, ha="center", va="center")
    ax.text(
        12.28, 1.42,
        "Abort dead-end attempt early\n"
        "Pay physical reset cost $R$\n"
        "Launch fresh retry if\n"
        "remaining budget $B_{\\mathrm{rem}} > 0$",
        fontsize=6.5, color=INK, ha="center", va="center",
    )

    # Exact closed-loop objective note under Node 4
    _rbox(ax, 10.94, 0.28, 2.68, 0.30, fc=WHITE, ec=FAINT, lw=0.9, pad=0.02)
    ax.text(12.28, 0.43, r"Renewal TP $= \mathbb{E}[Y]/\mathbb{E}[L{+}R]$", fontsize=6.6, fontweight="bold", color=INK, ha="center", va="center")

    return _save(fig, out_dir, "fig_method_detailed")


def generate_all_concept_and_method_figures(data_dir: Path, out_dir: Path) -> dict[str, list[str]]:
    _configure_style()
    fig_dir = out_dir / "figures"
    generated = {
        "fig0a_eyecatch_motionstream": build_fig0a_eyecatch_motionstream(data_dir, fig_dir),
        "fig0b_eyecatch_hideandseek": build_fig0b_eyecatch_hideandseek(data_dir, fig_dir),
        "fig0c_eyecatch_original": build_fig0c_eyecatch_original(data_dir, fig_dir),
        "fig_motivation_terminal_label_flaw": build_fig_motivation_terminal_label_flaw(data_dir, fig_dir),
        "fig_method_overview": build_fig_method_overview(data_dir, fig_dir),
        "fig_method_detailed": build_fig_method_detailed(data_dir, fig_dir),
    }
    print(f"Generated {len(generated)} conceptual/method vector figures (PDF/SVG/PNG) -> {fig_dir}")
    return generated


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    report_dir = Path(__file__).resolve().parents[2] / "reports" / "paper_physical_monitor"
    parser.add_argument("--data-dir", type=Path, default=report_dir / "data")
    parser.add_argument("--out-dir", type=Path, default=report_dir)
    args = parser.parse_args(argv)
    generate_all_concept_and_method_figures(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
