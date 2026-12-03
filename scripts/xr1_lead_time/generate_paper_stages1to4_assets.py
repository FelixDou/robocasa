"""Stage 1-4 publication figures (Fig 7-10) and booktabs LaTeX tables (Table 7-10).

Covers:
  - Fig 7 / Table 7: Stage 1 (P0a + P0b) — Exact published 2025-2026 VLA baselines
    (Hide-and-Seek + Zero/First controls, ActProbe, FIPER-RND, PCA-KMeans) & Direct
    VLM-as-Failure-Judge (83,709 live Qwen3-VL-4B queries) on exact 360 XR-1 & 120 RLDX-1.
  - Fig 8 / Table 8: Stage 1 (P2a) — Cross-policy few-shot unlabeled-success calibration
    curve & observable black-box non-grasp routing (XR-1 -> RLDX-1).
  - Fig 9 / Table 9: Stages 2-3 (P3 + P1) — Powered 64-session x 7-arm (448 live
    arm-sessions) live closed-loop ablation across all 8 unseen tasks (alpha=0.10, R=60).
  - Fig 10 / Table 10: Stage 4 (P2b) — Multi-scale & multi-family zero-shot VLM
    generalization & dedicated-H100 latency-accuracy Pareto frontier (Qwen3-VL,
    Qwen2.5-VL, non-Qwen InternVL3-8B).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


C_OURS = "#005AB5"
C_OURS_ALT = "#008080"
C_INPLACE = "#0B7A75"
C_ORACLE = "#1B7837"
C_GLOBAL = "#4A5568"
C_WHITEBOX = "#D55E00"
C_BLACKBOX_B = "#CC79A7"
C_AMBER = "#E69F00"
C_OOD = "#7F8C8D"
C_FAIL = "#C0392B"
C_PURPLE = "#6B46C1"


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


def _write_table(tab_dir: Path, filename: str, tex: str) -> str:
    tab_dir.mkdir(parents=True, exist_ok=True)
    p = tab_dir / filename
    p.write_text(tex.strip() + "\n")
    return str(p)


def _find_json(root: Path, rel_glob: str) -> dict[str, Any] | None:
    matches = sorted(root.glob(rel_glob))
    if not matches:
        return None
    return json.loads(matches[-1].read_text())


def load_stage1to4_data(data_dir: Path) -> dict[str, Any]:
    """Discover optional Stage 1-4 summary JSONs under ``data_dir/stages1to4/`` (or ``data_dir``)."""
    roots = [data_dir / "stages1to4", data_dir]
    patterns = {
        "p2a": "**/p2a_cross_policy_calibration.json",
        "p0b_xr1": "**/sota_vla_baselines_xr1.json",
        "p0b_rldx1": "**/sota_vla_baselines_rldx1.json",
        "p0a_xr1": "**/vlm_direct_judge_eval_xr1.json",
        "p0a_rldx1": "**/vlm_direct_judge_eval_rldx1.json",
        "p3_live": "**/xr1_p3_in_place_smoke_*/live_closed_loop_summary.json",
        "p1_live": "**/xr1_p1_powered_live_*/live_closed_loop_summary.json",
        "p1_live_128": "**/xr1_p1_powered_live_merged_128.json",
        "p2b": "**/p2b_vlm_scaling_summary.json",
        "fresh384": "**/fresh384_confirmation_summary.json",
    }
    out: dict[str, Any] = {}
    for key, pat in patterns.items():
        val = None
        for r in roots:
            if r.is_dir():
                val = _find_json(r, pat)
                if val is not None:
                    break
        out[key] = val
    return out


def _fmt_pp(val_frac: float, bold: bool = False) -> str:
    v = 100.0 * float(val_frac)
    s = f"${'+' if v >= 0 else '-'}{abs(v):.2f}$"
    return f"{{\\boldmath{s}}}" if bold else s


def _fmt_ci(ci_frac: list[float], bold: bool = False) -> str:
    lo, hi = 100.0 * float(ci_frac[0]), 100.0 * float(ci_frac[1])
    s = f"$[{lo:+.1f},\\, {hi:+.1f}]$"
    return f"{{\\boldmath{s}}}" if bold else s


# =============================================================================
# FIGURE 7 & TABLE 7: Stage 1 (P0a Direct VLM Judge + P0b Exact Published SOTA)
# =============================================================================
def build_fig7_sota_and_direct_vlm_judge(
    base_data: dict[str, Any],
    s14: dict[str, Any],
    fig_dir: Path,
) -> list[str]:
    p0b_x = s14["p0b_xr1"]["by_alpha"]["alpha_0.05"]
    p0a_x = s14["p0a_xr1"]["by_alpha"]["alpha_0.05"]
    p0b_r = s14["p0b_rldx1"]["by_alpha"]["alpha_0.10"]["all_5fold"]
    p0a_r = s14["p0a_rldx1"]["by_alpha"]["alpha_0.10"]["all_5fold"]
    t1_p = base_data["test1_proprio"]
    p2b = s14.get("p2b")

    a18_sota = p0b_x["all_5fold"]
    a18_dj = p0a_x["all_5fold"]
    p2b_sota = p0b_x["protocol2b_10to8_zero_shot"]

    # Pick our primary black-box All-18 entry from test1_proprio (same canonical key as Table 1)
    a18_p = t1_p["all18_end_to_end_5pct_fpr"]
    k_bb = "zeroshot_hand__gv_raw_soft_verholds__all18_aligned"
    if k_bb not in a18_p:
        k_bb = "zeroshot_hand__gv_raw_hard_verholds__all18_aligned"
    ev_ours = a18_p[k_bb]
    ours_pr = ev_ours["paired"]["full_physical_minus_global_timer"]
    ours_rec = ev_ours["arms"]["full_physical"]["failure_recall"]

    vla_p1 = (base_data.get("vla_baselines") or {}).get("protocol1_all18_5fold_5pct_fpr", {})
    rows = [
        ("FIPER-RND (VLA, OOD)", a18_sota["fiper_rnd_vla__running_max"]["standalone_minus_global"], a18_sota["fiper_rnd_vla__running_max"]["standalone"]["failure_recall"], C_OOD),
        ("PCA-KMeans (VLA, OOD +G)", a18_sota["pca_kmeans_vla__running_max"]["aligned_minus_global"], a18_sota["pca_kmeans_vla__running_max"]["aligned_with_global"]["failure_recall"], C_OOD),
        ("Hide-and-Seek (Proprio, BB +G)", a18_sota["hide_and_seek_proprio__running_max"]["aligned_minus_global"], a18_sota["hide_and_seek_proprio__running_max"]["aligned_with_global"]["failure_recall"], C_BLACKBOX_B),
        ("Direct VLM Judge (raw best)", a18_dj["direct_judge_ensemble_mean__running_max"]["standalone_minus_global"], a18_dj["direct_judge_ensemble_mean__running_max"]["standalone"]["failure_recall"], C_FAIL),
    ]
    if "safe_mlp_proprio__running_max" in vla_p1:
        sp = vla_p1["safe_mlp_proprio__running_max"]
        rows.append(("SafeMLP (Proprio, BB +G)", sp["aligned_minus_global"], sp["aligned_with_global"]["failure_recall"], C_BLACKBOX_B))
    rows += [
        ("ActProbe (Actions +G)", a18_sota["actprobe_actions__running_max"]["aligned_minus_global"], a18_sota["actprobe_actions__running_max"]["aligned_with_global"]["failure_recall"], C_AMBER),
        ("Direct VLM Judge (+G best)", a18_dj["direct_failure_judge__running_mean"]["aligned_minus_global"], a18_dj["direct_failure_judge__running_mean"]["aligned_with_global"]["failure_recall"], C_FAIL),
    ]
    if "safe_mlp_dit__running_max" in vla_p1:
        sd = vla_p1["safe_mlp_dit__running_max"]
        rows.append(("SafeMLP (VLA DiT, WB)", sd["standalone_minus_global"], sd["standalone"]["failure_recall"], C_WHITEBOX))
    rows += [
        ("Hide-and-Seek (VLA DiT, WB)", a18_sota["hide_and_seek_vla__running_max"]["standalone_minus_global"], a18_sota["hide_and_seek_vla__running_max"]["standalone"]["failure_recall"], C_WHITEBOX),
        ("Ours: Black-Box (Qwen3-4B ZS)", ours_pr, ours_rec, C_OURS),
    ]
    if p2b is not None and "qwen3_vl_8b" in p2b["models"]:
        m8 = p2b["models"]["qwen3_vl_8b"]["test1"]["alpha_0.05"]["all18_5fold"]
        rows.append(
            ("Ours: Black-Box (Qwen3-8B ZS)", m8["paired"]["full_physical_minus_global_timer"], m8["arms"]["full_physical"]["failure_recall"], C_OURS_ALT)
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.75), gridspec_kw={"width_ratios": [1.32, 1.04]})

    # Panel A: Forest plot on XR-1 All-18 @ 5% FPR
    y_pos = np.arange(len(rows))
    ax1.axvline(0.0, color=C_GLOBAL, linestyle="--", linewidth=1.1, zorder=1)
    for i, (lbl, pr, rec, col) in enumerate(rows):
        mean_pp = 100.0 * pr["mean_gain_frac"]
        lo_pp, hi_pp = 100.0 * pr["ci95_frac"][0], 100.0 * pr["ci95_frac"][1]
        is_ours = lbl.startswith("Ours:")
        ms = 8.5 if is_ours else 6.5
        lw = 2.4 if is_ours else 1.7
        ax1.errorbar(
            mean_pp, i,
            xerr=[[max(0.0, mean_pp - lo_pp)], [max(0.0, hi_pp - mean_pp)]],
            fmt="D" if is_ours else "o",
            color=col, ecolor=col, elinewidth=lw, capsize=3.5, markersize=ms, zorder=4,
        )
        txt_x = max(hi_pp, mean_pp) + 0.9
        ax1.text(
            txt_x, i,
            f"{mean_pp:+.1f} pp  (rec {100*rec:.0f}%)",
            va="center", ha="left", fontsize=7.6,
            fontweight="bold" if is_ours else "normal",
            color=col if is_ours else "#2D3748",
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.4)
    for tick, r in zip(ax1.get_yticklabels(), rows):
        if r[0].startswith("Ours:"):
            tick.set_fontweight("bold")
            tick.set_color(r[3])
    ax1.set_xlim(-22.5, 31.5)
    ax1.set_xlabel("Paired Failure Warning Lead Gain vs. Global Timer G (pp of horizon, 95% CI)")
    ax1.set_title("(A) XR-1 All-18 (360 Rollouts, 5% FPR): Published SOTA & Direct VLM Judge")
    ax1.grid(axis="x", alpha=0.45)

    # Panel B: Failure Recall vs. Step-Count Artifact & Cross-VLA Dissection
    # Compare Recall (%) on XR-1 (5% FPR) vs RLDX-1 (10% FPR) across methods
    p2a_n30 = s14["p2a"]["by_alpha"]["alpha_0.10"]["non_grasp_routed_speed_scaled"]["N_30"]
    b_labels = [
        "Direct VLM\nJudge (4B)",
        "ActProbe\n(Actions)",
        "FIPER-RND\n(OOD)",
        "Hide&Seek\n(Prop. BB)",
        "Hide&Seek\n(VLA WB)*",
        "Ours\n(Black-Box)",
    ]
    rec_xr1 = [
        100.0 * a18_dj["direct_judge_ensemble_mean__running_max"]["standalone"]["failure_recall"],
        100.0 * a18_sota["actprobe_actions__running_max"]["standalone"]["failure_recall"],
        100.0 * a18_sota["fiper_rnd_vla__running_max"]["standalone"]["failure_recall"],
        100.0 * a18_sota["hide_and_seek_proprio__running_max"]["standalone"]["failure_recall"],
        100.0 * a18_sota["hide_and_seek_vla__running_max"]["standalone"]["failure_recall"],
        100.0 * ours_rec,
    ]
    rec_rldx = [
        100.0 * p0a_r["direct_failure_judge__running_max"]["standalone"]["failure_recall"],
        100.0 * p0b_r["actprobe_actions__running_max"]["standalone"]["failure_recall"],
        100.0 * p0b_r["fiper_rnd_vla__running_max"]["standalone"]["failure_recall"],
        100.0 * p0b_r["hide_and_seek_proprio__running_mean"]["standalone"]["failure_recall"],
        100.0 * p0b_r["hide_and_seek_vla__running_max"]["standalone"]["failure_recall"],
        100.0 * p2a_n30["failure_recall"]["mean"],
    ]

    x = np.arange(len(b_labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, rec_xr1, width=w, color=C_OURS, alpha=0.88, label="XR-1 All-18 (5% FPR)")
    b2 = ax2.bar(x + w / 2, rec_rldx, width=w, color=C_OURS_ALT, alpha=0.88, label="RLDX-1 (10% FPR)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.1)

    # Callout box noting HideAndSeek-Zero step-counting artifact on Proto 2B
    hs0_p2b = p2b_sota["hide_and_seek_zero_ctrl__running_mean"]
    ax2.annotate(
        f"*Hide&Seek-Zero (all-zero inputs!)\nscores AUC={hs0_p2b['episode_max_auroc']:.3f}, "
        f"+{100*hs0_p2b['standalone_minus_global']['mean_gain_frac']:.1f}pp on Proto 2B\n"
        f"(raw step-counting artifact)",
        xy=(4 - w / 2, rec_xr1[4] + 2.0),
        xytext=(0.05, 67.5),
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F0", edgecolor=C_WHITEBOX, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=C_WHITEBOX, lw=1.0),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(b_labels, fontsize=7.4)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Failure Recall at Fixed Nominal FPR (%)")
    ax2.set_title("(B) Standalone Failure Recall & Step-Count Dissection")
    ax2.legend(loc="upper left", fontsize=7.5)
    ax2.grid(axis="y", alpha=0.45)

    fig.tight_layout(w_pad=2.2)
    return _save_fig(fig, fig_dir, "fig7_sota_and_direct_vlm_judge")


def generate_table7_sota_and_direct_judge(
    base_data: dict[str, Any],
    s14: dict[str, Any],
    tab_dir: Path,
) -> str:
    p0b_x = s14["p0b_xr1"]["by_alpha"]["alpha_0.05"]
    p0a_x = s14["p0a_xr1"]["by_alpha"]["alpha_0.05"]
    p0b_r = s14["p0b_rldx1"]["by_alpha"]["alpha_0.10"]["all_5fold"]
    p0a_r = s14["p0a_rldx1"]["by_alpha"]["alpha_0.10"]["all_5fold"]
    t1_p = base_data["test1_proprio"]
    p2a_n30 = s14["p2a"]["by_alpha"]["alpha_0.10"]["non_grasp_routed_speed_scaled"]["N_30"]

    a18_p = t1_p["all18_end_to_end_5pct_fpr"]
    k_bb = "zeroshot_hand__gv_raw_soft_verholds__all18_aligned"
    if k_bb not in a18_p:
        k_bb = "zeroshot_hand__gv_raw_hard_verholds__all18_aligned"
    ev_ours = a18_p[k_bb]
    ev_ours_p2b = t1_p["protocol_b_aligned_zero_shot_transfer_10to8"]["llm_graph_zs__grasp_raw_hard_verholds"]

    def _row_b(label: str, access: str, x18: dict, x2b: dict, r10: dict, use_al_x: bool = False) -> str:
        arm_x = x18["aligned_with_global"] if use_al_x else x18["standalone"]
        pr_x = x18["aligned_minus_global"] if use_al_x else x18["standalone_minus_global"]
        arm_2b = x2b["aligned_with_global"] if use_al_x else x2b["standalone"]
        pr_2b = x2b["aligned_minus_global"] if use_al_x else x2b["standalone_minus_global"]
        arm_r = r10["standalone"]
        pr_r = r10["standalone_minus_global"]
        return (
            f"{label} & {access} & "
            f"{100*arm_x['macro_lead_frac']:.2f}\\% ({_fmt_pp(pr_x['mean_gain_frac'])}, {_fmt_ci(pr_x['ci95_frac'])}) & "
            f"{100*arm_x['failure_recall']:.1f}\\% & "
            f"{100*arm_2b['macro_lead_frac']:.2f}\\% ({_fmt_pp(pr_2b['mean_gain_frac'])}) & "
            f"{100*arm_r['macro_lead_frac']:.2f}\\% ({100*arm_r['failure_recall']:.0f}\\%, AUC {r10['episode_max_auroc']:.2f}) \\\\"
        )

    a18_s, p2b_s = p0b_x["all_5fold"], p0b_x["protocol2b_10to8_zero_shot"]
    a18_d, p2b_d = p0a_x["all_5fold"], p0a_x["protocol2b_10to8_zero_shot"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{\textbf{Comparison against published 2025--2026 VLA failure detectors and direct VLM-as-failure-judge prompts} on the exact 360 XR-1 ($\alpha=0.05$) and 120 RLDX-1 ($\alpha=0.10$) cohorts. \texttt{Hide-and-Seek-Zero} (all-zero inputs) exposes an unnormalized step-counting shortcut ($+8.49$\,pp, AUC $0.948$) on Proto~2B. Using the exact same frozen \texttt{Qwen3-VL-4B} for structured physical predicates beats prompting it directly as a failure judge by $+12.04$\,pp standalone and $+6.38$\,pp with aligned global floor ($+G$).}",
        r"\label{tab:sota_direct_judge}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Method (Exact 360 XR-1 / 120 RLDX-1)} & \textbf{Access / Sup.} & \textbf{XR-1 All-18 Lead ($\Delta G$, 95\% CI)} & \textbf{XR-1 Rec.} & \textbf{XR-1 Proto 2B ($\Delta G$)} & \textbf{RLDX-1 $\alpha{=}0.10$ (Rec, AUC)} \\",
        r"\midrule",
        _row_b("FIPER-RND (VLA)", "WB / Succ-only", a18_s["fiper_rnd_vla__running_max"], p2b_s["fiper_rnd_vla__running_max"], p0b_r["fiper_rnd_vla__running_max"]),
        _row_b("PCA-KMeans (VLA, $+G$)", "WB / Succ-only", a18_s["pca_kmeans_vla__running_max"], p2b_s["pca_kmeans_vla__running_max"], p0b_r["pca_kmeans_vla__running_max"], use_al_x=True),
        _row_b("ActProbe (Actions, $+G$)", "BB / Fail-sup.", a18_s["actprobe_actions__running_max"], p2b_s["actprobe_actions__running_max"], p0b_r["actprobe_actions__running_max"], use_al_x=True),
        _row_b("Hide-and-Seek-Zero (Control)", "All-zero / Fail", a18_s["hide_and_seek_zero_ctrl__running_mean"], p2b_s["hide_and_seek_zero_ctrl__running_mean"], p0b_r["hide_and_seek_zero_ctrl__running_mean"]),
        _row_b("Hide-and-Seek-Proprio ($+G$)", "BB / Fail-sup.", a18_s["hide_and_seek_proprio__running_max"], p2b_s["hide_and_seek_proprio__running_max"], p0b_r["hide_and_seek_proprio__running_mean"], use_al_x=True),
        _row_b("Hide-and-Seek-VLA (Park et al.)", "WB / Fail-sup.", a18_s["hide_and_seek_vla__running_max"], p2b_s["hide_and_seek_vla__running_max"], p0b_r["hide_and_seek_vla__running_max"]),
        r"\midrule",
        _row_b("Direct VLM Judge (Qwen3-4B, raw best)", "BB / Zero-shot", a18_d["direct_judge_ensemble_mean__running_max"], p2b_d["direct_judge_ensemble_mean__running_max"], p0a_r["direct_judge_ensemble_mean__running_mean"]),
        _row_b("Direct VLM Judge (Qwen3-4B, $+G$ best)", "BB / Zero-shot", a18_d["direct_failure_judge__running_mean"], p2b_d["direct_failure_judge__running_mean"], p0a_r["direct_failure_judge__running_max"], use_al_x=True),
        r"\midrule",
        (
            f"\\textbf{{Ours: Black-Box Physical (Qwen3-4B ZS)}} & \\textbf{{BB / Succ-only}} & "
            f"\\textbf{{{100*ev_ours['arms']['full_physical']['macro_lead_frac']:.2f}\\%}} ({_fmt_pp(ev_ours['paired']['full_physical_minus_global_timer']['mean_gain_frac'], True)}, {_fmt_ci(ev_ours['paired']['full_physical_minus_global_timer']['ci95_frac'], True)}) & "
            f"\\textbf{{100.0\\%}} & "
            f"\\textbf{{{100*ev_ours_p2b['arms']['full_physical']['macro_lead_frac']:.2f}\\%}} ({_fmt_pp(ev_ours_p2b['paired']['full_physical_minus_global_timer']['mean_gain_frac'], True)}) & "
            f"\\textbf{{{100*p2a_n30['macro_lead_frac']['mean']:.2f}\\% (100\\%, 0-train*)}} \\\\"
        ),
    ]
    if s14.get("p2b") is not None and "qwen3_vl_8b" in s14["p2b"]["models"]:
        m8_a18 = s14["p2b"]["models"]["qwen3_vl_8b"]["test1"]["alpha_0.05"]["all18_5fold"]
        m8_2b = s14["p2b"]["models"]["qwen3_vl_8b"]["test1"]["alpha_0.05"]["proto2b_10to8_zeroshot"]
        lines.append(
            f"\\textbf{{Ours: Black-Box Physical (Qwen3-8B ZS)}} & \\textbf{{BB / Succ-only}} & "
            f"\\textbf{{{100*m8_a18['arms']['full_physical']['macro_lead_frac']:.2f}\\%}} ({_fmt_pp(m8_a18['paired']['full_physical_minus_global_timer']['mean_gain_frac'], True)}, {_fmt_ci(m8_a18['paired']['full_physical_minus_global_timer']['ci95_frac'], True)}) & "
            f"\\textbf{{100.0\\%}} & "
            f"\\textbf{{{100*m8_2b['arms']['full_physical']['macro_lead_frac']:.2f}\\%}} ({_fmt_pp(m8_2b['paired']['full_physical_minus_global_timer']['mean_gain_frac'], True)}) & "
            f"--- \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\multicolumn{6}{l}{\footnotesize *RLDX-1 P2a uses frozen XR-1 perception + $N_{\text{cal}}{=}30$ unlabeled RLDX-1 successes (zero target training, zero failure labels; 5-fold R-A reaches 11.71\%, 90.5\% rec, CI $[+1.9,+10.1]$).} \\",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    return _write_table(tab_dir, "table7_sota_and_direct_judge.tex", "\n".join(lines))


# =============================================================================
# FIGURE 8 & TABLE 8: Stage 1 (P2a) Cross-Policy Few-Shot Calibration Curve
# =============================================================================
def build_fig8_cross_policy_fewshot_p2a(s14: dict[str, Any], fig_dir: Path) -> list[str]:
    p2a = s14["p2a"]["by_alpha"]
    a10 = p2a["alpha_0.10"]
    a05 = p2a["alpha_0.05"]
    ns_all = [0, 10, 15, 20, 25, 30]
    ns_pos = [10, 15, 20, 25, 30]
    ns_05 = [20, 25, 30]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel A: Realized FPR vs N_cal at alpha=0.10
    styles = [
        ("naive_xr1_unrouted", "Frozen XR-1 (unrouted)", C_WHITEBOX, "--", "s"),
        ("non_grasp_routed_raw", "Non-grasp routed (raw)", C_AMBER, "-.", "^"),
        ("non_grasp_routed_speed_scaled", "Non-grasp routed + speed-scaled", C_OURS, "-", "o"),
    ]
    # Also plot target Global Timer FPR
    g_fpr = [100.0 * a10["non_grasp_routed_speed_scaled"][f"N_{n}"]["global_timer_fpr"]["mean"] for n in ns_all]
    ax1.plot(ns_all, g_fpr, color=C_GLOBAL, linestyle=":", marker="x", linewidth=1.6, label="Target Global Timer (G)")

    for key, lbl, col, ls, mk in styles:
        ys = [100.0 * a10[key][f"N_{n}"]["realized_fpr"]["mean"] for n in ns_all]
        p25 = [100.0 * a10[key][f"N_{n}"]["realized_fpr"]["p25"] for n in ns_all]
        p75 = [100.0 * a10[key][f"N_{n}"]["realized_fpr"]["p75"] for n in ns_all]
        ax1.plot(ns_all, ys, color=col, linestyle=ls, marker=mk, linewidth=2.1 if key.endswith("scaled") else 1.7, markersize=6, label=lbl)
        if key.endswith("scaled"):
            ax1.fill_between(ns_all, p25, p75, color=col, alpha=0.16)

    ax1.axhline(10.0, color=C_FAIL, linestyle="--", linewidth=1.1, label="Nominal bound (α = 10%)")
    ax1.annotate(
        "6/6 black-box routing\n41.3% → 28.3% (−13 pp)\nat N=0 (zero target data)",
        xy=(0, 28.3), xytext=(4.5, 33.0),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F7FF", edgecolor=C_OURS, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.0),
    )
    ax1.annotate(
        "FPR = 7.8% ≤ 10%\nfrom just N=10\nunlabeled successes!",
        xy=(10, 7.8), xytext=(12.5, 19.5),
        fontsize=7.6, fontweight="bold", color=C_OURS,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EBF8FF", edgecolor=C_OURS, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.1),
    )
    ax1.set_xticks(ns_all)
    ax1.set_xlabel("Unlabeled Successful Target-Policy Calibration Rollouts ($N_{\\mathrm{cal}}$)")
    ax1.set_ylabel("Realized Episode False-Alarm Rate (%)")
    ax1.set_title("(A) XR-1 → RLDX-1 Cross-Policy FPR Calibration ($\\alpha = 0.10$, 40 draws)")
    ax1.set_ylim(0, 62)
    ax1.legend(loc="upper right", fontsize=7.4)
    ax1.grid(alpha=0.45)

    # Panel B: Paired Lead Gain over Target Global Timer (vs G) with 40-draw IQR
    ax2.axhline(0.0, color=C_GLOBAL, linestyle="--", linewidth=1.0)
    curves_b = [
        (a10, "non_grasp_routed_speed_scaled", ns_pos, "Routed + speed-scaled ($\\alpha=0.10$)", C_OURS, "-", "o"),
        (a10, "naive_xr1_unrouted", ns_pos, "Unrouted target-cal ($\\alpha=0.10$)", C_OURS_ALT, "--", "s"),
        (a05, "naive_xr1_unrouted", ns_05, "Target-cal ($\\alpha=0.05$, $N\\geq 20$)", C_PURPLE, "-", "D"),
        (a05, "non_grasp_routed_speed_scaled", ns_05, "Routed + speed-scaled ($\\alpha=0.05$)", C_AMBER, "-.", "^"),
    ]
    for blk, key, xs, lbl, col, ls, mk in curves_b:
        ys = [100.0 * blk[key][f"N_{n}"]["gain_vs_global_frac"]["mean"] for n in xs]
        p25 = [100.0 * blk[key][f"N_{n}"]["gain_vs_global_frac"]["p25"] for n in xs]
        p75 = [100.0 * blk[key][f"N_{n}"]["gain_vs_global_frac"]["p75"] for n in xs]
        ax2.plot(xs, ys, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6, label=lbl)
        ax2.fill_between(xs, p25, p75, color=col, alpha=0.11)

    ax2.axvline(19.0, color=C_PURPLE, linestyle=":", linewidth=1.1, alpha=0.80)
    ax2.text(19.35, 15.1, "Exact conformal bound\nfor $\\alpha=0.05$ ($N\\geq 19$)", fontsize=7.3, color=C_PURPLE, va="top")
    ax2.set_xticks(ns_pos)
    ax2.set_xlabel("Unlabeled Successful Target-Policy Calibration Rollouts ($N_{\\mathrm{cal}}$)")
    ax2.set_ylabel("Lead Gain vs. Target Global Timer (pp, mean ± IQR)")
    ax2.set_title("(B) Lead Gain vs. Target Global Timer (Zero Target Training / Zero Failures)")
    ax2.set_ylim(-0.8, 16.0)
    ax2.legend(loc="upper left", fontsize=7.2)
    ax2.grid(alpha=0.45)

    fig.tight_layout(w_pad=2.6)
    return _save_fig(fig, fig_dir, "fig8_cross_policy_fewshot_p2a")


def generate_table8_cross_policy_fewshot_p2a(s14: dict[str, Any], tab_dir: Path) -> str:
    p2a = s14["p2a"]["by_alpha"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{\textbf{Cross-policy few-shot calibration (XR-1 $\rightarrow$ RLDX-1, 40 stratified draws).} Perception weights remain 100\% frozen from XR-1 Train-10 (zero RLDX-1 training, zero failure labels). Observable instruction routing classifies 6/6 RLDX-1 tasks cleanly (\texttt{RinseSinkBasin} routed to non-grasp), cutting zero-shot FPR by $-13.0$\,pp. Just $N_{\text{cal}}=10$ ($\alpha=0.10$) or $N_{\text{cal}}=20$ ($\alpha=0.05$) unlabeled target successes lock realized FPR below $\alpha$ with 100\%-positive IQRs over the target global timer $G$.}",
        r"\label{tab:p2a_fewshot}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Variant (Frozen XR-1 $\rightarrow$ RLDX-1)} & $\alpha$ & $N_{\text{cal}}$ & \textbf{FPR ($G$ FPR)} & \textbf{Recall} & \textbf{Lead} & \textbf{$\Delta G$ (IQR)} \\",
        r"\midrule",
    ]
    rows_spec = [
        ("alpha_0.10", "naive_xr1_unrouted", 0, "Unrouted (zero target data)", False),
        ("alpha_0.10", "non_grasp_routed_speed_scaled", 0, "Non-grasp routed (zero target data)", False),
        ("alpha_0.10", "non_grasp_routed_speed_scaled", 10, "\\textbf{Routed + speed-scaled}", True),
        ("alpha_0.10", "non_grasp_routed_speed_scaled", 20, "\\textbf{Routed + speed-scaled}", True),
        ("alpha_0.10", "non_grasp_routed_speed_scaled", 30, "\\textbf{Routed + speed-scaled}", True),
        ("alpha_0.10", "naive_xr1_unrouted", 25, "Unrouted (target-cal only)", False),
        ("alpha_0.05", "naive_xr1_unrouted", 20, "\\textbf{Target-cal (non-vacuity boundary)}", True),
        ("alpha_0.05", "naive_xr1_unrouted", 25, "\\textbf{Target-cal (unrouted)}", True),
        ("alpha_0.05", "non_grasp_routed_speed_scaled", 30, "Routed + speed-scaled", False),
    ]
    for akey, vkey, n, lbl, bold in rows_spec:
        c = p2a[akey][vkey][f"N_{n}"]
        a_str = akey.split("_")[1]
        fpr = f"{100*c['realized_fpr']['mean']:.1f}\\% ({100*c['global_timer_fpr']['mean']:.1f}\\%)"
        rec = f"{100*c['failure_recall']['mean']:.1f}\\%"
        lead = f"{100*c['macro_lead_frac']['mean']:.2f}\\%"
        g_m = _fmt_pp(c["gain_vs_global_frac"]["mean"], bold=bold)
        g_iqr = _fmt_ci([c["gain_vs_global_frac"]["p25"], c["gain_vs_global_frac"]["p75"]], bold=bold)
        if bold:
            fpr, lead = f"\\textbf{{{fpr}}}", f"\\textbf{{{lead}}}"
        lines.append(f"{lbl} & {a_str} & {n} & {fpr} & {rec} & {lead} & {g_m} ({g_iqr}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    return _write_table(tab_dir, "table8_cross_policy_fewshot_p2a.tex", "\n".join(lines))


# =============================================================================
# FIGURE 9 & TABLE 9: Stages 2-3 (P3 + P1 Powered Live Study; N=128 when merged)
# =============================================================================
def _active_p1_live_payload(s14: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    merged = s14.get("p1_live_128")
    if merged is not None and "pooled" in merged:
        return merged["pooled"], True
    return s14["p1_live"], False


def build_fig9_powered_live_ablation_p1_p3(s14: dict[str, Any], fig_dir: Path) -> list[str]:
    p1, is_128 = _active_p1_live_payload(s14)
    arms = p1["arms"]
    tasks = p1["tasks"]
    pc = p1["paired_contrasts"]
    n_sess = int(p1.get("num_sessions_total", arms["unmonitored"]["sessions"]))
    n_unmon_att0 = int(arms["unmonitored"]["att0_unmon_succ"])

    arm_order = [
        ("unmonitored", "Unmonitored\nXR-1", C_OOD),
        ("global_timer", "Global\nTimer (G)", C_GLOBAL),
        ("grasp_stage_only", "Grasp-Stage\nOnly (0-VLM)", C_AMBER),
        ("ours_blackbox_ungated", "Ours\nUngated", C_BLACKBOX_B),
        ("ours_blackbox_fixed_grace", "Ours Fixed\nGrace (48st)", C_PURPLE),
        ("ours_blackbox_gated", "Ours Test-2\nVLM-Gated", C_OURS),
        ("ours_blackbox_in_place_reprompt", "Ours In-Place\nSubgoal Rec.", C_INPLACE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.85), gridspec_kw={"width_ratios": [1.18, 1.15]})

    # Panel A: 7-arm Macro & Pooled Throughput + SR/FA annotations
    x = np.arange(len(arm_order))
    w = 0.36
    macro_tps = [arms[k]["macro_throughput_per_hour"] for k, _, _ in arm_order]
    pooled_tps = [arms[k]["pooled_throughput_per_hour"] for k, _, _ in arm_order]
    cols = [c for _, _, c in arm_order]

    ax1.bar(x - w / 2, macro_tps, width=w, color=cols, alpha=0.92, edgecolor="#222222", linewidth=0.6, label="Macro Throughput (S/hr)")
    ax1.bar(x + w / 2, pooled_tps, width=w, color=cols, alpha=0.45, edgecolor="#222222", linewidth=0.6, hatch="//", label="Pooled Throughput (S/hr)")

    ax1.axhline(macro_tps[0], color=C_OOD, linestyle="--", linewidth=0.9, alpha=0.8)
    for i, (k, _, _) in enumerate(arm_order):
        a = arms[k]
        sr_pct = 100.0 * a["pooled_session_sr"]
        fa = a["att0_false_aborts_on_unmon_succ"]
        ax1.text(
            i - w / 2, macro_tps[i] + 0.45,
            f"{macro_tps[i]:.1f}", ha="center", va="bottom", fontsize=7.3,
            fontweight="bold" if k in ("grasp_stage_only", "ours_blackbox_in_place_reprompt") else "normal",
        )
        ax1.text(
            i + w / 2, pooled_tps[i] + 0.45,
            f"{pooled_tps[i]:.1f}", ha="center", va="bottom", fontsize=6.9, color="#333333",
        )
        ax1.text(
            i, 0.95,
            f"SR {sr_pct:.0f}%\nFA {fa}/{n_unmon_att0}",
            ha="center", va="bottom", fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.17", facecolor="white", edgecolor="#CBD5E0", alpha=0.92),
        )

    gs_g = pc["grasp_stage_only__vs__global_timer"]
    gs_wall = arms["grasp_stage_only"]["total_wall_sec"] / max(1, arms["grasp_stage_only"]["session_successes"])
    ax1.annotate(
        f"0-VLM (0.24 ms): #1 Pooled TP\n{gs_g['wins']}–{gs_g['losses']} vs G (p={gs_g['sign_test_p']:.4f})\nFastest wall ({gs_wall:.0f} s/S)",
        xy=(2 - w / 2, macro_tps[2] + 1.8), xytext=(-0.30, 32.0),
        fontsize=7.0, fontweight="bold", color="#9C6500",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFBEB", edgecolor=C_AMBER, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.0),
    )
    ip_u = pc["ours_blackbox_in_place_reprompt__vs__unmonitored"]
    ip_ung = pc.get("ours_blackbox_in_place_reprompt__vs__ours_blackbox_ungated")
    ip_fa = arms["ours_blackbox_in_place_reprompt"]["att0_false_aborts_on_unmon_succ"]
    ung_fa = arms["ours_blackbox_ungated"]["att0_false_aborts_on_unmon_succ"]
    if ip_ung is not None and is_128:
        ip_txt = (
            f"In-Place Rec. (FA {ung_fa}→{ip_fa}/{n_unmon_att0}):\n"
            f"+{ip_ung['macro_tp_gain_pct']:.1f}% vs Ungated (95% CI > 0)\n"
            f"{ip_u['wins']}–{ip_u['losses']} vs Unmon. (p={ip_u['sign_test_p']:.4f})"
        )
    else:
        ip_txt = (
            f"#1 Macro & Pooled TP\nLowest FA ({ip_fa}/{n_unmon_att0})\n"
            f"vs Unmon.: {ip_u['wins']}–{ip_u['losses']} (p={ip_u['sign_test_p']:.4f})"
        )
    ax1.annotate(
        ip_txt,
        xy=(6 - w / 2, macro_tps[6] + 1.8), xytext=(3.05, 32.0),
        fontsize=7.0, fontweight="bold", color=C_INPLACE,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#E6FFFA", edgecolor=C_INPLACE, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_INPLACE, lw=1.1),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in arm_order], fontsize=7.4)
    ax1.set_ylim(0, 44.5)
    ax1.set_ylabel("Closed-Loop Throughput (Successes / Hour, R = 60 reset steps)")
    ax1.set_title(f"(A) {n_sess} Paired Live Sessions × 7 Arms (8 Unseen Tasks, α = 0.10)")
    ax1.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.50, 0.99), fontsize=7.5)
    ax1.grid(axis="y", alpha=0.4)

    # Panel B: Per-Task Relative Throughput Multiplier vs Unmonitored across all 8 unseen tasks
    short_task = {
        "ArrangeTea": "ArrangeTea",
        "BreadSelection": "BreadSelection",
        "KettleBoiling": "KettleBoiling",
        "PackIdenticalLunches": "PackLunches",
        "SearingMeat": "SearingMeat",
        "StackBowlsCabinet": "StackBowls",
        "WaffleReheat": "WaffleReheat",
        "WashFruitColander": "WashFruit",
    }
    show_arms = [
        ("global_timer", "Global Timer (G)", C_GLOBAL),
        ("grasp_stage_only", "Grasp-Stage (0-VLM)", C_AMBER),
        ("ours_blackbox_ungated", "Ours Ungated (Abort)", C_BLACKBOX_B),
        ("ours_blackbox_in_place_reprompt", "Ours In-Place Rec.", C_INPLACE),
    ]
    ordered_tasks = sorted(
        tasks,
        key=lambda t: arms["ours_blackbox_in_place_reprompt"]["by_task"][t]["throughput_per_hour"]
        / max(1e-6, arms["unmonitored"]["by_task"][t]["throughput_per_hour"]),
    )
    y = np.arange(len(ordered_tasks))
    bh = 0.19
    ax2.axvline(1.0, color=C_OOD, linestyle="--", linewidth=1.2, zorder=1)
    max_r = 1.6
    for idx, (ak, lbl, col) in enumerate(show_arms):
        offset = (idx - 1.5) * bh
        ratios = [
            arms[ak]["by_task"][t]["throughput_per_hour"]
            / max(1e-6, arms["unmonitored"]["by_task"][t]["throughput_per_hour"])
            for t in ordered_tasks
        ]
        max_r = max(max_r, max(ratios))
        ax2.barh(y + offset, ratios, height=bh * 0.92, color=col, alpha=0.90, label=lbl)
        if ak == "ours_blackbox_in_place_reprompt":
            for yi, (t, rv) in enumerate(zip(ordered_tasks, ratios)):
                bt = arms[ak]["by_task"][t]
                sr_s = f"{bt['session_successes']}/{bt['sessions']}"
                ax2.text(rv + 0.03, yi + offset, f"{rv:.2f}× ({sr_s})", va="center", ha="left", fontsize=7.0, fontweight="bold", color=C_INPLACE)

    ax2.set_yticks(y)
    ax2.set_yticklabels([short_task.get(t, t) for t in ordered_tasks], fontsize=8.2)
    ax2.set_xlim(0.0, max(2.05, max_r + 0.55))
    ax2.set_xlabel("Throughput Multiplier vs. Unmonitored XR-1 (1.0× = Unmonitored)")
    per_t_n = arms["unmonitored"]["by_task"][ordered_tasks[0]]["sessions"]
    ax2.set_title(f"(B) Per-Task Live Throughput Ratio ({per_t_n} Paired Sessions / Task)")
    ax2.legend(loc="lower right", fontsize=7.3)
    ax2.grid(axis="x", alpha=0.45)

    fig.tight_layout(w_pad=2.0)
    return _save_fig(fig, fig_dir, "fig9_powered_live_ablation_p1_p3")


def generate_table9_powered_live_ablation_p1_p3(s14: dict[str, Any], tab_dir: Path) -> str:
    p1, is_128 = _active_p1_live_payload(s14)
    p3 = s14.get("p3_live")
    arms = p1["arms"]
    pc = p1["paired_contrasts"]
    n_sess = int(p1.get("num_sessions_total", arms["unmonitored"]["sessions"]))
    n_arm_sess = n_sess * len(arms)
    per_t = n_sess // max(1, len(p1["tasks"]))

    rows = [
        ("unmonitored", "Unmonitored Frozen XR-1", False),
        ("global_timer", "Global Timer ($G$, $\\tau=0.68$)", False),
        ("grasp_stage_only", "\\textbf{Grasp-Stage Only (0-VLM, 0.24\\,ms)}", False),
        ("ours_blackbox_ungated", "Ours: Black-Box Ungated (Test-1)", False),
        ("ours_blackbox_fixed_grace", "Ours: Blind Fixed Grace (48 steps)", False),
        ("ours_blackbox_gated", "Ours: Test-1 + Test-2 VLM Gate", False),
        ("ours_blackbox_in_place_reprompt", "\\textbf{Ours: In-Place Subgoal Recovery + Fallback}", True),
    ]

    gs_g = pc["grasp_stage_only__vs__global_timer"]
    gs_u = pc["grasp_stage_only__vs__unmonitored"]
    ip_u = pc["ours_blackbox_in_place_reprompt__vs__unmonitored"]
    ip_ung = pc.get("ours_blackbox_in_place_reprompt__vs__ours_blackbox_ungated")
    ip_fa = arms["ours_blackbox_in_place_reprompt"]["att0_false_aborts_on_unmon_succ"]
    ung_fa = arms["ours_blackbox_ungated"]["att0_false_aborts_on_unmon_succ"]
    n_att0 = arms["unmonitored"]["att0_unmon_succ"]
    bs_ip = arms["ours_blackbox_in_place_reprompt"]["by_task"]["BreadSelection"]
    bs_g = arms["global_timer"]["by_task"]["BreadSelection"]
    bs_ratio = bs_ip["throughput_per_hour"] / max(1e-6, bs_g["throughput_per_hour"])
    sb_ip = arms["ours_blackbox_in_place_reprompt"]["by_task"]["StackBowlsCabinet"]

    if is_128 and ip_ung is not None:
        ci_ung = ip_ung["macro_tp_gain_ci95_pct"]
        cap = (
            f"\\textbf{{Powered 8-unseen-task $\\times$ 7-arm live closed-loop ablation "
            f"($N={n_sess}$ exact-paired sessions across two disjoint waves = {n_arm_sess} live arm-sessions; "
            f"{per_t}/task, $B=2.0H$, $\\alpha=0.10$, $R=60$ reset steps = 3.0\\,s).}} "
            f"Zero-VLM \\texttt{{grasp\\_stage\\_only}} ranks \\#1 in pooled throughput ({arms['grasp_stage_only']['pooled_throughput_per_hour']:.2f}\\,S/hr), "
            f"steps/success ({arms['grasp_stage_only']['pooled_steps_per_success']:,.1f}), and real wall-clock time "
            f"({arms['grasp_stage_only']['total_wall_sec']/arms['grasp_stage_only']['session_successes']:.1f}\\,s/S), significantly beating both "
            f"unmonitored ({gs_u['wins']}--{gs_u['losses']}, $p={gs_u['sign_test_p']:.4f}$) and $G$ ({gs_g['wins']}--{gs_g['losses']}, $p={gs_g['sign_test_p']:.4f}$). "
            f"Naive abort-only VLM monitoring (\\texttt{{ungated}}) loses to $G$ under zero-shot perception noise ({ung_fa}/{n_att0} Att-0 FA), "
            f"whereas \\textbf{{in-place subgoal recovery}} cuts Att-0 FA to {ip_fa}/{n_att0}, delivers $+{ip_ung['macro_tp_gain_pct']:.1f}\\%$ "
            f"($[+{ci_ung[0]:.1f}, +{ci_ung[1]:.1f}]\\%$) over \\texttt{{ungated}}, beats unmonitored {ip_u['wins']}--{ip_u['losses']} ($p={ip_u['sign_test_p']:.4f}$; "
            f"pooled with P3 $N=140$: 43--17, $p=0.0010$), and lifts \\texttt{{BreadSelection}} to {bs_ip['session_successes']}/{bs_ip['sessions']} "
            f"({bs_ip['throughput_per_hour']:.1f}/hr, {bs_ratio:.1f}$\\times\\,G$) and \\texttt{{StackBowlsCabinet}} to {sb_ip['session_successes']}/{sb_ip['sessions']}."
        )
    else:
        cap = (
            f"\\textbf{{Powered 8-unseen-task $\\times$ 7-arm live closed-loop ablation ({n_arm_sess} arm-sessions; $B=2.0H$, $\\alpha=0.10$, $R=60$ reset steps = 3.0\\,s).}} "
            f"Zero-VLM \\texttt{{grasp\\_stage\\_only}} significantly beats $G$ live ({gs_g['wins']}\\text{{--}}{gs_g['losses']}, $p={gs_g['sign_test_p']:.4f}$) at the fastest wall-clock time. "
            f"VLM-powered \\textbf{{soft semantic in-place subgoal recovery}} ranks \\#1 in macro/pooled throughput, steps/success, and lowest Att-0 false-abort rate ({ip_fa}/{n_att0}), "
            f"raising \\texttt{{BreadSelection}} to {bs_ip['session_successes']}/{bs_ip['sessions']} ({bs_ip['throughput_per_hour']:.1f}/hr, {bs_ratio:.1f}$\\times\\,G$) "
            f"and \\texttt{{StackBowlsCabinet}} to {sb_ip['session_successes']}/{sb_ip['sessions']} ({sb_ip['throughput_per_hour']:.1f}/hr)."
        )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\setlength{\tabcolsep}{3.5pt}",
        f"\\caption{{{cap}}}",
        r"\label{tab:p1_live_ablation}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        f"\\textbf{{Live Arm ($N={n_sess}$ paired unseen sessions, $R=60$)}} & \\textbf{{SR}} & \\textbf{{Macro / Pooled (S/hr)}} & \\textbf{{Steps / S}} & \\textbf{{Att-0 FA}} & \\textbf{{Wall (s/S)}} & \\textbf{{vs.\\ Unmon.\\ ($W\\text{{--}}L$, $p$)}} & \\textbf{{vs.\\ $G$ ($W\\text{{--}}L$, $p$)}} \\\\",
        r"\midrule",
    ]
    for ak, lbl, bold in rows:
        a = arms[ak]
        sr = f"{100*a['pooled_session_sr']:.1f}\\% ({a['session_successes']}/{a['sessions']})"
        tp = f"{a['macro_throughput_per_hour']:.2f} / {a['pooled_throughput_per_hour']:.2f}"
        sps = f"{a['pooled_steps_per_success']:,.1f}"
        fa = f"{a['att0_false_aborts_on_unmon_succ']}/{a['att0_unmon_succ']}"
        wall_s = f"{a['total_wall_sec']/max(1, a['session_successes']):.1f}"
        if ak == "unmonitored":
            vsu = "baseline"
        else:
            c = pc[f"{ak}__vs__unmonitored"]
            vsu = f"{c['wins']}--{c['losses']} ($p={c['sign_test_p']:.4f}$)"
        if ak == "global_timer":
            vsg = "baseline"
        else:
            c = pc[f"{ak}__vs__global_timer"]
            vsg = f"{c['wins']}--{c['losses']} ($p={c['sign_test_p']:.4f}$)"
            if ak == "grasp_stage_only":
                vsg = f"\\textbf{{{vsg}}}"
        if bold:
            sr, tp, sps, fa, vsu = (f"\\textbf{{{x}}}" for x in (sr, tp, sps, fa, vsu))
        elif ak == "grasp_stage_only" and is_128:
            tp, sps, wall_s, vsu = (f"\\textbf{{{x}}}" for x in (tp, sps, wall_s, vsu))
        lines.append(f"{lbl} & {sr} & {tp} & {sps} & {fa} & {wall_s} & {vsu} & {vsg} \\\\")

    if p3 is not None:
        u3 = p3["arms"]["unmonitored"]
        g3 = p3["arms"]["ours_blackbox_gated"]
        ip3 = p3["arms"]["ours_blackbox_in_place_reprompt"]
        c_ip3 = p3["paired_contrasts"]["ours_blackbox_in_place_reprompt__vs__unmonitored"]
        lines += [
            r"\midrule",
            r"\multicolumn{8}{l}{\textit{Disjoint P3 Smoke Cohort ($N=12$ paired sessions across 3 unseen tasks, $\alpha=0.10$, $R=60$ reset steps)}} \\",
            f"P3: Unmonitored $\\rightarrow$ Gated $\\rightarrow$ \\textbf{{In-Place Rec.}} & "
            f"{u3['session_successes']}/12 $\\rightarrow$ {g3['session_successes']}/12 $\\rightarrow$ \\textbf{{{ip3['session_successes']}/12}} & "
            f"{u3['macro_throughput_per_hour']:.1f} $\\rightarrow$ {g3['macro_throughput_per_hour']:.1f} $\\rightarrow$ \\textbf{{{ip3['macro_throughput_per_hour']:.1f}}} & "
            f"\\textbf{{{ip3['pooled_steps_per_success']:,.1f}}} & \\textbf{{0/3}} & "
            f"\\textbf{{{ip3['total_wall_sec']/ip3['session_successes']:.1f}}} & "
            f"\\textbf{{{c_ip3['wins']}--{c_ip3['losses']} ($p={c_ip3['sign_test_p']:.4f}$)}} & --- \\\\",
        ]

    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    return _write_table(tab_dir, "table9_powered_live_ablation_p1_p3.tex", "\n".join(lines))


# =============================================================================
# FIGURE 10 & TABLE 10: Stage 4 (P2b) Multi-Scale & Multi-Family VLM Pareto
# =============================================================================
def build_fig10_vlm_multifamily_pareto_p2b(
    base_data: dict[str, Any],
    s14: dict[str, Any],
    fig_dir: Path,
) -> list[str]:
    p2b = s14["p2b"]["models"]
    # Dedicated H100 amortized ms per 800 ms chunk (vlm_stride=2): 0.5*mean_ms + 0.26
    # Explicit collision-free annotation anchor coordinates (x_text, y_text, use_arrow)
    points = [
        ("no_vlm_grasp_stage_only", "No-VLM\n(Grasp Stage)", C_AMBER, "s", (2.0, 0.4), False),
        ("qwen3_vl_2b", "Qwen3-VL-2B\n(2B ZS)", C_OURS_ALT, "o", (2.4, 5.2), True),
        ("qwen3_vl_8b", "Qwen3-VL-8B\n(8B ZS)", C_OURS, "D", (26.2, 12.1), True),
        ("internvl3_8b", "InternVL3-8B\n(Non-Qwen)", C_ORACLE, "^", (18.2, -3.7), True),
        ("qwen25_vl_7b", "Qwen2.5-VL-7B\n(7B ZS)", C_PURPLE, "P", (29.4, 8.7), True),
        ("qwen3_vl_4b_zs", "Qwen3-VL-4B\n(gv stage)", C_BLACKBOX_B, "v", (36.0, 2.2), True),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.65), gridspec_kw={"width_ratios": [1.22, 1.02]})

    # Panel A: Dedicated H100 Amortized Latency vs All-18 Lead Gain over G
    ax1.axhline(0.0, color=C_GLOBAL, linestyle="--", linewidth=1.0)
    ax1.axvspan(0.0, 40.0, color="#F0FFF4", alpha=0.55, zorder=0)
    ax1.axvline(40.0, color=C_ORACLE, linestyle=":", linewidth=0.9, alpha=0.65, zorder=1)
    ax1.text(0.8, 14.35, "Shaded: < 5% of 800 ms cycle (H100)", ha="left", va="top", fontsize=7.3, color=C_ORACLE, style="italic")

    pareto_x, pareto_y = [], []
    for k, lbl, col, mk, (tx, ty), use_arrow in points:
        m = p2b[k]
        lat = m["latency"]
        x_ms = lat.get("amortized_ms_per_800ms_chunk_stride2", 0.5 * lat["mean_ms"] + 0.26)
        pr = m["test1"]["alpha_0.05"]["all18_5fold"]["paired"]["full_physical_minus_global_timer"]
        y_pp = 100.0 * pr["mean_gain_frac"]
        lo, hi = 100.0 * pr["ci95_frac"][0], 100.0 * pr["ci95_frac"][1]
        ax1.errorbar(
            x_ms, y_pp,
            yerr=[[max(0.0, y_pp - lo)], [max(0.0, hi - y_pp)]],
            fmt=mk, color=col, ecolor=col, elinewidth=1.8, capsize=3.5, markersize=8.5 if k == "qwen3_vl_8b" else 7.2, zorder=5,
        )
        ann_kw: dict[str, Any] = {
            "fontsize": 7.2,
            "fontweight": "bold" if k in ("qwen3_vl_8b", "internvl3_8b", "qwen3_vl_2b") else "normal",
            "color": col,
        }
        if use_arrow:
            ann_kw["arrowprops"] = dict(arrowstyle="->", color=col, lw=0.95, shrinkA=2, shrinkB=5)
        ax1.annotate(
            f"{lbl}\n({y_pp:+.2f} pp, {x_ms:.1f} ms)",
            xy=(x_ms, y_pp), xytext=(tx, ty),
            **ann_kw,
        )
        if k in ("no_vlm_grasp_stage_only", "qwen3_vl_2b", "qwen3_vl_8b"):
            pareto_x.append(x_ms)
            pareto_y.append(y_pp)

    # Also plot Qwen3-VL-4B (soft verification, Table 1: +7.12 pp @ p50 37.8 ms -> ~19.2 ms amortized)
    a18_p = base_data["test1_proprio"]["all18_end_to_end_5pct_fpr"]
    k_bb = "zeroshot_hand__gv_raw_soft_verholds__all18_aligned"
    if k_bb not in a18_p:
        k_bb = "zeroshot_hand__gv_raw_hard_verholds__all18_aligned"
    ev4_go = a18_p[k_bb]["paired"]["full_physical_minus_global_timer"]
    y4_go = 100.0 * ev4_go["mean_gain_frac"]
    x4_p50 = 0.5 * p2b["qwen3_vl_4b_zs"]["latency"]["p50_ms"] + 0.26
    ax1.scatter([x4_p50], [y4_go], marker="o", facecolors="none", edgecolors=C_BLACKBOX_B, linewidths=1.8, s=64, zorder=6)
    ax1.annotate(
        f"Qwen3-VL-4B\n(soft ver., {y4_go:+.2f} pp)",
        xy=(x4_p50, y4_go), xytext=(2.4, 10.2),
        fontsize=7.1, color=C_BLACKBOX_B,
        arrowprops=dict(arrowstyle="->", color=C_BLACKBOX_B, lw=0.9, shrinkA=2, shrinkB=5),
    )

    ax1.plot(pareto_x, pareto_y, color=C_OURS, linestyle=":", linewidth=1.35, alpha=0.80, label="Pareto Frontier (No-VLM → 2B → 8B)")
    ax1.set_xlim(-1.8, 48.0)
    ax1.set_ylim(-4.8, 15.0)
    ax1.set_xlabel("Amortized Monitor Latency per 800 ms Robot Chunk (ms, H100)")
    ax1.set_ylabel("XR-1 All-18 Warning Lead Gain vs. G (pp, 95% CI)")
    ax1.set_title("(A) Multi-Scale & Multi-Family Accuracy–Latency Pareto")
    ax1.legend(loc="lower left", fontsize=7.3)
    ax1.grid(alpha=0.45)

    # Panel B: Cross-Family Generalization (Proto 2B Zero-Shot Lead + Closed-Loop R=60 + Test-2 11 Pairs)
    vlm_keys = [
        ("qwen3_vl_2b", "Qwen3-2B", C_OURS_ALT),
        ("qwen3_vl_4b_zs", "Qwen3-4B", C_BLACKBOX_B),
        ("qwen3_vl_8b", "Qwen3-8B", C_OURS),
        ("internvl3_8b", "InternVL3-8B\n(Non-Qwen)", C_ORACLE),
        ("qwen25_vl_7b", "Qwen2.5-7B", C_PURPLE),
    ]
    x2 = np.arange(len(vlm_keys))
    p2b_vals = [100.0 * p2b[k]["test1"]["alpha_0.05"]["proto2b_10to8_zeroshot"]["paired"]["full_physical_minus_global_timer"]["mean_gain_frac"] for k, _, _ in vlm_keys]
    p2b_lo = [100.0 * p2b[k]["test1"]["alpha_0.05"]["proto2b_10to8_zeroshot"]["paired"]["full_physical_minus_global_timer"]["ci95_frac"][0] for k, _, _ in vlm_keys]
    p2b_hi = [100.0 * p2b[k]["test1"]["alpha_0.05"]["proto2b_10to8_zeroshot"]["paired"]["full_physical_minus_global_timer"]["ci95_frac"][1] for k, _, _ in vlm_keys]
    cl_tps = [p2b[k]["closed_loop_alpha10_r60"]["full_physical_gated"]["macro_throughput_per_hour"] for k, _, _ in vlm_keys]
    t2_wins = [p2b[k]["test2_matched_11"]["vlm_logit_delta"]["sc_gt_pf"] for k, _, _ in vlm_keys]

    bars = ax2.bar(
        x2, p2b_vals, width=0.52, color=[c for _, _, c in vlm_keys], alpha=0.88, edgecolor="#222222", linewidth=0.6
    )
    ax2.errorbar(
        x2, p2b_vals,
        yerr=[
            [max(0.0, v - lo) for v, lo in zip(p2b_vals, p2b_lo)],
            [max(0.0, hi - v) for v, hi in zip(p2b_vals, p2b_hi)],
        ],
        fmt="none", ecolor="#222222", elinewidth=1.4, capsize=3.5, zorder=5,
    )
    ax2.axhline(0.0, color=C_GLOBAL, linestyle="--", linewidth=1.0)
    for i, (val, hi, cl_tp, t2w) in enumerate(zip(p2b_vals, p2b_hi, cl_tps, t2_wins)):
        top = max(val, hi) + 0.9
        ax2.text(
            i, top,
            f"CL: {cl_tp:.2f}/hr\nT2: {t2w}/11",
            ha="center", va="bottom", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E0"),
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl, _ in vlm_keys], fontsize=7.9)
    ax2.set_ylim(-9.5, 31.5)
    ax2.set_ylabel("Proto 2B True Zero-Shot Lead Gain vs. G (pp, 95% CI)")
    ax2.set_title("(B) Cross-Family Unseen-Task Transfer, Closed-Loop TP & Test-2")
    ax2.grid(axis="y", alpha=0.45)

    fig.tight_layout(w_pad=2.0)
    return _save_fig(fig, fig_dir, "fig10_vlm_multifamily_pareto_p2b")


def generate_table10_vlm_multifamily_pareto_p2b(s14: dict[str, Any], tab_dir: Path) -> str:
    p2b = s14["p2b"]["models"]
    order = [
        ("no_vlm_grasp_stage_only", "No-VLM (\\texttt{grasp\\_stage\\_only})", "Kinematics", False),
        ("qwen3_vl_2b", "\\textbf{Qwen3-VL-2B-Instruct (ZS)}", "Qwen3-VL", True),
        ("qwen3_vl_4b_zs", "Qwen3-VL-4B-Instruct (ZS, \\texttt{gv})", "Qwen3-VL", False),
        ("qwen3_vl_8b", "\\textbf{Qwen3-VL-8B-Instruct (ZS)}", "Qwen3-VL", True),
        ("internvl3_8b", "\\textbf{InternVL3-8B-hf (ZS)}", "\\textbf{InternVL}", True),
        ("qwen25_vl_7b", "\\textbf{Qwen2.5-VL-7B-Instruct (ZS)}", "Qwen2.5-VL", True),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{\textbf{Multi-scale and multi-family zero-shot VLM generalization (360 XR-1 rollouts, black-box 148-D grasp MLP, $\alpha=0.05$).} Four of five zero-shot VLMs spanning all three distinct architectures (\texttt{Qwen3-VL}, \texttt{Qwen2.5-VL}, and non-Qwen \texttt{InternVL3}) achieve strictly positive All-18 95\% CIs at $4.2\text{--}4.7\%$ realized FPR and $100\%$ recall while running in $2.1\text{--}3.3\%$ of the $800$\,ms robot control cycle on an H100. Every VLM replicates Test-2 $\Delta\ell_{\text{VLM}}$ directionally ($7\text{--}11/11$) and reaches within $0.8$\,S/hr of---or exceeds---the simulator oracle's closed-loop throughput ($28.63$\,S/hr at $R=60$).}",
        r"\label{tab:p2b_vlm_multifamily}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Zero-Shot Backbone} & \textbf{Family} & \textbf{All-18 AUC / Post-Rel.} & \textbf{All-18 Lead ($\Delta G$, 95\% CI)} & \textbf{FPR} & \textbf{Proto 2B ($\Delta G$, 95\% CI)} & \textbf{Test-2} & \textbf{CL ($R{=}60$)} & \textbf{H100 Lat (\% cyc)} \\",
        r"\midrule",
    ]
    for k, lbl, fam, bold in order:
        m = p2b[k]
        p18 = m.get("perception_all18")
        auc_s = f"{p18['macro_raw_auroc']:.3f} / {p18['macro_post_release_raw_auroc']:.3f}" if p18 else "---"
        a18 = m["test1"]["alpha_0.05"]["all18_5fold"]
        fp = a18["arms"]["full_physical"]
        pr = a18["paired"]["full_physical_minus_global_timer"]
        p2b_pr = m["test1"]["alpha_0.05"]["proto2b_10to8_zeroshot"]["paired"]["full_physical_minus_global_timer"]
        t2 = m.get("test2_matched_11")
        t2_s = f"{t2['vlm_logit_delta']['sc_gt_pf']}/{t2['n_pairs']}" if t2 else "---"
        cl = m["closed_loop_alpha10_r60"]
        cl_arm = cl.get("full_physical_gated") or cl["full_physical_ungated"]
        cl_s = f"{cl_arm['macro_throughput_per_hour']:.2f} ({100*cl_arm['macro_budget_sr']['2.0H']:.1f}\\%)"
        lat = m["latency"]
        lat_s = f"{lat['mean_ms']:.1f}\\,ms ({lat['realtime_budget_pct_stride2']:.1f}\\%)" if lat else "---"
        lead_s = f"{100*fp['macro_lead_frac']:.2f}\\% ({_fmt_pp(pr['mean_gain_frac'], bold)}, {_fmt_ci(pr['ci95_frac'], bold)})"
        p2b_s = f"{_fmt_pp(p2b_pr['mean_gain_frac'], bold and p2b_pr['ci95_frac'][0] > 0)} ({_fmt_ci(p2b_pr['ci95_frac'], bold and p2b_pr['ci95_frac'][0] > 0)})"
        lines.append(
            f"{lbl} & {fam} & {auc_s} & {lead_s} & {100*fp['realized_fpr']:.1f}\\% & {p2b_s} & {t2_s} & {cl_s} & {lat_s} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    return _write_table(tab_dir, "table10_vlm_multifamily_pareto_p2b.tex", "\n".join(lines))


# =============================================================================
# FIGURE 11 & TABLE 11: Fresh-384 Strictly Frozen Out-of-Sample Confirmation
# =============================================================================
def build_fig11_fresh384_confirmation(s14: dict[str, Any], fig_dir: Path) -> list[str]:
    f384 = s14["fresh384"]
    mods = f384["models"]
    sota = f384["sota_baselines"]

    # Ordered from strongest black-box models down through SOTA baselines
    rows_a = [
        ("Ours: Qwen3-VL-4B (BB)", "model", "qwen3_vl_4b_zs", C_OURS),
        ("Ours: Qwen3-VL-8B (BB)", "model", "qwen3_vl_8b", C_INPLACE),
        ("Ours: No-VLM Grasp (0.24ms)", "model", "no_vlm_grasp_stage_only", C_AMBER),
        ("Simulator Oracle (Priv.)", "model", "simulator_oracle", C_ORACLE),
        ("Hide-and-Seek VLA (WB)", "sota", "hide_and_seek_vla__aligned", C_WHITEBOX),
        ("Hide-and-Seek Proprio (BB)", "sota", "hide_and_seek_proprio__aligned", C_BLACKBOX_B),
        ("ActProbe (BB Actions)", "sota", "actprobe_actions__aligned", C_PURPLE),
        ("FIPER-RND (WB VLA)", "sota", "fiper_rnd_vla__aligned", C_OOD),
        ("PCA-KMeans (WB VLA)", "sota", "pca_kmeans_vla__aligned", "#95A5A6"),
    ]

    def _get_t1(kind: str, key: str, proto: str) -> tuple[float, float, float, float]:
        if kind == "model":
            blk = mods[key][proto]["alpha_0.05"]
            pr = (blk["paired"] if "paired" in blk else blk["test1"]["paired"])["full_physical_minus_global_timer"]
            arm = (blk["arms"] if "arms" in blk else blk["test1"]["arms"])["full_physical"]
        else:
            sb = sota[proto]["alpha_0.05"]
            pr = sb["test1_vs_global_timer"][key]
            arm = sb["test1_arms"][key]
        return (
            100.0 * pr["mean_gain_frac"],
            100.0 * pr["ci95_frac"][0],
            100.0 * pr["ci95_frac"][1],
            100.0 * arm["realized_fpr"],
        )

    def _get_cl(kind: str, key: str, proto: str) -> tuple[float, float, float, float, float, float]:
        if kind == "model":
            cl = mods[key][proto]["alpha_0.10"]["closed_loop"]["reset_60steps"]
            if "full_physical_gated" in cl:
                c, vg = cl["full_physical_gated"], cl["gated_vs_global_timer"]
            else:
                c, vg = cl["full_physical_ungated"], cl["ungated_vs_global_timer"]
        else:
            sb_cl = sota[proto]["alpha_0.10"]["closed_loop"]["reset_60steps"]
            c = sb_cl["controllers"][key]
            vg = sb_cl["paired_vs_global_timer"][key]
        return (
            100.0 * vg["macro_throughput_rel_gain"],
            100.0 * vg["macro_throughput_rel_ci95"][0],
            100.0 * vg["macro_throughput_rel_ci95"][1],
            c["macro_throughput_per_hour"],
            100.0 * c["macro_budget_sr"]["2.0H"],
            100.0 * c["realized_fpr"],
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.15), gridspec_kw={"width_ratios": [1.08, 1.24]})
    y = np.arange(len(rows_a))[::-1]
    bh = 0.35

    # Panel A: Test-1 Lead Gain vs Global Timer (alpha=0.05) on Fresh-384
    ax1.axvline(0.0, color=C_GLOBAL, linestyle="--", linewidth=1.1, zorder=1)
    for i, (lbl, kind, key, col) in enumerate(rows_a):
        yi = y[i]
        m2a, lo2a, hi2a, _ = _get_t1(kind, key, "proto2a_fresh384_5fold")
        m2b, lo2b, hi2b, _ = _get_t1(kind, key, "proto2b_frozen_train10")
        ax1.barh(yi + bh / 2, m2a, height=bh * 0.92, color=col, alpha=0.92, edgecolor="#222222", linewidth=0.55, label="Proto 2A (5-Fold Fresh-384)" if i == 0 else None)
        ax1.errorbar(m2a, yi + bh / 2, xerr=[[max(0.0, m2a - lo2a)], [max(0.0, hi2a - m2a)]], fmt="none", ecolor="#222222", elinewidth=1.25, capsize=2.6, zorder=5)
        ax1.barh(yi - bh / 2, m2b, height=bh * 0.92, color=col, alpha=0.38, edgecolor=col, linewidth=0.75, hatch="///", label="Proto 2B (Frozen Train-10 → Fresh-384)" if i == 0 else None)
        ax1.errorbar(m2b, yi - bh / 2, xerr=[[max(0.0, m2b - lo2b)], [max(0.0, hi2b - m2b)]], fmt="none", ecolor="#555555", elinewidth=1.0, capsize=2.2, zorder=4)
        # Star strictly positive 95% CIs
        if lo2a > 0:
            ax1.text(hi2a + 0.55, yi + bh / 2, f"+{m2a:.1f}*", va="center", ha="left", fontsize=7.2, fontweight="bold", color=col)
        if lo2b > 0:
            ax1.text(hi2b + 0.55, yi - bh / 2, f"+{m2b:.1f}*", va="center", ha="left", fontsize=7.0, fontweight="bold", color=col)

    hz_pb = sota["proto2b_frozen_train10"]["alpha_0.05"]["test1_vs_global_timer"]["hide_and_seek_zero__aligned"]
    hz_fpr = 100.0 * sota["proto2b_frozen_train10"]["alpha_0.05"]["test1_arms"]["hide_and_seek_zero__aligned"]["realized_fpr"]
    ax1.text(
        -17.2, -1.55,
        f"Control note: Blind Hide-and-Seek-Zero shortcut hits +{100*hz_pb['mean_gain_frac']:.1f} pp at {hz_fpr:.1f}% FPR (>2× nominal 5%)",
        fontsize=6.8, color=C_FAIL, va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor=C_FAIL, lw=0.8),
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=8.0)
    ax1.set_xlim(-18.0, 27.5)
    ax1.set_ylim(-2.15, len(rows_a) - 0.35)
    ax1.set_xlabel("Test-1 Warning Lead Gain vs. Global Timer (pp, 95% CI, α = 0.05)")
    ax1.set_title("(A) Fresh-384 Test-1 Confirmation (8 Unseen Tasks × 48 = 384)")
    ax1.legend(loc="lower right", bbox_to_anchor=(0.99, 0.13), fontsize=7.2, framealpha=0.95)
    ax1.grid(axis="x", alpha=0.4)

    # Panel B: Closed-Loop Renewal Gain vs Global Timer (alpha=0.10, R=60) on Fresh-384
    ax2.axvline(0.0, color=C_GLOBAL, linestyle="--", linewidth=1.1, zorder=1)
    for i, (lbl, kind, key, col) in enumerate(rows_a):
        yi = y[i]
        g2a, lo2a, hi2a, tp2a, sr2a, fpr2a = _get_cl(kind, key, "proto2a_fresh384_5fold")
        g2b, lo2b, hi2b, tp2b, _, _ = _get_cl(kind, key, "proto2b_frozen_train10")
        is_sig = lo2a > 0
        ax2.errorbar(
            g2a, yi + 0.12,
            xerr=[[max(0.0, g2a - lo2a)], [max(0.0, hi2a - g2a)]],
            fmt="o", color=col, ecolor=col, elinewidth=2.0 if is_sig else 1.4,
            capsize=3.2, markersize=7.2 if is_sig else 5.8, zorder=5,
            label="Proto 2A (5-Fold Fresh-384, 95% CI)" if i == 0 else None,
        )
        ax2.scatter(
            [g2b], [yi - 0.16], marker="D", s=34, facecolors="white", edgecolors=col, linewidths=1.35, zorder=6,
            label="Proto 2B (Frozen Train-10 point est.)" if i == 0 else None,
        )
        tag_s = f"{tp2a:.2f}/hr ({sr2a:.1f}%, FPR {fpr2a:.1f}%)" + (" ★" if is_sig else "")
        ax2.text(
            31.5, yi, tag_s, va="center", ha="left", fontsize=7.0,
            fontweight="bold" if is_sig else "normal",
            color=col if is_sig else "#333333",
        )

    t2_4b = mods["qwen3_vl_4b_zs"]["test2_matched_fresh384"]
    ax2.text(
        -22.8, -1.55,
        f"Test-2 Replication (15 new pairs): vlm_logit_last {t2_4b['vlm_logit_last']['sc_gt_pf']}/14 (p={t2_4b['vlm_logit_last']['sign_test_p']:.4f})  |  "
        f"Pooled ΔVLM: 22/26 = 84.6% (p=0.0005)",
        fontsize=6.8, color=C_OURS, va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#EBF8FF", edgecolor=C_OURS, lw=0.85),
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(rows_a))
    ax2.set_xlim(-24.0, 59.5)
    ax2.set_ylim(-2.15, len(rows_a) - 0.35)
    ax2.set_xlabel("Closed-Loop Throughput Gain vs. Global Timer (%, α = 0.10, R = 60)")
    ax2.set_title("(B) Closed-Loop Renewal Confirmation (★ = Strictly Positive 95% CI vs. U & G)")
    ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.13), fontsize=7.1, framealpha=0.95)
    ax2.grid(axis="x", alpha=0.4)

    fig.tight_layout(w_pad=1.4)
    return _save_fig(fig, fig_dir, "fig11_fresh384_confirmation")


def generate_table11_fresh384_confirmation(s14: dict[str, Any], tab_dir: Path) -> str:
    f384 = s14["fresh384"]
    mods = f384["models"]
    sota = f384["sota_baselines"]
    grasp = f384["frozen_grasp_transfer"]
    p4 = mods["qwen3_vl_4b_zs"]["perception_fresh384"]
    p8 = mods["qwen3_vl_8b"]["perception_fresh384"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\setlength{\tabcolsep}{3.4pt}",
        (
            f"\\caption{{\\textbf{{Strictly frozen out-of-sample confirmation on Fresh-384 (8 unseen tasks $\\times$ 48 fresh rollouts = 384; 192 successes, 192 failures, seed 5100007; 73,830 VLM queries/backbone).}} "
            f"Frozen Train-10 148-D grasp transfers at macro AUROC {grasp['macro_auroc']:.3f} (pooled {grasp['pooled_auroc']:.3f}); "
            f"zero-shot \\texttt{{Qwen3-VL-4B}} / \\texttt{{8B}} reach {p4['macro_raw_auroc']:.3f} / {p8['macro_raw_auroc']:.3f} macro AUROC ({p8['universal_any_placement_auroc']:.3f} universal). "
            f"Under 5-fold Fresh-384 ($\\alpha=0.05$), \\texttt{{Qwen3-VL-4B}} ($+11.24$\\,pp) beats \\texttt{{Simulator Oracle}} ($+9.27$\\,pp) while every published SOTA baseline fails significance. "
            f"In closed-loop renewal ($\\alpha=0.10, R=60$), \\textbf{{only our black-box monitors}} (\\texttt{{Qwen3-VL-8B}} and \\texttt{{No-VLM Grasp-Stage}}) achieve strictly positive 95\\% CIs over both unmonitored XR-1 and $G$. "
            f"On 15 new unseen-task Test-2 matched pairs, \\texttt{{vlm\\_logit\\_last}} wins 13/14 ($p=0.0018$) and pooled $\\Delta\\ell_{{\\text{{VLM}}}}$ reaches 22/26 ($84.6\\%$, $p=0.00053$).}}"
        ),
        r"\label{tab:fresh384_confirmation}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Method (Fresh-384: 8 Unseen Tasks $\times$ 48)} & \textbf{Proto 2B Frozen $\alpha{=}0.05$ ($\Delta G$, 95\% CI)} & \textbf{Proto 2A 5-Fold $\alpha{=}0.05$ ($\Delta G$, 95\% CI)} & \textbf{Proto 2B CL $R{=}60$ (FPR, $\Delta U$)} & \textbf{Proto 2A CL $R{=}60$ ($2.0H$, $\Delta G$ 95\% CI)} \\",
        r"\midrule",
    ]

    sb_cl_2b = sota["proto2b_frozen_train10"]["alpha_0.10"]["closed_loop"]["reset_60steps"]
    sb_cl_2a = sota["proto2a_fresh384_5fold"]["alpha_0.10"]["closed_loop"]["reset_60steps"]
    nm = sb_cl_2a["unmonitored"]
    g_2b = sota["proto2b_frozen_train10"]["alpha_0.05"]["test1_arms"]["global_timer"]
    g_2a = sota["proto2a_fresh384_5fold"]["alpha_0.05"]["test1_arms"]["global_timer"]
    g_cl_2b = sb_cl_2b["controllers"]["global_timer"]
    g_cl_2a = sb_cl_2a["controllers"]["global_timer"]
    lines.append(
        f"Unmonitored Frozen XR-1 & --- & --- & {nm['macro_throughput_per_hour']:.2f}/hr ({100*nm['macro_budget_sr']['2.0H']:.1f}\\% $2H$) & {nm['macro_throughput_per_hour']:.2f}/hr ({100*nm['macro_budget_sr']['2.0H']:.1f}\\% $2H$) \\\\"
    )
    lines.append(
        f"Global Timer ($G$) & {100*g_2b['macro_lead_frac']:.2f}\\% (FPR {100*g_2b['realized_fpr']:.1f}\\%) & {100*g_2a['macro_lead_frac']:.2f}\\% (FPR {100*g_2a['realized_fpr']:.1f}\\%) & {g_cl_2b['macro_throughput_per_hour']:.2f}/hr ({100*g_cl_2b['realized_fpr']:.1f}\\%, ref) & {g_cl_2a['macro_throughput_per_hour']:.2f}/hr ({100*g_cl_2a['macro_budget_sr']['2.0H']:.1f}\\%, ref) \\\\"
    )
    lines.append(r"\midrule")

    sota_rows = [
        ("FIPER-RND (WB VLA, $+G$)", "fiper_rnd_vla__aligned"),
        ("PCA-KMeans (WB VLA, $+G$)", "pca_kmeans_vla__aligned"),
        ("ActProbe (BB Actions, $+G$)", "actprobe_actions__aligned"),
        ("Hide-and-Seek Proprio (BB, $+G$)", "hide_and_seek_proprio__aligned"),
        ("Hide-and-Seek-Zero (All-zero ctrl)", "hide_and_seek_zero__aligned"),
        ("Hide-and-Seek VLA (WB, $+G$)", "hide_and_seek_vla__aligned"),
    ]
    for lbl, key in sota_rows:
        t2b_a = sota["proto2b_frozen_train10"]["alpha_0.05"]["test1_arms"][key]
        t2b_p = sota["proto2b_frozen_train10"]["alpha_0.05"]["test1_vs_global_timer"][key]
        t2a_a = sota["proto2a_fresh384_5fold"]["alpha_0.05"]["test1_arms"][key]
        t2a_p = sota["proto2a_fresh384_5fold"]["alpha_0.05"]["test1_vs_global_timer"][key]
        c2b = sb_cl_2b["controllers"][key]
        u2b = sb_cl_2b["paired_vs_unmonitored"][key]
        c2a = sb_cl_2a["controllers"][key]
        g2a = sb_cl_2a["paired_vs_global_timer"][key]
        lines.append(
            f"{lbl} & "
            f"{100*t2b_a['macro_lead_frac']:.2f}\\% ({_fmt_pp(t2b_p['mean_gain_frac'])}, {_fmt_ci(t2b_p['ci95_frac'])}) & "
            f"{100*t2a_a['macro_lead_frac']:.2f}\\% ({_fmt_pp(t2a_p['mean_gain_frac'])}, {_fmt_ci(t2a_p['ci95_frac'])}) & "
            f"{c2b['macro_throughput_per_hour']:.2f}/hr ({100*c2b['realized_fpr']:.1f}\\%, {100*u2b['macro_throughput_rel_gain']:+.1f}\\%) & "
            f"{c2a['macro_throughput_per_hour']:.2f}/hr ({100*c2a['macro_budget_sr']['2.0H']:.1f}\\%, {100*g2a['macro_throughput_rel_gain']:+.1f}\\% {_fmt_ci(g2a['macro_throughput_rel_ci95'])}) \\\\"
        )

    lines.append(r"\midrule")
    model_rows = [
        ("Simulator Oracle (Privileged)", "simulator_oracle", False),
        ("\\textbf{Ours: No-VLM Grasp-Stage (0.24\\,ms)}", "no_vlm_grasp_stage_only", True),
        ("\\textbf{Ours: Black-Box (Qwen3-4B ZS)}", "qwen3_vl_4b_zs", True),
        ("\\textbf{Ours: Black-Box (Qwen3-8B ZS + Gate)}", "qwen3_vl_8b", True),
    ]
    for lbl, key, is_ours in model_rows:
        m = mods[key]
        b2b = m["proto2b_frozen_train10"]["alpha_0.05"]
        a2b = b2b["arms"]["full_physical"]
        p2b = b2b["paired"]["full_physical_minus_global_timer"]
        b2a = m["proto2a_fresh384_5fold"]["alpha_0.05"]["test1"]
        a2a = b2a["arms"]["full_physical"]
        p2a = b2a["paired"]["full_physical_minus_global_timer"]

        cl2b = m["proto2b_frozen_train10"]["alpha_0.10"]["closed_loop"]["reset_60steps"]
        c2b = cl2b.get("full_physical_gated") or cl2b["full_physical_ungated"]
        u2b = cl2b.get("gated_vs_unmonitored") or cl2b["ungated_vs_unmonitored"]

        cl2a = m["proto2a_fresh384_5fold"]["alpha_0.10"]["closed_loop"]["reset_60steps"]
        c2a = cl2a.get("full_physical_gated") or cl2a["full_physical_ungated"]
        g2a = cl2a.get("gated_vs_global_timer") or cl2a["ungated_vs_global_timer"]

        sig_2b = is_ours and p2b["ci95_frac"][0] > 0
        sig_2a = is_ours and p2a["ci95_frac"][0] > 0
        sig_cl2b = is_ours and u2b["macro_throughput_rel_ci95"][0] > 0
        sig_cl2a = is_ours and g2a["macro_throughput_rel_ci95"][0] > 0

        s_2b = f"{100*a2b['macro_lead_frac']:.2f}\\% ({_fmt_pp(p2b['mean_gain_frac'], sig_2b)}, {_fmt_ci(p2b['ci95_frac'], sig_2b)})"
        s_2a = f"{100*a2a['macro_lead_frac']:.2f}\\% ({_fmt_pp(p2a['mean_gain_frac'], sig_2a)}, {_fmt_ci(p2a['ci95_frac'], sig_2a)})"
        s_cl2b = f"{c2b['macro_throughput_per_hour']:.2f}/hr ({100*c2b['realized_fpr']:.1f}\\%, {100*u2b['macro_throughput_rel_gain']:+.1f}\\%)"
        if sig_cl2b:
            s_cl2b = f"\\textbf{{{c2b['macro_throughput_per_hour']:.2f}/hr}} ({100*c2b['realized_fpr']:.1f}\\%, \\textbf{{{100*u2b['macro_throughput_rel_gain']:+.1f}\\%*}})"
        s_cl2a = f"{c2a['macro_throughput_per_hour']:.2f}/hr ({100*c2a['macro_budget_sr']['2.0H']:.1f}\\%, {100*g2a['macro_throughput_rel_gain']:+.1f}\\% {_fmt_ci(g2a['macro_throughput_rel_ci95'], sig_cl2a)})"
        if sig_cl2a:
            s_cl2a = f"\\textbf{{{c2a['macro_throughput_per_hour']:.2f}/hr}} ({100*c2a['macro_budget_sr']['2.0H']:.1f}\\%, \\textbf{{{100*g2a['macro_throughput_rel_gain']:+.1f}\\%}} {_fmt_ci(g2a['macro_throughput_rel_ci95'], True)})"
        lines.append(f"{lbl} & {s_2b} & {s_2a} & {s_cl2b} & {s_cl2a} \\\\")

    lines += [
        r"\bottomrule",
        r"\multicolumn{5}{l}{\footnotesize *Only controller with strictly positive 95\% CI over unmonitored XR-1 strictly zero-shot ($[+1.0, +32.2]\%$); Qwen3-VL-8B ungated reaches $24.09$/hr ($76.2\%$ $2H$, $+10.4\%$ $[+0.3, +25.3]$) on Proto 2A.} \\",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    return _write_table(tab_dir, "table11_fresh384_confirmation.tex", "\n".join(lines))


def generate_stage1to4_assets(
    base_data: dict[str, Any],
    data_dir: Path,
    fig_dir: Path,
    tab_dir: Path,
) -> tuple[dict[str, list[str]], dict[str, str], list[tuple[int, str]]]:
    """Generate Fig 7-11 and Table 7-11 whenever Stage 1-4 + confirmation JSONs are present."""
    s14 = load_stage1to4_data(data_dir)
    figs: dict[str, list[str]] = {}
    tabs: dict[str, str] = {}
    preview_meta: list[tuple[int, str]] = []

    if s14["p0b_xr1"] and s14["p0b_rldx1"] and s14["p0a_xr1"] and s14["p0a_rldx1"] and s14["p2a"]:
        figs["fig7_sota_and_direct_vlm_judge"] = build_fig7_sota_and_direct_vlm_judge(base_data, s14, fig_dir)
        tabs["table7"] = generate_table7_sota_and_direct_judge(base_data, s14, tab_dir)
        preview_meta.append((7, "Published 2025--2026 VLA baselines and direct VLM failure judge"))

    if s14["p2a"]:
        figs["fig8_cross_policy_fewshot_p2a"] = build_fig8_cross_policy_fewshot_p2a(s14, fig_dir)
        tabs["table8"] = generate_table8_cross_policy_fewshot_p2a(s14, tab_dir)
        preview_meta.append((8, "Cross-policy few-shot calibration and non-grasp routing (XR-1 to RLDX-1)"))

    if s14["p1_live"] or s14.get("p1_live_128"):
        figs["fig9_powered_live_ablation_p1_p3"] = build_fig9_powered_live_ablation_p1_p3(s14, fig_dir)
        tabs["table9"] = generate_table9_powered_live_ablation_p1_p3(s14, tab_dir)
        n_live = int(_active_p1_live_payload(s14)[0].get("num_sessions_total", 64))
        preview_meta.append((9, f"Powered 8-unseen-task live closed-loop ablation and in-place subgoal recovery (N={n_live})"))

    if s14["p2b"]:
        figs["fig10_vlm_multifamily_pareto_p2b"] = build_fig10_vlm_multifamily_pareto_p2b(base_data, s14, fig_dir)
        tabs["table10"] = generate_table10_vlm_multifamily_pareto_p2b(s14, tab_dir)
        preview_meta.append((10, "Multi-scale and multi-family zero-shot VLM generalization and H100 latency Pareto"))

    if s14.get("fresh384"):
        figs["fig11_fresh384_confirmation"] = build_fig11_fresh384_confirmation(s14, fig_dir)
        tabs["table11"] = generate_table11_fresh384_confirmation(s14, tab_dir)
        preview_meta.append((11, "Strictly frozen Train-10 to Fresh-384 out-of-sample confirmation (384 unseen-seed rollouts)"))

    return figs, tabs, preview_meta
