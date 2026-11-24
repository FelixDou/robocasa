"""Write figures/lead_fpr.tex from R18's outputs (branch claude/r18-lead-fpr-curves, evidence
reports/r18_lead_fpr_evidence/): mean lead against test FPR, monitors (mean over seeds) and timers alone.
With R21's outputs (branch claude/r21-native-bands, reports/r21_native_bands_evidence/), it also draws
SAFE's and Hide-and-Seek's own conformal band (draft v4).

Review 2026-11-19 (author's request): a two-column figure, the four panels in one row, the axis cut at
15% FPR (the curves near 5% are where readers look); one legend for the detectors' colors and a separate
key for the line styles (solid: constant threshold; dotted: own band); a dot on every curve at its point
calibrated for 5% FPR, so a realized operating point away from the 5% line shows. Template audit
2026-11-19: all lettering at 8 pt (footnotesize; tick labels were 5 pt, titles and labels 7 pt); FPR in % so
adjacent panels' tick labels do not collide. Visual review 2026-11-19: panels grouped by policy
(XR-1, RLDX-1) over Seen / Unseen tasks, one x label, the 5% target dot and the 5% realized line side by
side in the legend, and a caption that defines the lead. Own-band curves at 1.2 pt (were 0.8 pt), so
Hide-and-Seek's band, the main result, is not outweighed by its solid constant-threshold curve.
Draft v6 (review 2026-11-22): R18 calibrates the timers with the monitors' rule (best calibration lead at
calibration FPR <= alpha), so its 5% timer points differ from Tables I and III (XR-1 seen P: 22 FA, lead 0.233,
against 21 FA, 0.225). With R22's outputs, each timer's dot is the frozen timer of Tables I and III
(r22.table2[side][monitor][timer].seed_average.timer); the curves are unchanged (same one-parameter timer
family). The 5% guide is darker and the panels further apart, so the adjacent 15 and 0 ticks separate.
Review 2026-11-22: own bands as heavier round dots (1.6 pt, were 1.2 pt densely dotted); panels 0.7 cm apart.
R27d (branch claude/r22-fixed-paths, reports/r27d_split_curves_evidence/): with R27d's outputs, each own band is the
median over R27's 20 random 30/70 calibration splits (each split: the mean of the three single models at each target),
drawn where at least 15 splits reach the FPR, with its dot at the median 5% target point, as Fig. 1 draws
Hide-and-Seek's unseen-task curve; R21's fixed 50/50 curves are then not drawn. The caption carries the edits made in
figures/lead_fpr.tex by hand (frozen timer dots; no negative vspace).
Usage: python3 analysis/lead_fpr_figure.py <seen_unseen_tables_r18.json> <rldx_e1b_r18.json> figures/lead_fpr.tex
       [<seen_unseen_tables_r21.json> <rldx_e1b_r21.json> [<seen_unseen_tables_r22.json> <rldx_e1b_r22.json>
       [<seen_unseen_tables_r27d.json> <rldx_e1b_r27d.json>]]]"""
import hashlib
import json
import sys
from pathlib import Path

XMAX = 0.15
YMAX = 0.45
ALPHA = 0.05
GUIDE = "black!55, densely dotted, semithick"     # the 5% realized-FPR guide (darker in draft v6)
BAND = "line width=1.6pt, line cap=round, dash pattern=on 0pt off 2.4pt"   # own bands: round dots (v6 review: were thin)
HS_C, MLP_C, LSTM_C, MAHA_C, TIM_C = "blue!65!black", "black", "violet!80!black", "teal!70!black", "orange!85!black"
MONITORS = (  # key per policy, color, legend
    (("hide_and_seek", "hide_and_seek"), HS_C, "Hide-and-Seek"),
    (("safe_mlp", "safe_indep"), MLP_C, "SAFE-MLP"),
    (("safe_lstm", "safe_lstm"), LSTM_C, "SAFE-LSTM"),
    (("mahalanobis", "mahalanobis"), MAHA_C, "Mahalanobis"),
)
BANDS = tuple(m for m in MONITORS if m[2] != "Mahalanobis")     # own band alone (single models, seed mean)
MAX_POINTS = 90                                                 # R27d median curves are thinned to about this many


def pts(seq):
    """(fpr, lead, alpha) sorted by fpr, cut at the axis (one point past it, which the axis clips)."""
    out = sorted(seq)
    keep = [p for p in out if p[0] <= XMAX]
    nxt = [p for p in out if p[0] > XMAX][:1]
    return keep + nxt


def monitor(r, side, key):
    return pts([(p["fpr"]["mean"], p["mean_lead"]["mean"], p["alpha"]) for p in r[side][key]["mean_std_over_seeds"]])


def timer(r, side, kind):
    return pts([(p["fpr"], p["mean_lead"], p["alpha"]) for p in r["timers"][side][kind]])


def band(r21, side, key):
    return pts([(p["fpr"]["mean"], p["mean_lead"]["mean"], p["alpha"]) for p in r21["curves"][key][side]["mean_std_over_seeds"]])


def split_band(r27d, side, key):
    """R27d: the median curve over the 30/70 splits (thinned, the last point kept) and its median 5% target point."""
    s = r27d["summary"][key][side]
    med = s["median_curve"]
    xs, ys = med["fpr"], med["median"]
    step = max(1, len(xs) // MAX_POINTS)
    idx = list(range(0, len(xs), step)) + ([len(xs) - 1] if (len(xs) - 1) % step else [])
    return pts([(xs[k], ys[k], None) for k in idx]), (s["target"]["fpr"], s["target"]["mean_lead"])


def coords(points):
    return " ".join(f"({x:.4f},{y:.4f})" for x, y, _ in points)


def at_alpha(points):
    hit = [(x, y) for x, y, a in points if abs(a - ALPHA) < 1e-9]
    return hit[0] if hit else None


def frozen(r22, side, kind):
    """The calibrated timer of Tables I and III: (fpr, lead), stored with every R22 Table 2 row."""
    for row in r22["table2"][side].values():
        if kind in row:
            t = row[kind]["seed_average"]["timer"]
            return t["fpr"], t["mean_lead"]
    raise KeyError((side, kind))


def curve(L, points, style, color, at=None):
    L.append(rf"\addplot[{color}, {style}] coordinates {{{coords(points)}}};")
    p = at if at is not None else at_alpha(points)
    if p is not None and p[0] <= XMAX:
        L.append(rf"\addplot[only marks, mark=*, mark size=1.25pt, {color}, forget plot] coordinates {{({p[0]:.4f},{p[1]:.4f})}};")


def main(xr1_path, rldx_path, out_path, xr1_r21=None, rldx_r21=None, xr1_r22=None, rldx_r22=None, xr1_r27d=None,
         rldx_r27d=None):
    xr1 = json.loads(Path(xr1_path).read_text())["r18"]
    rldx = json.loads(Path(rldx_path).read_text())["r18"]
    r21 = None if xr1_r21 is None else [json.loads(Path(p).read_text())["r21"] for p in (xr1_r21, rldx_r21)]
    r22 = None if xr1_r22 is None else [json.loads(Path(p).read_text())["r22"] for p in (xr1_r22, rldx_r22)]
    r27d = None if xr1_r27d is None else [json.loads(Path(p).read_text())["r27d"] for p in (xr1_r27d, rldx_r27d)]
    dot = lambda pol, side, kind: None if r22 is None else frozen(r22[pol], side, kind)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]
    panels = [("Seen tasks", xr1, "seen", 0), ("Unseen tasks", xr1, "unseen", 0),
              ("Seen tasks", rldx, "seen", 1), ("Unseen tasks", rldx, "unseen", 1)]
    L = [f"% Generated by analysis/lead_fpr_figure.py from R18 (branch claude/r18-lead-fpr-curves):",
         f"% {Path(xr1_path).name} (sha256 {sha(xr1_path)}...), {Path(rldx_path).name} (sha256 {sha(rldx_path)}...).",
         "% Monitors: mean over seeds 0-2 at each calibration target alpha; timers: deterministic. Dots: alpha = 0.05.",
         *([] if r21 is None or r27d is not None else [
             f"% Bands from R21 (branch claude/r21-native-bands): {Path(xr1_r21).name} (sha256 "
             f"{sha(xr1_r21)}...), {Path(rldx_r21).name} (sha256 {sha(rldx_r21)}...)."]),
         *([] if r27d is None else [
             f"% Bands from R27d (branch claude/r22-fixed-paths): median over 20 random 30/70 splits, where at least 15 "
             f"reach the FPR; dots: median 5% target. {Path(xr1_r27d).name} (sha256 {sha(xr1_r27d)}...), "
             f"{Path(rldx_r27d).name} (sha256 {sha(rldx_r27d)}...)."]),
         *([] if r22 is None else [f"% Timer dots: frozen timers of Tables I and III from R22: {Path(xr1_r22).name} (sha256 "
                                   f"{sha(xr1_r22)}...), {Path(rldx_r22).name} (sha256 {sha(rldx_r22)}...)."]),
         r"\begin{figure*}[t]", r"\centering", r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=4 by 1, horizontal sep=0.7cm},",
         rf"  width=0.275\textwidth, height=4.1cm, xmin=0, xmax={XMAX}, ymin=0, ymax={YMAX},",
         r"  xtick={0,0.05,0.1,0.15}, xticklabels={0,5,10,15},",
         r"  ytick={0,0.1,0.2,0.3,0.4}, yticklabel style={/pgf/number format/.cd, fixed, fixed zerofill, precision=1},",
         r"  tick label style={font=\footnotesize}, label style={font=\footnotesize}, title style={font=\footnotesize, yshift=-5pt},",
         r"  ylabel shift=-5pt, grid=major, grid style={black!8}, clip=true,",
         r"  legend style={font=\footnotesize, draw=none, fill=none, legend columns=6, column sep=5pt, row sep=-1pt}, legend cell align=left]"]
    for i, (title, r, side, pol) in enumerate(panels):
        opts = [f"title={{{title}}}"]
        opts.append(r"ylabel={Mean lead $\bar\ell$}" if i == 0 else "yticklabels={}")
        if i == 0:
            opts.append("legend to name=leadfprlegend")
        L.append(r"\nextgroupplot[" + ", ".join(opts) + "]")
        L.append(rf"\draw[{GUIDE}] (axis cs:0.05,0) -- (axis cs:0.05,{YMAX});")
        for keys, color, name in MONITORS:
            curve(L, monitor(r, side, keys[pol]), "thick", color)
            if i == 0:
                L.append(rf"\addlegendentry{{{name}}}")
        if side == "seen":
            curve(L, timer(r, side, "P"), "very thick", TIM_C, at=dot(pol, side, "P"))
            if i == 0:
                L.append(r"\addlegendentry{Timer P / E}")
                L.append(rf"\addlegendimage{{{TIM_C}, densely dashed}}")
                L.append(r"\addlegendentry{Timer G}")
        else:
            curve(L, timer(r, side, "E"), "very thick", TIM_C, at=dot(pol, side, "G_abs"))
            curve(L, timer(r, side, "G"), "densely dashed", TIM_C, at=dot(pol, side, "G"))
        if r27d is not None:
            for keys, color, _ in BANDS:
                points, at = split_band(r27d[pol], side, keys[pol])
                curve(L, points, f"{BAND}, forget plot", color, at=at)
        elif r21 is not None:
            for keys, color, _ in BANDS:
                curve(L, band(r21[pol], side, keys[pol]), f"{BAND}, forget plot", color)
        if i == 0:
            # Second legend row: a separate key for the line styles and the calibrated point (black, so it reads as a key).
            L += [r"\addlegendimage{black, thick}", r"\addlegendentry{Constant threshold}",
                  r"\addlegendimage{black, " + BAND + "}", r"\addlegendentry{Own band}",
                  r"\addlegendimage{only marks, mark=*, mark size=1.25pt, black}", r"\addlegendentry{5\% calibration target}",
                  r"\addlegendimage{legend image code/.code={\draw[" + GUIDE + r"] (0.3cm,-0.11cm) -- (0.3cm,0.11cm);}}",
                  r"\addlegendentry{5\% realized test FPR}"]
    bands = (r"Own bands: median over 20 random 30/70 calibration splits, aligned as in Fig.~\ref{fig:unseen}." if r27d is not None
             else r"Own bands: one fixed 50/50 calibration split.")
    caption = [r"\caption{Mean warning lead $\bar\ell$ against test FPR for monitors and timers alone. Curves average three single-model seeds. Thresholds target",
               r"up to 30\% FPR on calibration rollouts; the axis shows realized test rates through 15\%. Timer G is drawn on",
               r"unseen tasks; timer dots are the frozen operating points of Tables~\ref{tab:raw} and~\ref{tab:h1}, so they need not lie on the timer's curve. " + bands + "}"]
    # Review 2026-11-19 (author's request): panels grouped by policy under a ruled heading, one shared x label.
    heads = []
    for name, left, right in (("XR-1", "c1r1", "c2r1"), ("RLDX-1", "c3r1", "c4r1")):
        heads += [rf"\draw[black!60] ([yshift=13pt]group {left}.north west) -- ([yshift=13pt]group {right}.north east);",
                  rf"\node[anchor=south, font=\footnotesize\bfseries, inner sep=1pt] at ([xshift=0.35cm, yshift=13.5pt]group {left}.north east) {{{name}}};"]
    heads.append(r"\node[anchor=north, font=\footnotesize, inner sep=0pt] at ([xshift=0.35cm, yshift=-11pt]group c2r1.south east) {Test false-positive rate (\%)};")
    L += [r"\end{groupplot}", *heads, r"\end{tikzpicture}\\[1pt]", r"\ref{leadfprlegend}", *caption,
          r"\label{fig:leadfpr}", r"% (template float spacing: no negative \vspace)", r"\end{figure*}", ""]
    Path(out_path).write_text("\n".join(L))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:10])
