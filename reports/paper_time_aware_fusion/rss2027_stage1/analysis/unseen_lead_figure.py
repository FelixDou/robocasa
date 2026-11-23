"""Earlier Fig. 1 generator. The paper now uses figures/figure1/; analysis/check_figure1.py reuses this curve computation.

Writes figures/unseen_lead.tex: the paper's primary comparison on unseen tasks, designed as the opening figure.

Shinoda sensei's final directions (v5) make the lead-FPR comparison of a monitor under its original alarm rule the
primary evidence. One panel per policy, with no box or grid: Hide-and-Seek's own band under the published 30/70
calibration split (R27b: 20 random assignments, each the mean of the three models at each calibration target) against
the elapsed-time timer E (R18). The line is the median over assignments and the ribbon their full range, drawn where at
least 15 of the 20 assignments reach that test FPR: the tightest calibrated band still realizes a nonzero FPR on new
tasks, so the curves are not extended to zero. Timer G, which is told the task's time limit, stays as a thin gray dashed
line because the median band does not clear it. Lead is in % of the time limit. The dot is the band calibrated for the
5% target (median FPR and lead over assignments).

With an example file, a strip above the curves shows one failed rollout of an unseen task: four frames, a timeline with
the real alarms of the primary comparison (R27b's representative 30/70 assignment: the ensemble band and E at alpha =
0.05), and the warning each leaves before the time limit. The example JSON holds task, rollout_id, policy, horizon, L,
band_alarm, timer_alarm (null or L: E gives no warning), seconds_per_inference, frames {"start", "band", "timer", "limit"}
(image paths) and frame_inferences (the inference of each frame).

Usage: python3 analysis/unseen_lead_figure.py <seen_unseen_tables_r18.json> <rldx_e1b_r18.json>
       <seen_unseen_tables_r27b.json> <rldx_e1b_r27b.json> figures/unseen_lead.tex [example.json]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lead_fpr_figure as lf  # noqa: E402

XMAX = lf.XMAX
YMAX = 45.0
HS_C, TIM_C = "blue!70!black", lf.TIM_C
G_C = "black!45"

# Direct labels per panel, in axis coordinates (FPR as a fraction, lead in %): (x, y, anchor).
LABELS = {
    "XR-1": dict(band=(0.003, 37.5, "south west"), E=(0.150, 15.5, "north east"), G=(0.003, 28.0, "south west"), rng=None),
    "RLDX-1": dict(band=(0.003, 37.5, "south west"), E=(0.150, 7.0, "north east"), G=(0.003, 28.0, "south west"), rng=None),
}
MIN_ASSIGNMENTS = 15


def pct(points):
    return [(x, 100.0 * y) for x, y, *_ in points]


def coords(points):
    return " ".join(f"({x:.4f},{y:.3f})" for x, y in points)


def axis_coords(points):
    return " ".join(f"(axis cs:{x:.4f},{y:.3f})" for x, y in points)


def published_curve(r27b, grid=np.linspace(0.0, XMAX, 301)):
    """Median, min and max over the 30/70 assignments' curves, where at least MIN_ASSIGNMENTS reach the FPR (in %)."""
    Y = []
    for row in r27b["published"]:
        pts = np.array(sorted((q["fpr"], q["mean_lead"]) for q in row["mean_curve"]))
        Y.append(np.where((grid >= pts[0, 0]) & (grid <= pts[-1, 0]), np.interp(grid, pts[:, 0], pts[:, 1]), np.nan))
    Y = np.array(Y)
    keep = (~np.isnan(Y)).sum(axis=0) >= MIN_ASSIGNMENTS
    xs = grid[keep]
    return xs, 100 * np.nanmedian(Y[:, keep], axis=0), 100 * np.nanmin(Y[:, keep], axis=0), 100 * np.nanmax(Y[:, keep], axis=0)


def target_point(r27b, alpha=lf.ALPHA):
    """Median FPR and lead (%) over assignments of the band calibrated for the 5% target."""
    pts = [next(q for q in row["mean_curve"] if abs(q["alpha"] - alpha) < 1e-9) for row in r27b["published"]]
    return float(np.median([q["fpr"] for q in pts])), 100 * float(np.median([q["mean_lead"] for q in pts]))


def strip(ex):
    """The rollout strip: frames, connectors to a timeline, and each alarm's warning before the limit (mm)."""
    W, fw = 88.0, 21.0
    gap = (W - 4 * fw) / 3
    cx = [fw / 2 + i * (fw + gap) for i in range(4)]
    L_, spi = ex["L"], ex["seconds_per_inference"]
    ba, ea = ex["band_alarm"], ex["timer_alarm"]
    e_warns = ea is not None and ea < L_
    tx = lambda t: 0.6 + (W - 1.2) * (t - 1) / (L_ - 1)
    yf, yt = 11.6, 8.6                                  # frame bottoms, timeline
    lim = "green!50!black"
    tags = (("start", "white", "black", "black!45"), ("Hide-and-Seek alarm", HS_C, "white", HS_C),
            (("Timer E alarm" if e_warns else "E still silent"), TIM_C if e_warns else "white",
             "white" if e_warns else "black", TIM_C if e_warns else "black!45"), ("time limit", lim, "white", lim))
    keys = ("start", "band", "timer", "limit")
    out = [r"\begin{tikzpicture}[x=1mm, y=1mm, font=\scriptsize]"]
    for i, k in enumerate(keys):
        t = ex["frame_inferences"][k]
        tag, fill, text, line = tags[i]
        out += [rf"\node[inner sep=0, anchor=south] (f{i}) at ({cx[i]:.2f},{yf}) {{\includegraphics[width={fw}mm]{{{ex['frames'][k]}}}}};",
                rf"\draw[black!30, line width=0.3pt] (f{i}.south west) rectangle (f{i}.north east);",
                rf"\node[anchor=north west, inner sep=1pt, fill={fill}, text={text}, rounded corners=0.5pt] at ([xshift=0.4mm, yshift=-0.4mm]f{i}.north west) {{{tag}}};",
                rf"\draw[{line}, thin] (f{i}.south) -- ({tx(t):.2f},{yt});"]
    out.append(rf"\draw[black!50, line width=0.6pt] ({tx(1):.2f},{yt}) -- ({tx(L_):.2f},{yt});")
    out.append(rf"\fill[{HS_C}, draw=white, line width=0.4pt] ({tx(ba):.2f},{yt}) circle (0.95mm);")
    if e_warns:
        out.append(rf"\fill[{TIM_C}, draw=white, line width=0.4pt] ({tx(ea):.2f},{yt}) circle (0.95mm);")
    out.append(rf"\fill[{lim}, draw=white, line width=0.4pt] ({tx(L_):.2f},{yt}) circle (0.95mm);")
    y1 = 5.2
    out += [rf"\draw[{HS_C}, line width=1pt] ({tx(ba):.2f},{y1 + 1.2}) -- ({tx(ba):.2f},{y1}) -- ({tx(L_):.2f},{y1}) -- ({tx(L_):.2f},{y1 + 1.2});",
            rf"\node[anchor=north, inner sep=0.8pt, text={HS_C}, font=\footnotesize\bfseries] at ({(tx(ba) + tx(L_)) / 2:.2f},{y1 - 0.2}) {{Hide-and-Seek: {(L_ - ba) * spi:.1f}\,s of warning}};"]
    if e_warns:
        y2 = 0.0
        out += [rf"\draw[{TIM_C}, line width=0.8pt] ({tx(ea):.2f},{y2 + 1.0}) -- ({tx(ea):.2f},{y2}) -- ({tx(L_):.2f},{y2}) -- ({tx(L_):.2f},{y2 + 1.0});",
                rf"\node[anchor=east, inner sep=1pt, text={TIM_C}] at ({tx(ea) - 0.4:.2f},{y2 + 0.4}) {{Timer E: {(L_ - ea) * spi:.1f}\,s}};"]
    else:
        out.append(rf"\node[anchor=west, inner sep=1pt, text={TIM_C}] at ({tx(1):.2f},{y1 - 1.8}) {{Timer E: no warning}};")
    out.append(r"\end{tikzpicture}\\[2pt]")
    return out


def main(xr1_18, rldx_18, xr1_27b, rldx_27b, out_path, example=None):
    load = lambda p, k: json.loads(Path(p).read_text())[k]
    ex = None if example is None else json.loads(Path(example).read_text())
    panels = [("XR-1", load(xr1_18, "r18"), load(xr1_27b, "r27b")), ("RLDX-1", load(rldx_18, "r18"), load(rldx_27b, "r27b"))]
    L = ["% Generated by analysis/unseen_lead_figure.py: R18 (timers' curves), R27b (Hide-and-Seek's own band under the published",
         "% 30/70 split: median and range over 20 random assignments, where at least 15 reach the FPR).",
         r"\begin{figure}[t]", r"\centering", *([] if ex is None else strip(ex)), r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=2 by 1, horizontal sep=0.45cm},",
         rf"  width=0.575\columnwidth, height={'3.35cm' if ex else '4.3cm'}, xmin=0, xmax={XMAX}, ymin=0, ymax={YMAX:g},",
         r"  axis lines=left, axis line style={black!55, -}, tick style={black!55}, major tick length=2pt,",
         r"  xtick={0,0.05,0.1,0.15}, xticklabels={0,5,10,15}, ytick={0,20,40},",
         r"  tick label style={font=\footnotesize, text=black!70}, label style={font=\footnotesize},",
         r"  title style={font=\small\bfseries, yshift=-3pt}, ylabel shift=-4pt, clip=true]"]
    for i, (name, r18, r27b) in enumerate(panels):
        opts = [f"title={{{name}}}", r"ylabel={Lead (\% of limit)}" if i == 0 else "yticklabels={}"]
        L.append(r"\nextgroupplot[" + ", ".join(opts) + "]")
        te, tg = pct(lf.timer(r18, "unseen", "E")), pct(lf.timer(r18, "unseen", "G"))
        xs, med, lo, hi = published_curve(r27b)
        step = max(1, len(xs) // 90)
        idx = list(range(0, len(xs), step)) + ([len(xs) - 1] if (len(xs) - 1) % step else [])
        ribbon = [(xs[k], hi[k]) for k in idx] + [(xs[k], lo[k]) for k in reversed(idx)]
        L.append(r"\addplot[fill=blue!16, draw=none, forget plot] coordinates {" + coords(ribbon) + r"} --cycle;")
        L.append(rf"\draw[black!30, densely dotted] (axis cs:0.05,0) -- (axis cs:0.05,{YMAX:g});")
        L.append(rf"\addplot[{G_C}, thin, densely dashed] coordinates {{{coords(tg)}}};")
        L.append(rf"\addplot[{TIM_C}, line width=1.5pt] coordinates {{{coords(te)}}};")
        L.append(rf"\addplot[{HS_C}, line width=1.9pt, line join=round] coordinates {{{coords([(xs[k], med[k]) for k in idx])}}};")
        px, py = target_point(r27b)
        L.append(rf"\addplot[only marks, mark=*, mark size=2.2pt, mark options={{draw=white, line width=0.5pt}}, {HS_C}, forget plot] coordinates {{({px:.4f},{py:.3f})}};")
        spec = LABELS[name]
        x, y, a = spec["band"]
        L.append(rf"\node[font=\footnotesize\bfseries, text={HS_C}, inner sep=1pt, anchor={a}, align=right] at (axis cs:{x:.4f},{y:.2f}) {{Hide-and-Seek}};")
        x, y, a = spec["E"]
        L.append(rf"\node[font=\footnotesize\bfseries, text={TIM_C}, inner sep=1pt, anchor={a}] at (axis cs:{x:.4f},{y:.2f}) {{Timer E}};")
        x, y, a = spec["G"]
        L.append(rf"\node[font=\scriptsize, text=black!60, inner sep=1pt, anchor={a}] at (axis cs:{x:.4f},{y:.2f}) {{Timer G (told limit)}};")
        if spec["rng"]:
            x, y, a = spec["rng"]
            L.append(rf"\node[font=\scriptsize\itshape, text={HS_C}, inner sep=1pt, anchor={a}] at (axis cs:{x:.4f},{y:.2f}) {{shaded: range over 20 splits}};")
    L += [r"\end{groupplot}",
          r"\node[anchor=north, font=\footnotesize, inner sep=0pt] at ([xshift=0.225cm, yshift=-11pt]group c1r1.south east) {Realized test false-positive rate (\%)};",
          r"\end{tikzpicture}",
          r"\caption{A failed XR-1 rollout of an unseen task (\emph{DeliverStraw}, chosen for illustration) and, below, warning",
          r"lead against test FPR: Hide-and-Seek's original alarm rule (published 30/70 split; median and range of 20 random",
          r"splits; dot: 5\% target) against the elapsed-time timer E.}",
          r"\label{fig:unseen}", r"\vspace{-14pt}", r"\end{figure}", ""]
    Path(out_path).write_text("\n".join(L))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:7])
