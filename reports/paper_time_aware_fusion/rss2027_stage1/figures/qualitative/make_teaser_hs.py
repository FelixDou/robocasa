"""Writes figures/teaser.tex (Fig. 1) from a TSUBAME scan of Hide-and-Seek + P test failures.

Usage: python3 -I make_teaser_hs.py [rank] [--hs2]
  default: hs/candidates.json (make_hs_teaser_data.py), rank 4 = CloseToasterOvenDoor;
  --hs2:   hs2/candidates.json (scan_teaser_candidates.py), whose candidates carry a silent success of
           the same task that starts near the failure's score and rises towards tau_s.
The chosen rollout's four frames are copied to frames_hs/f1.png ... f4.png.

Layout (top to bottom): frames; the score panel with its own time axis right below the curves;
the per-task timer P lane; the fused-monitor lane; the extra-warning and timer-lead arrows.
"""
import json
import math
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
args = [a for a in sys.argv[1:] if not a.startswith("--")]
SRC = "hs2" if "--hs2" in sys.argv else "hs"
RANK = int(args[0]) if args else 4
d = json.loads((HERE / SRC / "candidates.json").read_text())
c = next(x for x in d["candidates"] if x["rank"] == RANK)
task, H, L = c["task"], c["horizon"], c["L"]
aS, aP = c["alarm_score"], c["alarm_P"]
assert L == H and aS < aP <= H
W = 87.6                                       # plot = figure width in mm (column width 252 pt = 88.57 mm):
                                               # frames, axes and bars all start on the column's left edge
T0 = 1                                         # first policy inference: the axis starts here
k = W / (H - T0)                               # mm per inference
X = lambda mm: round(mm / k, 3)                # a length in mm, in inference units

f = c["score_running_max"]
# The success drawn in green. hs2: the scan's choice (silent, starts near the failure's score, rises
# most of the way to tau_s). hs: the silent success that starts closest to the failure's score, from
# hs/successes.json (dump_task_successes.py) when it covers the task.
if SRC == "hs2":
    succ = dict(c["success"], set="test")
else:
    succ = dict(c["success"], set="test")
    sj = HERE / "hs" / "successes.json"
    if sj.exists():
        sd = json.loads(sj.read_text())
        pool = [x for x in sd["successes"] if sd["task"] == task and x["silent"] and x["L"] >= 6]
        if pool:
            succ = min(pool, key=lambda x: (x["set"] != "test", abs(x["score_running_max"][0] - f[0]), -x["L"]))
s = succ["score_running_max"]
tau = c["tau"]

# Hide-and-Seek alone at its own 5% calibrated threshold (scan_teaser_candidates.py): its alarm on
# this failure, from the same running-max curve, and its recall on the test set.
alone = json.loads((HERE / "hs2" / "candidates.json").read_text())["alone"]["calibrated"]
a_alone = next((t for t, v in enumerate(f, 1) if v >= alone["tau"]), None)

# ---------------------------------------------------------------- geometry (y in mm)
Y_ARR, Y_FUS, Y_TIM, Y_AX = 0.0, 4.6, 11.0, 19.6
Y0, Y1 = 20.8, 31.2                            # score curves
Y_TOP, Y_FR = 34.6, 37.7                       # top of the score panel, bottom of the frames
lo, hi = min(f + s), max(f + s)
Y = lambda v: round(Y0 + (v - lo) / (hi - lo) * (Y1 - Y0), 3)
yt = Y(tau)
f0, f1 = f[aS - 2], f[aS - 1]                  # crossing of tau between aS - 1 and aS (shaded excess)
tc = round(aS - 1 + (tau - f0) / (f1 - f0), 3)

ts = [max(1, round(0.15 * H)), aS, aP, L]
names = c.get("frames") or {str(t): f"r{RANK}_{task}_t{t}.png" for t in ts}
assert sorted(int(t) for t in names) == ts, (names, ts)
dst = HERE / "frames_hs"
dst.mkdir(exist_ok=True)
for i, t in enumerate(ts, 1):
    shutil.copyfile(HERE / SRC / "frames" / names[str(t)], dst / f"f{i}.png")


def plot(v, start=1):
    return " ".join(f"({t},{Y(x)})" for t, x in enumerate(v, 1) if t >= start)


gap = 1.2                                      # frames span the plot exactly: first image starts
fw = round((W - 3 * gap) / 4, 3)               # on the y-axis, last one ends at H_k (mm)
centers = [round(T0 + X(fw / 2 + i * (fw + gap)), 3) for i in range(4)]
yticks = [v for v in range(max(1, math.ceil(lo)), math.floor(hi) + 1)]   # labels inside; 0 would sit on the curves
# frame: border colour / border width / badge fill / badge text colour / badge text
style = [("gray!45", "0.3pt", "white", "black", f"$t={ts[0]}$"),
         ("alm", "0.9pt", "alm", "white", f"$t={ts[1]}$: fused alarm"),
         ("tim", "0.9pt", "tim", "white", f"$t={ts[2]}$: P alarms"),
         ("black!80", "0.6pt", "black!80", "white", f"$t={ts[3]}$: time limit")]
frames = "\n".join(
    rf"""\node[inner sep=0, anchor=south] (f{i}) at ({cx}, {Y_FR})
  {{\includegraphics[width={fw}mm]{{figures/qualitative/frames_hs/f{i}.png}}}};
\draw[{bc}, line width={bw}] (f{i}.south west) rectangle (f{i}.north east);
\node[anchor=north west, inner sep=1.1pt, fill={bf}, text={bt}, font=\tiny, rounded corners=0.6pt]
  at ([xshift=0.5mm, yshift=-0.5mm]f{i}.north west) {{{lab}}};
\draw[{bc}, thin] (f{i}.south) -- ({t}, {Y_TOP + 0.2});"""
    for i, (t, cx, (bc, bw, bf, bt, lab)) in enumerate(zip(ts, centers, style), 1))
ticks = ", ".join(str(t) for t in [T0] + ts[:3])
if a_alone == aS:
    alone_txt = (rf"Hide-and-Seek alone, at its own 5\% FPR threshold, alarms at the same $t$ here but "
                 rf"catches only {round(100 * alone['recall'])}\% of test failures.")
else:
    alone_txt = (rf"Hide-and-Seek alone, at its own 5\% FPR threshold, alarms at "
                 rf"{'$t=' + str(a_alone) + '$' if a_alone else 'no inference'} here and catches only "
                 rf"{round(100 * alone['recall'])}\% of test failures.")

tex = rf"""% Fig. 1: one failed {task} test rollout of XR-1 (H_k = {H} inferences), generated by
% figures/qualitative/make_teaser_hs.py (rank {RANK}, source {SRC}/candidates.json; TSUBAME scans with P and
% Hide-and-Seek + P refit at alpha = 0.05 on the E1 calibration set, checked against review_analyses.json R1).
% Rollout {c['rollout_id']}. Hide-and-Seek ensemble score (running max) crosses tau_s = {tau:.3f} at
% t = {aS}; P alarms at t = {aP}; the fused monitor's own timer at t = {c['alarm_fused_timer']}. Hide-and-Seek alone
% (tau = {alone['tau']:.3f}, 5% calibrated) alarms at t = {a_alone}; test recall {alone['recall']}.
% Success {succ['rollout_id']} ({succ['set']} set, L = {succ['L']}).
% Drawn at column width (x: {k:.4f} mm per inference, y in mm). Needs tikz, graphicx.
\begin{{figure}}[t]
\centering
\colorlet{{mon}}{{blue!65!black}}\colorlet{{tim}}{{orange!85!black}}\colorlet{{alm}}{{red!75!black}}\colorlet{{suc}}{{green!45!black}}%
\begin{{tikzpicture}}[x={k:.4f}mm, y=1mm, font=\scriptsize,
  ttl/.style={{anchor=south west, inner sep=0.6pt, font=\scriptsize}},
  bar/.style={{line width=2.6pt, line cap=butt}},
  dot/.style={{draw=white, line width=0.5pt}}]
% ---------------------------------------------------------------- the extra warning, across panels
\fill[red!6] ({aS}, {Y_FUS - 1.6}) rectangle ({aP}, {Y_TOP});
% ---------------------------------------------------------------- frames
{frames}
% ---------------------------------------------------------------- score panel and its time axis
\node[ttl, mon] at ({T0}, {Y1 + 0.6}) {{\textbf{{Monitor}}: Hide-and-Seek score $s_t$}};
\fill[blue!13] ({tc}, {yt}) -- plot coordinates {{{plot(f, aS)}}} -- ({H}, {yt}) -- cycle;
\draw[gray!65, dashed] ({T0}, {yt}) -- ({H}, {yt});
\node[anchor=south east, inner sep=0.8pt, text=gray!45!black, font=\scriptsize] at ({H}, {yt}) {{threshold $\tau_s$}};
\draw[gray!60] ({T0}, {Y_AX}) -- ({T0}, {Y1 + 0.3});
\foreach \v/\y in {{{', '.join(f'{v}/{Y(v)}' for v in yticks)}}} {{\draw[gray!60] ({T0}, \y) -- ({T0 + X(0.8)}, \y)
  node[right, inner sep=0.8pt, font=\scriptsize, text=black!70] {{\v}};}}
\draw[mon, line width=1.1pt, line join=round] plot coordinates {{{plot(f)}}};
\node[mon, anchor=south east, inner sep=0.8pt, font=\scriptsize] at ({H}, {Y(f[-1]) + 0.3}) {{failure}};
\draw[suc, line width=0.8pt, line join=round] plot coordinates {{{plot(s)}}};
\fill[suc, dot] ({len(s)}, {Y(s[-1])}) circle (0.75mm);
\node[anchor=west, inner sep=0.8pt, text=suc, font=\scriptsize] at ({len(s) + X(0.6)}, {Y(s[-1]) - 0.3}) {{a success of the same task stops at $t={len(s)}$}};
\fill[alm, dot] ({aS}, {Y(f[aS - 1])}) circle (0.95mm);
\draw[gray!60] ({T0}, {Y_AX}) -- ({H}, {Y_AX});
\foreach \x in {{{T0},...,{H}}} {{\draw[gray!45] (\x, {Y_AX}) -- (\x, {Y_AX - 0.45});}}
\draw[gray!60] ({T0}, {Y_AX}) -- ({T0}, {Y_AX - 0.8}) node[below right, xshift=-0.8pt, inner sep=0.8pt, font=\scriptsize, text=black!70] {{{T0}}};
\foreach \x in {{{', '.join(str(t) for t in ts[:3])}}} {{\draw[gray!60] (\x, {Y_AX}) -- (\x, {Y_AX - 0.8})
  node[below, inner sep=0.8pt, font=\scriptsize, text=black!70] {{\x}};}}
\draw[gray!60] ({H}, {Y_AX}) -- ({H}, {Y_AX - 0.8}) node[below left, xshift=0.8pt, inner sep=0.8pt, font=\scriptsize, text=black!70] {{$H_k = {H}$}};
\node[below, inner sep=0.8pt, font=\scriptsize, text=black!70] at ({(aS + aP) / 2}, {Y_AX - 0.8}) {{policy inference $t$}};
% ---------------------------------------------------------------- per-task timer P
\node[ttl, tim] at ({T0}, {Y_TIM + 1.6}) {{\textbf{{Per-task timer P}}: $t \ge c_k H_k$}};
\draw[bar, gray!28] ({T0}, {Y_TIM}) -- ({H}, {Y_TIM});
\draw[bar, tim] ({aP}, {Y_TIM}) -- ({H}, {Y_TIM});
\fill[tim, dot] ({aP}, {Y_TIM}) circle (0.95mm);
% ---------------------------------------------------------------- fused monitor
\node[ttl, alm] at ({T0}, {Y_FUS + 1.6}) {{\textbf{{Fused monitor}}: first of $s_t > \tau_s$ and its timer}};
\draw[bar, gray!28] ({T0}, {Y_FUS}) -- ({H}, {Y_FUS});
\draw[bar, alm] ({aS}, {Y_FUS}) -- ({H}, {Y_FUS});
\fill[alm, dot] ({aS}, {Y_FUS}) circle (0.95mm);
% ---------------------------------------------------------------- leads
\draw[{{Stealth[length=1.4mm]}}-{{Stealth[length=1.4mm]}}, alm, thick] ({aS}, {Y_ARR}) -- ({aP}, {Y_ARR})
  node[midway, below, inner sep=1pt] {{extra warning: {aP - aS} inferences ({0.8 * (aP - aS):.1f}\,s)}};
\draw[{{Stealth[length=1.4mm]}}-{{Stealth[length=1.4mm]}}, tim, thick] ({aP}, {Y_ARR}) -- ({H}, {Y_ARR})
  node[midway, below, inner sep=1pt] {{lead of P alone}};
\end{{tikzpicture}}
\caption{{Every failure runs to its time limit $H_k$, so a per-task timer P that alarms once an
attempt outlasts the task's successes flags all of them; a monitor helps only by alarming
\emph{{earlier}}. We fuse it with P (first alarm wins, 5\% FPR target) and measure the extra
warning. Example: a failed \emph{{{task}}} test rollout. {alone_txt}}}
\label{{fig:qualitative}}
\vspace{{-14pt}}
\end{{figure}}
"""
(HERE.parent / "teaser.tex").write_text(tex)
print(f"wrote teaser.tex for {task} ({c['rollout_id']}, {SRC} rank {RANK}): score {aS}, P {aP}, H {H}, "
      f"alone {a_alone}, success {succ['rollout_id']} L={succ['L']}")
