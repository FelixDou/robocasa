"""Check figures/figure1/data against the saved evidence: R27b (Hide-and-Seek, 30/70 splits) and R18 (timers E, G).

Usage: python3 analysis/check_figure1.py <paper dir> <paper dir>/figures/figure1"""
import json, sys
from pathlib import Path
import numpy as np
paper, src = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(paper / "analysis"))
import unseen_lead_figure as u
import lead_fpr_figure as lf
EV = paper.parents[2].parent / "r22-fixed-paths" / "reports"
files = dict(xr1=("r18_lead_fpr_evidence/seen_unseen_tables_r18.json", "r27b_split_controls_evidence/seen_unseen_tables_r27b.json"),
             rldx1=("r18_lead_fpr_evidence/rldx_e1b_r18.json", "r27b_split_controls_evidence/rldx_e1b_r27b.json"))
def dat(p):
    return np.loadtxt(p, skiprows=1, ndmin=2)
for name, (f18, f27) in files.items():
    r18 = json.loads((EV / f18).read_text())["r18"]
    r27 = json.loads((EV / f27).read_text())["r27b"]
    xs, med, lo, hi = u.published_curve(r27)
    xp = 100 * xs
    m = dat(src / f"data/{name}_median.dat")
    r = dat(src / f"data/{name}_range.dat")
    n = len(m)
    up, dn = r[:n], r[n:][::-1]
    print(name, "curve FPR span evidence", round(xp[0], 3), round(xp[-1], 3), "| file", m[0, 0], m[-1, 0], "| n", n, "range rows", len(r))
    print("  median max|diff|", np.abs(np.interp(m[:, 0], xp, med) - m[:, 1]).max())
    if len(up) == n and len(dn) >= n:
        print("  upper  max|diff|", np.abs(np.interp(up[:, 0], xp, hi) - up[:, 1]).max())
        print("  lower  max|diff|", np.abs(np.interp(dn[:n, 0], xp, lo) - dn[:n, 1]).max())
    print("  range tail rows", r[n-1:n+2].tolist(), "last", r[-1].tolist())
    px, py = u.target_point(r27)
    print("  target evidence", round(100 * px, 3), round(py, 3), "| file", dat(src / f"data/{name}_target.dat").tolist())
    for T, key in (("E", "timer_e"), ("G", "timer_g")):
        ev = np.array(u.pct(lf.timer(r18, "unseen", T)))
        ev[:, 0] *= 100
        f = dat(src / f"data/{name}_{key}.dat")
        same = len(ev) == len(f) and np.abs(ev - f).max() < 0.006
        print(f"  timer {T}: rows evidence {len(ev)} file {len(f)} match {same}", "" if same else (ev[:3].tolist(), f[:3].tolist()))
    # is the plotted lead above E, and where the curves sit against G at 15%
    e = np.array(u.pct(lf.timer(r18, "unseen", "E"))); g = np.array(u.pct(lf.timer(r18, "unseen", "G")))
    print("  lead at 15%: median", round(med[-1], 2), "E", round(e[-1, 1], 2), "G", round(g[-1, 1], 2), "ymax of range", round(hi.max(), 2))
