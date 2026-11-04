"""Second scan for Fig. 1 (RSS draft): find a test failure where Hide-and-Seek + P alarms well before P
AND a silent success of the same task whose score starts near the failure's and then rises towards
tau_s (CloseToasterOvenDoor has only flat silent successes). Also gives, for each candidate, when
Hide-and-Seek ALONE would alarm: at its own 5% calibrated threshold, and at a threshold matched to
the fused monitor's test false alarms. Runs on TSUBAME; a login node is enough.

Same inputs and checks as make_hs_teaser_data.py (P and Hide-and-Seek + P refit at alpha = 0.05 on
the E1 calibration set must reproduce review_analyses.json R1, or the script stops).

Run from the Mac:
  ssh tsubame /gs/bs/tga-shinoda/felid/envs/robocasa_openpi/bin/python -u - < scan_teaser_candidates.py
  rsync -av tsubame:/gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/qualitative_hs2/ hs2/
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path("/gs/fs/tga-shinoda/felid/robocasa/scripts/xr1_lead_time")
sys.path.insert(0, str(REPO))
import confirm_hide_and_seek as chs  # noqa: E402
import confirm_lead as cl  # noqa: E402
import quantile_timer as qt  # noqa: E402

E1 = Path("/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_lead_calibration_20261020_001108")
SCORES = Path("/gs/bs/tga-shinoda/felid/robocasa_checkpoints/safe/xr1_amend2_hide_and_seek_20261022_214209/scores")
BUNDLE = Path("/gs/bs/tga-shinoda/felid/robocasa_checkpoints/safe/"
              "xr1_prospective_matched_fpr_20260815_163700_calibration/runtime_bundle.json")
OUT = Path("/gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/qualitative_hs2")
HS, ALPHA = chs.PRIMARY, 0.05
WANT = {"P": (0.2252, 21), HS: (0.2961, 23)}
TOP, WITH_FRAMES = 20, 10

bundle = json.loads(BUNDLE.read_text())
rk = qt.rho(qt.dev_fractions(bundle), cl.PRIMARY_Q)
_, cal = cl.primary(E1 / "lead_analysis" / "calibration_predictions.jsonl", "calibration")
_, te = cl.primary(E1 / "lead_analysis" / "test_predictions.jsonl", "test")
chs.attach(cal, chs.load_scores(SCORES / "lead_calibration_predictions.jsonl"), "calibration")
chs.attach(te, chs.load_scores(SCORES / "confirmatory_test_predictions.jsonl"), "test")

Ccal, c = cl.Cohort(cal, HS), cl.Cohort(te, HS)
tm, fu = cl.fit_fast(Ccal, rk)
for name, d in (("P", tm), (HS, fu)):
    e, _ = cl.evaluate_fast(c, rk, d)
    if (e["mean_lead"], e["fp"]) != WANT[name]:
        raise SystemExit(f"{name}: got {(e['mean_lead'], e['fp'])}, want {WANT[name]}")
    print(f"check {name}: lead {e['mean_lead']}, FP {e['fp']} (path {cl.det_json(d)})", flush=True)

rho = cl.rho_rows(c, rk)
tau = fu["u"] + fu["s"] * fu["lam"]
a_P = cl.timer_idx(c, rho, tm["lam"])
a_T = cl.timer_idx(c, rho, fu["lam"])
a_S = cl.first_vec(c, tau)

# Hide-and-Seek alone, constant threshold on the running max (as in Table I):
# (i) split-conformal at 5% on the calibration successes; (ii) matched to the fused monitor's test FP.
Ms = np.sort(Ccal.M[~Ccal.failed])
k = math.ceil((len(Ms) + 1) * (1 - ALPHA))
tau_alone = float(np.nextafter(Ms[k - 1], np.inf)) if k <= len(Ms) else math.inf
fp_fused = int(((np.minimum(a_T, a_S) <= c.L) & ~c.failed).sum())
Mt = np.sort(c.M[~c.failed])[::-1]
tau_matched = float(np.nextafter(Mt[fp_fused], np.inf))       # exactly fp_fused successes reach it
alone = {}
for name, th in (("calibrated", tau_alone), ("matched", tau_matched)):
    a = cl.first_vec(c, th)
    hit = a <= c.L
    alone[name] = dict(tau=th, a=a, fp=int(hit[~c.failed].sum()), recall=round(float(hit[c.failed].mean()), 4),
                       mean_lead=round(float(np.where(hit, (c.L - a) / c.H, 0.0)[c.failed].mean()), 4))
    print(f"Hide-and-Seek alone ({name}): tau {th:.4f}, FP {alone[name]['fp']}, recall {alone[name]['recall']}, "
          f"lead {alone[name]['mean_lead']}", flush=True)


def rising_success(i):
    """Silent success of the same task starting near the failure's score that rises most towards tau."""
    f0 = float(c.R[i, 0])
    best = None
    for j, q in enumerate(te):
        if q["task_name"] != te[i]["task_name"] or q["failed"] or not c.M[j] < tau or q["L"] < 6:
            continue
        v = c.R[j, : q["L"]]
        start_gap = abs(float(v[0]) - f0)
        rise = (float(v[-1]) - float(v[0])) / max(1e-6, tau - float(v[0]))   # share of the way to tau
        key = (start_gap <= 0.15, rise, -start_gap)
        if best is None or key > best[0]:
            best = (key, j, start_gap, rise)
    return best


cands = []
for i, r in enumerate(te):
    if not r["failed"] or not a_S[i] < a_P[i]:
        continue
    H = int(r["horizon"])
    b = rising_success(i)
    cands.append(dict(i=i, atomic=r.get("task_type") == "atomic", extra=float((a_P[i] - a_S[i]) / H),
                      cross=float(a_S[i] / H), succ=b, good=bool(b and b[0][0] and b[3] >= 0.4)))
cands.sort(key=lambda x: (not x["good"], not x["atomic"], not 0.2 <= x["cross"] <= 0.6, -x["extra"]))
print(f"failures where the score alarms before P: {len(cands)}; with a good rising success: "
      f"{sum(x['good'] for x in cands)}", flush=True)


def frames_at(video, ts, L):
    import imageio.v2 as iio
    rd = iio.get_reader(video)
    try:
        n = rd.count_frames()
    except Exception:
        n = sum(1 for _ in rd)
        rd = iio.get_reader(video)
    want = {}
    for j, t in enumerate(ts):
        want.setdefault(int(min(n - 1, max(0, round((t - 1) / max(1, L - 1) * (n - 1))))), []).append(j)
    out = [None] * len(ts)
    for kf, fr in enumerate(rd):
        for j in want.get(kf, []):
            out[j] = fr
        if kf >= max(want):
            break
    return out


def find_video(r):
    v = r.get("video_path")
    if v and Path(v).exists():
        return v
    hits = sorted(E1.rglob(f"*{r['rollout_id']}*.mp4"))
    return str(hits[0]) if hits else None


(OUT / "frames").mkdir(parents=True, exist_ok=True)
rows = []
for rank, x in enumerate(cands[:TOP], 1):
    i, r = x["i"], te[x["i"]]
    H, L = int(r["horizon"]), int(r["L"])
    row = dict(rank=rank, task=r["task_name"], task_type=r.get("task_type"), rollout_id=r["rollout_id"],
               horizon=H, L=L, tau=tau, alarm_score=int(a_S[i]), alarm_P=int(a_P[i]),
               alarm_fused_timer=int(a_T[i]), extra_warning=x["extra"], good_success=x["good"],
               alone={k2: dict(tau=v["tau"], alarm=(int(v["a"][i]) if math.isfinite(v["a"][i]) else None))
                      for k2, v in alone.items()},
               score_running_max=[round(float(v), 4) for v in c.R[i, :L]], video=find_video(r))
    if x["succ"]:
        _, j, gap, rise = x["succ"]
        row["success"] = dict(rollout_id=te[j]["rollout_id"], L=int(te[j]["L"]), start_gap=round(gap, 4),
                              rise_to_tau=round(rise, 4),
                              score_running_max=[round(float(v), 4) for v in c.R[j, : int(te[j]["L"])]])
    if rank <= WITH_FRAMES and row["video"]:
        ts = [max(1, round(0.15 * H)), row["alarm_score"], row["alarm_P"], L]
        import imageio.v2 as iio
        row["frames"] = {}
        for t, fr in zip(ts, frames_at(row["video"], ts, L)):
            name = f"r{rank}_{r['task_name']}_t{t}.png"
            iio.imwrite(OUT / "frames" / name, fr)
            row["frames"][str(t)] = name
    rows.append(row)
    s = row.get("success", {})
    print(f"{rank:>2}. {r['task_name']:<28} {r.get('task_type', ''):<9} H={H:>3} score@{row['alarm_score']:<3} "
          f"P@{row['alarm_P']:<3} timer@{row['alarm_fused_timer']:<3} alone(cal)@{row['alone']['calibrated']['alarm']} "
          f"alone(matched)@{row['alone']['matched']['alarm']}  success: gap {s.get('start_gap')} "
          f"rise {s.get('rise_to_tau')} L={s.get('L')} good={x['good']}", flush=True)

(OUT / "candidates.json").write_text(json.dumps(dict(
    source="review_analyses.py R1 refit at alpha 0.05 (E1 calibration), test set",
    paths=dict(P=cl.det_json(tm), fused=cl.det_json(fu)), tau=tau,
    alone={k2: {kk: vv for kk, vv in v.items() if kk != "a"} for k2, v in alone.items()},
    candidates=rows), indent=1, default=float))
print("wrote", OUT / "candidates.json")
