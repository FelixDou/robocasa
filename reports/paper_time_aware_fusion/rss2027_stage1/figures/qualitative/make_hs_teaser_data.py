"""Data for Fig. 1 with Hide-and-Seek as the monitor (RSS draft). Runs on TSUBAME; a login node
is enough (a few seconds of numpy plus reading a few videos).

Refits P and Hide-and-Seek + P at alpha = 0.05 on the E1 calibration set exactly as
review_analyses.py R1 does (confirm_lead.fit_fast), checks the test-set results against
review_analyses.json (run xr1_review_analyses_20261028_155557), and stops if they differ. It then
ranks the test failures on which the Hide-and-Seek score alarms before P (atomic tasks first,
then largest extra warning), and for the top candidates writes the score curves, the alarm times,
one silent success of the same task, and four video frames (early, score alarm, P alarm, limit).

Run from the Mac:
  ssh tsubame /gs/bs/tga-shinoda/felid/envs/robocasa_openpi/bin/python -u - < make_hs_teaser_data.py
Output: /gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/qualitative_hs/ (candidates.json, frames/).
"""
import json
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
OUT = Path("/gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/qualitative_hs")
HS = chs.PRIMARY
# review_analyses.json R1 at alpha = 0.05: (mean lead, false alarms) on the test set, and the paths.
WANT = {"P": (0.2252, 21), "safe": (0.255, 23), HS: (0.2961, 23)}
WANT_PATH = {"P": (0.0726, None, None), "safe": (0.0868, 0.0404, 10.0), HS: (0.2844, 0.0674, 2.0)}
TOP, WITH_FRAMES = 8, 5

bundle = json.loads(BUNDLE.read_text())
rk = qt.rho(qt.dev_fractions(bundle), cl.PRIMARY_Q)
_, cal = cl.primary(E1 / "lead_analysis" / "calibration_predictions.jsonl", "calibration")
_, te = cl.primary(E1 / "lead_analysis" / "test_predictions.jsonl", "test")
chs.attach(cal, chs.load_scores(SCORES / "lead_calibration_predictions.jsonl"), "calibration")
chs.attach(te, chs.load_scores(SCORES / "confirmatory_test_predictions.jsonl"), "test")

det = {}
for key in ("safe", HS):
    det["P"], det[key] = cl.fit_fast(cl.Cohort(cal, key), rk)
C = {key: cl.Cohort(te, key) for key in ("safe", HS)}
for name in ("P", "safe", HS):
    d = det[name]
    lam, u, s = WANT_PATH[name]
    if round(d["lam"], 4) != lam or (u is not None and (d["u"] != u or d["s"] != s)):
        raise SystemExit(f"path of {name} differs from review_analyses.json: {d}")
    e, _ = cl.evaluate_fast(C["safe" if name == "P" else name], rk, d)
    if (e["mean_lead"], e["fp"]) != WANT[name]:
        raise SystemExit(f"{name}: got {(e['mean_lead'], e['fp'])}, want {WANT[name]}")
    print(f"check {name}: lead {e['mean_lead']}, FP {e['fp']} (path {cl.det_json(d)})", flush=True)

c = C[HS]
rho = cl.rho_rows(c, rk)
d = det[HS]
tau = d["u"] + d["s"] * d["lam"]
tau_safe = det["safe"]["u"] + det["safe"]["s"] * det["safe"]["lam"]
a_P = cl.timer_idx(c, rho, det["P"]["lam"])
a_fused_timer = cl.timer_idx(c, rho, d["lam"])
a_score = cl.first_vec(c, tau)
a_safe = cl.alarm_vec(C["safe"], rho, det["safe"]["lam"], det["safe"]["u"], det["safe"]["s"])

cands = []
for i, r in enumerate(te):
    if not r["failed"] or not a_score[i] < a_P[i]:
        continue
    H = int(r["horizon"])
    cands.append(dict(i=i, atomic=r.get("task_type") == "atomic",
                      extra=float((a_P[i] - a_score[i]) / H), cross=float(a_score[i] / H)))
# atomic first, then the score crossing in the middle of the rollout, then the largest extra warning
cands.sort(key=lambda x: (not x["atomic"], not 0.25 <= x["cross"] <= 0.75, -x["extra"]))
print(f"failures where Hide-and-Seek alarms before P: {len(cands)}", flush=True)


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
        k = int(min(n - 1, max(0, round((t - 1) / max(1, L - 1) * (n - 1)))))
        want.setdefault(k, []).append(j)
    out = [None] * len(ts)
    for k, fr in enumerate(rd):
        for j in want.get(k, []):
            out[j] = fr
        if k >= max(want):
            break
    return n, out


def find_video(r):
    v = r.get("video_path")
    if v and Path(v).exists():
        return v
    hits = sorted(E1.rglob(f"*{r['rollout_id']}*.mp4"))
    return str(hits[0]) if hits else None


(OUT / "frames").mkdir(parents=True, exist_ok=True)
rows = []
for rank, x in enumerate(cands[:TOP], 1):
    i = x["i"]
    r = te[i]
    H, L = int(r["horizon"]), int(r["L"])
    succ = [j for j, q in enumerate(te) if q["task_name"] == r["task_name"] and not q["failed"]]
    quiet = [j for j in succ if c.M[j] < tau]
    j = max(quiet, key=lambda j: te[j]["L"]) if quiet else min(succ, key=lambda j: c.M[j])
    s = te[j]
    row = dict(rank=rank, task=r["task_name"], task_type=r.get("task_type"), rollout_id=r["rollout_id"],
               horizon=H, L=L, tau=tau, tau_safe=tau_safe,
               c_P=float(min(1.0, rk[r["task_name"]] + det["P"]["lam"])),
               c_fused=float(min(1.0, rk[r["task_name"]] + d["lam"])),
               alarm_score=int(a_score[i]), alarm_P=int(a_P[i]), alarm_fused_timer=int(a_fused_timer[i]),
               alarm_safe_plus_P=float(a_safe[i]), extra_warning=x["extra"],
               score=[round(float(v), 4) for v in r[HS]],
               score_running_max=[round(float(v), 4) for v in c.R[i, :L]],
               success=dict(rollout_id=s["rollout_id"], L=int(s["L"]), silent=bool(c.M[j] < tau),
                            score_running_max=[round(float(v), 4) for v in c.R[j, : int(s["L"])]]),
               video=find_video(r))
    if rank <= WITH_FRAMES and row["video"]:
        ts = [max(1, round(0.15 * H)), row["alarm_score"], row["alarm_P"], L]
        n, frs = frames_at(row["video"], ts, L)
        import imageio.v2 as iio
        row["frames"] = {}
        for t, fr in zip(ts, frs):
            name = f"r{rank}_{r['task_name']}_t{t}.png"
            iio.imwrite(OUT / "frames" / name, fr)
            row["frames"][str(t)] = name
        row["video_frames"] = n
    rows.append(row)
    print(f"{rank}. {r['task_name']} ({r.get('task_type')}) H={H}: score alarm {row['alarm_score']}, "
          f"P {row['alarm_P']}, fused timer {row['alarm_fused_timer']}, extra {x['extra']:.3f}, "
          f"success L={s['L']} silent={row['success']['silent']}, video={'yes' if row['video'] else 'MISSING'}",
          flush=True)

(OUT / "candidates.json").write_text(json.dumps(dict(
    source="review_analyses.py R1 refit at alpha 0.05 (E1 calibration), test set",
    paths={k: cl.det_json(v) for k, v in det.items()}, candidates=rows), indent=1, default=float))
print("wrote", OUT / "candidates.json")
