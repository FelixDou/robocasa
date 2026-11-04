"""Hide-and-Seek score curves of every success of one task (E1 calibration and test sets), so
Fig. 1 can show a success whose score rises but stays below tau_s. Same inputs and path check as
make_hs_teaser_data.py. Logs go to stderr, the JSON to stdout.

Run from the Mac:
  ssh tsubame /gs/bs/tga-shinoda/felid/envs/robocasa_openpi/bin/python -u - CloseToasterOvenDoor \
      < dump_task_successes.py > hs/successes.json
"""
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/gs/fs/tga-shinoda/felid/robocasa/scripts/xr1_lead_time")
sys.path.insert(0, str(REPO))
import confirm_hide_and_seek as chs  # noqa: E402
import confirm_lead as cl  # noqa: E402
import quantile_timer as qt  # noqa: E402

E1 = Path("/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_lead_calibration_20261020_001108/lead_analysis")
SCORES = Path("/gs/bs/tga-shinoda/felid/robocasa_checkpoints/safe/xr1_amend2_hide_and_seek_20261022_214209/scores")
BUNDLE = Path("/gs/bs/tga-shinoda/felid/robocasa_checkpoints/safe/"
              "xr1_prospective_matched_fpr_20260815_163700_calibration/runtime_bundle.json")
HS = chs.PRIMARY
TASK = sys.argv[1]

with contextlib.redirect_stdout(sys.stderr):
    rk = qt.rho(qt.dev_fractions(json.loads(BUNDLE.read_text())), cl.PRIMARY_Q)
    _, cal = cl.primary(E1 / "calibration_predictions.jsonl", "calibration")
    _, te = cl.primary(E1 / "test_predictions.jsonl", "test")
    chs.attach(cal, chs.load_scores(SCORES / "lead_calibration_predictions.jsonl"), "calibration")
    chs.attach(te, chs.load_scores(SCORES / "confirmatory_test_predictions.jsonl"), "test")
    _, d = cl.fit_fast(cl.Cohort(cal, HS), rk)
if (round(d["lam"], 4), d["u"], d["s"]) != (0.2844, 0.0674, 2.0):
    raise SystemExit(f"Hide-and-Seek + P path differs from review_analyses.json: {d}")
tau = d["u"] + d["s"] * d["lam"]

out = []
for name, rows in (("test", te), ("calibration", cal)):
    for r in rows:
        if r["task_name"] == TASK and not r["failed"]:
            v = np.maximum.accumulate(np.asarray(r[HS], float))
            out.append(dict(set=name, rollout_id=r["rollout_id"], L=int(r["L"]), max=round(float(v.max()), 4),
                            silent=bool(v.max() < tau), score_running_max=[round(float(x), 4) for x in v]))
if not out:
    raise SystemExit(f"no successes for task {TASK!r}")
print(f"{TASK}: {len(out)} successes ({sum(o['silent'] for o in out)} below tau = {tau:.4f})", file=sys.stderr)
for o in out:
    print(f"  {o['set']:<11} {o['rollout_id']} L={o['L']:>3} max={o['max']:+.3f} silent={o['silent']}", file=sys.stderr)
json.dump(dict(task=TASK, tau=tau, successes=out), sys.stdout, indent=1)
