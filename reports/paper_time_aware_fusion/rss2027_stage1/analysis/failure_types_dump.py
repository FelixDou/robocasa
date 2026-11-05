"""Alarm times of P, Hide-and-Seek + P and SAFE + P for every XR-1 test failure, for the
failure-type analysis (Shinoda review, 2026-11-05). Runs on TSUBAME; a login node is enough.

Refits P, SAFE + P and Hide-and-Seek + P at alpha = 0.05 on the E1 calibration set exactly as
review_analyses.py R1 does, checks the test-set results against review_analyses.json (run
xr1_review_analyses_20261028_155557), and stops if they differ (same checks as
figures/qualitative/make_hs_teaser_data.py). It then writes, per test failure, the alarm indices
(in inferences) and copies the point-of-no-return key, which maps the 48 labeled videos to rollouts.

Run from the Mac:
  ssh tsubame /gs/bs/tga-shinoda/felid/envs/robocasa_openpi/bin/python -u - < failure_types_dump.py
  rsync -av tsubame:/gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/failure_types/ failure_types/
"""
import json
import shutil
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
KEY = Path("/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_no_return_labeling/key/key.json")
OUT = Path("/gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/failure_types")
HS = chs.PRIMARY
WANT = {"P": (0.2252, 21), "safe": (0.255, 23), HS: (0.2961, 23)}
WANT_PATH = {"P": (0.0726, None, None), "safe": (0.0868, 0.0404, 10.0), HS: (0.2844, 0.0674, 2.0)}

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
a_P = cl.timer_idx(c, rho, det["P"]["lam"])
a_T = cl.timer_idx(c, rho, d["lam"])
a_S = cl.first_vec(c, tau)
a_safe = cl.alarm_vec(C["safe"], rho, det["safe"]["lam"], det["safe"]["u"], det["safe"]["s"])

# Input ablations of Hide-and-Seek, fused with P the same way (Table III: first step FA 21 gain 0.001,
# zero input FA 23 gain 0.012, shuffle FA 24 gain 0.011 at the same target).
a_abl = {}
for key in (chs.ZERO, chs.SHUFFLE, chs.FIRST):
    Cc = cl.Cohort(te, key)
    _, dk = cl.fit_fast(cl.Cohort(cal, key), rk)
    e, _ = cl.evaluate_fast(Cc, rk, dk)
    print(f"ablation {key}: lead {e['mean_lead']} (gain {e['mean_lead'] - WANT['P'][0]:+.4f}), FP {e['fp']}",
          flush=True)
    a_abl[key] = cl.alarm_vec(Cc, cl.rho_rows(Cc, rk), dk["lam"], dk["u"], dk["s"])
    det[key] = dk


def num(x):
    x = float(x)
    return None if not np.isfinite(x) else x


rows = []
for i, r in enumerate(te):
    if not r["failed"]:
        continue
    rows.append(dict(rollout_id=r["rollout_id"], task=r["task_name"], task_type=r.get("task_type"),
                     horizon=int(r["horizon"]), L=int(r["L"]),
                     c_P=float(min(1.0, rk[r["task_name"]] + det["P"]["lam"])),
                     c_fused=float(min(1.0, rk[r["task_name"]] + d["lam"])),
                     alarm_P=num(a_P[i]), alarm_hs_score=num(a_S[i]), alarm_hs_timer=num(a_T[i]),
                     alarm_safe_plus_P=num(a_safe[i]),
                     **{f"alarm_{k}_plus_P": num(v[i]) for k, v in a_abl.items()}))

# Self-check: the mean lead of each monitor recomputed from the dumped rows.
for name, f in (("P", lambda x: x["alarm_P"]), ("safe", lambda x: x["alarm_safe_plus_P"]),
                (HS, lambda x: min(v for v in (x["alarm_hs_score"], x["alarm_hs_timer"]) if v is not None)
                 if (x["alarm_hs_score"], x["alarm_hs_timer"]) != (None, None) else None)):
    lead = [0.0 if f(x) is None else max(0.0, (x["L"] - f(x)) / x["horizon"]) for x in rows]
    print(f"recomputed mean lead {name}: {np.mean(lead):.4f} over {len(rows)} failures", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "test_failure_alarms.json").write_text(json.dumps(dict(
    source="review_analyses.py R1 refit at alpha 0.05 (E1 calibration), test set; indices are inferences (1-based)",
    paths={k: cl.det_json(v) for k, v in det.items()}, tau_hs=tau, failures=rows), indent=1, default=float))
shutil.copy(KEY, OUT / "no_return_key.json")
print("wrote", OUT / "test_failure_alarms.json", "and", OUT / "no_return_key.json")
