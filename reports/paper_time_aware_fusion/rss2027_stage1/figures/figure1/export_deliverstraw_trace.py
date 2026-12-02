"""Export the real XR-1 DeliverStraw (74717434c269675fe5e00a6f) Hide-and-Seek score s_t and
time-dependent conformal threshold zeta_t under R27b's representative 30/70 assignment (split 6).

Run on TSUBAME (CPU login node is enough, ~5 s):
  source /gs/bs/tga-shinoda/felid/robocasa_logs/eval/xr1_amend2_hide_and_seek_20261022_214209/paths.env
  source /gs/bs/tga-shinoda/felid/robocasa_logs/eval/xr1_r11_rows_20261030_220636/paths.env
  /gs/bs/tga-shinoda/felid/envs/vla_safe/bin/python -u /tmp/export_deliverstraw_trace.py \
    > /gs/bs/tga-shinoda/felid/robocasa_logs/eval/deliverstraw_trace.dat
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path("/gs/fs/tga-shinoda/felid/robocasa")
# Locate the r22-fixed-paths scripts (or main repo scripts) on TSUBAME
CANDIDATE_DIRS = [
    REPO / "scripts/xr1_lead_time",
    *sorted(Path("/gs/fs/tga-shinoda/felid").glob("robocasa_*/scripts/xr1_lead_time")),
]
SCRIPTS_DIR = None
for d in CANDIDATE_DIRS:
    if (d / "r27_band_split.py").exists():
        SCRIPTS_DIR = d
        sys.path.insert(0, str(d))
        sys.path.insert(0, str(d.parents[1]))
        break
else:
    raise SystemExit("Cannot find r27_band_split.py under /gs/fs/tga-shinoda/felid")

import confirm_lead as cl  # noqa: E402
import cross_task_lead as ctl  # noqa: E402
import r21_native_bands as r21  # noqa: E402
import r27_band_split as r27  # noqa: E402

conf_mod = r21.conformal()

RID = "74717434c269675fe5e00a6f"
TASK = "DeliverStraw"
FOLD = "3"
SPLIT_INDEX = 6  # R27b representative 30/70 assignment on XR-1
ALPHA = 0.05
SPI = 0.8        # 16 control steps at 20 Hz

E1_OUT = Path(os.environ["E1_OUT"])
XT_ROOT = Path(os.environ["XT_ROOT"])
FOLDS_PATH = SCRIPTS_DIR / "cross_task_folds.json"
folds_meta = json.loads(FOLDS_PATH.read_text())
held = {str(f["fold"]): set(f["held_out"]) for f in folds_meta["folds"]}
assert TASK in held[FOLD], f"{TASK} not in fold {FOLD}"

_, cal = cl.primary(E1_OUT / "calibration_predictions.jsonl", "calibration")
_, te = cl.primary(E1_OUT / "test_predictions.jsonl", "test")
wanted = {
    ctl.CAL_COHORT: {str(r["rollout_id"]) for r in cal},
    ctl.TEST_COHORT: {str(r["rollout_id"]) for r in te},
}

meta, norms, scores = ctl.load_fold_dir(str(XT_ROOT / f"fold_{FOLD}"), wanted)
n_det = norms["hide_and_seek"]


def ensemble_raw(rows, cohort_key):
    out = {}
    for r in rows:
        rid = str(r["rollout_id"])
        row = scores[cohort_key]["hide_and_seek"][rid]
        per = []
        for s in sorted(row["raw"]):
            st = n_det[s]["pooled"]
            per.append((np.asarray(row["raw"][s], float) - st["location"]) / st["scale"])
        out[rid] = np.mean(per, axis=0)
    return out


cal_scores = ensemble_raw(cal, ctl.CAL_COHORT)
te_scores = ensemble_raw(te, ctl.TEST_COHORT)

# Match r21.Design exactly: split all 38 tasks first, then restrict to fold 3's seen tasks.
ref_all, conf_all = r27.split_30_70(cal, r27.SPLIT_SEED + SPLIT_INDEX)
ref = [r for r in ref_all if r["task_name"] not in held[FOLD]]
conf = [r for r in conf_all if r["task_name"] not in held[FOLD]]
fit = conf_mod.calibrate_functional_threshold(
    [cal_scores[str(r["rollout_id"])] for r in ref],
    [cal_scores[str(r["rollout_id"])] for r in conf],
    alpha=ALPHA,
    modulation="tfunc",
    alignment="extend",
)

target_row = next(r for r in te if str(r["rollout_id"]) == RID)
assert target_row["task_name"] == TASK and int(target_row["horizon"]) == 160 and int(target_row["L"]) == 160
s_t = te_scores[RID]
zeta_t = conf_mod.threshold_for_length(fit, len(s_t))
idx = conf_mod.first_detection(s_t, fit)
assert idx is not None and (idx + 1) == 64, f"Expected band_alarm=64, got {None if idx is None else idx + 1}"

print("# XR-1 unseen DeliverStraw 74717434c269675fe5e00a6f | fold=3 split=6 (30/70) alpha=0.05")
print("# band_alarm=64 (51.2 s) timer_alarm=127 (101.6 s) horizon=160 (128.0 s) lead_gain=50.4 s")
print("t_sec s_t zeta_t")
for k in range(len(s_t)):
    print(f"{(k + 1) * SPI:.1f} {s_t[k]:.6f} {zeta_t[k]:.6f}")
