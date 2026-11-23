"""Grabs frames (start, Hide-and-Seek band alarm, timer E alarm, limit) for the Fig. 1 shortlist (R27b, representative
30/70 assignment; figures/qualitative/unseen/shortlist.json). Reads the XR-1 test videos on TSUBAME and writes PNGs.

Run from the Mac:
  ssh tsubame /gs/bs/tga-shinoda/felid/envs/robocasa_openpi/bin/python -u - < figures/qualitative/grab_unseen_frames.py
  rsync -av tsubame:/gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/qualitative_unseen/frames/ figures/qualitative/unseen/frames/
"""
import glob
from pathlib import Path

import imageio.v2 as iio

VIDEOS = "/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_confirmatory_fused_20261017_160220/confirmatory_collection/official_safe_all_retained/env_records"
OUT = Path("/gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/qualitative_unseen/frames")
OUT.mkdir(parents=True, exist_ok=True)
SHORTLIST = [
 {
  "task": "WeighIngredients",
  "rollout_id": "be906a798f8d77936e5fcf79",
  "horizon": 188,
  "L": 188,
  "band_alarm": 61,
  "timer_alarm": 127,
  "start": 28
 },
 {
  "task": "RecycleBottlesByType",
  "rollout_id": "060bbf0c39a1130abd063bf6",
  "horizon": 179,
  "L": 179,
  "band_alarm": 64,
  "timer_alarm": 127,
  "start": 27
 },
 {
  "task": "MakeIceLemonade",
  "rollout_id": "045fdb07304749e801fdf177",
  "horizon": 188,
  "L": 188,
  "band_alarm": 51,
  "timer_alarm": 125,
  "start": 28
 },
 {
  "task": "DeliverStraw",
  "rollout_id": "74717434c269675fe5e00a6f",
  "horizon": 160,
  "L": 160,
  "band_alarm": 64,
  "timer_alarm": 127,
  "start": 24
 },
 {
  "task": "WaffleReheat",
  "rollout_id": "2da841ff0b3b0a4322d41fd1",
  "horizon": 254,
  "L": 254,
  "band_alarm": 53,
  "timer_alarm": 127,
  "start": 38
 },
 {
  "task": "SteamInMicrowave",
  "rollout_id": "05b039232948e3dce7fd7001",
  "horizon": 132,
  "L": 132,
  "band_alarm": 89,
  "timer_alarm": 125,
  "start": 20
 }
]

for c in SHORTLIST:
    hits = glob.glob(f"{VIDEOS}/rollout_*--{c['rollout_id']}.mp4")
    if len(hits) != 1:
        print(f"{c['task']}: {len(hits)} videos for {c['rollout_id']}", flush=True)
        continue
    L = c["L"]
    ts = [c["start"], c["band_alarm"], c["timer_alarm"], L]
    rd = iio.get_reader(hits[0])
    try:
        n = rd.count_frames()
    except Exception:
        n = sum(1 for _ in rd)
        rd = iio.get_reader(hits[0])
    want = {}
    for t in ts:
        want.setdefault(int(min(n - 1, max(0, round((t - 1) / max(1, L - 1) * (n - 1))))), []).append(t)
    for k, fr in enumerate(rd):
        for t in want.get(k, []):
            iio.imwrite(OUT / f"{c['task']}_{c['rollout_id'][:8]}_t{t}.png", fr)
        if k >= max(want):
            break
    print(f"{c['task']} {c['rollout_id'][:8]}: frames at t = {ts} ({n} video frames)", flush=True)
print("FRAMES DONE", flush=True)
