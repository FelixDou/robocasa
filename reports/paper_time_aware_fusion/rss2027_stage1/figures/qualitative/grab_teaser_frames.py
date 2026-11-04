"""Grabs Fig. 1 frames (early, score alarm, P alarm, limit) for chosen ranks of the second scan
(scan_teaser_candidates.py); reads its candidates.json on TSUBAME and writes PNGs next to it.

Run from the Mac (ranks as arguments):
  ssh tsubame /gs/bs/tga-shinoda/felid/envs/robocasa_openpi/bin/python -u - 11 12 14 15 16 19 < grab_teaser_frames.py
  rsync -av tsubame:/gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/qualitative_hs2/frames/ hs2/frames/
"""
import json
import sys
from pathlib import Path

import imageio.v2 as iio

OUT = Path("/gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/qualitative_hs2")
RANKS = {int(a) for a in sys.argv[1:]}
d = json.loads((OUT / "candidates.json").read_text())
for c in d["candidates"]:
    if c["rank"] not in RANKS:
        continue
    if not c.get("video"):
        print(f"r{c['rank']}: no video", flush=True)
        continue
    H, L = c["horizon"], c["L"]
    ts = [max(1, round(0.15 * H)), c["alarm_score"], c["alarm_P"], L]
    rd = iio.get_reader(c["video"])
    try:
        n = rd.count_frames()
    except Exception:
        n = sum(1 for _ in rd)
        rd = iio.get_reader(c["video"])
    want = {}
    for t in ts:
        want.setdefault(int(min(n - 1, max(0, round((t - 1) / max(1, L - 1) * (n - 1))))), []).append(t)
    for k, fr in enumerate(rd):
        for t in want.get(k, []):
            iio.imwrite(OUT / "frames" / f"r{c['rank']}_{c['task']}_t{t}.png", fr)
        if k >= max(want):
            break
    print(f"r{c['rank']} {c['task']}: frames at t = {ts} ({n} video frames)", flush=True)
