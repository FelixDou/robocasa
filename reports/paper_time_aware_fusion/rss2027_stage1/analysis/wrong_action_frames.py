"""Frames of three annotated wrong-object XR-1 test failures on which the Hide-and-Seek score never
crosses (for the Stage 2 appendix's qualitative figure). Runs on TSUBAME; a login node is enough.

For each rollout, four frames: an early step (0.15 H), the annotated first visible error t_e, P's
alarm, and the time limit. Inference indices come from analysis/failure_types.json (R1 alarms).

Run from the Mac (one connection, see the README):
  ssh tsubame /gs/bs/tga-shinoda/felid/envs/robocasa_openpi/bin/python -u - < wrong_action_frames.py
Output: /gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/failure_types/frames/
"""
import json
from pathlib import Path

E1 = Path("/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_lead_calibration_20261020_001108")
CONFIRM = Path("/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_confirmatory_fused_20261017_160220")
OUT = Path("/gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/failure_types/frames")
# (video id, rollout id, task, H, t_e, P alarm), from analysis/failure_types.json
ROWS = [("v01", "75b141cbd6fe96f1a567f783", "ArrangeTea", 141, 7, 127),
        ("v07", "73181d67f6f81a10f4247084", "DeliverStraw", 160, 12, 128),
        ("v02", "d14f298b979adc911703ab4e", "RecycleBottlesByType", 179, 16, 141)]


def find_video(rid):
    for root in (E1, CONFIRM):
        hits = sorted(root.rglob(f"*{rid}*.mp4"))
        if hits:
            return hits[0]
    return None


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


OUT.mkdir(parents=True, exist_ok=True)
import imageio.v2 as iio  # noqa: E402

meta = []
for vid, rid, task, H, te, aP in ROWS:
    v = find_video(rid)
    if v is None:
        print(f"{vid} {task}: NO VIDEO for {rid}", flush=True)
        continue
    ts = [max(1, round(0.15 * H)), max(1, te), aP, H]
    n, frs = frames_at(str(v), ts, H)
    names = []
    for t, fr in zip(ts, frs):
        name = f"{vid}_{task}_t{t}.png"
        iio.imwrite(OUT / name, fr)
        names.append(name)
    meta.append(dict(vid=vid, rollout_id=rid, task=task, H=H, t_e=te, alarm_P=aP, times=ts, frames=names,
                     video=str(v), video_frames=n))
    print(f"{vid} {task}: frames at {ts} from {v.name} ({n} video frames)", flush=True)
(OUT / "frames.json").write_text(json.dumps(meta, indent=1))
print("wrote", OUT)
