"""Where does Hide-and-Seek's extra warning come from? (Shinoda review, 2026-11-05.)

Inputs (in failure_types/, from failure_types_dump.py on TSUBAME plus the annotator's export):
  test_failure_alarms.json  alarm indices of P, Hide-and-Seek + P and SAFE + P (R1 refit, alpha 0.05)
                            for all 380 XR-1 test failures;
  no_return_key.json        video ID -> rollout ID of the 48 annotated test failures;
  no_return_labels.json     the annotator's labels (category, first visible error t_e, ...).

Run: python3 -I analysis/failure_types.py   (from the paper folder)
Writes analysis/failure_types.json. Every number is descriptive.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent / "failure_types"
A = json.loads((D / "test_failure_alarms.json").read_text())["failures"]
KEY = json.loads((D / "no_return_key.json").read_text())["videos"]
LAB = json.loads((D / "no_return_labels.json").read_text())["labels"]

# Two families of annotated failure categories: the policy stops making progress, or it acts wrongly.
NO_PROGRESS = {"slow_or_nearly_succeeded", "no_progress_or_wandering", "stuck_or_collision"}
WRONG_ACTION = {"wrong_object_or_target", "knocked_over_or_displaced", "dropped_or_lost_object"}
ABLATIONS = ("hide_and_seek_zero", "hide_and_seek_task_shuffle", "hide_and_seek_first")


def first(*xs):
    xs = [x for x in xs if x is not None]
    return min(xs) if xs else None


def lead(a, H, L):
    return 0.0 if a is None else max(0.0, (L - a) / H)


rows = {}
for r in A:
    H, L = r["horizon"], r["L"]
    fused = first(r["alarm_hs_score"], r["alarm_hs_timer"])
    rows[r["rollout_id"]] = dict(
        r, fused=fused,
        gain=lead(fused, H, L) - lead(r["alarm_P"], H, L),
        gain_safe=lead(r["alarm_safe_plus_P"], H, L) - lead(r["alarm_P"], H, L),
        score_first=r["alarm_hs_score"] is not None and r["alarm_hs_score"] < r["alarm_P"],
        **{f"gain_{k}": lead(r[f"alarm_{k}_plus_P"], H, L) - lead(r["alarm_P"], H, L)
           for k in ABLATIONS if f"alarm_{k}_plus_P" in r})

out = {}
# 1. All 380 failures: atomic vs composite.
for t in ("atomic", "composite"):
    g = [x for x in rows.values() if x["task_type"] == t]
    out[f"all_{t}"] = dict(n=len(g), gain=sum(x["gain"] for x in g) / len(g),
                           gain_safe=sum(x["gain_safe"] for x in g) / len(g),
                           score_first=sum(x["score_first"] for x in g) / len(g),
                           seconds=sum(x["gain"] * x["horizon"] * 0.8 for x in g) / len(g))

# 2. The 48 annotated failures, by category.
lab = []
for vid, lb in LAB.items():
    k = KEY[vid]
    x = rows[k["rollout_id"]]
    assert x["task"] == k["task_name"] and x["horizon"] == lb["horizon_inferences"], vid
    te = lb["t_e_env_step"] / lb["steps_per_inference"]  # inference index of the first visible error
    lab.append(dict(x, vid=vid, category=lb["category"], recoverable=lb["recoverable_until_timeout"],
                    confidence=lb["confidence"], t_e=te, t_e_frac=te / x["horizon"]))


def summary(g):
    if not g:
        return dict(n=0)
    sf = [x for x in g if x["score_first"]]
    return dict(n=len(g), atomic=sum(x["task_type"] == "atomic" for x in g),
                score_first=len(sf), gain=sum(x["gain"] for x in g) / len(g),
                gain_safe=sum(x["gain_safe"] for x in g) / len(g),
                **{f"gain_{k}": sum(x[f"gain_{k}"] for x in g) / len(g) for k in ABLATIONS if f"gain_{k}" in g[0]},
                t_e_frac_median=sorted(x["t_e_frac"] for x in g)[len(g) // 2],
                # score alarm minus first visible error, as a fraction of the limit
                score_after_error=sorted((x["alarm_hs_score"] - x["t_e"]) / x["horizon"] for x in sf),
                recoverable=sum(x["recoverable"] for x in g))


by = defaultdict(list)
for x in lab:
    by[x["category"]].append(x)
out["by_category"] = {c: summary(g) for c, g in sorted(by.items())}
for fam, S in (("no_progress", NO_PROGRESS), ("wrong_action", WRONG_ACTION), ("other", None)):
    inside = (lambda x: x["category"] in S) if S else (lambda x: x["category"] not in NO_PROGRESS | WRONG_ACTION)
    out[fam] = summary([x for x in lab if inside(x)])
    for t in ("atomic", "composite"):
        out[f"{fam}_{t}"] = summary([x for x in lab if inside(x) and x["task_type"] == t])
for t in ("atomic", "composite"):
    g = [x for x in lab if x["task_type"] == t]
    out[f"labeled_{t}"] = summary(g)
    out[f"labeled_{t}_no_progress_share"] = sum(x["category"] in NO_PROGRESS for x in g) / len(g)
out["labeled_rows"] = [{k: x[k] for k in ("vid", "task", "task_type", "category", "horizon", "t_e",
                                         "alarm_P", "alarm_hs_score", "alarm_hs_timer", "gain",
                                         "recoverable", "confidence")} for x in lab]

(Path(__file__).resolve().parent / "failure_types.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    if k != "labeled_rows":
        print(k, json.dumps(v, default=lambda z: round(z, 3)) if not isinstance(v, float) else round(v, 3))
