#!/usr/bin/env bash
# Package all lightweight evaluation summary JSONs from /gs/bs into a single
# ~1-3 MB tarball for local publication figure & LaTeX table generation.
#
# Usage (on cluster):
#   bash scripts/package_paper_eval_jsons.sh
#
# Optional overrides:
#   XR1_EVAL_ROOT=... RLDX_EVAL_ROOT=... LIVE_ROOT=... OUT_TAR=...
set -euo pipefail

STORAGE="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
SAFE_ROOT="$STORAGE/robocasa_rollouts/safe"

XR1_EVAL="${XR1_EVAL_ROOT:-$SAFE_ROOT/xr1_benchmark18_eval_20261129_093142}"
RLDX_EVAL="${RLDX_EVAL_ROOT:-$SAFE_ROOT/rldx1_cross_vla_eval_20261129_235525}"
LIVE_ROOT="${LIVE_ROOT:-$SAFE_ROOT/xr1_live_closed_loop_full_20261130_020417}"
PY="${EVAL_PY:-$STORAGE/envs/xiaomi_robotics_1_robocasa365/bin/python}"
OUT_TAR="${OUT_TAR:-$SAFE_ROOT/paper_eval_jsons_bundle.tar.gz}"

pick_first_existing() {
  for p in "$@"; do
    if [[ -f "$p" ]]; then
      echo "$p"
      return 0
    fi
  done
  return 1
}

STAGE="$(mktemp -d "${TMPDIR:-/tmp}/paper_eval_bundle.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/live_sessions"

copy_req() {
  local label="$1"
  local dst="$2"
  shift 2
  local src
  if ! src="$(pick_first_existing "$@")"; then
    echo "ERROR: Missing required JSON for $label (searched: $*)" >&2
    exit 1
  fi
  cp "$src" "$STAGE/$dst"
  echo "  [OK] $dst  <-  $src"
}

copy_opt() {
  local label="$1"
  local dst="$2"
  shift 2
  local src
  if src="$(pick_first_existing "$@")"; then
    cp "$src" "$STAGE/$dst"
    echo "  [OK] $dst  <-  $src"
  else
    echo "  [SKIP] $label (optional, not found)"
  fi
}

echo "=== Packaging Paper Evaluation JSON Bundle ==="
echo "XR1_EVAL : $XR1_EVAL"
echo "RLDX_EVAL: $RLDX_EVAL"
echo "LIVE_ROOT: $LIVE_ROOT"
echo ""

# 1. XR-1 18-Task Oracle, Test-1, Test-2, Step 1 Baselines
copy_req "oracle_all18" "oracle_all18_summary.json" \
  "$XR1_EVAL/oracle_all18/summary.json"

copy_req "test1_proprio" "test1_proprio_summary.json" \
  "$XR1_EVAL/test1_proprio_actions_v2/test1_benchmark18_summary.json" \
  "$XR1_EVAL/test1_proprio_v2/test1_benchmark18_summary.json" \
  "$XR1_EVAL/test1_proprio_actions/test1_benchmark18_summary.json"

copy_req "test1_dit" "test1_dit_summary.json" \
  "$XR1_EVAL/test1_xr1_dit_v2/test1_benchmark18_summary.json" \
  "$XR1_EVAL/test1_dit_v2/test1_benchmark18_summary.json" \
  "$XR1_EVAL/test1_xr1_dit/test1_benchmark18_summary.json"

copy_req "test2_all18" "test2_all18_summary.json" \
  "$XR1_EVAL/test2_all18_v2/test2_benchmark18_summary.json" \
  "$XR1_EVAL/test2_all18/test2_benchmark18_summary.json"

copy_req "vla_baselines_all18" "vla_baselines_benchmark18.json" \
  "$XR1_EVAL/vla_baselines_all18/vla_baselines_benchmark18.json"

# 2. Step 3A Closed-Loop Recovery Budget (pick newest matching dir)
CL_JSON="$(ls -1t "$XR1_EVAL"/closed_loop_recovery_budget*/closed_loop_recovery_budget.json 2>/dev/null | head -n 1 || true)"
if [[ -z "$CL_JSON" ]]; then
  echo "ERROR: Missing closed_loop_recovery_budget.json under $XR1_EVAL" >&2
  exit 1
fi
cp "$CL_JSON" "$STAGE/closed_loop_recovery_budget.json"
echo "  [OK] closed_loop_recovery_budget.json  <-  $CL_JSON"

# 3. Step 2 Cross-VLA RLDX-1 (@ 5% and @ 10% nominal FPR)
copy_req "rldx_alpha05" "cross_vla_rldx1_alpha05.json" \
  "$RLDX_EVAL/cross_vla_results/cross_vla_rldx1_results.json"

copy_req "rldx_alpha10" "cross_vla_rldx1_alpha10.json" \
  "$RLDX_EVAL/cross_vla_results_alpha10/cross_vla_rldx1_results.json"

# 4. Step 3B Live Online Closed-Loop XR-1 + Qwen3-VL
copy_req "live_summary" "live_closed_loop_summary.json" \
  "$LIVE_ROOT/live_closed_loop_summary.json"

copy_opt "live_config" "live_online_monitor_config.json" \
  "$LIVE_ROOT/online_monitor_config.json"

if [[ -d "$LIVE_ROOT/sessions" ]]; then
  # Copy session JSONs stripping bulky per-call raw timing arrays only if huge, or copy directly
  cp "$LIVE_ROOT/sessions/"*.json "$STAGE/live_sessions/"
  echo "  [OK] live_sessions/ ($(ls -1 "$STAGE/live_sessions/"*.json | wc -l | tr -d ' ') session JSONs)"
fi

# 5. Optional LLM task graphs
copy_opt "llm_graphs_xr1" "llm_task_graphs_xr1_heldout8.json" \
  "$XR1_EVAL/vlm_llm_graph_zs_heldout8/llm_task_graphs.json"

copy_opt "llm_graphs_rldx1" "llm_task_graphs_rldx1.json" \
  "$RLDX_EVAL/vlm_llm_graph_zs/llm_task_graphs.json"

# 6. Compute compact auxiliary diagnostics (completion quantiles & RLDX LLM-graph VLM AUROC)
if [[ -x "$PY" && -f "$XR1_EVAL/features/perception_index.json" && -f "$RLDX_EVAL/features/perception_index.json" ]]; then
  echo "  [..] Computing compact auxiliary diagnostics (completion quantiles + RLDX VLM predicate AUROC)..."
  "$PY" -u - "$XR1_EVAL" "$RLDX_EVAL" "$STAGE" <<'PY'
import json, sys
from pathlib import Path
import numpy as np

xr1_eval = Path(sys.argv[1])
rldx_eval = Path(sys.argv[2])
stage = Path(sys.argv[3])

xr1_eps = json.loads((xr1_eval / "features" / "perception_index.json").read_text())["episodes"]
rldx_eps = json.loads((rldx_eval / "features" / "perception_index.json").read_text())["episodes"]

def _qstats(eps):
    fracs = np.array([e["num_steps"] / float(e["horizon"]) for e in eps if e["success"]], dtype=float)
    if len(fracs) == 0:
        return None
    return {
        "n_succ": int(len(fracs)),
        "p50": round(float(np.percentile(fracs, 50)), 4),
        "p80": round(float(np.percentile(fracs, 80)), 4),
        "p90": round(float(np.percentile(fracs, 90)), 4),
        "p95": round(float(np.percentile(fracs, 95)), 4),
        "max": round(float(np.max(fracs)), 4),
    }

train10 = {
    "ArrangeBreadBasket", "CuttingToolSelection", "DeliverStraw", "GarnishPancake",
    "GetToastedBread", "LoadDishwasher", "MakeIceLemonade", "PreSoakPan",
    "SetUpCuttingStation", "SteamInMicrowave",
}
comp = {
    "xr1_train10": _qstats([e for e in xr1_eps if e["task"] in train10]),
    "xr1_all18": _qstats(xr1_eps),
    "rldx1_all6": _qstats(rldx_eps),
    "rldx1_by_task": {
        t: _qstats([e for e in rldx_eps if e["task"] == t])
        for t in sorted({e["task"] for e in rldx_eps})
    },
}
(stage / "completion_quantiles.json").write_text(json.dumps(comp, indent=2) + "\n")

def _auroc(y, s):
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1, dtype=float)
    # tie-average
    sv = s[order]
    i = 0
    while i < len(sv):
        j = i + 1
        while j < len(sv) and sv[j] == sv[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    u = ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))

def _load_vlm(d: Path):
    idx = json.loads((d / "vlm_destination_index.json").read_text())
    arr = dict(np.load(d / "vlm_destination_scores.npz"))
    return {r["rollout_id"]: r for r in idx["episodes"]}, arr

zs_dir = rldx_eval / "vlm_llm_graph_zs"
lo_dir = rldx_eval / "vlm_llm_graph_lora10"
if (zs_dir / "vlm_destination_index.json").exists() and (lo_dir / "vlm_destination_index.json").exists():
    zs_idx, zs_arr = _load_vlm(zs_dir)
    lo_idx, lo_arr = _load_vlm(lo_dir)
    # Match LLM predicate names to GT simulator predicates by canonical pairs
    pairs = [
        ("LoadDishwasher", "cup_on_rack", "cup_in_dishwasher"),
        ("LoadDishwasher", "bowl_on_rack", "bowl_in_dishwasher"),
        ("PreSoakPan", "pan_in_sink", "pan_in_sink"),
        ("PreSoakPan", "sponge_in_sink", "sponge_in_sink"),
        ("StackBowlsCabinet", "bowls_stacked", "stacked_bowls"),
        ("WashLettuce", "lettuce_under_water", "lettuce_in_sink"),
        ("ScrubCuttingBoard", "sponge_on_cutting_board", "sponge_on_board"),
    ]
    rows = []
    for task, gt_key, llm_sub in pairs:
        teps = [e for e in rldx_eps if e["task"] == task]
        ys, sz, sl = [], [], []
        matched_llm = None
        for ep in teps:
            rid = ep["rollout_id"]
            if gt_key not in ep.get("predicates_at_decisions", {}) or rid not in zs_idx or rid not in lo_idx:
                continue
            gt_vec = np.asarray(ep["predicates_at_decisions"][gt_key], dtype=int)
            rz = zs_idx[rid]
            rl = lo_idx[rid]
            cand = [p for p in rz["predicates"] if llm_sub in p.lower() or p.lower() in llm_sub]
            if not cand:
                continue
            pname = cand[0]
            matched_llm = pname
            iz = rz["predicates"].index(pname)
            il = rl["predicates"].index(pname) if pname in rl["predicates"] else None
            if il is None:
                continue
            pz_key = f"{rid}__{pname}__zoh_logit_diff"
            pl_key = f"{rid}__{pname}__zoh_logit_diff"
            if pz_key not in zs_arr or pl_key not in lo_arr:
                continue
            pz = zs_arr[pz_key].astype(float)
            pl = lo_arr[pl_key].astype(float)
            if len(pz) == len(gt_vec) and len(pl) == len(gt_vec):
                ys.append(gt_vec)
                sz.append(pz)
                sl.append(pl)
        if ys:
            yy = np.concatenate(ys)
            az = _auroc(yy, np.concatenate(sz))
            al = _auroc(yy, np.concatenate(sl))
            rows.append({
                "task": task,
                "unseen_task": task not in train10,
                "gt_predicate": gt_key,
                "llm_predicate": matched_llm,
                "pos_rate": round(float(yy.mean()), 4),
                "zs_auroc": round(az, 4) if az is not None else None,
                "lora_auroc": round(al, 4) if al is not None else None,
            })
    zs_vals = [r["zs_auroc"] for r in rows if r["zs_auroc"] is not None]
    lo_vals = [r["lora_auroc"] for r in rows if r["lora_auroc"] is not None]
    out = {
        "macro_zs_auroc": round(float(np.mean(zs_vals)), 4) if zs_vals else None,
        "macro_lora_auroc": round(float(np.mean(lo_vals)), 4) if lo_vals else None,
        "predicates": rows,
    }
    (stage / "rldx_vlm_predicate_auroc.json").write_text(json.dumps(out, indent=2) + "\n")
print("  [OK] Auxiliary diagnostics written.")
PY
fi

tar -C "$STAGE" -czf "$OUT_TAR" .
echo ""
echo "=== Bundle Ready ==="
ls -lh "$OUT_TAR"
tar -tzf "$OUT_TAR" | sort
echo ""
echo "Copy to your Mac with:"
echo "  mkdir -p /Users/felixdoublet/Desktop/PhD/Shinoda_lab/Code/robocasa/reports/paper_physical_monitor/data"
echo "  scp <your-tsubame-ssh-alias>:$OUT_TAR /Users/felixdoublet/Desktop/PhD/Shinoda_lab/Code/robocasa/reports/paper_physical_monitor/data/"
echo "  tar -xzf /Users/felixdoublet/Desktop/PhD/Shinoda_lab/Code/robocasa/reports/paper_physical_monitor/data/paper_eval_jsons_bundle.tar.gz -C /Users/felixdoublet/Desktop/PhD/Shinoda_lab/Code/robocasa/reports/paper_physical_monitor/data/"
