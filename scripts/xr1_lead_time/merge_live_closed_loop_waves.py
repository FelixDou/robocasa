"""Merge and rigorously summarize multi-wave paired live closed-loop XR-1 sessions.

Safely pools independent live closed-loop waves (e.g., Stage 3 P1 Wave 1
``SEED_BASE=4500007`` + Wave 2 ``SEED_BASE=6500007``, optionally + Stage 2 P3
smoke) without mutating any source directory.

Guarantees:
  - Ignores in-flight ``*.tmp.json`` files so it can safely peek mid-run.
  - Verifies zero duplicate ``(task, attempt_0_seed)`` streams across waves.
  - Reuses the exact paired bootstrap, exact two-sided binomial sign-test,
    throughput, false-abort, Test-2 deferral, and in-place reprompt metrics from
    ``run_live_closed_loop_xr1.py``.
  - Reports (1) full pooled summary, (2) strictly task-balanced subset summary
    when waves are partially complete, and (3) per-wave reproducibility breakdown.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from . import run_live_closed_loop_xr1 as live


def _load_wave_sessions(wave_name: str, wave_dir: Path) -> list[dict[str, Any]]:
    sess_dir = wave_dir / "sessions" if (wave_dir / "sessions").is_dir() else wave_dir
    if not sess_dir.is_dir():
        raise FileNotFoundError(f"Sessions directory not found for wave {wave_name!r}: {sess_dir}")
    files = sorted(
        p for p in sess_dir.glob("*.json") if not p.name.endswith(".tmp.json")
    )
    records: list[dict[str, Any]] = []
    for p in files:
        rec = json.loads(p.read_text())
        rec["_wave"] = wave_name
        rec["_source_file"] = str(p)
        records.append(rec)
    return records


def _extract_att0_seed(rec: dict[str, Any]) -> int | None:
    arms = rec.get("arms", {})
    for arm_payload in arms.values():
        atts = arm_payload.get("attempts") or []
        if atts and "seed" in atts[0] and atts[0]["seed"] is not None:
            return int(atts[0]["seed"])
    return None


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact live closed-loop summary over an arbitrary list of session records."""
    if not records:
        raise ValueError("Cannot summarize an empty session list")

    present = set(records[0]["arms"].keys())
    for r in records[1:]:
        present &= set(r["arms"].keys())
    arms = [a for a in live.ALL_LIVE_ARMS if a in present] + sorted(present - set(live.ALL_LIVE_ARMS))
    tasks = sorted({r["task"] for r in records})

    by_arm_summary: dict[str, Any] = {}
    all_lat: dict[str, list[float]] = defaultdict(list)
    llm_gen_ms: dict[str, list[float]] = defaultdict(list)
    lat_arm = next(
        (a for a in ("ours_blackbox_gated", "ours_blackbox_in_place_reprompt", "ours_blackbox_ungated") if a in arms),
        arms[-1],
    )
    for r in records:
        if r.get("llm_graph_gen_ms") is not None:
            llm_gen_ms[r["task"]].append(float(r["llm_graph_gen_ms"]))
        raw_t = r["arms"][lat_arm].get("_raw_timings_ms", {})
        for k in ("xr1_infer", "grasp_mlp", "vlm_query", "monitor_logic"):
            all_lat[k].extend(raw_t.get(k, []))

    has_unmon = "unmonitored" in arms
    for arm in arms:
        per_task: dict[str, Any] = {}
        tot_s = tot_n = tot_env_steps = tot_bsteps = tot_att = tot_ab = tot_def = tot_saved = 0
        tot_rp = tot_rp_resc = tot_rp_ver = tot_rp_fb = tot_rp_prior = 0
        tot_fa_on_unmon_succ = tot_unmon_succ = 0
        tot_wall = tot_mon = 0.0

        for t in tasks:
            trecs = [r for r in records if r["task"] == t]
            arecs = [r["arms"][arm] for r in trecs]
            ns = sum(1 for x in arecs if x["session_succeeded"])
            nn = len(arecs)
            env_st = sum(int(x["total_env_steps"]) for x in arecs)
            bud_st = sum(int(x.get("total_budget_steps", x["total_env_steps"])) for x in arecs)
            wl = sum(float(x["total_wall_sec"]) for x in arecs)
            mn = sum(float(x["total_monitor_sec"]) for x in arecs)
            tp_hr = (live.STEPS_PER_HOUR * ns / bud_st) if bud_st > 0 else 0.0

            fa_t = 0
            us_t = 0
            if has_unmon:
                for r in trecs:
                    u_att0 = r["arms"]["unmonitored"]["attempts"][0] if r["arms"]["unmonitored"]["attempts"] else None
                    a_att0 = r["arms"][arm]["attempts"][0] if r["arms"][arm]["attempts"] else None
                    if u_att0 and u_att0["succeeded"]:
                        us_t += 1
                        if a_att0 and a_att0["aborted"]:
                            fa_t += 1

            rp_events = [ev for x in arecs for att in x["attempts"] for ev in att.get("reprompt_events", [])]
            rp_t = len(rp_events)
            rp_ver_t = sum(
                1 for ev in rp_events if ev.get("outcome") in ("target_verified_resumed", "task_succeeded_during_reprompt")
            )
            rp_fb_t = sum(1 for ev in rp_events if ev.get("outcome") == "fallback_abort")
            rp_prior_t = sum(1 for ev in rp_events if len(ev.get("latched_before") or []) > 0)
            rp_resc_t = sum(int(x.get("in_place_reprompt_rescues", 0)) for x in arecs)
            saved_t = sum(int(x.get("live_saved_by_gate", 0)) for x in arecs)

            per_task[t] = {
                "sessions": nn,
                "session_successes": ns,
                "session_sr": round(ns / nn, 4) if nn else 0.0,
                "total_env_steps": env_st,
                "total_budget_steps": bud_st,
                "steps_per_success": round(bud_st / ns, 1) if ns else None,
                "wall_sec_per_success": round(wl / ns, 1) if ns else None,
                "throughput_per_hour": round(tp_hr, 2),
                "total_wall_sec": round(wl, 2),
                "total_monitor_sec": round(mn, 2),
                "num_attempts": sum(int(x["num_attempts"]) for x in arecs),
                "num_aborts": sum(int(x["num_aborts"]) for x in arecs),
                "total_gate_defers": sum(int(x["total_gate_defers"]) for x in arecs),
                "live_saved_by_gate": saved_t,
                "att0_false_aborts_on_unmon_succ": fa_t,
                "att0_unmon_succ": us_t,
                "num_reprompts": rp_t,
                "reprompt_verified_or_succ": rp_ver_t,
                "reprompt_fallback_aborts": rp_fb_t,
                "reprompt_with_prior_latched": rp_prior_t,
                "in_place_reprompt_rescues": rp_resc_t,
            }
            tot_s += ns
            tot_n += nn
            tot_env_steps += env_st
            tot_bsteps += bud_st
            tot_wall += wl
            tot_mon += mn
            tot_att += per_task[t]["num_attempts"]
            tot_ab += per_task[t]["num_aborts"]
            tot_def += per_task[t]["total_gate_defers"]
            tot_saved += saved_t
            tot_fa_on_unmon_succ += fa_t
            tot_unmon_succ += us_t
            tot_rp += rp_t
            tot_rp_ver += rp_ver_t
            tot_rp_fb += rp_fb_t
            tot_rp_prior += rp_prior_t
            tot_rp_resc += rp_resc_t

        macro_sr = float(np.mean([per_task[t]["session_sr"] for t in tasks]))
        macro_tp = float(np.mean([per_task[t]["throughput_per_hour"] for t in tasks]))
        pooled_tp = (live.STEPS_PER_HOUR * tot_s / tot_bsteps) if tot_bsteps > 0 else 0.0
        by_arm_summary[arm] = {
            "sessions": tot_n,
            "session_successes": tot_s,
            "pooled_session_sr": round(tot_s / tot_n, 4) if tot_n else 0.0,
            "macro_session_sr": round(macro_sr, 4),
            "total_env_steps": tot_env_steps,
            "total_budget_steps": tot_bsteps,
            "pooled_steps_per_success": round(tot_bsteps / tot_s, 1) if tot_s else None,
            "pooled_wall_sec_per_success": round(tot_wall / tot_s, 1) if tot_s else None,
            "pooled_throughput_per_hour": round(pooled_tp, 2),
            "macro_throughput_per_hour": round(macro_tp, 2),
            "total_wall_sec": round(tot_wall, 2),
            "total_monitor_sec": round(tot_mon, 2),
            "monitor_wall_overhead_pct": round(100.0 * tot_mon / max(1e-6, tot_wall), 2),
            "total_attempts": tot_att,
            "total_aborts": tot_ab,
            "total_gate_defers": tot_def,
            "live_saved_by_gate": tot_saved,
            "att0_false_aborts_on_unmon_succ": tot_fa_on_unmon_succ,
            "att0_unmon_succ": tot_unmon_succ,
            "num_reprompts": tot_rp,
            "reprompt_verified_or_succ": tot_rp_ver,
            "reprompt_fallback_aborts": tot_rp_fb,
            "reprompt_with_prior_latched": tot_rp_prior,
            "in_place_reprompt_rescues": tot_rp_resc,
            "by_task": per_task,
        }

    paired_contrasts: dict[str, Any] = {}
    for ref in ("unmonitored", "global_timer", "ours_blackbox_ungated", "ours_blackbox_fixed_grace", "ours_blackbox_gated"):
        if ref not in arms:
            continue
        for arm in arms:
            if arm == ref:
                continue
            if ref in ("unmonitored", "global_timer") or arm in ("ours_blackbox_gated", "ours_blackbox_in_place_reprompt"):
                paired_contrasts[f"{arm}__vs__{ref}"] = live._paired_session_bootstrap(records, arm, ref)

    latency_summary: dict[str, Any] = {k: live._percentile_summary(v) for k, v in all_lat.items()}
    latency_summary["llm_graph_gen_once_ms_by_task"] = {
        t: round(float(np.mean(vs)), 2) for t, vs in sorted(llm_gen_ms.items()) if vs
    }
    if latency_summary.get("vlm_query") and latency_summary.get("grasp_mlp") and latency_summary.get("monitor_logic"):
        amort_ms = (
            latency_summary["grasp_mlp"]["mean_ms"]
            + latency_summary["monitor_logic"]["mean_ms"]
            + 0.5 * latency_summary["vlm_query"]["mean_ms"]
        )
        latency_summary["amortized_monitor_ms_per_800ms_chunk"] = round(amort_ms, 3)
        latency_summary["realtime_budget_fraction_pct"] = round(100.0 * amort_ms / 800.0, 2)

    task_counts = {t: sum(1 for r in records if r["task"] == t) for t in tasks}
    return {
        "schema_version": 2,
        "num_sessions_total": len(records),
        "reset_overhead_steps": int(records[0].get("reset_overhead_steps", 0)),
        "budget_mult": float(records[0].get("budget_mult", 2.0)),
        "tasks": tasks,
        "sessions_per_task": task_counts,
        "arms": by_arm_summary,
        "paired_contrasts": paired_contrasts,
        "realtime_latency": latency_summary,
    }


def merge_live_waves(
    wave_specs: list[tuple[str, Path]],
    *,
    output_path: Path | None = None,
    allow_mixed_config: bool = False,
) -> dict[str, Any]:
    """Load, validate zero seed overlap, and merge multi-wave live closed-loop runs."""
    if not wave_specs:
        raise ValueError("At least one --wave name=dir is required")

    all_records: list[dict[str, Any]] = []
    per_wave_records: dict[str, list[dict[str, Any]]] = {}
    seen_seeds: dict[tuple[str, int], str] = {}
    reset_vals: set[int] = set()
    budget_vals: set[float] = set()

    for w_name, w_dir in wave_specs:
        recs = _load_wave_sessions(w_name, w_dir)
        per_wave_records[w_name] = recs
        for r in recs:
            reset_vals.add(int(r.get("reset_overhead_steps", 0)))
            budget_vals.add(float(r.get("budget_mult", 2.0)))
            seed0 = _extract_att0_seed(r)
            if seed0 is not None:
                key = (str(r["task"]), seed0)
                if key in seen_seeds:
                    raise ValueError(
                        f"Duplicate live session seed detected across waves: "
                        f"task={r['task']} att0_seed={seed0} in {seen_seeds[key]!r} and {w_name!r}"
                    )
                seen_seeds[key] = w_name
            all_records.append(r)

    if not all_records:
        raise ValueError("No completed session JSON files found across the given wave directories")

    if not allow_mixed_config and (len(reset_vals) > 1 or len(budget_vals) > 1):
        raise ValueError(
            f"Mismatched live configs across waves: reset_overhead_steps={sorted(reset_vals)}, "
            f"budget_mult={sorted(budget_vals)} (pass --allow-mixed-config to override)"
        )

    pooled = _summarize_records(all_records)
    per_wave_summary = {
        w_name: (_summarize_records(recs) if recs else None)
        for w_name, recs in per_wave_records.items()
    }

    # If task counts differ (e.g. mid-run Wave 2 peek), also build strictly balanced subset
    counts = list(pooled["sessions_per_task"].values())
    balanced_summary = None
    if len(set(counts)) > 1:
        min_n = min(counts)
        if min_n > 0:
            bal_recs: list[dict[str, Any]] = []
            for t in pooled["tasks"]:
                trecs = [r for r in all_records if r["task"] == t]
                bal_recs.extend(trecs[:min_n])
            balanced_summary = _summarize_records(bal_recs)

    payload = {
        "schema_version": 1,
        "waves": [
            {
                "name": w_name,
                "dir": str(w_dir),
                "num_sessions": len(per_wave_records[w_name]),
            }
            for w_name, w_dir in wave_specs
        ],
        "unique_att0_seeds_verified": len(seen_seeds),
        "pooled": pooled,
        "balanced_by_task": balanced_summary,
        "per_wave": per_wave_summary,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_path.parent) as tmp:
            staged = Path(tmp) / output_path.name
            staged.write_text(json.dumps(payload, indent=2) + "\n")
            staged.replace(output_path)

    _print_merged_summary(payload, output_path)
    return payload


def _print_merged_summary(payload: dict[str, Any], output_path: Path | None) -> None:
    pooled = payload["pooled"]
    wave_desc = ", ".join(f"{w['name']}={w['num_sessions']}" for w in payload["waves"])
    print(
        f"\n=== MERGED LIVE CLOSED-LOOP SUMMARY ({pooled['num_sessions_total']} paired sessions: "
        f"{wave_desc}; R={pooled['reset_overhead_steps']} steps; "
        f"{payload['unique_att0_seeds_verified']} unique seeds verified) ==="
    )
    print("  Sessions per task:", pooled["sessions_per_task"])
    for arm, a in pooled["arms"].items():
        sps = f"{a['pooled_steps_per_success']:6.1f}" if a["pooled_steps_per_success"] is not None else "   n/a"
        wps = f"{a['pooled_wall_sec_per_success']:5.1f}s/S" if a["pooled_wall_sec_per_success"] is not None else "   n/a"
        extra = ""
        if a["live_saved_by_gate"] > 0:
            extra += f" gate_save={a['live_saved_by_gate']}"
        if a["num_reprompts"] > 0:
            extra += (
                f" rp={a['num_reprompts']}(ver={a['reprompt_verified_or_succ']},"
                f"resc={a['in_place_reprompt_rescues']},fb={a['reprompt_fallback_aborts']})"
            )
        print(
            f"  {arm:32s} | SR={100*a['macro_session_sr']:5.1f}% (pooled={100*a['pooled_session_sr']:5.1f}%, "
            f"{a['session_successes']:3d}/{a['sessions']:3d}) "
            f"| TP={a['macro_throughput_per_hour']:5.2f}/hr (pooled={a['pooled_throughput_per_hour']:5.2f}/hr, "
            f"{sps} st/S, {wps}) | att0FA={a['att0_false_aborts_on_unmon_succ']:2d}/{a['att0_unmon_succ']:2d}{extra}"
        )

    print("\n--- Pooled Paired Contrasts ---")
    for key, pc in pooled["paired_contrasts"].items():
        if (
            key.endswith("__vs__unmonitored")
            or key.endswith("__vs__global_timer")
            or key.startswith("ours_blackbox_gated__vs__")
            or key.startswith("ours_blackbox_in_place_reprompt__vs__")
        ):
            print(
                f"  {key:55s} | W-L-T={pc['wins']:2d}-{pc['losses']:2d}-{pc['ties']:2d} (p={pc['sign_test_p']:.4f}) "
                f"| dSR={pc['macro_sr_diff_pp']:+5.1f}pp {pc['macro_sr_diff_ci95_pp']} "
                f"| dTP={pc['macro_tp_gain_pct']:+5.1f}% {pc['macro_tp_gain_ci95_pct']}"
            )

    if payload.get("balanced_by_task") is not None:
        bal = payload["balanced_by_task"]
        print(f"\n--- Strictly Task-Balanced Subset ({bal['num_sessions_total']} sessions, {next(iter(bal['sessions_per_task'].values()))}/task) ---")
        for arm, a in bal["arms"].items():
            print(
                f"  {arm:32s} | SR={100*a['macro_session_sr']:5.1f}% ({a['session_successes']:3d}/{a['sessions']:3d}) "
                f"| TP={a['macro_throughput_per_hour']:5.2f}/hr | att0FA={a['att0_false_aborts_on_unmon_succ']}/{a['att0_unmon_succ']}"
            )

    if len(payload["waves"]) > 1:
        print("\n--- Per-Wave Reproducibility Check ---")
        for w in payload["waves"]:
            ws = payload["per_wave"].get(w["name"])
            if ws is None:
                print(f"  {w['name']:16s} | 0 completed sessions")
                continue
            u = ws["arms"].get("unmonitored")
            g = ws["arms"].get("global_timer")
            ip = ws["arms"].get("ours_blackbox_in_place_reprompt")
            gt = ws["arms"].get("ours_blackbox_gated")
            parts = [f"n={ws['num_sessions_total']:3d}"]
            if u:
                parts.append(f"Unmon={100*u['macro_session_sr']:.1f}%({u['macro_throughput_per_hour']:.2f}/hr)")
            if g:
                parts.append(f"G={100*g['macro_session_sr']:.1f}%({g['macro_throughput_per_hour']:.2f}/hr)")
            if gt:
                parts.append(f"Gated={100*gt['macro_session_sr']:.1f}%({gt['macro_throughput_per_hour']:.2f}/hr)")
            if ip:
                parts.append(f"InPlace={100*ip['macro_session_sr']:.1f}%({ip['macro_throughput_per_hour']:.2f}/hr)")
            print(f"  {w['name']:16s} | " + " | ".join(parts))

    if output_path is not None:
        print(f"\nWrote: {output_path}", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", nargs="+", required=True, help="List of name=dir pairs for live closed-loop waves")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--allow-mixed-config", action="store_true")
    args = parser.parse_args(argv)

    specs: list[tuple[str, Path]] = []
    for raw in args.wave:
        if "=" not in raw:
            raise ValueError(f"Expected name=path for --wave, got {raw!r}")
        k, v = raw.split("=", 1)
        specs.append((k.strip(), Path(v.strip())))

    merge_live_waves(specs, output_path=args.output, allow_mixed_config=args.allow_mixed_config)


if __name__ == "__main__":
    main()
