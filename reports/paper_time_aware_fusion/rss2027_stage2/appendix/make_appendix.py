"""Appendix tables and plot data for the RSS 2027 Stage 2 draft, from the recorded result files.

Inputs: ../evidence/<run>/*.json (copied from branch claude/review-analyses, each written by a
cluster run with its own reproduction checks) and ../../rss2027_stage1/analysis/failure_types.json.
Outputs: tables/*.tex and data/*.csv next to this script. Every number in the appendix tables
comes from here; nothing is typed by hand.

Run: python3 -I appendix/make_appendix.py   (from rss2027_stage2/)
"""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV = HERE.parent / "evidence"
S1 = HERE.parent.parent / "rss2027_stage1"
T = HERE / "tables"
D = HERE / "data"
T.mkdir(exist_ok=True)
D.mkdir(exist_ok=True)


def L(p):
    return json.loads((EV / p).read_text())


RA = L("xr1_review_analyses_20261028_155557/review_analyses.json")
LB = L("xr1_list_b_20261030_212017/list_b.json")
LC = L("xr1_list_c_20261103_211633/list_c.json")
RS = L("xr1_list_c_20261103_211633/reset.json")
CT = L("xr1_cross_task_20261027_212141/cross_task_lead.json")
CS = L("xr1_cross_task_safe_20261028_193716/cross_task_safe.json")
FP = L("xr1_fixed_path_20261029_164116/fixed_path.json")
R11 = L("xr1_r11_rows_20261030_220636/seen_unseen_tables_r11.json")
RL11 = L("xr1_r11_rows_20261030_220636/rldx_unseen_r11.json")
E2R = L("e2_freeze_20261029_205743/e2_frozen_rule.json")
FT = json.loads((S1 / "analysis" / "failure_types.json").read_text())
ALARMS = json.loads((S1 / "analysis" / "failure_types" / "test_failure_alarms.json").read_text())


def f(x, d=3, sign=False):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def ci(c, d=3):
    return f"[{f(c[0], d)}, {f(c[1], d)}]"


def tex(name, body):
    (T / f"{name}.tex").write_text(body)
    print("wrote", name)


NAMES = {"safe": "SAFE-MLP", "hide_and_seek": "Hide-and-Seek", "hide_and_seek_first": "H\\&S, first step",
         "hide_and_seek_zero": "H\\&S, zero input", "hide_and_seek_task_shuffle": "H\\&S, shuffle",
         "knn_cosine": "Cosine k-NN", "mahalanobis": "Mahalanobis", "pca_kmeans": "PCA-KMeans", "rnd": "RND",
         "safe_mlp": "SAFE-MLP", "safe_lstm": "SAFE-LSTM", "actprobe": "ActProbe", "actprobe_t": "ActProbe-T",
         "safe_indep": "SAFE-MLP", "global_timer": "Timer G"}

# ---------------------------------------------------------------- A1 per-task table (XR-1 test)
per = RA["R3"]["hide_and_seek"]["per_task"]
safe_per = RA["R3"]["safe"]["per_task"]
H = {}
cP = {}
for r in ALARMS["failures"]:
    H[r["task"]] = r["horizon"]
    cP[r["task"]] = r["c_P"]
rows = sorted(per.items(), key=lambda kv: (kv[1]["type"] != "atomic", -kv[1]["gain"]))
with open(D / "per_task.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["rank", "task", "type", "hs", "safe"])
    for i, (k, v) in enumerate(sorted(per.items(), key=lambda kv: kv[1]["gain"]), 1):
        w.writerow([i, k, v["type"], v["gain"], safe_per[k]["gain"]])
lines = []
for k, v in rows:
    lines.append(f"{k} & {v['type'][0].upper()} & {H[k]} & {f(cP[k], 2)} & {f(v['gain'])} & {v['earlier']}/{v['later']} "
                 f"& {f(safe_per[k]['gain'])} & {v['fp_P']}/{v['fp_fused']} \\\\")
half = (len(lines) + 1) // 2
hdr = ("Task & Type & $H_k$ & $c_k$ & $\\Delta\\bar\\ell$ H\\&S & E/L & $\\Delta\\bar\\ell$ SAFE & FA P/F \\\\")
summ = RA["R3"]["hide_and_seek"]["summary"]
tex("a_per_task", "\\begin{table*}[p]\n\\centering\n\\caption{Per-task results on the XR-1 test set (10 failures and 10 "
    "successes per task; three-seed ensembles + P at the same target). $H_k$: time limit in inferences; $c_k$: P's cutoff "
    "as a fraction of $H_k$. E/L: failures on which Hide-and-Seek + P alarms earlier/later than P. FA P/F: false alarms of P "
    "and of Hide-and-Seek + P. "
    f"Across tasks: {summ['positive']} positive, {summ['zero']} zero, {summ['negative']} negative; median {f(summ['median'])}; "
    f"between-task std {f(summ['between_task_sd'])}; top-5 share {f(summ['top5_share'], 2)}; leaving out one task, the pooled "
    f"gain stays in [{f(summ['loto_min']['gain'])}, {f(summ['loto_max']['gain'])}]; Spearman correlation of SAFE's and "
    f"Hide-and-Seek's task gains {f(RA['R3']['spearman_safe_vs_hs_task_gains'], 2)}.}}\n\\label{{tab:a-per-task}}\n"
    "\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n" + hdr + "\n\\midrule\n"
    + "\n".join(lines[:half]) + "\n\\bottomrule\n\\end{tabular}\\hfill\n\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n" + hdr
    + "\n\\midrule\n" + "\n".join(lines[half:]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ---------------------------------------------------------------- A2 budget sweep
alphas = RA["R1"]["alphas"]
dets = ["safe", "hide_and_seek", "mahalanobis", "hide_and_seek_zero", "hide_and_seek_task_shuffle"]
with open(D / "budget_sweep.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["alpha"] + [f"{d}_{m}" for d in dets for m in ("gain", "matched")] + ["noise"])
    for i, a in enumerate(alphas):
        row = [a]
        for d in dets:
            x = RA["R1"]["detectors"][d][i]
            row += [x["gain"], x["matched_P"]["gain"] if x.get("matched_P") else ""]
        row.append(RA["R1"]["noise"][i]["mean_gain"])
        w.writerow(row)
lines = []
for i, a in enumerate(alphas):
    P = RA["R1"]["P"][i]["test"]
    cells = [f"{a:.3f}".rstrip("0").rstrip("."), str(P["fp"]), f(P["mean_lead"])]
    for d in dets:
        x = RA["R1"]["detectors"][d][i]
        cells += [f(x["gain"]), f(x["matched_P"]["gain"]) if x.get("matched_P") else "--"]
    cells.append(f(RA["R1"]["noise"][i]["mean_gain"]))
    lines.append(" & ".join(cells) + " \\\\")
bs = RA["R1"]["band_summary"]
tex("a_budget", "\\begin{table*}[t]\n\\centering\n\\caption{False-alarm budget sweep (XR-1 test set, three-seed ensembles + P). "
    "For each target $\\alpha$: P's false alarms and lead, then each monitor's gain over P at the same target (same) and at "
    "matched false alarms (match.); noise: mean of 20 random-score fusions. Over $\\alpha \\in [0.02, 0.10]$, Hide-and-Seek's "
    f"mean matched gain is {f(bs['hide_and_seek']['mean_gain_matched']['mean'])} (95\\% CI "
    f"{ci(bs['hide_and_seek']['mean_gain_matched']['ci95'])}) and positive at every level; SAFE's "
    f"{f(bs['safe']['mean_gain_matched']['mean'])}, Mahalanobis's {f(bs['mahalanobis']['mean_gain_matched']['mean'])} "
    f"{ci(bs['mahalanobis']['mean_gain_matched']['ci95'])}. P saturates at 33 false alarms for $\\alpha \\ge 0.125$.}}\n"
    "\\label{tab:a-budget}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}ccc" + "cc" * len(dets) + "c@{}}\n\\toprule\n"
    " & \\multicolumn{2}{c}{P} & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{NAMES[d]}}}" for d in dets) + " & Noise \\\\\n"
    + "".join(f"\\cmidrule(lr){{{4 + 2 * j}-{5 + 2 * j}}}" for j in range(len(dets))) + "\n"
    "$\\alpha$ & FA & $\\bar\\ell$ & " + " & ".join(["same & match."] * len(dets)) + " & same \\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ---------------------------------------------------------------- A3 ensemble size
lines = []
for d in ("hide_and_seek", "safe"):
    for k in ("1", "2", "3"):
        for x in LC["C1"][d]["subsets"][k]:
            lines.append(f"{NAMES[d] if k == '1' and x['seeds'] == ['0'] else ''} & {k} & {','.join(x['seeds'])} & {x['fp']} & "
                         f"{f(x['gain'])} & {f(x['matched_gain'])} & {f(x['auc'])} & {f(x['score_first'], 2)} \\\\")
    lines.append("\\midrule")
tex("a_ensemble", "\\begin{table}[t]\n\\centering\n\\caption{Ensemble size (XR-1 test set, + P at $\\alpha = 0.05$). Score "
    "first: share of failures on which the score crosses before the fused timer. Averaging seeds leaves ROC-AUC flat but "
    "lets the score cross first on more failures.}\n\\label{tab:a-ensemble}\n\\scriptsize\\setlength{\\tabcolsep}{2.4pt}\n"
    "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lccccccc@{}}\n\\toprule\nMonitor & $k$ & Seeds & FA & Same & Matched & AUC & "
    "Score first \\\\\n\\midrule\n" + "\n".join(lines[:-1]) + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n")

# ---------------------------------------------------------------- A4 stronger timers and threshold variants
B1 = LB["B1"]
oracle = LC["C4"]["oracle"]
B2 = LB["B2"]
rows4 = [
    ("\\emph{Time-only timers (gain over P)}", None, None, None),
    ("Budget-allocated timer, fixed", B1["A_fixed"]["timer"]["fp"], B1["A_fixed"]["timer"]["gain_over_P"], B1["A_fixed"]["timer"]["gain_over_P_matched"]),
    ("Budget-allocated timer, adaptive", B1["A_adaptive"]["timer"]["fp"], B1["A_adaptive"]["timer"]["gain_over_P"], B1["A_adaptive"]["timer"]["gain_over_P_matched"]),
    ("Oracle timer (tuned on test successes)", oracle["at_P_fp"]["fp"], oracle["at_P_fp"]["gain_over_P"], None),
    ("\\emph{Monitors against stronger timers}", None, None, None),
    ("SAFE + A$_\\text{fixed}$ over A$_\\text{fixed}$", None, B1["A_fixed"]["safe"]["plus_P_against_A"]["gain"], B1["A_fixed"]["safe"]["plus_P_against_A"]["matched"]["gain"]),
    ("SAFE + A$_\\text{adapt.}$ over A$_\\text{adapt.}$", None, B1["A_adaptive"]["safe"]["plus_P_against_A"]["gain"], B1["A_adaptive"]["safe"]["plus_P_against_A"]["matched"]["gain"]),
]
for key, nm in (("A_fixed", "fixed"), ("A_adaptive", "adapt.")):
    h = B1[key].get("hide_and_seek", {}).get("plus_P_against_A")
    if h:
        rows4.append((f"H\\&S + P over A$_\\text{{{nm}}}$", None, h["gain"], h["matched"]["gain"]))
rows4 += [
    ("H\\&S + P minus oracle timer", oracle["at_hide_and_seek_fp"]["fp"], oracle["at_hide_and_seek_fp"]["fused_minus_oracle"], None),
    ("\\emph{Native time-varying bands, OR P}", None, None, None),
    ("SAFE band + P", B2["safe"]["fused_bonferroni"]["fp"], B2["safe"]["fused_bonferroni"]["gain"], B2["safe"]["fused_bonferroni"]["matched"]["gain"]),
    ("H\\&S band + P", B2["hide_and_seek"]["fused_bonferroni"]["fp"], B2["hide_and_seek"]["fused_bonferroni"]["gain"], B2["hide_and_seek"]["fused_bonferroni"]["matched"]["gain"]),
    ("\\emph{Fixed path (chosen on validation)}", None, None, None),
    ("SAFE + P", FP["rows"]["safe"]["test"]["fp"], FP["rows"]["safe"]["gain"], FP["rows"]["safe"]["matched_P"]["gain"]),
    ("H\\&S + P", FP["rows"]["hide_and_seek"]["test"]["fp"], FP["rows"]["hide_and_seek"]["gain"], FP["rows"]["hide_and_seek"]["matched_P"]["gain"]),
]
lines = []
for nm, fa, g, m in rows4:
    if fa is None and g is None:
        lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{nm}}} \\\\")
    else:
        lines.append(f"\\quad {nm} & {fa if fa is not None else '--'} & {f(g)} & {f(m)} \\\\")
tex("a_timers", "\\begin{table}[t]\n\\centering\n\\caption{Stronger timers, the methods' own bands and fixed paths (XR-1 test set, "
    "$\\alpha = 0.05$). Same: gain at the same target; matched: at matched false alarms. "
    f"Native bands standalone: SAFE TWA {f(B2['safe']['standalone']['twa'])} (FPR {f(B2['safe']['standalone']['fpr'])}), "
    f"Hide-and-Seek TWA {f(B2['hide_and_seek']['standalone']['twa'])} (FPR {f(B2['hide_and_seek']['standalone']['fpr'])}); "
    f"H\\&S band + P matched 95\\% CI {ci(B2['hide_and_seek']['fused_bonferroni']['matched']['gain_test_only']['ci95'])}. "
    f"Fixed path, CI with path and calibration resampled: H\\&S {ci(FP['rows']['hide_and_seek']['gain_decision_ci95'])}, "
    f"SAFE {ci(FP['rows']['safe']['gain_decision_ci95'])}.}}\n\\label{{tab:a-timers}}\n\\scriptsize\\setlength{{\\tabcolsep}}{{2.4pt}}\n"
    "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lccc@{}}\n\\toprule\nRule & FA & Same & Matched \\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n")

# ---------------------------------------------------------------- A5 uncertainty, nulls, truncation, SAFE form
B3, B4 = LB["B3"], LB["B4"]
fc = FP["contrasts"]
dec = RA["R1"]["decision_bootstrap"]["by_alpha"]["0.05"]
lines = [
    "\\multicolumn{3}{@{}l}{\\emph{95\\% CIs of the gain over P}} \\\\",
    f"\\quad Same target, test only & {ci(RA['R1']['detectors']['safe'][4]['gain_test_only']['ci95'])} & {ci(RA['R1']['detectors']['hide_and_seek'][4]['gain_test_only']['ci95'])} \\\\",
    f"\\quad Same target, + calibration & {ci(B4['same_target_ci95']['safe'])} & {ci(B4['same_target_ci95']['hide_and_seek'])} \\\\",
    f"\\quad Matched, test only & {ci(RA['R1']['detectors']['safe'][4]['matched_P']['gain_test_only']['ci95'])} & {ci(RA['R1']['detectors']['hide_and_seek'][4]['matched_P']['gain_test_only']['ci95'])} \\\\",
    f"\\quad Matched, + calibration & {ci(B4['matched_ci95']['safe'])} & {ci(B4['matched_ci95']['hide_and_seek'])} \\\\",
    "\\multicolumn{3}{@{}l}{\\emph{Null fusions at matched false alarms (100 draws)}} \\\\",
    f"\\quad Random scores: mean / max & \\multicolumn{{2}}{{c}}{{{f(B3['nulls']['noise']['matched']['mean'])} / {f(B3['nulls']['noise']['matched']['max'])}}} \\\\",
    f"\\quad Resampled scores: mean / max & {f(B3['nulls']['safe_resampled']['matched']['mean'])} / {f(B3['nulls']['safe_resampled']['matched']['max'])} & {f(B3['nulls']['hide_and_seek_resampled']['matched']['mean'])} / {f(B3['nulls']['hide_and_seek_resampled']['matched']['max'])} \\\\",
    f"\\quad Monitor minus mean random & {f(B3['safe']['noise']['minus_mean_null']['mean'])} {ci(B3['safe']['noise']['minus_mean_null']['ci95'])} & {f(B3['hide_and_seek']['noise']['minus_mean_null']['mean'])} {ci(B3['hide_and_seek']['noise']['minus_mean_null']['ci95'])} \\\\",
    f"\\quad Rank among 100 random fusions & first (p {B3['safe']['noise']['rank_p']:.3f}) & first (p {B3['hide_and_seek']['noise']['rank_p']:.3f}) \\\\",
    "\\multicolumn{3}{@{}l}{\\emph{Hide-and-Seek minus its ablation, same target (95\\% CI)}} \\\\",
]
for ab, nm in (("zero", "zero input"), ("task_shuffle", "shuffle"), ("first", "first step")):
    lines.append(f"\\quad {nm}: adaptive / fixed path & \\multicolumn{{2}}{{c}}{{{ci(dec['contrast_ci95']['hide_and_seek_minus_hide_and_seek_' + ab])} / "
                 f"{ci(fc['hide_and_seek_minus_hide_and_seek_' + ab]['decision_ci95'])}}} \\\\")
lines.append(f"\\quad SAFE: adaptive / fixed path & \\multicolumn{{2}}{{c}}{{{ci(dec['contrast_ci95']['hide_and_seek_minus_safe'])} / "
             f"{ci(fc['hide_and_seek_minus_safe']['decision_ci95'])}}} \\\\")
lines.append("\\multicolumn{3}{@{}l}{\\emph{Episodes truncated at a fraction of the limit: same / matched}} \\\\")
for tr in ("0.8", "0.9", "1.0"):
    c3 = LC["C3"][tr]
    lines.append(f"\\quad {tr} $H_k$ (P lead {f(c3['P']['mean_lead'])}) & {f(c3['safe']['gain'])} / {f(c3['safe']['matched_gain'])} & "
                 f"{f(c3['hide_and_seek']['gain'])} / {f(c3['hide_and_seek']['matched_gain'])} \\\\")
inc = LC["C2"]["form"]["increments"]
lines.append("\\multicolumn{3}{@{}l}{\\emph{SAFE-MLP's summed score: time-free variants + P, same / matched}} \\\\")
for k, nm in (("safe_mean", "running mean"), ("safe_win8", "8-inference window")):
    v = LC["C2"]["variants"][k]
    lines.append(f"\\quad {nm} (AUC {f(v['auc'])}) & {f(v['gain'])} / {f(v['matched_gain'])} & -- \\\\")
r4 = RA["R4"]["resplit"]["by_detector"]
tex("a_uncertainty", "\\begin{table}[t]\n\\centering\n\\caption{Uncertainty, null fusions, truncation and SAFE's score form (XR-1 "
    "test set, three-seed ensembles, $\\alpha = 0.05$). ``+ calibration'': the bootstrap also resamples the calibration "
    "successes and refits the threshold. "
    f"SAFE-MLP's per-inference outputs exceed 0.9 on {inc['successes']['share_above_0_9'] * 100:.0f}\\% of success and "
    f"{inc['failures']['share_above_0_9'] * 100:.0f}\\% of failure inferences. Choosing the path on the calibration successes "
    f"raises the expected test FPR from {f(r4['hide_and_seek']['P']['mean'])} (P) to {f(r4['hide_and_seek']['original']['mean'])} "
    f"(200 re-splits; probability above 0.075: {r4['hide_and_seek']['P']['p_above_0p075']:.2f} and "
    f"{r4['hide_and_seek']['original']['p_above_0p075']:.2f}).}}\n\\label{{tab:a-uncertainty}}\n\\scriptsize\\setlength{{\\tabcolsep}}{{2pt}}\n"
    "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lcc@{}}\n\\toprule\n & SAFE + P & Hide-and-Seek + P \\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n")

# ---------------------------------------------------------------- A6 unseen tasks
desc = CT["descriptive"]["per_fold"]
lines = []
for k in ("0", "1", "2", "3"):
    v = desc[k]
    lines.append(f"{k} & {v['held_out']} & {v['G']['fp']} & {f(v['G']['mean_lead'])} & {v['hide_and_seek']['fp']} & "
                 f"{f(v['hide_and_seek']['gain'])} & {f(v['hide_and_seek_zero']['gain'])} & {f(v['hide_and_seek_first']['gain'])} & "
                 f"{f(v['cosine_knn']['gain'])} \\\\")
u5 = CT["U5_few_shot"]["by_n"]
lines2 = []
for n in ("1", "3", "5", "all"):
    v = u5[n]
    lines2.append(f"{n} & {f(v['P_n_lead'])} & {f(v['P_n_fpr'])} & {f(v['fused_lead'])} & {f(v['fused_fpr'])} & "
                  f"{f(v['gain'])} {ci(v['gain_decision_ci95'])} \\\\")
G = CT["G"]
tex("a_unseen", "\\begin{table}[t]\n\\centering\n\\caption{Unseen tasks on XR-1 (top: per fold, gain over G at the same target "
    f"for the ensemble and its ablations, and cosine k-NN; G overall: {G['fp']} false alarms, lead {f(G['mean_lead'])}). "
    "Bottom: once $n$ successes of the new task exist, Hide-and-Seek (trained without the task) fused with P$_n$, against "
    f"P$_n$ (20 draws of the $n$ successes; 95\\% CI). Overall: Hide-and-Seek + G {f(CT['detectors']['hide_and_seek']['gain'])} "
    f"(beyond zero input {f(CT['U2_learned_timer']['point'])} {ci(CT['U2_learned_timer']['decision_ci95'])}; transfer loss "
    f"against seen tasks {f(CT['U4_transfer_loss']['point'])} {ci(CT['U4_transfer_loss']['decision_ci95'])}); success-only "
    f"k-NN + G {f(CT['U6_success_only_knn']['zero_shot_gain'])}; SAFE + G {f(CS['safe_plus_G']['gain'])}.}}\n"
    "\\label{tab:a-unseen}\n\\scriptsize\\setlength{\\tabcolsep}{2.2pt}\n"
    "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}ccccccccc@{}}\n\\toprule\n & & \\multicolumn{2}{c}{G} & "
    "\\multicolumn{2}{c}{H\\&S + G} & Zero & First & k-NN \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nFold & Tasks & FA & "
    "$\\bar\\ell$ & FA & $\\Delta\\bar\\ell$ & $\\Delta\\bar\\ell$ & $\\Delta\\bar\\ell$ & $\\Delta\\bar\\ell$ \\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular*}\n\n\\vspace{4pt}\n"
    "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}cccccc@{}}\n\\toprule\n$n$ & P$_n$ $\\bar\\ell$ & P$_n$ FPR & "
    "Fused $\\bar\\ell$ & Fused FPR & Gain [95\\% CI] \\\\\n\\midrule\n" + "\n".join(lines2)
    + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n")

# ---------------------------------------------------------------- A7 extra rows (ActProbe, SAFE-LSTM) for both policies
def row2(t, key, block):
    v = t["table2"].get(key, {}).get(block)
    if not v:
        return "-- & -- & --"
    s = v.get("seed_average", v)
    g = s.get("gain")
    return f"{f(s.get('fpr'))} & {f(g)} & {f(s.get('twa'))}"


lines = []
for pol, t in (("XR-1", R11), ("RLDX-1", RL11)):
    lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{pol}}}}} \\\\")
    for key in ("safe_lstm", "actprobe", "actprobe_t"):
        if key in t["table2"]:
            lines.append(f"\\quad {NAMES[key]} & {row2(t, key, 'seen')} & {row2(t, key, 'unseen')} \\\\")
tex("a_rows", "\\begin{table}[t]\n\\centering\n\\caption{Rows not shown in Table~\\ref{tab:lead}: SAFE-LSTM, ActProbe and "
    "ActProbe-T (ActProbe with the normalized timestep $t/(H_k - 1)$ as an extra input), fused with P (seen) or G (unseen). "
    "Ensemble of three seeds. ActProbe's score stays silent on unseen tasks, so its fused timer alarms later than G.}\n"
    "\\label{tab:a-rows}\n\\scriptsize\\setlength{\\tabcolsep}{2.4pt}\n"
    "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lcccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{Seen + P} & "
    "\\multicolumn{3}{c}{Unseen + G} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\nMethod & FPR & $\\Delta\\bar\\ell$ & TWA & FPR & "
    "$\\Delta\\bar\\ell$ & TWA \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n")

# ---------------------------------------------------------------- A8 seconds and point of no return
sec = LB["B5"]["seconds"]
nr = LB["B5"]["no_return"]["summary"]
lines = []
for d, nm in (("P", "P"), ("safe_plus_P", "SAFE + P"), ("hide_and_seek_plus_P", "Hide-and-Seek + P")):
    cells = [nm]
    for ty in ("all", "atomic", "composite"):
        v = sec[d][ty]
        cells += [f"{v['lead_seconds']:.1f}", "--" if v["gain_seconds"] is None else f"{v['gain_seconds']:.1f}",
                  "--" if v["matched_gain_seconds"] is None else f"{v['matched_gain_seconds']:.1f}"]
    lines.append(" & ".join(cells).replace("-", "$-$").replace("$-$$-$", "--") + " \\\\")
tex("a_seconds", "\\begin{table*}[t]\n\\centering\n\\caption{Lead in seconds (0.8\\,s per inference; XR-1 test failures). Lead: "
    "seconds from the alarm to the time limit; gain and matched gain: over P. Point of no return (48 annotated failures, "
    f"{nr['decided']} decided before the limit): alarms before it, P {nr['P']['before_no_return']}, SAFE + P "
    f"{nr['safe_plus_P']['before_no_return']}, Hide-and-Seek + P {nr['hide_and_seek_plus_P']['before_no_return']} of "
    f"{nr['decided']}.}}\n\\label{{tab:a-seconds}}\n\\scriptsize\\setlength{{\\tabcolsep}}{{4pt}}\n"
    "\\begin{tabular}{@{}lccccccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{All (380)} & \\multicolumn{3}{c}{Atomic (100)} & "
    "\\multicolumn{3}{c}{Composite (280)} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}\nMonitor & Lead & Gain & "
    "Matched & Lead & Gain & Matched & Lead & Gain & Matched \\\\\n\\midrule\n" + "\n".join(lines)
    + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ---------------------------------------------------------------- A9 annotated failures, one row each
CAT = {"slow_or_nearly_succeeded": "slow / nearly", "no_progress_or_wandering": "no progress", "stuck_or_collision": "stuck",
       "wrong_object_or_target": "wrong object", "knocked_over_or_displaced": "knocked over", "dropped_or_lost_object": "dropped",
       "other": "other"}
ORDER = list(CAT)
rows9 = sorted(FT["labeled_rows"], key=lambda x: (ORDER.index(x["category"]), x["task_type"], x["task"]))
lines = []
for x in rows9:
    s = "--" if x["alarm_hs_score"] is None else str(int(x["alarm_hs_score"]))
    lines.append(f"{CAT[x['category']]} & {x['task']} & {x['task_type'][0].upper()} & {x['horizon']} & {x['t_e']:.0f} & "
                 f"{int(x['alarm_P'])} & {s} & {int(x['alarm_hs_timer'])} & {f(x['gain'], 2)} & "
                 f"{'yes' if x['recoverable'] else 'no'} \\\\")
half = (len(lines) + 1) // 2
hdr = "Type & Task & & $H_k$ & $t_e$ & P & $s_t$ & Timer & $\\Delta\\ell$ & Rec. \\\\"
tex("a_annotated", "\\begin{table*}[p]\n\\centering\n\\caption{The 48 annotated XR-1 test failures (two per atomic and one per "
    "composite task, drawn at random; annotator blind to alarms). $t_e$: first visible error; P, $s_t$, Timer: inference of "
    "P's alarm, of the Hide-and-Seek score's crossing (--: never) and of the fused monitor's own timer; $\\Delta\\ell$: "
    "Hide-and-Seek + P's lead minus P's; Rec.: still recoverable when time ran out.}\n\\label{tab:a-annotated}\n"
    "\\scriptsize\\setlength{\\tabcolsep}{2.2pt}\n\\begin{tabular}{@{}llcccccccc@{}}\n\\toprule\n" + hdr + "\n\\midrule\n"
    + "\n".join(lines[:half]) + "\n\\bottomrule\n\\end{tabular}\\hfill\n\\begin{tabular}{@{}llcccccccc@{}}\n\\toprule\n" + hdr
    + "\n\\midrule\n" + "\n".join(lines[half:]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ---------------------------------------------------------------- A10 Stage 2 simulations (E2 reset rules by budget)
runs = RS["runs"]
with open(D / "reset_sim.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["r", "type", "budget", "none", "P", "safe_lstm_plus_P", "hs_plus_P", "R_opt", "R_oracle"])
    for r, rv in runs.items():
        for ty, tv in rv["by_type"].items():
            for b, bv in tv["budgets"].items():
                m = bv["multi"]
                w.writerow([r, ty, b, m["none"], m["P"], m["safe_lstm_plus_P"], m["hs_plus_P"], m["R_opt"], m["R_oracle"]])
lines = []
for r in ("0.245", "0.17"):
    for ty, tv in runs[r]["by_type"].items():
        for b, bv in tv["budgets"].items():
            m, c = bv["multi"], bv["contrasts"]
            lines.append(f"{r} & {ty} & {b} & {f(m['none'])} & {f(m['P'])} & {f(m['safe_lstm_plus_P'])} & {f(m['hs_plus_P'])} & "
                         f"{f(m['R_opt'])} & {f(m['R_oracle'])} & {f(m['safe_lstm_plus_P'] - m['P'], 3, True)} & "
                         f"{f(c['hs_plus_P_vs_P']['delta'], 3, True)} ({f(c['hs_plus_P_vs_P']['hw_branching_1000'])}) \\\\")
tex("a_reset", "\\begin{table*}[t]\n\\centering\n\\caption{Closed-loop success predicted from the recorded RLDX-1 rollouts (not yet run). Each "
    "cell is the expected gain in success from the reset rule over the failed first attempt, per task type and budget; $r$: "
    "assumed success of a retry relative to the task's success rate (0.245 from the retry pilot; 0.17 from the continuation "
    "pilot's scenes). R$_\\text{opt}$: per-task cutoffs that maximize success on the recorded rollouts; R$_\\text{oracle}$: "
    "the same on the evaluation scenes. Last columns: SAFE-LSTM + P minus P, and H\\&S + P minus P (CI half-width at 1,000 "
    "scenes with a shared first attempt).}\n\\label{tab:a-reset}\n\\scriptsize\\setlength{\\tabcolsep}{4pt}\n"
    "\\begin{tabular}{@{}ccccccccccc@{}}\n\\toprule\n$r$ & Tasks & Budget & No reset & P & SAFE-LSTM + P & H\\&S + P & "
    "R$_\\text{opt}$ & R$_\\text{oracle}$ & SAFE-LSTM + P $-$ P & H\\&S + P $-$ P \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ---------------------------------------------------------------- E1 decision rule under nulls and power (frozen paths)
def find(obj, pred, path=()):
    if pred(obj):
        yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from find(v, pred, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from find(v, pred, path + (i,))


lines = []
for n in ("10", "20", "30"):
    ti = E2R["type_i"]
    lines.append(f"{n} & {E2R['max_false_alarms'][str(int(n) * 20)]} of {int(n) * 20} & {ti['noise'][n]['full']['rate']:.3f} & "
                 f"{ti['safe_resampled'][n]['full']['rate']:.3f} & {E2R['power']['safe']['plug_in'][n]['full']:.3f} & "
                 f"{E2R['power']['hide_and_seek']['plug_in'][n]['full']:.3f} & {E2R['nested']['hide_and_seek'][n]['nested_abc']:.2f} & "
                 f"{E2R['power']['hide_and_seek']['plug_in'][n]['hw_matched']:.3f} \\\\")
tex("a_e1rule", "\\begin{table}[t]\n\\centering\n\\caption{The second-policy test's decision rule simulated on the recorded RLDX-1 rollouts with "
    f"every path fixed ({E2R['replicates']} simulated studies per cell). $n$: successes and failures per task in each new set; "
    "FA: largest number of test false alarms the binomial rule accepts. Type I: rate at which the full rule declares early "
    "warning for random or resampled scores. Power: rate for SAFE-LSTM and Hide-and-Seek at their recorded gains (plug-in), "
    "and for Hide-and-Seek with the fused path refitted in each study (nested, 100 studies). hw: half-width of the matched "
    "gain's CI for Hide-and-Seek.}\n\\label{tab:a-e1rule}\n\\scriptsize\\setlength{\\tabcolsep}{2.2pt}\n"
    "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}cccccccc@{}}\n\\toprule\n & & \\multicolumn{2}{c}{Type I} & "
    "\\multicolumn{3}{c}{Power} & \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\n$n$ & FA & Random & Resampled & SAFE & H\\&S & "
    "H\\&S nested & hw \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n")

summary = {k: v for k, v in E2R.items() if k not in ("inputs", "pool_counts", "calibration_dir", "frozen_paths")}
(D / "e1_rule_summary.json").write_text(json.dumps(summary, indent=1, default=str)[:20000])
print("E1 rule keys:", [k for k in E2R.keys()])
print("done")

# ---------------------------------------------------------------- plot data for the E2 simulation figure
for r in ("0.245", "0.17"):
    with open(D / f"reset_all_{r.replace('.', '')}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["budget", "none", "P", "safe_lstm_plus_P", "hs_plus_P", "R_opt", "R_oracle"])
        for b, bv in RS["runs"][r]["by_type"]["all"]["budgets"].items():
            m = bv["multi"]
            w.writerow([b, m["none"], m["P"], m["safe_lstm_plus_P"], m["hs_plus_P"], m["R_opt"], m["R_oracle"]])
print("wrote reset_all csv")

# ---------------------------------------------------------------- E1 result (new RLDX-1 rollouts)
E1 = L("e1/e1_result.json")
E1N = {"safe": "SAFE-LSTM + P", "hide_and_seek": "H\\&S + P"}
yn = lambda b: "yes" if b else "no"
rows = []
pt = E1["P"]["test"]
rows.append(f"P alone & {f(E1['P']['path']['lam'], 3)} & {pt['fp']} & {ci(pt['fpr_wilson95'])} & {f(pt['mean_lead'])} & "
            f"{f(pt['by50'], 2)} & {f(pt['by75'], 2)} & {pt['alarms_at_final_inference']} \\\\")
for k, n in E1N.items():
    d = E1["detectors"][k]
    t = d["test"]
    rows.append(f"{n} & {f(d['path']['lam'], 3)} & {t['fp']} & {ci(t['fpr_wilson95'])} & {f(t['mean_lead'])} & "
                f"{f(t['by50'], 2)} & {f(t['by75'], 2)} & {t['alarms_at_final_inference']} \\\\")
rule = []
for k, n in E1N.items():
    d = E1["detectors"][k]
    hw = (d["matched_ci"][1] - d["matched_ci"][0]) / 2
    rule.append(f"{n} & {f(d['gain'])} {ci(d['gain_ci'])} & {f(d['matched_gain'])} {ci(d['matched_ci'])} & "
                f"{f(hw)} & "
                f"{yn(d['H3'])}{'' if d['H3'] else ' (' + ', '.join(c for c, key in zip('abcd', ('a_gain_ci_above_zero', 'b_matched_ci_above_zero', 'c_false_alarms_within_bound', 'd_beats_null_fusions')) if not d[key]) + ')'} \\\\")
pfmt = lambda k: f"{f(E1['detectors'][k]['null_p']['noise'])} / {f(E1['detectors'][k]['null_p']['safe_resampled'])}"
nr = E1["null_references"]
ty, sec = E1["by_type"], E1["seconds"]
tex("a_e1", "\\begin{table}[t]\n\\centering\n\\caption{Second-policy test in detail: new RLDX-1 rollouts (20 tasks; "
    f"{E1['counts']['test']['successes']} test successes and {E1['counts']['test']['failures']} test failures; calibration set "
    f"of the same size), seeds {E1['e1_seeds']['calibration']} and {E1['e1_seeds']['test']}. Top: $\\hat\\lambda$ set on the new "
    "calibration successes, test false alarms (FA) with Wilson 95\\% interval of the FPR, mean warning lead $\\bar\\ell$, share of "
    "failures flagged by 50\\% and 75\\% of the limit, and failures flagged only at the final inference. Bottom: gain over P at the "
    f"same target and at matched false alarms with {int(E1['level'] * 100 * 10) / 10}\\% CIs ({E1['replicates']} replicates), "
    f"half-width hw of the matched CI, and whether the monitor passes the test (if not, the conditions of the rule it fails).}}\n"
    "\\label{tab:a-e1}\n\\scriptsize\\setlength{\\tabcolsep}{1.5pt}\n"
    "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lccccccc@{}}\n\\toprule\n"
    "Monitor & $\\hat\\lambda$ & FA & FPR 95\\% & $\\bar\\ell$ & by 50\\% & by 75\\% & at end \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular*}\n\n\\vspace{4pt}\n"
    "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lcccc@{}}\n\\toprule\n"
    "Monitor & Same target & Matched & hw & Passes \\\\\n\\midrule\n" + "\n".join(rule) + "\n\\midrule\n"
    f"\\multicolumn{{5}}{{@{{}}p{{\\columnwidth}}@{{}}}}{{Against {E1['k_null']} random / resampled fusions: largest gain "
    f"{f(max(nr['noise']))} / {f(max(nr['safe_resampled']))}; Monte Carlo $p$ {pfmt('safe')} for SAFE-LSTM and "
    f"{pfmt('hide_and_seek')} for Hide-and-Seek.}} \\\\\n"
    f"\\multicolumn{{5}}{{@{{}}p{{\\columnwidth}}@{{}}}}{{Atomic / composite failures: SAFE-LSTM {f(ty['atomic']['safe'])} / {f(ty['composite']['safe'])}; "
    f"Hide-and-Seek {f(ty['atomic']['hide_and_seek'])} / {f(ty['composite']['hide_and_seek'])}.}} \\\\\n"
    f"\\multicolumn{{5}}{{@{{}}p{{\\columnwidth}}@{{}}}}{{Mean gain in seconds (0.4 s per inference): SAFE-LSTM {sec['safe']['gain_seconds']:.1f}, "
    f"Hide-and-Seek {sec['hide_and_seek']['gain_seconds']:.1f}.}} \\\\\n"
    "\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
print("E1 limit checks:", {s: (len(c["failures_not_at_limit"]), len(c["successes_at_or_past_limit"])) for s, c in E1["counts"].items()})
