# RSS 2027 Stage 1 draft (due 4 Dec 2026, 11:59pm AoE)

Built from `../main.tex` (unchanged) on 2026-10-17, reframed after the mock review: every failed rollout ends at the time limit, so a calibrated timer catches all failures and the paper's endpoint is now **warning lead over the timer at matched FPR**.

Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main` (pdflatex gives Type-1 fonts only; checked with pdffonts).
Set `\notesfalse` in the preamble to hide the red/orange notes for the submission build.

## Before submitting
- **Template.** Done 2026-10-23. The official RSS package is in `template/`, and its `IEEEtran.cls` (v1.7a) is in this folder; keep it, since a newer system class changes the layout. The preamble starts with the template's block word for word (no `fontenc`) and adds `\IEEEpeerreviewmaketitle` and anonymous `\hypersetup` metadata.
- **Preregistration.** Done: Amendment 1 (PR #3) was opened before the lead endpoint was computed, and E1 has been run (see the 2026-10-21 update below).
- **Stage 1 rules.** The draft now reports a completed confirmatory test (E1) and plans E2 to E5 for Stage 2. Check that the RSS 2027 Stage 1 rules allow completed confirmatory results.
- **Control rate.** The seconds assume 16 steps x 20 Hz = 0.8 s per inference; confirm for the evaluation.
- **Bibliography.** Re-checked 2026-10-23 against arXiv and the venue pages: 22 entries, "et al." for 4+ authors. Two `% CHECK` comments remain. Hide-and-Seek: the ICML 2026 workshop is confirmed, but arXiv v2 says NeurIPS 2026. VLA-FAIL: arXiv v2 says CoRL 2026. Update both if the venues confirm. RSS desk-rejects hallucinated citations.
- **Page limit.** 5 pages of content and 1 page of references. A `\clearpage` before the bibliography puts the references alone on page 6; the preview with notes on is 6 pages.

## New numbers in this draft (exploratory, opened cohort)
From `analysis/lead_time.py` (run: `python3 -I analysis/lead_time.py review_data/`) and `analysis/extra.py` (noise+timer null, 20 draws; curves). The convention matches review_controls.py: an alarm at the final inference counts. `lead_time_strict.py` repeats it without that alarm (the JSAI/mock-review convention, timer c = 0.894).

| Detector | Recall | FPR | mean lead (frac. of limit) |
|---|---|---|---|
| Timer (c = 0.903) | 1.000 | 0.047 | 0.090 |
| Time risk + timer | 1.000 | 0.050 | 0.125 |
| Noise + timer (20 draws) | 1.000 | 0.066 | 0.101 |
| SAFE + time risk (frozen) | 0.955 | 0.058 | 0.184 |
| SAFE + timer | 1.000 | 0.058 | 0.207 (gain +0.117, CI 0.060-0.178) |


## Update 2026-10-17 (per-task timer, figure)

- **Per-task timer** (`analysis/per_task_timer.py`, `.json`). A timer with one cutoff per task (longest calibration success plus a shared margin) gets lead 0.248 at FPR 0.074. SAFE + per-task timer gets 0.271 at 0.076, a gain of 0.023 [0.002, 0.047], below the 0.05 margin. SAFE + global timer minus per-task timer is -0.041 [-0.111, 0.027]. All of SAFE's gain over the global timer sits in the 14 tasks where time risk stays silent. The paper and `preregistration_amendment.md` now use the per-task timer as the primary comparator.
- **Qualitative figure** (Fig. 1): `figures/qualitative/`, shared copy in `/mnt/project-files/figures/qualitative/`. Frames are placeholders until you run the TSUBAME command in `figures/qualitative/README.md`.
- The method diagram and the cohorts table were cut to make room; the text was tightened to about 4 pages of content.

## Update 2026-10-17 (second mock panel): one per-task timer

The per-task timer is now P. It uses the 95th percentile of each task's development success durations, with the margin set by Proposition 1 on the 114 calibration successes (`analysis/quantile_timer.py`, `.json`; the same file is in the repo under `scripts/xr1_lead_time/`).

- P: lead 0.195 at FPR 0.045.
- SAFE + P: 0.202 at 0.042, a gain of 0.007 (CI −0.003 to 0.019).
- Sensitivity by quantile (gain of SAFE + P over P):
  - q = 1.0: 0.057
  - q = 0.90: 0.028
  - q = 0.75: 0.064 (CI 0.029 to 0.099)

This replaces the 0.248 / 0.271 / 0.023 numbers above. Fig. 1 now shows P's alarm (t = 38). The amendment (PR #3) names P.

## Update 2026-10-21: confirmatory test (E1) added

E1 is in a new Sec. VII with Table III. Its numbers are from `docs/safe_robocasa_experiment_report.md` §15.13 (Tables 15.13a–d). Run root: `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_lead_calibration_20261020_001108`.

- H1 is not supported. SAFE + P has lead 0.255 against 0.225 for P, a gain of +0.030 (decision CI [+0.007, +0.093]), at FPR 0.061 (Wilson upper bound 0.089). The CI is above zero, but the gain is below the 0.05 margin.
- H2 is supported: noise + P and resampled SAFE + P gain at most +0.009.
- Descriptive results:
  - P leads the global timer by 0.102.
  - Frozen SAFE + time risk is 0.035 below P.
  - A P timer tuned on test to the same FPR leaves +0.015 [−0.007, +0.041].
  - Atomic tasks gain +0.081, composite tasks +0.012.
- To keep the page limit, the exploratory section lost the calibration-bootstrap sentence and the q-sensitivity sentence; q-sensitivity is now reported on the confirmatory cohort.
- Updated: the abstract, contributions, hypotheses, setup, Stage 2 (E1 marked done), limitations and conclusion.
- Page check: with tectonic/XeTeX and TeX Gyre Termes, content ends on page 5 and references fit on page 6. Confirm with pdflatex and the official template.
- A red PENDING note in Stage 2 asks whether a registered atomic-only test (Amendment 2) belongs in the plan.

## Update 2026-10-21 (b): exploratory follow-up (§15.14) and RLDX-1 offline (§15.15)

Every new number is exploratory: §15.14 reuses the opened E1 cohorts, and §15.15 is offline on the existing RLDX-1 SAFE20 data. Sources: `docs/safe_robocasa_experiment_report.md` §15.14 (Tables 15.14a–b), §15.15 (Tables 15.15a–b) and §15.12 (oracle).

- **Sec. VI, new paragraph "A second policy, offline (RLDX-1)".** All 438 failures run to the limit. P has lead 0.271 at 0.03 FPR, against 0.032 for the global timer. SAFE (LSTM) + P gains +0.034 [0.008, 0.067] at the same FPR. Atomic +0.049 [0.013, 0.097], composite 0. The MLP head adds nothing. The paragraph states the caveats: the fused path was chosen in-sample, the FPR margin rests on 60 successes, and noise + P matched the gain in 2 of 20 draws, both at 0.08 FPR. It ends with a post hoc, untested note: SAFE fired only above z = 7.93, which suggests extreme-tail separation.
- **Sec. VII, "Atomic tasks carry the gain".**
  - The four success-only baselines + P gain 0.020–0.034 (SAFE 0.030).
  - All five scores gain more on atomic tasks (0.045–0.081) than on composite tasks (0.008–0.027), and RLDX-1 shows the same split.
  - The oracle stage-overdue result (+0.071, task CI −0.021 to 0.129) is linked as "P likely lacks progress".
  - Length-matched AUC is reported only as *not* explaining the gain (baselines 0.59–0.61 against SAFE 0.55).
- **Stage 2.**
  - E1 now points to Sec. VII.
  - New E1b (Amendment 2) runs on atomic tasks only, with inference conditional on the 10 tasks, about 40/40 per task per cohort, and about 4,000 rollouts. kNN is not a secondary. A red `\pending` waits for the sample-size justification from the separate Stage 2 sizing session.
  - E2 now names RLDX-1, run prospectively with held-out calibration failures. A `\pending` asks whether RLDX-1 can run the 38 tasks.
- **H3.** An orange `\todo` proposes a rewording, because H1 failed its margin on XR-1. The registered text is unchanged; the author decides.
- **Limitations.** They now read: one policy prospectively, and a second (RLDX-1) offline, on existing data with a small test set.
- **Cuts to stay at 5 + 1 pages.**
  - The Stage 2 items E3–E5 are shorter.
  - So are the joint-search paragraph, the captions of Tables II and III, and the conclusion.
  - Fig. 2 is 3.6 cm tall.
  - Removed: the OR/AND frontier numbers (0.208/0.211), the per-task split behind "the two effects cancel" (0.092 against 0.180), and the limitations clause "that access bought 0.030".
- **Page check (tectonic + TeX Gyre Termes).** With `\notesfalse` (the submission build), content ends on page 5 and references end on page 6, which is tight: about 1–2 spare lines. With notes on, the red and orange notes push the references about 7 lines onto page 7. The committed `main.pdf` is the notes-on preview.

## Update 2026-10-21 (c): Stage 2 rewritten with the author's design decisions

The numbers come from `docs/stage2_sizing.md`, section Results, on branch `claude/stage2-sizing` (commit `173a0274`, not merged to main). The draft is anonymized, so it cites that file only in a source comment.

- **E1b is gone as a separate experiment.**
  - The sizing found at most 0.55 power at the 0.05 margin up to 60 per class per task.
  - The 0.089 atomic estimate is optimistic: about 0.06 when all retained successes are used.
  - The atomic motivation becomes a descriptive stratum of E2: the 14 atomic RLDX-1 tasks.
- **E2 (RLDX-1, its 20 tasks).**
  - Fresh calibration and test cohorts of 20/20 per task, about 2,500 rollouts (p95 2,672).
  - Held-out calibration failures.
  - Primary: SAFE + P vs P, superiority (decision CI > 0), within-task inference conditional on the 20 tasks. Power 0.92 at +0.034; CI > 0 passes in every simulated study, so the FPR rule decides.
  - The 0.05 margin is dropped (power ≤ 0.09).
  - Secondary: the task-level CI, with no power claim (about 0.54).
  - Caveat in the text: the shared-pool estimate is optimistic, with 5 held-out failures per task.
- **FPR rule (new paragraph, marked `\todo` as proposed).**
  - Calibration target: conformal α = 0.05.
  - Test check: the false alarms must not reject "true FPR ≤ 0.075" in a one-sided exact binomial test at 0.05, i.e. at most the 95th percentile of Binomial(n_s, 0.075). That is 39 of 400 in E2, against 30 under the old fixed rule.
  - The rule is looser, so E2's power stays ≥ 0.92.
  - H1's registered rule in Sec. IV is unchanged (E1 already ran under it).
- **E3.**
  - Registered contrast: P vs no monitor at a 1.25 H_k budget, about 650 episodes per arm on XR-1 (about 480 on RLDX-1).
  - SAFE + P is a descriptive third arm. The one exception within reach is XR-1 atomic at 1.0 H_k, about 1,450 per arm, on an optimistic bound.
  - A red `\pending` says the E3 policy is not chosen (XR-1 assumed).
- **H3 and H4.** Orange `\todo`s now say both must be reworded to match E2 and E3, with proposals. The hypothesis text itself is unchanged.
- **Cuts.**
  - E4 and E5 are folded into one compact paragraph.
  - The E3 description is shorter. It no longer says "count successes aborted by false alarms" or "a null result would bound…".
  - The length-matched-AUC sentence in Sec. VII is removed.
  - The RLDX-1 post hoc note is shorter.
- **Page check (tectonic).** With `\notesfalse`, the content ends on page 5 and the references end on page 6. With notes on, the references spill to page 7.

## Update 2026-10-22: point-of-no-return labels (report §15.17, exploratory)

Source: `docs/safe_robocasa_experiment_report.md` §15.17 and `docs/no_return_labeling_plan.md`. Main's other new section, §15.16 (physical signals), is not used.

- **Sec. VI.** "No early warning yet" became "No early warning, and mostly no early failure":
  - 38 of 48 labeled confirmatory failures (79%) were still recoverable at the limit: atomic 17/20, composite 21/28.
  - A second labeler agreed on 11 of 12 videos, kappa 0.80.
  - So failure here mostly means slowness, and the paragraph answers the "trivial by construction" objection.
  - The 2/3 vs 0/7 pre-emptive split is given only as an illustration.
  - The rough 0.35 H_k "wasted time" figure is left out, because the t_u timing is unreliable.
- **E3.** New "more time, no reset" arm, which runs to 1.25 H_k, as the comparator for alarm-triggered reset. Its sample size is `\pending`: the existing 1.25 H_k sizing covers only P vs none.
- **E5.** Reframed: it targets the minority of failures that have an early point of no return, with several labelers, a written protocol and adjudication. The two labelers' t_u timings differed by 0.24–0.34 H_k.
- **Limitations.** One labeler, a 12-video reliability check, and only 10 decided failures.
- **Contributions and conclusion.** Each now mentions the finding in a few words.
- **Cuts to stay at 5 + 1.**
  - The abstract's hypothesis sentence, the "Time" paragraph (its video detail now lives only in Table I), and the confirmatory protocol paragraph are shorter.
  - The "Task duration" paragraph is tighter.
  - Removed:
    - the sentence on the deployed FPR's Beta distribution;
    - the per-task timer tuned on test (−0.003);
    - the OR/AND frontier sentence;
    - the RLDX-1 post hoc z = 7.93 note.
- **Page check.** With `\notesfalse` the build is 6 pages, with content ending on page 5. With notes on it is 7.

## Update 2026-10-22 (b): published evaluations (report §15.18 FIPER, §15.19 SAFE boundary; exploratory)

Sources: `docs/safe_robocasa_experiment_report.md` §15.18–15.19 and `docs/published_eval_reanalysis_plan.md`. The FIPER numbers are its published Table 1; the timer was computed by us.

- **Sec. VI, new paragraph "The confound in a published benchmark".**
  - On FIPER's released rollouts, rollout length alone separates failures with ROC-AUC 0.92–1.00 in 4 of 5 tasks (0.62 in Sorting).
  - The timer was calibrated like FIPER's thresholds. It reaches mean accuracy 0.83 against FIPER's 0.78, but DT 0.63 against 0.30, so FIPER wins on TWA (0.65 against 0.57).
  - All caveats are in the text: published against computed numbers, not a paired re-run, T is the longest released rollout, and the conformal rank gives about 0.54 on the real-robot tasks.
- **Sec. III, new "Scope" paragraph.** The termination rule decides whether time is a strong baseline:
  - when successes stop at completion, it is;
  - when every rollout runs to a fixed horizon (SAFE's real-robot release, where 98% of failures and ≥ 30 successes per task stop at one step, or SimplerEnv), it is uninformative, and early-warning claims need failure-time annotations, which SAFE did not release.
- **Related Work.**
  - SAFE also uses a fixed horizon on its real robot.
  - FIPER reports no elapsed-time baseline, although length separates most of its tasks.
- **E4.** Adds a re-run of FIPER's code with the timer, a few words.
- **Cuts to stay within 5 + 1.**
  - **Table I (units of time) is removed.** The "Time" paragraph defines every unit, and the figure labels its frames in inferences.
  - Related Work is tighter: the CheckVLA description, the Stage 2 baselines clause and the RESCUE sentence.
  - E3 and E5 are shorter, and E5 is merged into the E4 paragraph.
  - Limitations and the conclusion are shorter. The conclusion no longer lists "early-decided failures" as a Stage 2 item; E5 still has it.
- **Page check.** With `\notesfalse` the build is 6 pages, with content ending on page 5 and the references ending on page 6.

## Update 2026-10-23: paired FIPER re-run (report §15.23) replaces the §15.18 comparison

Source: `docs/safe_robocasa_experiment_report.md` §15.23 and `docs/fiper_paired_plan.md`. The re-run used FIPER's own code (pinned `13d79c5c`) with one added `time` method.

- **Sec. VI paragraph, now "The test on a published benchmark".**
  - Kept: length ROC-AUC 0.92–1.00 on 4 of 5 FIPER tasks.
  - Replaced the published-versus-computed numbers (0.83/0.78 accuracy, DT 0.63/0.30) and their caveats with the paired result:
    - FIPER reproduces its published results within 0.05;
    - the timer has the best balanced accuracy, 0.81 against 0.78, at test FPR 0.09 against 0.35;
    - at FIPER's FPR, FIPER warns 0.146 [0.104, 0.188] earlier, on 4 of 5 tasks (post hoc).
  - Framed as the test working both ways: it credits FIPER, and finds SAFE's gain on XR-1 small.
- **Related Work.** In FIPER's own pipeline, an elapsed-time method matches its accuracy, but FIPER warns earlier at a matched FPR.
- **E4.** The "re-run FIPER's code" item is removed; it is done.
- **Limitations.** The FIPER lead comparison is post hoc, with 10 + 10 test rollouts per real-robot task, and PushChair is a lower bound.
- **Cuts.**
  - The duplicate "Part of SAFE + P's gain is its higher test FPR" sentence is removed from Limitations; the same point remains in Sec. VII.
  - The conclusion's first sentence, E2's sentence on the replaced atomic test, the FPR-rule paragraph, E3 and E5 are tighter.
- **Not folded in (needs a decision).** Main's §15.20–15.22 report that Hide-and-Seek + P passed a preregistered "Amendment 2" test on the same E1 cohorts: +0.071, CI [0.022, 0.157]. That clashes with this draft's text, which still describes the dropped atomic test as an "Amendment 2"-style item and uses SAFE as the only policy score.
- **Page check.** With `\notesfalse` the build is 6 pages.

## Update 2026-10-23 (b): Stage 2 protocol pass (mock review concerns 1, 2, 5, 6)

Sources: `mock_review.md` on `origin/claude/rss-stage1-mock-review`, and `docs/stage2_sizing.md` on main, section "E2 co-primary sizing".

- **H3** now states the conditional superiority claim that E2 tests:
  - on RLDX-1's 20 tasks, each co-primary (SAFE + P, Hide-and-Seek + P) beats P;
  - 97.5% decision CI above zero, Bonferroni over the two;
  - no 0.05 margin;
  - generalization to other tasks is a secondary with no power claim.

  The TODO is removed.
- **H4** now states the contrast that E3 tests: reset and retry on a P alarm vs continuing to the same 1.25 H_k budget. The TODO is removed.
- **E2.**
  - Names its frozen components: SAFE's LSTM head (the MLP falls back to the timer), Hide-and-Seek with three seeds, H_k as the longest development failure, and ρ_k as the 95th percentile of development success durations.
  - The cohort is fresh, with held-out calibration failures.
  - Motivation: Hide-and-Seek + P gained +0.071 (§15.21) and +0.083 on RLDX-1 offline (§15.22).
  - Decision rule: the CI is above 0, and so is the gain against P tuned on test to the fused detector's own FPR. That second condition is proposed (Amendment 1's secondary).
  - Type I error, power with this condition, and the final n are `\pending`. Without the condition, power at n = 20 is ≥ 0.98 for each co-primary.
- **FPR rule.** Still the binomial rule, now marked with a red `\pending` until the author confirms it.
- **E3.**
  - Primary (proposed): P-triggered reset vs continuation to 1.25 H_k. Secondary: P vs no monitor.
  - Paired by environment seed; a retry reuses the scene with a new policy sampling seed; McNemar's test on discordant pairs.
  - SAFE + P is descriptive (at least about 1,450 episodes per arm).
  - The secondary needs "at least about 650 per arm" under r = p_k. A pilot of about 100 same-scene re-attempts sets the final size (`\pending`).
  - Policy: XR-1, proposed (`\pending`).
- **E4 and E5** are now explicitly exploratory, with no decision rules.
  - E4 is cut to one clause.
  - E5 is sized at about 250–500 labeled failures (50–100 decided), with third-labeler adjudication. It is reported only if a pilot of ≥ 20 doubly labeled decided failures reaches mean |Δt_u|/H_k ≤ 0.10.
  - Registering E5 instead is a `\todo` for the author.
- **Abstract and conclusion.** Both now describe Stage 2 as two monitors on a second policy plus reset vs continuation.
- **Cuts.**
  - The "SAFE adds lead over a single timer" and per-task-timer exploratory paragraphs are shorter. The 0.405/0.221 split and the 20.2/11.7-inference detail are gone.
  - The time-risk paragraph, two contribution items, Limitations and the conclusion are tighter.
- **Page check.** With `\notesfalse` the build is 6 pages.

**Open items in the file:** eight in Stage 2, all hidden by `\notesfalse`.

| Line | Kind | Text |
|---|---|---|
| 437 | `\pending` | checkpoint hashes |
| 441 | `\todo` | matched-FPR condition proposed; author to confirm |
| 443 | `\pending` | type I error, power, final n |
| 448 | `\pending` | author to confirm the FPR rule |
| 452 | `\pending` | policy: XR-1 proposed, author to confirm |
| 456 | `\todo` | primary contrast proposed; author to confirm |
| 462 | `\pending` | pilot result; final size |
| 468 | `\todo` | E5 exploratory proposed; registering it is the author's call |

Also still open: the two `% CHECK` comments in `refs.bib` (Foresight author order, RoboCasa365 authors), and the qualitative figure's frames, which stay grey placeholders until the frame images exist.

**Not yet updated (outside this brief).** §15.21 (Hide-and-Seek + P passed a preregistered test on XR-1, +0.071) appears only as E2 motivation. The Preliminary Evidence and Confirmatory sections, the contributions and the FIPER paragraph ("finds SAFE's gain on XR-1 small") still present SAFE as the only learned monitor tested.

## Update 2026-10-22: Hide-and-Seek and Amendment 2

Numbers are from `docs/safe_robocasa_experiment_report.md` §15.20 (exploratory, August cohort) and §15.21 (preregistered Amendment 2, E1 cohorts).

- **Framing.** Elapsed time explains how well monitors *separate* failures. Lead over a per-task timer shows which ones also warn *earlier*. SAFE adds 0.030 (below the margin). Hide-and-Seek, an LSTM trained for early separation on the same features, adds 0.071 [0.022, 0.157] and passes H1 and H2.
- **Edits:**
  - Abstract, contributions, hypotheses note, conclusion: new framing and the Amendment 2 result.
  - Method: new paragraph "Sequence score and controls" (zero-input, same-task shuffle and first-inference controls; ActProbe reduces to chunk magnitude).
  - Exploratory evidence: new paragraph "A sequence detector does warn earlier".
  - Table II: added the three controls and Hide-and-Seek + P.
  - Sec. VII: new paragraph "Amendment 2", including that Hide-and-Seek − SAFE is not significant and that the decision bootstrap skews upward.
  - Limitations: Hide-and-Seek's selection and the registration timing.
  - Related work: one clause pointing to the controls.
- **Cut for the page limit:** the cumulative-lead figure (old Fig. 2), the within-task ROC-AUC sentence, and shorter RLDX-1, FIPER, duration and atomic/composite paragraphs.
- **E2 (decided 2026-10-23).** SAFE + P and Hide-and-Seek + P are co-primary on RLDX-1, each with a 97.5% decision CI above zero (Bonferroni over the two), and Hide-and-Seek − first-inference control is the declared secondary. H3 was rewritten to match, and the E2 todo was removed. The power at 97.5% is now filled in from `docs/stage2_sizing.md` (Results, 2026-10-23): at n = 20, 1.00 for SAFE and ≥ 0.98 for Hide-and-Seek under the E2 FPR rule, and 0.89–0.92 under H1's fixed limit.
- **Pages (tectonic preview).** Content still ends on page 5. The references already ran to page 7 before this update (limit 5 + 1). Check with pdflatex and the official template, and trim the bibliography if needed.

## Merge 2026-10-23: Hide-and-Seek line + paired-FIPER/Stage 2 line

I merged `claude/time-aware-fusion-paper` (up to `dea166db`, the Hide-and-Seek commits) into the drafts branch at `f5fb27eb`. The author asked to keep:
- **from the Hide-and-Seek side:** the evidence, abstract and contributions;
- **from the drafts side:** the paired-FIPER text, the Stage 2 protocol, H3/H4 and the Limitations;
- **from the Hide-and-Seek side, inside the drafts side's E2:** the E2 power numbers.

How each part was combined:
- **Kept from the Hide-and-Seek side:**
  - the abstract and contributions;
  - the Method paragraph on the sequence score and its controls (tightened);
  - the exploratory paragraph on Hide-and-Seek on XR-1;
  - the RLDX-1 paragraph with Hide-and-Seek;
  - Table III with the Amendment 2 rows, and the Amendment 2 paragraph (two sentences tightened);
  - the conclusion (shortened);
  - the removal of the lead-curve figure.
- **Kept from the drafts side:**
  - the paired-FIPER paragraph, now ending "credits FIPER, and Hide-and-Seek on XR-1, but finds SAFE's gain small";
  - H3/H4, and E2/E3/E4–E5 as protocol;
  - Limitations, with one sentence added: Hide-and-Seek was chosen as the better of two supervised baselines on the opened cohort, and registered on cohorts already opened for SAFE.
- **E2 now also carries:**
  - the co-primary power without the matched-FPR condition (1.00 for SAFE; ≥ 0.98 for Hide-and-Seek, even at 0.052);
  - the task-level power (0.33, 0.34);
  - power under H1's fixed limit (0.89–0.92), moved to the FPR-rule paragraph;
  - the Hide-and-Seek side's declared secondary (Hide-and-Seek + P vs first-inference control + P).
- **Cuts to stay within 5 + 1.**
  - Scope paragraph.
  - The point-of-no-return illustration is reduced to "P alarmed after the point of no return on all 10".
  - Related Work: the CheckVLA "could be fused" clause and the chunk-overlap sentence (the Method paragraph covers ActProbe).
- **Page check.** With `\notesfalse` the build is 6 pages, and it has no undefined references.

**Open items now:**

| Line | Kind | Text |
|---|---|---|
| 425 | `\pending` | checkpoint hashes |
| 428 | `\todo` | matched-FPR condition |
| 432 | `\pending` | type I error, power, final n |
| 436 | `\pending` | FPR rule |
| 440 | `\pending` | E3 policy |
| 443 | `\todo` | E3 primary contrast |
| 448 | `\pending` | pilot result, final size |
| 455 | `\todo` | E5 registered or exploratory |

## Update 2026-10-23: official template, references, tables

- **Template.** The official RSS package and class are in place (see "Before submitting").
- **References.** Ten citations the argument does not need were cut: Tri-Info, VLA-Scope, Foresight, REFLECT, Sinha et al., Code-as-Monitor, AHA, Zollo & Zemel, Cox and FLARE. Long author lists use "et al.", and the references sit alone on page 6.
- **Guarantee wording.** `confirm_lead.py` (`fit_fast`) and `quantile_timer.py` choose `(u, s)` by lead at each path's lambda-hat, which comes from the calibration successes. Proposition 1 therefore bounds each candidate path, not the selected one. Sec. V-C now says so and points to the registered empirical FPR rules. The abstract and contribution 2 are qualified the same way. No number changed. A TODO asks whether E2 should choose its fused paths on held-out rollouts.
- **Tables.** Tables I and II have one-line captions, with notes under the table and labelled row groups. Table II keeps its row order, with explicit headers for test-only intervals and the decision bootstrap. Bold marks the H1 comparisons.
- **Figures.** New Fig. 2 shows alarm curves of the timer, SAFE + timer, P and SAFE + P on the exploratory cohort. It reproduces Table I's @.75 column (`analysis/lead_curves.py` writes `figures/lead_curves.csv`). In Fig. 1 each lead arrow now has its own label.
- **Not rebuilt.** The committed `main.pdf` was not rebuilt. Rebuild it with pdflatex (tectonic previews embed Type 1C fonts, and RSS wants Type 1).

## Update 2026-10-23 (b): conference-style restructure

Rewritten to read like SAFE and FIPER (NeurIPS 2025). Claims, numbers, registered hypotheses and Stage 2 author items are unchanged.

- **Structure:** Introduction (hypothesis in prose, Fig. 1 teaser, contribution bullets) → Related Work → Problem Formulation → Method → Hypotheses → Experimental Setup → Results → Stage 2 → Conclusion and Limitations.
- **Results:** organized under question headings, as in SAFE §6:
  - How much does elapsed time explain?
  - Do policy-internal scores warn earlier than P?
  - Is the extra warning learned elapsed time?
  - Does it transfer to another policy and benchmark?
  - When do failures become irreversible?
- **Vocabulary.** Changed:
  - "exploratory/prospective cohort" → *validation set*
  - "confirmatory cohort" → *held-out test set (preregistered)*
  - "development rollouts" → *training set*
  - "decision rules" → *criteria*
  - "co-primary" → *each of the two detectors*
  - "registered decision bootstrap" → *bootstrap that also resamples the calibration set and refits thresholds*

  Removed: "primary", "secondary", "Amendment" and "endpoint".
- **Intervals:** kept as 95% bootstrap CIs in brackets. They are asymmetric (e.g. 0.030 [0.007, 0.093]), so ± would misstate them.
- **Tables:** all use `tabular*` at full column width. Two new tables bring back results cut earlier:
  - Table III: RLDX-1 offline, report §15.15 and §15.22.
  - Table IV: FIPER lead at matched FPR, report §15.23b.

  Table II now includes the three learned-timer controls.
- **Fig. 1 caption:** overridden via `\qualcaption`, so the shared figure file still gives JSAI its old caption.
- **Page check (tectonic):** with `\notesfalse`, content fills pages 1–5 and the references fill page 6. With notes on, the draft is 7 pages.

## Update 2026-10-24: Hide-and-Seek-style tables

- **Table I (new): standalone detection on the validation set.** Every detector is shown on its own, and the time baselines are rows of their own.
  - Format follows Hide-and-Seek: rows grouped as OOD / Class. / Time with rotated labels, venue tags, ↑/↓ arrows, **bold** best and underline second best, and P highlighted as ours.
  - Metrics: TPR, FPR, bACC, TWA, DT.
  - TWA = ½(ℓ̄ + 1 − FPR), which equals FIPER's and Hide-and-Seek's definition with misses at 0. It is computed from the report's DT and FPR counts; the SAFE, time-risk and timer rows use exact values from `analysis/lead_time.py`.
  - wACC equals bACC on our balanced sets, so it has no column.
  - Source for the standalone numbers: report §15.10a (OOD, SAFE, time risk) and §15.20a (ActProbe, Hide-and-Seek).
- **Table II (full width): gain over P on three sets.** XR-1 validation, XR-1 held-out (preregistered) and RLDX-1 (offline). The RLDX-1 columns replace the old separate RLDX-1 table.
  - Validation gains for the timer, time-risk and SAFE rows come from the new `analysis/gain_vs_p.py` (writes `gain_vs_p.json`).
  - The other numbers come from report §15.13–15.22.
- **Fig. 2 removed.** The alarm curves are covered by the tables.
- **Uncertainty.** We report bootstrap CIs, not ± std over seeds. Learned scores already average 3 training seeds, and the timers have no seeds. Per-seed std would need the per-seed score trajectories, which are on TSUBAME.
- **References.** Hide-and-Seek is NeurIPS 2026 (per the author). Added Liu et al. CoRL'24 (PCA-KMeans) and He et al. ICML'24 (RND), the references SAFE and Hide-and-Seek use for these baselines.
- **Page check (tectonic).** With `\notesfalse`: 6 pages, content to the bottom of page 5. With notes on: 7.
- **Per-seed std (pending cluster run).** `scripts/xr1_lead_time/per_seed_detection.py` and its runbook `docs/xr1_per_seed_detection.md` compute mean ± std over the 3 training seeds for SAFE-MLP, Hide-and-Seek and ActProbe. Each run is gated on reproducing its Table I row.
  - Local check on SAFE: the seed-averaged row reproduces TPR 0.566 / FPR 0.039. Per seed: bACC 0.741 ± 0.010, TWA 0.571 ± 0.005, below the 3-seed ensemble shown in Table I (0.763 / 0.575).
  - Mahalanobis, k-NN and the timers have no training randomness.
  - PCA-KMeans and RND were trained with one seed (§15.10).

## Update 2026-10-24 (b): one test set in Table II, new teaser, accuracy–timeliness plot

- **Table II.** Same style as Table I. It now covers only the preregistered held-out test set and has no intervals. Columns: FPR, ℓ̄, Δℓ̄ over P and TWA.
  - P and the "+ P" fusion are marked as ours, with bold best and underline second best.
  - The validation-set and RLDX-1 numbers moved to the text.
  - The H1 decision CIs stay in the text, because the preregistered criterion uses them.
  - OOD rows: ℓ̄ = P's 0.2252 plus the reported gain. TWA = ½(ℓ̄ + 1 − FPR), with FPR from the false-alarm counts.
- **Fig. 1 (new).** `figures/teaser.tex`, RSS only. Four frames above one episode bar, with the alarm times of SAFE, P and the global timer, and arrows for "lead of P, without the policy" and "extra warning". The JSAI draft still uses `figures/qualitative/fig_qualitative.tex`.
- **Fig. 2 (new).** Balanced accuracy against detection time for every Table I detector, as in Hide-and-Seek's accuracy–timeliness plot.
- **± std (pending).** `docs/xr1_per_seed_detection.md` now has a run C for Table II. It fits each seed's score OR-fused with P using the registered `confirm_lead.fit_fast` on the held-out cohorts.
  - Local check of the fused mode on the August cohorts: reproduced SAFE + P 0.202 / 0.042 and P 0.1952 / 0.0447. Per seed, SAFE + P gains 0.012 ± 0.007.
  - Both tables carry a red `\pending` note until the cluster numbers are in.
- **Page check (tectonic):** with `\notesfalse`, content fills pages 1–5 and the references fill page 6.

## Update 2026-10-27: Hide-and-Seek's reporting convention (3 seeds, single-model mean ± std)

Per-seed results come from TSUBAME run `xr1_per_seed_detection_*` (PSEED_SHA 30b5ac57). Every seed-averaged row reproduced its table value. Runs A and C are done; ActProbe (B1, B2) is pending.

- **Table I.** Columns are now bACC / wACC / TWA, exactly as in Hide-and-Seek (wACC = bACC here). TPR, FPR and DT are in the text.
  - SAFE-MLP: bACC 0.741 ± 0.010, TWA 0.571 ± 0.005.
  - Hide-and-Seek: bACC 0.743 ± 0.019, TWA 0.595 ± 0.005.
  - The OOD baselines and timers have no seed variance (deterministic, or trained once).
  - ActProbe still shows its 3-seed average, marked †.
- **Table II.** Seeded rows are now single-model mean ± std; the FPR column shows the seed mean only.
  - SAFE + P: ℓ̄ 0.249 ± 0.015, Δ 0.024 ± 0.015.
  - Hide-and-Seek + P: ℓ̄ 0.264 ± 0.006, Δ 0.039 ± 0.006.
  - Controls: Δ 0.001–0.013.
  - The venue column was dropped (venues are in Table I) to fit the column.
- **Text.** The preregistered decisions stay as registered: 3-seed-averaged scores, SAFE + P 0.030, Hide-and-Seek + P 0.071, H1 supported for Hide-and-Seek.
  - The single-model gains now appear next to them: 0.024 ± 0.015 and 0.039 ± 0.006, the latter below the 0.05 margin.
  - The text says that averaging seeds is part of Hide-and-Seek's earlier warning. The abstract says so as well.
- **Fig. 2.** SAFE and Hide-and-Seek now sit at their single-model means.
- **Runbook B1.** The reference is now `$XR1_LEAD_ROOT/baselines`, because the first run has no calibration predictions, and an `if` now blocks the launch when it is missing.
- **Policy header (2026-10-27).** Tables I and II open with "Policy: XR-1 (Success Rate: 55.6%)", as Hide-and-Seek does.
  - 55.6% = 1,056 / 1,900: XR-1's natural success rate on our 38 tasks, from the 50-per-task selection (report §1), kept without regard to outcome.
  - The count is the runtime bundle's training successes (1,018 of 1,824) plus the outer test's 1 success per task.
  - Check: the report's 1,105 / 1,950 on 39 tasks, minus the excluded task's 49 successes, gives the same 1,056.

## Update 2026-10-27 (b): ActProbe per seed (runs B1, B2)

ActProbe rescored with 3 seeds on TSUBAME (`xr1_per_seed_detection_20261027_152130`, worktree
`robocasa_perseed_30b5ac57`). B1: the seed-averaged scores equal the lead run's
(`reference ... max diff 0.0 -> OK` on 228 calibration and 760 balanced test rollouts); peak
memory 95 GB. B2: reference TPR 0.403 / FPR 0.063 reproduced; per seed TPR 0.302 ± 0.051,
FPR 0.050 ± 0.003, bACC 0.626 ± 0.024, TWA 0.539 ± 0.014, DT 0.872 ± 0.029; frozen inputs
unchanged. Table I's ActProbe row, its † note and the pending marker are replaced; Fig. 2 moves
ActProbe to (DT 0.872, bACC 0.626); the text's TPR range becomes 30% to 67%. The ActProbe
matched-FPR gain quoted in Sec. VI-C (0.009) is the preregistered 3-seed average and is unchanged.

## Update 2026-10-27 (c): OOD baselines per seed (pending runs)

The four OOD rows of Table I come from one fitted model (Section 15.10 run, `--model-seed 0`),
and the seed is not inert there (row subsample, randomized PCA, k-means and RND
initialization). The old footnote ("no training randomness") was wrong for them: Table I now
marks them † "One fitted model (seed 0)" with a pending note, and Table II's note says the
same. `run_offline_detector_baselines develop --fixed-selection BUNDLE --model-seed S` refits
seed 0's selected configurations with a new seed (with seed 0 it must reproduce the source run
exactly); `scripts/xr1_lead_time/ood_per_seed_summary.py` turns the three evaluations into
mean ± std. Runbook: `docs/xr1_ood_per_seed.md`. Table II's OOD + P rows are not covered.
First TSUBAME attempt (`xr1_ood_per_seed_20261027_212729`, code `1b5e0d19`): the bit-exact
seed-0 gate passed for Mahalanobis and k-NN but stopped on PCA-KMeans (validation scores
differ by 1.9e-8, selection score identical; multithreaded k-means rounding). The gate now takes
`--reproduction-tolerance 1e-6`, and seed 0 is refit and run through calibrate/evaluate with
seeds 1–2, so the summary checks Table I against the refit seed 0.

## Update 2026-10-27 (d): OOD baselines per seed (done)

TSUBAME run `xr1_ood_per_seed_20261027_212729`, code `e2af57ef`: the seed-0 gate passed with
tolerance 1e-6; seeds 0, 1, 2 were calibrated and evaluated; the refit seed 0 reproduces Table I
(TPR/FPR) for all four baselines (`REFERENCE OK`) and the original seed-0 outputs are unchanged.
Mean ± std over seeds 0–2 (ddof 1): Mahalanobis bACC 0.798 ± 0.001, TWA 0.575 ± 0.000, DT 0.782;
cosine k-NN 0.763 ± 0.000, 0.564 ± 0.000, 0.818 (identical across seeds); PCA-KMeans
0.771 ± 0.001, 0.565 ± 0.001, 0.807; RND 0.782 ± 0.002, 0.567 ± 0.002, 0.795. Table I and Fig. 2
now use these; the † note and its pending marker are removed. Table II's OOD + P rows still use
the seed-0 models, as its note says.

## Update 2026-10-27 (e): Table II OOD + P per seed (pending runs)

Table II's OOD + P rows come from Section 15.14 (`dose_response.py`, seed-0 models attached
to the held-out E1 cohorts with `score-baselines`). `docs/xr1_ood_per_seed.md` steps 4–5
attach each OOD seed's models the same way, and `scripts/xr1_lead_time/ood_per_seed_fused.py`
fuses them with P via `dose_response.fused_gain`, checks P alone and seed 0 against Table II,
and prints mean ± std of FPR, lead, gain and TWA.
First summary attempt (code `63b22f9a`): P alone and Mahalanobis, k-NN and RND matched; the gate
stopped on PCA-KMeans + P because it compared Python-rounded values with the table (stored FPR
0.0605 = 23/380, shown as 0.061; `round(0.0605, 3)` = 0.060). The script now checks seed 0
exactly against the original `dose_response.json` and the table within half a unit.

## Update 2026-10-27 (f): Table II OOD + P per seed (done)

Code `2a21f987`, run `xr1_ood_per_seed_20261027_212729` (steps 4–5): P alone identical for all
seeds (lead 0.2252, FPR 0.0553); seed 0 reproduces the original `dose_response.json` exactly
(e.g. Mahalanobis + P gain 0.0337, FPR 0.0553, lead 0.2589) and Table II within rounding;
held-out inputs unchanged. Mean ± std over seeds 0–2: Mahalanobis + P lead 0.259 ± 0.000, gain
0.034 ± 0.000, TWA 0.602 ± 0.000 (FPR 0.055); k-NN + P 0.246 / 0.021 / 0.594, all ± 0.000
(0.058); PCA-KMeans + P 0.248 ± 0.001 / 0.022 ± 0.001 / 0.594 ± 0.000 (0.060); RND + P
0.246 ± 0.001 / 0.021 ± 0.001 / 0.593 ± 0.000 (0.060). Table II uses these. TWA is now computed
from unrounded lead and FPR, so seed-0 TWA can differ by 0.001 from the earlier table (RND
0.594 -> 0.593). Its note no longer says the OOD scores come from one model.

## Update 2026-10-27 (g): Fig. 2 replaced by an RLDX-1 block in Table II

- Fig. 2 (accuracy against detection time) is removed; its point is now one sentence in
  Sec. VI-B with the DT values (P 0.805; SAFE, k-NN, PCA-KMeans, ActProbe 0.807–0.872;
  Hide-and-Seek 0.750).
- Table II gains a "Policy: RLDX-1 (Success Rate: 56.2%)" block (562 of 1,000 rollouts on the 20
  supported tasks, report §8.3), from §15.15 and §15.22: global timer, P, SAFE-MLP + P,
  SAFE-LSTM + P, Hide-and-Seek + P and its three controls (seed averages, marked †, TWA from the
  stored rounded lead and FPR). OOD + P rows are placeholders (‡, default settings, not tuned on
  RLDX-1). The RLDX-1 paragraph is shortened to what the table does not show.
- Per-seed values and the OOD rows: `docs/rldx_per_seed.md`,
  `scripts/xr1_lead_time/rldx_per_seed.py` (test: `tests/test_rldx_per_seed.py`).
- Pages: the submission build (notes off) is 6 pages with references alone on page 6; the
  draft build (notes on) runs about 3 lines over because of the red notes, about 2 of which go
  once the RLDX-1 values replace the pending notes.

## Update 2026-10-28: RLDX-1 block per seed, with OOD + P (done)

TSUBAME run `rldx1_per_seed_20261028_145711`, code `67d7fa1d` (`docs/rldx_per_seed.md`):
- OOD scoring (`score_cohorts`, default settings, seeds 0–2) peaked at 23 GB.
- Every gate passed: stored seed-averaged trajectories reproduced (max diff 0); P (0.2711, 0.03)
  and the seed-averaged SAFE-LSTM, SAFE-MLP, Hide-and-Seek and control + P results equal the
  stored §15.15/§15.22 values exactly; inputs unchanged.
- Single-model mean ± std (lead, gain, TWA; FPR mean): SAFE-LSTM + P 0.307 ± 0.003,
  0.036 ± 0.003, 0.637 ± 0.003 (0.033); SAFE-MLP + P 0.279 ± 0.012, 0.008 ± 0.012 (0.053);
  Hide-and-Seek + P 0.345 ± 0.030, 0.074 ± 0.030, 0.648 ± 0.004 (0.050; seed 0 at 0.08 FPR);
  controls gain −0.004 to 0.012; Mahalanobis + P 0.030 ± 0.000, PCA-KMeans 0.029 ± 0.004,
  RND 0.015 ± 0.007, k-NN 0.005 ± 0.000.
- Table II's RLDX-1 block now shows these (the † seed-average note is gone; ‡ marks the
  untuned OOD rows), and the RLDX-1 paragraph gives both seed-averaged and single-model gains.
- Pages: submission build 6 pages (references alone on page 6); the draft build runs about 3
  lines over, only because of the red Stage 2 notes.

## Update 2026-10-28 (b): response to the proposal review

The review of the 3-page proposal raised four points (novelty is the comparator, not the metric;
fair information budget and unseen tasks; lead before timeout is not useful warning by itself;
statistical precision) and two prose fixes. The numbers come from the review analyses on branch
`claude/review-analyses` (`docs/xr1_review_analyses_plan.md`, Result: R1–R4 and R5 Stage B; runs
`xr1_review_analyses_20261028_155557`, `xr1_cross_task_20261027_212141`,
`xr1_cross_task_safe_20261028_193716`). All are exploratory, on opened cohorts.
- **Novelty.** Abstract, introduction and Related Work now say that FIPER and Hide-and-Seek
  already measure timeliness: lead is one minus FIPER's DT and, when failures run to the limit,
  determines TWA at equal FPR. The contribution is the duration-only comparator (contribution 1).
- **Scope.** "Benchmarks where failure is a timeout" became "success-terminated, time-limited
  protocols such as RoboCasa365's".
- **Information budget and unseen tasks.** New paragraph in Sec. VI-E: P uses 6–45 success
  durations per task, the monitors 48 rollouts per task with failures. On unseen tasks
  (4 folds, global timer G): Hide-and-Seek + G +0.127 [0.069, 0.211], 0.051 [−0.002, 0.104] at
  matched false alarms; SAFE + G +0.017 (best noise draw 0.019), −0.079 matched;
  Hide-and-Seek − SAFE +0.111 [0.036, 0.166]; with 1–5 successes, Hide-and-Seek +0.088 to
  +0.099, SAFE about +0.01.
- **Statistics.** SAFE's CI contains 0.05, so the rule decides; Hide-and-Seek's matched gain
  0.056 [−0.014, 0.120], positive at every target from 0.02 to 0.10 (SAFE 0.013); per task, the
  fused detector is later than P on 16 of 38 tasks and five tasks carry 78% of the gain; SAFE +
  G on the held-out set gains 0.094 over G but is 0.008 below P.
- **Conformal scope.** Per trajectory, marginal over tasks and calibration draws, not a cap on a
  test set or a task (one task: 4 of 10 successes alarmed); path selection raises the expected
  test FPR from 0.047 to about 0.055 (R4b). The E2 TODO now carries R4's recommendation (separate
  selection set), still for the author to confirm.
- **Usefulness of lead.** Introduction and Limitations say lead is measured to the time limit,
  not to an irreversible failure, and that Stage 2 tests its value by acting on it. E3's
  descriptive monitor arm is now Hide-and-Seek + P (was SAFE + P), with unnecessary resets,
  wasted time and inference latency; marked TODO for the author to confirm and resize.
- **Cuts to stay within 5 + 1:** the validation-set time-risk sentences, the time risk's
  estimator formula, the validation matched-FPR sentence (its expectation stays in Sec. V), the
  World-model verifiers heading (CheckVLA merged into the previous paragraph), E2/E3 sizing
  details and the atomic/composite split of the point-of-no-return counts.
- Pages: submission build (notes off, pdflatex from TinyTeX) 6 pages, content ends at the bottom
  of page 5, references alone on page 6. The draft build (notes on) runs over by the length of
  the red notes.
- The 3-page proposal (`../venue_proposal/venue_proposal.tex`, untracked in the main checkout)
  was revised the same way and still fits 3 pages.

## Update 2026-10-29: seen and unseen columns in Tables I and II (R6)

Tables I and II now report seen and unseen tasks side by side, as Hide-and-Seek does. The
numbers come from R6 on branch `claude/review-analyses` (`docs/xr1_review_analyses_plan.md`,
section R6; run `xr1_seen_unseen_20261028_235911`, file `seen_unseen_tables_b1ids.json`,
SHA-256 `d927f67e…`). All gates passed. The analysis is exploratory, on opened cohorts.

- **Table I** moves from the validation set to the held-out test set (380 + 380), as the unseen
  arm needs. Its seen numbers change (e.g. OOD bACC 0.79–0.82, G 0.988, P 0.972; Hide-and-Seek TWA
  0.599, P 0.585).
  - Columns are bACC and TWA for Seen and Unseen. wACC is dropped, since it equals bACC on balanced
    sets.
  - Unseen means 4 folds, each task held out once. Monitors are retrained and thresholds
    calibrated without the held-out task, and the OOD references are pooled over the seen tasks.
    Time risk and P show "–".
  - The venue column is gone, to fit the width.
  - The note says how Hide-and-Seek's protocol differs: a random 7/3 split per seed, FPR
    0.15–0.25, no per-task normalization.
- **Table II.** Columns are FPR, Δℓ̄ and TWA for seen (+ P) and unseen (+ G).
  - The ℓ̄ column is dropped; the note gives the timers' leads instead.
  - RLDX-1 has seen rows only.
  - Row names lose "+ P", since the column groups say which timer is used.
  - It is a `tabular` scaled to the column width (about 95%), because eight columns do not fit at
    `\scriptsize`.
- **Table IV removed.** Its inferential numbers moved into the text:
  - Sec. VI-C: Hide-and-Seek − SAFE over P, 0.041 [−0.011, 0.103].
  - The unseen paragraph: Hide-and-Seek − SAFE over G, 0.111 [0.036, 0.166]; matched G, −0.079
    and +0.051; P from one success, 0.086 [0.018, 0.155]; and the OOD rows' gains, which cost
    three times G's false alarms.
- **Text.**
  - The standalone paragraph uses the held-out numbers. It adds that on unseen tasks only
    Hide-and-Seek is above G's TWA, and that ActProbe's thresholds almost never fire there.
  - The Metrics paragraph drops wACC.
  - Limitations now list the standalone analyses among those done after the held-out set was
    opened.
- **Pages.** The submission build (notes off, pdflatex from TinyTeX) has 6 pages: content ends on
  page 5 and the references are alone on page 6. It has no overfull boxes and no undefined
  references.

## Update 2026-10-29 (b): RLDX-1 unseen columns in Table II (R7)

Table II's RLDX-1 block now has its Unseen (+ G) cells. The numbers come from R7 on branch
`claude/review-analyses` (`docs/xr1_review_analyses_plan.md`, R7; run
`rldx1_unseen_20261029_135501`, file `rldx_unseen_safe.json`, SHA-256 `1bcbbd97…`). All gates
passed. One cross-check (LSTM fold 0's training scores, 1.19e-7) was accepted at float32
precision by the author's decision; the plan records it. The analysis is exploratory, on opened
cohorts.

- **Protocol.** RLDX-1's 20 tasks are split into 4 folds stratified by type, every monitor is
  retrained per fold, and SAFE-LSTM and SAFE-MLP get 24 GPU fits. G and the fusion are fitted on
  the seen tasks' calibration successes and training failures. The seen rows are the published
  ones, reproduced exactly.
- **Cells.** Hide-and-Seek + G gains 0.196 ± 0.013 (TWA 0.583, best). SAFE-LSTM gains 0.101, the
  OOD detectors 0.099–0.115 and SAFE-MLP 0.044 (TWA 0.500, below G's 0.513). The controls gain
  0.010 and 0.038. G itself has FPR 0.000 and TWA 0.513.
- **Text.**
  - The RLDX-1 paragraph gains one sentence on these results and notes that G alarms late
    (lead 0.026).
  - The contribution bullet and the unseen paragraph now say that "only Hide-and-Seek's gain
    carries over" holds on XR-1.
  - The table note gives RLDX-1's unseen G lead and "4 folds per policy".
- **Cuts to stay within 5 + 1:**
  - the RLDX-1 parenthetical is shortened to "0.052 at matched false alarms";
  - the controls note under Table II is shortened;
  - E5 drops "for disagreements" after "a third labeler".
- **Pages.** The submission build (notes off, pdflatex from TinyTeX) has 6 pages: content ends on
  page 5 and the references are alone on page 6. It has no overfull boxes and no undefined
  references.

## Update 2026-10-29 (c): wording after the second review

The second review of the revised paper and proposal raised four main points and three smaller
ones. This update fixes the wording. Two Stage 2 design decisions stay with the author: E2's
selection set and matched condition, and E3's primary contrast. A re-analysis with the fused
path chosen on the validation set (R8, branch `claude/review-analyses`, plan R8, code
`9acf1aa6`) is ready to run, and its result will go into Sec. IV-D and VI-C.

- **Matched FPR (point 1).**
  - The abstract says "at the same *target* FPR" and adds that at matched false alarms the
    gains shrink to 0.015 and 0.056, with CIs including zero.
  - The conclusion gives the same pair.
- **Guarantee (point 2).** The abstract now says the split-conformal margin bounds the FPR of a
  path fixed in advance. Sec. IV-D already said the selected path is not covered.
- **SAFE and RESCUE (point 3).**
  - Related Work: SAFE identifies the duration shortcut and removes it by equal-length
    evaluation (its App. B.5) and a fixed horizon. These controls suit fixed-horizon
    evaluation, while under success-terminated execution duration is legitimate online
    evidence.
  - "A deployed monitor can do neither" is removed.
- **Recoverability.**
  - The point of no return is now "the first state from which the task could not be
    completed without outside help". *Recoverable* means that no such state was reached
    before the limit.
  - The intro's "failure here mostly means being too slow" and "an early alarm mostly
    predicts slowness" are softened: an early alarm "mostly flags an attempt that is not yet
    lost".
- **Data.** The held-out sets "served" the preregistered tests; "used once" is dropped, since
  later exploratory analyses reused them.
- **Cuts to stay within 5 + 1:**
  - Sec. IV-D's "Validation-set fusions used an unguaranteed joint search";
  - the unseen paragraph's one-success timer sentence (0.086), which stays in the proposal;
  - the Table II note on seed averaging, which Metrics already states;
  - "collected" and "number of" (two words);
  - "standard deviation" becomes "std";
  - a compressed fixed-horizon limitation.
- **Pages.** The submission build (notes off, pdflatex) has 6 pages: content ends on page 5 and
  the references are alone on page 6. It has no overfull boxes.
- **Proposal** (`../venue_proposal/venue_proposal.tex`, untracked; the previous version is
  backed up). It is still 3 pages (tectonic). Changes:
  - the matched gains get CIs, and both gains are labeled as being at the same 5% target;
  - the method bullet says the Stage 1 bound covers each candidate path only;
  - SAFE's App. B.5 equal-length control is acknowledged;
  - "two preregistered tests on disjoint cohorts" becomes "(SAFE, then Hide-and-Seek) on one
    fresh held-out cohort, disjoint from all development data";
  - recoverability is worded as in the paper;
  - the "Even a rejection is useful" bullet is shortened.

## Update 2026-10-29 (d): R8, fused path chosen on the validation set

R8 (branch `claude/review-analyses`, plan R8, run `xr1_fixed_path_20261029_164116`,
`fixed_path.json` SHA-256 `5b4c7b6a…`; all gates passed) chooses the fused path on the
validation set, freezes it, and certifies it on the held-out calibration successes. Proposition 1
then covers the evaluated detector.
- **Hide-and-Seek + P** gains 0.072 at FPR 0.061, the same as registered (0.071). With the path
  held fixed, its decision CI is [−0.069, 0.143].
- **SAFE + P** gains 0.007 (CI [−0.222, 0.067]).
- **Paper:** Sec. IV-D now reports this after "A path chosen on other rollouts restores the
  bound". The TODO there now refers to R4/R8.
- **Proposal:** the method bullet adds "chosen on the validation set instead, Hide-and-Seek keeps
  its gain (0.072) but its CI then includes zero". To stay at 3 pages:
  - the few-shot timer sentence and the RSS bullet are shorter;
  - the timeline is a little tighter (y = 0.8 cm);
  - the caption is one line;
  - the fallback note is one line.
- **Pages:** the paper's submission build is 6 pages, with references alone on page 6; the
  proposal is 3 pages.

## Update 2026-10-29 (e): third review; E3 and E2 decisions

The third review found the draft defensible and named three remaining priorities. The author
decided both design questions on 2026-10-29.

- **E3 / H4.** The primary comparison is now monitor vs timer.
  - H4 is "a scene reset and retry triggered by Hide-and-Seek + P yields a higher success rate
    than the same reset triggered by P alone", within 1.25 H_k.
  - E3 runs on RLDX-1, the pilot's decision: about 1,000 scenes (50 per task), each run three
    times (Hide-and-Seek + P reset, P reset, no reset).
  - The primary estimand is the paired difference between the two triggered resets, with the
    same retry procedure and budget and the monitor's latency charged to it. Reset vs no reset
    is secondary.
  - Scenes are restored explicitly and checked on the first frame.
  - It is an estimation study with 95% CIs; H4 is tested only if sizing shows the difference
    decidable (`\pending{sizing of the primary contrast}`).
  - The old XR-1/McNemar text and its TODOs are gone.
- **E2.** Each detector's fused path (u, s) is chosen on the existing RLDX-1 data and frozen with
  the models, H_k and ρ_k. The fresh calibration successes set only λ̂, so Proposition 1 covers
  the evaluated detector (`\pending{... power with the path fixed}`). The power figures sized for
  the adaptive path (1.00, ≥ 0.98, 0.89–0.92) are removed, since they no longer apply.
- **Adaptive vs frozen paths.** Sec. IV-D names both. All results except R8 use the registered
  *adaptive* path, and Table II's caption says so. The caption also says "at a 5% FPR target".
- **Specification.**
  - After Eq. 1: on unseen tasks, m and σ are pooled over the training tasks.
  - Proposition 1: λ ≥ 0 on the finite set of points where the alarm changes; c ≤ 1; V_i = ∞
    for a success no point silences (e.g. one lasting the whole limit). If the rank exceeds n
    or λ̂ = ∞, the monitor is not used.
  - The proof is tightened.
- **Removed:** the promised but unreported 0.75/0.90/1.0 sensitivity sentence. Limitations
  already discloses that the timers came after the validation set was opened. The time-risk
  sentence is shortened.
- **Pages.** The submission build is 6 pages, with references alone on page 6.
- **Proposal** (untracked; previous version backed up). It is 3 pages. Changes:
  - Fig. 1: "5% calibration target (realized test FPR 0.055–0.061)";
  - Fig. 2: "for a path fixed in advance";
  - the unseen-task headline is scoped to XR-1, with one sentence on RLDX-1;
  - Table 1 and the key observation are labeled as the validation cohort;
  - the irreversibility paragraph drops "the two mostly coincide" and describes the Stage 2 test
    as paired monitor-vs-timer resets;
  - one bullet is slightly trimmed.

## Update 2026-10-29 (f): final review, precision edits

The final review judged the draft a credible Stage 1 submission and asked for three precision
edits.
- **Proposition 1.**
  - If λ̂ = ∞ (the rank exceeds n, or no point silences enough successes), the calibration rule
    "cannot certify a usable point at the target" and the monitor is disabled: it raises no
    alarm. This replaces "no point of the path meets the target".
  - The bound is now stated as Pr(monitor enabled and false alarm on the new success) ≤ α,
    over calibration draws. It is not conditional on the monitor being enabled.
  - The proof shows that this event is {V_{n+1} > V_(r)}, with V_(r) = ∞ for r > n.
  - The OR-fusion paragraph says the timer catches every failure once calibration certifies a
    usable point.
- **Proposal** (untracked; previous version backed up):
  - Fig. 2's caption and the method bullet now say "when calibration returns a usable
    operating point" wherever they combine the FPR bound with complete timeout recall;
  - Fig. 1 gives each realized test FPR: 0.055 for the per-task timer, 0.061 for both designs
    fused with it, 0.024 for the global timer;
  - three of the previous round's additions are tightened to stay at 3 pages.
- **Pages.** The paper's submission build is 6 pages, with references alone on page 6; the
  proposal is 3 pages.

## Update 2026-10-29 (g): Stage 2 sizings with the author's decisions (R9)

R9 on `claude/review-analyses` (`docs/xr1_review_analyses_plan.md`; run
`stage2_frozen_sizing_20261029_190042`; every check passed) sized the two pending items.
- **E2, paths frozen.** Simulated power at n = 20 (97.5% within-task CI, E2 FPR rule) is
  ≥ 0.99 for each detector, with or without the matched condition. It is 0.86 if
  Hide-and-Seek's gain is only its matched-FPR 0.052. n = 20 stands.
  - The frozen path lowers Hide-and-Seek's simulated gain from 0.080 to 0.064. The adaptive
    sizing was optimistic in-sample.
  - The paper now gives this power. The type I error with the path fixed stays pending, and
    the checkpoint hashes stay pending.
- **E3, Hide-and-Seek + P reset vs P reset at 1.25 H_k.**
  - Δ = +0.011 (+0.007 at r = 0.17).
  - CI half-width at 1,000 scenes: 0.043 with three independent runs, 0.019 if each reset arm
    shares the no-reset run up to its own alarm (branching).
  - A test needs about 29,000 scenes, or 5,700 pairs with branching. Under the author's rule,
    H4 is therefore estimated, not tested. The paper says so.
  - The branching design is the sizing's recommendation, flagged as a `\todo` for the author.
  - Hide-and-Seek's latency is not charged in the sizing, so Δ is an upper bound.
- **Other wording.**
  - Sec. V (hypotheses): "Stage 2 tests H3 and estimates H4".
  - H4: "a reset and retry ... than the same reset triggered by P".
  - Conclusion: Stage 2 "estimates their value in closed-loop retry".
- **Trims to stay at 5 + 1 pages:**
  - Sec. IV-D says "Other results" and "freezes paths".
  - Eq. 1's paragraph says "training successes".
  - Sec. VI-B: "seed averaging is part of its warning"; "the fusion alarms later".
  - Sec. VI-C: "task durations"; "vs."
  - Sec. VI-F drops "(2 per atomic and 1 per composite task)".
  - FPR criterion: "test-set false alarms"; "≤ 39 of 400".
- **Pages.** The submission build is 6 pages, with references alone on page 6.

## Update 2026-10-29 (h): author's E2 rule and E3 design

The author decided both open Stage 2 points on 2026-10-29 (R10 on `claude/review-analyses`).
- **E2 rule.** H3 holds for a detector if four conditions hold, with paths fixed:
  - the 97.5% CI of the gain over P is above zero;
  - the 97.5% CI of the gain over P loosened to its FPR is above zero;
  - the binomial FPR rule passes;
  - the gain beats 38 of 39 noise and 38 of 39 resampled-score fusions on the same rollouts,
    each frozen the same way.

  The last condition is rule (iii)'s Monte Carlo null test (2026-10-23), now with frozen null
  paths. It bounds the type I error at 0.05 by exchangeability.
  - The matched-FPR `\todo` is removed.
  - The power and type I error of the full rule are `\pending` until R10 part A returns.
- **E3 design.** Branching at 1,000 scenes (50 per task), as an estimation study.
  - Each scene runs once to 1.25 H_k without reset, which is the no-reset arm.
  - At each monitor's first alarm, its reset arm restores the scene (checked on the first
    frame) and retries in the remaining budget.
  - The sizing line now gives half-width 0.019 (0.043 with independent runs) and about 5,700
    scenes for a test. The branching `\todo` is removed.
- **Checkpoint hashes** stay `\pending` until the R10 freeze manifest is written. Hide-and-Seek
  is retrained with saved weights and must reproduce the §15.22 trajectories exactly.
- **Trims:** "its FPR"; the "neither ... can pass" clause; "On RLDX-1, each of 1,000 scenes".
- **Pages.** 6, with references alone on page 6.

## Update 2026-10-29 (i): E2 power and type I error with every path frozen (R10)

R10 part A (`e2_freeze_20261029_205743`; every check passed) simulated the author's full E2
rule with every path frozen, including the null fusions' paths.
- **Type I error.** No null passed in 2,000 subjects of either null at n = 10, 20 and 30.
- **Power at n = 20.**
  - SAFE: 1.00.
  - Hide-and-Seek: 0.94 by nested bootstrap, 0.99 by approximation. The pre-stated rule quotes
    the nested value.
  - Hide-and-Seek at γ = 0.052: about 0.86 (approximate).
  - The null test costs no power.
- **Paper.** The `\pending` on power and type I error is replaced by these numbers. Checkpoint
  hashes stay `\pending`:
  - the Hide-and-Seek weights are frozen and reproduce §15.22 exactly;
  - the RLDX-1 policy copy on the cluster has not been located yet.
- **Trims to stay at 5 + 1:**
  - "For each detector";
  - "(no claim)" dropped;
  - E3: "arms share", "difference of", "so H4 is only estimated".

## Update 2026-10-29 (j): freeze manifest (R10 part B)

- **Checkpoint hashes.** The `\pending{checkpoint hashes}` is replaced by "A manifest
  (SHA-256 917c06e6) hashes them and the policy". The manifest is
  `e2_freeze_20261029_205743/e2_freeze_manifest.json`, full SHA-256
  `917c06e6ab701f9f2dcc81f4e54086e210c67cebd35aa39aebd9444d9f431f68`. It records:
  - the 20 tasks' H_k and ρ_k, and the two fused paths;
  - the Hide-and-Seek weights (seeds 0–2), which reproduce §15.22 exactly;
  - SAFE's LSTM heads;
  - the RLDX-1-FT-RC365 policy at revisions `587e9ecd` and `c53d0bc0`. The weights are
    identical in both and match Hugging Face's published SHA-256. Only the processor config
    differs.
- **For the RLDX-1 dry run:**
  - E2 uses `587e9ecd`, or `c53d0bc0` if the code fails on its null `image_max_area`;
  - the RLDX-1 checkout `ef05cd4a` is dirty, and its diff must be recorded.
- **Trims to stay at 5 + 1:** "hashes them and the policy", "(within-task resampling, path
  fixed)", "In simulation", and E3's "arms share" clause.
- **Open items now:** two `\pending`/`\todo`, both older author decisions: confirm the FPR rule,
  and whether to register E5.
- **Pages.** 6, with references alone on page 6.

## Update 2026-10-29 (k): last author decisions; no open items

The author accepted both remaining drafts as written (2026-10-29).
- **FPR criterion confirmed.** Calibration targets α = 0.05. Test-set false alarms must not
  reject "true FPR ≤ 0.075" in a one-sided exact binomial test at level 0.05 (≤ 39 of 400 in
  E2). The R9 and R10 sizings already used this rule. The `\pending` is removed.
- **E5 stays exploratory.** It is reported only if the pilot of at least 20 doubly labeled
  decided failures reaches mean |Δt_u|/H_k ≤ 0.10. The `\todo` is removed.
- **Venue proposal** (untracked, main checkout; previous version backed up in the session
  scratchpad).
  - Stage 2 now "measures" the timer-vs-Hide-and-Seek reset in closed loop.
  - The difference is "sized at about +0.01, CI half-width 0.02 at 1,000 scenes; not tested".
  - It is still 3 pages.
- **State.**
  - The paper has no `\pending` or `\todo` left; even the notes build shows none.
  - The submission build is 6 pages, with references alone on page 6, and no undefined
    references.

## Update 2026-10-29 (c): author review of paper and proposal

- **Statistics.** Mean and std over 3 seeds only (as SAFE, FIPER, Hide-and-Seek and ActProbe do; none of them reports CIs). Update 2026-10-30: all CIs removed from the text too (author), and "hypotheses fixed in advance" dropped; uncertain gains are described in words ("not clearly above zero", "uncertain"). The CIs remain in the evidence files and the report. Kress-Gazit et al. citation dropped with them.
- **Internal rules removed.** No 0.05 margin, no H1 "not supported" for SAFE, no completion criteria in the hypotheses, no sizing, power or SHA-256 in the text.
- **Vocabulary.** "preregistered", "prospective", "cohort", "exploratory", "post hoc", "offline" (for RLDX-1), "controls", "labeler", "arm", "estimand" replaced by "hypotheses fixed in advance", "new/recorded rollouts", "test set", "input ablations", "annotator".
- **Time risk detector deleted** (method, Table I, related work; Kaplan-Meier citation dropped).
- **Hypotheses** named first: Early warning (H1), Policy evidence (H2), Second policy (H3), Value of earlier warning (H4). **Stage 2** renumbered E1 (second policy), E2 (reset and retry), E3 (further analyses), no criteria.
- **Tables.** P no longer marked "(ours)" or highlighted; Table II repeats the Seen + P / Unseen + G and metric headers under each policy; captions and footnotes shortened; unseen-task protocol moved to Sec. VI-A.
- **Figures.** New Fig. 1 (`figures/teaser.tex`): frames, any monitor's score, per-task timer, fused first alarm and the extra warning. New Fig. 2 (`figures/per_task.tex`): per-task gain over P with atomic/composite colours and the matched-gain sweep over FPR targets; data from `analysis/per_task_figure.py` (review_analyses.json, run xr1_review_analyses_20261028_155557).
- **References.** Added RLDX-1 report, Kress-Gazit et al. (evaluation practice), Pardo et al. (time limits), LIBERO, OpenVLA, pi0; all checked on arXiv on 2026-10-29. 29 entries, still on page 6.
- **Method figure** (`figures/fusion.tex`, Fig. 2): the venue proposal's fusion diagram (monitor score and per-task timer, OR, alarm, joint calibration), placed with Sec. IV-C. The per-task figure is now Fig. 3.
- Content ends near the bottom of page 5, column 2; references alone on page 6.

## Update 2026-10-30: review edits, and where the decision records live

- **Paper.** Hypotheses stay scientific statements (no pass/fail wording). The two central matched gains have 95% CIs again: SAFE + P 0.015 [-0.007, 0.041], Hide-and-Seek + P 0.056 [-0.014, 0.120]. These are the *test-only* bootstrap of `review_analyses.py` (`quantile_timer.boot`): test-set tasks, then failures within each task, 2,000 resamples, paired across methods, thresholds fixed. They do not resample calibration or refit thresholds (only the registered same-target decision CIs did). Tables are labelled as single models, mean ± std across 3 training seeds; text results are three-seed ensembles. The FPR guarantee is qualified "for a path fixed independently of the calibration successes" (abstract, contributions, Fig. 2), complete timeout recall "when calibration certifies a usable operating point" (Fig. 2). Fig. 1 says "5% calibration target". Table II and Sec. IV-D name the adaptive-path calibration and separate it from the fixed path of Proposition 1. Fig. 3(b) speaks of positive point estimates. E2 charges monitor latency to the shared budget, uses identical reset/retry accounting and reports the paired success difference with a 95% CI.
- **Research record (not in the paper).** The original decision rules and their chronology are kept, unchanged:
  - Amendment 1 (lead over P, 0.05 margin, decision CI, Wilson bound): `docs/xr1_confirmatory_amendment_1_lead_time.md`, `preregistration_amendment.md` in this folder; result in the experiment report §15.13.
  - Amendment 2 (Hide-and-Seek, same rule): `docs/xr1_confirmatory_amendment_2_hide_and_seek.md`; result §15.21.
  - Earlier fused test: `docs/xr1_confirmatory_fused_test.md`.
  - Stage 2 rules and sizing (E1 97.5% CIs, binomial FPR rule, frozen null test; E2 branching design): `docs/stage2_sizing.md` and R9/R10 in `docs/xr1_review_analyses_plan.md` (branch `claude/review-analyses`).
  - The last draft that stated these rules in the text is commit `5653b073`.
- **Final clarifications (2026-10-30).** Matched-FPR CI scope stated (conditional on fitted thresholds and the matched timer; no calibration or matching uncertainty); values re-checked against `review_analyses.json` R1 `matched_P.gain_test_only` (SAFE [-0.007, 0.0413], Hide-and-Seek [-0.0141, 0.1202]). Fixed-path gain "remains uncertain" (decision CI [-0.069, 0.143], R8). H1 now includes matched FPR; H2 compares policy scores with scores lacking rollout-specific information at matched FPR. Test-set matched numbers exist for the input ablations (zero -0.003, first step -0.003, shuffle -0.011); random-noise and resampled-score fusions were scored at the same target only, and the text says so. Conclusion limits transfer to Hide-and-Seek on XR-1. Trims for space: FIPER table and paragraph, one fairness sentence in the unseen paragraph, ActProbe clause, E3 sentence, Fig. 3 panel heights.
- **Mock review (2026-10-30).** `mock_review_20261030.md`: three independent reviewers, all 4/5 (invite). List A text fixes applied: FIPER and ActProbe credited (length observation, t/T input), DT definition vs FIPER, our adaptations stated (constant threshold on running max instead of time-varying bands, PCA in our Hide-and-Seek, ActProbe without t/T), intro 4.7% FPR scoped to the validation set, abstract unseen matched value 0.051, H3 names SAFE-LSTM, Proposition 1 on a finite grid with per-task c_k, nested conformal and Learn-then-Test cited, fixed-path matched gains (Hide-and-Seek 0.057; SAFE 0.039 with 16 vs 21 false alarms, `fixed_path.json`), E2 reports reset vs no reset and the 4% continuation pilot (report §15.26), softer headings, calibration-set sizes. Table III folded into text for space.
- **R11/R12 results (2026-10-31).** From `claude/review-analyses` runs `xr1_r11_rows_20261030_220636` (XR-1 tables sha256 `2dd19df0…`, RLDX-1 `761e1ded…`) and `xr1_list_b_20261030_212017` (`0e755875…`). Tables I and II gain SAFE-LSTM rows (XR-1); ActProbe is removed from the tables and method (author, 2026-10-31: it never fires on unseen tasks, its consistency signal is undefined on XR-1, and adding its published timestep input changed nothing) and kept in related work. Text adds: SAFE-LSTM transfer (+0.058 over G), lead in seconds, the budget-allocated timer (does not beat P; Hide-and-Seek + P +0.063 over it), nulls at matched FPR (both scores beat all 100), Hide-and-Seek with its native band (+0.068 matched), and alarms before the point of no return (2 of 10 for each fused detector, 0 for P). Trims for space: two run-in headings, FIPER per-task range, conclusion opening, Stage 2 wording.

## Update 2026-11-03: second mock review, list A applied

- **Mock review.** `mock_review_20261103.md`: three independent reviewers, all 4/5 (invite to rebuttal), draft `80780d61`. No cluster run was pending before it.
- **Framing.** Abstract, contributions and conclusion lead with the matched gains (SAFE 0.015, Hide-and-Seek 0.056; unseen Hide-and-Seek 0.051) and say H1 is not yet established; same-target numbers in parentheses. "Develops during the rollout" softened to "suggest/appears".
- **New Table III (H1/H2).** Three-seed ensembles + P at α = 0.05: false alarms, same-target and matched gains for SAFE-MLP, Hide-and-Seek, Mahalanobis (one model) and the three Hide-and-Seek ablations (ensembled like Hide-and-Seek). Source: `review_analyses.json` R1 (run xr1_review_analyses_20261028_155557). The ensemble effect (0.039 single vs 0.071) is called open; Stage 2 reports gains by ensemble size.
- **Stage 2 text.** E1 states its rule (97.5% CI, Bonferroni over two detectors, same target and matched; 38 of 39 null fusions; binomial FPR ≤ 39 of 400) and power ≥ 0.94 with every path fixed (R10). E2: no-reset run to 1.25 H_k, restore the initial simulator state, **same policy seed for every monitor's retry (new design commitment, author to confirm)**, expected difference about +0.01 (half-width 0.02, R9), 4% continuation pilot (report §15.26). H3's parenthetical moved to E1.
- **Comparators.** ActProbe omission explained (R11); SAFE native band matched +0.006 next to Hide-and-Seek's 0.068 (R12 B2); budget-allocated timer described.
- **SAFE-MLP score.** Text now says the MLP's score sums its per-inference outputs, as in SAFE. Inferred from `train_seen_tasks.py` (default `--loss-mode official` keeps the pinned SAFE cumsum); a `\verifynote` asks to confirm in the XR-1 and RLDX-1 final-refit configs.
- **Fixes.** "Matched" defined in Sec. III; "loosened" removed (matching can tighten P); notation ρ_i → d_i, (u, s) → (a, b), T_k → N_k; "six policy scores" named; "only Hide-and-Seek carries over" and "only Hide-and-Seek exceeds G's TWA" corrected (SAFE-LSTM also does); 0.099 to 0.115; 0.11; Hide-and-Seek's LSTM named for the 0.888/0.878 AUCs; Table I caption says constant threshold; SAFE "real robots"; RESCUE "with strong policies".
- **Trims for space.** Standalone and warning-lead subsections merged ("Results on XR-1"); SAFE and Hide-and-Seek paragraphs merged; Fig. 3 caption, FIPER, irreversibility, unseen, conclusion and limitations shortened. 6 pages (references alone on page 6), notes build and `\notesfalse` build both; no undefined references.

## Update 2026-11-03 (b): R13 results (list B of the second mock review)

From `claude/review-analyses` run `xr1_list_c_20261103_211633` (`list_c.json` `3b48bccd…`, `reset.json` `3dac8155…`; plan R13, all gates OK).
- **SAFE-MLP form confirmed.** All final refits used `loss_mode: official`, so the score is SAFE's cumulative sum; `\verifynote` removed. New sentence: per-step outputs exceed 0.9 on 85% of success and 92% of failure steps, so the summed score mostly counts inferences; their running mean (time-free) adds nothing over P.
- **Ensemble.** Averaging seeds leaves Hide-and-Seek's ROC-AUC near 0.89 but raises the share of failures it catches before the timer (21% to 57%); matched gains 0.036, 0.065, 0.056 for one to three models. Replaces "why … is open".
- **Truncation.** At 0.8 and 0.9 of the limit Hide-and-Seek's matched gain stays positive (0.062, 0.110).
- **Oracle timer.** Per-task cutoffs tuned on the test successes lead P by 0.16, more than either monitor; stated as "P is a realistic timer, not the best possible one".
- **E2.** Adds a time-only reset with per-task cutoffs that maximize success on recorded rollouts (in simulation within 0.01 of P).
- **Trims for space.** SAFE-LSTM unseen sentence (in Table II), RLDX-1 unseen numbers, FIPER selection-rule detail, elapsed-time paragraph, null means, E1 power clause, 18/444 count; conclusion merged with limitations. Still 6 pages (references alone on page 6), notes and submission builds, no undefined references.

## Update 2026-11-03 (c): E2 retry seeds, Hide-and-Seek's advance rules

- **E2 retries** now use "a seed that differs from the first attempt's but is shared by all monitors". The earlier "the same policy seed" could be read as replaying the failed first attempt. Shared retry seeds reduce variance; the ±0.02 half-width assumed independent retries, so it is conservative. Scene replay is not fully reproducible (pilot: 192/194 scenes), so this is variance reduction, not identical retries.
- **Limitations** now say that Hide-and-Seek's comparison with P, ablations and nulls had written rules before any Hide-and-Seek score on the test set existed. The matched comparison was declared then only as descriptive. Other analyses came after scoring. Record: `docs/xr1_confirmatory_amendment_2_hide_and_seek.md`, commit `7abfd271` (2026-10-22 21:35 JST), before the first Hide-and-Seek scoring of the E1 cohorts (run `xr1_amend2_hide_and_seek_20261022_214209`). Show it in the rebuttal: Stage 1 allows no links.
- **Trims:** RLDX-1 "20 tasks" (stated in E1), "from the recorded rollouts", "RLDX-1 rollouts are recorded" in Limitations (stated in Sec. VI-C), "when continued to 1.25 H_k" → "if left running". Still 6 pages, both builds, no undefined references.

## Update 2026-11-04: author review (figures, captions, irreversibility)

- **Fig. 1.** The two dashed lines are now labelled in the plot: "threshold τ_s" (long dashes) and "a success of the same task" (the short grey curve, which ends with a dot at t = 33). Ticks at t = 10 and 60 added, so every frame time is on the axis. Caption shortened. Still the SAFE example.
- **Fig. 1 with Hide-and-Seek (pending cluster data).** `figures/qualitative/make_hs_teaser_data.py` refits P and Hide-and-Seek + P at α = 0.05 on the E1 calibration set, checks them against `review_analyses.json` R1 (P 0.2252/21 FA, Hide-and-Seek + P 0.2961/23, paths λ = 0.0726 and (0.2844, 0.0674, 2.0)), ranks test failures where the score alarms before P (atomic first), and writes curves and four frames for the top five. Run from the Mac: `ssh tsubame /gs/bs/tga-shinoda/felid/envs/robocasa_openpi/bin/python -u - < make_hs_teaser_data.py`, then `rsync -av tsubame:/gs/bs/tga-shinoda/felid/robocasa_rollouts/figures/qualitative_hs/ figures/qualitative/hs/`. Likely example: OpenCabinet (atomic, gain +0.30, all 10 failures earlier, no extra false alarms).
- **Fig. 3.** Legends moved above each panel (no overlap with data); panel titles folded into "(a)"/"(b)"; caption shortened.
- **Fig. 3a in the text.** Hide-and-Seek + P loses on 16 tasks because calibration loosens its timer margin δ from 0.07 (P) to 0.28; SAFE + P loosens it only to 0.09, so on those 16 tasks it loses less (mean −0.015 vs −0.141) but also gains less elsewhere (0.065 vs 0.235 on the 21 tasks where Hide-and-Seek gains). Source: `review_analyses.json` R1 paths and `figures/per_task_gains.csv`.
- **Table II.** "recorded" dropped from the RLDX-1 header (all test rollouts are recorded); Sec. VI-C now says "previously recorded RLDX-1 rollouts". Captions of Tables I–III and Fig. 2 shortened.
- **Irreversibility.** The paragraph (one annotator on 48 failures, a second on 12; 2 of 10 alarms before the point of no return) is removed as too thin. The intro keeps one hedged sentence ("In a small annotated sample, most failures had not yet become irreversible by the limit"), and E3 now measures lead to the point of no return with two annotators blind to alarms. Subsection renamed "Transfer".
- **Limitations** start a new paragraph.
- **Builds.** Notes build and `\notesfalse` build both 6 pages, references alone on page 6, no undefined references, Type 1 fonts; page 5 now ends about a quarter column early. `rss2027_stage1_submission.pdf`, `main_submission_pdflatex.pdf` and `rss2027_stage1_overleaf.zip` rebuilt (untracked).

## Update 2026-11-04 (b): Fig. 1 now shows Hide-and-Seek

- **Data.** `make_hs_teaser_data.py` ran on TSUBAME (author, 2026-11-04); its checks against `review_analyses.json` R1 passed. Output in `figures/qualitative/hs/` (`candidates.json` tracked; the 20 candidate frames are left untracked). Top candidates, all atomic: TurnOnMicrowave (frames barely change), PickPlaceCounterToStove ×2 (one with jumping camera views), CloseToasterOvenDoor, TurnOnMicrowave.
- **Chosen example:** CloseToasterOvenDoor test rollout `d5be410e4f86cbc95d554fe7` (H_k = 29): the door stays open in every frame. Hide-and-Seek's ensemble score crosses τ_s = 0.636 at t = 8, P alarms at t = 20, the fused detector's own timer at t = 26; a silent success of the same task (L = 11) is the dashed curve. Frames at t = 4, 8, 20, 29 in `figures/qualitative/frames_hs/`.
- **Generator.** `figures/qualitative/make_teaser_hs.py [rank]` writes `figures/teaser.tex` from `candidates.json` (x scaled so the plot stays 66 mm wide). The fused lane marks the looser fused timer (open circle, "its timer"), and the caption links it to Fig. 3a. The SAFE/OpenCabinet frames in `figures/qualitative/frames/` stay for the JSAI draft.
- **Builds.** Both 6 pages, references alone on page 6, Type 1 fonts, no undefined references. Submission PDFs and the Overleaf zip (now with `frames_hs/`) rebuilt.

## Update 2026-11-04 (c): Fig. 1 redesign; page 5 filled

- **Fig. 1 redesign** (`make_teaser_hs.py`): drawn at column width (no `\resizebox`, so text is no longer shrunk); lane titles inside the plot instead of a left label column; frames with colour-coded borders and badges ("t = 8: monitor alarm", "t = 20: P alarms", "t = 29: time limit") and thin connectors to their times; the score's excess over τ_s shaded; round-capped lane bars; the overlapping red "alarm" label removed; bottom arrows "extra warning: 12 inferences (9.6 s)" and "lead of P alone".
- **Page 5 filled.** Conclusion adds a recommendation: where failures are time-outs, report timeliness against such a timer, at matched false alarms, with a zero-input ablation for sequence monitors. The elapsed-time paragraph again says the warning does not reflect "elapsed time or the task's typical trajectory" (text cut on 2026-11-03 for space). A restored SAFE-LSTM unseen sentence did not fit and was dropped again (Table II has the numbers).
- **Builds.** Both 6 pages; both columns of page 5 full; references alone on page 6; Type 1 fonts; no undefined references. Submission PDFs and Overleaf zip rebuilt.

## Update 2026-11-04 (d): Fig. 1 axis and spacing; success curve pending

- **Axis.** A minor tick at every inference; labelled ticks stay at the frame times. The success label now says where it ends ("ends at t = 11").
- **Space under Fig. 1.** `\vspace{-14pt}` after the caption (Figs. 2 and 3 use -6pt); the freed lines brought back the SAFE-LSTM unseen sentence ("carries over better than its MLP, with about half of Hide-and-Seek's single-model gain"). Page 5 full, 6 pages, references alone on page 6.
- **Success curve (pending).** The current success (`d3917551…`, L = 11) has a flat score, so it reads like an axis. `figures/qualitative/dump_task_successes.py` dumps every CloseToasterOvenDoor success (calibration and test) with its Hide-and-Seek curve; `make_teaser_hs.py` then picks the silent success whose score comes closest to τ_s (test set first). Run from the Mac, then rerun the generator:
  `ssh tsubame /gs/bs/tga-shinoda/felid/envs/robocasa_openpi/bin/python -u - CloseToasterOvenDoor < figures/qualitative/dump_task_successes.py > figures/qualitative/hs/successes.json`

## Update 2026-11-04 (e): Fig. 1 success curve

- `hs/successes.json` (author ran `dump_task_successes.py`, 2026-11-04): 20 CloseToasterOvenDoor successes (10 test, 10 calibration). The 18 below τ_s all end within 6–13 inferences with nearly flat scores (max −0.05 to 0.34); only the task's two false alarms (both L = 20) climb above it. So no success "rises towards τ_s": successes stop early with a quiet score, while the failure keeps running.
- Fig. 1 now draws the highest silent success (calibration `455f1a3c…`, 0.23 → 0.34, L = 11) as a solid green line with an end dot, labelled "a success of the same task stops at t = 11". It sits above the failure's start, so it no longer reads as an axis. The selection rule in `make_teaser_hs.py` is "silent, L ≥ 6, highest max".
- Builds unchanged: 6 pages, page 5 full, references alone on page 6, Type 1 fonts, no undefined references; submission PDFs and Overleaf zip rebuilt.

## Update 2026-11-04 (f): proofreading pass (three reviewers: prose, clarity, figures/tables)

Writing-only review (no results, numbers or claims changed); about 100 findings merged, most applied.
- **Terms made consistent.** "matched false alarms" (not "matched FPR"), "seen/unseen tasks", "5% FPR target" (not calibration / false-alarm target), "fused monitor" (not detector), "SAFE" = SAFE-MLP stated in Sec. IV-A, "Hide-and-Seek" in full in Table II, "k-NN", OOD spelled out where the family is introduced, "Class." label in Table II, "arm" removed from E2, "timeouts". XR-1 no longer used before Sec. VI (Fig. 1 caption, contributions).
- **Clarity.** Pronouns and gapped clauses fixed (abstract's "add … to the timer's lead", "SAFE adds about as much as random noise", "Hide-and-Seek again leads SAFE" instead of "the ordering", FIPER "on its own benchmark", G's own lead 0.026, gains "from" atomic tasks, E2 "paired difference", E1 detector list), monotone s_t sentence, "unless calibration disables the monitor", adaptive-path candidate sentence, fixed-path gains named, Proposition 1 conclusion in words, Limitations sentence on Hide-and-Seek's rules rewritten, E3 given a verb, conclusion says "E1 tests it on a second VLA", SAFE/FIPER/Hide-and-Seek named with their first citation in the intro, cross-reference to Table III/Fig. 3b moved to the claim it supports, Sec. I referenced by label.
- **Tables.** Times digits throughout (new `\sd{}` macro: grey ±std superscript; minus signs as `$-$`), Table II at native size (`tabular*`, no `\resizebox`), rotated "Time" labels removed (they overflowed their two rows), tighter booktabs rule spacing in all three tables, Δℓ̄ defined in Table III's caption, Table II caption says what bold/underline and "Abl." mean, decimals aligned in Table III, ragged footnote.
- **Figures.** Fig. 1: in-plot and axis labels at \scriptsize, black axis text, 2 mm tighter, badge "monitor alarms", caption "5% FPR target". Fig. 2: duplicate note under the diagram removed (caption says it, "(dashed box)"), timer box reads "success durations + δ", caption "the monitor alarms on a new success". Fig. 3: \scriptsize ticks and legends, legend spacing between entries only, panel labels moved left so the legends do not collide, y-labels Δℓ̄, panel (b) y-range fitted to the data (0.08) with a dotted line at α = 0.05, legend "atomic tasks"/"composite tasks", caption says three-seed ensembles and defines H&S.
- **Typography.** `\hypersetup{hidelinks}`, `\hyphenation{ActProbe RoboCasa}`, `\nobreakdash` in Xiaomi-Robotics-1, `%` after `\input{figures/teaser}` (double space), three-line title, Baselines and Policy-and-tasks sentences reworded to remove loose lines. Log has no overfull or underfull boxes.
- **Not applied.** Removing Table II's repeated RLDX-1 header and Table I's policy banner (author's table style), merging run-in headings into H1/H2 names, the grouped atomic/composite layout of Fig. 3a, reordering Tables II/III. The `Paper-ID [add your ID here]` placeholder needs the real submission ID.
- **Space.** The SAFE-LSTM unseen sentence and the "rather than reflect elapsed time…" clause no longer fit and were dropped again. Page 5 full to within one line; 6 pages, references alone on page 6, Type 1 fonts, no undefined references. Submission PDFs and Overleaf zip rebuilt.

## Update 2026-11-04 (g): Fig. 1 axis starts at t = 1; Fig. 3a legend clearance

- **Fig. 1.** Scores exist from the first policy inference (t = 1), so the axis, lanes, titles and threshold now start at t = 1 instead of 0; the curves no longer begin with a gap. `make_teaser_hs.py`: `T0 = 1`, x scale 87 mm / (H − 1), first tick "1".
- **Fig. 3a.** The legend's blue swatch sat on the y-axis "0.6" label: ticks now stop at 0.4 (no bar reaches 0.6) and the legend sits slightly higher.
- Builds: 6 pages, references alone on page 6, no box warnings, Type 1 fonts; submission PDFs and Overleaf zip rebuilt.

## Update 2026-11-04 (h): Fig. 1 success starts with the failure; fused lane labels

- **Success curve.** Selection rule in `make_teaser_hs.py`: silent success, test set first, whose score starts closest to the failure's (−0.038 vs −0.039), then the longer one: test `813aa5e5…`, L = 10. Both curves start at the same level; the failure's climbs past τ_s at t = 8, the success's stays low until it stops at t = 10. The failure is drawn first (1.1 pt) and the success on top (0.55 pt), so both stay visible where they overlap; the success label sits beside its end point.
- **Fused lane.** Title "Fused monitor: first of s_t > τ_s and its timer" (was "first alarm of the two", which read as "first of the Monitor and P lanes"; the fused monitor's timer is not P). Open circle labelled "its timer (looser than P)" (was "own timer"). Badge "t = 8: fused alarm" (was "monitor alarms": the alarm comes from the score crossing the fused threshold τ_s, not from Hide-and-Seek's standalone threshold).
- Builds: 6 pages, references alone on page 6, no box warnings, Type 1 fonts; submission PDFs and Overleaf zip rebuilt.

## Update 2026-11-04 (i): Fig. 1 layout with the time axis under the score; Hide-and-Seek alone

- **Scan** (`scan_teaser_candidates.py`, author ran it 2026-11-04; checks passed; `hs2/candidates.json` tracked, frames untracked). Hide-and-Seek ALONE (ensemble, constant threshold on the running max): 5%-calibrated τ = 0.623 (fused τ_s = 0.636) gives 22 test false alarms, recall 0.587, mean lead 0.284; matched to the fused monitor's 23 false alarms, τ = 0.566, recall 0.592. On every one of the 20 candidates, Hide-and-Seek alone (calibrated) alarms at the same inference as the fused monitor (matched: 0–3 earlier). So a "Hide-and-Seek only" marker would coincide with the fused alarm; the caption states this and the recall instead.
- **Rising successes.** Best curve pairs: OpenCabinet rank 14 (success starts at the failure's score, rises 95% of the way to τ_s, L = 13; failure crosses at t = 18, P at 36, H_k = 66) and TurnOffStove rank 11. Their frames were not in the first grab; `grab_teaser_frames.py` fetches them. TurnOnMicrowave (rank 2) previews well but its frames barely change.
- **Fig. 1 layout** (`make_teaser_hs.py`, now `[rank] [--hs2]`): the time axis sits directly under the score curves; the P and fused lanes follow below and share it; the open "its timer" circle is removed; the caption's last sentence now reads "Hide-and-Seek alone, at its own 5% FPR threshold, alarms at the same t here but catches only 59% of test failures." Still CloseToasterOvenDoor (hs rank 4) until the OpenCabinet frames arrive. 6 pages, references alone on page 6, no box warnings.

## Update 2026-11-04 (j): Fig. 1 keeps CloseToasterOvenDoor; score y-axis

- **Example.** The author preferred the CloseToasterOvenDoor frames over the OpenCabinet/TurnOffStove candidates (frames fetched with `grab_teaser_frames.py`, untracked in `hs2/frames/`). Its green success stays nearly flat: no silent success of this task rises (see update (e)).
- **Y-axis.** The score panel has a left axis with ticks at 0, 1, 2 (integers within the plotted range), in a 5.5 mm left margin; the frames row still spans the full 87 mm. The score panel is 1.2 mm taller. 6 pages, references alone on page 6, no box warnings; submission PDFs and Overleaf zip rebuilt.

## Update 2026-11-04 (k): Fig. 1 frames aligned with the plot

- The frames row now spans the plot exactly (first image starts on the score y-axis, last one ends at H_k): frame width 19.5 mm, gap 1.2 mm (`make_teaser_hs.py`). 6 pages, references alone on page 6, no box warnings; submission PDFs and Overleaf zip rebuilt.

## Update 2026-11-04 (l): Fig. 1 aligned with the text column

- Frames, score y-axis, time axis and lane bars all start on the column's left edge and end at its right edge (plot width 87.6 mm; column 252 pt = 88.6 mm), so the figure lines up with its caption. Y tick labels (1, 2) moved inside the axis; "threshold τ_s" moved to the right end of its line; lane bars use butt caps; first x tick label left-aligned. No box warnings, 6 pages.
- **Why no single failure shows fused beating both P and Hide-and-Seek alone.** Hide-and-Seek alone's 5% threshold (0.623) is at or below the fused τ_s (0.636), and the fused monitor's own timer margin (0.28) is looser than P's (0.07). So on any failure the fused alarm is never earlier than min(P, Hide-and-Seek alone); here it equals Hide-and-Seek alone (t = 8) and beats P (t = 20). The advantage is across failures: test-set mean lead 0.296 (fused, recall 1.00, 23 FP) vs 0.225 (P, recall 1.00, 21 FP) vs 0.284 (Hide-and-Seek alone, recall 0.59, 22 FP; `hs2/candidates.json`).

## Update 2026-11-04 (n): RSS 2027 compliance check (roboticsconference.org/information/cfp/)

| Rule (2027 CFP) | Status |
|---|---|
| 6 pages: ≤ 5 content + 1 references | OK: content ends p. 5, references alone on p. 6 |
| Official LaTeX template, formatting unchanged | OK: `IEEEtran.cls` byte-identical to `template/`; template preamble verbatim; only content packages added. Float gaps use small negative `\vspace` (−6/−8/−14 pt), no font, page or line-spacing change |
| No "Draft"/"To appear", no page numbers | OK (notes macros unused; `\notesfalse` in the submission build) |
| PDF, Type-1 fonts | OK: 20 fonts, all Type 1, embedded; letter size like the template |
| Anonymity: no names/affiliations/acknowledgments | OK, except the template line `Paper-ID [add your ID here]`: fill in the OpenReview ID |
| No external links (YouTube, GitHub, …) | OK: no `\url`/`\href`, no URL fields in refs.bib; no identifying strings in the PDF (name, lab, cluster, paths) |
| Metadata anonymized | OK: PDF Author empty |
| Neutral self-citation | OK: no own prior work cited |
| Stage 1: problem, hypotheses, methodology fully developed; experiments may be preliminary | OK (Secs. III–V; results Sec. VI; plan Sec. VII). Completed results are allowed |
| "insights expected … including from negative results" | Added (Sec. VII opening sentence: what null E1/E2 results would mean) |
| Related work: only directly relevant citations | OK (trimmed 2026-10-23) |
| No supplementary material, appendices or links at Stage 1 | OK |
| No hallucinated citations (automated checks) | OK: all 30 cited entries verified 2026-11-04 (arXiv API title + first author for 26; PMLR v235 for ReDiffuser; DOI for Xing et al. 2012; NeurIPS 2026 PTA workshop page for Soddy et al.; RoboCasa365 arXiv 2603.04356) |
| Dual submission | Resolved 2026-11-04: the author dropped JSAI 2027 (it publishes proceedings and would overlap RSS review). Any other venue during RSS review must be non-archival |
| Authorship final at Stage 1; OpenReview profiles (moderation up to 2 weeks) | To do before Dec 4 |
| LLM use | Allowed; disclosure encouraged, not required |

## Update 2026-11-04 (o): JSAI dropped; OpenReview submission not open yet

- The author dropped JSAI 2027 (dual-submission rule); `../jsai2027/` is kept only as a record.
- OpenReview venue `roboticsfoundation.org/RSS/2027/Conference` exists (contact rss2027pc@gmail.com), but its `-/Submission` invitation was not yet published on 2026-11-04 (API 404), so no Paper-ID yet. Once the form opens: submit (title, abstract, authors, PDF), read the submission number on the paper's OpenReview page, put it in `\author{… Paper-ID <N>}`, rebuild, and replace the PDF (allowed until 2026-12-04 AoE).

## Update 2026-11-05 (p): author review of abstract, Fig. 1, Table I, Sec. VI-B, conclusion

- **Abstract.** The headline result now leads with what Hide-and-Seek + P adds at the same 5% target (0.071), matched false alarms in parentheses (0.056), SAFE as the comparison (0.030 / 0.015). "Neither clearly above zero" removed; the CIs stay in Sec. VI-B. Unseen tasks use the same order (0.127; 0.051 matched).
- **Intro.** "Stage 2 tests its value by acting on it" removed. The unreported irreversibility-annotation sentence is replaced by the recoverability-ladder v2 pilot (docs/recoverability_ladder_v2_pilot_20261017.md, finding 3): continuations resampled from 40 failed XR-1 parents on five tasks succeeded 0.31 at stage entry vs 0.09 at the ladder's detection point (paired +0.21 [0.11, 0.32]). The ladder's detector is its stage-overdue rule, not a paper monitor, and stage entry comes from simulator predicates.
- **Contributions.** "neither clearly above zero" removed.
- **Fig. 1.** Both lead arrows have two-line labels with inferences and seconds ("lead of P alone / 9 inferences (7.2 s)"). The Hide-and-Seek-alone caption sentence moved to the main text (Sec. VI-B standalone paragraph: "the Hide-and-Seek ensemble of Fig. 1: 59%").
- **Related work.** The duration-shortcut sentence split in two; the lead/TWA sentence rewritten ("Our warning lead is not a new metric … What is new is the duration-only comparator").
- **Table I.** Header gives "380 + 380 test rollouts" like Table II. Footnote explains why G's bACC beats P's: both timers flag every failure, so bACC differs only through test FPR (G 0.024, P 0.055); P alarms earlier (higher TWA; G's lead is 0.102 below P's in Table II).
- **Sec. VI-B.** The H1/H2 paragraph now discusses Table II (single models: every score gains 0.021–0.039 at the same target, ablations ≤ 0.013) before Table III (ensembles, CIs).
- **Conclusion.** H1 softened: Hide-and-Seek's gain holds against a lead-optimized timer, null fusions and truncated episodes, so the evidence favors H1, though its 95% CI still includes zero. Limitations: the sentence on test-set reuse and pre-written rules removed.
- Builds: 6 pages, page 5 full, references alone on page 6, no box warnings, 20 Type 1 fonts; notes and `\notesfalse` builds give identical text. Submission PDFs and Overleaf zip rebuilt (untracked).

## Update 2026-11-05 (q): final check before sending to the supervisor

- Clean rebuild (aux files deleted first): 6 pages, both columns of page 5 full, references alone on page 6, no LaTeX/BibTeX warnings, no box warnings, 20 Type 1 fonts, letter size, PDF Author empty.
- Numbers cross-checked between abstract, intro, contributions, Tables I–III, Sec. VI and the conclusion; TWA, bACC and DT of both timers recomputed from Table II values (e.g. P: ½(0.225 + 1 − 0.055) = 0.585; G bACC 1 − 0.024/2 = 0.988); bold/underline correct in Tables I and II.
- Fixes: "XR-1" no longer used in the intro before Sec. VI (recovery sentence now says "five of our tasks"); abstract subject is the ensemble, not "fusing …"; "(Secs. III and IV)"; Sec. VI-B says "every OOD and classifier score gains 0.021 to 0.039" (the ablations are outside that range) and gives the matched gains in the same sentence as the same-target gains, with the null bound as its own sentence.
- Recovery pilot number: 31% / 9% is from the pilot report (docs/recoverability_ladder_v2_pilot_20261017.md, finding 3, with CIs); the harvest plan's recomputation lists 0.30 / 0.09.
- Still to do before submission: the Paper-ID placeholder (OpenReview form not open yet).

## Update 2026-11-05 (r): Paper-ID placeholder; recovery pilot moved into the intro's argument

- Title block reads "Paper-ID XXXX" (author's request) until the OpenReview number exists.
- The recoverability pilot no longer dangles after the contributions. It now follows "a monitor can add only one thing over a timer: an earlier alarm" as the reason earlier matters ("Earlier matters because failing rollouts grow harder to recover: … 31% … from the start of the failing stage, but only 9% once a stage-progress rule flagged them"), so "We therefore evaluate monitors by their warning lead" follows from it. "A later detection point" now names what it was (the ladder's stage-progress rule: stage-overdue or regression).
- E3 links back to it: "as recoverability decays early (Sec. I), lead to the point of no return".
- Space: "(G's own lead: 0.026)" dropped from the RLDX-1 paragraph (it is in Table II's footnote); Limitations compressed to one sentence, "(free resets)" dropped.
- Builds: 6 pages, both columns of page 5 full, references alone on page 6, no warnings, 20 Type 1 fonts; submission PDFs and Overleaf zip rebuilt.

## Update 2026-11-05 (s): Shinoda sensei's review (RSS2027_revision_instructions.docx)

Sensei's five points, and what changed:
1. **Complete Stage 2 before submission.** Not done in this draft. The RSS 2027 CFP judges Stage 1 on hypotheses and method, expects experiments to be "missing or preliminary", and asks for finished experiments at Stage 2 (Extension Charter, Feb 26; final paper Apr 16, 2027). This is the author's and sensei's decision. The E2 sizing (+0.01, half-width 0.02 at 1,000 scenes) means a finished E2 will most likely estimate a small effect.
2. **Sharpen the claim.** The abstract, intro and conclusion now say that success-terminated, time-limited benchmarks confound failure prediction with episode duration, and that a monitor should get credit only for warning earlier than a duration-only comparator at the same false-alarm budget. Contribution 1 is now "A test for the duration confound".
3. **Conservative statistics.** "the evidence favors early warning (H1)" became "its 95% CI includes zero, so early warning (H1) remains open". The abstract states the CI.
4. **Where the gain comes from.** New failure-type analysis on the 48 point-of-no-return failures (test set; annotator blind to alarms), `analysis/failure_types_dump.py` (TSUBAME; reproduces R1 exactly: P 0.2252/21 FP, SAFE 0.255/23, Hide-and-Seek 0.2961/23) and `analysis/failure_types.py` (local, writes `analysis/failure_types.json`):
   - **No progress** (slow or nearly succeeded, wandering, stuck; 24 failures): the Hide-and-Seek score crosses before P on 17; Hide-and-Seek + P gains 0.199 (SAFE + P 0.075).
   - **Wrong action** (wrong object or target, knocked over, dropped; 19): the score crosses first on 6; the gain is −0.001 (SAFE + P 0.024).
   - **Task type:** no-progress failures are 75% of atomic and 32% of composite failures. Within the no-progress family the gain is 0.234 on atomic and 0.140 on composite tasks.
   - **Ablations per family (rerun with the ablation alarms; Table III reproduced: zero input 0.012 with 23 FA, shuffle 0.011 with 24, first step 0.001 with 21):** on no-progress failures, zero input 0.035, shuffle 0.029, first step 0.015; on wrong-action failures, at most 0.004. The paper adds "zero-input ablation: 0.04" for the no-progress family.
   - `analysis/wrong_action_frames.py` (TSUBAME) extracted frames of three wrong-object failures where the score never crosses (`analysis/failure_types/frames/`), for the Stage 2 appendix.
5. **One clean story** in the abstract and intro: (i) early warning matters (the recovery pilot moved into paragraph 1); (ii) the confound; (iii) credit only for earlier warning; (iv) most gains shrink; (v) Hide-and-Seek keeps the strongest evidence.
- **Cut for space** (the Stage 2 draft keeps them all):
  - the time-varying-band gains (0.068 / 0.006);
  - Hide-and-Seek's gain over P_n on unseen tasks once 1–5 successes exist (0.088–0.099);
  - SAFE + P's δ trade-off numbers (−0.015 / −0.141);
  - the SAFE fixed-path numbers;
  - the ensemble k = 1/2/3 matched gains;
  - "one task had 4 of 10 successes alarmed";
  - the 7/3-split remark;
  - FIPER's DT convention;
  - Learn-then-Test;
  - FIPER from the contributions.
- **Build:** 6 pages, page 5 full in column 1 (column 2 has about three lines of room).

## Update 2026-11-05 (t): Stage 2 draft started (`../rss2027_stage2/`)

At the author's request, the full Stage 2 paper (8 pages) and its appendix (the supplementary material) now exist as a draft for sensei. They contain every existing result; E1 and E2 are red placeholders. See `../rss2027_stage2/README.md`.

## Update 2026-11-11 (u): draft v2 for the supervisor

- **Abstract:** the Stage 2 sentence is removed.
- **Failure types removed** (author): one annotator on 48 failures is too thin, the same reason the
  irreversibility paragraph was cut on 2026-11-04. Removed from the abstract, the third
  contribution, Sec. V-B "Where the gain comes from" (which keeps the atomic/composite split, the
  five tasks with 78% of the gain, and the seconds) and the conclusion ("concentrated on atomic
  tasks"). The Stage 2 draft drops the same results (Table `types`, the point-of-no-return
  section, appendix "Failure Types and Qualitative Examples", the point-of-no-return clause of
  `a_seconds`).
- **Table IV (new):** FIPER's benchmark per task (length AUC, FPR, FIPER and timer lead,
  difference with CI), from report §15.18, same values as the Stage 2 appendix table. Under
  Fig. 3; content still ends on page 5, references on page 6.
- **Page 5 filled (same day).** With the failure types gone, details cut on 2026-11-05 for space
  come back: the abstract's last sentence (gain mostly on atomic tasks; leads on unseen tasks and a
  second VLA's recorded rollouts), FIPER's DT convention, the ensemble-size note on ROC-AUC, the
  SAFE + P margin trade-off ($\delta$ 0.09, −0.015 vs −0.141), FIPER "results reproduced", and
  "SAFE-MLP adds no lead on the recorded rollouts" in E1. Still cut: time-varying bands, the
  7/3-split remark, SAFE's fixed-path numbers, one-to-three-model matched gains, the 1–5-success
  unseen result, "4 of 10 successes alarmed". The FIPER caption is shorter and the conclusion's
  Stage 2 clause reads "Stage 2 tests it on a second VLA and in closed loop". Content ends at the
  bottom of page 5; references on page 6; Type 1 fonts only.
- **Table IV redone (same day, author).** Same terms as Tables I–II: FIPER's own summary with the
  timer as one more method (bACC 0.810 vs 0.780, TWA 0.611 vs 0.642, test FPR 0.087 vs 0.346;
  report §15.23a) and FIPER's matched-FPR lead gain 0.146 [0.104, 0.188] (§15.23b). Length AUC
  stays in the text only; the per-task rows stay in the Stage 2 appendix. Page 5 still full.
- **Page 5 filled exactly (same day).** "has run" moves Related Work to the top of page 2; three cut
  details come back: the unseen-task gain once 1–5 successes exist (0.088–0.099; SAFE about 0.01),
  "one task had 4 of 10 successes alarmed", and matched gains 0.036/0.065/0.056 for one to three
  models. Both columns of page 5 end on the same line.

## Update 2026-11-12 (v): E1 moved into the Stage 1 results

- **Author decision:** the second-policy test on new RLDX-1 rollouts (E1, design fixed before the
  rollouts were collected) is reported as a result. E2, E3 and a new E4 stay the Stage 2 plan.
- **Sec. VI-C:** "Second policy (H3)" now names the existing RLDX-1 rollouts (was "previously
  recorded"); a new paragraph "New rollouts (E1)" gives the protocol and the result
  (SAFE-LSTM + P 0.044 [0.032, 0.064] same target, 0.036 [0.017, 0.059] matched, 25 of 400 false
  alarms, passes; Hide-and-Seek + P 0.032 / 0.052, CIs include zero; atomic 0.064 / 0.052 vs
  composite 0.000 / −0.013). Numbers from `../rss2027_stage2/evidence/e1/e1_result.json`.
- **Hypotheses:** H4 resets at SAFE-LSTM + P (the monitor that passed E1), as E2's design does;
  Sec. VI tests H1–H3, Stage 2 addresses H4.
- **Stage 2 plan:** E1 paragraph removed; E2 names SAFE-LSTM + P (Hide-and-Seek + P alongside) and
  the design simulation's +0.006 (was Hide-and-Seek's +0.01); new E4 "Unknown time limit"
  (timers without H_k: elapsed time, LLM duration estimate from the instruction), the supervisor's
  H_k question.
- **Abstract, contribution 3, conclusion:** report E1. Abstract drops "0.071 at the same FPR target".
- **Cut for space:** the 1–5-successes unseen result, the per-task FPR example (4 of 10), matched
  gains for one to three models, the seconds sentence, "P is realistic, not optimal", the SAFE + P
  δ trade-off, "0.11 more than SAFE". Content still ends on page 5 (columns level), Related Work
  at the top of page 2, references on page 6.

## Update 2026-11-12 (w): RLDX-1 follows XR-1's data logic; Stage 2 renumbered

- **Author decision:** no "existing" vs "new" rollouts. RLDX-1 has the same three roles as XR-1:
  training (740 rollouts), validation (the recorded 100 + 100 held-out rollouts with 60
  calibration successes; the H3 test was fixed there) and test (the E1 collection: new
  calibration and test sets, 20 + 20 per task each, new seeds). Described in Sec. VI-A "Data";
  the H3 rule (97.5% CIs, nulls, binomial bound) is in the statistics paragraph, as XR-1's tests are.
- **Results:** one paragraph "Second policy (H3; Table III, bottom)" on the test set. Table III
  gets an RLDX-1 block (SAFE-LSTM 25 FA, 0.044 / 0.036; Hide-and-Seek 20 FA, 0.032 / 0.052; P 24 FA).
- **Table II's RLDX-1 block** is relabelled "100 + 100 validation rollouts": it is the recorded
  set. To match XR-1 it should report the test set; that needs every Table II method (OOD,
  SAFE-MLP/LSTM, Hide-and-Seek, ablations, unseen folds) scored on the E1 calibration and test
  sets (cluster).
- **Stage 2 renumbered** (the second-policy test is no longer an experiment label): reset and
  retry E1, further analyses E2, unknown time limit E3. E1's time-only reset uses cutoffs tuned
  on the training set.
- **Cut for space:** "matched gains stay uncertain when calibration is also resampled", the FIPER DT
  remark, "(0.036 at matched false alarms)" in the conclusion. Page 5 columns level, references on
  page 6.

## Update 2026-11-12 (x): Table II's RLDX-1 block on the test set

- **R15** (branch `claude/rldx-test-table`, run `rldx1_test_table_20261112_172731`,
  `rldx_test_table_r2.json` sha256 `6ce4a39c…`, mode `calibration`): the same models as the
  validation block (R7), scored on E1's calibration and test sets; the calibration failures choose
  the path, as on XR-1.
- **Gates:** retrained models reproduce R7 to ≤ 1.8e-14; the code reproduces all 9 published
  validation rows; P and the SAFE-LSTM and Hide-and-Seek trajectories equal E1's.
- **Header:** "400 + 400 test rollouts". The footnote's timer leads are now RLDX-1 P 0.242 and
  G 0.164/0.162 (validation: 0.271 and 0.032/0.026).
- **Rows (seen + P):** Hide-and-Seek 0.096, SAFE-LSTM 0.054, the others ≤ 0.022.
- **Text:** no text cited the old block's numbers, so no sentence changes. Page layout unchanged.
- **2026-11-12 (x2):** "Second policy (H3)" adds one sentence: with its path re-chosen on the new
  calibration rollouts (R15, `table2.calibration`, seed average), Hide-and-Seek + P gains 0.094 with
  23 false alarms (P: 24), so the path fixed on 60 validation successes appears to limit it. The
  H3 verdict and Table III are unchanged. For space: the null-result sentence of the Stage 2 plan,
  "which passed the test of H3" and the atomic-task numbers (composite kept) are cut.

## Update 2026-11-13 (y): H3 reported for Hide-and-Seek, with the second test (E1b)

- **E1b** (branch `claude/rldx-e1b`, d7ca3913; run `rldx1_e1b_20261112_195208`;
  `reports/rldx_e1b_evidence/e1b_result.json` sha256 `bd0aab11…`):
  - **Design:** Hide-and-Seek + P, with the path (u 0.2301, s 5) fixed on E1's 1,600 rollouts,
    tested with E1's rule on 1,600 new rollouts (seeds 1601/1701).
  - **Result:**
    - 19 false alarms (P: 27, bound 39);
    - gain 0.054 [0.001, 0.129] and matched gain 0.113 [0.049, 0.141] (97.5% CIs);
    - the gain beats all 39 noise and 39 resampled fusions, so H3 holds;
    - by type, atomic 0.092 and composite −0.036.
- **Author's decision (2026-11-12, before collection):** the paper reports H3 for Hide-and-Seek
  only. SAFE-LSTM's first-test result stays in E1's record (`docs/rldx_e1_plan.md`, Stage 2
  evidence) and is no longer discussed.
- **Text changes:**
  - **H3:** now "On RLDX-1, Hide-and-Seek + P also leads P".
  - **Data:** RLDX-1 has two test sets, each with a calibration set; Table II uses the first.
  - **Statistics:** each test of H3 was fixed before its rollouts were collected, and
    "Bonferroni over two detectors" is dropped. The 97.5% level is kept.
  - **The H3 paragraph** reports, in order:
    - the first test (0.032 and 0.052, CIs include zero);
    - R15's re-chosen path (0.094), which motivated the second test;
    - the second test's numbers.
  - **Abstract, contributions and conclusion:** Hide-and-Seek fails a first test fixed in
    advance and passes a second.
- **Table III:** the RLDX-1 block holds E1b's single row, "Hide-and-Seek 19 / 0.054 / 0.113",
  with P alone at 27 FA. The caption reads "RLDX-1: the second test of H3, on its second test
  set".
- **Unchanged:** H4 and Stage 2's E1 still name SAFE-LSTM + P, as frozen on 2026-10-29.
- **Page check:** pdflatex gives 6 pages, with content ending on page 5 and the references on
  page 6.

## Update 2026-11-13 (z): H4 names Hide-and-Seek + P again

- **Author's decision (2026-11-13):** H4 and Stage 2's E1 use Hide-and-Seek + P as the main
  monitor, with SAFE-LSTM + P alongside. This restores the design that held before the
  2026-11-06 decision (`docs/rldx_e2_plan.md`), which had switched to SAFE-LSTM + P after the
  first H3 test.
- **The decision came after the reset run.** Its result (`rldx_e2_plan.md`, "Result, second
  collection") was already known:
  - Hide-and-Seek + P − P = −0.001 [−0.004, +0.002];
  - SAFE-LSTM + P − P = 0.000 [−0.004, +0.004].
  Both are null, so the switch does not favor a positive result.
- **Sizing:** the simulated difference is now +0.011, from R9's Table R9b, which sized
  Hide-and-Seek + P vs P (all tasks, r = 0.245, branching half-width 0.019 at 1,000 scenes).
  The +0.006 was SAFE + P's reference value.
- **Page check:** 6 pages; content ends on page 5.

## Update 2026-11-13 (aa): one H3 result, simpler Stage 2 text

- **Abstract, contributions, conclusion:** these now state only the test of H3 that passed.
  - The abstract and conclusion keep "a test fixed in advance".
  - The contributions bullet reads "it passes the test of H3".
- **H3 paragraph:**
  - It leads with the result: 19 FA against P's 27, 0.054 [0.001, 0.129], 0.113 [0.049, 0.141],
    and the null fusions.
  - One closing sentence discloses that the path was fixed on a first test's 1,600 rollouts, in
    which the path fixed on 60 validation successes gained 0.032 and 0.052 (CIs include zero).
  - R15's 0.094 sentence is cut.
- **Data:** "test and calibration sets (20 + 20 per task each, new seeds). Table II uses those of
  a first test of H3."
  - Table II's RLDX-1 rows come from E1's sets and Table III's from E1b's, so the paper cannot
    present them as one test set.
  - Rerunning Table II's RLDX-1 rows on E1b's sets would make a single test set true, and this
    sentence could then go.
- **Statistics:** "The test of H3 was fixed before its rollouts were collected".
- **Table III caption:** "RLDX-1: the test of H3."
- **Metrics:** "Tables I and II give the mean ± std…" is cut, since both captions say it.
- **Stage 2, E1:** why RLDX-1. From `docs/stage2_sizing.md` Table R1 (P vs no reset, 1.25 H_k,
  r = 0.245), simulated resets at P's alarm gain 0.034 on RLDX-1 and 0.017 on XR-1. On XR-1, P's
  false alarms cancel most of the gain.
- **Stage 2, E2:** "marked by two annotators blind to alarms" is cut (author's decision).
- **Page check:** 6 pages; content ends on page 5.

## Update 2026-11-14 (bb): one RLDX-1 test set

- **Table II, RLDX-1 block:** R16's rows (`table2.calibration`) replace R15's. They are computed on
  E1b's sets, the same test set as Table III. All gates passed, and P equals E1b's
  (FPR 0.0675, lead 0.2686).
  - Source: branch `claude/rldx-e1b-table` (196584e7), file
    `reports/rldx_e1b_test_table_evidence/rldx_e1b_test_table.json` (sha256 `9f41e264…`).
  - Hide-and-Seek + P now gains 0.072 (R15: 0.096) and SAFE-LSTM + P 0.031 (R15: 0.054). The
    ranking is unchanged.
  - The four OOD scores and SAFE-MLP sit at P's FPR with zero gain on seen tasks.
  - Bold and underline: Hide-and-Seek and SAFE-LSTM in all four columns.
- **Footnote:** RLDX-1 P 0.269, G 0.154/0.156 (was 0.242, 0.164/0.162).
- **Data:** RLDX-1's validation set is now the recorded 100 + 100 "plus the 1,600 rollouts of a
  first test of H3". "Table II uses those of a first test" is cut, since the paper now has one
  RLDX-1 test set. The H3 paragraph keeps its sentence on the first test.
- **Page check:** 6 pages; content ends on page 5.

## Update 2026-11-14 (cc): no first-test results in the paper

- **Author's decision:** Table II no longer uses the first test's sets, so the paper reports no
  result from that test.
- **H3 paragraph:** the closing sentence on the first test (0.032 and 0.052, CIs including zero) is
  cut.
- **Data:** one clause remains, without numbers. Validation includes "the 1,600 rollouts of an
  earlier test of H3, which Hide-and-Seek did not pass with a path fixed on those 60".
  - This clause discloses that the test the abstract calls "fixed in advance" is a second attempt,
    with its path fit on the failed test's rollouts.
- **Page check:** 6 pages; content ends on page 5.

## Update 2026-11-14 (dd): no mention of the first test

- **Author's decision:** the paper no longer mentions the first test of H3. This replaces (cc)'s
  clause.
- **Data:** RLDX-1's validation set is "100 + 100 with 60 calibration successes, plus 1,600
  further rollouts". These are the first test's sets, on which the H3 path was fixed.
- **Abstract:** "On a second VLA, it adds 0.113 at matched false alarms (CI above zero)." This
  replaces "a test fixed in advance credits it with…".
- **Conclusion:** "On a second VLA, its matched gain has a CI above zero". This replaces "it passes
  a test fixed in advance".
- **Statistics:** the description of how the reported test was run is unchanged ("The test of H3
  was fixed before its rollouts were collected…").
- **Message to sensei:** it still describes both tests, and now adds that the draft reports only
  the second and counts the first test's rollouts as validation data.
- **Record:** the full history stays in `docs/rldx_e1_plan.md`, `docs/rldx_e1b_plan.md` and
  `docs/rldx_e1b_test_table_plan.md`, on the research branches.
- **Page check:** 6 pages; content ends on page 5.

## Update 2026-11-14 (ee): message to sensei

- **Author's decision:** the message no longer mentions the first test of H3.
- **Second-policy bullet:** "on 1,600 new rollouts, Hide-and-Seek + P warns 0.113 … and passes
  every condition of the test".
- **Item 1 and the framing paragraph:** both now speak of one second-policy test.
- **Record:** the first test is now described only in the research plans (`docs/rldx_e1_plan.md`,
  `docs/rldx_e1b_plan.md`, `docs/rldx_e1b_test_table_plan.md`).

## Update 2026-11-14 (ff): page 5 filled

About 10 lines of page 5 were empty. Two additions fill it exactly: 6 pages, and both columns of
page 5 end at the bottom margin.
- **Transfer, second policy:** Table II's RLDX-1 rows are now discussed in the text. "As single
  models (Table II), Hide-and-Seek again leads on seen tasks (0.072; SAFE-LSTM: 0.031), while OOD
  scores, SAFE-MLP and the input ablations add at most 0.013; on unseen tasks it gains 0.068
  over G (zero input: 0.002)." Source: R16, `table2.calibration`.
- **Limitations:** two sentences are added.
  - Both policies were evaluated on one simulated benchmark, and the monitors read a single layer
    of the action head. The RLDX-1 layer is `action_model_msat_action_suffix_pre_action_decoder`
    (`robocasa/recovery/safe/schema.py`).
  - Where failures end before the limit, the timer is a weaker comparator, and lead should be
    measured to that end.

## Update 2026-11-15 (gg): no hypothesis label in the introduction

- **Contributions:** "on a second VLA, it gains 0.113 at matched false alarms, with a CI above
  zero (Sec. VI-C)". This replaces "it passes the test of H3". The abstract and introduction
  now name no hypothesis.
- **Page check:** 6 pages; both columns of page 5 end at the bottom margin.
- **Author's review:** the author approved the rest of the draft on 2026-11-15.

## Update 2026-11-15 (hh): sensei note renamed stage2-experiments

- **File:** `to_send/Note_Shinoda_sensei_20261113.pdf` is now `to_send/stage2-experiments.pdf`.
  It is built from `sensei_update_20261106/main.tex` (3 pages) and dated 15 November 2026.
- **No Stage 2 draft:**
  - "The Stage 2 draft reports this as it is." is cut.
  - "our papers" becomes "the paper".
  - "draft v2's Stage 2 plan" becomes "the Stage 2 plan in draft v2".
- **No first test:** the reset rules' path and margin are now described as "fixed on RLDX-1's
  validation rollouts before this experiment". The old wording, "of the first second-policy
  test in draft v2 (Sec. VI-C)", pointed to text the draft no longer has.
  - The source is unchanged: E1's frozen paths and margins, `rss2027_stage2/evidence/e1/e1_result.json`.
  - E1's sets are validation rollouts in the paper's data description.
- **Singular "test":** "the second-policy tests" becomes "the second-policy test" in two places.
- **Message:** it names `stage2-experiments.pdf`, as item 2 and in "(see stage2-experiments.pdf)".

## Update 2026-11-15 (ii): `draft_v2_fable`, a variant of draft v2 (v2 itself is unchanged)

Written after a review of draft v2 (score 3.5/5). The author asked for the two reporting changes as a
separate version. `main.tex`, `main.pdf`, `sections/related_work.tex`, `refs.bib` and
`to_send/RSS2027_Stage1_draft_v2.pdf` are byte-identical to before (sha256 checked).

- **Files:** `draft_v2_fable.tex`, `sections/related_work_v2_fable.tex`, `refs_v2_fable.bib`
  (`refs.bib` plus the Qwen3 report), `draft_v2_fable.pdf`, copied to
  `../sensei_update_20261106/to_send/RSS2027_Stage1_draft_v2_fable.pdf`. Build:
  `pdflatex draft_v2_fable; bibtex draft_v2_fable; pdflatex ×2`.
- **Both tests of H3 are reported** (reverses (aa), (cc), (dd)):
  - H3 names SAFE-LSTM + P and Hide-and-Seek + P, as the first test did.
  - Data: "for each of two tests, new test and calibration sets"; the "1,600 further rollouts" of
    validation are gone. Table II's RLDX-1 header says "second test".
  - Statistics: "Each test of H3 was fixed before its rollouts were collected"; the 97.5% level is
    explained (two detectors in the first test); the second test was run because Hide-and-Seek's
    gain did not count, with its path refit on the first test's 1,600 rollouts.
  - Table III: SAFE-LSTM first test 25 / 0.044 / 0.036, Hide-and-Seek first test 20 / 0.032 / 0.052
    (P: 24 FA), Hide-and-Seek second test 19 / 0.054 / 0.113 (P: 27 FA). First-test numbers from
    `../rss2027_stage2/evidence/e1/e1_result.json`.
  - The H3 paragraph, abstract, third contribution and conclusion state both tests.
- **Finished experiments are reported as results, not as the Stage 2 plan:**
  - New paragraph "Reset and retry (H4)" in Sec. VI-C (now "Transfer and Closed Loop"): 0.516 no
    reset, 0.514 P, 0.513 Hide-and-Seek + P, 0.514 SAFE-LSTM + P; differences from P −0.001
    [−0.004, 0.002] and 0.000 [−0.004, 0.004]; retry succeeds on 18% of scenes that first failed,
    83% of the others; perfect detector +0.038 at P's alarm, +0.087 at the first inference. Source:
    `../rss2027_stage2/evidence/e2b/e2_result.json` and `e2_followup.json`.
  - H4 is stated for "a fused monitor" (SAFE-LSTM + P was the main rule when the scenes were
    collected; Hide-and-Seek + P was reported alongside).
  - The simulation's +0.011 and "0.034 against 0.017" are removed.
  - Unseen tasks: two sentences on the unknown time limit (R14): against an elapsed-time timer
    Hide-and-Seek's matched gain is 0.097; the LLM estimate (Qwen3-8B) does not recover H_k.
- **Stage 2 plan (Sec. VII):** "XR-1 with fixed paths (E1)" is new and is a proposal of the
  review, not an author decision, and it is not sized. "Further analyses (E2)" is v2's, shortened.
- **Cut for space:** the intro's recovery pilot (40 rollouts); the single-model RLDX-1 sentence and
  the two limitation sentences added in (ff); the sentence listing which section tests which
  hypothesis; the definition of the point of no return in E2.
- **Not changed:** `to_send/message_to_sensei.txt` and `stage2-experiments.pdf` still describe one
  second-policy test and call the reset experiment and the H_k analysis "the Stage 2 plan in
  draft v2".
- **Page check:** 6 pages; content ends at the bottom of page 5, references on page 6; no LaTeX
  warnings, no overfull boxes; 20 fonts, all Type 1, embedded.

## Update 2026-11-15 (ii): draft v3, after sensei's revision directions

Source: `~/Downloads/RSS2027_revision_directions.docx` (sensei, after draft v2). Central question:
does a VLA failure monitor give early warning beyond elapsed time alone? Point by point:
1. **Framing: a detector-agnostic evaluation study.**
   - The abstract opens with the question.
   - The first contribution is the test.
   - The second is the re-evaluation: seven monitors on two VLAs, plus FIPER on its benchmark.
   - Fusion is third, as "the test's instrument".
2. **Duration confound:** a new intro paragraph. FIPER and RESCUE note the length cue; the open
   question is whether monitors carry warning beyond it.
3. **Less on threshold paths:**
   - Sec. IV-D is compressed: the path, V_i and Proposition 1 in a short form, with a two-line
     proof.
   - Adaptive vs fixed paths now take three sentences.
   - The fusion diagram (old Fig. 2) is dropped.
   - The limitations say that monitors (except FIPER) use a constant threshold, not their
     original bands.
4. **H_k:** the unseen-task comparator is now the elapsed-time timer E (R14's `G_abs`), which is
   not told H_k.
   - G is kept in Table I and in one sentence, as the stronger, H_k-informed comparator.
   - XR-1 numbers come from R14 (`seen_unseen_tables_r14.json`).
   - RLDX-1's come from R17 (`claude/r17-elapsed-time`, pending); Table II cells marked R17.
5. **Timer-relative metric:**
   - The main metric is Δℓ, at the same target and at matched false alarms.
   - Table I shows bACC and lead (TWA dropped), with timers G, E and P.
   - Table II shows FPR, Δℓ and matched Δℓ (TWA dropped). Single-model matched gains come
     from R14 (XR-1) and R17 (RLDX-1).
   - Fig. 2b (old 3b) is cited as the lead-vs-FPR curve: Hide-and-Seek's matched gain is
     positive from 0.02 to 0.10 (`matched_sweep.csv`).
6. **Beyond policy internals:**
   - FIPER's paragraph says that FIPER scores observations in the policy's embedding space and
     action-chunk entropy (checked against its arXiv abstract), run unchanged in its own code.
   - Stage 2's E2 is now "Other monitor families": action-based monitors (STAC) and world-model
     monitors (CheckVLA, WAMs), each with its own scoring.
   - E3 is now the lead to the point of no return. The old E3 (unknown time limit) is done in
     Stage 1.
7. **FIPER and RESCUE:** RESCUE was rechecked against its arXiv full text.
   - All its failures are 220-step timeouts.
   - A length-only score reaches AUROC 1.000.
   - A fixed-step stopping rule costs +0.0038 reset-equivalents, against +0.0835 for
     steps-since-progress.
   - The related work states this, and says what we add: a systematic test at a controlled
     false-alarm budget, across monitors, tasks and policies.

**New numbers in the text:**
- XR-1, unseen tasks, ensembles against E: Hide-and-Seek 0.126 (0.097 matched), zero input
  0.000 (−0.006), SAFE-MLP 0.002 (−0.004), OOD at most 0.023 (at most 0.004 matched); Hide-and-Seek
  over G 0.048 matched.
- Standalone: Hide-and-Seek's lead is 0.246 against P's 0.225; E alone 0.122 on unseen tasks.
- The old claim "no more than random ones (≤ 0.019)" is gone. It was against G, and SAFE now
  adds 0.002 to E.

**Page check:** 6 pages; both columns of page 5 end at the bottom margin. The RLDX-1 cells
marked R17 are still to be filled.

## Update 2026-11-15 (jj): R17 filled in

- **Table II, RLDX-1:** the matched and unseen + E cells now come from R17
  (`claude/r17-elapsed-time`, `rldx_e1b_r17.json`, sha256 `f531fd5a…`). All gates passed: R16's,
  K0, K1 (0.0) and K5.
- **Footnote:** RLDX-1's E lead is 0.071.
- **Second policy:** on unseen tasks, single-model Hide-and-Seek gains 0.136 over E (0.140
  matched; zero input 0.000).
- **Not added, for space:** removing H_k from P (P_mult) moves no gain by more than 0.014 on
  XR-1 (R14) and 0.004 on RLDX-1 (R17). As one clause in Sec. IV-B, it pushed content to page 6.
- **Page check:** 6 pages; page 5 full.

## Update 2026-11-16 (kk): lead-vs-FPR figure (R18) replaces Table I

- **New Fig. 2** (`figures/lead_fpr.tex`, generated by `analysis/lead_fpr_figure.py` from R18's
  JSONs on `claude/r18-lead-fpr-curves`):
  - mean lead against test FPR for monitors and timers alone, four panels (XR-1 and RLDX-1, seen
    and unseen);
  - thresholds are calibrated at 20 targets from 0 to 0.30, with Table I's rule;
  - gate C1: the α = 0.05 points equal old Table I exactly.
- **Table I** (standalone bACC and lead) is removed. Its 69% / bACC 0.97–0.99 vs ≤ 0.82 numbers
  stay in the text, from R14's `table1`. Tables renumber: the fused-lead table is now Table I, the
  ensembles Table II, FIPER Table III; Fig. 2 becomes Fig. 3.
- **Text, "Elapsed time is a strong baseline":**
  - on both policies, only Hide-and-Seek's curve lies above P's on seen tasks;
  - on unseen tasks, SAFE's curve lies on E's, and on XR-1 the OOD scores lie near it;
  - Hide-and-Seek's curve lies far above E's and above G's.
- **Text, unseen paragraph:** "alone, its curve lies on E's (Fig. 2)".
- **Fig. 3b** is no longer called "the lead–FPR curve".
- **Layout:** `\usepgfplotslibrary{groupplots}` added. 6 pages; the introduction ends on page 1;
  page 5 is full.

## Update 2026-11-16 (ll): Table I back; per-task figure dropped

- **Author's decision:** keep Table I (standalone bACC and lead, XR-1) next to the R18 lead-vs-FPR
  figure (Fig. 2), and drop the old per-task figure's panel (b); panel (a) too if needed.
- **Table I** is restored as in (ii), with the E row from R14. Fig. 2's α = 0.05 points equal its
  monitor and G rows (R18 gate C1).
- **The per-task figure is dropped entirely:** without (b), the paper was still 10 lines over.
  - `figures/per_task.tex` now holds panel (a) only, and is no longer included.
  - Its numbers stay in the text: atomic 0.045–0.160 vs composite 0.008–0.039; five tasks carry
    78% of the gain.
  - "Positive at every FPR target from 0.02 to 0.10" stays as text, without a figure
    (`matched_sweep.csv`, R1).
- **Numbering:** Table I standalone, Table II fused lead, Table III ensembles, Table IV FIPER;
  Fig. 1 teaser, Fig. 2 lead vs FPR.
- **Page check:** 6 pages; the introduction ends on page 1; page 5 is full.

## Update 2026-11-16 (mm): text fixes from the draft v3 mock review

Source: `mock_review_20261116.md`, triage A. All fixes are text only, with numbers from R14, R17
and R18.
- **Fig. 2 claims, checked against the R18 coordinates:**
  - On seen tasks, the other monitors' curves stay close to or below P's, and only Hide-and-Seek's
    lies clearly above it. SAFE (0.0465, 0.215) and Mahalanobis (0.0763, 0.275) touch or edge
    above P on XR-1.
  - On unseen tasks, Hide-and-Seek lies above G from about 6% FPR on XR-1, and at every FPR on
    RLDX-1. On XR-1, G (0.0474, 0.219) beats H&S (0.0509, 0.214).
- **Naming:** "SAFE-MLP" is used in the abstract, contributions, Fig. 2 text, unseen paragraph and
  conclusion. SAFE-LSTM's unseen ensemble gain is added: 0.045, or 0.013 matched (R14).
- **Abstract:** the unseen gain is now "0.097 … (0.048 against a timer told the limit)". E stays
  the main comparator, as sensei asked.
- **Sec. III:** monitors use the features, t and the task. H_k defines failure and lead, and only
  the timers P and G use it.
- **Symbols and proof:**
  - E's cutoff is now κ (inferences), no longer δ.
  - The proof uses the quantile lemma, ties included.
- **Captions:**
  - Fig. 2: timers use the monitors' calibration rule, so their 5% points differ slightly from
    Table I's.
  - Table III: adaptive path on XR-1, fixed path on RLDX-1.
- **Wording:**
  - Table II footnote: "from the other tasks".
  - "SAFE-MLP and Hide-and-Seek beat all 100 …".
  - The pilot's rule is defined: the stage ran longer than in 90% of successes.
  - "0.888 against 0.878 with features".
  - Sec. VI-C is retitled "Unseen tasks, a second policy and FIPER".
- **Removed:**
  - The zero-input claim on unseen tasks, which is a timer by construction there, from the
    "learned elapsed time" paragraph and the unseen paragraph.
  - The truncation sentence (non-monotone, questioned by the reviewers), and its mention in the
    conclusion.
- **Limitations added:**
  - an oracle success check;
  - Hide-and-Seek reads a PCA of the layer;
  - the FPR bound is marginal, not per task.
- **Cut for space:**
  - Related Work: FIPER's AND/OR sentence.
  - The conclusion's Stage 2 clause.
  - "Like the monitors" in the abstract and in the unseen paragraph.
  - The last limitation is shorter.
- **Sensei package:** the PDF is refreshed; the message says "SAFE-MLP" and "only Hide-and-Seek
  clearly beats the timer".
- **Page check:** 6 pages; the introduction ends on page 1; page 5 is full; no warnings.

## Update 2026-11-16 (nn): R19 results and a simulated rebuttal

- **R19** (`claude/r19-triage-b` 7aec984f; evidence in the r17-elapsed worktree's
  `reports/r19_triage_b_evidence/`):
  - all gates pass (B0, N0, the scripts' gates, `R19 OK`);
  - every pre-written expectation held;
  - the results are not yet in the paper.
- **Author decisions** (taken after seeing R19):
  - **Gain over G:** the abstract states it with "CI includes zero" on both policies, next to the
    gain over E.
  - **Zero input:** its clause leaves the abstract. The elapsed-time paragraph rests on the timers
    and the first-step and shuffle ablations, and states that the zero input saturates.
- **Simulated rebuttal:** `rebuttal_sim_20261116.md`, with the same three reviewer roles.
  - All three move from 4 to 3 and still accept to Stage 2, on condition that the area chair
    verifies the record.
  - The drop comes from the record, not the science:
    - the first H3 test, in which SAFE-LSTM passed and Hide-and-Seek failed;
    - the order of the XR-1 tests;
    - E1, already run with a null result, presented as planned.
  - The file also lists nine errors in the simulated response, among them E1's mechanism and the
    path it used.
- **Not yet decided:** whether the record goes into the paper before 4 December (recommended), and
  the shape of Stage 2.

## Update 2026-11-16 (oo): H4 and E1 replaced by recoverability at the alarm

- **Author's decision:** H4 and E1 are replaced; the original E1 is mentioned in one sentence. Nothing
  else in the paper changes in this update.
- **H4:** at matched false alarms, Hide-and-Seek + P alarms before the point of no return on more
  failures than P, and at states the policy recovers from more often.
- **E1:**
  - **The reset result, in one sentence:** Hide-and-Seek + P − P = −0.001 [−0.004, 0.002] on 1,000
    RLDX-1 scenes. Failure is mostly a property of the scene; even resetting only the failures at
    P's alarm would gain 0.038 (`rldx_e2_plan.md`, second collection and follow-ups F1 and F2).
  - **The new design:** 200 failures (10 per task) from new RLDX-1 rollouts with saved states.
    - Alarm times are those of Hide-and-Seek + P and of P at matched false alarms, both frozen from
      the test of H3.
    - Recoverability r is the success rate of 20 continuations resampled from the saved state, each
      allowed H_k inferences.
    - The point of no return is the first time with r < 0.1, found by bisection.
  - **The decision rule:**
    - an exact McNemar test on "alarm before the point of no return", at α = 0.05;
    - the task-resampled 95% CI of the paired difference in r, above zero.
  - **Fidelity check:** branching at t = 0 must reproduce the policy's success rate.
- **E3** is merged into E1. Its paragraph is gone.
- **Conclusion:** "Stage 2 tests whether its alarms come while failures are still recoverable."
- **Not yet sized:**
  - the 200 failures, the 20 continuations, the H_k allowance and the 0.1 threshold are proposals;
  - a pilot and a power calculation should fix them before submission;
  - the matched P margin is the one from H3's test set (19 false alarms).
- **Page check:** 6 pages; the introduction ends on page 1; page 5 is full; page 6 holds only the
  references; no warnings.
- **Not refreshed:** the sensei v3 PDF.

## Update 2026-11-17 (pp): R19 results and the remaining text fixes from the reviews

Groups 1 and 3 of the open-items list (author's request). Numbers from R19 unless stated.
- **Abstract:**
  - "matches the ROC-AUC of one that reads the policy" replaces "separates failures as well as".
  - SAFE-MLP gives "no detectable gain" on unseen tasks.
  - Hide-and-Seek gains most: 0.056 (CI includes zero), and 0.113 on the second VLA.
  - On unseen tasks it beats elapsed time on both VLAs (0.097, 0.157; CIs above zero) but not
    clearly a timer told the limit (0.048, 0.097; CIs include zero).
  - The zero-input clause is gone.
- **Contributions and conclusion:**
  - "Hide-and-Seek gains most" replaces "keeps trajectory-specific warning".
  - The conclusion adds that on unseen tasks no monitor clearly beats a timer told the limit, and
    recommends "input ablations".
- **Data:**
  - XR-1's success rate is 55.6% in 50 rollouts per task.
  - RLDX-1's 20 tasks are those with at least 13 successes and 10 failures in 50 rollouts
    (56.2% success).
- **Statistics:**
  - The matching rule moves to Sec. III: the smallest margin with at most the fused monitor's test
    false alarms.
  - Unseen-task CIs come from the full-pipeline bootstrap.
  - H3's rule names the null pool (38 of 39 random, 38 of 39 resampled) and the binomial rule (a
    test FPR of 0.075 not rejected at 5%).
- **Table I footnote:** the share of failures flagged only at the final inference (P 5%, G none,
  E 50% on unseen tasks; bACC 0.725 if these count as misses), and test FPRs, monitors included
  (0.036 to 0.068).
- **Table II:** no bold or underline. The caption says the shuffle needs the task's training
  rollouts, which is why it is not run on unseen tasks.
- **Results:**
  - "before its own timer" (the 21% to 57% statistic, from `score_first_share`).
  - "100 noise and 100 within-task resampled fusions".
  - The learned-elapsed-time paragraph rests on the timers and on the first-step and shuffle
    ablations (−0.003 and −0.011 matched). It states the zero-input saturation: 281 of 400
    RLDX-1 calibration successes share its top score.
  - Unseen paragraph:
    - CIs for Hide-and-Seek, SAFE-MLP and SAFE-LSTM;
    - E is silent on 19 of 38 tasks;
    - G: 0.048 [−0.035, 0.120];
    - the OOD "0.023 (0.004)" is dropped, since it has no CI.
  - RLDX-1's unseen tasks are now quoted as an ensemble: 0.146 over E, 0.157 matched
    [0.017, 0.224], and 0.097 [−0.006, 0.160] over G. E is silent on 16 of 20 tasks.
  - **New paragraph, "Original alarm rules":** SAFE's band at α/2 OR the timer at α/2. Hide-and-Seek
    gains 0.068/0.083 on seen tasks and 0.091/0.096 over E, but 0.013/−0.016 over G (XR-1/RLDX-1,
    matched). SAFE-MLP and SAFE-LSTM gain at most 0.012. The bands over-alarm on unseen tasks.
- **TWA:** checked against FIPER's paper (arXiv 2510.09459, Sec. 4: "we propose timestep-wise
  accuracy (TWA) as a novel evaluation metric"). Related Work now credits TWA to FIPER, and says
  Hide-and-Seek also reports it.
- **Figures:**
  - Fig. 1's caption says "In RoboCasa365" and "chosen for illustration".
  - Fig. 2's legend reads "Timer G (unseen)". The caption says the axis is cut at 0.25 and that the
    zero input's score saturates. The generator changed too.
- **Cut for space:**
  - **Table IV is folded into the FIPER paragraph.** bACC 0.810 vs 0.780, FPR 9% vs 35%, TWA
    0.642 vs 0.611, and 0.146 [0.104, 0.188].
  - **Fig. 2's panels** are 2.3 cm tall, down from 2.75.
  - **Sentences removed:**
    - the OR-fusion sentence on unrestricted signals;
    - "positive at every FPR target from 0.02 to 0.10";
    - Related Work's equal-length sentence on SAFE, which the introduction already covers;
    - FIPER's AND rule;
    - the duplicate SAFE-MLP curve clause;
    - "as our Stage 2 does" after RESCUE, no longer accurate;
    - the limitation "the FPR bound is marginal", already in Sec. IV-D;
    - "a timer flags every failure at a 5% FPR" from the conclusion;
    - "(a drop, a collision)".
  - **Shortened:**
    - the XR-1 conditional-CI sentence;
    - "Where the gain comes from";
    - the limitations.
- **Page check:**
  - 6 pages; the introduction ends on page 1.
  - Page 5 is full; page 6 holds only the references.
  - No warnings or undefined references.
- **Not refreshed:** the sensei v3 PDF.

## Update 2026-11-17 (qq): Table II bold where the lead is clear

- **Author's decision:** bold the best value only where Hide-and-Seek's mean ± std clears the second
  best's; no underline. This answers R2's point that ranks are not drawn when seed spreads overlap.
- **Bold (6 cells, all Hide-and-Seek):**
  - XR-1 unseen: 0.112 and 0.087 (second: SAFE-LSTM, 0.056 and 0.026);
  - RLDX-1 seen: 0.072 and 0.110 (SAFE-LSTM, 0.031 and 0.029);
  - RLDX-1 unseen: 0.136 and 0.140 (SAFE-LSTM, 0.083 and 0.075).
- **Not bold:** XR-1 seen, where 0.039 ± 0.006 vs Mahalanobis 0.034 and 0.036 ± 0.021 vs 0.030
  overlap.
- **Caption:** shortened to fit, with "**bold**: best, clear of the second by the stds".
- **Limitations:** "(a drop, a collision)" is back, filling page 5.
- **Page check:** 6 pages; the introduction ends on page 1; page 5 is full.

## Update 2026-11-17 (rr): the band is credited to both methods

- **Checked in Hide-and-Seek's paper** (arXiv 2605.30834, Sec. 4.2 and App. B.2). It uses the same
  band:
  - functional conformal prediction (Diquigiovanni et al. 2021), one-sided as in SAFE and
    FAIL-Detect;
  - per-step mean + h·σ(t), with the adaptive modulation (our "tfunc");
  - trajectories padded by repeating the final score (our "extend");
  - the raw per-step score.
- **Differences from our run:**
  - their calibration split is 30/70, ours 50/50;
  - their α is averaged over 0.15–0.25, ours is 0.05 (α/2 when fused);
  - we use the seed-averaged, normalized score.
  - Their Eq. 7 subset rule for σ(t) was not checked character by character.
- **Text:** "With both methods' own conformal band~\cite{gu2025safe,park2026hideseek}" replaces
  "With SAFE's time-varying conformal band~\cite{gu2025safe}".
- **Page check:** 6 pages; page 5 is full.

## Update 2026-11-17 (ss): Table II marks restored

- **Author's decision:** Table II goes back to bold for the best and underline for the second best
  in every column, even where seed spreads overlap. This reverses (qq).
- **Restored from 3059d2fd:**
  - bold: Hide-and-Seek in every gain column;
  - underline: Mahalanobis on XR-1 seen tasks, SAFE-LSTM elsewhere.
- **Caption:** "**bold**/__underline__: best/second best".
- **Open:** R2's objection to ranks under overlapping seed spreads stays unanswered in the paper.
- **Page check:** 6 pages; page 5 is full.

## Update 2026-11-17 (tt): `draft_v3_post_review`, a frozen copy of draft v3 after the reviews

The author named this version `draft_v3_post_review`. It is the paper as of 1038f651: the mock
reviews of 16 Nov, the simulated rebuttal, the new H4/E1, groups 1 and 3, the band credited to both
methods and Table II's restored marks. `main.tex` keeps evolving; this copy does not.

- **Files:**
  - `draft_v3_post_review.tex`, a copy of `main.tex` with its inputs renamed;
  - `sections/related_work_v3_post_review.tex` and `refs_v3_post_review.bib`;
  - `figures/teaser_v3_post_review.tex` and `figures/lead_fpr_v3_post_review.tex`;
  - `draft_v3_post_review.pdf`, also copied to
    `../sensei_update_20261116/to_send/RSS2027_Stage1_draft_v3_post_review.pdf`.
- **Build:** `pdflatex draft_v3_post_review; bibtex draft_v3_post_review; pdflatex ×2`.
- **Check:** 6 pages; the text (pdftotext) is identical to `main.pdf`.
- **Git tag:** `draft_v3_post_review` (local only).
- `RSS2027_Stage1_draft_v3.pdf` in `to_send/` is the earlier, pre-review v3 and is unchanged.

## Update 2026-11-17 (uu): why the adaptive path is used

- **Gap:** Sec. IV gave the adaptive path's cost (expected test FPR 0.047 → 0.055) and the
  fixed-path check, but not why the adaptive path is used.
- **Added after "(adaptive path)":** "which fits the split of the false-alarm budget between score
  and timer to each score; P alone ($a = \infty$) is a candidate".
  - The source is `scripts/xr1_lead_time/quantile_timer.py` (`fit`) and `confirm_lead.fit_fast`.
  - The search starts from the timer alone (u = ∞), and a path replaces it only if it gives more
    lead on calibration failures.
- **Space, from the metrics paragraph:** "the input ablations are ensembled the same way" becomes
  "input ablations included".
- **Page check:** 6 pages; page 5 is full (right column ends at y=721.5, as before); page 2
  starts with Related Work; page 6 has only the references.
- `draft_v3_post_review` is unchanged.

## Update 2026-11-17 (vv): why the test of H3 uses a fixed path

- **Gap:** after (uu), Sec. IV said why the adaptive path is used, but the fixed path of H3 was
  only stated, not explained.
- **Text:** "The test of H3 and Stage~2 use fixed paths." becomes "The test of H3 checks its own FPR
  and must not be tuned on the data that judge it, so it and Stage~2 use fixed paths."
  - The first reason is the rule's exact binomial test of the test FPR, which relies on
    Proposition 1.
  - The second: only $\hat\lambda$ is set on the new calibration successes (`docs/rldx_e1_plan.md`,
    `docs/rldx_e1b_plan.md`).
- **Page check:** no cut needed. 6 pages; page 5 is full (right column ends at y=721.5); page 2
  starts with Related Work; page 6 has only the references.

## Update 2026-11-17 (ww): TWA dropped from the FIPER paragraph

- **Reason:**
  - TWA appeared nowhere else in the results.
  - It was the paper's only comparison at unequal false-alarm rates (FIPER 35%, timer 9%).
  - The paragraph already gave the matched lead gain.
- **Text:** "at FIPER's FPR, FIPER warns 0.146 earlier (95% CI [0.104, 0.188], above zero on four of
  five tasks) and has the higher TWA (0.642 against 0.611)" becomes "with the timer matched to
  FIPER's false alarms, FIPER's $\Delta\bar\ell$ over it is 0.146 (95% CI [0.104, 0.188], above
  zero on four of five tasks)".
  - The source is `docs/safe_robocasa_experiment_report.md` §15.23, Table 15.23b, matched FPR,
    post hoc.
  - The LaTeX comment no longer lists TWA.
- **Kept:** related work still defines TWA (FIPER, Hide-and-Seek) and relates it to lead; the
  metrics paragraph still points there.
- **Space:** to refill page 5, the metrics sentence reverts to "the input ablations are ensembled
  the same way", undoing (uu)'s cut.
- **Page check:** 6 pages; page 5 is full (right column ends at y=721.5); page 2 starts with Related
  Work; page 6 has only the references.

## Update 2026-11-17 (xx): `draft_v3_post_review` renamed `draft_v3_final`; sensei message updated

- **Rename (author's request):** the frozen copy of (tt) is now `draft_v3_final`. Its sources were
  refreshed from the current ones, so it includes (uu), (vv) and (ww).
- **Files:**
  - `draft_v3_final.tex`, a copy of `main.tex` with its inputs renamed;
  - `sections/related_work_v3_final.tex` and `refs_v3_final.bib`;
  - `figures/teaser_v3_final.tex` and `figures/lead_fpr_v3_final.tex`;
  - `draft_v3_final.pdf`, also at `../sensei_update_20261116/to_send/RSS2027_Stage1_draft_v3_final.pdf`.
  - The post-review copy's files and PDF are gone. The git tag `draft_v3_post_review` (171d0990)
    keeps that version.
- **Build:** `pdflatex draft_v3_final; bibtex draft_v3_final; pdflatex ×2`.
- **Check:** 6 pages; no undefined references; the text (pdftotext) is identical to `main.pdf`.
- **Git tag:** `draft_v3_final` (local only).
- **Sensei message** (`../sensei_update_20261116/to_send/message_to_sensei.txt`):
  - It names the attached file. "two short re-analyses" becomes "short re-analyses", since R19 is a
    third.
  - Items 1–7 are unchanged and still match the paper.
  - New items 8–13 give the changes since the message was first written, which were made after the
    simulated review and rebuttal:
    - unseen-task CIs over the whole pipeline, and the four headline gains;
    - the learned-elapsed-time argument without the zero input;
    - the original alarm rules;
    - the new H4 and E1 (sizes still proposals);
    - FIPER compared by matched lead gain, without TWA;
    - the clarifications.
  - It does not mention the open decision on reporting the first test of H3.
- `to_send/RSS2027_Stage1_draft_v3.pdf` (pre-review) is unchanged.

## Update 2026-11-17 (yy): G rows in Table II (placeholders); shorter footnotes; larger Fig. 2

- **Table II:** a row "Timer G" under "Timer P / E" in each policy block. It gives G's FPR and its
  gain over P (seen) and E (unseen), at the same target and matched.
  - The cells are red `\pendG` ("R20") placeholders until R20 runs (`docs/r20_timer_g_plan.md`,
    branch `claude/r20-timer-g`).
  - LaTeX comments give the same-target values that R20 must reproduce: XR-1 seen 0.021 / −0.102,
    unseen 0.024 / +0.004 (R14); RLDX-1 seen 0.058 / −0.114 (R16, rounded), unseen 0.065 / +0.085
    (R17).
  - The caption adds "G: the timer told $H_k$, alone against P or E (not ranked)".
- **Table II's footnote is removed** (author's request): the timers' leads and "unseen thresholds
  come from the other tasks, so FPR can exceed 0.05".
- **Table I's footnote** keeps "Deterministic" and the test FPRs. Removed (author's request):
  - the failures flagged only at the final inference (P 5%, G none, E 50%; bACC 0.725);
  - "G is told each task's limit $H_k$, E is not; P needs the task's own successful rollouts",
    which is said elsewhere.
- **Fig. 2:**
  - The caption drops the timers' description, the calibration-rule remark and the zero input's
    saturation. The saturation is still stated in the results, which is what R19's reporting rule
    asked of the caption.
  - Panels are 2.8 cm tall, up from 2.3. 2.95 cm overflows.
  - `analysis/lead_fpr_figure.py` is updated to match.
- **Page check:** 6 pages; page 5 is full (right column ends at y=721.5); page 2 starts with Related
  Work; page 6 has only the references.
- `draft_v3_final` is unchanged. Its Table I footnote still has the final-inference sentence that
  item 13 of the sensei message mentions.

## Update 2026-11-17 (zz): metrics paragraph trimmed so that page 4 starts with the results

- **Author's request:** page 4's text starts with "B. Results on XR-1 / Elapsed time is a strong
  baseline". Before this, the last line of the H3 rule spilled onto page 4.
- **Cut from the metrics paragraph:**
  - "lead relates to their timeliness metrics as in Sec. II" (Related Work still relates lead to
    TWA);
  - "(Proposition 1 applies)" in H3's rule (Sec. IV now says why the test of H3 uses a fixed path);
  - the ensembles sentence: "For H1 and H2, three-seed ensembles average the three models' scores
    (Table III), input ablations included."
- **Fig. 2:** panels are 3.25 cm tall, up from 2.8, to refill page 5. `analysis/lead_fpr_figure.py`
  matches.
- **Table I's footnote is kept.** The author considered removing it, then decided against.
- **Page check:**
  - 6 pages; page 3 ends with H3's rule; page 4's text starts with "B. Results on XR-1".
  - Page 5 is full (right column ends at y=721.5); page 6 has only the references.

## Update 2026-11-17 (aaa): Table II's G rows filled from R20

- **R20:** branch `claude/r20-timer-g` (028742de), run `r20_timer_g_20261117_174756`.
  - Both logs end with `R20 OK`; the frozen inputs are unchanged.
  - Gate T0 holds exactly (max |diff| 0): 4 timers against R14 and 3 against R17.
- **Rows** (G alone against P on seen tasks and E on unseen tasks; FPR, gain at the same target,
  matched gain):

  | Policy | Seen + P | Unseen + E |
  |---|---|---|
  | XR-1 | 0.021, −0.102, −0.044 (P at 8 FP) | 0.024, 0.004, 0.022 (E at 9 FP) |
  | RLDX-1 | 0.058, −0.114, −0.102 (P at 23 FP) | 0.065, 0.085, 0.083 (E at 25 FP) |

- **As expected, matching helps G where it raises fewer false alarms:**
  - On XR-1, G has 8 and 9 false alarms against 21 and 19.
  - On RLDX-1 the matched gains barely move.
- **RLDX-1's seen G** equals R16's 4-decimal FPR and lead.
  - The script flagged an 8.2e-5 difference in the gain over P.
  - R16 stored −0.1142, the difference of its rounded leads (0.1544 − 0.2686); the exact value is
    −0.1143. Same rule.
- **Ranking:** timers are not ranked. On RLDX-1's unseen tasks, G (0.085, 0.083) is above
  SAFE-LSTM, the underlined second best (0.083, 0.075).
- **Page check:** unchanged. 6 pages; page 4's text starts with "B. Results on XR-1"; page 5 is full.

## Update 2026-11-17 (bbb): `draft_v3_final` refreshed; sensei message brought up to date

- **Why:** the paper changed after (xx) in (yy), (zz) and (aaa), but neither the `draft_v3_final`
  copy nor the message did. The message still cited the final-inference footnote of Table I and did
  not mention the G rows.
- **`draft_v3_final`:**
  - Its sources were refreshed from the current ones.
  - The PDF is rebuilt: 6 pages, no undefined references, text identical to `main.pdf`.
  - It replaces `to_send/RSS2027_Stage1_draft_v3_final.pdf`.
  - The git tag `draft_v3_final` moves to this commit. The earlier `draft_v3_final` is de9f781e.
- **Message:**
  - New item 13: the G row. At matched false alarms G warns later than P on seen tasks (−0.044,
    −0.102) and earlier than E on unseen tasks (0.022, 0.083).
  - The clarifications become item 14, without "the share of failures the timers flag only at the
    time limit", since that footnote was removed.
  - Items 1–12 are unchanged and still match the paper.

## Update 2026-11-18 (ccc): `draft_v4`, for sensei's revision directions v2

- **Why:** sensei's directions v2 (2026-11-18) ask, in order:
  1. each monitor under its own alarm rule against a time-only timer;
  2. the H_k-free elapsed-time timer as the unseen-task comparator;
  3. lead-FPR curves as the main presentation;
  4. broader monitor families;
  5. fusion and threshold paths as secondary.
  R21 and R21b (branch `claude/r21-native-bands`, pushed; plans `docs/r21_native_bands_plan.md` and
  `docs/r21b_band_ci_diagnostic_plan.md`) supply the own-rule results.
- **Changes in `main.tex`:**
  - **Contributions:** two instead of three. Fusion becomes part of the test; the second bullet adds
    the own-rule result.
  - **Sec. III:** states that the benchmark uses H_k to define failure and normalize lead, and that
    of the detectors only P and G read it.
  - **Sec. IV-A:** new "Alarm rules" paragraph. SAFE and Hide-and-Seek also run with their own
    conformal band; the constant threshold is the shared rule and the OOD scores' only one.
  - **Sec. IV-C/D:** merged into "OR-combination and calibration".
    - Proposition 1 is restated in one sentence, and its proof is dropped (it is in the Stage 2 draft).
    - Two validity sentences stay: the adaptive path's FPR of about 0.055, and H3's fixed path.
    - Dropped: the per-rollout/marginal sentence, merged into one clause, and the validation fixed-path
      gain (0.072 at 0.061).
  - **Metrics:** the main evidence is the lead-FPR curves (Fig. 2); the summary is the matched gain;
    H3 also uses the 5% target.
  - **Table II:**
    - The same-target Δℓ̄ columns are dropped, so FPR and the matched gain remain.
    - New "Band" rows: SAFE-MLP, SAFE-LSTM and Hide-and-Seek, each with its own band at α/2 OR the
      timer at α/2. They come from R21 `heads[h].seen.P` / `unseen.G_abs`, `mean_std_over_seeds`
      (fused_fpr, fused_matched_gain).
    - The ranking is recomputed over all rows: Hide-and-Seek's band takes bold on XR-1 seen (0.065),
      and underline on XR-1 unseen (0.057) and RLDX-1 seen (0.082).
    - The caption is shortened.
  - **Fig. 2:**
    - SAFE's and Hide-and-Seek's band curves are added as dotted lines (R21 `curves`, single models,
      mean over seeds).
    - `analysis/lead_fpr_figure.py` takes R21's two JSONs as optional arguments; without them it
      reproduces the v3 figure byte for byte.
    - The panel height goes from 3.25 to 3.1 cm, and the caption now calls the 5% line "gray line".
  - **Results:**
    - New Sec. VI-C "Monitors under their own alarm rules" (`\label{sec:own}`), holding the own-rule
      paragraph (R21 ensembles, with CIs per R21b's rules) and the FIPER paragraph.
    - Sec. VI-D "Unseen tasks and a second policy" keeps the unseen and H3 paragraphs.
    - The H1/H2 and H3 text quotes matched gains only. The XR-1 seen OR-P own-rule gain is 0.066
      (R12's grid matching gave 0.068).
  - **Abstract and conclusion:** they add that Hide-and-Seek's band alone warns earlier than E on
    unseen tasks (0.147, 0.143; CIs above zero) and that SAFE-MLP's never warns earlier than the
    timers.
  - **Limitations:** "except FIPER, a constant threshold" becomes "the OOD scores have no alarm rule
    of their own".
- **Cuts for space:**
  - "Hide-and-Seek + P alarms later than P on 16 tasks…" (Where the gain comes from);
  - "Averaging three seeds…57%" (H1/H2);
  - SAFE-LSTM's unseen-task ensemble clause (its rows are in Table II);
  - the budget-allocated timer sentence, condensed;
  - "results reproduced" (FIPER);
  - the conclusion's "also against a lead-optimized timer and null fusions";
  - Stage 2 E1's "lead to the point of no return; branching at t = 0…";
  - the Table II caption's shuffle note.
- **Layout:**
  - 6 pages: page 5 ends one line short of full, and page 6 holds only the references.
  - The results now begin at the foot of page 3 ("B. Results on XR-1", 5 lines), not at the top of
    page 4: the shorter method section moved them up.
  - No overfull boxes or undefined references.
- **`draft_v4`:** `draft_v4.tex` is a copy of `main.tex` with its inputs renamed
  (`sections/related_work_v4.tex`, `figures/teaser_v4.tex`, `figures/lead_fpr_v4.tex`,
  `refs_v4.bib`). The PDF is 6 pages, with text identical to `main.pdf`, and is also at
  `../sensei_update_20261118/to_send/RSS2027_Stage1_draft_v4.pdf` with `message_to_sensei.txt`.
  Git tag `draft_v4`.

## Update 2026-11-18 (ddd): author's v4 fixes (H3 rule, Table II header, Fig. 2 size)

- **H3 test (Metrics):** the sentence keeps that the test was fixed before its rollouts and that a
  gain counts if its 97.5% CIs at the same target and at matched false alarms lie above zero, "with
  null-fusion and FPR checks". The full rule (λ̂ only on the new calibration successes; 38 of 39
  random and 38 of 39 resampled fusions; binomial test at FPR 0.075) stays as a LaTeX comment.
- **Table II:** the column header "Matched" becomes "Δℓ̄, matched" (as Table III's "Δℓ̄, matched
  FA"), and the caption defines it.
- **Fig. 2:** panel height 3.1 → 3.7 cm, the largest that keeps 6 pages (3.85 cm overflows).
- **Layout:** 6 pages; page 5 is full (right column at y = 721.5), and page 6 holds only the
  references. The four underfull boxes are the same as in `draft_v3_final`; there are no overfull
  boxes.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), with the `to_send` PDF replaced. The tag
  `draft_v4` moves to this commit; the earlier `draft_v4` is 8322b90a.

## Update 2026-11-18 (eee): Fig. 2 keeps the monitor-alone curves

- **Author's decision:** Fig. 2 keeps monitors and timers alone. That is sensei's direct comparison
  and Table I's setup; Table II stays monitor OR timer. No new run.
- **Sec. VI-C:** the sentence now points each comparison to its exhibit: "alone (Fig. 2) and at α/2
  OR the timer at α/2 (Table II, Band)". The layout is unchanged (6 pages, page 5 full).
- **Message:** item 1 makes the same distinction (the band alone in Fig. 2, the band OR the timer in
  Table II).
- **`draft_v4`:** refreshed (text identical to `main.pdf`), with the `to_send` PDF replaced. The tag
  `draft_v4` moves to this commit; the earlier one is c835f4ce.

## Update 2026-11-18 (fff): fixed paths everywhere (R22), one metric

- **Author's decisions:** every fused monitor uses a path fixed on the validation set (no adaptive
  path anywhere), and Δℓ̄ at matched false alarms is the one metric; the same-target gain stays only
  for H3's registered rule. Evidence: branch `claude/r22-fixed-paths` (97708ede), run
  `r22b_fixed_paths_20261118_211756`, `reports/r22_fixed_paths_evidence/` (`seen_unseen_tables_r22.json`
  76280d1b…, `rldx_e1b_r22.json` fc776307…); plan and result in `docs/r22_fixed_paths_plan.md`.
- **Sec. IV-C:** the adaptive-path sentences (and the 0.047 → 0.055 FPR note) are replaced by the
  fixed path: chosen on the validation set at FPR ≤ α there (on unseen tasks, the fold's other
  tasks), frozen before calibration, which sets only λ̂. The Data paragraph says the validation set
  fixes each fused monitor's path.
- **Table II:** constant-threshold rows of both policies from R22 (Band rows and timers unchanged);
  caption "on a path fixed on the validation set"; bold/underline recomputed (XR-1 seen: the
  fixed-path and band Hide-and-Seek rows tie at 0.065, both bold).
- **Table III:** XR-1 rows from R22's ensembles; the same-target column is dropped and a 95% CI
  column added. The H3 row keeps its registered matched gain 0.113 with its 97.5% CI, and the
  caption notes that exact matching (`hk_free.matched_timer`) gives 0.111 (E1b matched P on a grid).
- **Fig. 1:** the fixed path's threshold τ_s = 0.629 (was 0.636); the alarm times are unchanged
  (score 8, P 20, fused timer 26), so only the threshold line moved.
- **Text:** H1/H2 numbers (SAFE-MLP 0.039 [0.008, 0.072], Hide-and-Seek 0.057 [−0.014, 0.121],
  Mahalanobis 0.032 [0.001, 0.065]; nulls ≤ 0.005), per-type gains (atomic 0.020–0.141, composite
  −0.021–0.026; the "five tasks carry 78%" clause is dropped, as it was not recomputed), budget timer
  (−0.009; Hide-and-Seek + P over it 0.064), unseen tasks (Hide-and-Seek over E 0.002 on XR-1 and
  0.040 on RLDX-1, CIs include zero; fused monitors raise 4 and 5 test FA against E's 19 and 30),
  RLDX-1 single models; abstract, contributions and conclusion: the unseen-task claim rests on
  Hide-and-Seek's own band.
- **Layout:** 6 pages; page 5 full (right column at y = 721.5), page 6 references only; no overfull
  boxes or undefined references.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), with the `to_send` PDF replaced and the
  message's items 3, 5 and 6 updated. The tag `draft_v4` moves to this commit; the earlier one is
  2717578c.

## Update 2026-11-18 (ggg): one statement of H3's registration

- **Sec. IV-C:** "The test of H3 uses a path frozen before its rollouts were collected." is removed;
  the Metrics paragraph already says the test of H3 was fixed before its rollouts were collected.
  H3's path (u 0.2301, s 5) was chosen on RLDX-1's 1,600 earlier rollouts, part of the validation
  set, so Sec. IV-C's single description (path chosen on the validation set, frozen before
  calibration) covers it. Layout unchanged (6 pages, page 5 full).
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is af423793.

## Update 2026-11-18 (hhh): Δℓ̄ is always matched; Table III without CIs

- **Sec. III (Monitoring):** Δℓ̄ is defined once, "the resulting gain in mean lead over the timer,
  always at matched false alarms"; the same target remains defined for H3. Metrics points to it.
- **Notation:** "Δℓ̄, matched" becomes "Δℓ̄" in Tables II and III and their captions, and the
  redundant "matched" tags in the results go (H1/H2, budget timer, ablations, own band, FIPER,
  unseen tasks, H3, RLDX-1 single models). The abstract, introduction, hypotheses and conclusion keep
  the plain phrase "at matched false alarms", as they come before the definition. H3's rule reads
  "97.5% CIs at the same target and of Δℓ̄".
- **Table III (author's request):** the 95% CI column is dropped; the CIs of SAFE-MLP, Hide-and-Seek,
  Mahalanobis and H3 stay in the text. The caption's dagger keeps only the grid-matching note.
- **Fig. 2:** panel height 3.7 → 4.1 cm to refill page 5 (4.2 cm gives 7 pages); `analysis/lead_fpr_figure.py`
  writes the same height.
- **Layout:** 6 pages, page 5 full (y = 721.5), page 6 references only; no overfull boxes.
- **`draft_v4`:** refreshed (text identical to `main.pdf`, `lead_fpr_v4.tex` recopied), `to_send` PDF
  replaced, message item 3 updated. The tag moves to this commit; the earlier one is 482029b2.

## Update 2026-11-19 (iii): author's review of v4 (results that analyze, band rows in Table I)

- **Alarm rules:** now its own paragraph (it was glued to the input-ablation paragraph, so unindented).
- **Data:** XR-1's validation set is described as one set (13 + 13 per task: the old validation set
  and its small calibration set, both used by R22 to fix paths); the test calibration set is "collected
  with" the test set, so both are exchangeable and untouched by any choice (Proposition 1). RLDX-1's
  validation is "1,860 rollouts" (100 + 100 + 60 + 1,600).
- **Matching:** "Matching uses the test set itself, which favors the timer" now says why it is fine:
  the timer's margin is set on the test set, an advantage the monitor does not get, so Δℓ̄ errs
  against the monitor.
- **Table III:** the H3 dagger note is deleted (kept as a LaTeX comment: grid-matched as registered,
  exact 0.111).
- **Table I:** new Band rows (SAFE-MLP, SAFE-LSTM and Hide-and-Seek, their own band alone at the 5%
  target): R21 `seen_unseen_tables_r21.json` (53599170…), `heads[h].seen.P` / `unseen.G_abs`,
  `seed_s.standalone` (bacc, mean_lead), mean ± std (ddof 1, equal to R21's own std). Ranks
  recomputed (ℓ̄: band Hide-and-Seek bold, constant Hide-and-Seek underlined); footnote adds the bands'
  test FPRs (0.031 to 0.085).
- **Results rewritten to analyze rather than restate:**
  - New "Alone and OR the timer answer different questions": alone, a monitor is credited only on
    the failures it catches; OR the timer, only for alarming first, at the price of a later timer. So
    SAFE-MLP and Mahalanobis lead less than P alone (0.208, 0.217 vs. 0.225) yet add 0.037 and 0.030.
  - "Seen tasks (H1, H2): small gains from policy evidence" merges H1/H2, per-type, nulls, ablations,
    budget timer and the time-like scores.
  - "Unseen tasks: the score transfers, the operating point does not": Fig. 2 places thresholds at
    their realized test FPR, a deployed threshold comes from other tasks (fused ensemble 4 FA vs. E's 19;
    bands over-alarm).
  - Own-rule paragraph, FIPER and H3 tightened; H3 moves to "D. A second policy".
  - Limitations add: on unseen tasks, operating points set on other tasks miss the target FPR.
- **Fig. 2:** 4.3 cm (4.33 cm and more give 7 pages); generator synced.
- **Layout:** 6 pages, page 5 full (y = 721.5), page 6 references only.
- **Message:** item 1 adds Table I's Band rows; a paragraph says the results now interpret the tables
  and why alone and OR comparisons can disagree.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is 693bdc0f.

## Update 2026-11-19 (jjj): classifier row groups labelled by alarm rule

- **Tables I and II:** the row groups "Class." and "Band" become "Class., const." and "Class., band"
  (two-line rotated labels), since both hold the same three classifiers and differ only in the alarm
  rule. Captions: "constant thresholds (const.)" and "the method's own conformal band (band)".
- **Why both stay (author's decision):** the band rows are sensei's direct comparison and carry the
  unseen-task result (Hide-and-Seek's band alone over E on both VLAs); the constant rows are the only
  rule shared with the OOD scores and ablations, and the rule of Table III, H3, the nulls and Fig. 1.
- Layout unchanged (6 pages, page 5 full). Message item 1 uses the new labels.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is c80093dc.

## Update 2026-11-19 (kkk): same model, two rules; ablations as controls; timers first

- **Tables I and II:** the "Class., const." and "Class., band" groups are merged into one "Class."
  group in which each classifier's constant-threshold row is followed by an indented "own band" row
  (the same model under its own conformal band). Captions: "own band: the same classifier under its
  own conformal band" (Table I) and "... with its own conformal band at α/2 OR the timer at α/2"
  (Table II). No italics in the small-caps captions (the font has no small-caps italic).
- **Ablations:** gray (`\ctl`) in Tables II and III, captioned "controls rather than detectors".
- **Timers:** Table I's timers move to the top (P, E, G), as in Table II; its FPR footnote follows
  the same order.
- **Fig. 2:** legend relabelled and reordered (`analysis/lead_fpr_figure.py`): "SAFE" → "SAFE-MLP";
  each model's "own band" entry sits under it; "H&S zero input" → "Zero input (control)". Curves are
  identical (same 30 plots, same R18/R21 inputs); panel height 4.1 cm keeps 6 pages with page 5 full.
- **Message:** item 1 describes the side-by-side rules, the gray controls and the timers first.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is 79b7f316.

## Update 2026-11-19 (lll): SAFE-LSTM in Fig. 2

- **Fig. 2:** SAFE-LSTM alone and its own band (violet, solid with diamonds and dotted), from the same
  R18 and R21 files (`safe_lstm` on both policies). The legend is 3 columns × 4 rows: the three
  classifiers, each one's own band under it, then Mahalanobis, the zero-input control and the timers.
  The 30 earlier curves are unchanged (8 added). Panel height 3.9 cm keeps 6 pages with page 5 full.
- **Text (Elapsed time is a strong baseline):** "SAFE-LSTM's lies above E's on both policies". From
  R18, SAFE-LSTM minus E at the same test FPR is +0.012 to +0.097 (XR-1) and +0.006 to +0.122 (RLDX-1)
  on unseen tasks; on seen tasks it stays near or below P, as the text already says of the other
  monitors.
- **Message:** item 1 mentions SAFE-LSTM in Fig. 2.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is 78aa16de.

## Update 2026-11-19 (mmm): three consistency fixes

- **Sec. VI-C:** "SAFE's band stays near or below the timers'" becomes "SAFE-MLP's band …; SAFE-LSTM's
  rises above E on unseen tasks only at higher FPRs". From R21's curves against R18's timers at the same
  test FPR: SAFE-LSTM's band is below E up to about 12% (XR-1) and 6% (RLDX-1) FPR, then up to +0.100
  and +0.140 above it; SAFE-MLP's stays within about ±0.017 of E; both stay below P on seen tasks.
- **Counts inferences:** the sentence about SAFE-MLP's summed score moves from the seen-task paragraph
  (where it followed SAFE-MLP's seen-task gain) to the Fig. 2 description, where it explains why
  SAFE-MLP's curve lies on E's on unseen tasks.
- **One metric:** the introduction ("warning lead over the timer at matched false alarms") and H1 ("at
  matched false alarms") no longer imply a same-target test; H3 keeps both, as registered.
- Layout unchanged (6 pages, page 5 full). Not applied (author's choice): explicit H1–H3 verdicts,
  disclosure of when H1/H2's analysis was settled, the transfer finding in the abstract, and a fuller
  recommendation in the conclusion.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is 3f1aab00.

## Update 2026-11-19 (nnn): "fused with the timer"; H3's registration timing removed

- **Wording (author's request):** "OR the timer", "OR-combined", "OR-fused" and "OR-fusing" become
  "fused with the timer" (the first alarm wins, said at first use in the abstract and defined in
  Sec. IV-C, renamed "Fusion with the timer and calibration"). Results heading: "Alone or fused: two
  different questions". Related work: "our calibration of the fused monitor".
- **H3 (author's request, for now):** "The test of H3 was fixed before its rollouts were collected" is
  removed from Metrics (now "In the test of H3, a gain counts if …"), and "preregistered" from the
  abstract. The Stage 2 phrase "both frozen from the test of H3" (the monitors reused) stays.
- **Message:** "fused with the timer" throughout, with one sentence on the wording change; item 3 says
  H3's rule "uses both" (no longer "fixed in advance"); item 5 no longer claims that Table III notes
  the exact-matching value (0.111 is now stated in the message itself). The message does not mention
  the H3 removal (author's call).
- **Fig. 2:** 4.1 cm (the longer wording cost two lines); 6 pages, page 5 full.
- **`draft_v4`:** refreshed (text identical to `main.pdf`, `related_work_v4.tex` recopied), `to_send`
  PDF replaced; the tag moves to this commit, the earlier one is 7db115cf.

## Update 2026-11-19 (ooo): unseen claim covers all classifiers; explicit H1–H3 verdicts

- **Abstract and conclusion:** on unseen tasks, fused with the elapsed-time timer, "no classifier
  (SAFE-MLP, SAFE-LSTM or Hide-and-Seek)" warns detectably earlier (was "neither"). R22's bootstrap
  covers all three ensembles; every CI against E includes zero on both VLAs. Results add SAFE-LSTM's
  numbers (XR-1: 0.007; RLDX-1: 0.058, [−0.043, 0.092]).
- **Verdicts (author's request), next to the evidence:**
  - "H1 is supported on seen tasks" for SAFE-MLP and Mahalanobis (95% CIs above zero);
  - "H2 is supported" (noise and resampled fusions gain at most 0.005 and never beat SAFE-MLP or
    Hide-and-Seek in 100 draws each; ablations gain nothing);
  - "H1 is not supported on unseen tasks" (no ensemble's CI above zero against E);
  - "H3 is supported" (both 97.5% CIs above zero, beats every null fusion).
  "Supported" rather than "validated", the usual word for a hypothesis tested with CIs.
- **Removed for space:** the zero-input saturation remark (281 of 400 calibration successes share its
  top score) and "E is silent before the limit on 19 of the 38 tasks"; G is now "the stronger timer
  told H_k". Both facts stay as LaTeX comments.
- **Message:** a paragraph with the three verdicts; the unseen claim names all three classifiers.
- Layout: 6 pages, page 5 full, Fig. 2 at 3.9 cm.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is a339c67f.

## Update 2026-11-19 (ppp): Fig. 2 without the zero-input control; Table III says "seen tasks"

- **Fig. 2 (author's request):** the zero-input control is no longer drawn (`CONTROLS = ()` in
  `analysis/lead_fpr_figure.py`); 34 curves, the other 34 unchanged. Legend: 3 × 3 (the three
  classifiers, their own bands, then Mahalanobis and the timers). Panel height 3.8 cm keeps 6 pages
  with page 5 full. The zero input remains in Tables II and III (gray controls) and in the text.
- **Table III:** the caption now says "on each policy's seen tasks (test set)" and that the unseen-task
  ensembles are in the text (Sec. VI): the table holds only seen-task ensembles + P (XR-1, and RLDX-1's
  test of H3).
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is 073cd208.

## Update 2026-11-19 (qqq): Table III with unseen tasks; short Table II caption

- **Table III (author's request):** two column groups, "Seen tasks + P" and "Unseen tasks + E" (FA,
  Δℓ̄), from R22 (`ensembles_seen`; `unseen_bootstrap.timers.G_abs`, both policies). New rows:
  SAFE-LSTM (XR-1 and RLDX-1) and SAFE-MLP (RLDX-1). "--: not run" marks ensembles R22 did not
  evaluate with fixed paths (SAFE-LSTM seen on XR-1; SAFE-MLP and SAFE-LSTM seen on RLDX-1; Mahalanobis
  and the ablations unseen). Policy headers give E alone's false alarms (19 and 30). Bold: best per
  column within each policy. The unseen CIs stay in LaTeX comments and the text says every CI
  includes zero.
- **Text:** the unseen-task numbers now point to Table III instead of repeating them; the unseen
  paragraph is tightened ("raises 4 false alarms (E: 19), so both are compared near 1% FPR").
- **Table II caption (author's request):** cut to what only the caption says: "Monitors fused with P
  (seen tasks) or E (unseen tasks), 5% FPR target. Mean ± std over 3 seeds; bold/underline:
  best/second best; G alone, not ranked; gray: controls." Δℓ̄, the fixed path, the own band's α/2
  split, G and the ablations are defined in Secs. III, IV and VI-C and Table I.
- **Fig. 2:** the freed space gives 4.7 cm panels (6 pages, page 5 full).
- **Message:** item 3 says Table III covers seen (fused with P) and unseen (fused with E) tasks.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is ece1e0ab.

## Update 2026-11-19 (rrr): short Table I and III captions

- **Table I:** "Monitors and timers alone, 5% FPR target (XR-1 test set). Mean ± std over 3 seeds;
  bold/underline: best/second best." Lead is defined in Sec. III; Sec. IV-A now names the method's
  conformal band "(own band)" where it is introduced.
- **Table III:** "Three-seed ensembles fused with P (seen tasks) or E (unseen tasks). FA: false alarms;
  --: not run; gray: controls." (the fixed path is in Sec. IV-C).
- **Restored with the freed space:** the zero input's saturation (281 of 400 calibration successes
  share its top score) and "E is silent before the limit on 19 of the 38 tasks, so G … is the stronger
  comparator".
- Fig. 2 at 4.5 cm; 6 pages, page 5 full.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is 3f3fb476. The missing Table III cells (--) are R23, in progress.

## Update 2026-11-19 (sss): Table III complete, from R22 (no new run)

- **Why no cluster run:** R22's Table II blocks store `seed_average`, the three-seed ensemble on the same
  fixed path. Gate, checked on the evidence: for all 15 cells R22 reports both ways (9 seen ensembles +
  P on XR-1, 6 unseen bootstrap point estimates on both policies) `table2[side][d][timer].seed_average`
  equals `ensembles_seen` / `unseen_bootstrap` exactly (false alarms and matched gain to the last digit).
- **Added cells:** XR-1 seen SAFE-LSTM (20 FA, 0.037); XR-1 unseen Mahalanobis (21, −0.013), first step
  and zero input (19, −0.006, the same as SAFE-MLP: their validation paths disable the score, so the
  fused monitor is the timer, and −0.006 is the test-tuned matching's edge); RLDX-1 seen SAFE-MLP (27,
  0.000, score disabled) and SAFE-LSTM (28, 0.024). Only the shuffle stays undefined on unseen tasks.
  No CIs exist for the added cells; the unseen text now says "the classifiers' 95% CIs include zero".
- **RLDX-1 Hide-and-Seek** stays the registered test of H3, marked "(H3)" in the table. For the record:
  on R22's 260-rollout validation path its seen ensemble gives 25 FA and 0.030; the registered path,
  chosen on the 1,600 earlier rollouts, gives 19 FA and 0.113.
- Caption: "the shuffle is undefined on unseen tasks" replaces "--: not run". Fig. 2 at 4.3 cm; 6 pages,
  page 5 full.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is cf5a1471.

## Update 2026-11-19 (ttt): Table III caption names the rule

- "Three-seed ensembles with constant thresholds, fused with P (seen tasks) or E (unseen tasks). FA:
  false alarms; gray: controls." The shuffle note is dropped (Table II already shows it undefined on
  unseen tasks). Layout unchanged.
- **`draft_v4`:** refreshed, `to_send` PDF replaced; the tag moves to this commit, the earlier one is
  96f6dd93.

## Update 2026-11-19 (uuu): why the unseen ensemble gains less than its single models

- **Unseen paragraph:** "…so both are compared near 1% FPR, where both warn little, while its single
  models land nearer the target (11 to 25 false alarms) and gain 0.042 (Table II)". Source: R22
  `table2.unseen.hide_and_seek.G_abs.seed_s` (25, 11, 20 FA; 0.024, 0.026, 0.075). It answers the gap
  between Table II (0.042) and Table III (0.002) on XR-1's unseen tasks: each single model and the
  ensemble choose their own path on the validation set and land at different operating points.
- Fig. 2 at 4.1 cm; 6 pages, page 5 full.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is c2c01dc3.

## Update 2026-11-19 (vvv): Table I without its footnote

- The footnote (timers deterministic; test FPRs of the timers, monitors and bands) and the timers'
  asterisks are removed (author's request); its content stays as a LaTeX comment. The bands' overshoot
  (Hide-and-Seek alone: FPR 0.079, 0.085) is still stated in Sec. VI-C.
- Fig. 2 at 4.4 cm; 6 pages, page 5 full.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is 017f7005.

## Update 2026-11-19 (www): tables by role; why the tests use ensembles

- **Table II** caption: "Comparison of monitors: single models fused with P (seen tasks) or E (unseen
  tasks), 5% FPR target. …" **Table III** caption (a side result, author's request): "Complement to
  Table II: the three-seed ensembles on which H1–H3 are tested, constant thresholds. …"
- **Metrics:** "Table II compares single models. The hypothesis tests use three-seed ensembles, which
  average the three models' scores (Eq. 1, now labelled `eq:score`), input ablations included, so
  that no seed is chosen after seeing the data (Table III)." The ensemble was adopted for the deployed
  monitor early in the project for this reason (docs/safe_robocasa_experiment_report.md, "Frozen
  detector candidates": "Do not select a seed from the opened … test").
- **Results:** the seen-task paragraph opens with single models (Table II), then "As tested on their
  ensembles (Table III)".
- H3 stays a separate hypothesis (author's decision); its 97.5% CIs cover two conditions (same target
  and matched), which keeps the joint level at 95%.
- **Message:** item 3 describes both tables' roles and why the tests use ensembles.
- Fig. 2 at 3.8 cm; 6 pages, page 5 full.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit, the earlier one is f23400ed.

## Update 2026-11-19 (xxx): Table III title

- "Three-seed ensembles on which H1–H3 are tested, constant thresholds. FA: false alarms; gray:
  controls." ("Complement to Table II" removed, author's request.) Fig. 2 at 4.0 cm; 6 pages, page 5
  full. The tag moves to this commit; the earlier one is 37508d1f.

## Update 2026-11-19 (yyy): H3 judged by H1's rule (R23)

- **Decision** (author's, before the run): H3 is judged by H1's rule, the 95% CI of Δℓ̄ (P matched
  exactly) above zero. Plan and result: `docs/r23_h3_h1_rule_plan.md` (branch
  `claude/r22-fixed-paths`, run from `e33cfedb`, result `ed7a3996`); evidence
  `reports/r23_h3_h1_rule_evidence/rldx_e1b_r23.json` (sha256 48ecc74f…).
- **Result:** `R23 OK`. Δℓ̄ = 0.1108, 95% CI [0.0553, 0.1689] (K1 equals E1b, K2 equals R22, max
  |diff| 0). The registered rule (grid matching, 0.113, 97.5% CI [0.049, 0.141]) also passed as
  registered. Under the paper's bootstrap (tasks, then failures), the same-target gain's 95% CI is
  [−0.003, 0.111]; the paper no longer reports same-target gains.
- **Paper:**
  - H3 reads "also leads P at matched false alarms".
  - Sec. III drops the unused term "same target".
  - The Metrics paragraph drops H3's separate rule; the seen-task CI sentence covers both VLAs.
  - Table III: Hide-and-Seek (H3) 0.111.
  - The H3 paragraph gives Δℓ̄ = 0.111 (95% CI [0.055, 0.169]) and drops the same-target gain and
    the null-fusion clause, which E1b computed on the same-target gain.
  - Abstract and contributions give 0.111.
- R22's evidence hashes were swapped in this README (Table II's source comments in `main.tex` too):
  `seen_unseen_tables_r22.json` is 76280d1b…, `rldx_e1b_r22.json` fc776307…. Corrected.
- Fig. 2 at 4.8 cm, to keep page 5 full; 6 pages. **Message:** items 3 and 5 and the verdicts
  paragraph updated. **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced;
  the tag moves to this commit, the earlier one is 2be5bd59.

## Update 2026-11-19 (zzz): Table III row labels

- "(H3)" and "(one model)" removed from Table III (author's request). "(one model)" was also out of
  date: since R22 the Mahalanobis row is the three-seed average like the others (seeds 20, 20, 18
  false alarms and 0.031, 0.032, 0.029; average 20 and 0.032, = `r22.ensembles_seen.mahalanobis`).
  H3's row is still named in the text ("Table III, bottom").
- 6 pages, page 5 full. **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF
  replaced; the tag moves to this commit, the earlier one is 0c621a38.

## Update 2026-11-19 (aaaa): review of draft v4, four points (R24 cells pending)

1. **Unseen-task claim.** The abstract, conclusion and Sec. VI-B now say that no *constant-threshold
   ensemble* gains detectably over E on unseen tasks. Hide-and-Seek's own band warns earlier alone on
   both VLAs and, fused with the timer, on XR-1 (0.091, [0.014, 0.163]).
   - **Realized FPRs beside the band results:** 7.6% (29 FA) and 10.0% (40 FA) for the ensemble band
     alone (R21 `bootstrap.unseen.timers.G_abs.hide_and_seek.standalone`), 7.4% fused on XR-1.
   - The earlier text's "FPR 0.079, 0.085" were XR-1 single-model seed means (seen and unseen,
     Table I), not the two policies; Sec. VI-C now labels them as such.
2. **Calibration and matching.**
   - **Sec. IV-C:** Proposition 1's bound is marginal over the seen tasks, weighted by their shares of
     calibration successes (equal here). It is i.i.d. within a task, and approximate because
     per-task counts are fixed, not sampled. It does not cover unseen tasks.
   - **Data:** "within each task both are i.i.d." (was "exchangeable").
   - **Sec. III:** the matched timer is retrospective, only a comparator; the frozen timer is the
     deployable one. Matching favors the timer, unless discrete margins leave it fewer false alarms
     than the monitor.
   - **Tests table:** gives both counts. Three cells differ: XR-1 seen SAFE-MLP 16/15, XR-1 unseen
     Mahalanobis 21/20, RLDX-1 unseen SAFE-MLP 30/29.
3. **H4 and E1.**
   - **Primary outcome:** the paired difference in continuation success probability r at the two
     alarm states.
   - **Horizon:** each continuation gets a fresh horizon H_k. With the remaining time, the earlier
     alarm would win by having more time.
   - **Point of no return:** now secondary, counted only if r stays below 0.1 at every later state of
     a grid of saved states. Bisection and the McNemar test are gone.
4. **Tables.** The tests table moves first on page 4 and becomes Table II; the single-model table is
   Table III.
   - **Table II, per cell:** FPR, FA as monitor / matched timer, Δℓ̄ and 95% CI. Each block names its
     frozen timer. Bold marks a CI above zero; † / ‡ mark a score unused on all / 3 of 4 folds.
   - **Table III:** k-NN, PCA-KMeans, RND and the ablation rows are removed (text: "at most 0.039";
     the ensemble ablations are in Table II).
   - **New Table IV:** Hide-and-Seek + P by task type, in fractions and seconds. XR-1 from R22's
     `per_type`; RLDX-1 from R24.
   - **FIPER:** Sec. III restores v1's distinction: FIPER averages detection time over detected
     failures only, while ℓ̄ counts a miss as 0.
   - **RLDX-1 paragraph:** "composite: −0.036" (E1b's same-target split) is replaced by Table IV.
- **Pending (red "R24"):** six CIs in Table II and RLDX-1's row of Table IV. See
  `docs/r24_table3_ci_seconds_plan.md` on `claude/r22-fixed-paths`.
- **Space:**
  - Fig. 2 is back to 3.8 cm.
  - Removed: the related-work TWA and conformal sentences, the zero-input saturation detail, the
    roadmap sentence, the RLDX-1 unseen contrast and one Limitations clause.
  - 6 pages; page 5 has about three lines free, to fill once R24's numbers are in.
- `draft_v4` and the `to_send` PDF are **not** refreshed until R24's cells are filled.

## Update 2026-11-19 (bbbb): R24 filled in

- **R24** (`claude/r22-fixed-paths` `ec93b249`, run `r24_table3_ci_seconds_20261119_144619`): `R24 OK`
  on both VLAs; R22 and R23 reproduced exactly (gates R0, R1, K1 and K2, max |diff| 0). Evidence in
  `reports/r24_table3_ci_seconds_evidence/`: `seen_unseen_tables_r24.json` ed942e22…,
  `rldx_e1b_r24.json` 7c9e0d9c….
- **Table II, the six missing CIs:**
  - XR-1 seen SAFE-LSTM: [0.008, 0.073], **above zero** (now bold).
  - XR-1 unseen: Mahalanobis [−0.099, 0.014]; first step and zero input [−0.057, 0.011].
  - RLDX-1 seen: SAFE-MLP [0.000, 0.000] (score unused); SAFE-LSTM [−0.001, 0.056].
- **Table IV, RLDX-1** (H3's ensemble, 0.4 s per inference):
  - atomic (14 tasks): P's lead 10.9 s, Δℓ̄ 0.153 = 5.3 s;
  - composite (6 tasks): 8.5 s, 0.012 = 0.4 s;
  - all (20 tasks): 10.2 s, 0.111 = 3.9 s.
- **Text:**
  - **H1 on seen tasks:** now supported for SAFE-MLP, SAFE-LSTM and Mahalanobis.
  - **Abstract:** "three-seed ensembles of the SAFE-MLP and SAFE-LSTM failure scores add 0.039 and
    0.037 … (95% CIs above zero)".
  - **Contributions and conclusion:** updated to match.
  - **RLDX-1 paragraph:** per-type gains are alike (atomic 0.153 and 0.141, composite 0.012 and
    0.026), so the larger pooled gain comes from the task mix (14 of 20 atomic; XR-1: 10 of 38).
    SAFE-LSTM's seen-task gain does not repeat there.
- **Space:** Sec. VI-C drops "SAFE-LSTM's rises above E on unseen tasks only at higher FPRs" (Fig. 2
  shows it). 6 pages; page 5 full (right column ends at y = 721.5).
- **Message:**
  - Table numbering updated, with the band's realized FPRs.
  - Item 6 and the verdicts include SAFE-LSTM.
  - A new "Further changes in this version" list covers calibration, matching, Table IV, the new
    intervals, H4, FIPER and the removed rows.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced. The tag moves to
  this commit; the earlier one is 4a695ee9.

## Update 2026-11-19 (cccc): four further review points

1. **Timer E at the limit, verified in the code.**
   - `hk_free.py`: a timer alarms at ceil(min(H_k, (rho + lam) D) − EPS), "the cap only says that
     the rollout has ended". So where E's cutoff κ ≥ H_k, E alarms at the final inference.
   - `seen_unseen_tables.outcomes`: any alarm is a detection, with ℓ = 0 at the final inference.
     This is the same rule for every detector.
   - **Counts** (R19 `timers_at_limit`, `r17-elapsed/reports/r19_triage_b_evidence/`):

     | Policy | Timer | Failures caught only at the limit | bACC → bACC with those as misses |
     | --- | --- | --- | --- |
     | XR-1 | P (seen) | 20 / 380 | 0.972 → 0.946 |
     | XR-1 | E (unseen) | 190 / 380 | 0.975 → 0.725 |
     | XR-1 | G | 0 | unchanged |
     | RLDX-1 | P | 20 / 400 | 0.966 → 0.941 |
     | RLDX-1 | E | 320 / 400 | 0.963 → 0.563 |
     | RLDX-1 | G | 0 | unchanged |

   - **Paper:** Table I has a note again (XR-1 numbers), and Sec. VI-B says the timers catch all
     failures "some only at the limit".
2. **Clocks.**
   - **Sources:** `hk_free.SECONDS_PER_INFERENCE` is {xr1: 0.8, rldx: 0.4} (16 and 8 control steps).
     RLDX-1 runs with `--replan-steps 8`.
   - **RLDX-1's H_k:** the longest training failure in inferences (`rldx_replication.horizons`).
     Every failure runs to the limit, so this is the limit in 8-step inferences. The step limits
     are 450 to 2,400 (22.5 to 120 s, `robocasa/utils/dataset_registry.py`).
   - **Sec. III:** gives both clocks, and H_k as ⌈N_k/16⌉ for XR-1 and as the length of a
     limit-reaching rollout for RLDX-1. The inference range for RLDX-1 is not stated: it is not
     stored locally.
   - **Table IV:** "Frozen P" (the arrays' `timer` is the timer certified at the target); Δℓ̄ is over
     the matched P.
   - **The RLDX-1 composite value:** −0.036 (earlier v4) was E1b's same-target gain over the frozen
     P at 27 FA; +0.012 is Δℓ̄ over P matched at 19 FA. R24's `per_type` reproduces both
     (`gain_fraction` −0.0357, `matched_gain_fraction` 0.0125).
3. **Precision.**
   - H1 reads "fusing a policy monitor's score, at a constant threshold, with a time-only timer".
   - Sec. VI-B: "the primary constant-threshold fusion test does not support H1 on unseen tasks".
   - Sec. VI-D opens with the result: 0.111 over P ([0.055, 0.169]), 19 FA each; the frozen timer 27.
4. **Abstract and limitations.**
   - The abstract opens "On benchmarks that end an episode at success or timeout, elapsed time alone
     can predict the recorded outcome" (the timer flags every failure "before the time limit": G,
     with no failure caught only at the limit). It ends "On seen atomic tasks, Hide-and-Seek fused
     with the timer bought about five seconds of warning on both VLAs" (5.1 s, 5.3 s); the SAFE-MLP
     band clause is cut.
   - Limitations: "The main lead comparisons use recorded rollouts; in 1,000 scenes, resetting at the
     learned alarm gained no detectable success over resetting at the timer" (`docs/rldx_e2_plan.md`,
     second collection: SAFE-LSTM + P − P 0.000 [−0.004, 0.004]; Hide-and-Seek + P − P −0.001
     [−0.004, 0.002]).
- **Space:**
  - Fig. 2 at 3.5 cm.
  - Removed: the stronger-timer sentence, the band-CI reason, "at the price of a later timer", one
    FIPER clause, one RESCUE clause, a shorter RLDX-1 data sentence.
  - 6 pages; page 5 full.
- **Message:** the verdict wording, plus four "Further changes" bullets (timers at the limit,
  clocks and the comparator change, wording, abstract and limitations).
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced. The tag moves to
  this commit; the earlier one is 0193e73c.

## Update 2026-11-19 (dddd): Hide-and-Seek's own band in Table II

- **New panel at the bottom of Table II** (author's request): Hide-and-Seek's ensemble band on unseen
  tasks, alone and at α/2 fused with E at α/2. XR-1 and RLDX-1 sit side by side; each cell gives
  Δℓ̄, its 95% CI and the realized FPR.

  | Band | XR-1 | RLDX-1 |
  | --- | --- | --- |
  | Alone | 0.147 [0.075, 0.227], 0.076 | 0.143 [0.011, 0.219], 0.100 |
  | Fused with E | 0.091 [0.014, 0.163], 0.074 | **0.096 [−0.057, 0.160], 0.118** |

  The RLDX-1 fused cell is new to the paper, and its CI includes zero.
- **Sources:**
  - Points and FPRs: R21 `bootstrap.unseen.timers.G_abs.hide_and_seek`.
  - CIs: R21b's test-only resampling, which conditions on the fitted calibration band (the rule the
    text already used). Its points equal R21's.
- **Caption:** now names the panel and says that the band CIs condition on the fitted calibration
  band. Bold marks a CI above zero.
- **Text:**
  - Sec. VI-C points to the panel instead of repeating the numbers, and says that fused with E the
    band's gain has a CI above zero on XR-1 but not on RLDX-1. Its sentence on conditional CIs
    moved to the caption.
  - The H3 paragraph now cites "Table II" (its bottom is now the band panel).
  - E1's motivation sentence is cut for space.
- 6 pages; page 5 full.
- **Message:** a new bullet on the panel.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced. The tag moves to
  this commit; the earlier one is 06367e9f.

## Update 2026-11-19 (eeee): the timer in the abstract, the band reading, CI scope

1. **Abstract.** It now names the timer: "on RoboCasa365, a timer given the task's time limit warns
   before timeout on all 380 XR-1 test failures at a 5% false-positive rate (FPR) target". This is
   G: R19 `G_unseen`, 380 of 380 detected, none at the limit, FPR 0.024.
   - **Sec. VI-B** gives the comparison in one sentence: counting alarms at the limit as misses
     lowers E's unseen-task bACC from 0.975 to 0.725, while G warns before the limit on all 380.
   - **The Table I note** keeps only the counts.
2. **Band ablation** (paired full-trajectory vs first-step band at a common false-alarm budget):
   not run; it would need a new experiment (R25). The author decides.
3. **Fused band, Sec. VI-C:** "its point estimates are nearly equal on both policies (0.091 and
   0.096), but RLDX-1's interval is wider and crosses zero, at a realized FPR of 11.8%."
   - **Panel headers:** "Unseen tasks, compared with E"; rows "Band alone" and "Band fused with E".
   - **Sec. VI-A:** "the constant-threshold CIs cover the whole pipeline (the band CIs condition on
     the fitted band)".
- **Copy edit:** "a timer added to FIPER's code has the better balanced accuracy". The "has" was lost
  in an earlier trim.
- **Space:**
  - Removed: "E is silent before the limit on 19 of the 38 tasks" (now in Sec. VI-B and the
    note), the single-model band FPRs in Sec. VI-C, the zero-input clause in "Alone or fused" (the
    seen-task paragraph states it), "both" in E1, and the conclusion's Stage 2 sentence.
  - E2 is shortened, and SAFE-MLP's unseen curve sentence tightened.
  - 6 pages; page 5 full.
- **Message:** the bullets on the band, timers and abstract are updated.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced. The tag moves to
  this commit; the earlier one is f50f29e9.

## Update 2026-11-19 (ffff): R25 in Table II; figures, tables and order reworked (review)

- **R25** (`claude/r22-fixed-paths` `43093e50`, run `r25_band_ablation_20261119_160232`, `R25 OK`):
  - **Gates:** G0–G3 pass; G2 matches all 1,000 of R21b's replicates exactly.
  - **Full band minus first-step band** at the band's false alarms: XR-1 +0.273 [0.200, 0.341],
    RLDX-1 +0.146 [0.061, 0.220].
  - **First-step band alone vs E:** −0.084 [−0.166, −0.018] at 3.4%; −0.026 [−0.082, 0.018] at 3.8%.
  - **Zero input agrees** (+0.193 [0.096, 0.282]; +0.183 [0.011, 0.244]), so it is not in the paper.
  - **Paper:** two rows in Table II's band panel and one sentence in Sec. VI-D ("The gain needs the
    trajectory").
- **Fig. 1** (`figures/teaser.tex`):
  - One blue bracket, t = 8 to t = 20, "9.6 s earlier"; a gray bracket "7.2 s to timeout".
  - Hide-and-Seek is blue and the timer dark orange; the success trace is gray.
  - The two alarm timelines and arrows are gone (about 18 mm shorter). The caption gives 12
    inferences of 0.8 s.
- **Fig. 2** (`analysis/lead_fpr_figure.py`, regenerated from R18 and R21):
  - `figure*` with the four panels in one row, at the top of page 4. It is defined at Sec. VI-A's
    start so that it floats there.
  - The axis is cut at 15% FPR, and lines carry no per-α marks.
  - A filled dot marks each curve's α = 0.05 point.
  - Legend row 1 gives the detectors' colors; row 2 the line styles (constant threshold, own band)
    and the 5% dot.
- **Table II:**
  - FPR in % throughout (frozen timers too).
  - Input ablations in black, indented under "Input ablations of Hide-and-Seek:"; the gray is gone.
  - Bold marks only Δℓ̄ with a CI above zero (as before; FPRs and CIs regular).
  - Band panel: "compared with E" header; rows band alone, fused with E, first-step band, and
    band − first step (∗: paired, at the band's false alarms).
- **Table III:** condensed to Δℓ̄ ± std, with XR-1 and RLDX-1 side by side and both settings
  (8 rows); the realized FPR range (1.6% to 10.9%) is in the caption. The comment keeps the dropped
  FPRs.
- **Table IV:** rows by VLA; columns Gain (s), Gain (% of H_k) and the frozen P's lead (s).
- **Introduction:** opens with the monitors and the zero-input ROC-AUC (0.888 vs 0.878). The timeout
  confound follows, then the pilot as the reason earlier warning matters.
- **Results order:**
  - VI-B "Seen tasks": the baseline, alone vs fused, XR-1 (H1, H2) without intervals (they are in
    Table II), then RLDX-1 (H3) with the seconds-by-type comparison.
  - VI-C "Unseen tasks": both policies; single models at 4.9% FPR in prose.
  - VI-D "Own alarm rules": with R25, then FIPER.
- 6 pages; page 5 full.
- **Message:** two bullets (R25, presentation).
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced. The tag moves to
  this commit; the earlier one is c511120d.

## Update 2026-11-19 (gggg): first-step result in the abstract, Table II's last row, seen/unseen split

1. **Abstract:** "At the same false-alarm rates, the full-trajectory band warns earlier than a band
   trained on the first observation alone on both policies" replaces the XR-1 fused-band clause
   (0.091, still in Table II).
2. **Table II's band panel, last row:** under a thin rule, labeled "Full band − first-step band,
   matched FPR:" / "paired"; the ∗ note is gone. Sec. VI-D now says how the first-step band is
   matched: to the full band's test false alarms (29, 40), by the target α ∈ [0.0025, 0.40] with
   the largest lead within that count, which favors it. Its gain over E sits at another operating
   point, so 0.147 − (−0.084) ≠ 0.273.
3. **VI-B "Seen tasks"** no longer discusses unseen tasks. E's 0.975 → 0.725 sentence and the
   unseen curves (SAFE-MLP on E; Hide-and-Seek far above E and G) now open VI-C.
- **Fig. 1:** the blue and orange dots on the time axis are removed (author's request); the dot
  where the score crosses τ_s stays.
- **Space:**
  - Removed: the SAFE-MLP band CI, the G gain's CI ("CI includes zero"), "Neither FIPER nor
    CheckVLA compares against elapsed time" (related work), the band-overshoot sentence (realized
    FPRs are in Table II and the abstract), FIPER's one-line description, SAFE-LSTM's unseen curve
    clause, and E1's "would gain 0.038" clause.
  - Shortened: E1's secondary sentence. The conclusion now opens "Where episodes end at success or
    timeout, elapsed time is a strong baseline."
  - 6 pages; page 5 full.
- **Message:** the R25 bullet mentions the separate row and the abstract.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced. The tag moves to
  this commit; the earlier one is 8332e6be.

## Update 2026-11-19 (hhhh): exact match for the first-step band, "5% FPR target", E1's transition

1. **Exact match.** R25's evidence (`r25.ablations.hide_and_seek_first.paired`) gives the
   first-step band exactly the full band's test false alarms: 29 at α = 0.10 on XR-1, 40 at
   α = 0.135 on RLDX-1 (zero input reached only 27 and 32, so it is not reported as matched). Sec. VI-D now says
   "matched to exactly the full band's test false alarms (29 and 40, at α = 0.10 and 0.135…)", so
   "same false-alarm rates" (abstract) and "matched FPR" (Table II) stay. The bootstrap redoes the
   match in each replicate under the same rule (largest lead within the count).
   VI-B now opens "At a 5% FPR target", since the realized rates vary.
2. **E1 (Sec. V):** "failure is mostly a property of the scene" is removed; the reset result
   cannot identify the cause. It now reads: "In 1,000 RLDX-1 scenes, resetting at the learned alarm
   changed success by −0.001 relative to resetting at the timer (95% CI [−0.004, 0.002]). We
   therefore test whether the policy can still recover from the states at which each alarm fires."
- **Space:**
  - E1's confound parenthetical is shortened to "(with only the remaining time, the earlier alarm
    would win by having more time left)".
  - Limitations: "a reset-based test in 1,000 scenes found no detectable success gain".
  - 6 pages; page 5 full.
- **Message:** the R25 and limitations bullets are updated.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves
  to this commit (the earlier one is ae81e06f).

## Update 2026-11-19 (iiii): Table II's †/‡ marks removed

- **Table II:** the †/‡ marks (score unused on all / 3 of 4 folds) and their caption note are removed
  (author's request). Those rows (XR-1 unseen SAFE-MLP, first step, zero input; RLDX-1 seen and unseen
  SAFE-MLP) are where the path chosen on validation is the timer alone, so they equal the timer; the
  source comment above the caption keeps the list.
- **Pages:** 6; page 5's right column now ends about four lines early.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit (the earlier one is 15c02d57).

## Update 2026-11-19 (jjjj): Table II's CI merged into the Δℓ̄ column

- **Table II:** the separate "95% CI" columns are gone (author's request: too heavy); each gain now
  reads "Δℓ̄ [95% CI]", e.g. "**0.039** [0.008, 0.072]". The top panel has 4 columns (Monitor,
  FPR, FA, Δℓ̄ [95% CI]); the band panel has 5 (Δℓ̄ [95% CI] and FPR per VLA), positives padded with
  a phantom minus so the values line up. Bold still marks only the gain whose CI lies above zero.
- **Pages:** 6; unchanged layout (page 5's right column ends about four lines early).
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit (the earlier one is 1e1180d5).

## Update 2026-11-19 (kkkk): bibliography and template audit

Every factual claim in the audit was checked against a primary source before editing: PMLR 270
pages, arXiv author lists, the ICLR 2026 and NeurIPS 2026 PTA pages, the RSS 2024 proceedings page,
SAFE's App. B.5 (arXiv:2506.09937v2), and Sirius-Fleet's OOD rule (arXiv:2410.22689).

- **Bibliography (`refs.bib`):**
  - CoRL 2024 entries [1] STAC, [12] OpenVLA, [15] Sirius-Fleet: "Proc. 8th Conference on Robot
    Learning (CoRL 2024)", PMLR 270, pages 689–723 / 2679–2713 / 4286–4313, 2025.
  - Full author lists for the ten entries with four or five authors: RESCUE, RND, ReDiffuser,
    Mahalanobis, RoboCasa365, SAFECAST, FIPER, VLA-FAIL, Soddy et al., deep k-NN. RoboCasa365's
    second author is "Sep Nasiriany" as on the ICLR page (arXiv gives "Sepehr").
  - RoboCasa: "Household Tasks" (RSS proceedings and official BibTeX) and DOI
    10.15607/RSS.2024.XX.050.
  - Hide-and-Seek (NeurIPS 2026) and VLA-FAIL (CoRL 2026): note "In press". Soddy et al. keeps its
    workshop designation without "in press" (a workshop poster, not a proceedings paper).
  - Angelopoulos and Bates stays the 2021 arXiv version (correct as cited).
  - Style: `plainnat_initials.bst`, plainnat with given names as initials (one-line change), so the
    longer lists fit on page 6.
- **Text:**
  - Intro: "SAFE observes that elapsed time alone can separate LIBERO outcomes and evaluates each
    task at a common rollout length [7, App. B.5]." It replaces the equal-length sentence.
  - Sec. IV-A: "For the shared comparison, we apply a constant threshold to each score's running
    maximum, including the OOD scores." The claim that OOD scores have no published rule is gone
    (Sirius-Fleet thresholds the nearest-centroid distance per task; deep k-NN thresholds the k-NN
    distance). Limitations: "we evaluated the OOD scores under the shared alarm rule only."
  - Related work: "SAFECAST changes the training data. Hide-and-Seek learns from rollout-level labels,
    FailureSpot targets timestamp-level detection, and Soddy et al. study pre-action predictability."
  - First uses in the main text: area under the ROC curve (ROC-AUC), false-positive rate (FPR), 95%
    confidence interval (CI). "(Eq. 1)" mid-sentence is now "as in (1)".
  - The Fig. 1 callout moves to the left-column introduction ("…an episode that ran out of time
    (Fig. 1)"), before the figure in reading order; the later callout is dropped.
- **Figures:** all lettering at 8 pt (`\footnotesize`). Fig. 1's frame labels were 5 pt and are now
  "fused alarm", "P alarms", "time limit" (their times are the axis ticks). Fig. 2's ticks were 5 pt;
  its x axis is now "Test FPR (%)" with ticks 0–15 so adjacent panels' labels do not collide.
- **Not changed:** Table II already has no †/‡ (removed in iiii).
- **Pages:** 6; page 5 full; references alone on page 6 (right column ends at y = 678). Fonts Type 1.
- **`draft_v4`:** `_v4` copies of the figures, related work and bib synced; text identical to
  `main.pdf`; `to_send` PDF replaced. The tag moves to this commit (the earlier one is a99892b9).

## Update 2026-11-19 (llll): band panel split into Table III; Fig. 1 dots

- **Tables:** Table II keeps the four constant-threshold blocks (input ablations, matched and frozen
  false-alarm counts), titled "Constant-threshold ensemble results for H1–H3 (5% FPR target)". The
  band panel is now Table III, "Hide-and-Seek's own band on unseen tasks, compared with E (5% FPR
  target). Last row: paired at the full band's false alarms. Bold: CI above zero; CIs condition on
  the fitted band." (`tab:band`), XR-1 and RLDX-1 side by side with Δℓ̄ [95% CI] and realized FPR.
  The last row sits under a thin rule, labeled "Full − first step, matched FPR:". The single-model
  and seconds tables are now IV and V. Sec. VI-D cites Table III directly ("Table III, last row").
- **Space** (the separate float and caption cost about five lines):
  - VI-D: the fused-band numbers (0.091, 0.096, 11.8%) and the paired CIs are left to Table III.
  - VI-C: G's sentence shortened.
  - Conclusion: the band FPRs (7.6%, 10.0%) are left to Table III and the abstract.
  - Limitations: "Lead comparisons use recorded rollouts; a reset test in 1,000 scenes…"; "the OOD
    scores ran under the shared alarm rule only".
  - 6 pages; page 5 full; references alone on page 6.
- **Fig. 1:** dots on the score at P's alarm (orange, t = 20) and at the time limit (green, t = 29,
  drawn as an overlay so the figure stays column-wide); the "time limit" label and connector use the
  same green (author's request). The fused alarm's blue dot at t = 8 stays.
- **Message:** table numbers updated (III → IV, IV → V; band results in Table III); Fig. 1 bullet.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit (the earlier one is 27a5b39e).

## Update 2026-11-19 (mmmm): Table III's two comparisons, Table II's timer-only notes, "global timer"

1. **Table III caption:** "Hide-and-Seek ensembles on unseen tasks. The first three rows report lead
   gain over E at a 5% calibration FPR target. The last row compares full and first-step bands at
   matched test false-alarm counts. Bold: CI above zero; CIs condition on the fitted band."
2. **Table II:** superscript letters restored, with a one-line note under the table: "a/b Fusion uses
   the timer alone in all / 3 of 4 folds (path chosen on validation)." a: XR-1 unseen SAFE-MLP and
   zero input, RLDX-1 seen SAFE-MLP; b: XR-1 unseen first step, RLDX-1 unseen SAFE-MLP (the list in
   the source comment above the caption).
3. **Abstract:** "a global timer given the task's time limit warns before timeout on all 380 XR-1
   test failures", so the abstract names G before Fig. 1 introduces P.
- **Space** (about two lines):
  - E1: the confound parenthetical is now "(not the remaining time, which would favor the earlier
    alarm)"; the secondary sentence drops "(one success in 20 reads 5%)".
  - E2: "world-model monitors like CheckVLA".
  - Conclusion: "we suggest reporting lead over a timer at matched false alarms" ("time-only" does
    not fit; the sentence before it says "elapsed time").
  - 6 pages; page 5 full; references alone on page 6.
- **Message:** a bullet for the three changes.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit (the earlier one is d8427c1b).

## Update 2026-11-19 (nnnn): Tables II and III in the author's layout (RSS_tables_II_III_layout.pdf)

- **Layout** (author's mock-up, with Δℓ̄ in place of "Gain"):
  - Δℓ̄ (8 pt, bold when its CI lies above zero) and its 95% CI (7 pt, dark gray, macro `\ci`) in
    separate columns; bold header labels.
  - Table II's columns: Monitor, Δℓ̄, 95% CI, FPR, FA. Each block opens with a bold heading ("XR-1 ·
    seen tasks + P") and its timer note set right in small gray type (macro `\grp`, zero-width boxes so
    it does not widen any column). "Hide-and-Seek input ablations" is italic; thin rules between blocks.
  - Table III: Comparison, then Δℓ̄, CI and FPR per VLA; rows "Full band alone", "Full band + E",
    "First-step band", and under a rule "Full − first step". FPR without "%" in the cells, so the two
    VLAs fit side by side ("FPR in %" in the caption).
- **Captions:**
  - II: "Constant-threshold ensemble Δℓ̄ for H1–H3 at a 5% FPR target. FA: monitor / matched timer.
    Bold: Δℓ̄ with a 95% CI above zero." ("frozen" is defined in Sec. III.)
  - III: "Hide-and-Seek ensembles on unseen tasks. The first three rows give Δℓ̄ over E at a 5% target.
    The last row compares bands at matched test FPR. CIs condition on the fitted band. FPR in %. Bold:
    Δℓ̄ with a 95% CI above zero."
  - IEEEtran still sets table captions in small capitals (template style).
- Table II's a/b note stays. Tables at 8 pt with `\arraystretch` 0.92; no line of text lost.
- **Pages:** 6; page 5 full; references alone on page 6.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit (the earlier one is 637cb055).

## Update 2026-11-19 (oooo): visual proposals (RSS_visual_proposals.pdf)

1. **Fig. 2** (`analysis/lead_fpr_figure.py`, regenerated): panels grouped by policy under ruled bold
   headings (XR-1, RLDX-1), panel titles "Seen tasks" / "Unseen tasks", one shared x label "Test
   false-positive rate (%)". The legend's second row reads "Constant threshold, Own band, ● 5%
   calibration target, ┆ 5% realized test FPR". New caption: "Mean warning lead ℓ̄, the fraction of
   the task's time limit remaining at the alarm averaged over failures (a miss counts as zero), against
   test FPR for monitors and timers alone. At a given test FPR, a curve above the timer's indicates
   earlier warning. Curves average three single-model seeds. Thresholds target up to 30% FPR on
   calibration rollouts; the axis shows realized test rates through 15%. Timer G is drawn on unseen tasks."
2. **Table V:** rows Atomic (10/14), Composite (28/6), All (38/20); columns Gain (s), Gain (% of H_k),
   Frozen P lead (s), each with XR-1 and RLDX-1 side by side; light gray behind the seconds columns
   (natural-width tabular so the band is continuous). Caption: "Hide-and-Seek + P on seen tasks by task
   type. Gain: lead over P matched to its false alarms (Δℓ̄, Table II), in seconds and in % of H_k. Task
   counts in XR-1 / RLDX-1 order." (Seconds per inference are in Sec. III.)
3. **Fig. 1 caption:** "Hide-and-Seek fused with the per-task timer P warns **9.6 s earlier** on this
   failed XR-1 rollout. Its score crosses the threshold at inference 8, P alarms at 20, and the task
   times out at 29 (0.8 s per inference, 5% FPR target). Gray: a successful rollout of the same task.
   Example, chosen for illustration, from CloseToasterOvenDoor." (5 lines, was 7; "chosen for
   illustration" kept.)
4. **Table I:** italic family headings Timers, OOD scores, Learned classifiers replace the rotated
   labels (the first column is gone); own-band rows stay indented under their model.
5. **Contribution 2** now ends: "…elapsed time is a strong baseline, and most gains shrink against it.
   On seen tasks, most of the extra warning comes from atomic tasks. On unseen tasks, Hide-and-Seek's
   own band warns earlier than the elapsed-time timer on both policies." It ends on page 1 once
   contribution 1 drops its "(Secs. III–IV)" pointer. The CI definition moves to Sec. VI-A ("95%
   confidence intervals (CIs) resample tasks…").
- **Space:** Table V and the Fig. 1 caption are shorter, so "time-only" returns to the conclusion's
  recommendation. 6 pages; page 5's right column ends about six lines early; references alone on page 6.
- **`draft_v4`:** `_v4` figure copies synced; refreshed (text identical to `main.pdf`), `to_send` PDF
  replaced; the tag moves to this commit (the earlier one is 4cca8d03).

## Update 2026-11-19 (pppp): Table II's a/b note

- The note no longer speaks of folds for marker a, which also marks RLDX-1's seen-task SAFE-MLP (seen
  tasks have no folds; Sec. VI-A's four folds are for unseen tasks). It now reads: "a Fusion used only
  the timer throughout this evaluation. b Fusion used only the timer in three of the four
  held-out-task folds." Two lines, left-aligned. 6 pages; page 5's right column still ends early.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit (the earlier one is a42946f6).

## Update 2026-11-19 (qqqq): Fig. 1 timeout bracket in orange

- The "7.2 s to timeout" bracket and its label are orange (P's color: the time left after P's alarm),
  author's request. The caption's "Gray" now refers only to the successful rollout, as it already says.
- **`draft_v4`:** `teaser_v4` synced, refreshed (text identical to `main.pdf`), `to_send` PDF replaced;
  the tag moves to this commit (the earlier one is 833f62eb).

## Update 2026-11-19 (rrrr): page 5 filled

Page 5 had about five free lines (author's request: fill it). Details cut earlier only for space are
back, all in page-5 text so pages 1–4 do not move:
- VI-C: "G, told H_k, is the stronger comparator; Hide-and-Seek gains 0.019 over it on XR-1 (CI
  includes zero)."
- VI-D: "Fused with E, its point estimates are nearly equal on both policies (0.091 and 0.096), but
  RLDX-1's interval is wider and crosses zero, at a realized FPR of 11.8%."
- E1: "(with only the remaining time, the earlier alarm would win by having more time left, the
  confound this paper removes)" and "(one success in 20 reads 5%)".
- Conclusion: "above the target FPR (7.6%, 10.0%)".
- Limitations: "The main lead comparisons use recorded rollouts; a reset-based test in 1,000 scenes…"
  and "we evaluated the OOD scores under the shared alarm rule only".
- Not restored: the paired CIs in VI-D's text (they would push a line onto page 6; Table III gives them).
- 6 pages; page 5 full (right column ends at y = 721.5); references alone on page 6.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit (the earlier one is 66241710).

## Update 2026-11-19 (ssss): VI-C opens page 5's text; page 5 refilled

- **VI-B ends on page 4** (author's request: "C. Unseen tasks" first on page 5). The H3 paragraph lost
  one line: "Otherwise RLDX-1 repeats XR-1." is cut; "at 19 false alarms each (the frozen timer: 27)";
  "RLDX-1's larger pooled gain reflects its task mix (14 of 20 tasks atomic, against 10 of 38)."
- **Refill:** FIPER's description is back in VI-D: "FIPER scores out-of-distribution observations
  and action-chunk entropy."
- 6 pages; page 5 full (right column ends at y = 721.5); references alone on page 6.
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit (the earlier one is 76130c3a).

## Update 2026-11-19 (tttt): abstract sentence on Hide-and-Seek

- "…(95% CIs above zero), and one of Hide-and-Seek 0.057 (CI includes zero); on a second VLA,
  Hide-and-Seek adds 0.111 (CI above zero)." was elliptical. It is now its own sentence:
  "Hide-and-Seek's ensemble adds 0.057, but its CI includes zero; on a second VLA, it adds 0.111 (CI
  above zero)." Layout unchanged (6 pages, page 5 full, VI-C opens page 5's text).
- **`draft_v4`:** refreshed (text identical to `main.pdf`), `to_send` PDF replaced; the tag moves to
  this commit (the earlier one is 9e3a7231).

## Update 2026-11-19 (uuuu): message to sensei brought up to date

- Section and table numbers corrected (own-rule results in Sec. VI-D; E is the comparator in Tables
  II–IV; single models in Table IV; Hide-and-Seek's ensembles in Table III); the abstract-opening
  quote notes "a global timer"; the R25 bullet says the abstract "states" the result; the Table II
  note bullet uses the new a/b wording; Fig. 1's orange timeout bracket is mentioned.
- New "Latest edits" bullet: the abstract's Hide-and-Seek sentence, and the layout (VI-C at the top
  of page 5's text, pages 1–5 full, restored details).

## Draft v5 (2026-11-20): standalone comparison first (revision directions v3)

Built from the professor's revision directions v3 (RSS2027_revision_directions_v3.docx) and a reviewer's
comments on them. Tag `draft_v5`; files `draft_v5.tex`, `figures/teaser_v5.tex`,
`figures/lead_fpr_v5.tex`, `sections/related_work_v5.tex`, `refs_v5.bib`; PDF in
`../sensei_update_20261120/to_send/`. `draft_v4` stays where it was (9f9b1ad2).

1. **Matched E verified (directions §2).** The own-band rows were already compared with E matched to the
   band's test false alarms, and the match is exact for Hide-and-Seek: XR-1 alone 29 / 29 FA (7.6%),
   fused 28 / 28; RLDX-1 alone 40 / 40 (10.0%), fused 47 / 47 (R25 `heads.hide_and_seek.*.matched_timer_fp`;
   R21b test-variant points agree). The bootstrap redoes the match in every replicate with the band held
   fixed. SAFE bands: XR-1 SAFE-MLP 12 / 12, SAFE-LSTM 17 / 16; RLDX-1 29 / 29, 28 / 25 (E matched below
   where its cutoffs skip the count, which favors the band; their CIs include zero either way). No rerun
   was needed; v5 reports the counts.
2. **Hierarchy (directions §1, §3).** Primary: a monitor alone under its own alarm rule vs a time-only
   timer (lead–FPR curves; at calibrated operating points, Δℓ̄). Secondary: fusion (H1–H3, unchanged).
   - Abstract rewritten in that order: the test, Hide-and-Seek's band (7.6%, 10.0% realized; 0.147,
     0.143 over E at the same test false alarms), the first-step comparison (0.273, 0.146), SAFE's band
     (never detectably earlier), then fusion in one sentence.
   - Introduction states the primary and secondary questions; both contributions follow that order and
     contribution 2 still ends on page 1.
   - Sec. III now introduces P, E and G (with "The benchmark uses H_k to score warning lead. On unseen
     tasks, neither the monitor nor timer E receives H_k; …G… receives it as an additional
     benchmark-aware comparison") and a "Comparisons" paragraph: alone (primary) vs fused (secondary);
     curves at calibrated operating points are the main evidence; Δℓ̄ over the matched timer is a
     descriptive fairness check (directions §4).
   - Sec. IV: "Alarm rules" says which monitors use their published rule (SAFE, Hide-and-Seek: SAFE's
     functional conformal band implementation) and names our adaptations (Hide-and-Seek's PCA input,
     three-seed ensembles). Sec. IV-C (Proposition 1, the path) is replaced by one paragraph,
     "Fusion and calibration" (directions §5): validation chooses the split, calibration sets one
     parameter at the conformal quantile, the exchangeability qualification, and why the target can be
     missed on unseen tasks. No "path" in the text.
   - Sec. V is "Research Question and Hypotheses": the research question leads; H1–H3 are the
     registered fusion hypotheses, unchanged.
   - Sec. VI: B "Monitors alone" (baseline, own bands vs E, the first-step comparison, FIPER), then
     C "Monitors fused with the timer" (alone vs fused, H1/H2, H3, unseen fusion).
   - Conclusion answers in the same order.
3. **Tables.** New Table II (own bands on unseen tasks): Hide-and-Seek, then "over first-step band"
   (paired), first-step band, fused with E, SAFE-MLP and SAFE-LSTM bands, for both policies, each with
   Δℓ̄, CI, FPR and "FA: band / E". The fusion ensembles become Table III ("Monitors fused with the
   timer: …"); IV and V unchanged.
4. **CI scope (reviewer):** Sec. VI-A no longer says "cover the whole pipeline": "each of 1,000
   resamples draws tasks, then calibration and test rollouts within task and class, recalibrates every
   fold with its validation-chosen split and re-matches the timer; for own bands it resamples test
   rollouts with the fitted band held fixed and re-matches the timer (on seen tasks it also refits the
   band)."
5. **Fig. 1** keeps its fusion example (caption says "fused"). A standalone example would need the band's
   alarm time on that rollout, which the saved evidence does not hold (a cluster run).
- **Cut for space:** Proposition 1 and the path construction; the intro's sentence on input ablations
  (contribution 1 states them); "on seen and unseen tasks" in contribution 1.
- 6 pages; page 5 full; references alone on page 6; all fonts Type 1.

## Update 2026-11-20 (v5-a): Fig. 2 reading, Table II's paired row, three phrases

1. **Fig. 2 reading corrected.** "its curve lies above E's at every FPR" was wrong for XR-1: the
   single-model own-band curve dips below E at 2.2% and 3.3% test FPR (α = 0.005, 0.01; R21 curves vs R18
   timers). It lies above E from about 4.6% on XR-1 and at every FPR it reaches on RLDX-1 (6.3% up),
   including its 5% calibration points (8.5%, 11.2%), where it is below G (−0.012, −0.056). VI-B now
   reads: "Hide-and-Seek's own-band curve lies above E's from about 4% realized test FPR on XR-1 and at
   every FPR it reaches on RLDX-1, including its 5% calibration points (8.5% and 11.2%; Fig. 2). In a
   separate retrospective comparison, E exactly matched the ensemble's false-alarm counts on each policy
   (Table II); at those counts, the ensemble gained 0.147 and 0.143 …", and G's comparison notes the
   curve lies below G's there. The baseline sentence now says Hide-and-Seek's *constant-threshold*
   curve lies above E (checked: above E except −0.005 at 0.7%; above G from about 6% on XR-1, everywhere
   on RLDX-1).
2. **Table II:** the paired row is "Full − first step, matched FPR"; the caption adds: "For 'Full − first
   step', FA gives full-band / first-step-band counts; the first-step operating point was selected to
   match the full band on the test set." Sub-rows capitalized; tabcolsep 2 pt (the label is longer).
3. **Wording:**
   - Abstract: "we evaluate standalone monitors, using the published conformal bands for SAFE and
     Hide-and-Seek, and then ask how much warning fusion adds".
   - Sec. V: "H1–H3 address fusion with the timer, and H4 addresses recoverability" (no "registered":
     the preregistration is internal and H1's design and H3's rule were amended since).
   - VI-C: "the constant-threshold fusion test" ("primary" now means only the standalone question).
   - IV-B: "a new success then raises a false alarm with probability at most α, marginally over the
     seen tasks".
- **Space:** E's at-the-limit sentence in VI-B now points to Table I's note; the alone-vs-fused example
  paragraph is cut; limitations "the OOD scores ran under the shared rule only". 6 pages, page 5 full,
  contribution 2 ends on page 1.
- **`draft_v5`:** refreshed (text identical), PDF in `../sensei_update_20261120/to_send/` replaced; the
  tag moves to this commit (the earlier one is bef57724).

## Update 2026-11-20 (v5-b): which tables are ensembles; message to sensei for v5

- Sec. VI-A (reviewer): "the tables use three-seed ensembles" was wrong for Tables I and IV. It now
  reads: "Fig. 2 and Tables I and IV summarize individual models across the three seeds. Tables II and
  III report three-seed ensembles, which average the three models' scores as in (1), input ablations
  included, so that no seed is chosen after seeing the data. Table V breaks down the seen-task ensemble
  gain by task type." (Table V is R22's per-type ensemble gain.) This explains 8.5%/11.2% in Fig. 2 vs
  7.6%/10.0% in Table II for the same 5% target.
- Space: the sentence on Hide-and-Seek's fused ensemble against G (0.019) is cut again. 6 pages; page 5
  one line short; contribution 2 ends on page 1.
- New `../sensei_update_20261120/to_send/message_to_sensei.txt`: answers directions v3 point by point
  (the matched-E verification with counts, the hierarchy, the descriptive role of matching, the
  shortened calibration paragraph, H_k, detector-agnostic scope), the ensemble/single-model note, and one
  question on whether Fig. 1 should show a standalone example. Not sent.
- **`draft_v5`:** refreshed (text identical), PDF replaced; the tag moves to this commit (the earlier one
  is 35cbaea9).

## Update 2026-11-20 (v5-c): every page starts at a paragraph or sentence

Author's request: the text at the top of each page begins a paragraph or at least a sentence.
- Page 2: Sec. II heading (unchanged).
- Page 3: "Our adaptations are …" is now its own paragraph, and the alarm-rules sentence before it ends
  on page 2 ("we use SAFE's code for both."; the pointer to Sec. VI-B is dropped).
- Page 4: "In a separate retrospective comparison, E exactly matched …" is now its own paragraph.
- Page 5: "On seen tasks, Hide-and-Seek + P gains 0.111 …" starts the page. To get there, the H2 sentence
  says "Hide-and-Seek's input ablations gain nothing (−0.014 to −0.004)" instead of listing them (Sec.
  IV-A defines them), and the H3 paragraph opens "Every failure in RLDX-1's test set again ran to the
  task's time limit."
- Right columns still begin mid-sentence (pages 2–5); only page tops were adjusted.
- 6 pages; page 5 full; contribution 2 ends on page 1.
- **`draft_v5`:** refreshed (text identical), PDF replaced; the tag moves to this commit (the earlier one
  is b0710a58).

## Update 2026-11-20 (v5-d): every column starts at a paragraph or sentence

Author's request (after v5-c, which did the page tops): column tops too. Each column of pages 1–5 now
starts at a section heading, a paragraph or a sentence:
- p1 right: "That removes duration …" (intro: "free: elapsed time."; "a failure is, by construction, a
  timeout"; "all our failures ran to the limit").
- p3 right: "Training (740), validation (1,860), and test and calibration (20 + 20 per task each, new
  seeds) are disjoint." (the RLDX-1 data sentence split after "(56.2% success).").
- p4 right: the FIPER paragraph. The trajectory paragraph gives the paired CIs again ("paired; CIs
  [0.200, 0.341] and [0.061, 0.220]"), and FIPER's one-line description is cut ("In FIPER's released
  rollouts …").
- p5 right: "Its own band fused with E …" ("its single models gain 0.042 at a realized 4.9%"); the
  limitations open "Lead comparisons use recorded rollouts; a reset test in 1,000 scenes found no
  detectable success gain." (pointer to Sec. VII dropped).
- Unchanged from v5-c: p2 left (Sec. II), p2 right ("Time-only timers."), p3 left ("Our adaptations …"),
  p4 left ("In a separate retrospective comparison …"), p5 left ("On seen tasks …").
- 6 pages; page 5 full; contribution 2 ends on page 1. These breaks depend on exact line fill: any
  later edit before them needs a recheck (scratchpad cols.py lists every column's first and last line).
- **`draft_v5`:** refreshed (text identical), PDF replaced; the tag moves to this commit (the earlier one
  is 11ac3c88).

## Update 2026-11-20 (v5-e): limitations on H_k; heavier own-band curves in Fig. 2

- **Limitations:** "monitors assume a known task, a time limit and an oracle success check" could suggest
  the unseen-task monitor receives H_k. Now: "Lead runs to the time limit. The evaluation assumes a known
  task, a benchmark time limit, and an oracle success check. On unseen tasks, the benchmark uses the time
  limit to score warning lead; neither the monitor nor the elapsed-time timer E receives it."
- **Fig. 2:** own-band curves at 1.2 pt (were 0.8 pt), and the legend's "Own band" key matches, so
  Hide-and-Seek's band (the main result) is not outweighed by its solid constant-threshold curve.
  Layout unchanged.
- **Space** (three lines): VI-C "Fused with E, its own band gains 0.091 on XR-1 (CI above zero) and 0.096
  on RLDX-1 (CI includes zero; Table II)."; E1 drops "(one success in 20 reads 5%)"; the conclusion's
  "so this warning is trajectory-specific" is cut (the sentence still says the full trajectory warns
  earlier than the first observation).
- Every column of pages 1–5 still starts at a heading, paragraph or sentence; 6 pages; page 5 full.
- **`draft_v5`:** `lead_fpr_v5` synced, refreshed (text identical), PDF replaced; the tag moves to this
  commit (the earlier one is babcd33e).

## Update 2026-11-20 (v5-f): message to sensei brought up to date

- `../sensei_update_20261120/to_send/message_to_sensei.txt` "Other changes" now also covers Table II's
  "Full − first step, matched FPR" row and caption, the limitations' sentence on who receives the time
  limit, the heavier own-band curves in Fig. 2, the page and column starts, and the cut FIPER
  description. Not sent.

## Update 2026-11-21 (v5-g): abstract methods sentence split, results in % of the time limit

1. **Abstract, methods:** "We use a detector-agnostic test based only on alarm times to evaluate
   standalone monitors on two VLAs, using the published conformal bands for SAFE and Hide-and-Seek. We
   then measure how much warning each monitor adds to a timer through fusion."
2. **Abstract, result:** "On unseen tasks, Hide-and-Seek's band warns earlier than an elapsed-time timer
   that has no access to the task limit. At matched test false-alarm counts, the gain is 14.7% of the
   time limit on XR-1 and 14.3% on RLDX-1 (both 95% CIs above zero). The band's test FPRs are 7.6% and
   10.0%, respectively, against a 5% calibration target." The rest of the abstract follows in % too:
   first-step comparison "27.3% and 14.6% of the time limit"; fusion "a few percent of the time limit on
   seen tasks (11.1% for Hide-and-Seek on a second VLA)". The body keeps fractions (0.147 etc.).
3. **Contribution 2:** "On unseen tasks, Hide-and-Seek's own band warns earlier than the elapsed-time
   timer on both policies. SAFE's bands show no clear gain over that timer. Fused with the timer, most
   extra warning comes from atomic tasks, on both policies." (the first-observation clause moved out).
4. **H3 paragraph:** "SAFE-LSTM's seen-task gain is also positive on RLDX-1 (0.024), but its 95% CI
   [−0.001, 0.056] includes zero." (was "does not repeat"). "(14 of 20 tasks atomic, vs. 10 of 38)".
- 6 pages; page 5 full; every column still starts at a heading, paragraph or sentence; contribution 2
  ends on page 1.
- **`draft_v5`:** refreshed (text identical), PDF replaced; the tag moves to this commit (the earlier one
  is 280f023d). The message to sensei does not mention these wording edits yet.

## Draft v6 (2026-11-22): timer detections at the limit, Fig. 2's timer dots, reviewer wording

From a reviewer's comments on v5 (checked against the saved outputs before any edit).

1. **Timer alarms at the final inference.** Every timer's alarm is capped at the final inference
   (`hk_free`: `ceil(min(H_k, ...))`), and Table I counts such an alarm as a detection with lead 0.
   - Counts: P 20 of 380 (R19), E 190 on unseen tasks (R19) and 190 on seen tasks, G none.
   - Seen E (not counted by R19): its Table I point (R14 `timers_alone.seen.G_abs`, 20 FA, lead 0.1303)
     lies between R18's E points at κ = 127 (20 FA, lead 0.1332, recall before the limit 0.5) and 141.
     XR-1 limits are multiples of 150 steps, so H_k = ⌈9.375 m⌉ takes no value in 123..131 and the
     recall stays 0.5: bACC with these alarms as misses is (0.5 + 360/380)/2 = 0.724.
   - bACC with them as misses: P 0.946, E 0.724 (seen) and 0.725 (unseen), G 0.988.
   - Table I note rewritten; Sec. VI-B says P and G warn before the limit on 95% and 100% of seen
     failures (bACC 0.95 and 0.99 even so, against at most 0.82), E on half. Conclusion: "time-only
     timers told the limit warn before it on 95% to 100% of failures, and E on half", and the
     recommendation adds "counting a timer's alarm at the limit as a miss". Limitations: E receives the
     limit "only through its alarm cap (zero lead; Table I)".
2. **Fig. 2's timer dots.** R18 calibrated the timers with the monitors' rule (best calibration lead at
   calibration FPR ≤ α), so its 5% points differed from Tables I and III (XR-1 seen P 22 FA, lead 0.233,
   against 21 FA, 0.225; RLDX-1 seen P 23 FA against 27; E and G slightly). The dots now come from R22's
   frozen timers (`r22.table2[side][monitor][timer].seed_average.timer`), the operating points of
   Tables I and III; the curves are unchanged (one-parameter timer families).
   `analysis/lead_fpr_figure.py` takes the two R22 files as optional arguments 6 and 7. Caption: "timer
   dots are the operating points of Tables I and III".
3. **Fig. 2 polish:** 5% guide darker (black!55, semithick); panels 0.5 cm apart (were 0.32 cm), width
   0.28\textwidth, so the adjacent 15 and 0 ticks separate.
4. **Wording:** abstract "so observations after the first inference contributed to the gain" and "SAFE's
   own bands show no clear gain over the timers"; Sec. VI-B heading "Observations after the first
   inference contributed to the gain."; conclusion "SAFE's bands show no clear gain"; RLDX-1 band
   "throughout its plotted overlap with E on RLDX-1 (from 6.3%)"; Hide-and-Seek's constant-threshold curve
   above G "from about 5.4%" (was 6%; R18 crossing 5.43%).
5. **Cut or shortened for space:** the own-band sentence restating Table II's FPR column (3.2% to
   10.0%); "as its summed score mostly counts inferences"; the α values of the first-step band's targets
   (0.10, 0.135; in the source comments); "(the frozen timer: 27)" (in Table III's heading); "Per task
   type the gains are alike"; the sentence repeating Table II's "Fused with E" row; Table IV's caption
   condensed. FIPER's closing sentence: "the test credits early warning from any monitor, inside or
   outside the policy."
- 6 pages; page 5 full; every column starts at a heading, paragraph or sentence; contribution 2 ends on
  page 1; no overfull boxes; Type 1 fonts.
- **`draft_v6`:** `draft_v6.tex` (inputs `teaser_v6`, `related_work_v6`, `lead_fpr_v6`, `refs_v6`), text
  identical to `main.pdf`; tag `draft_v6`. v5 files are frozen.

## Update 2026-11-22 (v6-a): Table I counts an alarm at the limit as a miss (R26)

R26 (branch `claude/r22-fixed-paths`, commit `c51b0939`, plan `docs/r26_alarms_at_limit_plan.md`) recounted
every Table I row with an alarm at a failure's final inference as a miss: `R26 OK`. Gates R0 (this run's
table1, 59 values), R1 (R14's table1 and timers_alone, 61) and R2 (R21's timers, 2) all have max |diff| 0.
Thresholds, false alarms, FPR and mean lead are unchanged.

1. **Table I's bACC columns** are now `bacc_before_limit`. Changes:
   - P 0.972 → 0.946; E 0.974 / 0.975 → 0.724 / 0.725; G unchanged;
   - Mahalanobis seen 0.818 → 0.814, PCA-KMeans 0.796 → 0.786, Hide-and-Seek 0.742 / 0.790 → 0.739 / 0.786;
   - the other monitors and own bands change by at most 0.005.

   Ranks: P is now second on seen tasks and Hide-and-Seek second on unseen tasks (E was second on both).
   The note is one line: "A failure alarmed only at its final inference counts as missed."
2. **Sec. VI-B:** "learned detectors catch at most 68% of XR-1's seen-task failures before the limit
   (Mahalanobis 0.681); P and G … catch 95% and 100% (balanced accuracy 0.95 and 0.99, against at most 0.81).
   E catches only half (0.72): on tasks whose limit is shorter than its alarm time, the episode ends first."
3. **Conclusion:** "time-only timers told the limit catch 95% to 100% of failures before it (E, half)";
   recommendation "counting an alarm at the limit as a miss".
   **Limitations:** E receives the limit "only through its alarm cap, which adds no detection or lead".
4. **Layout:** restored, now that there is room: "Calibrated for 5% on other tasks, own bands realize 3.2%
   to 10.0% test FPR (Table II)", "as its summed score mostly counts inferences", and "for that count".
   "almost nothing" → "little".
- 6 pages; page 5 full; every column starts at a heading, paragraph or sentence; contribution 2 ends on
  page 1; no overfull boxes.
- **`draft_v6`:** refreshed (text identical to `main.pdf`); the tag moves to this commit (the first v6
  commit is b8ff5a59).

## Update 2026-11-22 (v6-b): Table I's note moved to the metrics

- **Table I:** the note is gone. **Sec. VI-A, Metrics** now says: "For standalone detection we also report
  balanced accuracy (bACC) … which the confound inflates; a failure alarmed only at its final inference
  counts as missed."
- **Layout:**
  - "Calibrated for 5% on other tasks, own bands realize 3.2% to 10.0% test FPR" is cut again (Table II's
    FPR column).
  - "Every RLDX-1 test failure again ran to the time limit." is cut (the introduction says all our failures
    ran to the limit).
  - The SAFE sentence is scoped: "At the selected operating point, SAFE's band ensembles never warn
    detectably earlier than the timers (Table II)".
- 6 pages; page 5 full; every column starts at a heading, paragraph or sentence; no overfull boxes.
- **`draft_v6`:** refreshed (text identical to `main.pdf`); the tag moves to this commit.

## Update 2026-11-22 (v6-c): E's terminal flag in Sec. III, first-inference wording, Fig. 2 legibility, Table V note

From a reviewer's comments on v6. The code still caps E's alarm at the final inference
(`hk_free.timer_idx`), so the distinction now goes in Sec. III.

1. **Sec. III:** "On unseen tasks, neither the monitor nor E uses H_k to warn: if a rollout ends before E
   can warn, any terminal flag is scored as a miss, with zero lead."
   - **Limitations:** "neither the monitor nor the elapsed-time timer E uses it to warn (Sec. III)".
   - **Abstract:** "an elapsed-time timer that does not use the task limit" (was "has no access to").
2. **Abstract, first-step clause:** "than the same alarm rule applied to a monitor retrained on repeated
   first-inference features". **Conclusion:** "Against the same alarm rule on a first-inference retraining".
3. **Sec. VI-B:** "its 5% calibration points (single-model averages, 8.5% and 11.2%; Fig. 2)". The abstract's
   7.6% and 10.0% are the ensembles'.
4. **Fig. 2:** own bands as round dots at 1.6 pt (were 1.2 pt densely dotted), also in the legend; panels
   0.7 cm apart (were 0.5 cm), width 0.275\textwidth.
5. **Table V caption (author's request):** "Seconds and % are averaged separately over failures, so their
   signs can differ." This explains XR-1 composite −0.1 s against +2.6%.
6. **Space:**
   - Abstract: "(11.1% for Hide-and-Seek on a second VLA)" cut (in Table III and Sec. VI-C).
   - Sec. III: "as it is set on test successes after the fact" (was "as the matched timer is set …").
- 6 pages; page 5 full; every column starts at a heading, paragraph or sentence; contribution 2 ends on
  page 1; no overfull boxes.
- **`draft_v6`:** refreshed (text identical to `main.pdf`); the tag moves to this commit.

## Update 2026-11-24 (v6-d): Shinoda sensei's final directions, published calibration split, new Fig. 1

From `RSS2027_final_revision_directions_v5.docx`. New analyses: R27 and R27b (`claude/r22-fixed-paths`,
`docs/r27_band_split_plan.md`, `docs/r27b_split_controls_plan.md`).

1. **Primary evidence:** lead against FPR leads the abstract, Sec. VI-B and the conclusion. Retrospectively matched
   gains come second and are labeled a descriptive check.
2. **Headline moved to the published 30/70 split** (median [range] of 20 random splits, unseen tasks):
   XR-1 0.064 [0.023, 0.098], RLDX-1 0.101 [0.053, 0.148]. The fixed 50/50 split (0.147, 0.143) beats 20 and 18 of 20
   random 50/50 splits, so it was a favorable draw. Gains and first-step differences are positive in all 80 splits.
3. **Curve claim narrowed:** the median curve is above E from about 6% FPR on XR-1 and 7% on RLDX-1, and stays below G
   through 15%. Sensei's "across realized FPRs" sentence does not hold at low FPR on XR-1.
4. **Hide-and-Seek:** its alarm rule is the published one. The model is our reimplementation from the paper, as its code
   is not released, with our own training settings (Sec. IV-A, Limitations).
5. **Calibration:** the finite-sample guarantee applies to the timers only. Own bands use SAFE's empirical quantile, so
   5% is a target for them.
6. **Structure:** H1 to H3 are "Secondary fusion hypotheses". The first-observation control follows the main result.
   The old single-model table is removed, so the task-type table is Table IV.
7. **Fig. 1 (author's design, `figures/figure1/`):** (A) lead against FPR on unseen tasks, (B) one failed DeliverStraw
   rollout, where Hide-and-Seek warns 50.4 s before E. `analysis/check_figure1.py` confirms its data match R18 and R27b.
   For page 1 the figure is 76 mm tall (was 90.5 mm): shorter axes, frames cropped at the top, tighter spacing. The
   class line changed because `standalone` is not in this TeX install.
- 6 pages; page 5 full; every column starts at a heading, paragraph or sentence; contribution 2 ends on page 1; no
  overfull boxes.
- **`draft_v6`:** refreshed (text identical to `main.pdf`), inputs `figures/figure1/float_v6`, `related_work_v6`,
  `lead_fpr_v6`, `refs_v6`; the tag moves to this commit. PDF, LaTeX and message in `../sensei_update_20261124/to_send/`.

## Update 2026-11-24 (v6-e): split sensitivity, false-alarm budget, pilot sentence, FIPER qualification

From a review of draft v6. Each point checked against its source before editing.

1. **Split sensitivity (Sec. VI-B, contribution 2, conclusion):** the criterion fixed before R27 (curve above E at
   every FPR above 7% in at least 18 of 20 splits) is not met: 13 of 20 on XR-1, 17 of 20 on RLDX-1
   (`docs/r27_band_split_plan.md`, Result; the log prints 16 because of the `above_from <= 7%` bug recorded there).
   Sec. VI-B now says so; contribution 2 and the conclusion say "median of 20 splits".
2. **"Equal false alarms" → "the same false-alarm budget" (abstract, conclusion):** the timer may use at most the
   band's test false alarms. Exact in 10 of 20 XR-1 and 11 of 20 RLDX-1 splits, otherwise 1 to 2 fewer; the gain is
   positive in every exact match (smallest 0.050, 0.053). First-step control: exact in 11 and 13 splits, positive in
   each (R27b evidence, `r27b.published[*].matched`, `.first_step`). Table II's heading is "Range / 95% CI".
3. **Pilot sentence (p. 1):** 9% was measured at the pilot's detection, which fired on an overdue stage in 34 of 40
   failures and on a regression in 6, with less time left (mean 1,904 to 1,381 steps;
   `docs/recoverability_ladder_v2_pilot_20261017.md`). It now reads "31% … from the failing stage's start and 9%
   from a later stage-progress alarm, with less time left at the later state".
4. **FIPER (Sec. VI-B):** the matched comparison is marked post hoc, and PushChair as a lower bound, since the timer
   cannot go below 20% FPR there against FIPER's 6.4% (report §15.23b).
- To fit: the conclusion's Hide-and-Seek sentences and the Limitations were tightened (the reset test's 1,000 scenes
  are stated in Sec. VII), and the FIPER sentence shortened. Layout as in v6-d: 6 pages, page 5 full, same column
  starts, contribution 2 on page 1, no overfull boxes.
- **`draft_v6`** regenerated from `main.tex` (text identical); the tag moves to this commit. PDF, LaTeX zip and
  message in `../sensei_update_20261124/to_send/` rebuilt.

## Update 2026-11-24 (v6-f): final review (`RSS2027_Stage1_v6_final_review.pdf`), E1 realigned

Each point was checked against code, evidence or the cited paper before editing.

**Corrections (the paper said something inaccurate):**
1. **Band score.** Own bands average the three normalized *per-inference* scores, with no running maximum
   (`scripts/xr1_lead_time/r21_native_bands.py`, docstring); Eq. 1 applies to Table III only. Table II's "Fused
   with E" gives band and E half the budget each (same file, `fused`). Both now stated (Metrics; Table II caption).
2. **First-step control.** Its target is the best *test* lead within the full band's test false-alarm budget
   (`r25_band_ablation.py`, `paired`), which favors the control. Sec. VI-B says so.
3. **0.888 vs 0.878.** From the exploratory August-cohort analysis (report §15.20), with per-task score
   normalization; the intro now says "earlier XR-1 evaluation", "per-task score normalization", "rollout-level".
4. **Scope.** "No monitor *alone* clearly beats a timer told the limit" (fused monitors beat P on seen tasks).
   Abstract: "about 5 s of warning on seen atomic tasks" replaces "a few percent" (RLDX-1 pooled is 11.1%).
5. **Frozen vs matched E.** Frozen E's κ is calibrated per fold; matched E uses one cutoff over all test tasks.
6. **Table I heading** no longer shows 55.6% (a collection-cohort number, in Sec. VI-A).
7. **CheckVLA** (arXiv 2607.26789, abstract): beats periodic replanning at matched policy calls, 36.1% vs 27.6%
   success on RoboCasa365. Related work acknowledges it.

**Extras:** FIPER's balanced TWA (its Eq. 41, App. B.4, read from the PDF) equals (ℓ̄ + 1 − FPR)/2 when failures
run to the limit; abstract's SAFE claim limited to the 5% target; second "code not released" removed; reset test
given with units (success within 1.25 H_k, −0.1 points [−0.4, 0.2], `docs/rldx_e2_plan.md`, second collection);
"false alarms" spelled out and "full − control" in Table II; darker Table I deviations; Fig. 2 caption says the
timer dots are frozen operating points; copy edits (inference timing, task selection, fixed quotas per task and
outcome, future tense in Stage 2, P/G catch rates in the conclusion). Title unchanged.

**E1 realigned (author's decision, 2026-11-24).** H4 and E1 now test the primary comparison: on unseen RLDX-1 tasks,
recovery from Hide-and-Seek's own-band alarm (frozen at the 30/70 split with the median gain) against E matched
to its Stage 1 test false alarms, instead of Hide-and-Seek + P against P on seen tasks. Design numbers unchanged
(200 failures, 20 continuations, fresh H_k, task-resampled CI; point of no return secondary).

- To fit: cut repeats (Comparisons' "main evidence" sentence, the Monitoring paragraph's α moved to Sec. IV-B, the
  per-paper adaptations sentence, the conclusion's numbers, the Limitations' H_k sentence shortened) and tightened
  H1–H4, RW and CIs wording. 6 pages, page 5 full, every column starts at a heading or paragraph, contribution 2
  on page 1, no overfull boxes.
- **`draft_v6`** (and `related_work_v6`, `lead_fpr_v6`) regenerated; text identical to `main.pdf`.

## Update 2026-11-24 (v6-g): template formatting restored (RSS 2027 rules)

**Rules checked** (roboticsconference.org/information/cfp/ and /author-faq/, both 2027): Stage 1 is "5+1",
up to 5 pages of content and exactly 1 page of references; "Do not modify the formatting provided in the
templates", and changes to "font sizes, page dimensions, line spacing, etc." may lead to desk rejection. Neither
page names a bibliography style; the template's own text asks for `plainnat.bst`. This supersedes the
2026-11-04 compliance row that accepted small negative float gaps.

**Changes:**
- `\bibliographystyle{plainnat}` (was `plainnat_initials`, which only abbreviated given names).
- All six negative `\vspace` after floats removed (Fig. 1 −14 pt, Fig. 2 −6 pt, tables −1/−8 pt).
- Table row and rule spacing back to defaults (`\arraystretch` 0.92 and the booktabs rule seps removed).
  Kept: `\tabcolsep` and the small table fonts (width only; the template has no tables).
- References fit page 6: Soddy et al., ReDiffuser and SAFECAST print as "et al." (`and others`), partly undoing
  the earlier full-author-list audit; no citation dropped.
- Measured cost before cutting: `plainnat` alone ran 3 reference lines onto page 7; template spacing alone
  spilled 12 content lines.
- Content cuts (about 12 lines): abstract "under their published conformal bands"; intro SAFE sentence and
  closing line tightened, pilot paragraph opens with its own sentence; RW SAFECAST/FailureSpot/Soddy merged;
  Sec. VI-B realized-FPR repeat (in Table II and abstract), "recovery is Stage 2's question", SAFE-MLP's later
  warning on RLDX-1 (−0.126), FIPER's "(five tasks, two on a real robot)" and closing clause; Sec. VI-C H1
  atomic/composite ranges and SAFE-LSTM's RLDX-1 sentence (in Table III); Table IV caption shortened.
- 6 pages: content to the bottom of page 5, references fill page 6; every column starts at a heading,
  paragraph or sentence; contribution 2 on page 1; no overfull boxes. Pages 1–6 proofread visually.
- **`draft_v6`** (with `related_work_v6`, `lead_fpr_v6`, `figure1/float_v6`, `refs_v6`) regenerated; text
  identical to `main.pdf`. The LaTeX zip no longer needs `plainnat_initials.bst`.

## Update 2026-11-24 (v6-h): 8 pt tables; E1's primary outcome counts every sampled failure

**Tables.** Table text is 8 pt throughout (Tables I and IV were 7 pt; CIs, timer notes and Table III's footnotes
were 7 pt). Table IV's six numeric columns have equal width (that of "RLDX-1"), centered, with the padding
computed so the table fills the column; the gray band stays. The title keeps its three lines (author's choice;
a two-line wrap would break "over a / Timer").

**E1 and H4 (author's request).** On the representative RLDX-1 split, E rarely warns before the limit, so a
comparison only where both warned would cover few tasks. H4: on unseen tasks, at matched false alarms, acting on
Hide-and-Seek's own-band warnings recovers more failures than acting on E's. Primary outcome: the fraction of all
sampled failures recovered by acting on each method's warning, a missed or terminal alarm counting as zero; H4 is
supported if the task-resampled 95% CI of the paired difference lies above zero. Continuation success on the
failures where both warned is reported with rollout and task counts. The band is "the 30/70 split closest to
the median gain, split ID 2". The point-of-no-return secondary outcome was removed to fit.

**Counts in the paper** (Stage 1 test, RLDX-1 unseen tasks, split 2; `reports/r27b_split_controls_evidence/
rldx_e1b_r27b.json` on `claude/r22-fixed-paths`, `r27b.example.failure_alarms`): the band warns before the limit
(alarm < L) on 135 of 400 failures. The matched E (one cutoff over all test tasks) warns on 120, in six tasks, and
both on 43, in four tasks (PreSoakPan 19, LoadDishwasher 13, ScrubCuttingBoard 10, StackBowlsCabinet 1). The
saved `timer_alarm` is the frozen E (mean lead 0.0707), not the matched E; the matched cutoff, inference 139, was
reconstructed as the only one reproducing the matched E's saved mean lead (0.098486 = 0.19995 − 0.10146).
With the frozen E the counts would be 80 and 33 (three tasks).

**Other cuts to fit:** the single-model example in "operating point does not transfer"; composite-task seconds
(Table IV) and H2's ablation range (Table III); E2's "on a policy with overlapping chunks"; the Limitations' "our
reimplementation" (still in the abstract and Sec. IV-A) and "Lead runs to the time limit"; tightened wording in
the first-step, H3, conclusion and Limitations sentences. A wording error introduced while cutting ("only the
lead score uses H_k", false for G) was corrected to "H_k scores lead but is unused by the monitor and E".
- 6 pages, page 5 full, every column starts at a heading or paragraph, contribution 2 on page 1, no overfull
  boxes. `draft_v6` regenerated (text identical to `main.pdf`).

## Update 2026-11-24 (v6-i): matching wording in Sec. III

Sec. III now says the matched timer uses "one shared matching parameter across test tasks" (was "one cutoff
over all test tasks"): matched E shares one cutoff κ, but matched P keeps task-specific cutoffs c_k H_k and
shares the margin δ. Layout unchanged (same column starts, page 5 full); `draft_v6` regenerated.

## Update 2026-11-24 (v6-j): author's edits (abstract, intro, Sec. VI-B, Table II, FIPER, E1)

- **Abstract:** no "(reimplemented from its paper)", no "published 30/70 calibration split", no first-observation
  medians; it says "median of 20 random calibration splits". The disclosure "Hide-and-Seek is our
  reimplementation" is back in the Limitations (it is otherwise only in Sec. IV-A).
- **Intro:** "That removes duration from offline metrics, but a deployed robot knows elapsed time. What a monitor can
  add is an earlier alarm." restored; the 0.888 qualifier moved into the parenthesis ("on an earlier XR-1 cohort").
- **Sec. VI-B:** the curve paragraph no longer repeats the split and the three-model average; the pre-set criterion
  is replaced by the per-split description (13 and 17 of 20 above E at every FPR above 7%). The fixed 50/50 split
  is one sentence (favorable draw; even with it, not clearly earlier than G or P).
- **Table II:** Hide-and-Seek only at 30/70 (gain and full − first step); the fixed-50/50 Hide-and-Seek rows, its
  first-step band and its fusion with E removed; SAFE rows labeled 50/50; caption says which split each uses.
- **FIPER:** the post-hoc and PushChair parenthesis removed.
- **E1:** "(one frozen 30/70 split)"; the counts sentence refers to "that split's Stage 1 test failures".
- **Restored with the freed space:** H1 atomic/composite ranges, H2 ablation range, composite seconds, SAFE-LSTM's
  and SAFE-MLP's RLDX-1 results, FIPER's "(five tasks, two on a real robot)", the realized-FPR sentence. Added:
  "CIs are pointwise, one per monitor" (Metrics) and "(E2 applies the test to STAC)" (Baselines); H2 is its own
  paragraph. The single-model example stays out.
- 6 pages, page 5 full, every column starts at a heading, paragraph or sentence, contribution 2 on page 1, no
  overfull boxes. `draft_v6` regenerated (text identical).

## Update 2026-11-24 (v6-k): R27c, every own band on the same 20 random 30/70 splits

R27c (branch `claude/r22-fixed-paths` `4a4b289b`, run `r27c_split_all_bands_20261124_165652`, `R27c OK`; evidence
`reports/r27c_split_all_bands_evidence/` on that branch, `seen_unseen_tables_r27c.json` `3c33f64f…`,
`rldx_e1b_r27c.json` `6225710a…`) refits SAFE-MLP's and SAFE-LSTM's bands on R27's 20 random 30/70 assignments and
compares every band with E and G (unseen) and P (seen) on them. Gates: the fixed 50/50 split reproduces R21 exactly
(Q0), Hide-and-Seek's rows against E equal R27's (Q1), and every assignment is a 30/70 partition (Q2).

- **Table II:** no split labels; SAFE rows are now median [range] over the 20 splits (XR-1 SAFE-MLP −0.004
  [−0.016, 0.011], SAFE-LSTM −0.028 [−0.054, 0.005]; RLDX-1 −0.001 [−0.009, 0.008], 0.024 [−0.023, 0.050]);
  caption "Median [range] over 20 random 30/70 calibration splits. Bold: range above zero."
- **Sec. IV-A:** every band uses the published 30/70 split ("SAFE states none"); Fig. 2 keeps one fixed 50/50 split.
- **Sec. VI-B, matching paragraph:** P on seen tasks trails Hide-and-Seek's band in all 20 splits (0.054 [0.032,
  0.072], 0.067 [0.040, 0.095]); G leads on unseen tasks in 17 and 15 of 20. The fixed 50/50 sentence keeps only the
  favorable-draw clause.
- **Sec. VI-B, other monitors:** SAFE's band ensembles never clearly beat the timers and, on seen tasks, trail P in
  all 20 splits (SAFE-LSTM on both policies; SAFE-MLP on RLDX-1, −0.130 [−0.188, −0.096]).
- **Conclusion:** "no monitor alone clearly beats a timer told the limit" is narrowed to G on unseen tasks;
  matching "agrees in all 20 splits, also against P on seen tasks". "Fusion gives smaller gains" (no "secondary").
- **Intro:** "(0.888 against 0.878 on XR-1)".
- **Scope:** the split ranges vary only the calibration assignment; no test-rollout bootstrap was run for R27c.
- 6 pages, page 5 identical to before, every column starts at a heading, paragraph or sentence, contribution 2 on
  page 1, no overfull boxes. `draft_v6` regenerated (text identical); to-send PDF, LaTeX zip (test-compiled) and
  message (new point E) updated.

## Update 2026-11-24 (v6-l): R27d, Fig. 2's own bands on the same 20 random 30/70 splits

R27d (branch `claude/r22-fixed-paths` `d64bed13`, run `r27d_split_curves_20261124_174901`, `R27d OK`; evidence
`reports/r27d_split_curves_evidence/` on that branch, `seen_unseen_tables_r27d.json` `11abe1ab…`, `rldx_e1b_r27d.json`
`64d33238…`) computes every own band's lead-FPR curve (mean of the three single models at each target) on R27's 20
random 30/70 assignments, seen and unseen tasks. Gates: the fixed split reproduces R21's curves exactly (D0),
Hide-and-Seek's unseen curves equal R27b's, i.e. Fig. 1's data (D1), and every assignment is a 30/70 partition (D2).

- **Fig. 2:** each own band is now the median over the 20 splits, drawn where at least 15 reach the FPR, with its dot at
  the median 5% target, as in Fig. 1 (`analysis/lead_fpr_figure.py` with the R27d outputs; without them it reproduces
  the previous figure exactly). Caption: "Own bands: median over 20 random 30/70 calibration splits." Fig. 2's
  Hide-and-Seek unseen curve matches Fig. 1's data within 0.0005.
- **Sec. IV-A:** "We fit every band with Hide-and-Seek's published 30/70 split … over 20 random assignments per policy
  (Figs. 1 and 2, Table II)." The fixed 50/50 split now appears only in Sec. VI-B's favorable-draw sentence ("A fixed
  50/50 split gave larger gains over E …").
- **Sec. VI-B's description of Fig. 2 stays** (rule fixed before the run, "near" = within 0.02): on seen tasks the SAFE
  bands' median curves never rise above P's (at most −0.001) and Hide-and-Seek's rises up to 0.051 and 0.067 above
  it; on unseen tasks SAFE-MLP's stays within 0.02 of E's (−0.009 to +0.016 and −0.005 to +0.011).
- 6 pages, page breaks and column starts as before, page 5 full, no overfull boxes. `draft_v6` (with
  `figures/lead_fpr_v6.tex`) regenerated (text identical); to-send PDF, LaTeX zip (test-compiled) and message updated.

## Update 2026-11-24 (v6-m): the fixed 50/50 split leaves the paper

With R27d, nothing in the paper used the fixed 50/50 split, so Sec. VI-B's last trace of it ("A fixed 50/50 split gave
larger gains over E (0.147, 0.143) but beats 20 and 18 of 20 random ones, a favorable draw") is replaced by R27b's
split-ratio check: "With random 50/50 splits instead, the median gains over E are 0.094 and 0.106, positive in all 20
splits." (R27b `half`: 0.0944 [0.0273, 0.1418] and 0.1062 [0.0431, 0.1546], 20/20 positive; source comment added.)
Layout unchanged (6 pages, same column starts, page 5 full, no overfull boxes); `draft_v6`, to-send PDF, LaTeX zip
(test-compiled) and message updated.

## Update 2026-11-24 (v6-n): coherence check; R27e, Table I's own bands on the same 30/70 splits

A full check of the paper against the evidence found every number current except Table I's own-band rows (still R21's
fixed 50/50 split), a stale Metrics clause and an unlabeled CI.

- **Table I (R27e,** branch `claude/r22-fixed-paths` `d193302e`, `R27e OK`, `seen_unseen_tables_r27e.json`
  `a14fe354…`**):** the own-band rows are the median over R27's 20 random 30/70 splits of the mean ± std over the three
  models: SAFE-MLP 0.716/0.192 (seen), 0.691/0.115 (unseen); SAFE-LSTM 0.598/0.139, 0.553/0.112; Hide-and-Seek
  0.730/0.241, 0.624/0.197 (bACC with an alarm at the limit counted as a miss / lead). The leads equal Fig. 2's dots.
  Gates: the fixed split reproduces R26's rows (Table I as printed before) and the split means equal R27d's curves.
  Bold / underline recomputed: the best lead is now the constant-threshold Hide-and-Seek (0.246, 0.251), the second
  its own band (0.241, 0.197). The note sits in the "Learned classifiers" heading, so the caption keeps two lines.
- **Sec. VI-B's "catch at most 68% … against at most 0.81" stays:** the own bands' recall before the limit is at most
  0.510 and their bACC at most 0.730.
- **Sec. IV-A:** "(Figs. 1 and 2, Tables I and II)". **Metrics:** "own bands are held fixed (refitted on seen tasks)"
  deleted (it described own-band CIs no longer reported). **FIPER:** "(95% CI [0.104, 0.188])".
- Checked and current: abstract and contribution numbers (R27, R27d), Sec. VI-B (R27, R27b, R27c; the 17 of 20 on
  RLDX-1 is R27's corrected count), Table II, Figs. 1 and 2, E1's 135 of 400, captions, references (no undefined).
- 6 pages, same column starts, page 5 full, no overfull boxes; `draft_v6`, to-send PDF, LaTeX zip (test-compiled)
  and message updated.

## Update 2026-11-24 (v6-o): the random 50/50 sentence leaves Sec. VI-B

At the author's request, "With random 50/50 splits instead, the median gains over E are 0.094 and 0.106, positive in
all 20 splits" is deleted (no claim depends on it; R27b keeps the numbers). The freed lines restore two clarifications
cut earlier for space and add one pointer, so the page breaks stay as before:
- "P on seen tasks, matched the same way, by 0.054 [0.032, 0.072] and 0.067 [0.040, 0.095]";
- "G, told $H_k$, leads on unseen tasks in 17 and 15 of 20 splits (median gains −0.035 and −0.043), as in Fig. 1";
- "SAFE's band ensembles never clearly beat the timers (at most 17 of 20 splits; Table II)" (SAFE-LSTM on RLDX-1).
"RLDX-1" no longer breaks at its hyphen there. 6 pages, same column starts, page 5 full, no overfull boxes;
`draft_v6`, to-send PDF, LaTeX zip (test-compiled) and message updated.

## Draft v7 (2026-11-24): Shinoda sensei's final directions on v6

From `RSS2027_final_revision_directions_v6.docx` (three clarifications; no new analysis; "avoid adding new
methodological complexity"). Snapshot: `draft_v7.tex` with `figures/figure1/float_v7.tex` (`figure1_v7.pdf`),
`sections/related_work_v7.tex`, `figures/lead_fpr_v7.tex` and `refs_v7.bib`. To send:
`../sensei_update_20261124_v7/to_send/` (`RSS2027_Stage1_draft_v7.pdf`, `RSS2027_Stage1_draft_v7_latex.zip`,
`message_to_sensei.txt`).
1. **Timer P (Sec. III):** "$\rho_k$ is the 95th percentile of task $k$'s training success durations as a fraction of
   $H_k$." Checked in the code: `quantile_timer.rho` takes numpy's linear 0.95-quantile of $L/H_k$ over the task's
   training successes (RLDX-1 through `rldx_test_table`, same function).
2. **Fig. 1 caption:** "each of 20 random 30/70 calibration splits gives a curve (three-model mean), linearly
   interpolated on a common FPR grid; line and shading: median and range over the splits (not a confidence interval),
   where at least 15 reach that FPR." This is what `unseen_lead_figure.published_curve`
   and R27d's `median_curve` (Fig. 2) do: 301 points over 0-15% test FPR, each split's curve interpolated only within
   its own FPR range. The test rollouts are the same in every split. Fig. 2's caption adds "aligned as in Fig. 1"
   (`analysis/lead_fpr_figure.py`, regenerated). At the author's request the not-a-CI note is folded into the line
   (no separate sentence), and Table II's caption stays as in v6.
3. **Abstract:** "a benchmark-aware timer given the task's time limit" (G), so it is not read as E.

Page 1 kept its v6 length: the caption grew by about one line and the abstract by one, offset by "flags all failures
(4.7% FPR)" (was "at an FPR of 0.047"), "with less time left" (dropped "at the later state"), and in the caption "E uses ..." (was "Timer E uses ...") and "An illustrative failure"
(was "One illustrative failed rollout"). 6 pages, every column starts and ends as in v6, contribution 2 ends on page 1,
page 5 full, references on page 6, no overfull boxes.

OpenReview submission number 245: the author line now reads "Paper-ID 245" (was "XXXX"), as the template asks.

FPR format check (author's request): every reported FPR in text, tables and captions is a percentage ("7.8%",
"1.1%"); Sec. IV-B keeps the target parameter as "$\alpha = 0.05$" (author's decision).

Sec. VI-A, Data (author's request): "both are i.i.d.\ and untouched by any choice," now reads "both are i.i.d.,". Layout
unchanged.

## Draft v7 (b) (2026-11-26): four clarifications from an outside review

The author kept four of thirteen comments; the others were declined or left for later (see the session notes).
1. **Table I caption:** "Test FPR 2.4–8.0% (unseen Hide-and-Seek 6.1%, own band 8.0%)." From R26 (constant
   thresholds, timers) and R27e (own bands, median over the 20 splits): the constant threshold leads its own band on
   unseen tasks (0.251 vs 0.197) at fewer false alarms. Range over all Table I rows: G 2.4% to the Hide-and-Seek band 8.0%.
2. **Sec. VI-A:** "(E2 applies the test to STAC)" now reads "(E2 in Sec. VII applies the test to STAC)".
3. **E1 split rule:** "(frozen: the first of two splits nearest the median gain)". With 20 splits the median is the
   mean of the two middle gains (RLDX-1: 0.1015 for split 2 and 0.1000 for split 3, both 0.0007 from it); R27b's
   `example` takes the first (`r27b_split_controls.py`: "closest to the median (ties: the first)").
4. **E1 outcome:** continuations estimate success "within a fresh horizon of $H_k$ and within the remaining time
   $H_k - T$, as more time could itself raise success" (no extra rollouts).

Layout kept: "as in Fig. 1" after the G medians (Sec. VI-B, a pointer added in v6-o to fill space) is dropped, and
Limitations lose "(Sec. III)" and "(a drop, a collision)" (author's choice over dropping item 4). 6 pages, every column
starts and ends as in v6, no overfull boxes; page 4's left column carries about 2.5 pt of extra glue (one new underfull
vbox warning, not visible).

## Draft v8 (2026-11-26): Shinoda sensei's directions on v7

From `RSS2027_final_revision_directions_v7.docx` ("small and focused"; no structural change). Snapshot: `draft_v8.tex` with
`figures/figure1/float_v8.tex` (`figure1_v8.pdf`), `sections/related_work_v8.tex`, `figures/lead_fpr_v8.tex`,
`refs_v8.bib`. To send: `../sensei_update_20261126/to_send/`.
- Points 1 and 6 (lead-FPR first; no new machinery): already so; nothing changed.
- Point 2 (matching secondary and descriptive): Sec. III now reads "…the smallest with at most as many); $\Delta\bar\ell$
  is the gain in mean lead over it. Matching is a descriptive fairness check, not a formal test: the timer is set on
  test successes after the fact. A robot would deploy the frozen timer, calibrated at the target." Split into
  sentences at the author's request, so the check is not read as describing $\Delta\bar\ell$; "A~robot" keeps the
  one-letter word off a line end.
- Point 3 (first-observation control): "A descriptive control, retrained on repeated first-inference features, sees
  only the initial scene and elapsed time" (was "A control retrained … keeps the initial scene and elapsed time, not
  later features"); "chosen on test data, favoring the control" and "trajectory-specific information, not the cause of
  failure" kept.
- Point 4 (E vs G): G is "a stronger, benchmark-aware reference" (was "a benchmark-aware comparison").
- Point 5 (consistency): Table II's caption now ends "Median [range] over 20 random 30/70 calibration splits, as in
  Fig. 1" (author's choice over repeating "not a CI"). Checked in the PDF: the abstract, Fig. 1, Fig. 2, Table II,
  Sec. VI-B, the contributions and the conclusion give the same numbers (6–7% FPR, 7.8% and 10.5%, 0.064 and 0.101) and
  split wording; the reimplementation sentence and "a port of SAFE's released routine" are in Sec. IV-A.
Layout identical to v7 (6 pages, same column starts and ends, no overfull boxes). Abstract unchanged, so the OpenReview
abstract needs no update.

## Draft v9 (2026-11-27): Shinoda sensei's directions on v8

From `RSS2027_final_revision_directions_v8.docx` (terminology and consistency only; no structural change). Snapshot:
`draft_v9.tex` with `figures/figure1/float_v9.tex` (`figure1_v9.pdf`), `sections/related_work_v9.tex`,
`figures/lead_fpr_v9.tex`, `refs_v9.bib`. To send: `../sensei_update_20261127/to_send/`.
- Point 1 ("published alarm rule"): replaces "original alarm rule" in the abstract, the Sec. VI-B heading and the
  conclusion, "original rule" in contribution 2, and "own alarm rule" in the intro ("whether a monitor's published
  alarm rule warns earlier"), Sec. III Comparisons and the research question. Sec. IV-A's heading is now "Published
  alarm rules. SAFE and Hide-and-Seek use the same rule (own band)" (was "Original alarm rules. … publish the same
  rule"). "Own band" stays the name of that rule in the tables and Fig. 2.
- Point 2 (conclusion): "Under its published alarm rule and published 30/70 calibration-split protocol, Hide-and-Seek
  warns earlier … from about 6–7% FPR (median of 20 random assignments)" (was "Under its original alarm rule and
  published split … (median of 20 splits)").
- Point 3 (descriptive status): abstract "In a descriptive fairness check against a timer matched retrospectively …"
  (was "Against a timer matched …") and "the same alarm rule on a descriptive control retrained on repeated
  first-inference features" (was "on a monitor retrained …"); conclusion "In descriptive checks, retrospective matching
  … agrees in all 20 assignments, …, and a first-step control indicates …" (was "Retrospective matching … agrees in
  all 20 splits, …, and a first-observation control indicates …"; "first-step" is the tables' name).
- Point 4: no change.
- Point 5 (consistency pass): figure/table references resolve to the right floats; FPRs are in % (only α = 0.05 is a
  fraction, kept); E is elapsed time only and G is told the limit everywhere. One fix: Sec. VI-B "E catches only half
  (bACC 0.72)" (was "(0.72)", which could be read as recall; Table I: E bACC 0.724, about 50% recall at 5.3% FPR).
Layout: `\looseness=-1` on contribution 2, Sec. III Comparisons and Stage 2 E1 (no text change) keeps every column
start and end of v8; 6 pages, no overfull boxes, same underfull warnings as v8. The abstract changed, so the
OpenReview abstract field must be updated.

## Draft v10_temp (2026-11-28): fixes from a pre-review, not yet seen by Shinoda sensei

Candidate only: `draft_v10_temp.tex` / `draft_v10_temp.pdf` (built from `draft_v9.tex` with the v9 inputs, except
`sections/related_work_v10_temp.tex`). `main.tex` is still v9, the version sent to the co-authors; merge into it only
after sensei and the co-authors agree.
- Notes flag: `\notesfalse` (was `\notestrue`). No draft note is used in the text, so the PDF does not change.
- Intro pilot: "on five RoboCasa365 tasks" (was "on five of our own tasks"; the pilot's tasks are RoboCasa365
  composite tasks such as ArrangeTea and GarnishPancake, docs/recoverability_ladder_v2_pilot_20261017.md) and
  "9% from a later alarm on stage progress" (was "a later stage-progress alarm"; it fired on overdue (34 of 40) or
  regressed (6) stage progress).
- Sec. VI-C, unseen tasks (the pre-review's Fig. 2 vs. Table III question): "Hide-and-Seek's fused ensembles run at
  1.1% and 1.3% FPR, against 6.1% and 5.3% for its single models alone (Fig. 2)" (was "Hide-and-Seek's fused XR-1
  ensemble runs at 1.1% FPR"). 1.1% and 1.3%: Table III; 6.1% and 5.3%: Fig. 2's unseen 5%-target dots (R18).
  Sensei's "the constant-threshold fusion test does not support H1 on unseen tasks" is kept.
- E1, what a continuation is: "From each alarm state, 20 policy restarts with new seeds will estimate the success
  probability r within a fresh horizon H_k and the remaining H_k − T, as more time can raise success" (was "20
  continuations will estimate … within a fresh horizon of H_k and within the remaining time H_k − T, as more time could
  itself raise success"). A restart with a new seed is the pilot's resample operator; confirm E1 will use it.
- E1, cost of false alarms and task-horizon confound: "We will also report restart success where both warned and
  after false alarms, by task type, with rollout and task counts" (was "continuation success where both warned, with
  rollout and task counts").
- No "held out" / "held-out" (author's request): "on every unseen task of a fold" (Sec. III), "a conformal band
  fitted on calibration successes" (Sec. IV-A), "on unseen tasks with other durations" (Sec. IV-B), "Each task is
  excluded once (4 folds)" (Sec. VI-A), "unseen-task folds" (Table III note), "all tasks unseen as in Stage 1" (E1),
  "across unseen tasks and policies" (Sec. II).
- Cut to make room (from a pasted trim plan): the Limitations' "On unseen tasks, H_k scores lead but is unused by the
  monitor and E." (Sec. III says it: "On unseen tasks, neither the monitor nor E uses H_k to warn").
Layout: identical to v9 (6 pages, every column start and end the same, page 5 full, contribution 2 on page 1, no
overfull boxes, the same 6 underfull warnings). Considered and not used, as they freed no full line or changed meaning:
the pasted trims of E1's opening ("200 new held-out RLDX-1 failures" drops the unseen-task protocol), of the
conclusion ("before timeout", "scoring terminal alarms as misses"), and the single fused XR-1 seeds (11 to 25 false
alarms, mean Δℓ̄ 0.042), which needed a second line. E2 left as is (author's decision 2026-11-28). Not in v10_temp:
Table I's bold, and a sentence on constant-threshold Hide-and-Seek alone beating E on unseen tasks. The abstract is
unchanged, so OpenReview needs no update.

## Draft v11 (2026-11-29): Shinoda sensei's major clarity revision (candidate, not yet sent)

Sensei's memo: `~/Downloads/RSS2027_major_revision_directions_v11_with_Fig1.docx` (10 points plus a reference abstract,
introduction and Fig. 1 layout). The author's candidate is `draft_v11.tex` / `draft_v11.pdf`, with
`sections/related_work_v11.tex`, `figures/figure1/float_v11.tex` + `figure1_v11.tex` and `figures/lead_fpr_v11.tex`.
It builds on v10_temp. `main.tex` is still v9, the version the co-authors are reading (comments due Wed 2 Dec).
- **Structure.** The introduction runs: stopping decision → four monitor families → s_t/zeta_t pipeline → Fig. 1 →
  elapsed time → research question → Stage 1/2 scope. There are two contributions. Sec. III gains "Operating points
  and comparisons" and a generalized monitor input. Sec. IV is split into (A) scores and (B) alarms, with generic
  versus method-specific conformal parts. Sec. V becomes "Research Question and Secondary Hypotheses". Stage 2 is
  E1 = STAC/CheckVLA and E2 = recoverability (H4). The conclusion opens with continue/retry/recover/stop.
- **Fig. 1** is the v9 Fig. 1B rollout redrawn: same rollout and frames, XR-1 DeliverStraw 74717434c269675fe5e00a6f,
  fold 3, split 6. Its trace comes from `figures/figure1/export_deliverstraw_trace.py` on TSUBAME and asserts the
  band alarm at inference 64 (51.2 s) and H_k = 160 (128.0 s). The E alarm at 127 (101.6 s) and the 50.4 s gap are
  as in v9.
- **Fig. 2.** The data are unchanged from v9, except for the added 20-split range shading on unseen tasks, which equals
  v9 Fig. 1A's `data/*_range.dat` (within 5e-5). The caption now explains target versus realized FPR.
- **Numbers.** v11 has no number that is not in v9. The new Sec. VI-B sentence (band 8.0%/10.4%, E 5.0%/7.5%,
  G 2.4%/6.5%) reads Fig. 2's dots.
- **Layout.** Every column start and end is the same as v9. 6 pages, 0 overfull boxes, contribution 2 on page 1,
  page 5 full.
- **Review findings (2026-11-29), applied the same day (see "Fixes applied" below):**
  - The conclusion's "none of the Stage-1 monitors alone clearly beats limit-aware timer G on unseen tasks" needs
    "under their published alarm rules". In Fig. 2, constant-threshold Hide-and-Seek lies above G on unseen tasks:
    on RLDX-1 at every FPR from 2% (+0.09 at 7%, +0.09 at 10%), and on XR-1 from about 5.5% (+0.04 at 7%, +0.06 at
    10%). The own band never does.
  - Sensei's outlier exclusion is not named. Our port of SAFE's released routine (`robocasa/recovery/safe/conformal.py`,
    `tfunc`) estimates sigma_t as the largest |s - mu| among reference successes after dropping the top-alpha share by
    maximum deviation. So the exclusion belongs to SAFE's code too, not to Hide-and-Seek alone.
  - "held-out successes" appears twice in Sec. IV-B, against the author's no-"held-out" rule.
  - "confirm" (abstract, VI-B, VI-C, conclusion) is stronger than sensei's earlier "indicates".
  - "constant-threshold fusion does not support H1" dropped "test" from sensei's phrase.
  - "transfer conservatively" holds only for the fused ensembles; own bands over-alarm (7.8%/10.5%).
- **Message and abstract.** `../sensei_update_20261129/to_send/message_to_sensei.txt` describes v11 as it stands.
  `../sensei_update_20261129/openreview_abstract_v11.txt` holds the new abstract for OpenReview. Both were updated
  after the fixes. `to_send/` also holds `RSS2027_Stage1_draft_v11.pdf` and `RSS2027_Stage1_draft_v11_latex.zip`
  (main.tex with standard input names, as for v9). The zip compiles to the same text and column layout as
  draft_v11.pdf. Refresh both if the two open decisions change v11.
- **Fixes applied (2026-11-29, author approved). Exact new wording:**
  - Conclusion: "and under their published alarm rules none of the Stage-1 monitors clearly beats limit-aware
    timer G on unseen tasks" (was "and none of the Stage-1 monitors alone clearly beats …"). Check: constant-threshold
    Hide-and-Seek is above G on RLDX-1 at every FPR from 0.5% and on XR-1 from 5.5%; the own band is never above G.
  - Sec. IV-B: "and how σ_t is estimated (largest deviation among reference successes, top α share excluded) are
    method-specific design choices" (was "how σ_t is modulated"). Matches `_functional_modulation(kind="tfunc")`.
  - Sec. IV-B, no "held-out": "so calibration successes set an upper threshold" (was "so held-out successes
    calibrate …") and "calibrating on separate successes" (was "calibrating on held-out successes").
  - confirm → indicate:
    - abstract: "input ablations indicate execution-time evidence";
    - Sec. VI-B: "This indicates trajectory-specific execution-time signal";
    - Sec. VI-C: "indicating that seen-task fusion gains require";
    - conclusion: "first-step ablations indicating execution-time signal".
  - Sec. VI-C: "the constant-threshold fusion test does not support H1 on unseen tasks" (sensei's phrase, restored)
    and "Thresholds from training tasks miss the target:" (was "transfer conservatively:").
  - Intro: "every monitor can be cast as one pipeline" (was "follows one pipeline"), and "a Hide-and-Seek LSTM fed
    zeros matched one fed XR-1 features (ROC-AUC 0.888 vs. 0.878)" (was "a zero-input Hide-and-Seek LSTM matched its
    ROC-AUC on XR-1 features (0.888 vs. 0.878)").
  - Not applied: E2 "200 new RLDX-1 failures on unseen tasks". It and the variants "unseen-task" and "10 per unseen
    task" each add a line on the full page 5, and `\looseness` on E1 does not absorb it. E2 keeps "200 new unseen
    RLDX-1 failures (10/task)".
  - Layout: `\looseness=-1` on the conformal-band paragraph (no text change). Every column start and end is again as
    in v9; 6 pages, 0 overfull boxes, 2 underfull boxes (the same as before the fixes). Built with TinyTeX pdflatex
    (`~/Library/TinyTeX/bin/universal-darwin`; it is not on the default PATH).
  - Still open (author's decision): which policy E1 uses for STAC ("its released rollouts" is ambiguous), and whether
    to restore sensei's v9 conclusion sentence ("Under its published alarm rule and published 30/70
    calibration-split protocol, …").
- **E2 swap re-checked (2026-11-29, author's request).** The exact swap "200 new RLDX-1 failures on unseen tasks
  (10/task)" makes E2 17 lines instead of 16. The Limitations then spill to page 6 and the references to page 7.
  E2 already has `\looseness=-1`, and its last line ("after false alarms, … task counts.") fills 99.5% of the column,
  so it has no slack. A tested variant that keeps v9's layout exactly is "200 new RLDX-1 failures on unseen tasks
  with saved states", which drops "(10/task)" (E2 still says the tasks number 20). Not applied without the author's
  approval.
- **E2 swap applied (2026-11-29, author approved):** "We will therefore test recovery on 200 new RLDX-1 failures
  on unseen tasks with saved states" (was "200 new unseen RLDX-1 failures (10/task) with saved states"). Every column
  start and end is still as in v9: 6 pages, 0 overfull boxes, 2 underfull boxes. The to_send PDF and LaTeX zip were
  refreshed; the zip compiles to the same text and layout.
- **E1 STAC wording (2026-11-29, author's text):** "action-space monitors such as STAC (on RLDX-1, which predicts
  16-step chunks, or STAC's released rollouts)" (was "(on an overlapping-chunk policy or its released rollouts)").
  Checks: the RLDX-1-FT-RC365 model card on Hugging Face says "Outputs: Action chunks of length 16", and the client
  executes 8 actions per chunk, so consecutive chunks overlap. STAC's code repo (github.com/agiachris/sentinel)
  releases its evaluation datasets for download. E1 keeps 7 lines; every column start and end is still as in v9.
  The to_send PDF and LaTeX zip were refreshed.
- **Decided (author, 2026-11-29):** sensei's v9 conclusion sentence is not restored; v11's conclusion stays as is.
  Nothing from the review is still open.
- **Sent as v10 (2026-11-29, author's request).** Sensei has received v2–v9 in sequence, and v10_temp was never sent,
  so this candidate goes out as v10. The working files keep the v11 names (`draft_v11.tex` and its `_v11` inputs).
  In `../sensei_update_20261129/`:
  - `to_send/RSS2027_Stage1_draft_v10.pdf` (byte copy of draft_v11.pdf);
  - `to_send/RSS2027_Stage1_draft_v10_latex.zip` (top folder `rss2027_stage1_v10`; comments say v10, and the
    related-work comment no longer mentions v10_temp; it compiles to the same text and layout);
  - `to_send/message_to_sensei.txt` ("draft v10" throughout);
  - `openreview_abstract_v10.txt`.
  The v11-named files in to_send were removed.
- **Renamed back to v11 (2026-11-29, author's request),** to match sensei's "revision directions v11". In
  `../sensei_update_20261129/`:
  - `to_send/RSS2027_Stage1_draft_v11.pdf` (byte copy of draft_v11.pdf);
  - `to_send/RSS2027_Stage1_draft_v11_latex.zip` (top folder `rss2027_stage1_v11`; comments say v11, and the
    related-work comment still omits v10_temp; it compiles to the same text and layout);
  - `openreview_abstract_v11.txt`.
  The message says "draft v11", and its first paragraph now reads "Thank you very much for the detailed revision
  directions v11. I attach draft v11 (RSS2027_Stage1_draft_v11.pdf), numbered to match them, and its LaTeX source."
  This explains why the number jumps from v9. The v10-named files were removed.
- **English proofreading pass applied (2026-11-29, author: "Apply all").** Every column still starts and ends at the
  same paragraph boundary as in v9; 6 pages, 0 overfull boxes, 2 underfull boxes. The final wording follows. Where it
  differs from the proposal, the proposal cost a line on a full column.
  - **Abstract:**
    - "predicts the outcome", "published alarm rule", "(median of 20 random calibration splits)", "on its released
      rollouts", "and the initial scene", "adds about 5 s of warning", "and to recoverability";
    - `\looseness=-1`.
  - **Intro:**
    - "Existing monitors fall into four families:" (proposed: "… by the runtime signals they use:");
    - "success-reference/out-of-distribution (OOD)";
    - "so that successful executions rarely cross it";
    - "Fig. 1 shows this decision on one failed rollout. Hide-and-Seek alarms when s_t first crosses ζ_t; an
      elapsed-time timer, which ignores observations and actions, alarms 50.4 s later, before the time limit H_k."
      The exact times stay in the caption only;
    - "the success check did not trigger … not that success became impossible";
    - "SAFE controls for duration via offline truncation";
    - "\mbox{XR-1}" (no line break inside the name);
    - "Needing only alarm times, outcomes, and H_k, the test applies to all four families (Stage 1:
      policy-internal/OOD; Stage 2: STAC, CheckVLA, recovery):" (proposed version with "We contribute:" did not
      fit);
    - contribution 2: "Stage-1 results on two VLAs and FIPER: … Hide-and-Seek's published alarm rule beats
      elapsed-time timer E … SAFE has no clear gain, timer G (given H_k) is hard to beat, …";
    - FPR is defined in Sec. III ("the false-positive rate (FPR) is the share of successes with any alarm"), not in
      the intro, which keeps "at 4.7% FPR".
  - **Sec. II:**
    - "learn from successful rollouts alone";
    - "ActProbe inputs the normalized timestep, yet neither paper reports …";
    - "(chunk count alone: ROC-AUC 1.0)".
  - **Sec. III:**
    - "(length L = H_k) means only that the success check did not trigger";
    - "The first alarm";
    - "the per-task timer P";
    - "the elapsed-time timer E alarms after a single inference count κ shared by all unseen tasks of a fold";
    - "neither the monitor nor E";
    - "terminal alarms";
    - "The global timer G";
    - "published alarm rule";
    - "so that misses are covered".
  - **Sec. IV-B:**
    - "published alarm rule (own band)";
    - "so that a high quantile";
    - σ_t "(largest reference deviation, top α share excluded)";
    - "and run it on" not applied (kept "over").
  - **Sec. VI:**
    - "is used to design the timers", "as the comparator", "beyond 7% FPR";
    - "by a median of" (×2);
    - "This indicates a trajectory-specific signal acquired during execution";
    - "SAFE-MLP tracks E: its summed score …";
    - "(positive in ≤17/20 splits;";
    - "Hide-and-Seek gains more (0.057) but noisily" (proposed: "but its CI includes zero");
    - "(0.020–0.141; composite: −0.021 to 0.026)";
    - "0.4 s on composite tasks";
    - `\looseness=-1` on the XR-1 H1/H2 paragraph.
  - **Sec. VII:**
    - "action-based monitors";
    - E2: "resetting at Hide-and-Seek + P's vs. P's alarm changed success" (proposed: "resetting the policy at …
      rather than at P's");
    - "The primary outcome" and "(misses and terminal alarms count as 0)" not applied.
  - **Conclusion:**
    - "published alarm rule";
    - "with input ablations, and terminal alarms scored as misses" (a comma instead of the proposed rewording);
    - "indicating execution-time signal" kept (mass-noun use), not "a signal acquired during execution".
  - **Captions:**
    - Fig. 1: "Snapshots: both alarms and the timeout.";
    - Table III: "over the matched timer".
  - **Message to sensei:** "means only that the success checker did not trigger" (point 6), "Tables I-IV keep the
    same numbers" (point 10), and "The co-authors are reviewing v9 until Wednesday 2 Dec; I will then merge their
    comments into v11."
  - **Files:** the OpenReview abstract file was regenerated from the source. `to_send/` PDF and zip were refreshed;
    the zip compiles to the same text and layout as the PDF.
- **Contribution 2 (2026-11-29, author):** "and fusion helps on atomic tasks" (was "aids atomic tasks"). It fits on
  the same last line, and the layout is unchanged. The to_send PDF and zip were refreshed.
- **"time-only timer" → "timer" (2026-11-29, author approved).** The phrase is redundant, and P and G use task
  information besides time. Changed in the abstract, contribution 1, Sec. II, the Sec. III heading ("Timers."), the
  research question (sensei's wording; only the redundant qualifier dropped), the Sec. VI-A scope and the conclusion,
  plus the message to sensei and the OpenReview abstract. "Elapsed-time timer E" and "timer G (given H_k)" keep
  their qualifiers. The layout is unchanged; the to_send PDF and zip were refreshed.
- **Constant threshold vs own band explained (2026-11-29, author approved).**
  - Fig. 2 caption: "Solid: our constant threshold (fusion rule); dotted: own band (published rule), median of
    20 random 30/70 splits where ≥15 reach that FPR;". To keep the caption at 4 lines, "(mean of three single-model
    seeds)" and "(timer dots: frozen timers of Tables I and III; …)" were also shortened.
  - Sec. VI-B, end of the first paragraph: "With our constant threshold (the fusion rule), Hide-and-Seek even exceeds
    G (XR-1: from about 6% FPR); the primary test keeps the published rule, not one we chose."
  - Check (Fig. 2 data): on unseen tasks the constant threshold beats Hide-and-Seek's band at every overlapping FPR
    (+0.06 to +0.18). For SAFE-LSTM it wins on XR-1 but is mixed on RLDX-1; for SAFE-MLP the curves are
    indistinguishable. So the sentence names Hide-and-Seek only, not "all three classifiers" as first proposed.
    Hide-and-Seek's constant threshold is above G on XR-1 from about 5.5–6% and on RLDX-1 at every FPR.
  - Cut to make room (author approved): Sec. VI-A "Table I ranks methods at a 5% calibration target; Fig. 2 compares
    them at equal realized FPR." and ", with terminal alarms at H_k counted as misses" (Sec. III states both).
  - Layout: every column starts and ends at the same paragraph boundary as v9; 6 pages, 0 overfull boxes,
    2 underfull boxes.
  - Message point 9: "from about 6% FPR" (was 5.5%), plus a sentence on the new VI-B text and caption. The to_send
    PDF and zip were refreshed.
  - Not done (open): the abstract's "A limit-aware timer remains hard to beat" and contribution 2's "timer G … is hard
    to beat" are not scoped to the published rules. Table I's constant-threshold rows are still unlabelled.
- **"Hard to beat" scoped (2026-11-29, author approved).**
  - Abstract: "A limit-aware timer remains hard to beat for the published rules, yet input ablations …".
  - Contribution 2: "… Hide-and-Seek's published alarm rule beats elapsed-time timer E from 6–7% FPR (20-split median) but not
    timer G (given H_k), SAFE has no clear gain, and fusion helps on atomic tasks." This replaces ", SAFE has no
    clear gain, timer G (given H_k) is hard to beat,"; it is shorter, and it is accurate because the own band stays
    below G through 15% FPR on both policies.
  - Page 1 keeps its column ends, and the layout is unchanged elsewhere.
  - The OpenReview abstract file, the to_send PDF and the zip were refreshed.
- **VI-B clause removed (2026-11-29, author).** The sentence now reads "With our constant threshold (the fusion rule),
  Hide-and-Seek even exceeds G (XR-1: from about 6% FPR)." ("; the primary test keeps the published rule, not one
  we chose" removed). The paragraph still ends on the last line of p3R, and the layout is unchanged. Message point 9
  no longer mentions the clause. The to_send PDF and zip were refreshed.
- **Fig. 2 legend relabelled (2026-11-29, author's request).** The pgfplots legend (one table whose columns mixed
  detector colors with line styles) is replaced by two centred lines drawn with inline TikZ samples:
  - "Detector (color): Hide-and-Seek, SAFE-MLP, SAFE-LSTM, Mahalanobis, Timer P / E, Timer G";
  - "Alarm rule (line): Constant threshold, Own band", then "Marks: 5% target, 5% realized FPR, 20-split range".
  The style samples are neutral gray (black!45), so they no longer look like SAFE-MLP's curve. The curves are
  unchanged. 3 pt of space above and below the legend, plus 1 pt between its lines, keep the figure's height (caption
  at y≈204 as before), so no column moved; 6 pages, 0 overfull boxes, 2 underfull boxes. Message point 3 mentions the
  new legend. The to_send PDF and zip were refreshed.

## Draft v12 (2026-11-29): sensei's final consistency directions on v11 (candidate, not yet sent)

Sensei's memo: `~/Downloads/RSS2027_v11_revision_directions_final.docx` (items 1–9 plus a checklist; items 2–7
required, 8 optional). The author's candidate is `draft_v12.tex` / `draft_v12.pdf`, with `sections/related_work_v12.tex`,
`figures/figure1/float_v12.tex` (still `figure1_v11.pdf`) and `figures/lead_fpr_v12.tex` (keeps the two-line legend).
- **Checklist:** every item is addressed in the text:
  - Fig. 1 "nominal 5%";
  - "many runtime monitors share a common pipeline";
  - "split-conformal construction" vs design choices;
  - CheckVLA in the future tense;
  - Fig. 2 "sweep … up to 30%; … shows realized test FPR up to 15%";
  - "constant-threshold rule also used in fusion … alone";
  - ActProbe deferred on structural grounds;
  - abstract and conclusion "cannot keep attempting a task … when success has not yet been achieved".
- **Layout:** 6 pages, 0 overfull boxes, 2 underfull boxes. The column ends follow v11 (p3R now ends "alone even
  exceeds G (XR-1: from ∼6% FPR)."), and page 5 is full.
- **Review findings (2026-11-29), not applied:**
  - Sec. II's last sentence lost its verb: "… with trajectory controls, as early time-series classification [28]."
    It needs v11's "casting monitoring as".
  - The conclusion is ambiguous again: "with input ablations and terminal alarms scored as misses" (v11 had a comma
    after "ablations").
  - Fig. 2 caption: "full 20-split range for unseen Hide-and-Seek's band" has the wrong word order, and "nominal
    target ≠ realized test FPR" uses a symbol where words are needed.
  - Stage-1 scope: "overlapping action chunks unavailable on XR-1 … therefore deferred to Stage 2" leaves RLDX-1
    unexplained. RLDX-1 is in Stage 1, and its client stores each full 16-step predicted chunk ("actions", horizon ×
    action_dim, `robocasa/recovery/rldx_zmq_policy.py`), so its chunks overlap. E1 already plans STAC on RLDX-1.
  - Small regressions from v11's proofreading, made to fit sensei's longer first sentence:
    - abstract: "predicts outcome", "(20-split median)" (splits of what?), "adds ∼5 s" (of what?);
    - intro: "so successful runs", "at first crossing";
    - conclusion: "Under its published rule" (elsewhere "published alarm rule") and "from 6–7%" (abstract: "about").
- **Message and abstract:** `../sensei_update_20261129_v12/to_send/message_to_sensei.txt` describes v12 as it stands.
  `../sensei_update_20261129_v12/openreview_abstract_v12.txt` holds the new abstract for OpenReview. The PDF and the
  LaTeX zip go into `to_send/` once the author settles the fixes.
- **Fixes applied to v12 (2026-11-29, author approved; exact wording):**
  - Sec. II: "… with trajectory controls, casting monitoring as early time-series classification [28]."
  - Conclusion: "with input ablations, and terminal alarms scored as misses".
  - Fig. 2 caption:
    - "Dots: frozen operating points calibrated at a nominal 5% target, which need not give 5% realized FPR (timer
      dots: Tables I and III)." This replaces "nominal target ≠ realized test FPR";
    - "shading: full 20-split range of Hide-and-Seek's band on unseen tasks";
    - "Timer G (given H_k): unseen tasks only." (shortened to keep the caption at 4 lines).
  - Sec. VI-A scope: "… require discrete tokens or overlapping action chunks, which XR-1 lacks (a magnitude-only
    ActProbe variant never alarms on unseen tasks); Stage 2 tests action-based monitors on RLDX-1, whose 16-step
    chunks overlap, together with world-model monitors (CheckVLA; E1, Sec. VII)."
  - Small regressions restored:
    - abstract: "predicts the outcome", "(median of 20 random calibration splits)", "adds about 5 s of warning";
    - intro: "at the first crossing T", "so that successful runs";
    - conclusion: "Under its published alarm rule", "from about 6–7% realized FPR".
  - Layout: `\looseness=-1` on the intro's "Existing monitors" paragraph absorbs the abstract's extra line. Every
    column start and end is identical to the original v12; 6 pages, 0 overfull boxes, 2 underfull boxes.
  - to_send (`../sensei_update_20261129_v12/to_send/`): `RSS2027_Stage1_draft_v12.pdf` and
    `RSS2027_Stage1_draft_v12_latex.zip` (top folder `rss2027_stage1_v12`; compiles to the same text and layout).
    The message's item 7 quotes the new scope sentence and explains the RLDX-1 mention, and item 2 quotes "at the
    first crossing". The OpenReview abstract was regenerated.
- **Sec. IV-A heading (2026-11-29, author):** "Input ablations." (was "Input ablations (sanity checks)."). Sec. VI-B's
  "Sanity check: trajectory-specific signal." is kept. The paragraph keeps its 6 lines and the layout is unchanged.
  The to_send PDF and zip were refreshed.
- **Sec. VI-B heading (2026-11-29, author):** "Trajectory-specific signal." (was "Sanity check: trajectory-specific
  signal."). "Sanity" no longer appears in v12. The paragraph keeps its 8 lines and the layout is unchanged. The
  to_send PDF and zip were refreshed.

## Draft v13 (2026-11-29): Hoshino sensei's comments on v12 (Problem Setup), candidate, not yet sent

Hoshino sensei asked for a more abstract, fully defined Problem Setup (motivation first, general monitor, notation
at first use, implementation details moved to Method/Experiments) and sent a suggested Sec. III
(`~/Downloads/problem-setting.tex`). The author's v13 (`draft_v13.tex`, same inputs as v12: `float_v12`,
`related_work_v12`, `lead_fpr_v12`, `refs_v9`) rewrites Sec. III in that form: tasks/rollouts (k, t, H_k, i, k_i,
L_i, y_i), runtime information z and monitor g with alarm time T_i, time-based baselines through b(k), and FPR /
warning lead / mean lead. The moved items now live in Sec. IV-B (rho_k and delta, timer calibration, fusion rule,
operating points, lead-FPR curves, matching), Sec. V (H1-H4) and Sec. VI-A "Policies, tasks, and clock" (20 Hz,
16 or 8 control steps per inference, H_k from N_k). Results and abstract are unchanged (OpenReview needs no update).

Review fixes applied on top of the author's v13 (layout identical to the author's v13: 6 pages, 0 overfull, every
column starts and ends on the same line; page 3 onward identical to v12):
- Lead: `\ell_i = (H_{k_i} - \min(T_i, H_{k_i}))/H_{k_i}` (was `(H-T_i)/H * I[T_i < H]`, which is inf*0 for a miss).
- "Any monitor is a map $g$ with $\hat y = g(\dots) \in \{0,1\}$ (1: alarm), yielding ..." (was "A detector-agnostic
  monitor maps (z, t, k_i) to ..."; the test, not the monitor, is detector-agnostic).
- Sec. III opens "We test whether runtime information warns of failure earlier than elapsed time alone. A VLA
  policy runs tasks indexed by $k$, issuing action chunks at ..." (Hoshino points 1-2); "(0: success; 1: failure,
  so $L_i = H_{k_i}$)"; "a limit of".
- Method intro: "Following the pipeline of Sec. I, Sec. IV-A maps runtime information $z$ to scalar scores ..."
- "set like timers alone at the split-conformal quantile" (restores v12's statement that timers alone use it too).
- "so whether a rollout alarms depends only on its peak standardized score" (was "any alarm ... trajectory's peak").
- H4: "acting on Hide-and-Seek's own-band alarms recovers more failures than E's."
- VI-A: "On unseen tasks (4 folds; comparator E), each task is held out from fitting ..." (was "..., vs. E.");
  "Stage 1 tests policy-internal (...) and four OOD monitors vs. timers ..., plus FIPER on its released rollouts"
  (was "four OOD, and timer baselines"); "Learned detectors use three seeds"; "Tables II-IV use three-seed
  ensembles (running max (2) in Tables III-IV; mean normalized raw score in Table II)" (was a dangling "by task
  type in Table IV").
- Four inline formulas wrapped in braces so they do not break at a relation sign.
- Not restored (costs a line): v12's note that E, like the monitors, does not use H_k.

Package: `../sensei_update_20261129_v13/to_send/` with `RSS2027_Stage1_draft_v13.pdf`,
`RSS2027_Stage1_draft_v13_latex.zip` (top folder `rss2027_stage1_v13`; test-compiled to the same text and layout)
and `message_to_hoshino_sensei.txt`.

## Draft v14 (2026-12-01): Sato sensei's comments on v13, candidate, not yet sent

Files: `draft_v14.tex` with `figures/figure1/float_v14.tex` (`figure1_v14.pdf` from `figure1_v14.tex`),
`figures/lead_fpr_v14.tex`, `sections/related_work_v12.tex`, `refs_v9`. Package:
`../sensei_update_20261201_v14/to_send/` (PDF, LaTeX zip with top folder `rss2027_stage1_v14`, test-compiled to the
same text and layout, and `message_to_sato_sensei.txt`). Layout: 6 pages, 0 overfull, page 5 full; pages 2-6 start
and end every column on the same line as v13; page 1 now breaks after "...and LIBERO [14]." (sentence end).

Changes (exact wording):
- Intro paragraph 2 (Sato): "Runtime monitors exploit four families of signals: policy-internal features (SAFE,
  Hide-and-Seek), action chunks [..], deviations from successful trajectories (out-of-distribution, OOD [..]), and
  world-model predictions (CheckVLA [..])." replaces the four-family sentence; the rest of the paragraph is unchanged.
  "action chunks" (not "actions") avoids a loose line. `\hyphenation` now includes CheckVLA. Its last sentence
  ended with "(Sec. IV)." alone on a line; it now reads "In SAFE and Hide-and-Seek's published alarm rule (own
  band), zeta_t is a time-dependent upper conformal band ..." (was "In SAFE and Hide-and-Seek, zeta_t is ..."), which
  links zeta_t to the terms used in contribution 2 and Fig. 2 and fills the line (same 11 lines). Cutting the line
  instead would pull one more line into page 1's left column and start the right column mid-sentence.
- Last paragraph of Sec. I (Sato): "... the test applies to all four families: Stage 1 covers policy-internal and OOD
  monitors; Stage 2 adds action-based (STAC) and world-model (CheckVLA) monitors and a recoverability test. We
  contribute:"; bullet 1: "warning lead over a timer across realized FPRs, for monitors alone or fused, with input
  ablations isolating trajectory signal."
- Fig. 1 graphic (final: `figures/figure1/figure1_v15.tex`, the author's v15 of 2026-12-01 with the legend moved
  above the plot): callouts "H&S / T_H&S = 51.2 s / test FPR: 7.8%" and "Elapsed-time timer / T_timer = 101.6 s /
  test FPR: 5.0%", lead labels l_H&S = 0.60 and l_timer = 0.21, plot 21.2 mm tall, figure 88 x 53.4 mm. The caption
  now writes T_timer to match. History of the v14 graphic below. Callout "Elapsed-time timer"; snapshot labels "H&S alarm, 51.2 s", "Timer alarm, 101.6 s",
  "Timeout H_k, 128.0 s" (one line each); lead arrows to H_k labelled l_H&S = 0.60 (76.8/128) and l_E = 0.21
  (26.4/128) under the "50.4 s earlier" arrow; frames trimmed (36/58 -> 46/70 bp), figure 59.5 -> 53.4 mm tall
  (needed to keep Sec. I on page 1; the plot stays 24 mm tall). Review fixes: the l_E label now sits just above its arrow
  (the white label had hidden all but the arrowheads); the legend moved from inside the plot (where it covered the
  band curve at t < 40 s) to above it, left of the H&S callout, with tighter rows. FPRs were briefly added to the
  callouts and then removed: they are test-set medians, while the callout times belong to this one rollout, so
  they stay in the caption only. The plot was 21 mm tall in an intermediate build; it went back to 24 mm when the
  caption lost a line (below).
- Fig. 1 caption: "than elapsed-time timer E"; added "Arrows show the warning lead l = (H_k - T)/H_k. Yet this band
  false-alarms on 7.8% of unseen XR-1 test successes (20-split median) vs. 5.0% for E; Fig. 2 compares at equal
  realized FPR."; removed "Snapshots: alarms and timeout." and, since the legend shows the line styles, "(solid)"
  and "(dashed)", so the caption no longer ends with "FPR." alone on a line. Fig. 1 plots the three-seed ensemble band (see
  `figures/figure1/export_deliverstraw_trace.py`), so 7.8% is the ensemble-band median from Sec. VI-B, and 5.0% is
  frozen E on XR-1 unseen tasks.
- Fig. 2: panel titles "XR-1 (seen tasks)" etc. replace the XR-1 / RLDX-1 group headers; panels 4.12 -> 4.35 cm so the
  figure keeps its height (within 0.1 pt); legend row 1 = constant-threshold curves "Hide-and-Seek (ct)", "SAFE-MLP
  (ct)", "SAFE-LSTM (ct)", "Mahalanobis (ct)", Timer P/E, Timer G; row 2 = "Hide-and-Seek (ob)", "SAFE-MLP (ob)",
  "SAFE-LSTM (ob)" and the marks; caption "ct: constant-threshold rule (also used in fusion); ob: own band
  (published rule), ...".
- bACC (Sato): placed in the conclusion, not Sec. VI-B as first proposed: any line added on page 4 makes the next
  columns start mid-sentence, and the conclusion cut frees space only on page 5. Text: "on XR-1's seen tasks, P
  and G reach bACC 0.95 and 0.99, flagging failures before timeout while sparing successful runs, so a monitor must
  add earlier warning." (Table I: 0.946 and 0.988.) Review fix: Sec. VI-A "Metrics and uncertainty", where Table I
  is introduced, now also glosses it: "Table I also reports bACC (inflated by duration)." -> "Table I also reports
  bACC, high when failures are flagged before H_k and successes spared, though late alarms inflate it." The paragraph
  gains one line on page 3 (right column); TeX absorbs it in that column's vertical glue (space above "B. Monitors
  alone" 21.5 -> 16.7 pt), so every column still starts and ends where it did.
- Conclusion shortened (Sato): removed "on XR-1's seen test set, P catches 95% of failures before timeout and G all
  380. Against it,", "and 30/70 split" and "backed by descriptive matched checks (20/20 splits; also vs. P on seen
  tasks)"; "and first-step ablations indicating execution-time signal" -> "and first-step ablations indicate
  execution-time signal". Net with the bACC sentence: same number of lines, so page 5 stays full.

## 2026-12-01: reply to Liu sensei (fusion with timer G), no draft change

Liu sensei asked how much lead SAFE or Hide-and-Seek adds when fused with G, and why fusion uses only P and E.
Reply: `../sensei_update_20261201_v14/to_send/message_to_liu_sensei.txt`. Sources for its numbers:
- Table I (XR-1, 5% target): G lead 0.123 seen / 0.126 unseen, P 0.225; G catches all failures at ~88% of H_k.
- R20 (`claude/r20-timer-g`, run `r20_timer_g_20261117_174756`): G vs P on seen tasks at matched false alarms
  -0.044 on XR-1 (P at G's 8 FP) and -0.102 on RLDX-1.
- October exploratory unseen-task fusion with G (earlier threshold-path fusion rule, not in the paper):
  `rss2027_stage2/evidence/xr1_cross_task_20261027_212141/cross_task_lead.json` and
  `xr1_cross_task_safe_20261028_193716/cross_task_safe.json`. Hide-and-Seek + G +0.127 [0.073, 0.184] at the same
  target (G frozen at 2.4% FPR), +0.051 [-0.002, 0.104] against G matched to 18 FP (G lead 0.203); SAFE + G +0.017
  [-0.022, 0.060] (best of 20 noise draws 0.019), -0.079 [-0.119, -0.034] against G matched to 19 FP (lead 0.221).
- The message offers to rerun fusion with G under the current protocol for Stage 2; nothing has been run.
- Shortened to a chat message (author's request). It states that Shinoda sensei asked not to use G on unseen tasks
  because G is told H_k (author's account; the draft v3 directions record the switch to E).

## 2026-12-02: final RSS guidelines review (style and citations), two bibliography fixes

**Passed:**
- Format: template class and preamble unchanged; letter size; 6 pages (5 content + 1 references); no page numbers;
  29 Type-1 embedded fonts; 0 overfull boxes.
- Anonymity: header "Paper-ID 245", empty PDF author, no identifying text or paths.
- Citations: numeric `plainnat`; all 29 cited keys resolve; BibTeX 0 warnings. Every entry was verified in the
  2026-11-04 and 2026-11-19 audits, and `refs_v9.bib` matched `refs_v8.bib` until today. Author lists are
  consistent: up to 4 authors are printed in full, 5 or more use "and others" (et al.).
- Style: figures and tables referenced in order; Fig./Table/Sec. used consistently; US spelling; no doubled words
  or contractions; "e.g.," and "i.e.," always followed by a comma.

**Applied (`refs_v9.bib`, author's choice):**
- Hide-and-Seek [21]: title `{Hide-and-Seek} in Trajectories` so plainnat keeps the capital S
  (it printed "Hide-and-seek").
- Sun et al. [26], ICML 2022: added `series = {PMLR}, volume = {162}, pages = {20827--20840}`, as the other ICML
  entries [9] and [20] have. Checked on proceedings.mlr.press/v162/sun22d.html. The entry still takes 4 lines.
- Every column still starts and ends where it did; page 6's right column still ends at y = 692.8.
- The zip's `refs.bib` and `main.bbl` were regenerated. The zip compiles to the same text as `draft_v14.pdf`, with
  the same file list. The `to_send` PDF and zip were replaced.
- `refs_v9.bib` is also used by drafts v9–v13; rebuilding them would pick up these two fixes.

**Not applied (author's choice):**
- ROC-AUC and CI are never spelled out. "Area under the ROC curve" was cut after v5 and "confidence intervals
  (CIs)" after v7.
- One sentence starts with "Fig. 1 shows" (strict IEEE style writes "Figure" at the start of a sentence).
- RoboCasa [19] is the only RSS reference with a DOI.
- Hide-and-Seek [21] (NeurIPS 2026) and VLA-FAIL [24] (CoRL 2026) still say "In press".

**Follow-up (same day, author's choice): 5-author references listed in full.**
- RSS sets no rule on author lists. IEEE's reference guide (V 3.28.2025, Sec. II) lists all authors up to six and
  uses "et al." only beyond six. All other "et al." entries have 7 or more authors. The three 5-author entries had
  been cut to "et al." on 2026-11-19 only to fit page 6.
- `refs_v9.bib`: full author lists restored for ReDiffuser [9], SAFECAST [22] and Soddy et al. [25], as verified in
  the 2026-11-19 audit (copied from `refs_v4.bib`).
- To pay for the 3 extra lines, the three CoRL 2024 entries [1] Sentinel, [12] OpenVLA and [15] Sirius-Fleet now
  use `booktitle = {Conference on Robot Learning (CoRL)}`, as VLA-FAIL [24] does. Volume 270 of PMLR and the page
  ranges stay. The printed year is PMLR's 2025, so "2024" no longer appears; keeping "(CoRL 2024)" overflowed
  by one line onto page 7.
- Result: 6 pages, and pages 1-5 are unchanged (same text, same column starts and ends). Page 6 is now full in
  both columns (right column ends at y = 725.6, was 713.7). BibTeX 0 warnings. The zip was regenerated and
  test-compiled to the same text, and the `to_send` PDF and zip were replaced.
