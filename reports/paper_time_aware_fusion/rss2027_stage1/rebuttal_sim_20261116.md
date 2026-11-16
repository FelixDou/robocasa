# Simulated rebuttal, RSS 2027 Stage 1 — 16 November 2026 (draft v3)

**What this is.** A rehearsal of the rebuttal to `mock_review_20261116.md`, run with the same three
reviewer roles after the R17–R19 analyses.

**Setup.**
- The author response below was drafted from the evidence.
- Each reviewer, run as an independent agent, then received:
  - their own review and the other two;
  - the area chair's summary (without our claims table or triage);
  - the paper as reviewed (commit `a08ad06c`; PDF and LaTeX with comments removed);
  - this response.
- The reviewers saw no internal notes, run names or records.

**Sources of the response's numbers.**
- Native bands, unseen-task CIs, timers at the limit, seconds, per-task gains and saturation: R19
  (`claude/r19-triage-b` 7aec984f, `reports/r19_triage_b_evidence/`).
- XR-1 seen-task bands and bootstrap: R12/R13 list B.
- XR-1 fixed path: `rss2027_stage2/evidence/xr1_fixed_path_20261029_164116/fixed_path.json`.
- ActProbe with timestep: R11 rows, from R19's XR-1 JSON.
- First test of H3: `rss2027_stage2/evidence/e1/e1_result.json`.
- Second test of H3: E1b, `e1b_result.json` (`bd0aab11…`).
- XR-1 decision rule: `docs/xr1_confirmatory_amendment_2_hide_and_seek.md`, commit `7abfd271`
  (22 Oct, 21:35 JST).
- Reset run (Stage 2's E1): `docs/rldx_e2_plan.md`, "Result, second collection"; evidence in
  `rss2027_stage2/evidence/e2b/`.

---

## Outcome

| Reviewer | Before | After | Recommendation | Condition |
|---|---|---|---|---|
| R1 (failure detection) | 4 | **3** | Accept to Stage 2 under the Charter | Would not object to rejection if the record does not hold up, in particular if E1 had been analyzed when the submission called it "planned" |
| R2 (statistics) | 4 | **3** | Accept to Stage 2, conditional on the AC's checks | Would not oppose rejection, on policy grounds only, if E1 had been analyzed before it was called "planned" |
| R3 (practice) | 4 | **3** | Accept to Stage 2, conditional on verification and on E3 being registered before data collection | Otherwise would move to reject |

**What drove the drop: the record, not the science.**
- All three say the thesis (elapsed time is the baseline, and most monitors barely beat it) is
  stronger after the rebuttal.
- They read three sequences as "fail, retest, report the pass":
  - on XR-1, SAFE-MLP was tested first and Hide-and-Seek's rule was written after it failed;
  - H3's first test failed for Hide-and-Seek, and the second, with a re-fitted path, passed;
  - E1 was run but presented as planned.
- R3 finds the wording "plus 1,600 further rollouts", which presents the failed test's data as
  validation data, more troubling than the omission itself.

**The condition that matters most is already false.** R1 and R2 condition their acceptance on E1 not
having been analyzed when the paper called it planned. The reset run was analyzed on 9 November
(first collection) and 11 November (second collection, commit `40c15532`), before draft v3 called it
planned.

**Positive claims that weakened under the full analyses:**
- On XR-1 seen tasks, the matched CI still includes zero, and the gain is 1.2 s.
- On unseen tasks, nothing clearly beats G, and the band version is about zero against G.
- H3 holds for Hide-and-Seek on its second attempt only. SAFE-LSTM's first-test pass is the cleanest
  pre-specified positive result.
- On the fixed path, SAFE-MLP's matched gain is 0.039, not 0.015.

**Stage 2 is no longer specified.**
- H4 is answered negatively as operationalized.
- All three want E3 registered with a full protocol before any data are collected.
- E2 should be dropped or made optional.
- The intervention from the current state should be conditional on E3 showing headroom.

## Errors in the simulated response, caught by the reviewers

All are corrected in the response below, except where noted as still open.

1. **E1's mechanism was wrong.**
   - The 0.515 vs 0.516 figure is the full-budget retry validity check, not the success of a retry
     within the budget.
   - The record (`rldx_e2_plan.md`, follow-up) shows that failure is mostly a property of the
     scene. The odds ratio is 10.2, and a failed scene's retry succeeds 18% of the time.
   - Even a perfect detector at the timer's time would gain only +0.038 [0.027, 0.050] (+0.087 at
     time 0).
   - Earlier warning does help in one way: stopping a failing attempt. P saves 22.9 s per failed
     attempt.
2. **E1 used the first test's Hide-and-Seek path** (u −0.17, s 20). The response did not say so.
3. **The band results were overstated.** "About the same gain" is wrong on unseen tasks: the band
   is worse in five of six cells, and about zero against G.
4. **Unlabeled numbers.**
   - 0.087 is RLDX-1's adaptive-path ensemble.
   - SAFE-LSTM's 0.045 and 0.013 are ensembles; Table II's 0.056 and 0.026 are single models.
5. **E's silence is not only on atomic tasks.** E never alarms before the limit on 19 of 38 XR-1
   tasks (all 10 atomic and 9 composite) and 16 of 20 RLDX-1 tasks. "Positive on 35 of 38 tasks"
   over E is therefore nearly automatic. Per-task gains and seconds over G are needed.
6. **ActProbe's normalized timestep uses H_k,** which contradicts the revised Sec. III. ActProbe
   should be compared with G.
7. **H2 is defined on seen tasks with P,** but every contrast given was on unseen tasks.
8. **The saturation counts are of calibration rollouts, not successes.** Among calibration
   successes only:
   - RLDX-1's zero-input ensemble has 36 distinct maxima of 400, the largest tie holding 281 (70%);
     seed 2 is constant;
   - on XR-1, 180 distinct of 380, the largest tie holding 101.
9. **Answers that were trivial offline but missing.** Now answered: the "Success Rate" header,
   RLDX-1's task selection, the matching rule, and the source of the simulated +0.034 (in part).
   Still open:
   - which timer "21% to 57%" refers to;
   - the null pool and the "exact binomial bound";
   - why the truncation result is non-monotone;
   - how the +0.011 sizing was obtained, and the rest of the +0.034 gap;
   - per-task counts and seconds over G (an offline computation).

## What this means before the 4 December deadline

Until the 4 December deadline, these can go in the paper rather than wait for a rebuttal:
1. **The record.**
   - Both H3 tests, with SAFE-LSTM's pass.
   - The order of the XR-1 tests, and the leg the rule registered (same target).
   - E1 reported as a completed test of H4 that found nothing.
   - The 1,600 rollouts described as the first test's.
2. **Stage 2.**
   - E3 as the central experiment, with a full protocol.
   - The intervention conditional on E3 showing headroom.
   - E2 optional or dropped.
3. **Unseen tasks.** G as the first comparator (all three ask for it), with E second and its
   flags at the limit stated.
4. **Title.** R1 and R3 ask to scope it to timeout-terminated benchmarks.
5. **Offline analyses the reviewers called cheap** (a candidate R20):
   - H3 re-analysed with tasks resampled, BCa intervals and a combined estimate over the two tests;
   - an exact McNemar test for E1;
   - seconds (median and IQR) and per-task counts over G;
   - H2 contrasts on seen tasks;
   - CIs on the fixed path;
   - bands with a validation-chosen budget split and their false-alarm counts.

---

# Simulated author response (corrected after the reviewers' responses)

The reviewers read the version in commit `f3a2c201`. This version fixes the errors they found
(see "Errors in the simulated response"); the post-rebuttal responses below refer to the earlier one.

# Author response

We thank the three reviewers and the area chair. Since submission we ran every offline analysis the
reviews asked for that needs no new rollout: original alarm rules, full-pipeline CIs, timers'
detections at the limit, seconds and per-task gains, and the zero-input model's saturation.

**Two corrections to the submission come first.** They concern what was fixed in advance, and they
answer R1 Q8, R2 Q3–Q4 and R3 Q9 directly.
- **H3 was tested twice** (Sec. 6 below). The submission reported only the second test.
- **E1 (Stage 2) has already been run**, with a precise null result (Sec. 7). The submission
  presented it as planned.

Below, "matched" means at the timer loosened or tightened to the fused monitor's test false alarms.
All gains are in fractions of the time limit H_k unless stated.

## 1. Monitors under their original alarm rules (consensus concern 1)

We ran SAFE's official functional conformal band (time-varying, from SAFE's released code) for
SAFE-MLP, SAFE-LSTM and Hide-and-Seek, on the seed-averaged raw score. Each band is calibrated per
fold on calibration successes. Fused, it is the band at α/2 OR the timer at α/2 (Bonferroni,
α = 0.05). Matched gains over the timer:

| Band OR timer | XR-1 seen, P | XR-1 unseen, E | XR-1 unseen, G | RLDX-1 seen, P | RLDX-1 unseen, E | RLDX-1 unseen, G |
|---|---|---|---|---|---|---|
| Hide-and-Seek | +0.068 | +0.091 | +0.013 | +0.083 | +0.096 | −0.016 |
| SAFE-MLP | +0.006 | −0.027 | −0.036 | +0.001 | −0.006 | −0.073 |
| SAFE-LSTM | – | −0.011 | −0.061 | +0.009 | +0.012 | −0.071 |
| *Constant threshold, Hide-and-Seek ensemble, adaptive path* | *0.056* | *0.097* | *0.048* | *0.087* | *0.157* | *0.097* |

- **The bands do not rescue SAFE.** SAFE-MLP's and SAFE-LSTM's bands gain at most 0.012, and lose
  against G.
- **Hide-and-Seek's band does no better than our constant threshold.**
  - On seen tasks it is about equal: 0.068 vs 0.056 on XR-1, 0.083 vs 0.087 on RLDX-1.
  - On unseen tasks it is worse in every cell. Against G it gains about nothing (0.013 and −0.016).
  - The constant threshold is therefore not what costs the monitors. Under their own rules they gain
    less.
- **The bands are not tuned like the constant thresholds.** Our band fusion splits the
  false-alarm budget in half, fixed in advance. The constant threshold's path is chosen on
  calibration data. The Charter adds a budget split chosen on validation data, plus the bands'
  false-alarm counts.
- **On unseen tasks the bands over-alarm.** They are calibrated on other tasks, so Hide-and-Seek's
  band alone reaches FPR 0.076 (XR-1) and 0.100 (RLDX-1) at a 5% target. The matched gains above
  correct for this.
- **SAFE-MLP's saturation (R1 Q2, R3 Q1).** It uses SAFE's loss: per-inference binary
  cross-entropy, averaged over all valid inferences in a batch rather than per rollout. Failures run
  to the limit, so they contribute more terms. Its score is SAFE's cumulative sum. A time-free
  variant, the running mean of the same outputs, adds nothing over P either. We did not test
  per-rollout reweighting; it is in the Charter.
- **Naming.** "SAFE" becomes "SAFE-MLP" wherever a claim is variant-specific. SAFE-LSTM's unseen
  gain is stated. As an ensemble on XR-1, it is 0.045 [0.022, 0.105] at the same target and 0.013
  [−0.026, 0.071] matched; Table II's 0.056 and 0.026 are single-model means.
- **ActProbe with its normalized-timestep input** was run on XR-1. That input is t/H_k, so ActProbe
  is told the limit and is compared with timers that are too.
  - On seen tasks it gains 0.028 ± 0.002 over P at the same target.
  - On unseen tasks it alarms on 1.5% of successes and loses 0.069 against G. It will be reported, with its full feature set, in the revised version.
- **Not done:** Hide-and-Seek on the full hidden state rather than a 128-d PCA, and a reproduction of
  a published SAFE or Hide-and-Seek number. Both are in the Charter.

## 2. The comparator on unseen tasks (consensus concern 2)

- **Setup.** Sec. III is corrected: monitors use the policy features so far, t and the task. H_k
  defines failure and lead; only the timers P and G use it.
- **Why E's gain is larger: E gives no warning on short tasks.** E's single cutoff lies at or beyond
  the limit of 19 of 38 XR-1 tasks (all 10 atomic and 9 composite) and of 16 of 20 RLDX-1 tasks (all
  14 atomic and 2 composite). On those tasks it flags failures only at the final inference, with
  lead 0:

  | Timer | Failures flagged only at the limit | bACC | bACC, those counted as misses |
  |---|---|---|---|
  | P, seen, XR-1 / RLDX-1 | 5% / 5% | 0.972 / 0.966 | 0.946 / 0.941 |
  | E, unseen, XR-1 / RLDX-1 | **50% / 80%** | 0.975 / 0.963 | **0.725 / 0.563** |
  | G, unseen, XR-1 / RLDX-1 | 0% / 0% | 0.988 / 0.968 | 0.988 / 0.968 |

  Table I's footnote will say so. "Timers flag every failure" is removed.
- **Gains with CIs** (three-seed ensembles; the bootstrap is described in Sec. 3):

  | Hide-and-Seek, unseen tasks | XR-1 | RLDX-1 |
  |---|---|---|
  | over E, same target | 0.126 [0.062, 0.211] | 0.146 [0.056, 0.260] |
  | over E, matched | **0.097 [0.014, 0.174]** | **0.157 [0.017, 0.224]** |
  | over G, same target | 0.127 [0.069, 0.201] | 0.080 [0.020, 0.177] |
  | over G, matched | **0.048 [−0.035, 0.120]** | **0.097 [−0.006, 0.160]** |

- **We accept the reviewers' reading and revise the abstract** to: "On unseen tasks it warns earlier
  than elapsed time on both VLAs (0.097 and 0.157 at matched false alarms, CIs above zero), but not
  clearly earlier than a timer told each task's limit (0.048 and 0.097, CIs include zero)." We see
  this as support for the paper's thesis, not a caveat to it.
- **Fig. 2's text** is corrected: on XR-1 unseen tasks Hide-and-Seek's curve lies above G's only
  from about 6% FPR. On seen tasks most curves lie on or near P's.
- **The zero-input control on unseen tasks** is a function of t alone under pooled normalization.
  The text now says so and no longer uses it as evidence there.
- **Not done:** monitors given t/H_k, and a shuffle control on unseen tasks. Both are in the Charter.

## 3. Uncertainty (consensus concern 3)

- **New bootstrap.** Each replicate draws tasks with replacement, then calibration and test rollouts
  (successes and failures) within task and class. It refits every fold's thresholds, pools the
  held-out tests and re-matches the timer. 1,000 replicates; percentile 95% CIs. Without
  resampling, it reproduces the submission's analysis exactly. The same design on XR-1 seen tasks gives matched CIs
  of [−0.035, 0.063] for SAFE-MLP and [−0.017, 0.130] for Hide-and-Seek: the submission's
  conclusions there do not change.
- **H2 on seen tasks** (XR-1, same target, the registered secondaries; decision CIs):
  - Hide-and-Seek − first inference: 0.070 [0.014, 0.153];
  - Hide-and-Seek − zero input: 0.059 [0.013, 0.131];
  - Hide-and-Seek − same-task shuffle: 0.060 [0.004, 0.127];
  - Hide-and-Seek − SAFE-MLP: 0.041 [−0.011, 0.103];
  - no noise or resampled null fusion reaches the 0.05 margin (largest gain 0.012).
  The Charter adds full-pipeline CIs for these, at matched false alarms.
- **Unseen-task contrasts** (matched, over E):
  - Hide-and-Seek − SAFE-MLP: 0.101 [0.033, 0.201] (XR-1), 0.163 [0.052, 0.230] (RLDX-1);
  - Hide-and-Seek − zero input: 0.102 [0.032, 0.199] (XR-1).
  - Over G they include zero on XR-1 (0.133 [−0.010, 0.181]; 0.094 [−0.012, 0.194]) and lie above
    zero on RLDX-1 (0.114 [0.019, 0.240]; 0.114 [0.011, 0.226]).
- **"Adds nothing" becomes a CI statement.** SAFE-MLP's unseen same-target gain, 0.002
  [−0.000, 0.007], lies inside ±0.02 H_k. Its matched gain, −0.004 [−0.055, 0.011], does not, so the
  text will say "no evidence of a gain" rather than "adds nothing".
- **The H3 CIs (R2 Q1–Q2).** The submission's sentence "conditional on the fitted thresholds"
  describes the XR-1 CIs, which the new bootstrap replaces. The H3 CIs already resampled
  calibration and test rollouts, successes included, within task and class, re-set the margins and
  re-matched the timer in each of 2,000 replicates, with the paths fixed. Tasks and training seeds
  were not resampled, since H3's population is these 20 tasks and this ensemble. The revised
  Sec. VI-A separates the two procedures. We will show the bootstrap distribution and BCa
  intervals for the asymmetry R2 notes.
- **Seeds.** A three-seed ensemble is one draw of the method. Per-seed spreads stay in Table II, and
  the Charter adds independent ensembles as a resampling level.
- **Null fusions vs bootstrap (R1, R2).** The null rank asks whether the gain exceeds that of an
  uninformative score on the same rollouts. The bootstrap asks whether it would recur on new
  rollouts of these tasks. SAFE-MLP passes the first and not the second; the text will say which
  inference each supports.

## 4. What the FPR guarantee covers (consensus concern 4)

- Contribution 3 is narrowed. Proposition 1 bounds the marginal FPR for a fixed path, over
  calibration draws and tasks, not per task, and not on unseen tasks.
- The H3 test used fixed paths, so it is covered. XR-1's Tables II–III used the adaptive path.
- **With the path fixed on validation data (R1 Q7, R2 Q10),** XR-1's Hide-and-Seek ensemble gains
  0.072 at the same target (FPR 0.061) and 0.057 matched; SAFE-MLP gains 0.007 and 0.039. These have
  no CI yet.
- The proof now handles ties ("by exchangeability, ties included") and states the per-task stratified
  sampling.
- The Charter makes fixed paths primary everywhere, with the adaptive path as a sensitivity
  analysis, and adds the training-conditional (Beta) FPR and the per-task FPR distribution.

## 5. Heterogeneity and units (consensus concern 5)

- **Seconds** (Hide-and-Seek ensemble; XR-1 0.8 s and RLDX-1 0.4 s per inference):

  | Gain over the timer | Same target | Matched |
  |---|---|---|
  | XR-1 seen, over P | 2.6 s | 1.2 s |
  | XR-1 unseen, over E | 11.9 s | 8.0 s |
  | RLDX-1 seen, over P (adaptive path) | 2.3 s | 2.3 s |
  | RLDX-1 unseen, over E | 5.2 s | 6.4 s |

- **Per task.**
  - On unseen tasks, over E, the gain is positive on 35 of 38 XR-1 tasks (the top five carry 34%)
    and 16 of 20 RLDX-1 tasks. On the tasks where E is silent this is nearly automatic, so the
    per-task counts and seconds over G are the informative ones. They are computed offline before
    the Charter.
  - On seen tasks it is concentrated: on XR-1, 21 tasks positive and 16 negative.
- **Atomic vs composite.**
  - On unseen tasks, the matched gain is larger on atomic tasks: 0.130 vs 0.085 (XR-1), 0.165 vs
    0.140 (RLDX-1).
  - On seen tasks, composite gains are small or negative on both policies.
  - We will state in the results and conclusion that on long composite seen tasks no monitor is
    shown to beat P.
- **H3 and task mix (R1, R3).** RLDX-1 is 70% atomic against XR-1's 26%, and both policies' gains
  come from atomic tasks. H3 therefore does not separate policy from task mix. The Charter adds
  the two policies' common tasks and type-stratified estimates.

## 6. What was fixed in advance (R1 Q8, R2 Q3–Q4, R3 Q9)

**XR-1, seen tasks.**
- The test of Hide-and-Seek + P against P, its input ablations and its null fusions followed a
  written decision rule, committed on 22 Oct 2026 before any Hide-and-Seek score on the test set
  existed.
- The monitor and the three-seed averaging were chosen on the validation set, not the test set.
- The rule required, at the same target, a point gain of at least 0.05 H_k, a 95% decision CI above
  zero, a test FPR of at most 0.075 and a Wilson upper bound of at most 0.10. All held: the gain was
  0.071 [0.022, 0.157]. The matched comparison was declared descriptive.
- SAFE-MLP + P had been tested first under the same rule, on the same test set, and did not meet
  the 0.05 margin (0.030 [0.007, 0.093]). Hide-and-Seek's rule was written after that result.
- Everything else on XR-1 is exploratory and was analyzed after scoring: unseen tasks, OOD scores,
  SAFE-LSTM, curves, bands, seconds and heterogeneity. The revised paper labels each result.

**RLDX-1 (H3): two tests, both fixed before their rollouts were collected.**
- **First test** (rule committed 5 Nov). SAFE-LSTM + P and Hide-and-Seek + P, paths fixed on 60
  validation successes, 97.5% CIs (Bonferroni over the two monitors).
  - **SAFE-LSTM + P passed**, with 25 false alarms (P: 24): 0.045 [0.032, 0.064] at the same
    target, 0.036 [0.017, 0.059] matched, and it beat the null fusions.
  - **Hide-and-Seek + P did not pass**, with 20 false alarms: 0.032 [−0.001, 0.111] and 0.052
    [−0.017, 0.099].
- **Second test** (committed 12 Nov). Hide-and-Seek + P alone, with its path re-fixed on the first
  test's 1,600 rollouts, the same rule and 1,600 new rollouts. It is the test in the submission,
  and it passed.
- The submission reported only the second test. **The revised paper reports both.**
- We read the two together:
  - H3 held in each pre-specified test for one monitor.
  - Hide-and-Seek's pass needed a path fixed on more data, so it is a second, separately planned
    test, not an independent replication of the first.
- Commit hashes and timestamps for all three rules can be given to the AC.

## 7. Stage 2 (consensus concern 6)

**E1 has been run.** We should have reported it in the submission. It used 1,000 new RLDX-1 scenes
(50 per task), a budget of 1.25 H_k, and a full-state reset with a shared new seed at each rule's
first alarm. It was collected on 10–11 November.

| Rule | Success within 1.25 H_k |
|---|---|
| No reset | 0.516 [0.489, 0.542] |
| P | 0.514 [0.488, 0.540] |
| Hide-and-Seek + P | 0.513 [0.487, 0.538] |
| SAFE-LSTM + P | 0.514 [0.489, 0.539] |

Paired differences:
- Hide-and-Seek + P − P: −0.001 [−0.004, 0.002] (1 vs 2 scenes won only by one rule);
- SAFE-LSTM + P − P: 0.000 [−0.004, 0.004];
- P − no reset: −0.002 [−0.019, 0.015].

**The reset path works, but the failures do not depend on the attempt.**
- A full-budget retry from the restored scene succeeds as often as a first attempt (0.515 vs
  0.516), so the reset itself is valid.
- But failure is mostly a property of the scene:
  - a retry succeeds 18% of the time after a failed first attempt and 83% after a successful one
    (Mantel–Haenszel odds ratio 10.2 [7.4, 14.6]);
  - 397 of 1,000 scenes fail both attempts.
- Even a perfect detector would gain little:
  - resetting exactly the failures at P's alarm time gains +0.038 [0.027, 0.050] over no reset;
  - resetting them at time 0 gains +0.087.
  - The monitors move P's alarm by about a second, a small fraction of that ceiling.
- **Why the CI is narrow.** The rules share one retry per scene, so they differ only where their
  alarms differ: 3 scenes of 1,000 for Hide-and-Seek + P vs P. An exact McNemar test will
  replace the bootstrap. R1's and R2's power concern is moot, but **H4 as operationalized is
  answered negatively**, and the intervention, not detection, was the limit.
- **Path.** E1's Hide-and-Seek + P used the path of the first H3 test (u −0.17, s 20). E1 is
  descriptive for Hide-and-Seek; SAFE-LSTM + P was its primary rule.
- **The submission's simulated +0.034** assumed that a retry after a failure succeeds at
  r = 0.245, from an XR-1 pilot. E1 measured 0.180. That explains part of the overestimate, not all
  of it; the Charter includes a post-mortem of the simulation.
- **Where earlier warning helps is time.** Stopping a failing attempt at P's alarm saves 22.9 s per
  failed attempt (36% of it). SAFE-LSTM + P saves 0.31 s more per scene [0.21, 0.42], at the cost
  of stopping 0.006 more successes per scene.

**Revised Stage 2:**
- report E1 as a completed result;
- **E3:** lead to the point of no return, using approximate state branching from saved states. The
  number of continuations per state, the time grid, the success threshold and CIs will be fixed in
  the Charter. Our pilot found that continuations succeed in 31% of cases from the start of the
  failing stage against 9% once the stage rule fires.
- **an intervention from the current state** instead of a full reset;
- **E2:** the named policy and monitors, with sample sizes and a decision rule.

## 8. Consistency (consensus concern 7)

- **Fig. 2's timer points.** Fig. 2 calibrates every curve, timers included, with the monitors'
  empirical rule, while Table I's P uses Proposition 1's margin. The caption now says so.
- **The zero-input plateau is saturation.**
  - On RLDX-1 seen tasks, 281 of 400 calibration successes share the zero-input ensemble's
    maximum score (36 distinct values), and one seed's score is constant.
  - On XR-1, 101 of 380 share one value (180 distinct).
  - Hide-and-Seek has no ties.
  - The paragraph on learned elapsed time now rests on the timers and on the first-step and
    shuffle ablations, and the zero-input clause leaves the abstract.
- **Table III's caption** gives the paths: adaptive on XR-1, fixed on RLDX-1.
- **Smaller fixes:**
  - "0.004" is a matched gain of the OOD ensembles;
  - E's cutoff has its own symbol (κ);
  - the pilot's stage rule is defined;
  - Sec. VI-C is retitled;
  - TWA will be attributed consistently;
  - the truncation analysis leaves the main text.

## 9. Remaining questions, by reviewer

**R1.**
- **Q11 (null fusions with rollouts of different length):** donors are same-task rollouts, and the
  rule after a donor ends will be stated.
- **Q12 (choice of RLDX-1 tasks; a common task set).** RLDX-1's 20 tasks are those of a 35-task
  natural collection (50 rollouts each) that passed a support gate fixed in advance: at least 13
  successes and 10 failures. The common task set is in the Charter.
- **Q13 (FIPER):**
  - the timer's configuration will be stated;
  - its recall of about 0.71 at FPR 0.087 means some FIPER failures end before the limit;
  - FIPER at 5% and 10% FPR is in the Charter.
- **Q14 (simulated resets; the 4% figure):** in the 4% pilot, failures were continued to
  1.25 H_k. E1 (Sec. 7) supersedes both.

**R2.**
- **Q6 (risk-set AUC):** in the Charter.
- **Q8 (which tasks carry the gain):** on seen tasks the gain comes mostly from atomic tasks
  (Sec. 5). The per-task forest plot, with its correlation with H_k, is in the Charter.
- **Q9 ("21% to 57%"):** the comparison timer will be named.
- **Q11 (ROC-AUC):** its definition and split will be stated, with a CI.
- **Proposition 1:** see Sec. 4.
- **Equivalence claims:** see Sec. 3.

**R3.**
- **Q5 (why H_k would be unknown):** we agree a deployer sets H_k. That is why G now appears in the
  abstract.
- **Q10 (truncation):** see Sec. 8.
- **Q11 (per-task FPR):** in the Charter.
- **Q15 (G's FPR, 0.047 on validation vs 0.024 on test):** validation and test use different
  seeds. We will report whether success durations shift between them.
- **Q16 (FIPER):** see R1 Q13.
- **Q17 ("Success Rate"; the 1,600 rollouts).** The headers give each policy's natural success
  rate on the selection rollouts, kept without regard to outcome: XR-1 1,056 of 1,900, RLDX-1 562
  of 1,000. The 1,600 further RLDX-1 rollouts are the first H3 test's (Sec. 6).
- **Matching under discreteness (R2 W8).** The matched timer is the earliest timer (smallest
  margin) with at most the fused monitor's test false alarms.

## Extension Charter (commitments for Stage 2)

1. **Calibration.** Fixed paths are primary for every headline number, and the adaptive path is a
   sensitivity analysis. Add the training-conditional FPR and the per-task FPR distribution.
2. **Original alarm rules** in the main tables (computed; Sec. 1).
3. **Uncertainty.**
   - Full-pipeline CIs on every number in the abstract and conclusion, adding training seeds as a
     resampling level (independent ensembles), with BCa as a sensitivity analysis.
   - H2 contrasts with CIs.
   - Equivalence margins (±0.02 H_k) for every null claim.
4. **Unseen tasks.**
   - E and G both reported as primary comparators.
   - A variant giving monitors t/H_k.
   - A shuffle control on unseen tasks.
5. **Fidelity.**
   - Hide-and-Seek on the full hidden state.
   - ActProbe with its full feature set.
   - SAFE-MLP with per-rollout loss weighting.
   - A reproduction of one published SAFE result.
6. **Scope.**
   - Both policies on their common tasks, with type-stratified estimates.
   - A stage-level timer on composite tasks.
   - A success-check delay sensitivity analysis on recorded rollouts.
   - FIPER at 5% and 10% FPR, with lead–FPR curves.
7. **A threshold-free counterpart:** risk-set (landmark) AUC by normalized time, with paired CIs.
8. **Stage 2 experiments.**
   - E1 reported as completed (Sec. 7).
   - E3 with a full protocol.
   - An intervention from the current state.
   - E2 with named policy, monitors, sample sizes and decision rule.
9. **Release** of code, per-inference scores, alarm times and rollout metadata.

---

# Post-rebuttal responses

## Reviewer 1: post-rebuttal response

### 1. Summary of my updated assessment

The authors did a great deal of offline work, and several concerns are now properly answered: the timers' zero-lead detections, CIs against both E and G, the saturation of the zero-input model, and a band run showing that SAFE-MLP's null is not a thresholding artifact. But almost every positive claim is weaker than submitted:
- Against G, an admissible time-only comparator, no unseen-task gain has a CI above zero.
- The XR-1 seen-task matched gain still has a CI that includes zero, and it amounts to 1.2 s.
- H3 passed for Hide-and-Seek only on a second, unreported attempt.
- H4 is already answered negatively.

The protocol and the negative finding, that time is a strong baseline, stand and are, if anything, strengthened. Stage 2 currently has no specified confirmatory hypothesis.

### 2. My original concerns

**Weaknesses**
- **W1, fidelity: partly resolved.** SAFE's band does not rescue SAFE-MLP (+0.006 seen, −0.027 unseen), and I now accept that conclusion. Three things are still missing:
  - the bands were run only fused, with a fixed α/2 split, against a path-optimized constant threshold;
  - there is no reproduction of a published number and no full-state Hide-and-Seek;
  - "Hide-and-Seek's band" is SAFE's band, not necessarily Hide-and-Seek's own rule, which I cannot verify from memory.
- **W2, unseen comparator: resolved as reporting, negative in substance.** Over G the gains are 0.048 [−0.035, 0.120] and 0.097 [−0.006, 0.160]. Under the band they are +0.013 and −0.016.
- **W3, statistics: partly resolved.** The new bootstrap is the right design, and fixed paths become primary. But:
  - H1 still has no registered rule with multiplicity control;
  - the fixed-path XR-1 gains have no CIs;
  - H3 was not re-run under the new bootstrap.
- **W4, scope: partly resolved.** The task-mix confound is conceded, and the null on composite tasks will be stated. There is no non-timeout setting, and the title is not discussed.
- **W5, positioning: not resolved.** The response says nothing about RESCUE, time-to-event analysis or framing the paper as evaluation methodology.
- **W6, Stage 2: superseded, not resolved.** E1's CI excludes +0.011, so the power question is moot. But the outcome I called insensitive was insensitive: resetting at all changes nothing. The replacement experiments are not specified.
- **W7, metric: partly resolved.** Zero-lead fractions and seconds are reported. The non-monotone truncation result is moved out of the main text rather than explained, and the fused and standalone forms of the test remain unreconciled.
- **W8, inconsistencies: resolved.** The Fig. 2 explanation, however, creates a new inconsistency (Sec. 4).

**Questions**
- **Q1, partly resolved.** Bands were run fused only. There are no standalone curves, and SAFE-LSTM's XR-1 seen-task cell is "–".
- **Q2, partly resolved.** The loss is described, but reweighting is untested. I cannot confirm SAFE's own aggregation from memory.
- **Q3, partly resolved.** CIs are given; t/H_k was not run.
- **Q4, resolved.**
- **Q5, resolved,** with the caveat in Sec. 4.
- **Q6, resolved.** The zero-input model is degenerate on RLDX-1.
- **Q7, partly resolved.** Point estimates are given, without CIs.
- **Q8, answered by the disclosures** (Sec. 3).
- **Q9, not resolved.** The section was moved, not explained.
- **Q10, partly resolved.** Seconds and XR-1 win/loss counts are given. There is no per-task significance and nothing for RLDX-1 seen tasks.
- **Q11, partly resolved.** The two inferential targets are explained, but the donor rule is still "will be stated".
- **Q12, not resolved.** How the tasks were selected is never said.
- **Q13, not resolved.** Every part is deferred.
- **Q14, not resolved.** The simulated-reset method is unexplained, and E1 contradicts it.

### 3. The two disclosures

I credit the authors for volunteering both. But the submission's wording obscured both:
- the failed first H3 test appeared as "plus 1,600 further rollouts" of validation data;
- E1 was described as planned and motivated by simulated effects (+0.011; P resets +0.034) that E1's own data contradicts (P − no reset: −0.002 [−0.019, 0.015]).

On XR-1 too, Hide-and-Seek's rule was written after SAFE-MLP failed on the same test set. So in both places, the reported confirmatory result is the survivor of sequential attempts. I withdraw my Strengths 3–4 as written, and I now read every positive result as exploratory unless a complete testing record covers it.

- **H3.** For Hide-and-Seek, the record is one fail and one pass. Two attempts double the error rate, and at 98.75% the second test's same-target bound (0.001) would almost certainly fall below zero. SAFE-LSTM passed its only test (matched 0.036 [0.017, 0.059]), which the paper's SAFE narrative must absorb.
- **H4.** It is answered negatively as operationalized. Since resets do nothing at all, the result says little about early warning.
- **Stage 2** loses its only downstream hypothesis.

**What the paper must do:**
- add a testing-history table giving, for every confirmatory test, the date of its rule, its data and its outcome;
- report both H3 tests, and SAFE-LSTM's pass, in the abstract;
- state that the XR-1 rule covered only the same-target gain, so H1 "including at matched false alarms" is not supported on XR-1 seen tasks;
- report E1 as completed, and say when it was first analyzed;
- correct the description of the RLDX-1 data.

### 4. New concerns raised by the response

- **Three RLDX-1 seen-task matched gains for Hide-and-Seek coexist:** 0.113 (H3, fixed path), 0.110 (single model, adaptive path) and an unlabeled 0.087 in the band table. The seconds table uses the adaptive path, although fixed paths are now "primary".
- **Point estimates near the top of their percentile CIs.** Examples are 0.157 [0.017, 0.224] and 0.133 [−0.010, 0.181], with the same shape as H3's [0.049, 0.141]. The replicate distribution lies mostly below the estimate, which is consistent with optimism from adaptive selection. Report the bootstrap bias and BCa intervals.
- **"About the same" overstates the band result.** Hide-and-Seek's band is worse in five of six cells, by 0.035–0.113 in three of them. It is about zero against G.
- **The new Sec. III is inconsistent.** It now says monitors are not told H_k. That is post hoc, and ActProbe's normalized timestep needs H_k. ActProbe is also reported at the same target only on seen tasks and against G only on unseen tasks.
- **E is degenerate.** It is silent on 19 of 38 XR-1 tasks and 16 of 20 RLDX-1 tasks, not only on atomic ones. So "positive on 35 of 38 tasks" over E is close to automatic. Per-task gains against G are missing, yet the revised abstract still leads with E.
- **Table I mixes calibration rules.** Table I's monitors equal Fig. 2's points, which use the empirical rule, while its timers use Proposition 1.
- **E1's own numbers do not add up.**
  - Retries reportedly succeed at the first attempt's rate (0.515), which cannot coexist with resets adding nothing unless most retries ran out of budget. In that case the null is an artifact of the budget.
  - Which Hide-and-Seek path did E1 use? It ran on 10–11 Nov, before the second path was fixed (12 Nov).
- **The bootstraps differ.** H3's CIs hold tasks fixed, while the new XR-1 CIs resample them. R2 Q2 needs only offline computation and was not answered.
- **The ranking needs CIs.** On the fixed path, SAFE-MLP's matched gain is 0.039 against Hide-and-Seek's 0.057.
- **The XR-1 selection account needs reconciling.** "Chosen on validation" conflicts with "rule written after SAFE-MLP failed". Two monitors were tested on one test set with no multiplicity adjustment.

### 5. The Extension Charter

**What I would keep, drop or reword**
- **Essential:** the authors' items 1–4, 6, 7 and 9, and the reporting of E1.
- **Drop E2.** Two rounds in, no policy is named. A new policy, monitors and registration cannot be delivered by mid-April. STAC run with monitoring-only inferences on an existing policy would be acceptable.
- **Fold or drop "intervention from the current state".** Fold it into E3's branching, or drop it.
- **Missing:** the disclosure, registered rules, a Hide-and-Seek reproduction (the response promised one; the Charter lists only SAFE), a non-timeout setting and the E1 diagnostics.

**Required items:**
1. A testing-history table and corrected abstract, contributions and conclusion, with the title scoped to timeout-terminated benchmarks. The rule hashes go to the AC before the Charter is accepted.
2. Fixed paths primary, with one calibration rule for all methods in every table and figure. Report the training-conditional FPR and the per-task FPR.
3. One full-pipeline bootstrap for both policies (task resampling for H3 at least as a sensitivity analysis), with bias reported, BCa intervals and independent ensembles. Give CIs on every number in the abstract and conclusion, with ±0.02 equivalence margins.
4. G primary on unseen tasks, and E secondary with its zero-lead fraction. Add the unseen-task shuffle control, the t/H_k variant and per-task gains against G.
5. Original bands, standalone (lead–FPR curves) and fused, with the budget split chosen on validation. Fill every SAFE-LSTM cell, and run SAFE-MLP with reweighting.
6. A reproduction of one published SAFE number and one Hide-and-Seek number, or a documented reason why that is impossible. Run Hide-and-Seek on the full hidden state and ActProbe in full against G.
7. Per-task forest plots for both policies, atomic/composite gains with CIs, seconds (median, IQR) and the zero-lead fraction for every method.
8. A registered confirmatory test of H1 for Hide-and-Seek and SAFE-LSTM (Holm), at matched false alarms, on fresh rollouts of both policies' common tasks.
9. A stage-level timer; FIPER at 5% and 10% FPR, with lead to the failure end and the non-timeout fraction; a sensitivity analysis of success-check delay.
10. Risk-set AUC with paired CIs.
11. E1 diagnostics:
    - resets per rule and the budget remaining at each reset;
    - retry success;
    - the path used and the date of analysis;
    - why the +0.034 simulation failed.
12. E3 registered with the AC before data collection: failure count, time grid, continuations per state, success threshold, power and decision rule.
13. Release.

### 6. Updated score, recommendation and confidence

- **Score:** 3, down from 4.
- **Recommendation:** accept to Stage 2 under the Charter above.
- **Confidence:** 4.

The protocol and its negative findings are valuable, and the new analyses are serious, so a Stage 2 paper is worth having. But each positive claim weakened under the response, and the disclosures show selective reporting, so acceptance should depend on items 1, 8 and 12 being binding.

### 7. Confidential comment to the area chair

Before deciding, please obtain the timestamps for all four decision rules, and the dates on which E1 was collected and first analyzed. If E1 had already been analyzed when the submission called it planned, that is a misrepresentation the program chairs may need to weigh, and my recommendation assumes it was not. The authors volunteered both disclosures, which counts in their favour. If the record does not check out, I would not object to rejection.

---

## Reviewer 2: post-rebuttal response

### 1. Summary of my updated assessment

The authors did substantial offline work: native bands, a re-matched bootstrap over tasks and successes, G with intervals, seconds, and an honest new abstract. Several of my concerns are settled. The negative thesis (timers are strong; most monitors do not beat them) is now better supported than at submission. The positive claims are weaker:
- Hide-and-Seek's XR-1 seen-task matched interval still includes zero.
- Its gain over G on unseen tasks is not established, and under its native band it is about zero.
- H3 now rests on the second of two tests.

The two disclosures turn pre-specification from the paper's distinguishing strength into a qualified one, and they leave Stage 2 without a specified central experiment.

### 2. My original concerns

**Weaknesses**
- **W1 (uncertainty): partly resolved.** The new bootstrap doubled SAFE-MLP's interval ([−0.035, 0.063] vs [−0.007, 0.041]), as I predicted. But:
  - training seeds are still fixed;
  - the intervals are percentile intervals from 1,000 replicates on 20–38 clusters;
  - H3 was not re-run under the new bootstrap;
  - the fixed-path, band, lead-optimized-timer and seconds numbers still have no CI.
- **W2 (guarantee): partly resolved.** Contribution 3 is narrowed and ties are handled. The stratified-sampling argument is asserted, not given, and the PAC version is deferred.
- **W3 (decision rules, multiplicity, equivalence): partly resolved.**
  - "No evidence of a gain" for SAFE-MLP is now correct wording.
  - The ±0.02 margin was chosen after seeing the data. The one equivalence it is used to show (SAFE-MLP + E at the same target) is nearly true by construction.
  - Multiplicity is not addressed, and the Charter has no H1/H2 decision rules.
  - The registered XR-1 rule made the matched leg descriptive, so the paper's H1 ("including at matched false alarms") was never the registered hypothesis.
- **W4 (construct validity): partly resolved.** For SAFE-MLP the bands are a real answer: its null is not an artifact of the constant threshold. But the band rows are not comparable to the constant-threshold rows (Sec. 4), and the risk-set analysis is deferred.
- **W5 (unseen comparator): resolved.** One caveat: "35 of 38 tasks positive" is measured over E, which has zero lead on every atomic task. Give the per-task counts over G.
- **W6 (heterogeneity): partly resolved.** Seconds and win/loss counts are given. Sec. 9 says the forest plot is "in the Charter", but it is not on the Charter list, and random-effects and prediction intervals appear nowhere.
- **W7 (Stage 2): superseded, not resolved.** E1 is done. E2 and E3 are still unspecified, the new intervention has no design, and there is still no H1 replication.
- **W8 (consistency): partly resolved.** Not yet answered:
  - the matching rule under discreteness;
  - the "exact binomial bound" (the XR-1 rule used Wilson instead);
  - the composition of the null pool.

  The truncation analysis is removed rather than explained, yet the conclusion cited it.

**Questions**
- **Q1, partly:** re-matching is confirmed. The bootstrap distribution and BCa intervals are only promised, though they need no rollouts.
- **Q2, not resolved:** for H3, tasks and seeds were not resampled.
- **Q3, resolved:** by the disclosure.
- **Q4, partly:** dates are given, but not how often the XR-1 test set was analyzed.
- **Q5, partly:** fused matched gains only. No standalone results, same-target gains, FA counts or CIs, and the SAFE-LSTM seen cell is missing.
- **Q6, not resolved:** deferred to the Charter.
- **Q7, resolved:** state the fusion partner.
- **Q8, partly:** no task list and no correlation with H_k.
- **Q9, not resolved:** a one-line answer was possible.
- **Q10, partly:** 0.072 / 0.057, with no CI.
- **Q11, not resolved:** this is trivial offline.
- **Q12, not resolved.**
- **Q13, resolved:** but the answer implies that Table I mixes the empirical rule (monitors) with Proposition 1 (timers).
- **Q14, partly:** task clustering is not answered.
- **Q15, partly:** the simulation behind +0.011 is still not explained.

### 3. The two disclosures

Both were volunteered, which I credit. The pattern matters, though. Three times, a result was followed by a retest or a redesign, and only the success was reported:
- SAFE-MLP failed the XR-1 rule before Hide-and-Seek's rule was written for the same test set.
- A failed H3 test's 1,600 rollouts appear in the submission as "validation" data.
- E1 was described as planned, with a simulated effect, after its data were collected.

Every review credited pre-specification. That credit should now be qualified. The paper must report SAFE-MLP's failed XR-1 test, and give Hide-and-Seek's same-target interval there under the new bootstrap at 97.5%, since two monitors were tested on that set.

**H3.**
- The first test failed for Hide-and-Seek: 0.032 [−0.001, 0.111] at the same target, 0.052 [−0.017, 0.099] matched.
- The second passed by 0.001 at the same target. That margin is below the Monte Carlo error of a 1.25% percentile from 2,000 replicates (about 0.002), so on this leg the two tests are evidentially indistinguishable.
- Inverse-variance pooling (illustrative, since the paths differ) gives about 0.042 [−0.001, 0.084] at the same target and 0.089 [0.053, 0.125] matched.
- The RLDX-1 tests spent α = 0.075 across three 97.5% tests.
- H3's intervals hold tasks fixed while XR-1's resample them. "CI includes zero on one VLA, above zero on the other" therefore compares different estimands.

What the paper must do about H3:
- Report both tests in one table, with the first as the primary registered test of H3.
- State that the first test passed for SAFE-LSTM (0.036 [0.017, 0.059] matched). This is the cleanest first-attempt positive result in the paper, and the paper's narrative about SAFE must reflect it.
- Present the second test as a separately registered test of a modified procedure.
- Add a combined estimate, task-resampled intervals and studentized or BCa intervals (≥10,000 replicates).
- Conclude that H3 is supported at matched false alarms for this ensemble on these tasks, and not established at the same target.

**H4 and Stage 2.** E1 excludes +0.011, so I accept that its power is no longer the issue. Its precision, though, comes from nearly identical arms: 3 discordant scenes out of 1,000. That reflects a design in which an earlier alarm rarely changes the outcome. "Earlier warning does not raise success" therefore holds only for a full reset with the remaining budget. H4 as stated should leave Stage 2, and E1 should be reported as completed and not registered. Whatever replaces it must be specified and timestamp-registered with the AC before data are collected, with all relevant existing data declared (the E3 pilot already exists).

### 4. New concerns raised by the response

- **Native bands.** Bonferroni puts each fused band at a different false-alarm count from the constant-threshold rule. Matched gains depend strongly on that count (H3: 0.054 → 0.113), so the two rows cannot isolate threshold shape. Against G, Hide-and-Seek's band gains 0.013 and −0.016, where the constant threshold gains 0.048 and 0.097. "About the same gain" overclaims.
- **Unidentified numbers.**
  - The RLDX-1 seen reference of 0.087 matches neither H3 (0.113) nor Table II (0.110).
  - SAFE-LSTM's unseen matched gain is now 0.013, against 0.026 in Table II.
  - RLDX-1 seen "2.3 s / 2.3 s" uses the adaptive path, not H3.
- **Point estimates near interval edges.** In each of these the estimate is 2–3× farther from the lower bound than from the upper:
  - 0.157 [0.017, 0.224];
  - 0.133 [−0.010, 0.181];
  - 0.113 [0.049, 0.141].

  Re-matching makes the statistic a step function, so percentile intervals carry no coverage guarantee. A coverage simulation is needed.
- **H2 untested.** H2 is defined on seen tasks with P, yet every contrast reported is on unseen tasks. One of them uses the zero-input control, which the response itself calls uninformative there.
- **Fixed paths shrink the key contrast.** SAFE-MLP's matched gain rises from 0.015 to 0.039, against Hide-and-Seek's 0.057.
- **E1.**
  - "Retries succeed at 0.515" cannot hold within budget if P − no reset is −0.002.
  - With 3 discordant pairs the intervals should be exact.
  - The submission's simulated +0.034 reset gain lies outside E1's [−0.019, 0.015], which undermines the planned E3 simulations.
  - Which Hide-and-Seek path did E1 use? Its data predate the 12 Nov re-fix.
- **Practical size.** The XR-1 seen matched gain is 1.2 s, about 1.5 inferences.

### 5. The Extension Charter

**Essential:** items 1, 2 (redone), 3, 4, 7 and E3.

**Drop or reword:**
- **E2:** a new policy plus world-model monitors by mid-April is unrealistic. Restrict it to STAC on the existing policies, or drop it.
- **The current-state intervention:** drop it unless it is fully specified by the Charter deadline.
- **Items 5 and 6:** feasible but secondary.
- **My original replication item:** with a per-task SD of about 0.23 H_k, 80% power needs about 130 tasks (for 0.056) or about 200 (for 0.048 over G). I now ask for estimation instead.

**Missing:** multiplicity control, an inventory of tests, heterogeneity, H2 on seen tasks, and the H3 re-analysis.

**Required items:**
1. Fixed paths as primary; training-conditional and per-task FPR; the stratified-sampling argument written out.
2. Full-pipeline CIs for every number in the abstract and conclusion:
   - with independent ensembles (≥5) as a resampling level;
   - with studentized or BCa intervals as primary;
   - with ≥10,000 replicates at decision boundaries;
   - with one coverage simulation.
3. H3 reported and analysed as in Sec. 3.
4. An inventory of every confirmatory test and dataset (dates, rules, outcomes), all reported.
5. Registered H1/H2 decision rules with Holm control across monitors × seen/unseen. H2 contrasts on seen tasks with P.
6. Equivalence margins set before Stage 2 analysis and justified in seconds and false-alarm equivalents, applied to every null claim (TOST).
7. Native bands calibrated on the nested path, standalone and fused, with FA counts and CIs.
8. A registered estimation study on fresh RoboCasa365 tasks treated as unseen, against G, with a stated target precision.
9. A per-task forest plot, the random-effects variance and a prediction interval for a new task.
10. Risk-set AUC by normalized time.
11. E1 reported as completed, with exact paired intervals, budget accounting and a post-mortem of the simulation.
12. E3 specified in full in the Charter:
    - continuations per state, time grid and threshold;
    - validation of approximate state restoration;
    - how uncertainty propagates into lead;
    - sample size and decision rule.
13. The open W8 items, and release.

### 6. Updated score, recommendation and confidence

**Score: 3. Recommendation: accept to Stage 2 under the revised Charter, conditional on the AC's checks (Sec. 7). Confidence: 4.** The protocol and the negative findings are sound and better supported than before, and the authors' candour deserves credit. But H3 is mixed, Hide-and-Seek's unseen advantage over G is unproven, and Stage 2 must be re-specified before it can be judged.

### 7. Confidential comment to the area chair

Please check what the timestamped rules contain, not only their dates. In particular, check whether they specify H3's bootstrap design: the paper describes only one procedure, so the response's account of the H3 intervals cannot be verified from the text. Please also check whether E1's result had been analysed before the submission described E1 as planned. If it had, that is a policy matter, and I would not oppose rejection on that ground alone. On the science I support acceptance.

---

# Reviewer 3: post-rebuttal response

## 1. Summary of my updated assessment

The rebuttal does a lot of real offline work. Under SAFE's own band, SAFE-MLP still gains nothing; G is now reported with full-pipeline CIs; the timers' alarms at the limit are counted; and gains are given in seconds. The new numbers mostly confirm that the effect is small in practice:
- **Seen tasks (XR-1):** the best monitor adds 1.2 s at matched false alarms, and the CI includes zero.
- **Unseen tasks:** Hide-and-Seek is not clearly earlier than a timer told H_k (0.048 and 0.097, CIs include zero). Under its own band it gains only 0.013 and −0.016 over that timer.

The two disclosures matter more than any of these numbers. The one positive confirmatory result followed a failed pre-registered test, and the Stage 2 experiment we judged as a plan had already returned a null. The test itself remains a sound evaluation method with a clear message for deployers. But the claim that earlier warning has practical value is now unsupported, and the revised Stage 2 lists intentions, not experiments. I lower my score.

## 2. My original concerns, one by one

**Weaknesses**
- **W1 (fidelity): Partly resolved.** Under the original bands, SAFE-MLP stays near zero (+0.006 and −0.027), the naming is fixed and ActProbe is back. Still missing: a reproduced published number, Hide-and-Seek on the full hidden state (it still uses a 128-d PCA), and a test of SAFE-MLP's per-inference loss, a plausible cause of its saturation. I cannot verify SAFE's released code from memory.
- **W2 (unseen comparator): Partly resolved.** G with CIs, the corrected Fig. 2 text and the zero-input concession are what I asked for. Still open: which fusion gives "0.048 over G", the deferred shuffle control and t/H_k variant, and an abstract that still leads with E.
- **W3 (small, fragile effects; units): Resolved as reporting, confirmed as substance.** Seconds, per-task counts (21 tasks positive, 16 negative) and the new CI [−0.017, 0.130] now show the problem plainly. Only means are given, and the truncation analysis is removed rather than explained.
- **W4 (Stage 2): Not resolved.** E1 has an answer, but from a design insensitive to lead (§4), and the experiments replacing it have no protocol.
- **W5 (premise): Partly resolved.** A success-check delay analysis is promised. But the non-timeout setting is silently dropped, the title is unchanged, and the per-task conformal limit (n ≥ 19 needed, 10 available) is not acknowledged.
- **W6 (H3 task mix): Partly resolved.** Conceded and deferred. Why the matched gain is twice the same-target gain (a throttled timer) is still not explained.
- **W7 (guarantee): Resolved by commitment.** Contribution 3 is narrowed, fixed paths become primary and the proof handles ties. The fixed-path numbers have no CIs yet.
- **W8 (comparators): Partly resolved.** A stage-level timer is committed. Time-conditional fusion, progress monitors and STAC on the existing policies are not.
- **W9 (inconsistencies): Mostly resolved.** The response explains the two calibration rules, defines E's convention and fixes Sec. III and TWA. New inconsistencies appear (§4).
- **W10 (positioning): Not resolved.** The response does not address it.

**Questions**
- **Q1: Partly resolved.** The sum and the per-inference BCE are explained; nothing is reproduced.
- **Q2: Mostly resolved.** Fractions alarming only at the limit and recomputed bACC are given for timers, but not for monitors.
- **Q3: Resolved.** The figure and tables use different calibration rules; one rule throughout would be cleaner.
- **Q4: Partly resolved.** The CI is given; the fusion and its FPR are not.
- **Q5: Resolved.** The authors concede the point.
- **Q6: Not resolved.** Deferred to the Charter.
- **Q7: Resolved.** It is saturation, and one RLDX-1 seed is constant.
- **Q8: Partly resolved.** Ensembling was chosen on validation data; the timer behind "21% to 57%" is still unnamed.
- **Q9: Resolved,** with the consequences discussed in §3.
- **Q10: Not resolved.** The analysis was moved out of the main text, not explained.
- **Q11: Not resolved.** Deferred to the Charter.
- **Q12: Partly resolved.** A definition is promised but not shown.
- **Q13: Partly resolved.** Only means are given; no medians or IQRs by task type.
- **Q14: Not resolved.** E1 supersedes it, but the response does not say how +0.011 and the 0.034 "simulated resets" were obtained, or why they disagree with E1.
- **Q15: Not resolved.** "Different seeds" does not explain a halved FPR.
- **Q16: Partly resolved.** Recall of 0.71 is acknowledged; the low-FPR analysis is deferred.
- **Q17: Partly resolved.** The disclosure explains the 1,600 rollouts, but not "Success Rate".

## 3. The two disclosures

**H3 tested twice.**
- **What happened.** In the first pre-registered test, Hide-and-Seek failed (0.032 [−0.001, 0.111]; matched 0.052 [−0.017, 0.099]) and SAFE-LSTM passed. The submission reported only the second test, with a re-fitted path. It described the first test's data as "1,600 further" validation rollouts.
- **Why it is selective.** Each test was pre-specified, but reporting only the one that passed is selective reporting. The second test's same-target lower bound, 0.001, would not survive any correction for two looks.
- **The same pattern on XR-1.** Hide-and-Seek's rule was written after SAFE-MLP had failed on the same test set.
- **What H3 now supports.** H3 for Hide-and-Seek is mixed. What is supported is weaker: on these 20 tasks there is rollout-specific signal on RLDX-1 (SAFE-LSTM in the first test, Hide-and-Seek in the second).

**E1 already run.**
- **Timing.** E1 was collected on 10–11 Nov, before the second H3 rule (12 Nov). The submission's power simulation, its "estimates rather than tests H4", and its choice of RLDX-1 because "simulated resets" gain 0.034 described an experiment whose null was already in hand. In a two-stage format this is the most serious problem: we judged a plan that was in fact a result.
- **H4.** I accept that H4 is answered negatively.
- **Practical motivation.** E1 removes the only closed-loop evidence that lead has value. The seconds table shows why: about 1–2 s of extra warning on seen tasks cannot decide a retry.
- **What a deployer should take away.** On seen tasks, set a per-task timeout first. The best monitor adds about one action chunk of warning on average. That warning is concentrated on a few short tasks, the monitor alarms later than the timer on 16 of 38 tasks, and resetting on it changes nothing. On new tasks, scale a timeout to the task's limit. Whether monitors pay off before recoverability decays is exactly what E3 must show.
- **Stage 2 plan.** The one well-specified Stage 2 experiment is gone.

**Credibility.** The disclosure was voluntary and specific, and I do not assume bad faith. But my Strength 3 rested on the pre-specification as reported, and I discount it until the AC has verified the record. In the paper, the authors must:
- report both H3 tests, including SAFE-LSTM's pass;
- state the order of the XR-1 tests;
- report E1 as a pre-planned test of H4 that failed, not as "superseded";
- correct the "1,600 further rollouts" description and the 0.034 statement;
- add a dated appendix listing every test-set analysis and closed-loop run.

## 4. New concerns raised by the response itself

1. **"About the same gain" is wrong against G.** Under its own band, Hide-and-Seek gains 0.013 (XR-1) and −0.016 (RLDX-1) over G, against 0.048 and 0.097 with the constant threshold. On RLDX-1 unseen tasks it also falls from 0.157 to 0.096 over E. Under its own alarm rule, against the timer a deployer would use, it has no unseen-task advantage.
2. **The primary analysis changes the SAFE headline.** On the fixed path, which the Charter makes primary, SAFE-MLP's matched gain is 0.039 against Hide-and-Seek's 0.057 (adaptive path: 0.015 against 0.056). Its same-target gain is 0.007, so this is again a throttled timer. "SAFE-MLP adds 0.015" and the gap between the two monitors probably will not survive, and the response does not say so.
3. **One quantity, three values.** Hide-and-Seek's matched gain over P on RLDX-1 seen tasks is 0.052 (first test), 0.113 (second test) and 0.087 (§1 table, path and test set not stated). That spread is the fragility.
4. **The timers' alarms at the limit cut both ways.** P and G still give positive lead on at least 95% of failures, so the confound survives; I give credit for that. But E gives no warning on 50% and 80% of failures, so "gain over E" largely measures alarming at all on short tasks. The atomic/composite split reproduces the pooled gains exactly (0.097, 0.157). Positive gains on 35 of 38 tasks are expected against such a comparator.
5. **Seconds are reported against the weak comparator.** They are given over E but not over G, where proportionally they would be about 4 s, with a CI that includes zero. RLDX-1's seconds use the adaptive path, not the H3 test, and its 0.4 s clock is not in the paper.
6. **H3 has a narrower population.** Its CIs do not resample tasks or seeds, while the new XR-1 CIs do. The only interval clear of zero is the one with the narrower population.
7. **E1's precision reflects insensitivity, not power.**
   - Only 3 of 1,000 scenes are discordant. Both rules reset almost the same scenes with the same retry seed, and about 2 s of extra warning rarely decides whether a retry fits in what is left of 1.25 H_k. "Moot" overstates.
   - A percentile bootstrap on three discordant pairs is not valid; use an exact McNemar test.
   - P minus no reset is −0.002 [−0.019, 0.015], which excludes the submission's 0.034.
   - It is unclear what "0.515" is.
   - E1 predates the second H3 path, so it likely ran the configuration that failed the first test.
8. **The revised Stage 2 cannot be run as stated.**
   - **Intervention.** "Intervention from the current state" names no intervention. If the policy's action distribution depends only on its current input, restarting the same policy from the current state cannot raise expected success. The 31%-to-9% pilot conditions on the original rollout's later failure. An intervention has value only if it changes the policy or the scene: a recovery primitive, a re-prompted subtask or a human.
   - **E3.** Approximate branching needs a fidelity check. A dense grid with about 20 continuations per state on hundreds of failures would be about 25 times the size of an H3 test.
   - **E2.** It still names nothing.
9. **Smaller problems.**
   - "760/800 calibration successes" are calibration *rollouts* (XR-1 has 380 calibration successes).
   - SAFE-LSTM's unseen gains (0.045 and 0.013) differ from Table II (0.056 and 0.026) without a label.
   - ActProbe's normalized timestep needs H_k, which contradicts the revised Sec. III.
   - The interval 0.133 [−0.010, 0.181] is again strongly asymmetric.

## 5. The Extension Charter

**Essential:** calibration, uncertainty, unseen-task comparators, fidelity and E3.

**To drop or reword:**
- Drop E2, or make it optional and limited to monitors on the existing policies.
- Make the intervention conditional on E3 showing headroom.
- "E1 reported as completed" should read "reported as a failed pre-planned test".
- Say whether the common-task comparison needs new rollouts.
- Limit the independent ensembles to the two headline monitors.

**Missing:** the non-timeout setting, E1 diagnostics, median seconds, time-conditional fusion, registered protocols with dates, and the record items. A confirmatory XR-1 replication is desirable if time allows; I defer to R2 on it.

**Items I would require:**
1. **Record.** Both H3 tests (with SAFE-LSTM), the order of the XR-1 tests, E1 as a failed test of H4, the corrected descriptions, and a dated analysis-history appendix.
2. **H3 inference.** A stated rule for combining the two looks, whether H3 holds under it, and an explicit statement of the population.
3. **Calibration and uncertainty.** Fixed paths primary. Full-pipeline CIs for every number in the abstract and conclusion. Per-task and training-conditional FPR, and the n ≥ 19 limit stated.
4. **Unseen tasks.** G first in the abstract, with the fusion and its FPR stated. E as secondary, with its at-limit fractions. Results under the original bands against G, a shuffle control and a t/H_k variant.
5. **Fidelity.** One reproduced published SAFE number, SAFE-MLP with per-rollout weighting, Hide-and-Seek on the full hidden state, and ActProbe in full.
6. **Units.** Medians and IQRs in seconds, atomic and composite, against P and G, plus false-alarm equivalents.
7. **E1 diagnostics, from the existing logs.** Resets per rule, remaining budget at reset, retry success, false-alarm resets, time-to-success, longer budgets if logged, an exact McNemar test, and the Hide-and-Seek path used.
8. **E3, registered with the AC by mid-January and before any data.** One policy, stratified tasks, at least 150 failures, bisection in time, at least 20 continuations per state, a point-of-no-return threshold with a monotone fit and CI, a branching-fidelity check and a compute budget. Report lead to that point for P, G, Hide-and-Seek + P and SAFE-LSTM + P.
9. **Intervention.** First, using E3's states, measure a named intervention's success before and after the point of no return. Run it in closed loop only above a pre-stated level of headroom, with an endpoint, comparators, sample size and decision rule registered in advance.
10. **Scope.** Success-check delay; FIPER at 5% and 10% FPR, with lead to the failure end; or a title restricted to timeout-terminated benchmarks.
11. **Comparators.** A stage-level timer and one time-conditional fusion.
12. **Release** of code, scores, alarm times and E1/E3 logs.

## 6. Updated score, recommendation, confidence

**Score 3. Accept to Stage 2 under the Charter, conditional on AC verification of the record and on E3 being registered before data collection. Confidence 4.**

The evaluation method is sound, falsifiable and useful, and the rebuttal makes its message clearer: elapsed time is the baseline, and on seen tasks monitors barely beat it. I lower my score because the confirmatory record was reported selectively, H4 has already failed, and the remaining Stage 2 is unspecified.

## 7. Confidential comment to the area chair

Please verify the commit hashes and timestamps for the three rules, the dates on which E1 was collected and any E1 analysis plan. Please also ask the authors to confirm in writing that no other test-set analysis or closed-loop run was omitted. Relabelling the failed first H3 test's 1,600 rollouts as validation data concerns me more than the omission itself. I weigh the voluntary disclosure in the authors' favour: if verification is clean, I support acceptance under the Charter; otherwise I would move to reject.
