# Mock review, RSS 2027 Stage 1 — 16 November 2026 (draft v3)

**Draft reviewed:** draft v3 (`paper-drafts` commit `a08ad06c`, 5 + 1 pages).

**Setup:**
- Three independent reviewers read only the PDF and a copy of the LaTeX with every comment
  stripped. They saw no internal notes, run names or project history, and none saw the earlier
  mock reviews.
- They followed the RSS 2027 Stage 1 rules: reviewers judge the hypotheses and methodology,
  experiments may be preliminary, and the outcome is reject or invite to a rebuttal, with an
  Extension Charter.

| Reviewer | Expertise | Score (1–5) | Confidence |
|---|---|---|---|
| R1 | Failure detection (SAFE, FIPER, Hide-and-Seek, STAC, RESCUE) | 4, invite | 4 |
| R2 | Statistics, conformal prediction, experimental design | 4, invite | 4 |
| R3 | Robot-learning practice, VLAs, deployment, retry | 4, invite | 4 |

## Area-chair meta-review

**Recommendation: invite to rebuttal.**

**Points of agreement.** All three reviewers find:
- the question important and practically relevant;
- the duration-confound evidence striking (timers at bACC 0.97–0.99; zero-input ROC-AUC
  matching);
- the input ablations and null fusions well designed, and the pre-specified second-policy test
  rare and welcome;
- Proposition 1 correct in substance;
- the reporting candid.

R1 and R2 checked that the monitors' 5%-target points in Fig. 2 equal Table I exactly.

**Consensus concerns, roughly in order of weight:**

1. **Baseline fidelity (R1, R2, R3, ranked first by R1 and R3).**
   - Monitors are thresholded at a constant level on their running maximum, not with their
     original time-varying conformal bands.
   - For SAFE-MLP's summed score this is close to a timer by construction. The 85%/92% "outputs
     above 0.9" diagnostic and SAFE's curve lying on E's in Fig. 2 show it.
   - So "SAFE adds nothing on unseen tasks" may describe the thresholding, not SAFE.
   - "SAFE" in the abstract and conclusion means SAFE-MLP. SAFE-LSTM does gain on unseen tasks
     (0.026 and 0.075 matched).
   - Hide-and-Seek uses a 128-d PCA, and ActProbe is dropped.
   - Asked for: original alarm rules alongside the constant-threshold versions, and one
     reproduction of a published SAFE and Hide-and-Seek number.
2. **The comparator on unseen tasks (R1, R2, R3).**
   - Sec. III says monitors use H_k, yet E is chosen because monitors are "not told the limit".
   - The abstract reports 0.097 over E but not 0.048 over G, and neither has a CI.
   - Near 5% FPR, Hide-and-Seek's curve is at or below G's on XR-1 (checked below), so the text
     overstates.
   - The zero-input control on unseen tasks is a timer by construction under pooled
     normalization, and the shuffle control is not run there.
3. **Uncertainty (R1, R2, R3).**
   - The CIs resample failures but not successes, and do not re-match the timer.
   - Calibration-set and training-seed variance are excluded.
   - Most headline numbers (0.097, 0.048, truncation, lead-optimized timer, H2 contrasts) have
     no interval.
   - R2 estimates that success sampling alone moves the matched comparator by about ±0.03,
     which is the size of the effects.
   - The H3 matched interval [0.049, 0.141] is oddly asymmetric (R2).
   - "Adds nothing / as well as" claims need equivalence tests (R2).
4. **The guarantee does not cover the headline numbers (R1, R2, R3).**
   - XR-1's Tables II and III use the adaptive path. The bound holds only marginally, not per
     task and not on unseen tasks.
   - Asked for: fixed path (or Learn-then-Test) as the primary analysis.
   - R2 also asks for the proof to handle ties, and for a training-conditional version.
5. **Heterogeneity and scope (R1, R2, R3).**
   - Five tasks carry 78% of the gain, 16 tasks are later than P, and RLDX-1's composite tasks
     are negative.
   - Lead as a fraction of H_k overweights short tasks; seconds are asked for.
   - RLDX-1 is 70% atomic against 26% for XR-1, so H3 confounds policy with task mix.
   - The paper covers one simulator with timeout-only failures and an oracle success check (R3),
     and the title generalizes.
6. **Stage 2 (R1, R2, R3).**
   - E1 has about 19% power for the stated +0.011 (R2) and a sim-only reset (R3).
   - E2 names no policy or world model; E3 has no protocol.
7. **Internal consistency (R1, R2, R3).**
   - Fig. 2's timer points differ from Table I's.
   - The zero-input curves plateau.
   - Table III mixes calibration paths.
   - Several claims about Fig. 2 are inexact.
   - TWA attribution, δ overloading and undefined pilot terms.

**Questions about pre-specification (R1 Q8, R2 Q3–Q4).** Reviewers ask:
- which XR-1 analyses were fixed before the test set was examined;
- whether Hide-and-Seek and ensembling were chosen on validation data;
- how the H3 path was fixed and on which data;
- whether a timestamped record exists.

### Reviewer claims checked against our evidence

| Claim | Verdict |
|---|---|
| XR-1 unseen: near 5% FPR, G dominates Hide-and-Seek in Fig. 2 (R1, R2, R3) | **Correct.** R18: G (0.0474, 0.219) beats H&S (0.0509, 0.214). H&S is above G from 0.061 (0.251 vs. G 0.236 at 0.063). The text's "above G's" is wrong near the target. |
| XR-1 seen: "only Hide-and-Seek's curve lies above P's" is inexact (R2, R3) | **Correct.** SAFE (0.0465, 0.215) beats P (0.050, 0.209); Mahalanobis (0.0763, 0.275) is above P (0.0763, 0.265). |
| Fig. 2 timer points differ from Table I (R1, R2, R3) | **Correct, explained.** Fig. 2 calibrates every curve, timers included, with Table I's empirical rule for monitors. Table I's P uses Proposition 1's conformal margin, and its E row comes from R14 (conformal). The caption should say so, or the timer curves should use the conformal rule. |
| Zero-input curve plateaus on RLDX-1 seen at (0.025, 0.125) (R1, R2, R3) | **Correct** (R18 printout). Likely a saturated score: calibration maxima tie, so no threshold reaches FPR between 0.025 and the next step. Check the model before relying on it. |
| The zero-input control on unseen tasks is a timer by construction (R3) | **Correct.** Zero inputs and pooled normalization give one function of t per fold. Its "adds nothing to E" is expected, not evidence. |
| "At most 0.004 when matched" contradicts Table II (R2) | **Misread, but the text is ambiguous.** 0.004 is PCA-KMeans's *ensemble* matched gain (R14); Table II shows single models. Say "as ensembles". |
| Sec. III gives monitors H_k, but E is justified by monitors "not told the limit" (R1, R2, R3) | **Correct.** The setup sentence predates draft v3. |
| "SAFE" in the abstract is SAFE-MLP; SAFE-LSTM gains on unseen tasks (R1, R3) | **Correct.** Single-model matched gains over E: XR-1 0.026 ± 0.017, RLDX-1 0.075 ± 0.011. |
| Table III mixes the adaptive path (XR-1) and the fixed path (RLDX-1, H3) (R1) | **Correct.** The caption does not say so. |
| The proof's "rank is uniform" fails with ties (R2) | **Correct.** The bound still holds by the quantile lemma; the wording should change. |
| E1 has about 19% power for +0.011 (R2) | **Arithmetic correct.** The paper already says E1 "estimates rather than tests". (E1 has since run: −0.001 [−0.004, 0.002].) |
| Timers' bACC counts alarms at the final inference (ℓ = 0) as detections (R1, R3) | **Correct** by our definition. The share of such failures should be reported. |
| TWA attributed to Hide-and-Seek (Sec. II) and "as defined by FIPER" (Table IV) (R1, R2, R3) | **To check** against both papers. |
| "0.888 against 0.878" is ambiguous (R1) | **The order is right as written** (zero input 0.888). Rephrase so the reader can't misread it. |

### Suggested triage

**A. Text fixes for draft v3 (no new numbers):**
1. Fig. 2 claims.
   - Seen tasks: most curves lie on or near P's, and only Hide-and-Seek's lies clearly above it.
   - Unseen tasks: Hide-and-Seek lies above E's at every FPR, and above G's from about 6% FPR.
2. Sec. III: monitors get the policy features, t and the task. Lead uses H_k for scoring; G and P
   are timers that use H_k.
3. Abstract and conclusion: say "SAFE-MLP" where the claim is variant-specific. One clause on
   SAFE-LSTM's unseen-task gain.
4. Unseen headline: give 0.048 over G next to 0.097 over E. **This is your decision:** sensei
   asked for E as the main comparator, and all three reviewers want G in the headline.
5. The "learned elapsed time" paragraph: say the zero-input model is a timer by construction on
   unseen tasks, and rest the argument on the seen-task ablations (shuffle, first step) and the
   matched gains.
6. Proposition 1: ties wording, and state the stratified sampling.
7. Fig. 2 caption: timers use the monitors' empirical rule, hence the small differences from
   Table I.
8. Table III caption: adaptive path on XR-1, fixed path on RLDX-1.
9. Referents and symbols:
   - "Both scores" → SAFE-MLP and Hide-and-Seek;
   - "0.004 when matched" → as ensembles;
   - "seen tasks" → "the other tasks";
   - a separate symbol for E's cutoff;
   - define or drop the "overdue-stage rule";
   - retitle Sec. VI-C, since it now holds FIPER.
10. Limitations: Hide-and-Seek's PCA input; FPR controlled marginally, not per task; an oracle
    success check.

**B. Offline analyses worth running before 4 December (existing scores, no rollouts):**
1. Original alarm rules: SAFE's functional conformal band (in `robocasa/recovery/safe/conformal.py`)
   and Hide-and-Seek's band, against the timers. This is the reviewers' top request.
2. CIs for the unseen gains (0.097, 0.048, 0.136/0.140), with a bootstrap that also resamples
   successes and re-matches the timer.
3. Timers' share of detections at the limit, lead in seconds, and a per-task distribution.
4. Check the zero-input model's saturation on RLDX-1 seen tasks.

**C. Extension Charter / Stage 2 (answer in the rebuttal):**
- fixed path or Learn-then-Test as the primary analysis;
- a risk-set (landmark) AUC;
- more tasks and a task set common to both policies;
- E1 framed as estimation, or re-powered;
- protocols for E2 and E3;
- FIPER at 5% FPR;
- a setting where failures are not all timeouts.

**D. Pre-specification questions.** R1 (Q8) and R2 (Q3–Q4) ask how Hide-and-Seek, the ensembles
and the H3 path were chosen, and on which data.
- The truthful answer for H3 is that its path was fixed on the 1,600 validation rollouts, which
  were collected for an earlier test of H3.
- A rebuttal must say so if asked. Stating it in the paper would pre-empt the question.

---

## Reviewer 1

Expertise: runtime failure detection and monitoring for robot policies (SAFE, FIPER, Hide-and-Seek, STAC, ActProbe, RESCUE).

### Summary

The paper studies a confound in runtime failure detection for VLA policies. Under success-terminated, time-limited protocols such as RoboCasa365 and LIBERO, every failure is a timeout, so offline metrics such as ROC-AUC and bACC partly measure episode duration. The authors propose to credit a monitor only for warning *earlier than a time-only timer at the same false-alarm budget*. The timers are:
- **P**, on seen tasks: per task, the 95th percentile of success durations plus a shared margin δ.
- **E**, on unseen tasks: one elapsed-time threshold for all tasks.
- **G**, a further comparator: a single fraction of each task's limit H_k.

The instrument is an OR-fusion of a monitor's thresholded running-max score with the timer. It is calibrated along a nested threshold path, and a split-conformal rank argument gives a marginal FPR bound (Prop. 1). The main metric is the gain in mean warning lead ℓ = (H_k − T)/H_k over the timer. It is reported at a 5% target and at "matched" test false alarms. Input ablations of Hide-and-Seek (zero input, shuffle, first step) separate learned elapsed time from evidence specific to the trajectory.

Results:
- **XR-1, 38 RoboCasa365 tasks, 760 test rollouts.** Timers reach bACC 0.97–0.99, against at most 0.82 for learned detectors. Most monitors add no more than about 0.03 of the time limit at matched false alarms.
- **SAFE-MLP:** +0.015 on seen tasks (CI [−0.007, 0.041]) and about 0 on unseen tasks.
- **Hide-and-Seek, three-seed ensemble:** +0.056 on seen tasks (CI [−0.014, 0.120]) and +0.097 on unseen tasks against E.
- **RLDX-1, 20 tasks, pre-specified test (H3):** +0.113 at matched false alarms (97.5% CI [0.049, 0.141]).
- **FIPER, re-run in its own code:** it beats a timer by 0.146 at FIPER's own FPR of 0.346.
- **Where the gains come from:** atomic tasks.

Stage 2 proposes closed-loop reset/retry (H4), other monitor families (E2) and lead measured to a point of no return (E3).

*Note on sources:* several cited works postdate what I can verify from memory: Hide-and-Seek, RESCUE, ActProbe, CheckVLA, SAFECAST, XR-1 and RLDX-1. For these I rely on the paper's own descriptions. Statements about SAFE, FIPER, STAC and FAIL-Detect below are from memory and are marked as such.

### Strengths

1. **The problem is important and well framed.** The paper takes the right stance on duration: "duration is a shortcut only for offline metrics: online, it is legitimate evidence." This improves on equal-length evaluation, which removes the confound but also discards information a deployed robot really has. The question asked is the right one: "not whether duration is a shortcut, but whether existing monitors carry early warning beyond it."
2. **The input ablations are a clever and convincing control.** A Hide-and-Seek LSTM fed zero inputs matches the ROC-AUC of the one reading policy features (0.888 vs. 0.878). This alone shows that ROC-AUC is not informative under this protocol. The first-step and shuffle ablations separately control for task or scene identity and for the task's typical trajectory.
3. **The statistical practice is better than is usual in this area.**
   - Train, validation, calibration and test sets are disjoint.
   - The bootstrap is clustered by task and paired across methods.
   - Noise and within-task resampled null fusions are included.
   - The paper adds a lead-optimized timer and truncation checks.
   - It tests a pre-specified H3 decision rule on a second policy, fixed before rollouts were collected (Sec. VI-A).
   - It discloses and quantifies the FPR inflation from adaptive path selection (0.047 → 0.055 over 200 re-splits).
4. **Reporting is candid.**
   - CIs that include zero are stated in the abstract.
   - "Hide-and-Seek + P alarms later than P on 16 tasks" is reported.
   - The paper admits "E1 estimates rather than tests H4."
   - FIPER was run unchanged in its own code with its own alarm rule. This is a good template for how the test should be applied to other monitors.
5. **The numbers are largely internally consistent.** I checked:
   - Timer bACC follows from TPR = 1 and the stated FPRs, e.g. P: (1 + 0.945)/2 = 0.9725 → 0.972.
   - The 5%-target points of the monitors in Fig. 2 match Table I exactly: H&S 0.2461, SAFE 0.2077 and Mahalanobis 0.2170 (seen); H&S 0.2511 and SAFE 0.1280 (unseen).
   - (10·0.160 + 28·0.039)/38 = 0.071 reproduces Hide-and-Seek's ensemble gain from the atomic/composite split.
   - 0.071 − 0.030 = 0.041 (H&S minus SAFE).
   - H_k = 29–272 inferences = 22.5–217.5 s.
   - The false-alarm counts give the stated FPRs: 21/380, 27/400 and 19/400.
   - The proof of Prop. 1 is correct: it is the standard rank argument, and ties only help.

### Weaknesses

**1. Monitors are not evaluated under their own alarm rules, and the thresholding used here injects duration. The headline claims about SAFE may be artifacts of the protocol.**
- Sec. IV-A: "Unlike the original methods, which threshold with time-varying conformal bands [7, 21], we threshold every score at a constant level on its running maximum."
  - A constant threshold on a running maximum grows more likely to fire with elapsed time almost by construction, because the running max of any noisy score increases with t.
  - A constant threshold on SAFE-MLP's *summed* score is effectively a counter.
- The paper's own diagnostic supports this: SAFE-MLP outputs exceed 0.9 on "85% of success and 92% of failure inferences."
  - That is a nearly constant per-step classifier.
  - One plausible cause is the confound acting in training: failures run to H_k and therefore contribute far more inference-level examples than successes. The paper does not say whether the loss is weighted per rollout.
- Fig. 2 confirms that SAFE's curve is the timer's curve. On RLDX-1 unseen tasks, SAFE plots at (0.0425, 0.0556) and (0.0750, 0.0735); E plots at (0.0425, 0.0553) and (0.0750, 0.0740).
- From memory, SAFE calibrates a time-varying functional-CP band on successful rollouts, which is designed to absorb exactly this dependence on time.
- Yet the abstract and conclusion state findings about SAFE as such: "the SAFE failure score adds 0.015 … and nothing on unseen ones"; "on unseen tasks SAFE's alarms carry elapsed time."
  - SAFE-LSTM, the other SAFE variant, *does* add lead on unseen tasks in Table II: +0.026±0.017 matched on XR-1 and +0.075±0.011 on RLDX-1.
- Other departures from the original methods:
  - Hide-and-Seek runs on a 128-d PCA of the features.
  - Only one action-head layer is read.
  - ActProbe is "reduced to its magnitude feature" and then omitted because it "never alarms on unseen tasks." Yet the paper says ActProbe beats internal-feature baselines *on RoboCasa* and feeds the model a normalized timestep. That makes it the most relevant time-aware baseline here.
- Sec. VII says the test "needs only a monitor's alarm times," and the authors did run FIPER with its own alarm rule. Nothing prevents doing the same for SAFE and Hide-and-Seek.
- **Why it matters:** the paper's main message is a re-evaluation of prior monitors. If the shortfall comes from this evaluation's thresholding and reimplementation choices, the conclusion about the field does not follow.

**2. On unseen tasks, the headline number uses the weaker comparator, which is inconsistent with the problem setup.**
- Sec. III says a monitor decides "using only the policy features so far, t, the task and H_k." The Limitations say "monitors assume a known task, a time limit and a success check."
- Yet the primary comparator on unseen tasks is E, which "like the monitors, is not told the new task's limit." G is told H_k and is acknowledged to be "a stronger comparator."
- Near the operating point in Fig. 2 (XR-1, unseen tasks):
  - G reaches about 0.22 lead at test FPR 0.047–0.063, against 0.129 for E at 0.050.
  - Standalone Hide-and-Seek is *at or below* G: H&S (0.0430, 0.186) and (0.0509, 0.214), against G (0.0395, 0.202), (0.0474, 0.219) and (0.0632, 0.236).
  - Hide-and-Seek only rises above G at FPR ≳ 0.06.
  - So "Hide-and-Seek's lies far above E's and above G's" (Sec. VI-B) holds only at higher FPRs.
- The matched gain over G (0.048) is about half the abstract's 0.097. Neither number has a CI.
- E and G differ only in knowing H_k, so much of the unseen-task gain over E may be Hide-and-Seek recovering task-duration information from its features.
- The headline should use the strongest *admissible* time-only comparator. Alternatively, give the monitors t/H_k and compare them to G.

**3. Statistical support for H1 on the primary policy is inconclusive, and the FPR guarantee does not cover the primary analysis.**
- **CIs include zero.** On XR-1, the matched CIs include zero for both monitors that were given CIs: SAFE [−0.007, 0.041] and Hide-and-Seek [−0.014, 0.120]. The contributions and conclusion ("Hide-and-Seek keeps trajectory-specific warning") still lean on these results.
- **The main analysis falls outside Prop. 1.**
  - Tables II–III use the *adaptive path* for XR-1, which violates Prop. 1's condition. The expected FPR is 0.055 and the test FPRs are 0.055–0.062.
  - The version that respects the guarantee is mentioned once: "0.072 at 0.061 FPR." It does not say whether this is same-target or matched, and it has no CI.
  - Contribution 3 nonetheless says the calibration "bounds the FPR in finite samples."
  - The bound holds only in expectation over calibration draws. It does not hold on unseen tasks. Exchangeability is only approximate when calibration and test sets contain exactly 10 or 20 successes per task.
- **The CIs are anti-conservative.**
  - They are "conditional on the fitted thresholds and the matched timer."
  - They resample failures but not successes, so variability in false alarms is ignored and the timer is not re-matched in each replicate.
  - This matters for H3's same-target lower bound of 0.001.
- **H1 is underspecified.** It says "OR-fusing a policy monitor" without naming one. With 7 monitors × seen/unseen × same/matched, the hypothesis is confirmed if any single cell wins.
  - The focal monitor (Hide-and-Seek) and the decision to use three-seed ensembles appear to have been made after seeing the XR-1 test set. Ensembling nearly doubles the gain: 0.039 → 0.071 same-target and 0.036 → 0.056 matched.
  - The paper does not say these choices were fixed on validation data.
- **Two tests disagree for SAFE.** SAFE "beat[s] all 100 noise and within-task resampled fusions," yet its bootstrap CI includes zero. The two procedures condition on different sources of randomness, and the paper should say what each one infers.
- **Many numbers have no table and no uncertainty:**
  - "positive at every FPR target from 0.02 to 0.10";
  - the lead-optimized timer (−0.008 and 0.063);
  - truncation (0.062, 0.110);
  - the atomic and composite ranges;
  - "21% to 57%";
  - the gain over G (0.048);
  - RLDX-1 composite (−0.036).

**4. Scope: one simulated benchmark in which every failure is a timeout; gains concentrate on short atomic tasks; the replication confounds policy with task mix.**
- The test discriminates best exactly when failures are timeouts. The Limitations concede: "Where failures end before the limit … the timer is a weaker comparator." The title still claims "the Test for VLA Failure Monitors."
- On XR-1, gains are 0.045–0.160 on atomic tasks against 0.008–0.039 on composite tasks. "Five tasks carry 78% of Hide-and-Seek's gain." Hide-and-Seek + P is *worse* than P on 16 of 38 tasks, because δ loosens from 0.07 to 0.28. On RLDX-1, composite tasks show −0.036.
- So on long-horizon composite tasks (28 of the 38 XR-1 tasks), no monitor is shown to beat a timer. That is arguably the most important finding, and it is buried in Sec. VI-B.
- RLDX-1 uses 20 tasks, 14 of them atomic (70%), against 10 of 38 (26%) for XR-1. The larger RLDX-1 gain (0.113 vs. 0.056) may reflect the task mix rather than the policy. How the RLDX-1 tasks were selected is not described.
- On FIPER's benchmark, Table IV implies a mean timer TPR of about 0.71 (2·0.810 − 0.913), so failures are not all timeouts there. That is a different regime, and the comparison is made at FPR 0.346.

**5. Positioning and novelty.**
- **The confound is already known.** FIPER notes length effects. SAFE uses equal-length evaluation (App. B.5). ActProbe feeds the normalized timestep. RESCUE observes that "all its LIBERO failures are timeouts, so a score that counts action chunks separates them perfectly" and that a fixed-step stopping rule costs less than a progress monitor.
- **The metric and bound are standard.** Warning lead is one minus FIPER's detection time, and Prop. 1 is the textbook split-conformal argument.
- **What is new** is the protocol: lead over a timer at matched false alarms, plus the ablations and a systematic re-evaluation. This is valuable, but it is a contribution of evaluation methodology, and the paper should present it that way. RESCUE (Oct 2026) looks concurrent, but the difference still needs to be stated sharply. Ideally RESCUE's fixed-step rule would be included as a comparator.
- **Time-to-event literature is missing.**
  - Success termination is a form of censoring.
  - Asking for "incremental value over a time-only model" is the standard question in dynamic risk prediction.
  - Time-dependent (incident/dynamic) ROC analysis (e.g., Heagerty & Zheng 2005, from memory) scores discrimination only among rollouts still running at t. It is a threshold-free, detector-agnostic offline counterpart of the proposed test that removes the duration confound by construction.
  - Cost-sensitive early classification is also relevant. Relating the test to these would clarify what it adds.
- **A stronger time-only comparator was used but not evaluated.** The "overdue-stage rule" in the pilot is stage-aware and uses privileged information. It is likely stronger than P on composite tasks.

**6. As designed, Stage 2 cannot test H4.**
- **E1 is underpowered by the authors' own estimate.** They write "paired difference at about +0.011 (half-width 0.02)." That implies a paired SE of about 0.010. Detecting +0.011 with 80% power at α = 0.05 needs an SE of about 0.0039, roughly 7× the planned 1,000 scenes.
- **Design alternatives** that might give a testable H4:
  - restrict to atomic tasks, where lead gains concentrate;
  - use time-to-success or successes per unit time as the outcome;
  - add scenes;
  - compare against the best time-only reset, such as the lead-optimized timer, and not only against P.
- **E2 is unspecific.** It names no policy that samples overlapping chunks and no world model or WAM.
- **E3 has no operational definition.** It needs the number of continuations per state and a success-probability threshold.
- **The motivating pilot is weak.** It uses 40 rollouts on 5 tasks (31% vs. 9%), has no CIs, and the "overdue-stage rule" is never defined. The link between lead measured against an arbitrary benchmark limit and the practical value of an alarm is the paper's central practical claim, and it remains conjecture.

**7. Details of the metric and comparator that change how results read.**
- **Lead depends on the arbitrary limit.**
  - Lead is a fraction of H_k, which ranges from 29 to 272 inferences, so short atomic tasks weigh as much as long ones. Gains in seconds are never reported.
  - Benchmark limits are arbitrary, and the truncation result is non-monotone without explanation: 0.062 at 0.8, 0.110 at 0.9 and 0.056 at 1.0.
- **"Flags every failure" is partly trivial.**
  - With c_k = min(1, ρ_k + δ), and with E apparently capped at the limit (its bACC implies TPR = 1), an alarm at the final inference has ℓ = 0 but still counts as a detection in bACC.
  - So "a timer … flags every failure" and the timers' bACC of 0.97–0.99 partly reflect alarms raised at the moment the benchmark itself declares failure.
- **Matching is not always conservative.** On RLDX-1, matching moves P from 27 to 19 false alarms and doubles the gain (0.054 → 0.113). A paired partial area under the lead–FPR curve, e.g. over FPR ∈ [0, 0.1], would be more robust.
- **The test is applied in two different forms.**
  - The main study fuses the monitor with the timer and calibrates at 5%. FIPER is compared standalone at its own 35% FPR.
  - The fused instrument also requires a scalar score with a nested threshold path. "Detector-agnostic" therefore applies only to the standalone form.

**8. Internal inconsistencies, checked against the source.**
- **Timer points in Fig. 2 do not match the tables.** The monitors' 5%-target points match Table I exactly (Strength 5), but the timers' do not:
  - XR-1 seen, P: no point reproduces Table I's (FPR 0.055, ℓ̄ 0.225). The neighbouring points are (0.050, 0.209) and (0.058, 0.233).
  - XR-1 unseen, E: plotted at (0.050, 0.129) against 0.122 in Table I.
  - RLDX-1 seen, P: plotted at (0.058, 0.254) against 0.068 / 0.269 in the Table II footnote.
- **The zero-input curves plateau.**
  - XR-1 seen stays at (0.0868, 0.2033) for the last eight targets.
  - RLDX-1 seen stays at (0.0250, 0.1252) *from the 5% target onward*.
  - This suggests the zero-input model is saturated on RLDX-1, which weakens it as the "learned elapsed time" control there.
- **Table III mixes calibration paths.** XR-1 rows use the adaptive path and the RLDX-1 row (the H3 test) uses a fixed path, without saying so. This makes the RLDX-1 single model (0.072, Table II, adaptive) look better than its ensemble (0.054).
- **TWA is attributed inconsistently.** Sec. II attributes TWA to Hide-and-Seek, while the Table IV caption says "as defined by FIPER."

### Questions to the authors

1. What are SAFE-MLP's, SAFE-LSTM's and Hide-and-Seek's lead gains over P and E at matched false alarms when each uses its original time-varying conformal band as the alarm rule?
2. Is SAFE-MLP's per-inference loss weighted per rollout? Why do its outputs exceed 0.9 on 85% of success inferences? Does reweighting change the "SAFE's alarms carry elapsed time" conclusion?
3. Your setup grants monitors H_k. Why is E rather than G the primary comparator on unseen tasks? What is Hide-and-Seek's matched gain over G, with a CI, on both policies? What happens if t/H_k is given to the monitors?
4. What fraction of failures do P and E "flag" only at T = H_k (ℓ = 0)? On how many tasks is c_k = 1? What is the timers' bACC if final-inference alarms count as misses?
5. Why do the timer points in Fig. 2 (P: 0.058/0.233; E: 0.050/0.129) differ from Table I (0.055/0.225; 0.050/0.122)?
6. Why do the zero-input curves plateau, at the 5% target already on RLDX-1? Is that model degenerate there?
7. For the fixed (Prop.-1-valid) path on XR-1: what are the same-target and matched gains, with CIs? Is "0.072 at 0.061 FPR" same-target or matched?
8. Were the focus on Hide-and-Seek and the three-seed ensembling fixed on validation data before the XR-1 test set was examined? Is there an archived, timestamped record of the H3 decision rule that could be shared anonymously?
9. Why is the truncation result non-monotone (0.062 / 0.110 / 0.056)? Do labels change under truncation, with successes completing after 0.8 H_k becoming failures?
10. What are the gains in seconds? What is the per-task distribution: how many tasks show a significant gain and how many a significant loss?
11. How do the within-task resampled null fusions handle rollouts of different lengths? Why does SAFE beat all 100 nulls while its bootstrap CI includes zero?
12. How were RLDX-1's 20 tasks chosen? Can both policies be evaluated on a common task set?
13. On FIPER's benchmark:
    - Which timer was used, and with what configuration?
    - Is lead measured to H_k or to the episode end?
    - What fraction of failures are timeouts?
    - What is FIPER's matched gain when it is calibrated to 5% or 10% FPR?
14. How were the "simulated resets" behind E1's 0.034 vs. 0.017 computed? In the pilot statement that "only 4% of failures succeeded if left running," running for how long?

### Required for the Extension Charter

1. **Original alarm rules.** Report SAFE (MLP and LSTM) and Hide-and-Seek under their published time-varying conformal alarm rules, alongside the constant-threshold variants, in the same lead-over-timer table. Implement ActProbe in full, including its normalized-timestep input, and report it even if it gives null results.
2. **Reproduction check.** Reproduce at least one published number for each of SAFE and Hide-and-Seek in its original setting, as was done for FIPER.
3. **CIs on every headline number** in the abstract and contributions, including the unseen-task gains (0.097, 0.126, 0.048, 0.136, 0.140). The bootstrap must resample tasks, failures *and* successes, and re-match the timer in each replicate.
4. **Fixed-path calibration as the primary analysis** for both policies, so that Prop. 1 applies. Report adaptive-path results only as secondary, or use a selection procedure with multiple-testing control (e.g. Learn-then-Test). Add the calibration-conditional FPR (Beta quantile) next to the marginal bound.
5. **G as a primary comparator on unseen tasks,** or monitors given t/H_k. Revise the abstract's unseen-task claim to the gain over the strongest admissible time-only comparator.
6. **Per-task reporting:**
   - per-task gain distribution with win/loss counts;
   - atomic vs. composite gains with CIs for both policies;
   - gains in seconds as well as fractions of H_k;
   - the fraction of timer detections that have zero lead.
7. **Generality:**
   - at least one setting where failures are not all timeouts, either a real robot or a benchmark with failure terminations;
   - at least two policies evaluated on a common task set, so that policy and task mix are not confounded.
8. **FIPER at low FPR.** Evaluate FIPER at matched FPRs of 5% and 10%, and show lead–FPR curves for FIPER and the timer.
9. **Stage-aware timer.** Include it as an additional time-only comparator, with privileged stage information, at least on composite tasks.
10. **A testable E1.** Pre-register E1 with a power analysis giving ≥80% power for the stated minimum effect, by adding scenes, restricting tasks or choosing a more sensitive outcome. Include the lead-optimized timer as a reset comparator.
11. **Specified E2 and E3.**
    - E2: name the policy (one with overlapping chunks), the world model or WAM, and the monitors.
    - E3: give an operational definition of the point of no return (continuations per state, success-probability threshold) and report lead to that point against the timer.
12. **Threshold-free counterpart.** Report a risk-set (time-dependent) AUC or the partial area under the lead–FPR curve, with paired CIs.
13. **Release.** Release code, per-inference features and scores, rollouts and the evaluation script, so that others can apply the test.

### Minor issues

- **Abstract.** "a model that sees only elapsed time separates failures as well as one that reads the policy": name the metric (ROC-AUC), the data split and the score. The ordering in "0.888 against 0.878" is ambiguous; it implies the zero-input model is *higher*.
- **SAFE naming.** "SAFE" means SAFE-MLP throughout, including in the abstract. Say "SAFE-MLP (summed score, constant threshold)" wherever a claim is variant-specific.
- **Table headers.** "Success Rate: 55.6% / 56.2%" sits beside balanced 380+380 and 400+400 test sets. State where the rate comes from.
- **RLDX-1 data description.** "validation (100 + 100 with 60 calibration successes, plus 1,600 further rollouts)" is hard to parse.
- **Eq. (2).** In "t ≥ δ for E," δ is in inferences, while for P it is a fraction of H_k. Use separate symbols.
- **Unclear referents.**
  - "Both scores beat all 100 …": which two scores?
  - "Hide-and-Seek's matched gain over it is 0.048": fused with E or with G?
  - The atomic/composite ranges: same-target or matched, single model or ensemble? My decomposition suggests ensemble, same-target.
- **Shuffle ablation.** It shows "–" on unseen tasks without explanation.
- **Matching details.** Specify tie-breaking when false-alarm counts cannot be matched exactly. State the bootstrap CI type (percentile, BCa, …).
- **Binomial bound.** The calibration-conditional FPR follows a Beta distribution, so a Beta-binomial reference is the right one for an "exact binomial bound" on test false alarms.
- **Fig. 1.** The extra warning (12 of 29 inferences, about 0.41 of H_k) is far above the mean gain of 0.056. Say the example is selected and illustrative. Also qualify the caption's "Every failure runs to its time limit" as specific to this benchmark.
- **Fig. 2.**
  - It plots single models, while the text's main results use ensembles.
  - The legend lists Timer G, but the seen-task panels have no G curve.
  - Targets go to 0.30, but the x-axis is clipped at 0.25.
- **Citations.** RND is cited as [5, 9] in Sec. IV-A but only [9] in Baselines.
- **Undefined pilot terms.** The "overdue-stage rule" and "failing stage" of the pilot are never defined.
- **Density.** The text is very dense. Many sentences pack several numbers from different settings: single vs. ensemble, same-target vs. matched, adaptive vs. fixed path. A small "which setting" tag per number, or one consolidated results table, would help a lot.
- **Prop. 1 assumptions.** With exactly 10 or 20 calibration successes per task, exchangeability with a new success holds only approximately. Note this, or use a per-task (Mondrian) variant.

### Score

4 (invite to rebuttal). This is an important, carefully run and honestly reported evaluation question with a pre-specified replication. The main concerns can be fixed in an Extension Charter: faithful alarm rules, the comparator on unseen tasks, scope beyond timeout-only failures, and the power of Stage 2.

### Confidence

4

## Reviewer 2

Expertise: statistics, conformal prediction and distribution-free calibration, experimental design, multiple comparisons, evaluation under false-alarm constraints.

### Summary

The paper argues that on success-terminated, time-limited benchmarks such as RoboCasa365, every failure is a timeout. Elapsed time is therefore a strong failure predictor, and the usual offline metrics (ROC-AUC, bACC) mix up failure prediction with episode length. The paper proposes crediting a runtime monitor only for its *warning lead* over a time-only timer at the same false-alarm budget. On seen tasks the timer is per-task (P, the 95th percentile of training success durations plus a shared margin δ). On unseen tasks it is elapsed-time only (E). The comparison is run at a 5% FPR target and at matched test false alarms. The instrument is OR-fusion of the monitor with the timer, calibrated along a nested one-parameter path, and Proposition 1 gives a split-conformal marginal FPR bound for it.

The paper re-evaluates seven monitors (four OOD scores, SAFE-MLP/LSTM, Hide-and-Seek) on XR-1 (38 tasks, 380+380 test rollouts) and RLDX-1 (20 tasks). It adds input ablations (zero input, shuffle, first step), noise and resampled null fusions, and a check of FIPER on FIPER's own benchmark.

Main findings:
- Timers catch every failure at about 5% FPR.
- Most monitors add a few hundredths of H_k or less.
- The Hide-and-Seek three-seed ensemble gains 0.056 at matched false alarms on XR-1 seen tasks (95% CI [−0.014, 0.120]) and 0.097 over E on unseen tasks.
- A pre-specified test on RLDX-1 (H3) gives 0.054 (97.5% CI [0.001, 0.129]) at the same target and 0.113 ([0.049, 0.141]) at matched false alarms.

Stage 2 proposes a closed-loop reset-and-retry study (H4), other monitor families (E2) and lead to a point of no return (E3).

### Strengths

1. **Important and well-posed problem.** The observation that a timer reaches bACC 0.97–0.99 at 5% FPR while learned detectors reach at most 0.82 (Table I) is striking and actionable. It is likely to change how VLA failure monitors are evaluated. Framing elapsed time as legitimate online evidence rather than a "shortcut" (Sec. II) is the right stance.
2. **Detector-agnostic, falsifiable criterion.** "Lead over a time-only comparator at matched false alarms" is simple, and any monitor that emits alarm times can be scored with it (shown on FIPER, Table IV). It maps onto the detection-delay vs false-alarm trade-off of quickest change detection and onto early time-series classification.
3. **Good negative controls.**
   - The zero-input, shuffle and first-step ablations are well chosen: elapsed time only; time plus task-typical trajectory; time plus initial scene.
   - The noise and within-task resampled null fusions go further than is usual in this literature.
   - The lead-optimized timer, the truncation analysis and the G comparator add useful stress tests.
4. **Honest reporting.** The paper:
   - states that both XR-1 matched CIs include zero;
   - discloses that the adaptive path inflates expected FPR (0.047 → about 0.055 over 200 re-splits);
   - notes that matching on the test set favors the timer;
   - acknowledges that E1 "estimates rather than tests H4".

   The table numbers are internally consistent where I could check them. From Table III, the matched timer's implied lead rises monotonically with its false-alarm count: 0.229 at 21 FA, 0.240 at 23 FA, 0.247 at 24 FA. This is consistent across the SAFE, Hide-and-Seek and ablation rows, and the implied 19-FA timer lead on RLDX-1 (0.210) lies between the plotted P points in Fig. 2.
5. **A pre-specified confirmatory test on a second policy (H3),** with fresh rollouts, a fixed path, and a conjunctive decision rule (CI at both operating points, null-fusion rank, binomial FA bound). This is rare in robot learning and the right model for Stage 2.
6. **Proposition 1 is correct in substance** (modulo the tie issue below) and is correctly positioned as an instance of nested conformal prediction rather than claimed as new theory.

### Weaknesses

**1. Uncertainty quantification is incomplete and anti-conservative, and most headline numbers have no interval.**
- *What is resampled.* Sec. VI-A says the CIs resample "tasks, then failures within each task" and are "conditional on the fitted thresholds and the matched timer". Successes are never resampled, so the false-alarm count, and with it the matched comparator, is treated as fixed. That count is the most volatile quantity in the design:
  - From Table III, the matched timer's lead rises about 0.006–0.007 per extra false alarm on XR-1 (0.229 → 0.240 → 0.247 for 21/23/24 FA).
  - On RLDX-1 it falls from 0.269 at P's 27 FA to 0.210 at 19 FA (about 0.0074 per FA).
  - At n = 380–400 successes and p ≈ 0.05, the FA count has binomial SD ≈ 4.3–4.4.
  - So success sampling alone moves the comparator's lead by roughly ±0.03, which is the same order as the effects (0.015–0.056) and the CI half-widths.
  - The RLDX-1 matched gain (0.113) is more than twice the same-target gain (0.054) largely because P landed at 27 FA on this test draw.
- *Other omitted sources.* Calibration-set variability and training-seed variability are also excluded. Table II reports a seed SD of 0.021 on Hide-and-Seek's XR-1 matched gain (mean 0.036), and a three-seed ensemble is one draw of the method, not the method.
- *Few clusters and an odd interval.* There are only 38 (XR-1) or 20 (RLDX-1) clusters with heavy-tailed per-task gains (Weakness 6), where percentile cluster bootstraps tend to under-cover. The H3 matched interval [0.049, 0.141] around 0.113 is strongly asymmetric (0.064 below, 0.028 above), while the same-target interval around 0.054 is skewed the other way. With a fixed 20 failures per task and a paired mean, I would expect the bootstrap distribution to be roughly centered; please check.
- *Numbers with no interval at all.* The abstract's 0.097 (unseen), "nothing on unseen ones" for SAFE, the gain over G (0.048), the truncation results (0.062, 0.110), the lead-optimized-timer comparison (0.063), and every H2 contrast.
- *Why it matters.* The H3 same-target lower bound is 0.001. Once success, calibration and seed uncertainty are added, the pre-specified criterion may not hold, and the claim that Hide-and-Seek "keeps trajectory-specific warning" rests on these intervals.

**2. The finite-sample FPR guarantee (Contribution 3) does not cover most reported results.**
- *Adaptive path.* Proposition 1 requires that "γ not depend on the calibration successes". The adaptive path (Sec. IV-D), used for all of Table II and the XR-1 part of Table III, selects (a, b) using λ̂, which depends on the calibration successes. The authors measured the resulting inflation (expected FPR about 0.055).
- *Unseen tasks.* Thresholds are calibrated on other tasks' successes, so a held-out task's successes are not exchangeable with the calibration set at the rollout level. Observed unseen-task FPRs reach 0.085–0.099 (RLDX-1 k-NN, RND; Table II).
- *Marginal, not conditional.* The guarantee averages over calibration draws. At n = 380, the deployed (conditional) FPR is roughly Beta(19, 362), with SD ≈ 0.011, so realized FPRs of 0.06–0.07 are routine and not evidence of violation. Deployment users need the training-conditional (PAC) version. For background, Vovk's training-conditional validity results are cited from memory.
- *Proof wording.* "Its rank among V_1,…,V_{n+1} is uniform" is false when there are ties, which are certain here: Λ is a finite grid and V_i = ∞ is an atom. The conclusion still holds via the standard quantile lemma (P(V_{n+1} ≤ V_(r)) ≥ r/(n+1) with ties), but the proof should say so.
- *Sampling design.* Calibration and test are stratified at exactly 10 successes per task, so "exchangeable with a new success" needs a precise sampling model. A quick simulation I ran suggests pooled conformal is conservative under this stratification, but the paper should state the argument.
- *What is not harmed.* The adaptive selection uses only calibration data, so it does not bias test-failure leads, and matched comparisons neutralize the FPR inflation. The harm is to the guarantee claim and to the same-target comparisons.
- *Fixes.* Any of these would address it: make the fixed path primary; split calibration successes between path selection and λ̂; or use Learn-then-Test (Angelopoulos et al.; from memory) over the (a, b, λ) grid. For unseen tasks, a task-level (cluster) exchangeability argument is needed.

**3. H1 and H2 have no decision rules, there is no multiplicity control, and absence-of-effect claims rest on point estimates.**
- *Undefined test.* H1 says "OR-fusing a policy monitor": which one? Table II alone has 56 cells (7 monitors × seen/unseen × same/matched × 2 policies), plus ensembles, nulls, truncations, alternative timers and FPR targets 0.02–0.10. Only H3 has a rule, and Hide-and-Seek was selected as the featured monitor after seeing XR-1 results.
- *H1 on XR-1.* By the paper's own H3-style criterion, H1 at matched false alarms fails on XR-1 seen tasks for both featured monitors (SAFE [−0.007, 0.041]; Hide-and-Seek [−0.014, 0.120]). The text should say "H1 not supported on XR-1 seen tasks at matched false alarms" rather than "Hide-and-Seek keeps trajectory-specific warning" (Contributions, Conclusion).
- *Equivalence claims need equivalence tests.* "separates failures as well as one that reads the policy" (Abstract; 0.888 vs 0.878 AUC, no CI), "nothing on unseen ones", "adds nothing" and "matches" are all equivalence claims. They need an equivalence test (e.g., TOST) with a pre-specified margin.
- *Correlated evidence.* "positive at every FPR target from 0.02 to 0.10" reports strongly dependent estimates on the same data; it is not independent corroboration.
- *Two different inferential targets.* "Both scores beat all 100 noise and within-task resampled fusions" is a randomization test conditional on the test sample. It answers a different question from the task-level bootstrap. SAFE beats every null yet its CI includes zero. The paper should state which population each inference targets.
- *H2.* H2 is a comparison between monitors, yet no paired CI is given for Hide-and-Seek minus each ablation or null. "Hide-and-Seek's advantage over SAFE (0.041) is uncertain" has no interval either.
- *Rankings.* The bold/underline rankings in Table II ignore the three-seed SDs. On XR-1 seen tasks, Hide-and-Seek's matched gain is 0.036 ± 0.021 against Mahalanobis's 0.030 ± 0.000. Notably, a label-free OOD score matches the featured method there and doubles SAFE's ensemble (0.015). The "most gains shrink" narrative underplays this.

**4. Construct validity: the test is specific to the fusion rule and the threshold, and it disables the monitors' own time handling.**
- *OR-fusion is not an information test.* A zero OR-fusion gain is not the same as "no information beyond elapsed time". OR-fusion reallocates a fixed false-alarm budget: calibration "loosens the timer margin δ from 0.07 (P) to 0.28", and Hide-and-Seek + P alarms *later* than P on 16 of 38 tasks (Sec. VI-B). A monitor with real but moderate information can therefore show zero or negative gain.
- *Original thresholds removed.* The paper replaces the original time-varying conformal bands of SAFE and Hide-and-Seek with a constant threshold on the running maximum (Sec. IV-A; Limitations). For SAFE-MLP, whose score "sums its per-inference outputs", a constant threshold on a cumulative sum is close to a timer by construction. The authors' own diagnostic (outputs > 0.9 on 85%/92% of inferences) and the overlap of SAFE's curve with E's in Fig. 2 show exactly this. "On unseen tasks SAFE's alarms carry elapsed time" (Conclusion) may therefore be a property of the thresholding imposed here, not of SAFE. A time-varying band is itself a form of time-aware calibration and should be the comparator for that method.
- *What to add.* A fusion-free, threshold-free analysis of "information beyond time", for example:
  - risk-set (landmark) discrimination: at each normalized time t, among task-k rollouts still running, the AUC of the score for eventual failure (time-dependent ROC / landmarking; Heagerty & Zheng, van Houwelingen; from memory);
  - or a discrete-time hazard model comparing (task, t) with (task, t, score), with a likelihood-ratio or conditional-randomization test.

  This answers the paper's title question directly. The OR-fusion lead then becomes the operational, decision-level summary.

**5. The choice of comparator on unseen tasks is inconsistent, and Fig. 2 contradicts a stated result.**
- *Inconsistent setup.* Sec. III defines a monitor as using "the policy features so far, t, the task and H_k", but Sec. IV-B and the Abstract justify E because monitors are "not told the new task's limit". If H_k is known at deployment (lead is undefined otherwise), G is an admissible time-only comparator.
- *Headline uses the weaker comparator.* The abstract's unseen headline (0.097) is measured against E. Against G the gain is 0.048, with no CI. On RLDX-1 unseen tasks E is very weak: interpolating the Fig. 2 coordinates at FPR 0.05 gives about 0.061 for E against 0.137 for G.
- *Fig. 2 coordinates.* The text says (Sec. VI-B) "Hide-and-Seek's lies far above E's and above G's", but on XR-1 unseen tasks:
  - G's points (0.0395, 0.202) and (0.0474, 0.219) dominate Hide-and-Seek's (0.0430, 0.186) and (0.0509, 0.214): lower FPR and higher lead;
  - at FPR 0.0316, G gives 0.150 against Hide-and-Seek's 0.148.
  - Near the 5% operating point Hide-and-Seek is at or below G; it is above G only for FPR ≳ 0.06 (and at FPR ≲ 0.025).
- *Same issue on seen tasks.* "only Hide-and-Seek's curve lies above the per-task timer P's on seen tasks" is not exact. On XR-1, SAFE (0.0465, 0.215) dominates P (0.0500, 0.209), and Mahalanobis (0.0763, 0.275) lies above P (0.0763, 0.265). "On or near P" would be accurate.

**6. Strong task heterogeneity makes the mean lead a fragile summary.**
- *How concentrated.* "Five tasks carry 78% of Hide-and-Seek's gain" (Sec. VI-B). With 10 failures per task and an overall gain of 0.071 (or 0.056 matched), those five tasks average about 0.3–0.4 of H_k each, while the other 33 average about 0.015. Sixteen tasks have negative gains. On RLDX-1 the composite tasks are negative (−0.036).
- *Consequences.* A task-resampling bootstrap with five dominant clusters is unstable. For a *new* task, the relevant quantity is a prediction interval, which would plainly include zero or negative values.
- *Post hoc moderator and unit of measure.* The atomic/composite split is post hoc. It is presumably confounded with H_k: one inference is 1/29 ≈ 0.034 of H_k on the shortest tasks against 0.004 at H_k = 272, so normalizing by H_k up-weights short tasks.
- *Needed.* A per-task forest plot, a random-effects estimate of between-task variance with a prediction interval, lead in seconds or inferences alongside fractions of H_k, and a pre-registered moderator analysis.

**7. The Stage 2 plan cannot test H4 as designed, and E2 and E3 are not yet specified as experiments.**
- *E1 power.* "about +0.011 (half-width 0.02)" implies SE ≈ 0.0102 and power ≈ 19% at two-sided α = 0.05. Reaching 80% power needs about 6,700 paired scenes (about 5,300 one-sided), against the planned 1,000. Alternatives: restrict to a pre-registered subset where gains concentrate, vary the budget (e.g., 1.1–1.5 H_k), or reframe H4 as estimation with a stated target precision. As written, H4 is effectively unfalsifiable.
- *E2.* No hypothesis, comparator, decision rule or sample size, and no named policy that "samples overlapping chunks".
- *E3.* The point of no return is estimated from finite continuations. The number of continuations per state, the success-probability threshold, and how estimation error propagates into lead (noisy change-point estimates bias lead) are all unspecified.
- *Missing replication.* There is no confirmatory re-test of H1 on XR-1, even though its matched CI includes zero. Because task-level variance dominates, the replication needs more tasks rather than more rollouts per task.

**8. Reproducibility and internal-consistency gaps.**
- *Fig. 2 vs Table I for timers.* For the learned detectors, the 8th plotted point reproduces Table I exactly (Hide-and-Seek 0.246, SAFE 0.208, Mahalanobis 0.217). The timers do not: Table I's P (FPR 0.055, lead 0.225, i.e. 21 FA) is not among P's plotted points (19 FA → 0.209; 22 FA → 0.233), and Table I's E-unseen (0.050, 0.122) differs from the plotted (0.050, 0.129).
- *Text vs Table II.* The text says the unseen XR-1 OOD scores add "at most 0.004 when matched", but Table II's values are all ≤ −0.001.
- *Truncation.* The matched gain is non-monotone in truncation: 0.056 (full), 0.110 (0.9), 0.062 (0.8). How are successes ending after the cut relabeled, and is P recalibrated?
- *Matching under discreteness.* FA count is a step function of δ. The Mahalanobis row (21 FA, the same as P) still shows a matched gain of 0.030 ≠ 0.034, which implies the most lenient margin with the same FA count is chosen. State this rule, and how unattainable counts are handled.
- *Null fusions.* How the 39 nulls split between noise and resampled; how donor trajectories are defined after a donor success ends; whether the nulls go through the same path selection. "Beats 38 of 39" corresponds to p ≤ 0.05 only under exchangeability with each null type.
- *Unspecified bound.* The H3 rule's "exact binomial bound" is not defined.

### Questions to the authors

1. In the H3 bootstrap, is the matched comparator recomputed in each resample? Why is the matched interval [0.049, 0.141] so asymmetric around 0.113? Please show the bootstrap distribution, and BCa or studentized intervals.
2. If successes are resampled and the timer is re-matched in each resample, and calibration sets and training seeds are also resampled, does the H3 same-target interval still exclude zero?
3. Was anything about the H3 analysis (Hide-and-Seek as the monitor, the ensemble, the fixed path, the null pool) chosen using RLDX-1 validation data or the "1,600 further rollouts"? Is there a timestamped record of the pre-specification?
4. Which XR-1 analyses were fixed before the XR-1 test set was first examined, and how many times was that test set analyzed during development?
5. How does each monitor perform under its *original* thresholding (SAFE's functional conformal band, Hide-and-Seek's time-varying band), both standalone and fused with P?
6. What do risk-set (landmark) AUCs, conditional on task and normalized time, show for Hide-and-Seek, SAFE, Mahalanobis and the ablations?
7. On unseen tasks, why is E rather than G the primary comparator, given that Sec. III lets monitors use H_k? What are the CI for the 0.048 gain over G, and the corresponding gain on RLDX-1? Is the 0.048 for Hide-and-Seek + G vs G, or Hide-and-Seek + E vs G?
8. Which five tasks carry 78% of the gain? Are they the shortest-H_k tasks? What is the per-task gain distribution, and does it correlate with H_k or with success rate?
9. "From 21% to 57%" of failures alarm before "the timer": P, or the fused monitor's own loosened timer? Is the δ = 0.28 for the single model or the ensemble?
10. In the fixed-path XR-1 result "(0.072 at 0.061 FPR)": is that same-target or matched, and single model or ensemble? What is its matched gain and CI?
11. How are ROC-AUCs computed (per-rollout maximum score?) and on which split? What is the CI for 0.888 vs 0.878?
12. In the shuffle ablation and resampled nulls, what features or scores are used after the donor rollout has ended (successes stop early)?
13. Why do Fig. 2's timer points at the 5% target differ from Table I?
14. FIPER (Table IV): what is FIPER's lead over the timer in the 5% FPR regime rather than at FIPER's 0.346? Is the CI clustered by task? Which "TWA" definition is used: FIPER's, or the Hide-and-Seek identity in Sec. II?
15. E1: what simulation produced "+0.011 (half-width 0.02)", and what does "only 4% of failures succeeded if left running" refer to (running past H_k to 1.25 H_k)?

### Required for the Extension Charter

1. **Primary calibration with a valid guarantee.** All primary results use fixed (validation-chosen) paths, or a provably valid adaptive scheme (split successes or Learn-then-Test). The adaptive path is reported only as a sensitivity analysis.
2. **Full-uncertainty intervals for every number in the abstract and conclusion.** Hierarchical bootstrap over tasks, then failures *and* successes within task, re-matching the comparator in each resample. The intervals must also include calibration-set resampling, and training-seed variation (several independent ensembles, or seeds as a resampling level). Report BCa or studentized intervals given 20–38 clusters.
3. **Pre-registered decision rules for H1 and H2.** Fix the monitor(s), settings and operating points; control multiplicity across monitors × seen/unseen (e.g., Holm); register before running Stage 2. Report whether H1 holds on XR-1 seen tasks at matched FA under that rule.
4. **Equivalence tests for every "adds nothing / matches / as well as" claim.** Pre-specify a margin (e.g., ±0.02 H_k for lead, ±0.02 for AUC) and report TOST or the CI relative to the margin.
5. **A confirmatory XR-1 replication of H1** on fresh rollouts, with more tasks (from RoboCasa365 beyond the 38). Include a power analysis based on the estimated between-task variance component.
6. **Evaluation with each monitor's original thresholding** (SAFE's functional conformal band; Hide-and-Seek's band), standalone and OR-fused, alongside the constant-threshold variant.
7. **A fusion-free test of information beyond time**: landmark/risk-set AUC by normalized time, conditional on task, or a hazard-model likelihood-ratio / conditional-randomization test, for each monitor and each ablation.
8. **Comparator policy on unseen tasks.** Either report G as the primary unseen comparator (with CIs), or justify E and make Sec. III consistent with that choice.
9. **Heterogeneity reporting.** Per-task forest plots of the gain; a random-effects estimate of between-task variance with a prediction interval for a new task; atomic vs composite as a pre-registered moderator; lead in seconds or inferences as well as fractions of H_k.
10. **Paired contrasts for H2.** CIs for Hide-and-Seek minus each ablation and null, and for Hide-and-Seek minus SAFE, at matched false alarms. Null-fusion p-values reported separately by null type.
11. **E1 (H4) adequately powered or explicitly re-scoped.** Either about 5,000–7,000 paired scenes (or a pre-registered restriction or budget design achieving ≥80% power for the stated effect), or a precision-targeted estimation goal. Pre-specify the primary endpoint, the test and the false-alarm timing analysis.
12. **E2 specified.** Named monitors and policy, the comparator (P/E/G), sample sizes and decision rule.
13. **E3 specified.** Continuations per state, the success-probability threshold defining the point of no return, the uncertainty of the estimate and how it propagates into lead.
14. **Proposition 1 corrected.** Handle ties in the proof; state the sampling model (stratified per task) under which it holds; add a training-conditional (PAC) version; report per-task realized FPRs.
15. **Reconciliations and protocol details.** Fig. 2 vs Table I timer points; the text vs Table II on unseen OOD matched gains; the truncation protocol and its non-monotonicity; the matching rule under discreteness; the composition and construction of the null pool; the definition of the "exact binomial bound".
16. **FIPER at 5% FPR.** A lead–FPR curve on FIPER's benchmark covering the 5% regime, with task-clustered CIs.

### Minor issues

- Abstract and conclusion: give the CI level (97.5%) and both H3 intervals; "CI above zero" hides a same-target lower bound of 0.001.
- Sec. III vs IV-B: the monitor's information set (H_k known or not) is contradictory (Weakness 5).
- δ is overloaded: a fraction of H_k for P, a number of inferences for E ("t ≥ δ for E", Sec. IV-C). Use separate symbols.
- Proposition 1: write "the r-th order statistic (ties allowed)" and require that γ also not depend on the new success. Also give "least silent point" a plain definition.
- Sec. IV-D: give an SE for "about 0.055" over 200 re-splits.
- Table I: add the realized test FPR for every learned detector. Fig. 2 shows Hide-and-Seek at 0.061 and Mahalanobis at 0.066 on XR-1 unseen tasks, and G at 0.024, so the "same target" rows are not FPR-comparable. G's lead of 0.123 looks weak only because G landed at 0.024; its curve gives about 0.22 at 0.05.
- Table II: is the FPR column a mean over seeds? Why is Shuffle "–" on unseen tasks? With n = 3, show the range or all three values rather than an SD, and do not rank with bold/underline when SDs overlap.
- Table III is captioned "Three-seed ensembles" but contains "Mahalanobis (one model)". Move the CIs from the text into the table.
- Fig. 2: averaging (FPR, lead) pairs across seeds should be stated as such. SAFE-LSTM, the second-best monitor on RLDX-1, is not plotted. The three plotted RLDX-1 curves of the zero-input model stop at FPR 0.025 on seen tasks (and it plateaus at 0.087 on XR-1 seen): explain.
- Fig. 1: state how the example rollout was selected, and label the score axis.
- Sec. I: the pilot (31% vs 9%) has no CI, no count of continuations per state, and "overdue-stage rule" is undefined.
- Sec. VI-A: the role of RLDX-1's "plus 1,600 further rollouts" is unclear.
- Sec. VI-B: "(0.045 to 0.160)" and "(0.008 to 0.039)": say whether these are same-target or matched, and single or ensemble.
- Sec. VI-C is titled "Transfer" but contains the FIPER study.
- "97.5% CI": a conjunction (intersection–union) test does not need a Bonferroni split. Fine to keep, but state the rationale.
- Related work: consider citing quickest change detection (Page/Lorden: detection delay at a controlled false-alarm rate), time-dependent ROC and landmarking, Learn-then-Test, and Mondrian/class-conditional conformal (all from memory). I could not verify the many 2026 preprints cited (RESCUE, CheckVLA, Hide-and-Seek, ActProbe, etc.) and have not relied on them.
- Using a 128-dimensional PCA input for Hide-and-Seek departs from the original method. Say so in the Limitations alongside the threshold change.

### Score

4 (invite to rebuttal). The problem is important and the test of lead over a timer at matched false alarms is falsifiable, with unusually careful controls and a pre-specified second-policy test. The weaknesses are fixable in the Charter:
- uncertainty propagation and equivalence claims;
- primary results calibrated off the guarantee's assumptions;
- a construct that depends on the fusion rule and threshold, and removes the monitors' original time-varying bands;
- an E1 design with about 19% power.

### Confidence

4

## Reviewer 3

Expertise: robot learning in practice, VLA policies, simulation benchmarks (RoboCasa, LIBERO), deployment, recovery and retry.

### Summary

The submission argues that on success-terminated, time-limited benchmarks (RoboCasa365, LIBERO), every failure is by construction a timeout. Standard failure-monitor metrics are therefore confounded with episode duration. For example, a Hide-and-Seek LSTM trained on zero inputs reaches ROC-AUC 0.888, against 0.878 for the same LSTM trained on policy features.

The authors propose a detector-agnostic test. A monitor is credited only for its *warning lead*: the fraction of the time limit H_k by which its first alarm precedes the end of a failed rollout, measured beyond the lead of a time-only timer. The comparison is made at the same 5% FPR target and at matched test false alarms. Three timers serve as comparators:
- **Per-task timer P**, for seen tasks: alarms at min(1, ρ_k + δ)·H_k, where ρ_k is the 95th percentile of training success durations.
- **Elapsed-time timer E**, for unseen tasks: alarms after the same number of inferences on every task and is not told H_k.
- **Global timer G**: alarms at one fraction of each task's H_k, so it is told H_k.

The test's instrument is an OR-fusion of the monitor's thresholded running-maximum score with the timer. It is calibrated along a nested path with a split-conformal FPR bound (Proposition 1).

Seven monitors are evaluated on XR-1 (38 tasks, 380 + 380 test rollouts): four OOD scores, SAFE-MLP, SAFE-LSTM and Hide-and-Seek. Hide-and-Seek also gets input ablations (zero input, within-task shuffle, first step), and null fusions are run. A pre-registered second-policy test (H3) is run on RLDX-1 (20 tasks), and FIPER is run in its own code on its own benchmark.

Main findings:
- Timers flag every failure at about 5% FPR (bACC 0.97–0.99, against at most 0.82 for monitors).
- At matched false alarms, single-model fusions gain 0.006–0.036 of H_k.
- The SAFE-MLP ensemble gains +0.015 on seen tasks (CI [−0.007, 0.041]) and nothing on unseen tasks.
- The Hide-and-Seek ensemble gains +0.056 on seen tasks (CI [−0.014, 0.120]). On unseen tasks it gains +0.097 over E and +0.048 over G.
- On RLDX-1, Hide-and-Seek gains +0.054 at the same target (97.5% CI [0.001, 0.129]) and +0.113 at matched false alarms ([0.049, 0.141]).
- FIPER gains +0.146 over a timer at FIPER's own 35% FPR.

Stage 2 proposes:
- **E1**: closed-loop reset and retry, to test H4.
- **E2**: the test applied to action-based and world-model monitors.
- **E3**: lead measured to a point of no return.

### Strengths

1. **The question is the one a practitioner asks.** Every deployed system already has a watchdog timeout. Before integrating a white-box monitor, one needs to know what it adds beyond a well-tuned timeout at the same nuisance-alarm rate. The paper makes this precise and shows the confound concretely:
   - Zero-input ROC-AUC matches feature-based ROC-AUC.
   - Timer bACC is 0.97–0.99.
   - Length alone gives ROC-AUC 0.92–1.00 on four of FIPER's five tasks, two of which use real-robot data. So the issue is not specific to RoboCasa.
2. **The comparator is deliberately strong and the evaluation is conservative.**
   - The matched timer is tuned on the test set itself ("which favors the timer").
   - The authors add a lead-optimized timer, an FPR sweep from 0.02 to 0.10, truncation at 0.8 and 0.9 of H_k, and 100 noise and within-task resampled null fusions.
   - On seen tasks, the shuffle and first-step ablations are well-designed controls. They separate task-typical trajectory and initial scene from rollout-specific evidence.
3. **Statistical hygiene is unusually good for this subfield.**
   - Training, validation, calibration and test sets are disjoint, with new seeds.
   - H3 was fixed before its rollouts were collected, with an explicit decision rule (97.5% CIs, a rank against null fusions, a binomial FPR check).
   - FPR inflation from the adaptive path is quantified over 200 re-splits and disclosed.
   - CIs that include zero are reported in the abstract rather than hidden.
4. **The test is detector-agnostic and not rigged against monitors.** Run in FIPER's own code, it credits FIPER (0.146 [0.104, 0.188]). This shows the protocol can return positive results.
5. **Definitions are clear.** The inference clock, lead (one minus FIPER's normalized detection time) and per-rollout FPR are well defined. Proposition 1 is correct and simple. The lead-vs-FPR curves in Fig. 2 are the right visualization, and their source coordinates allowed me to check numbers.
6. **The Stage 2 plan asks the right downstream question:** does earlier warning raise success? The authors pre-compute the expected effect and openly state that E1 estimates rather than tests H4.

### Weaknesses

1. **The monitors carrying the main conclusions may not be faithful to their originals (most important).**
   - **Thresholding change.** Sec. IV-A (p. 2) states: "Unlike the original methods, which threshold with time-varying conformal bands [7, 21], we threshold every score at a constant level on its running maximum."
   - **SAFE-MLP behaves as a timer.** SAFE-MLP's score "sums its per-inference outputs", and Sec. VI-B (p. 4) reports outputs "above 0.9 on 85% of success and 92% of failure inferences". A cumulative sum of near-constant outputs under a constant threshold is structurally an elapsed-time timer. Fig. 2 confirms this: on RLDX-1 unseen tasks, SAFE is at (0.1025, 0.0951) and E at (0.1025, 0.0946); on XR-1 unseen tasks, SAFE is at (0.0465, 0.128) and E at (0.050, 0.129).
   - **Consequence.** A time-indexed band built from successful score trajectories, as the paper says SAFE uses, would remove exactly this linear-in-t component. The headline SAFE claims may therefore describe the thresholding choice (and possibly a saturated MLP), not SAFE. These claims are "adds 0.015 … and nothing on unseen ones" and, in the Conclusion, "on unseen tasks SAFE's alarms carry elapsed time".
   - **Hide-and-Seek is also re-implemented**, on a 128-dimensional PCA of the hidden state. FIPER, by contrast, was run unchanged in its own code. The two monitors that carry the paper's conclusions need the same standard.
   - **"SAFE" means SAFE-MLP.** In the abstract and conclusion, "SAFE" is SAFE-MLP. SAFE-LSTM, from the same paper, gains 0.026 (XR-1) and 0.075 (RLDX-1) over E at matched false alarms on unseen tasks (Table II). The general statement about SAFE is therefore selective.
   - **ActProbe is dropped.** Sec. II says ActProbe "beats internal-feature baselines on RoboCasa", yet it is reduced to its magnitude feature and then omitted.

   This matters because the paper's value is as an evaluation protocol. If the judged monitors are not faithful, the message that "most gains shrink" can be contested.

2. **The unseen-task comparator is weak, the abstract number uses it, and the controls there are uninformative.**
   - **E is a weak comparator.** E is not told H_k, although H_k spans 29–272 inferences (about 9×). Yet Sec. III defines a monitor as using "the policy features so far, t, the task and H_k", lead is itself normalized by H_k, and a deployer always sets the time budget, since it is the system's own timeout. G, which is told H_k, is the realistic comparator.
   - **The gain halves against G.** Against G the matched gain falls from 0.097 to 0.048 (Sec. VI-C). The abstract reports only 0.097, and no CI is given for either number.
   - **Fig. 2 contradicts the text near the operating point.** Sec. VI-B says Hide-and-Seek's curve "lies far above E's and above G's". On XR-1 unseen tasks, Hide-and-Seek is at (0.0430, 0.186) and (0.0509, 0.214), while G is at (0.0395, 0.202), (0.0474, 0.219) and (0.0632, 0.236). Hide-and-Seek is below G from roughly 3% to 5.5% FPR, which includes the target.
   - **The zero-input control is a null by construction.** On unseen tasks normalization is pooled, so the zero-input LSTM outputs the same function of t on every rollout. It is therefore an elapsed-time timer, and "adds nothing to E" is expected rather than evidence that Hide-and-Seek's gain is trajectory-specific.
   - **The informative control is missing.** The shuffle control is not run on unseen tasks (Table II, "–").
   - **FPR is uncontrolled on unseen tasks.** Unseen-task FPRs reach 0.085–0.099 (RLDX-1, k-NN and RND), and no guarantee applies.

3. **Effects are small, concentrated and fragile, and the units hide their practical size.**
   - **Size and concentration.**
     - XR-1 matched gains are 0.006–0.036 for single models, and 0.015 and 0.056 for the ensembles, with CIs that include zero.
     - "Five tasks carry 78% of Hide-and-Seek's gain."
     - The fused monitor "alarms later than P on 16 tasks", because the timer margin δ loosens from 0.07 to 0.28.
     - On RLDX-1 composite tasks the gain is −0.036.
   - **Translated into false alarms** (my arithmetic from Fig. 2's P curve: 7 FA → 0.158, 19 FA → 0.209, 22 FA → 0.233, 25 FA → 0.249):
     - Near the operating point, the timer gains roughly 0.004–0.008 of H_k per extra false alarm out of 380 successes.
     - SAFE's 0.015 is therefore worth about 2–4 false alarms, and Hide-and-Seek's 0.056 about 7–13.
     - The whole comparison rests on about a dozen events.
   - **Fragility.**
     - The H3 same-target lower bound is 0.001.
     - Truncation results are non-monotone: 0.062 at 0.8·H_k, 0.110 at 0.9 and 0.056 at the full limit.
     - The CIs are "conditional on the fitted thresholds and the matched timer". They exclude training-seed variance, even though Table II shows a seed standard deviation of 0.021 on Hide-and-Seek's matched gain.
   - **Units.** Lead as a fraction of H_k overweights short atomic tasks (0.1·H_k is about 2.3 s at H_k = 29) relative to long composite tasks (about 22 s at H_k = 272). Practitioners need seconds.
   - **Where it matters most.** The long-horizon composite tasks save the most time per useful alarm, and that is where monitors help least or hurt.
   - **Pre-specification.** Apart from H3, it is unclear which XR-1 test analyses were planned. For example, ensembling is motivated by a test-set observation ("from 21% to 57%").

4. **Stage 2 E1 cannot decide H4, and the planned intervention is not deployable. E2 and E3 are underspecified.**
   - **E1 power.** Sec. VII says: "Simulations put the paired difference at about +0.011 (half-width 0.02), so E1 estimates rather than tests H4." The 1,000-scene study can only detect effects about twice that size.
   - **E1 intervention.** "The scene is restored to its initial state" is a simulator privilege. On a robot, a reset is a human action with a cost, or the robot must act from its current state.
   - **The authors' own pilot points elsewhere.** Continuations succeed 31% of the time from the start of the failing stage, but only 9% once the overdue-stage rule fires. This suggests the value of early warning lies in acting from the current state before recoverability decays, which E1 does not test.
   - **E1 endpoint.** Binary success within 1.25·H_k is insensitive. Throughput or time-to-success would be more sensitive.
   - **E2 is underspecified.** It does not say which policy "samples overlapping chunks", which tasks, how many rollouts, or whether CheckVLA or WAM code is available. Switching policy for STAC also confounds monitor family with policy.
   - **E3 has no protocol.** It gives no number of failures, time grid, continuations per state, success-probability threshold defining "cannot be completed unaided", or compute budget. Yet E3 is the experiment most likely to change how practitioners read "lead".

5. **The premise assumes an oracle success check and timeout-only failures, and per-task FPR is uncontrolled.**
   - **Oracle success check.** The Limitations mention that "monitors assume a known task, a time limit and a success check", but the consequence is larger than stated. The timer's low FPR exists because a perfect simulator success check ends successes at once. On a robot, success detection is itself a noisy, delayed detector. A late or missed success detection lengthens successful episodes and directly inflates the timer's FPR, while feature-based monitors may be less affected.
   - **Failures a timer cannot see.** Early-ending failures (drops, collisions) and false "done" failures are invisible to a timer.
   - **Title.** "Time Is the Baseline to Beat" generalizes beyond the evidence.
   - **Per-task FPR.**
     - Proposition 1 is "marginal over tasks … not per task". Practitioners operate per task, yet no per-task FPR distribution is reported.
     - With 10 calibration successes per task (XR-1), per-task split-conformal calibration at α = 0.05 is impossible, since r = ⌈(n+1)(1−α)⌉ ≤ n requires n ≥ 19. This should be stated as a design limitation.

6. **The cross-policy test (H3) is confounded by task mix.**
   - RLDX-1 uses 20 tasks, 14 of them atomic (70%). XR-1 uses 38 tasks, 10 of them atomic (26%). On both policies the gain "comes from atomic tasks".
   - The larger RLDX-1 matched gain (0.113 against 0.056), and H3's CI above zero, may therefore reflect task composition rather than the policy.
   - On RLDX-1, P alone exceeds the target (FPR 0.068, 27 FA), while the fused monitor raises fewer false alarms (19). The matched comparator is therefore a throttled timer, which is why the matched gain (0.113) is twice the same-target gain (0.054). This is legitimate but should be explained.

7. **The finite-sample guarantee does not cover the headline numbers.** Every XR-1 result in Tables II and III uses the adaptive path, which "raised the expected test FPR from 0.047 (P) to about 0.055". The fixed path "restores the bound", yet its reported realization is 0.061 FPR. Contribution 3 advertises the bound. Either:
   - use fixed paths, or a multiple-testing calibration over the path family such as Learn-then-Test (Angelopoulos et al.; from memory), for all headline numbers; or
   - state that Proposition 1 covers only H3.

8. **Comparators and fusions a practitioner would try are missing.**
   - **A stage-level timer for composite tasks.** The intro's pilot uses an undefined "overdue-stage rule", which implies subtask progress signals exist. If so, this is the natural stronger time-only comparator on the 28 composite tasks, exactly where monitors do not help.
   - **Time-conditional fusion.** Candidates are a discrete-time hazard model on (score, t/H_k, ρ_k), or the original time-varying bands. The OR rule with a shared δ, by construction, spends false-alarm budget in a way that makes the fused monitor worse than P on 16 of 38 tasks.
   - **Progress monitors.** From memory, the Sentinel work of Agia et al. pairs STAC with a VLM progress check. Such monitors compete most directly with a timer.
   - **STAC on XR-1.** STAC could likely run on XR-1 and RLDX-1 by issuing extra monitoring-only inferences mid-chunk, avoiding a policy switch.

9. **Numbers and definitions are internally inconsistent in places.**
   - **Timer points missing from Fig. 2.** The monitors' Table I operating points are vertices of Fig. 2:
     - Hide-and-Seek (0.0482, 0.2461), Table I 0.246
     - SAFE (0.0430, 0.2077), Table I 0.208
     - Mahalanobis (0.0526, 0.2170), Table I 0.217
     - Hide-and-Seek unseen (0.0614, 0.2511), Table I 0.251

     The timers' table points are not vertices of their Fig. 2 curves:
     - XR-1 P (FPR 0.055 = 21/380, ℓ̄ 0.225): the curve jumps from (0.0500, 0.2086) to (0.0579, 0.2331).
     - XR-1 unseen E: Tables I and II give ℓ̄ 0.122 at FPR 0.050, but Fig. 2 has (0.0500, 0.1293).
     - RLDX-1 P (0.068, 0.269): not a vertex either.

     The timers in Fig. 2 seem to be calibrated differently from those in the tables.
   - **How E "flags every failure".** E alarms at one inference count on every task (bACC 0.974 = 1 − 0.053/2). If that count exceeds a short task's H_k, it is unclear how E flags that task's failures, unless alarms at or after the limit count as detections. If they do, part of the bACC gap in Table I (0.97–0.99 against at most 0.82) reflects this convention.
   - **Contradictory definitions.**
     - Sec. III lets monitors use H_k, but Secs. IV-B and VI-C say monitors are not told the limit on unseen tasks.
     - TWA is attributed to Hide-and-Seek in Sec. II but is "as defined by FIPER" in Table IV.

10. **Positioning against concurrent work should be sharper.** By the paper's own account, FIPER notes the length cue. RESCUE, it says, notes that all LIBERO failures are timeouts, that a chunk-counting score separates them perfectly, and that a fixed-step stopping rule beats a progress monitor. I cannot verify RESCUE from memory. What remains new here is the matched-FA lead test across monitors and policies, the shuffle and first-step controls, and pre-registration. That is a solid evaluation-methodology contribution, but the paper should state the difference explicitly rather than in one sentence.

### Questions to the authors

1. How exactly is SAFE-MLP's score formed: a sum or a mean, and with which training loss? Why are outputs above 0.9 on 85% of success inferences? Does your implementation reproduce any published SAFE number? From memory, SAFE was evaluated on LIBERO with OpenVLA and π0-family policies, but I am not certain of its exact aggregation.
2. How does E flag every failure on tasks whose H_k is shorter than E's threshold? Are alarms at the final inference, or at the limit, counted as detections for timers? Are monitors treated the same way in bACC? Please report, for each method, the fraction of failures with ℓ > 0.
3. Why are the timer operating points of Tables I and II (P: 0.055 / 0.225; E unseen: 0.050 / 0.122; RLDX-1 P: 0.068 / 0.269) not points on the Fig. 2 timer curves, while the monitors' points are?
4. Is the 0.048 gain over G for Hide-and-Seek + E against G, or for Hide-and-Seek + G against G? What are its CI and FPR?
5. In a realistic deployment on a new task, why would H_k be unknown? Did you try giving t/H_k to the monitors on unseen tasks?
6. Why is the shuffle ablation not run on unseen tasks? Features could be swapped among the held-out task's own test rollouts at test time.
7. In Fig. 2 the zero-input curve becomes flat: at 0.2033 from FPR 0.087 on XR-1 seen tasks, and at 0.1252 from FPR 0.025 on RLDX-1. Is the zero-input LSTM saturating? If it cannot even express P, is it a fair "learned elapsed time" control?
8. Ensembling raises the share of failures on which the score fires before "the timer" from 21% to 57%. Which timer is meant: P, or the fused monitor's own loosened one? What is the mechanism? Was the decision to use ensembles made before looking at the XR-1 test set?
9. Which XR-1 test-set analyses were planned before collection, and which are exploratory?
10. The Hide-and-Seek matched gain under truncation is 0.062 at 0.8·H_k, 0.110 at 0.9 and 0.056 at 1.0. Is lead renormalized by the truncated limit? What explains the non-monotonicity?
11. What is the per-task FPR distribution of P and of the fused monitors (median, maximum, number of tasks above 0.10)?
12. What is the "overdue-stage rule" in the intro? Could a stage-level timer serve as a comparator on composite tasks?
13. What are the median and interquartile extra warning in seconds, separately for atomic and composite tasks?
14. For E1:
    - How was the +0.011 obtained?
    - What minimum detectable effect does the 1,000-scene design have?
    - Why a full-state reset rather than an intervention from the current state, or a human-reset cost model?
15. On G: in the intro, a 0.9·H_k timer gives FPR 0.047 on the validation set, while on the test set G (lead 0.123, so c ≤ about 0.88) gives FPR 0.024. Do the validation and test seeds differ in layouts, styles or objects? Is there a shift in success durations?
16. Running FIPER at FPR 0.35 is operationally irrelevant. What is FIPER's matched gain at a 5% target? In Table IV, the timer's bACC 0.810 at FPR 0.087 implies recall of about 0.71. Which FIPER failures are not timeouts?
17. What does "Success Rate: 55.6%" (and 56.2%) refer to, given that the test sets are outcome-balanced? What are the 1,600 further RLDX-1 validation rollouts used for?

### Required for the Extension Charter

1. **Baseline fidelity.** Run SAFE-MLP, SAFE-LSTM and Hide-and-Seek with their original time-varying conformal bands (and, for Hide-and-Seek, its original inputs), alongside the constant-threshold versions. Reproduce at least one published SAFE result to validate the implementation. Report SAFE-MLP and SAFE-LSTM separately in the abstract and conclusion. Include ActProbe with its full feature set on seen tasks.
2. **Unseen tasks.** Report G (told H_k) as a primary comparator, with matched gains and bootstrap CIs for every monitor. Add an unseen-task shuffle control. State in the text that the zero-input null is guaranteed by construction under pooled normalization.
3. **Calibration.** Use fixed paths, or a valid multiple-testing calibration, for all headline numbers. Report realized test FPRs and the per-task FPR distribution: median, maximum, and the number of tasks above 2α.
4. **Uncertainty.** Give CIs for the headline gains that also resample calibration sets, training seeds and the matched timer. Report each gain's "false-alarm equivalent": how many additional timer false alarms would buy the same lead.
5. **Cross-policy.** Compare XR-1 and RLDX-1 on their common task subset. Report atomic and composite gains with CIs for both policies, and per-task counts of where fusion is later than P.
6. **Units.** Report lead in seconds (median and IQR, atomic and composite) in addition to fractions of H_k.
7. **E1.**
   - Write a pre-specified analysis plan with the stated minimum detectable effect, the primary endpoint, and a decision rule, or an explicit estimation-only framing.
   - Add a more sensitive endpoint: throughput or time-to-success.
   - Stratify by atomic and composite tasks.
   - Include at least one intervention that does not require a simulator full-state reset, such as acting from the current state, or charge a human-reset cost model.
   - Report unnecessary resets.
8. **E2.** Name the policy, tasks and rollout counts. Where possible, apply STAC to XR-1 and RLDX-1 through monitoring-only intermediate inferences, so that monitor family is not confounded with policy. Include at least one progress-type monitor (VLM-based or learned progress).
9. **E3.** Give a full protocol: number of failures, time grid, continuations per saved state, the success-probability threshold defining the point of no return, CIs and compute. Report lead to that point for all timers and monitors, and how lead to the limit correlates with lead to the point of no return.
10. **Robustness of the premise.**
    - A post-hoc sensitivity analysis adding delay or noise to the success check, reporting the effect on timer and fused-monitor FPR.
    - One setting with non-timeout failures (for example FIPER's real-robot rollouts, or a benchmark with failure termination), with lead measured to the failure end.
11. **Stronger comparators.** Include a stage-level timer on composite tasks if subtask signals are assumed, and a time-conditional learned fusion compared against the OR rule.
12. **FIPER.** Report FIPER's matched gain at a 5% FPR target in addition to its native operating point.
13. **Consistency and release.** Resolve the mismatches between the Fig. 2 timer curves and the tables. Define E's alarm convention at the limit. Release code, alarm times and rollout metadata so the test can be adopted.

### Minor issues

- TWA is attributed to Hide-and-Seek in Sec. II but "as defined by FIPER" in the Table IV caption.
- Sec. III says monitors use "t, the task and H_k", which conflicts with "like the monitors, it is not told the new task's limit" (Sec. IV-B).
- δ is overloaded: a fraction of H_k for P, but an inference count for E ("t ≥ δ for E"). Similarly, c is used both for c_k and for G's fraction.
- "Overdue-stage rule" (Sec. I) is never defined.
- The ROC-AUC figures 0.888 and 0.878 (Sec. I) do not say which policy or split they come from.
- "From 21% to 57%" does not say before which timer.
- "Both scores beat all 100 noise …" does not make clear which two scores.
- "Unseen thresholds come from seen tasks" should read "from the other tasks".
- Sec. VI-B says "only Hide-and-Seek's curve lies above P's", but Mahalanobis at (0.0763, 0.2752) lies above P at (0.0763, 0.2645). "Approximately" would be more accurate.
- The Fig. 2 caption says targets run up to 0.30, but the x-axis is clipped at 0.25. Marking the 5%-target point on each curve would help.
- Fig. 1 shows only P's timer. It should also show the fused monitor's own, loosened timer: that is where the fusion pays its cost (16 tasks later than P). A second panel where fusion is later than P would make the figure honest about the trade-off.
- The Table II caption says "adaptive path" for both policies. State explicitly that the RLDX-1 rows there are post hoc, and that only Table III (bottom) is the pre-registered H3 test.
- Explain why the RLDX-1 P timer realizes FPR 0.068 against a 0.05 target.
- "A path fixed on the validation set restores the bound … (0.072 at 0.061 FPR)": say whether this is same-target or matched, and that the bound holds in expectation.
- In Sec. VI-A, the H3 decision rule is one long run-on sentence; enumerate its criteria.
- H1 does not say which monitor(s) it must hold for.
- Task selection by published success between 5 and 45 of 50 excludes the very-low-success tasks, where early abort saves most, and the high-success tasks, where FPR matters most. State this as a scope limitation.
- How the 38 tasks are split into 4 folds (stratified by atomic and composite?) is not stated.
- The shuffle ablation does not say what happens when the donor rollout ended before inference t, or whether donors come from the training or test pool.
- The abstract uses "adds 0.015 of the time limit" without saying "seen tasks, matched false alarms, ensemble" at first use. It should also say the RLDX-1 CI is a 97.5% CI on seen tasks.
- I could not verify XR-1, RLDX-1, Hide-and-Seek, RESCUE, CheckVLA or ActProbe from memory; my comments on them rely on the paper's descriptions.

### Score

4 (invite to rebuttal). The problem matters to practitioners, the evaluation is careful, conservative and partly pre-registered, and its negative results are reported honestly. The main risks are baseline fidelity (constant thresholds), the weak comparator on unseen tasks, small and concentrated effects, and an underpowered, sim-privileged E1. An Extension Charter can address all of them.

### Confidence

4
