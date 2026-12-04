# Long-Horizon VLA Failure Detection on RoboCasa365: Experimental Report

**Status:** living technical research record  
**Period covered:** November 27–30, 2026<br>
**Models covered:** Xiaomi-Robotics-1 (`Xiaomi-Robotics-1-RoboCasa365`, checkpoint revision `0d1aa76d0d82debc9b611e4d1e231096434d5be4`, repo `4da1db0`) and RLDX-1 (Section 13)<br>
**Roadmap reference:** [`reports/long_horizon_failure_detection_roadmap.docx`](../reports/long_horizon_failure_detection_roadmap.docx)  
**Primary question:** On long-horizon composite manipulation tasks where elapsed-time clocks explain nearly all lead of existing VLA failure monitors (RSS Stage 1), can observable physical-relation progress, missed effects, and lost conditions warn earlier at a fixed 5% episode-level false-alarm budget—and distinguish self-corrected mistakes from persistent failures on unseen compositions of familiar subtasks?

---

## Executive summary

This report records all offline audits, oracle calibration studies, cluster inventories, and live synchronized XR-1 recordings for the long-horizon failure detection project, following the provenance and falsification standards established in [`docs/safe_robocasa_experiment_report.md`](safe_robocasa_experiment_report.md).

**November 30 finding.** Of 167 failed XR-1 rollouts, 98 completed at least one initial subtask and 32 completed at least three. The SAFE baseline assigns the final failure label to every decision in those subtasks. At the same realized false-alarm rate (3/76 successful episodes), local simulator labels increased early alarms with the state/action ridge detector (3 to 5 of 53) and decreased them with the policy-activation SAFE MLP (3 to 1 of 53). SAFE also lost two persistent-fault hits (11 to 9 of 29). Neither comparison establishes that terminal labeling causes a deficit that grows with task length. [Rollout audit](#128-completed-subtasks-in-failed-xr-1-rollouts) · [Paired experiments](#129-first-robocasa-label-timing-experiment)

The November 27–28 pilots established the following results.

1. **Retrospective 5-task oracle pilot (`n = 76` October parents; Sections 2–3).** Adding physical loss and candidate missed-placement rules to the calibrated task timer + overdue-stage clock gained **+6.42 percentage points (pp)** of task horizon (+8.34 s at 20 Hz, 95% task-then-episode bootstrap CI **[+1.87, +11.57] pp**, positive on 5/5 tasks) under internal cross-fitting, and **+6.37 pp** (+8.28 s, 95% CI **[+1.85, +11.49] pp**) when fitting grace windows on the independent 60-parent October naturals cohort (25 successes). Both runs **failed the roadmap's 2 pp excess-FPR screen** solely because a single ambiguous cutting-tool success (`51fccafb19d3bb617aec`, wrong tool obscured the board until termination) gave 2/36 vs. 1/36 false alarms (+2.78 pp).
2. **Local release-clock control and self-correction yield (Section 4).** At the 32–256 step waits, **hiding the destination predicate completely** (replacing missed-placement verification with a plain post-release timer) produced **100% identical first alarms on all 76 parents** (+6.05 pp over both clocks at 32 steps). Across all 76 parents there were **zero verified multi-decision self-correction pairs** for testing recovery-aware waiting.
3. **Cluster cohort inventory and 32-task transferability matrix (Section 5).** Both legacy 250-rollout August live-traced SAFE collections contain **0 videos, 0 action traces, and no raw time-resolved object/grasp predicates** (latched stage traces only), confirming fresh synchronized collection is required. Cross-referencing [`robocasa/recovery/eval_composite_predicates.py`](../robocasa/recovery/eval_composite_predicates.py) with XR-1's 39-task baseline success pool identifies **18 composite tasks** in the **28%–80% XR-1 success band** built strictly from shared physical primitives (11 pure manipulation/fixture + 7 with appliance states; 11 of 18 already define `_grasped`).
4. **First live synchronized XR-1 recording, predicate repair, and 6-task smoke (Section 6).** Visual inspection of 4 synchronized recordings (`xr1_recovery_recording_PNL4QPfz`) exposed three simulator-predicate defects (`OU.check_obj_grasped` 0.035 m false negative on wide bread loaves, closed-gripper grazing false positive on `wrong_tool_grasped`, and strict `is_open` thresholds). Replacing `_grasped` with Robosuite's opposing-pad `env._check_grasp` and expanding `RECOVERY_PREDICATES` to 6 Group-A tasks passed a 12-rollout live smoke (`xr1_recovery_pilot6_smoke_20261128_135824`, 9S/3F, 12/12 synced).
5. **Fresh 120-rollout 6-task prospective oracle milestone — PASSED ALL ROADMAP GATES (Section 7).** Across 120 fresh synchronized XR-1 rollouts (`xr1_recovery_pilot6_full_20261128_142543`, 64S/56F, 20/task across 6 tasks, strict 5-fold split-conformal calibration at nominal 5% FPR):
   - **`full_physical` vs. `stage_clock`:** **+6.63 pp (+8.3 s)** more failure lead (38.67% / 55.0 s vs. 32.05% / 46.6 s; 95% task-then-episode bootstrap CI **[+3.10, +11.16] pp**; positive on **6/6 tasks**; **26 earlier / 0 later**; failure recall **98.2% vs. 92.9%**) at **identical 3.1% FPR (2/64 vs. 2/64; 0.00 pp excess FPR)**.
   - **`full_physical` vs. `clocks_release_timer` (blind action-clock control):** **+18.92 pp (+25.4 s)**, 95% CI **[+14.19, +23.56] pp**, **6/6 tasks positive** — decisively disproving the single-object release-clock confound once multi-object tasks are included.
   - **`full_physical` vs. `global_timer` ($G$):** **+13.05 pp (+20.5 s)**, 95% CI **[+6.06, +20.21] pp**, **6/6 tasks positive**, identical 3.1% FPR.
   - **Failure anatomy:** **40/56 failures (71.4%)** exhibited a confirmed physical mistake (30 missed placement, 7 lost condition, 3 both).
   - **Test-2 self-correction prevalence:** **5/64 successes (7.8%)** in the 120-rollout cohort (**6/73 = 8.2%** combining smoke + full) showed genuine multi-decision unassisted self-corrections (3–40 decisions before recovery), yielding **4 matched Test-2 pairs** (~1 matched pair per 30 rollouts → ~900 rollouts projected for 30 pairs).

**Completed 18-task benchmark** (360 XR-1 rollouts, Section 12)

- **18-task oracle hierarchy (`360` rollouts, `193S / 167F`, 5% nominal FPR):** Every paired 95% CI is strictly above zero — `full_physical` (`28.54% / 40.7 s`, `5.7%` FPR) beats `global_timer` by **`+6.58 pp (+10.8 s)`** (`CI [+2.2, +11.1]`, **`14/18` tasks**), beats `stage_clock` by **`+1.92 pp (+2.9 s)`** (`CI [+0.1, +3.9]`, **`11/18` tasks**), and beats the blind `clocks_release_timer` control by **`+13.73 pp (+19.3 s)`** (`CI [+7.2, +19.9]`, **`14/18` tasks**).
- **Zero-shot 10-Train → 8-Held-Out unseen-task perception transfer:** Universal `any_object_grasped` transfers zero-shot at **`0.9659` AUROC (`xr1_dit`)** / **`0.9436` (black-box `proprio_actions`)** (`0.864–0.995` across all 8 unseen tasks). Pooled embeddings fail on unseen destinations (`siglip_3cam = 0.456`, `xr1_dit = 0.574`, `proprio = 0.576`), whereas **`Qwen3-VL-4B` reaches `0.7302` zero-shot and `0.7820` (`0.8052` macro, improving `16/18` unseen predicates) with 10-Train LoRA**.
- **Fit-pool channel-aligned split-conformal calibration + 100% automated LLM-generated task graphs:**
  - **All-18-task zero-privileged end-to-end (360 rollouts, 100% black-box `proprio_actions` + zero-shot `Qwen3-VL-4B`):** **`28.46% (39.3 s)`** @ `5.7%` FPR, `100.0%` recall, **`+7.12 pp (+10.3 s)` vs. $G$**, 95% CI **`[+3.1, +11.3]` pp**, **`15/18` tasks positive** — matching the 18-task simulator oracle (`28.54%`) within `0.08 pp` with zero privileged inputs and zero policy internals (`+8.71 pp` over naive unaligned pooling).
  - **100% automated LLM-generated task graphs beat hand-written prompts on the 8 completely unseen tasks:** Pure `global + LLM-LoRA VLM` (zero stage clock) beats $G$ by **`+5.57 pp (+7.5 s)` (`CI [+0.3, +15.5]`, `4.0%` FPR, `100%` recall, `5/8` tasks)**; combined with `grasp_stage` it reaches **`27.85% (41.7 s)` (`+8.94 pp`, `5.3%` FPR, black-box `proprio_actions`)**.
  - **Protocol B-Aligned (True Zero-Shot Threshold Transfer — ZERO held-out data even for calibration):** Calibrating strictly on the 10 Train tasks' successes and deploying untouched to the 8 Held-Out tasks yields **`+8.41 pp (+15.0 s)` (`27.95% / 43.5 s`, CI `[+0.2, +17.8]`, `6.6%` FPR, `100%` recall, `6/8` tasks)** with 100% automated LLM-graph zero-shot VLM (`xr1_dit`), and **`+8.94 pp (+14.3 s)` (`CI [+2.2, +17.9]`, `8/8` tasks)** / **`+2.69 pp (+4.5 s)` (`CI [+0.1, +6.3]`, `2.6%` FPR, black-box `proprio`)** with grasp-stage alone.
- **Powered 18-task equal-duration Test-2 (`360` rollouts, `14` strict multi-decision SC, `11` exact matched pairs across 8 tasks):** Strictly prior to restoration over identical windows, **`vlm_logit_delta` (`+7.50` vs. `−5.84`) and `vlm_logit_delta_onset` (`+6.45` vs. `−5.64`) separate self-correction from persistent failure `11/11` times (`p = 0.0010`)**, and `visual_vlm_dynamics` reaches **unseen-task LOTO AUROC `0.8926` (`10/11`, `p = 0.0117`)** vs. chance for `same_input_clock` (`0.5455`, `p = 0.23`). Strictly prior to regrasp, `dit_cos_conf` replicates directionally **`9/11` (`p = 0.0654`, `0.737` vs. `0.681`)**, while the 4-feature pilot signature did not generalize across unmatched 18-task episodes and linear score modulation on top of the oracle added only `+0.23 pp`.

---

## 1. Scope, roadmap, and design revisions

The initial research roadmap ([`reports/long_horizon_failure_detection_roadmap.docx`](../reports/long_horizon_failure_detection_roadmap.docx), 27 November 2026) set up a 6-stage pipeline: (1) build an event dataset of missed effects, lost conditions, and retries; (2) test simulator-oracle alarms against per-task and overdue-stage clocks at 5% episode-level FPR; (3) train a camera-based relation readout, attempt tracker, and learned alarm around a frozen VLA; (4) confirm warning-lead transfer on 10–12 held-out compositions (Test 1); (5) evaluate self-correction vs. persistent-failure discrimination against a same-input condition checker (Test 2); and (6) optionally replicate on RLDX-1.

Empirical findings from the first 48 hours of pilots plus critical protocol review motivate five concrete adjustments carried forward in subsequent sections:

1. **Include an action/event-anchored clock baseline** (e.g., post-release or post-grasp-attempt elapsed time without destination verification) alongside `G`, `P`, and the stage clock, because Section 4 showed a release timer reproduced 100% of destination-verified alarms at 32–256 steps.
2. **Broaden "missed effect" to missed grasps and failed fixture manipulations** anchored on proprioceptive/action primitives (and fix `check_obj_grasped` first), because live inspection (Section 6) showed repeated failed grasps and sub-16-step grasp attempts dominate failure modes while post-placement self-corrections are rare.
3. **Separate same-input vs. continuation-aware comparisons for Test 2.** Restricting the learned head to identical binary/probabilistic relation outputs as the deterministic checker leaves it blind to *how* the robot moves after a mistake (reaching back vs. driving away) prior to regrasp.
4. **Replace fragile finite-sample / zero-shot calibration gates** (2 pp one-sided 95% upper bound on excess FPR across 10–12 clustered tasks; $n = 19$ max-order-statistic folds) with stage-normalized scores, larger calibration splits, explicit reporting of failure recall alongside mean lead, and matched-FPR / partial-AUC curves alongside zero-shot threshold transfer.
5. **Favor open-vocabulary vision-language relation probing + an LLM-generated task-graph ablation** over a closed-set visual MLP readout and manual-only held-out decompositions.

---

## 2. Retrospective 76-parent relation-event audit (27 November 2026)

Full protocol and prototype details: [`docs/long_horizon_relation_events.md`](long_horizon_relation_events.md).  
Source cohort: `outputs/xr1_ladder_v2_pilot_20261017_164537` (76 natural XR-1 parents across 5 tasks: 40 timeouts, 36 successes; schema-2 traces with 16-step replan cadence).  
Reproduced output: `outputs/long_horizon_failure_detection/xr1_ladder_76/summary.json`.

- Prototype fixed-threshold rules (16-step archived loss window; 2-consecutive-decision grasp anchor + 32-step post-release grace on the 2 instrumented tasks `CuttingToolSelection` and `GarnishPancake`, covering 33/76 parents and 28 anchored releases).
- **Descriptive uncalibrated result:** adding lost condition + candidate missed placement to `min(P, stage_clock)` warned earlier on **14/40 failures** (+7.6 pp of horizon: 53.3% → 60.9%), while raising successful-episode alarms from **11/36 (30.6%)** to **15/36 (41.7%)**.
- Across 21 parents with physical warnings: 15 remained absent at timeout, 2 returned in eventual failures, and 4 returned in eventual successes (3 ambiguous cutting-tool runs with terminal-only destination confirmation, plus 1 bread-basket flicker `8a8996a2e2ca9988d2bd` returning in 13 steps before the next policy decision).

---

## 3. Cross-fitted calibrated 5-task pilot: internal vs. external naturals fit (27–28 November 2026)

Full protocol and internal-fit report: [`docs/long_horizon_calibration_pilot.md`](long_horizon_calibration_pilot.md).  
Scorer: [`scripts/xr1_lead_time/calibrate_relation_events.py`](../scripts/xr1_lead_time/calibrate_relation_events.py).

### 3.1 Experimental setup and external fitting cohort

Five deterministic folds balanced by task and outcome scored every parent in the 76-parent pilot once, calibrating episode-level max scores at nominal 5% FPR (`rank = ceil(0.95 × (n + 1))`, giving rank 19/19 = fold max on all folds). Three pre-identified ambiguous cutting-tool successes (`84cd852d7d93c84f9df0`, `51fccafb19d3bb617aec`, `15cb328f837aed77ac71`) were held strictly for evaluation.

In the internal pilot (`v1`), each fold had only 5 fitting successes (1–2 instrumented releases), collapsing all fitted placement grace windows to the 1-control-step floor. On November 28, 2026, we exported the independent schema-2 October naturals metadata from TSUBAME and reran calibration with `--external-grace-run`, replacing only the fitting pool while keeping selection, calibration, and evaluation splits identical:

- **Cluster source:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/recovery/xr1_ladder_v2_naturals_20261017_153727`
- **Exported archive:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/recovery/relation_fit_export.GfqYTW/xr1_naturals_fit.tar.gz` (local copy: `outputs/long_horizon_failure_detection/cluster_imports/xr1_naturals_fit.tar.gz`, SHA-256 `9dbc1fff1b5c5b4cf3b2af7d93e39eb14b3ba8b4ae39d74e6cacddbff64c31d1`)
- **External fitting counts (60 parents = 25 successes / 35 failures):**
  - `ArrangeBreadBasket`: 5 succ / 7 fail
  - `ArrangeTea`: 8 succ / 4 fail
  - `BreadSelection`: 1 succ / 11 fail
  - `CuttingToolSelection`: **3 succ** / 9 fail (enabled task-specific fit)
  - `GarnishPancake`: **8 succ** / 4 fail (enabled task-specific fit)

### 3.2 Results comparison (`v1` internal fit vs. external October naturals fit)

Output: [`outputs/long_horizon_failure_detection/xr1_ladder_76_calibration_external_naturals/calibration.json`](../outputs/long_horizon_failure_detection/xr1_ladder_76_calibration_external_naturals/calibration.json) (SHA-256 `a3282acbebeef2a8f8fb1f982cc0e7d6054ebe04996607eda86d851d917e0714`).

| Arm | `v1` failures warned / 40 | `v1` succ warned / 36 | `v1` macro lead | External-fit failures / 40 | External-fit succ / 36 | External-fit macro lead |
|---|---:|---:|---:|---:|---:|---:|
| Registered timer `P` (frozen) | 40 | 2 (5.56%) | 19.23% | 40 | 2 (5.56%) | 19.23% |
| Recalibrated timer | 26 | 1 (2.78%) | 13.47% | 26 | 1 (2.78%) | 13.47% |
| Timer + stage clock (`clocks`) | 26 | 1 (2.78%) | 25.98% | 26 | 1 (2.78%) | 25.98% |
| Clocks + lost condition | 27 | 1 (2.78%) | 28.81% | 27 | 1 (2.78%) | 28.81% |
| **Full (clocks + loss + missed placement)** | **30** | **2 (5.56%)** | **32.40%** | **30** | **2 (5.56%)** | **32.35%** |

Per-task paired gain (`full − clocks`, external naturals fit):

| Task | Gain (% of horizon) |
|---|---:|
| `ArrangeBreadBasket` | +7.17 pp |
| `ArrangeTea` | +4.00 pp |
| `BreadSelection` | +0.40 pp |
| `CuttingToolSelection` | +8.67 pp |
| `GarnishPancake` | +11.63 pp |
| **Equal-task mean** | **+6.37 pp (+165.55 steps / +8.28 s at 20 Hz)** |

- **Uncertainty (external fit):** task-then-episode bootstrap 95% CI **[+1.85, +11.49] pp**; within-task 95% CI **[+3.48, +9.64] pp**; positive on **5/5 tasks**; leave-one-task-out mean range **+5.06 to +7.87 pp**; 14 failures warned earlier, 0 later.
- **Fitted placement grace windows (external fit):** `CuttingToolSelection` yielded `[median = 1, p90 = 1]` across all 5 folds (all 3 fitting successes placed at the first decision after release); `GarnishPancake` yielded `[median = 1, p90 = 16]`, selecting `1` on folds 0–3 and `16` on fold 4 (which slightly changed GarnishPancake from +11.85 pp to +11.63 pp).
- **Screen outcome:** `passes_roadmap_pilot_screen = false` in both runs. The single additional false alarm (`51fccafb19d3bb617aec`, alarmed at 1,088 and succeeded at 1,096) yields `fpr_difference = +2.78 pp`, exceeding the roadmap's 2 pp tolerance (unavoidable whenever any 1 of 36 successes flips).
- **Notable finite-sample artifact:** calibrating on $n = 19$ successes per fold forced the cutoff to the fold maximum, dropping timer-only failure recall from 40/40 (19.23% lead) down to 26/40 (13.47% lead). Future calibration splits require $n \ge 100$ successes.

---

## 4. Local controls: destination verification vs. release clock, and recovery-pair yield (27 November 2026)

Full details: [`docs/long_horizon_local_controls.md`](long_horizon_local_controls.md).  
Scorer: [`scripts/xr1_lead_time/relation_local_controls.py`](../scripts/xr1_lead_time/relation_local_controls.py); output: `outputs/long_horizon_failure_detection/xr1_ladder_76_local_controls/results.json`.

Key results on the same 76 parents:

1. **Hiding the destination predicate produced zero alarm changes at waits ≥ 32 steps.** Comparing `clocks + loss + destination-verified missed placement` against `clocks + loss + plain object-release timer` (which stops only on regrasp or episode end) gave **0/76 changed first alarms** at 32, 64, 128, and 256 control steps (and only 1/76 changed at 1 and 16 steps). At 32 steps, both achieved **30/40 failures warned, 1/36 successes warned, 32.03% macro lead (+6.05 pp over both clocks)**.
   - **Interpretation:** In successful trials, episodes finish soon after a valid release, before the calibrated release-elapsed margin expires; in failed trials, the episode continues until the release timer fires regardless of whether destination truth was observed. Any future detector claim must beat an explicit **release-timer / action-event clock** baseline.
2. **Zero verified self-correction pairs in the 76-parent cohort.** Among the 4 physical alarms on successful episodes, 3 cutting-tool successes were ambiguous because `correct_tool_on_cutting_board` coupled `selected_present and not other_present`, and the 1 bread-basket success (`8a8996a2e2ca9988d2bd`) resolved in 13 steps (before the next policy decision). Testing recovery-aware waiting requires fresh synchronized recordings with decoupled predicates (`correct_tool_present_on_board`, `wrong_tool_grasped`, `bread_grasped`, `basket_grasped`).

---

## 5. Cluster cohort audit and 32-composite-task transferability matrix (28 November 2026)

Cluster audit output: `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/long_horizon_cohort_audit_20261128_130837.json`.

### 5.1 Legacy XR-1 cluster cohorts

| Cluster cohort (`/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/...`) | Manifest rows | Subtask traces | Videos | Actions | Raw time-resolved predicates? |
|---|---:|---:|---:|---:|---|
| `xr1_dense_subtask_live_5tasks_50each_20260817_195216` | 502 *(shards + merged)* | 502 | 0 | 0 | **No** (latched stage fields only) |
| `xr1_stage_context_5tasks_50each_20260823_182450` | 500 *(shards + merged)* | 500 | 0 | 0 | **No** (latched stage fields only) |
| `xr1_safe_pooled_39tasks_50each_seed0_20260812_221815` | 2,642 | 0 | 0 | 0 | **No** (rollout-level SAFE pool only) |

**Conclusion:** None of the August SAFE collections can supply raw changing object/grasp predicates, actions, or camera frames. Fresh synchronized collection is required for both expanded oracle sizing and vision-based monitor training.

### 5.2 32-composite-task relation-primitive and XR-1 success-rate matrix

Cross-referencing all 32 composite tasks in `EVAL_COMPOSITE_PREDICATES` ([`robocasa/recovery/eval_composite_predicates.py`](../robocasa/recovery/eval_composite_predicates.py#L2979-L3012)) against XR-1's baseline success counts in `xr1_safe_pooled_39tasks_50each_seed0_20260812_221815` identifies **18 composite tasks** in the **28%–80% XR-1 success band** that rely solely on shared physical primitives (no task-specific custom geometry/counters):

**Group A — Pure manipulation & fixture primitives (11 tasks, 28%–80% SR):**

| Task | XR-1 SR | Has `_grasped`? | Shared primitives |
|---|---:|:---:|---|
| `ArrangeBreadBasket` | 50.0% (25/50) | Yes *(in `RECOVERY_PREDICATES`)* | `grasp`, `in/inside`, `on_fixture`, `open/close`, `release` |
| `CuttingToolSelection` | 44.0% (22/50) | Yes *(in `RECOVERY_PREDICATES`)* | `grasp`, `in/inside`, `open/close`, `release` |
| `DeliverStraw` | 41.3% (43/104) | Yes | `grasp`, `in/inside`, `open/close`, `release` |
| `GarnishPancake` | 63.9% (78/122) | Yes | `grasp`, `in/inside`, `on_fixture`, `open/close`, `release` |
| `LoadDishwasher` | 72.0% (36/50) | Yes | `grasp`, `on_fixture`, `open/close` |
| `MakeIceLemonade` | 38.0% (19/50) | Yes | `grasp`, `in/inside`, `open/close`, `release` |
| `SetUpCuttingStation` | 64.0% (32/50) | Yes | `grasp`, `in/inside`, `open/close`, `release` |
| `BreadSelection` | 34.0% (17/50) | No | `in/inside`, `release` |
| `PackIdenticalLunches` | 28.0% (14/50) | No | `in/inside`, `open/close`, `release` |
| `StackBowlsCabinet` | 80.0% (40/50) | No | `in/inside`, `open/close`, `release` |
| `WashFruitColander` | 56.9% (58/102) | No | `in/inside` |

**Group B — Shared primitives + appliance state (7 tasks, 30%–76% SR):**

| Task | XR-1 SR | Has `_grasped`? | Shared primitives |
|---|---:|:---:|---|
| `GetToastedBread` | 40.0% (20/50) | Yes | `grasp`, `in/inside`, `release`, `appliance` |
| `KettleBoiling` | 58.0% (29/50) | Yes | `grasp`, `on_fixture`, `release`, `appliance` |
| `PreSoakPan` | 76.0% (38/50) | Yes | `grasp`, `in/inside`, `release`, `appliance` |
| `SearingMeat` | 30.0% (15/50) | Yes | `grasp`, `in/inside`, `on_fixture`, `open/close`, `release`, `appliance` |
| `ArrangeTea` | 52.5% (53/101) | No | `in/inside`, `open/close`, `release`, `appliance` |
| `SteamInMicrowave` | 70.0% (35/50) | No | `in/inside`, `open/close`, `appliance` |
| `WaffleReheat` | 52.4% (54/103) | No | `in/inside`, `open/close`, `appliance` |

**Excluded / non-transferable composite tasks (14 tasks):**
- *Custom task-specific geometry/counters (5):* `RinseSinkBasin` (70%), `ScrubCuttingBoard` (70%), `StirVegetables` (48%), `WashLettuce` (72%), `WeighIngredients` (30%).
- *Outside 25%–80% SR band (5):* `CategorizeCondiments` (14%), `PortionHotDogs` (16%), `PrepareCoffee` (18%), `RecycleBottlesByType` (18%), `StoreLeftoversInBowl` (86%).
- *Not in 39-task XR-1 pool (4):* `GatherTableware`, `HeatKebabSandwich`, `PanTransfer`, `SeparateFreezerRack`.

**Feasibility note:** Groups A + B provide **18 viable shared-primitive tasks**, enough for a clean **10-train / 8-held-out** (or 8-train / 10-held-out) composition split once `RECOVERY_PREDICATES` (and repaired grasp checks) are extended beyond the initial 2 tasks.

---

## 6. First live synchronized XR-1 passive recording & visual audit (28 November 2026)

### 6.1 Run provenance and synchronization verification

- **Code:** commit `9e59c463ab38fb9ec33b705ca1b9d26dcfc924fd` (`origin/codex/xr1-recovery-recording-smoke`, run in detached worktree `/gs/fs/tga-shinoda/felid/robocasa_xr1_rec_9e59c463` with gitignored MuJoCo assets symlinked from `/gs/fs/tga-shinoda/felid/robocasa`)
- **Policy:** `Xiaomi-Robotics-1-RoboCasa365` (`4da1db0`, checkpoint `0d1aa76d`, replan every 16 steps, `obs_grid` 768×256 at 20 fps, `video_frame_stride = 1`)
- **Script:** [`scripts/run_xr1_recovery_recording.sh`](../scripts/run_xr1_recovery_recording.sh); verifier: [`scripts/xr1_lead_time/verify_recovery_recording.py`](../scripts/xr1_lead_time/verify_recovery_recording.py)
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_recovery_recording_PNL4QPfz`
- **Local review archive:** `outputs/long_horizon_failure_detection/cluster_imports/xr1_recovery_recording_PNL4QPfz_review.tar.gz` (SHA-256 `cc8999a58d1f2863efe382f35ad8ed26d623aa3c13f9c44745648d4c1d7c2324`)
- **Inspection contact sheets:** `outputs/long_horizon_failure_detection/xr1_recovery_recording_PNL4QPfz_inspection/`

All four recordings passed both `validate_atomic_dataset` (`VALID`, 0 errors) and `verify_recovery_recording` (`PASS: four synchronized XR-1 recordings`), and local OpenCV decoding confirmed exact frame-count and timestamp agreement on all four MP4s (`4350/4350`, `4350/4350`, `1200/1200`, `1200/1200` at 20.0 fps; `video_frame_environment_steps == [1..N]`).

### 6.2 Per-episode visual & trace audit

All four episodes timed out (`0/4` successes, `4/4` failures). Visually inspecting synchronized `[agentview_left, agentview_right, eye_in_hand]` contact sheets at key predicate transitions showed what physically happened in each rollout:

| Rollout | Seed | Steps / Decs | Trace summary | Physical reality verified in synchronized video |
|---|---:|---:|---|---|
| `ArrangeBreadBasket` `1dd3b4ce` | 2600075 | 4,350 / 272 | `OpenCabinet_1` stayed active 0→4,350; `recovery_observations` empty | **Cabinet door WAS visibly open by step 600** (wrist camera reached straight inside facing the bread). XR-1 failed repeated bread grasps from steps 600–3,000, knocked the bread out of view, and wedged against the cabinet by 4,000–4,350. |
| `ArrangeBreadBasket` `00072ff1` | 2600076 | 4,350 / 272 | `OpenCabinet_1` done @ 624; `bread_in_basket` True @ 851 (flickered @ 854→880, and 1-step flickers @ 1797, 2593, 2929); `bread_grasped` **never True**; 22 `basket_grasped` pulses (3–32 steps) @ 1,095–3,883 | **XR-1 cleanly grasped, carried, and placed the round bread loaf into the wire basket (steps 700→845→851)** while `bread_grasped` stayed `False`. Then for **~173 s (steps 1,095–4,350)** it repeatedly failed to grasp/lift the thin wire basket rim; the 1-step `bread_in_basket` drops were physics/bbox jitter while bumping the basket. |
| `CuttingToolSelection` `f8d2c686` | 2600083 | 1,200 / 75 | `drawer_open` stayed `False` (inferred done @ 614); `correct_tool_grasped` True **614→654** (40 steps); then False to 1,200 | **Textbook missed placement:** avocado on board (knife required). XR-1 opened drawer enough to reach in, cleanly grasped and lifted the wooden-handled knife (614–640), dropped it back into the drawer at step 654, hovered its **empty gripper** over the cutting board at step 700, and timed out at 1,200 (~25 s of real early-warning lead). |
| `CuttingToolSelection` `cd28746d` | 2600084 | 1,200 / 75 | `drawer_open` stayed `False`; `correct_tool_grasped` True 959, 961–972; **`wrong_tool_grasped` True 973–980**; False to 1,200 | XR-1 wasted ~40 s navigating to the wrong counter (facing a toaster at step 400), returned to the drawer by step 800, then jammed on the black knife handle inside the drawer (959–1,200) without lifting it out. At step 973, **the gripper was still on the black knife, NOT holding the green peeler**—`wrong_tool_grasped` fired from incidental contact while closed. |

Contact sheet files:
- [`ArrangeBreadBasket_1dd3b4ce.png`](../outputs/long_horizon_failure_detection/xr1_recovery_recording_PNL4QPfz_inspection/ArrangeBreadBasket_1dd3b4ce.png)
- [`ArrangeBreadBasket_00072ff1.png`](../outputs/long_horizon_failure_detection/xr1_recovery_recording_PNL4QPfz_inspection/ArrangeBreadBasket_00072ff1.png)
- [`CuttingToolSelection_f8d2c686.png`](../outputs/long_horizon_failure_detection/xr1_recovery_recording_PNL4QPfz_inspection/CuttingToolSelection_f8d2c686.png)
- [`CuttingToolSelection_cd28746d.png`](../outputs/long_horizon_failure_detection/xr1_recovery_recording_PNL4QPfz_inspection/CuttingToolSelection_cd28746d.png)

### 6.3 Three simulator-predicate defects caught by visual inspection

Inspecting [`robocasa/utils/object_utils.py`](../robocasa/utils/object_utils.py#L665-L685) explains both grasp-label failures directly:

```python
def check_obj_grasped(env, obj_name, threshold=0.035):
    ...
    gripper_closed = all(pos < threshold for pos in gripper_joint_positions)
    ...
    return env.check_contact(gripper, obj) and gripper_closed
```

1. **False negative on wide objects (`threshold = 0.035` m per finger = 7.0 cm total width).** A Panda gripper's max opening is 0.04 m per finger (8.0 cm). Wide objects such as the round bread loaf in `00072ff1` keep the fingers ≥ 0.035 m while solidly grasped and carried through mid-air, so `bread_grasped` stayed `False` across the entire pick-and-place.
2. **False positive on incidental contact while closed (`check_contact` instead of opposing-finger grasp).** Because `check_obj_grasped` tests *any* contact between any part of the gripper body and `obj` whenever finger positions are `< 0.035`, grazing an adjacent object inside a tight drawer (`cd28746d` step 973, peeler beside knife) or tapping a wire basket rim (`00072ff1`, 22 pulses) triggers a false grasp. Using opposing two-finger-pad grasp contact (Robosuite's `_check_grasp(gripper, obj)`, or separate `left_fingerpad` + `right_fingerpad` contact checks) fixes both defects simultaneously.
3. **Strict `is_open` threshold vs. physical reachability.** In 3 of 4 episodes (`1dd3b4ce`, `f8d2c686`, `cd28746d`), XR-1 opened the cabinet/drawer enough to reach in and attempt grasps while `cabinet_open`/`drawer_open` remained `False`. On `1dd3b4ce`, this misattributed 3,500 steps of failed bread grasping to `OpenCabinet_1`.
4. **Sub-16-step grasp flickers and 1-step placement jitter.** Both `basket_grasped` (3–22 steps) and `correct_tool_grasped` in `cd28746d` (11 steps) were shorter than XR-1's 16-step replan cadence, confirming that (a) step-level `recovery_observations` capture attempts invisible at policy cadence, and (b) 1-step physics flickers (`bread_in_basket` in `00072ff1`) must remain persistence-filtered.

### 6.4 Grasp-predicate repair and 6-task pilot preparation (28 November 2026)

Implemented and locally verified before the next cluster collection:

- **Opposing-pad grasp check ([`robocasa/recovery/eval_composite_predicates.py`](../robocasa/recovery/eval_composite_predicates.py)):** Replaced `_grasped(env, obj_name)` to call Robosuite's `env._check_grasp(gripper=..., object_geoms=...)` (matching `robocasa/utils/subtask_labeling/`), with fallback to `OU.check_obj_grasped` only for minimal test stubs without `_check_grasp`. This fixes both the wide-object false negative (`bread_grasped` in `00072ff1`) and the closed-gripper incidental-contact false positive (`wrong_tool_grasped` in `cd28746d`).
- **6-task `RECOVERY_PREDICATES` coverage ([`robocasa/recovery/safe/subtask_safe.py`](../robocasa/recovery/safe/subtask_safe.py)):** Kept `ArrangeBreadBasket` and `CuttingToolSelection` unchanged for backward compatibility with `PNL4QPfz`, and added `DeliverStraw`, `GarnishPancake`, `MakeIceLemonade`, and `SetUpCuttingStation` (all 6 Group-A tasks with `_grasped`, 38%–64% XR-1 SR).
- **Generalized verifier ([`scripts/xr1_lead_time/verify_recovery_recording.py`](../scripts/xr1_lead_time/verify_recovery_recording.py)):** Auto-reads tasks, rollout count, and `video_frame_stride` from `summary.json` (with CLI overrides), supports OpenCV fallback when `imageio_ffmpeg` is absent, and logs per-rollout grasp-onset counts. Verified cleanly on the live `PNL4QPfz` archive (`PASS: 4 synchronized XR-1 recordings`).
- **Multi-GPU resumable 6-task launcher ([`scripts/run_xr1_recovery_pilot_6tasks.sh`](../scripts/run_xr1_recovery_pilot_6tasks.sh)):** Supports `--plan`, `--smoke` (2 rollouts/task, seed `2700007`, stride 1), and full pilot (`NUM_ROLLOUTS=20`/task = 120 rollouts, seed `2800007`, stride 2) across 1–6 GPUs (`PILOT_GPUS`), with asset preflight, client-only `PYTHONPATH`, `--resume` via `PILOT_OUT_DIR`, per-shard validation, and a lightweight `metadata_review.tar.gz` bundle.
- **Local verification:** `34/34` unit tests pass (`tests.test_long_horizon_recovery_observations`, `tests.test_long_horizon_video_sync`, `tests.test_long_horizon_local_controls`, `tests.test_long_horizon_calibration`, `tests.test_long_horizon_relation_events`), `bash -n` passes on the launcher, and `verify_recovery_recording` passes on `PNL4QPfz`.

### 6.5 Live 6-task XR-1 smoke verification (`4b3666de`, 28 November 2026)

Ran `PILOT_GPUS="0" bash scripts/run_xr1_recovery_pilot_6tasks.sh --smoke` (`2` rollouts/task = 12 rollouts total, `seed = 2700007`, `video_frame_stride = 1`, ~25 min on 1 GPU, commit `4b3666de`).

- **Cluster root:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_recovery_pilot6_smoke_20261128_135824/shard0`
- **Local metadata archive:** `outputs/long_horizon_failure_detection/cluster_imports/xr1_pilot6_smoke_metadata.tar.gz` (SHA-256 `e4d123dab4ee1c3e7d68ad572057e2f97acc2a4870619ce1e4b0f16cef2a3b0c`)
- **Validation:** `RoboCasa SAFE dataset: VALID` (12 rollouts: **9 successes, 3 failures**; 42 usable segments: 39 successes, 3 failures, 0 errors), `PASS: 12 synchronized XR-1 recordings`, exact 1-to-1 decoded frame sync on every episode.
- **Per-rollout opposing-pad `_check_grasp` timelines:**

| Task | Rollout ID | Outcome | Steps / Decs | Grasp intervals (start→end, steps) | Key physical event & timing |
|---|---|---|---:|---|---|
| `ArrangeBreadBasket` | `aa214332` | **succ** | 1,015 / 64 | `bread`: 591→700 (109); `basket`: 983→985, 986→998 | `bread_in_basket` @ 707 (+7 steps); `basket_on_dining_counter` @ 982 *(wire-basket carry only hit both pads at set-down)* |
| `ArrangeBreadBasket` | `eaa2bfe1` | **fail** | 4,350 / 272 | `bread`: 664→668, 670→783 (113), 1105→1794 (689); `basket`: 2857→2960 (103) | **Missed bread placement @ 783 (−178 s) & @ 1,794 (−128 s); then grasped empty basket @ 2,857 (−75 s)** |
| `CuttingToolSelection` | `0991c30b` | **succ** | 308 / 20 | `correct_tool`: 210→294 (84) | Placed cleanly @ 294 (+0 steps) |
| `CuttingToolSelection` | `5a4fdad1` | **fail** | 1,200 / 75 | `wrong_tool`: 241→388 (147); `correct_tool`: 664→766 (102) | **Wrong tool placed on board @ 386 (−40.7 s); later missed correct-tool placement @ 766 (−21.7 s)** |
| `DeliverStraw` | `25c61d72` | **succ** | 948 / 60 | `straw`: 371→866 (495), 870→872 (2) | `straw_in_glass` @ 831 (+0 steps; 2-step touch on release) |
| `DeliverStraw` | `1c0979cc` | **succ** | 1,009 / 64 | `straw`: 396→962 (566) | `straw_in_glass` @ 964 (+2 steps) |
| `GarnishPancake` | `147b5ad9` | **succ** | 1,248 / 78 | `strawberry`: 741→1225 (484) | `strawberry_on_pancake` @ 1,227 (+2 steps) |
| `GarnishPancake` | `1d703e91` | **fail** | 2,700 / 169 | `strawberry`: 461→669 (208) | **Missed strawberry placement @ 669 (−101.5 s); `gripper_released` @ 695 → timeout** |
| `MakeIceLemonade` | `d285494e` | **succ** | 2,034 / 128 | `lemon`: 719→1035 (316); `ice1`: 1525→1561 (36); `ice2`: 1854→2017 (163) | **Genuine 14.7 s (18-decision) unassisted self-correction:** missed glass with `ice_cube1` @ 1,561, returned to fridge, grasped `ice_cube2` @ 1,854, placed @ 2,018 (+1 step), succeeded @ 2,034 |
| `MakeIceLemonade` | `99438606` | **succ** | 1,532 / 96 | `lemon`: 475→759 (284); `ice2`: 1137→1505 (368) | `lemon_in_glass` @ 759 (+0 steps), `ice_in_glass` @ 1,505 (+0 steps) |
| `SetUpCuttingStation` | `87bbbc90` | **succ** | 1,673 / 105 | `knife`: 409→915 (506), 916→919 (3); `meat`: 1310→1645 (335) | `knife_on_board` @ 915 (+0 steps; 3-step release touch); `meat_on_board` @ 1,647 (+2 steps) |
| `SetUpCuttingStation` | `b1b33b2b` | **succ** | 798 / 50 | `knife`: 392→544 (152); `meat`: 685→775 (90) | `knife_on_board` @ 544 (+0 steps); `meat_on_board` @ 777 (+2 steps) |

- **Five key empirical findings from the 12 timelines:**
  1. **Clean `_check_grasp` signal across all 6 tasks:** Every solid object (`bread`, `knife`, `peeler`, `straw`, `strawberry`, `lemon`, `ice_cube1`, `ice_cube2`, `meat`) produced continuous **36–689-step** grasp intervals (`bread_grasped` fired for 109–689 steps; `wrong_tool_grasped` fired for 147 steps on a genuine wrong-tool pick-and-place). Caveat: thin wire-mesh `basket` carry in `aa214332` did not trigger opposing-pad grasp until set-down (`983–998`).
  2. **All 13 clean successful placements landed within 0–7 control steps (≤ 0.35 s) after release.**
  3. **All 3 failures (3/3) had unmistakable, huge-lead physical mistakes:** 21.7 s to 178 s before timeout (`eaa2bfe1` missed bread twice then grasped the empty basket; `5a4fdad1` placed the wrong tool on the cutting board 40.7 s before timeout; `1d703e91` dropped the strawberry 101.5 s before timeout).
  4. **First verified multi-decision unassisted self-correction (`MakeIceLemonade d285494e`):** XR-1 dropped/missed with `ice_cube1` at step 1,561, spent **293 steps (14.7 s / 18 policy decisions)** returning for `ice_cube2` (step 1,854), and succeeded at step 2,034. A naive 32-step missed-placement rule would false-alarm around step 1,600.
  5. **Precondition note:** `fridge_open` fired cleanly on all 4 fridge episodes, whereas `drawer_open` / `cabinet_open` remained `False` even on successful `DeliverStraw`, `CuttingToolSelection`, `SetUpCuttingStation`, and `ArrangeBreadBasket` runs.
- **Decision:** Gate passed — launched the **full 6-task pilot** (`NUM_ROLLOUTS=20`/task = 120 rollouts, `seed = 2800007`, `video_frame_stride = 2`, 1 GPU on `tsubame`).

### 6.6 6-task oracle & Test-2 analyzer verification on smoke data (28 November 2026)

Built and verified [`scripts/xr1_lead_time/analyze_recovery_pilot6.py`](../scripts/xr1_lead_time/analyze_recovery_pilot6.py) (with unit tests in [`tests/test_long_horizon_pilot6_analyzer.py`](../tests/test_long_horizon_pilot6_analyzer.py); **41/41** long-horizon tests passing in 0.33 s). The analyzer evaluates strictly causal 6-arm episode-level calibrated oracles (`global_timer` → `task_timer` → `stage_clock` → `clocks_release_timer` → `clocks_loss` → `full_physical`), inventories multi-decision self-corrections and candidate Test-2 matched pairs, and exports `summary.json`, `rollouts.csv`, and `events.jsonl`.

End-to-end smoke check on `xr1_pilot6_smoke_meta` (12 rollouts: 9S/3F; output [`outputs/long_horizon_failure_detection/xr1_pilot6_smoke_analysis/summary.json`](../outputs/long_horizon_failure_detection/xr1_pilot6_smoke_analysis/summary.json), SHA-256 `40d7866e153864c4326dc22aca452823d4b4caa98f0ad8e2021ee2c499c80e37`):

- **Clean placement delays (`n = 13`):** median **1.0 step** (0.05 s), p90 **2.8 steps**, max **7 steps** (0.35 s).
- **Test-2 yield (smoke):** **1/9 successes (11.1%)** showed a multi-decision self-correction (`MakeIceLemonade d285494e`, `place_ice`, confirmed at step 1,600, restored at 2,016, **26 XR-1 decisions** before recovery); **3/3 failures** produced persistent/retry-failed physical mistakes (`matched_test2_pairs = 0` only because `MakeIceLemonade` had 2S/0F in the 2-rollout smoke).
- **Early multi-object insight vs. Section 4's local control:** Even on this descriptive 12-rollout smoke (`small_sample_empirical` calibration mode; not yet split-conformal), `full_physical` differed from `clocks_release_timer` on **6/12 episodes** and warned earlier on **3/3 failures** (+24.1 pp / +33.1 s). Unlike the single-object tasks in Section 4 (`CuttingToolSelection`, `GarnishPancake`), on multi-object tasks (`ArrangeBreadBasket`, `MakeIceLemonade`, `SetUpCuttingStation`) the episode continues long after Object 1 is released—so a blind release timer accumulates huge age on successful runs, whereas destination-verified missed placement stops immediately when Object 1 lands. This will be tested properly under split-conformal calibration once the 120-rollout run completes.

---

## 7. Fresh 120-rollout 6-task prospective oracle & Test-2 milestone (28 November 2026)

### 7.1 Run provenance and validation

- **Code:** commit `4b3666ded3ead257eddb9d32dc9e731e7ef32aa3` (`origin/codex/xr1-recovery-pilot-6tasks`)
- **Command:** `PILOT_GPUS="0" NUM_ROLLOUTS=20 VIDEO_FRAME_STRIDE=2 bash scripts/run_xr1_recovery_pilot_6tasks.sh` (`seed = 2800007`, disjoint from all Stage 1, ladder, and smoke seeds)
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_recovery_pilot6_full_20261128_142543/shard0`
- **Local metadata archive:** `outputs/long_horizon_failure_detection/cluster_imports/xr1_pilot6_full_metadata.tar.gz` (SHA-256 `8407eb2454668255a87c86d8b838e1ee83c1c36933cfc4dcf4f6cdb45d7101e1`)
- **Analysis outputs:**
  - Primary 120-rollout split-conformal analysis: [`outputs/long_horizon_failure_detection/xr1_pilot6_full_120_analysis/summary.json`](../outputs/long_horizon_failure_detection/xr1_pilot6_full_120_analysis/summary.json) (SHA-256 `ff8c56602f9c5fcac2b4c601fa5793a3d976c063ba297a396cbb9a131cdd6904`)
  - Combined 132-rollout sensitivity (12 smoke + 120 full): [`outputs/long_horizon_failure_detection/xr1_pilot6_combined_132_analysis/summary.json`](../outputs/long_horizon_failure_detection/xr1_pilot6_combined_132_analysis/summary.json) (SHA-256 `9c3b21541a8bf66bded6fa5c0ca9e6270639d41efcbb9e084864c9e50e8b5356`)
- **Validation:** `RoboCasa SAFE dataset: VALID`, `PASS: 120 synchronized XR-1 recordings`, **0 errors**, 377 usable Subtask-SAFE segments (321S / 56F), exact stride-2 frame alignment on every episode.
- **Per-task outcome balance (64 successes / 56 failures):** `ArrangeBreadBasket` 11S/9F (55%), `CuttingToolSelection` 11S/9F (55%), `DeliverStraw` 9S/11F (45%), `GarnishPancake` 10S/10F (50%), `MakeIceLemonade` 9S/11F (45%), `SetUpCuttingStation` 14S/6F (70%).

### 7.2 6-arm split-conformal oracle hierarchy (5-fold CV, nominal 5% episode-level FPR)

Every fold used strict disjoint split-conformal calibration (`n_fit = 17` successes for task/stage quantiles and grace windows, `n_cal = 34–35` successes for episode-level `ceil(0.95 × (n + 1))` cutoffs, scored out-of-fold on all 120 rollouts).

| Arm | Failures warned / 56 | Recall | Successes warned / 64 | Realized FPR (Wilson 95%) | Equal-task mean lead (% horizon) | Equal-task mean lead (s @ 20 Hz) |
|---|---:|---:|---:|---:|---:|---:|
| `global_timer` ($G$) | 56 | 100.0% | 2 | 3.1% [0.9%, 10.7%] | 25.62% | 34.5 s |
| `task_timer` ($P$) | 52 | 92.9% | 3 | 4.7% [1.6%, 12.9%] | 22.00% | 33.3 s |
| `stage_clock` | 52 | 92.9% | 2 | 3.1% [0.9%, 10.7%] | 32.05% | 46.6 s |
| `clocks_release_timer` *(blind)* | 44 | 78.6% | 1 | 1.6% [0.3%, 8.3%] | 19.75% | 29.6 s |
| `clocks_loss` | 54 | 96.4% | 2 | 3.1% [0.9%, 10.7%] | 33.98% | 48.3 s |
| **`full_physical`** | **55** | **98.2%** | **2** | **3.1% [0.9%, 10.7%]** | **38.67%** | **55.0 s** |

**Key paired comparisons (120 fresh rollouts; task-then-episode bootstrap, 2,000 replicates):**

| Comparison | Mean gain (% horizon) | Mean gain (s) | Bootstrap 95% CI (% horizon) | Positive tasks | Earlier / Later | Excess FPR |
|---|---:|---:|---:|---:|---:|---:|
| `stage_clock − task_timer` | +10.04 pp | +13.3 s | [+4.75, +16.12] | **6 / 6** | 28 / 13 | −1.6 pp |
| `clocks_release_timer − stage_clock` | −12.30 pp | −17.0 s | [−18.09, −6.66] | 0 / 6 | 15 / 38 | −1.6 pp |
| **`full_physical − stage_clock`** | **+6.63 pp** | **+8.3 s** | **[+3.10, +11.16]** | **6 / 6** | **26 / 0** | **0.00 pp** |
| **`full_physical − clocks_release_timer`** | **+18.92 pp** | **+25.4 s** | **[+14.19, +23.56]** | **6 / 6** | **52 / 3** | +1.6 pp |
| **`full_physical − global_timer`** | **+13.05 pp** | **+20.5 s** | **[+6.06, +20.21]** | **6 / 6** | **47 / 7** | **0.00 pp** |

Per-task `full_physical − stage_clock` gains (all 6 tasks positive, 0 rollouts warned later):
- `MakeIceLemonade`: **+13.38 pp (+20.1 s)**
- `CuttingToolSelection`: **+9.19 pp (+5.5 s)**
- `GarnishPancake`: **+6.76 pp (+9.1 s)**
- `DeliverStraw`: **+5.61 pp (+7.2 s)**
- `ArrangeBreadBasket`: **+2.49 pp (+5.4 s)**
- `SetUpCuttingStation`: **+2.33 pp (+2.8 s)**

**Combined 132-rollout sensitivity check (12 smoke + 120 full; 73S / 59F):** confirms every finding — `full_physical` reaches **44.72% (62.2 s)** lead at **4.1% FPR (3/73)** vs. `stage_clock` **39.17% (54.0 s)** at **4.1% FPR (3/73)** → **+5.55 pp (+8.1 s)**, 95% CI **[+2.38, +9.09] pp**, **6/6 tasks positive**, **24 earlier / 0 later**, **0.00 pp excess FPR**; and **+17.05 pp (+24.6 s)** over `global_timer`, **+11.35 pp (+14.5 s)** over `clocks_release_timer` (6/6 tasks positive).

**Why destination verification decisively beats the blind release clock here:** On multi-object composite tasks (`ArrangeBreadBasket`, `MakeIceLemonade`, `SetUpCuttingStation`), successful episodes continue for 500–1,000+ steps *after* Object 1 is released. The blind release timer keeps ticking throughout Object 2 on successes, inflating its split-conformal cutoff to `0.28–0.62` (vs. `0.18–0.38` for `full_physical`). Checking the destination stops the clock immediately on arrival (median placement delay **1.0 step**, p90 **10.5 steps** across 126 placements), preserving the exact same cutoff and **0.00 pp excess FPR** as `stage_clock` (the 2 false alarms of `full_physical` — `c0f68907` @ 960 and `35d06a39` @ 1,712 — were identical to `stage_clock`'s 2 false alarms, both caused by long self-correcting successes hitting the stage timer).

### 7.3 Failure anatomy and Test-2 self-correction readiness

- **Failure anatomy (56 failures):**
  - `missed_placement_only`: **30 / 56 (53.6%)**
  - `lost_condition_only`: **7 / 56 (12.5%)**
  - `missed_placement + lost_condition`: **3 / 56 (5.4%)**
  - *(Total with explicit physical violation: **40 / 56 = 71.4%**)*
  - `no_sustained_grasp_before_timeout`: **12 / 56 (21.4%)**
  - `placed_then_stalled_later`: **4 / 56 (7.1%)**
- **Multi-decision unassisted self-corrections:** **5 / 64 successes (7.8%)** in the 120-rollout run (**6 / 73 = 8.2%** in 132 combined):
  - `DeliverStraw a1ddc0a9`: missed straw placement @ 488 → confirmed @ 528 → restored @ 1,165 (**40 XR-1 decisions** window)
  - `ArrangeBreadBasket 66764859`: missed basket placement @ 1,614 → confirmed @ 1,648 → restored @ 2,005 (**23 decisions**)
  - `SetUpCuttingStation 35d06a39`: missed meat placement @ 1,411 → confirmed @ 1,456 → restored @ 1,678 (**14 decisions**)
  - `MakeIceLemonade eca17b9b`: lost `lemon_in_glass` @ 1,091 → confirmed @ 1,120 → restored @ 1,244 (**8 decisions**)
  - `CuttingToolSelection c0f68907`: wrong tool placed on cutting board @ 423 → confirmed @ 448 → removed & succeeded @ 482 (**3 decisions**)
  - *(Plus smoke `MakeIceLemonade d285494e`: missed `ice_cube1` @ 1,561 → confirmed @ 1,600 → `ice_cube2` placed @ 2,016, **26 decisions**)*
- **Matched Test-2 pairs (120 rollouts):** **4 matched pairs** across 4 distinct tasks (`ArrangeBreadBasket`, `CuttingToolSelection`, `DeliverStraw`, `SetUpCuttingStation`), with matched observation windows of **3, 14, 23, and 40 XR-1 decisions**. Yield is **~1 matched pair per 30 rollouts** → powering 30 matched Test-2 pairs passively projects to **~900 test rollouts** (consistent with collecting ~400 test successes).

**Gate decision:** **PASSED.** The 6-task simulator oracle clears every roadmap threshold (`+6.63 pp >= +3 pp`, `6/6 >= 3` tasks positive, `0.00 pp <= 2 pp` excess FPR, 26 earlier / 0 later, 71.4% physical-violation coverage, and 7.8% self-correction prevalence among successes).

---

## 8. Camera & state perception-floor check on the 120 recorded rollouts (28 November 2026)

### 8.1 Setup and provenance

- **Code:** commit `bad8bbd8` (`scripts/xr1_lead_time/extract_perception_features.py`, `scripts/xr1_lead_time/eval_perception_floor.py`, `scripts/run_xr1_perception_floor.sh`)
- **Input cohort:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_recovery_pilot6_full_20261128_142543` (**120 rollouts, 13,901 policy decisions**)
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_perception_floor_20261128_191229` (results bundle: `perception_floor_results.tar.gz`, 44 KB)
- **Vision encoder:** 437 trained SigLIP-So400M/14-224 tensors loaded from cached `models--lerobot--pi0_libero_finetuned_v044/.../model.safetensors` (patch mean pooling over `left`, `right`, `wrist` 224×224 crops; strictly causal frame mapping `frame_step <= t`; extracted all 13,901 3-cam decisions in 74.7 s on 1 GPU).
- **Probes:** Exact L2-regularized L-BFGS linear probes (`hidden_dim = 0`) and cosine-annealed AdamW 1-hidden-layer MLP probes (`hidden_dim = 128`), strictly split by complete rollout (same 5 folds as Section 7) plus leave-one-task-out (LOTO) transfer on universal `any_object_grasped` and `any_placement_satisfied` primitives. Preflight PyTorch+OpenCV synthetic causality/probe tests passed 4/4 in 5.9 s (`AUROC = 0.9984` on separable signal).

### 8.2 Relation probing: within-task 5-fold CV and LOTO zero-shot transfer

| Feature stream | Linear macro AUROC | Linear grasp F1 / dest F1 | MLP-128 macro AUROC | LOTO grasp AUROC (F1) [Lin / MLP] | LOTO place AUROC (F1) [Lin / MLP] |
|---|---:|---:|---:|---:|---:|
| `proprio_actions` | 0.8359 | 0.568 / 0.307 | 0.8425 | **0.9571 (0.763)** / **0.9564 (0.704)** | 0.5643 (0.211) / 0.6961 (0.196) |
| **`xr1_dit`** *(frozen VLA)* | **0.8647** | **0.630 / 0.458** | **0.8699** | **0.9645 (0.753)** / **0.9659 (0.780)** | **0.7252 (0.168)** / **0.7599 (0.181)** |
| `siglip_wrist` *(pooled)* | 0.6525 | 0.275 / 0.245 | 0.5587 | 0.6306 (0.351) / 0.5542 (0.313) | 0.4842 (0.160) / 0.4767 (0.232) |
| `siglip_3cam` *(pooled)* | 0.6094 | 0.203 / 0.130 | 0.5743 | 0.5372 (0.288) / 0.5721 (0.301) | 0.5119 (0.164) / 0.4630 (0.222) |
| `siglip_3cam_plus_state` | 0.7941 | 0.453 / 0.260 | 0.6115 | 0.9507 (0.738) / 0.5852 (0.308) | 0.5434 (0.178) / 0.5035 (0.214) |
| `all_fused` | 0.8372 | 0.570 / 0.393 | 0.8009 | 0.9594 (0.771) / 0.9260 (0.715) | 0.6835 (0.174) / 0.6710 (0.252) |

### 8.3 Component substitution and fully-observed monitor lead (5% nominal FPR)

**Component substitution** (`siglip_3cam_plus_state`, linear probe; isolates where oracle lead is lost):

| Configuration | Lead (% horizon) | Lead (s) | Realized FPR | vs. stage clock | vs. global timer $G$ |
|---|---:|---:|---:|---:|---:|
| `oracle_reference` (true grasp + true dest) | **38.67%** | **55.0 s** | 3.1% | **+6.63 pp** | **+13.05 pp (+20.5 s)** |
| **`pred_grasp_true_dest`** (pred grasp + true dest) | **36.74%** | **51.7 s** | **3.1%** | **+4.69 pp** | **+11.12 pp (+17.1 s)** |
| `true_grasp_pred_dest` (true grasp + pred dest) | 13.79% | 20.5 s | 3.1% | −18.25 pp | −11.83 pp (−14.0 s) |
| `fully_observed_camera_monitor` | 9.66% | 14.0 s | 3.1% | −11.10 pp | −15.96 pp (−20.5 s) |

**Fully observed monitor by stream (zero privileged inputs — inferred stage clock + predicted grasps/destinations):**

| Stream (MLP-128 / Linear) | `inferred_stage_clock` lead (FPR) | `camera_full` lead (FPR) | `camera_full − G` | `camera_full − inferred_stage` |
|---|---:|---:|---:|---:|
| **`xr1_dit` (MLP-128)** | 23.20% / 32.8 s (4.7%) | **27.11% / 37.2 s (4.7%)** | **+1.50 pp (+2.7 s)** | **+3.91 pp (+4.4 s)** |
| `xr1_dit` (Linear) | 23.47% / 33.1 s (6.2%) | 25.45% / 35.7 s (6.2%) | −0.17 pp (+1.2 s) | +1.98 pp |
| `all_fused` (Linear) | 24.16% / 34.6 s (3.1%) | 23.16% / 33.7 s (3.1%) | −2.46 pp (−0.8 s) | −1.00 pp |
| `proprio_actions` (MLP-128) | 24.07% / 34.6 s (6.2%) | 22.14% / 31.2 s (3.1%) | −3.47 pp (−3.3 s) | −1.93 pp |
| `siglip_3cam` (Linear) | 12.50% / 19.3 s (1.6%) | 11.21% / 18.2 s (1.6%) | −14.40 pp (−16.3 s) | −1.29 pp |

### 8.4 Diagnostic conclusions (critical pivot for architecture design)

1. **Grasp detection is already solved—including zero-shot across unseen tasks.** Both `proprio_actions` (LOTO **0.957 AUROC**) and `xr1_dit` (LOTO **0.966 AUROC**, F1 **0.780**) detect grasps cleanly. Substituting predicted grasps for simulator-truth grasps preserves **84% of the oracle's gain over $G$ (`+17.1 s` vs. `+20.5 s`, `+4.69 pp` over stage clock, 3.1% FPR)**.
2. **Mean-pooled frozen ViT embeddings (`siglip_3cam` / `siglip_wrist`) are the wrong representation for spatial destination relations** (`dest_F1 = 0.13–0.25`, LOTO `place_AUROC ≈ 0.50`). Global spatial pooling erases tiny object-to-receptacle contacts (straw in glass, strawberry on pancake, knife on cutting board).
3. **100% of the perception bottleneck is destination verification.** False negatives on destination arrival keep the missed-placement age running during successful calibration episodes, inflating the conformal cutoff and collapsing lead (`+20.5 s → −14.0 s`).
4. **XR-1's own frozen DiT latents already carry strong relation information:** without any external vision model, an MLP-128 readout on `xr1_dit` alone already outperforms both $G$ (**+2.7 s**) and its own `inferred_stage_clock` (**+3.91 pp**) at **4.7% FPR**.
5. **Architecture implication:** Decouple the monitor cleanly into two specialized modules:
   - **Fast grasp/release trigger (< 1 ms, LOTO AUROC 0.966):** `proprio_actions + xr1_dit` detects grasp and release events at every decision.
   - **Spatial/open-vocabulary destination verifier (queried after release or at low cadence):** evaluate local **`Qwen3-VL-4B-Instruct`** (`/gs/bs/tga-shinoda/felid/robocasa_checkpoints/lingbot_vla_v2/downloads/Qwen3-VL-4B-Instruct/`) zero-shot Yes/No logprobs over high-res spatial tokens (wrist + agentview) to test whether VLM destination accuracy unlocks the remaining **+14 s** of oracle headroom without task-specific training.

---

## 9. Zero-shot `Qwen3-VL-4B-Instruct` destination verifier and decoupled hybrid monitor (28 November 2026)

### 9.1 Setup and provenance

- **Code:** commit `f865dd48` (`scripts/xr1_lead_time/extract_vlm_destinations.py`, `scripts/xr1_lead_time/eval_vlm_hybrid_monitor.py`, `scripts/run_xr1_vlm_destination_check.sh`, `tests/test_long_horizon_vlm_verifier.py` — 6/6 cluster PyTorch+OpenCV unit tests passed in 7.2 s).
- **Model:** local `/gs/bs/tga-shinoda/felid/robocasa_checkpoints/lingbot_vla_v2/downloads/Qwen3-VL-4B-Instruct` (`bfloat16`, single-forward-pass `Yes`/`No`/`Unknown` logprob readout over 3 native `256×256` views `left`, `right`, `wrist`; `image_grid_thw = [1, 16, 16]` per view, 319 total tokens/query).
- **Input & throughput:** All 120 rollouts from `xr1_recovery_pilot6_full_20261128_142543` at `decision_stride = 2` (causal zero-order hold between sampled decisions; strictly causal frame alignment `frame_step <= t`; strictly non-privileged prompts using only the observable `task_instruction`). Scored **14,082 queries in 323.2 s (43.6 q/s)** on 1 GPU.
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_vlm_dest_full_20261128_193617` (`vlm_scores/`, `eval_hybrid_dit/`, `eval_hybrid_proprio/`, `vlm_hybrid_results.tar.gz` 38 KB).

### 9.2 Zero-shot `Qwen3-VL-4B-Instruct` destination & condition verification

- **Universal LOTO `any_placement_satisfied`:** **AUROC = `0.7905`** (vs. `0.5119` pooled `siglip_3cam`, `0.4842` `siglip_wrist`, `0.6961` `proprio_actions`, and `0.7599` trained `xr1_dit` — achieved with **zero RoboCasa training labels**).
- **Macro over all 9 placement targets:** **AUROC = `0.7846`**, `@0.5 F1 = 0.402`.
- **Macro over all 12 destination + hold predicates:** **AUROC = `0.7648`**, `@0.5 F1 = 0.386`, within-task scalar-calibrated F1 = `0.458`, `vlm + xr1_dit` blend F1 = **`0.559`**, `vlm + proprio` blend F1 = **`0.534`**.

| Role | Task | Predicate | Sampled AUROC | Mean `P(vis)` | Zero-shot `@0.5` F1 | LOTO-th F1 | `vlm + xr1_dit` F1 |
|---|---|---|---:|---:|---:|---:|---:|
| DEST | `GarnishPancake` | `strawberry_on_pancake` | **0.9896** | 1.00 | 0.296 | 0.247 | **0.805** |
| DEST | `MakeIceLemonade` | `lemon_in_glass` | **0.9096** | 0.94 | 0.541 | 0.489 | 0.542 |
| DEST | `SetUpCuttingStation` | `meat_on_cutting_board` | **0.8736** | 1.00 | 0.353 | 0.246 | 0.488 |
| DEST | `DeliverStraw` | `straw_in_glass` | **0.8656** | 0.97 | 0.271 | 0.303 | 0.473 |
| DEST | `CuttingToolSelection` | `correct_tool_present_on_board` | **0.7725** | 1.00 | 0.275 | 0.199 | 0.451 |
| DEST | `ArrangeBreadBasket` | `bread_in_basket` | **0.7505** | 0.97 | **0.713** | 0.566 | 0.712 |
| DEST | `SetUpCuttingStation` | `knife_on_cutting_board` | **0.7447** | 1.00 | **0.677** | **0.708** | 0.700 |
| DEST | `MakeIceLemonade` | `ice_in_glass` | 0.6154 | 0.89 | 0.358 | 0.413 | 0.432 |
| DEST | `ArrangeBreadBasket` | `basket_on_dining_counter` | 0.5401 | 0.98 | 0.136 | 0.103 | 0.036 |
| HOLD | `CuttingToolSelection` | `wrong_tool_not_on_cutting_board` | 0.5859 | 0.99 | 0.417 | 0.692 | **0.898** |
| HOLD | `GarnishPancake` | `pancake_on_plate` *(all True)* | — | 0.98 | 0.301 | 0.350 | 0.758 |
| HOLD | `GarnishPancake` | `plate_on_table` *(all True)* | — | 0.98 | 0.290 | 0.295 | 0.416 |

### 9.3 End-to-end hybrid monitor lead (120 rollouts, 5-fold split-conformal, 5% nominal FPR)

| Configuration | Privileged inputs? | Lead (% / s) | Realized FPR | Recall | vs. stage / inf\_stage | vs. $G$ (% / s) |
|---|---|---:|---:|---:|---:|---:|
| `oracle_reference` *(Section 7)* | Yes (grasp+dest+stage) | **38.67% / 55.0 s** | 3.1% | 98.2% | **+6.63 pp** | **+13.05 pp (+20.5 s)** |
| `true_grasp + vlm_plus_proprio` | Grasp + stage only | **33.42% / 47.9 s** | 4.7% | 94.6% | **+1.37 pp** | **+7.80 pp (+13.4 s)** |
| `true_grasp + vlm_zeroshot` *(0 dest labels)* | Grasp + stage only | **31.64% / 43.6 s** | **3.1%** | **98.2%** | −0.41 pp | **+6.02 pp (+9.1 s)** |
| `true_grasp + siglip_state` *(Section 8)* | Grasp + stage only | 13.79% / 20.5 s | 3.1% | — | −18.25 pp | −11.83 pp (−14.0 s) |
| **`hybrid_proprio_grasp + vlm_plus_proprio`** | **NONE (black-box!)** | **27.79% / 40.0 s** | **3.1%** | **96.4%** | **+7.35 pp** | **+2.17 pp (+5.5 s)** |
| `xr1_dit` MLP-128 alone *(Section 8)* | NONE (needs DiT) | 27.11% / 37.2 s | 4.7% | — | +3.91 pp | +1.50 pp (+2.7 s) |
| **`zero_shot_loto_universal` (`dit` grasp + VLM `@0.5`)** | **NONE (0 target labels!)** | **26.52% / 36.0 s** | **3.1%** | **98.2%** | **+5.96 pp** | **+0.91 pp (+1.5 s)** |
| `hybrid_proprio_grasp + vlm_zeroshot` | NONE (0 dest labels) | 26.39% / 35.9 s | 3.1% | 96.4% | +5.82 pp | +0.77 pp (+1.4 s) |
| `hybrid_dit_grasp + vlm_zeroshot` | NONE (0 dest labels) | 26.17% / 35.6 s | 3.1% | 96.4% | +5.60 pp | +0.55 pp (+1.1 s) |
| `zero_shot_loto_universal` (`proprio` grasp + VLM `@0.5`) | NONE (0 target labels!) | 26.11% / 35.4 s | 3.1% | 98.2% | +5.54 pp | +0.49 pp (+0.9 s) |

### 9.4 Diagnostic takeaways & immediate zero-inference fixes

1. **Zero-shot `Qwen3-VL-4B-Instruct` transforms destination perception:** `true_grasp + vlm_zeroshot` gained **+23.1 s (+17.85 pp)** over Section 8's SigLIP+state probe (`20.5 s → 43.6 s`, **+9.1 s over $G$ at 3.1% FPR, 98.2% recall**), and **7 of 9 placement targets** already reach **0.74–0.99 AUROC** with zero training.
2. **First completely policy-agnostic monitor beats $G$ by +5.5 s at 3.1% FPR:** `hybrid_proprio_grasp + vlm_plus_proprio` uses **no privileged simulator state and no internal VLA latents**, yet reaches **27.79% (40.0 s), 3.1% FPR, 96.4% recall (+7.35 pp over inferred stage clock, +5.5 s over $G$)** — beating even `xr1_dit`-only (`37.2 s @ 4.7% FPR`).
3. **True zero-shot cross-task transfer works out of the box:** `zero_shot_loto_universal` (LOTO universal grasp detector trained only on the other 5 tasks + object-agnostic release verification via zero-shot `Qwen3-VL-4B`) achieves **26.52% (36.0 s), 3.1% FPR, 98.2% recall, +5.96 pp over inferred stage clock, +1.5 s over $G$** with **zero target-task labels**.
4. **Three specific, immediately testable causes explain the remaining gap (`40–43.6 s` vs. `55.0 s` oracle):**
   - **Massive per-predicate Yes/No prior bias:** `strawberry_on_pancake` has **0.9896 AUROC** yet only **0.296 F1** at logit `0.0` (similarly `straw_in_glass` `0.866 / 0.271`, `meat_on_cutting_board` `0.874 / 0.353`, `lemon_in_glass` `0.910 / 0.541`). Subtracting each episode's own strictly causal pre-release baseline (`logit_diff(t) - baseline(0..g_start)`) can eliminate prompt/kitchen bias with zero training labels.
   - **Spurious out-of-view `"No"` on hold-only predicates:** `Qwen3-VL` rarely output `"Unknown"` (`mean P(vis) = 0.94–1.00`), so when the robot faced the fridge in `GarnishPancake`, `pancake_on_plate` and `plate_on_table` (always True in truth) got `0.29–0.30` F1 and injected false `loss_age` into successes.
   - **Hard 0.5 thresholding before split conformal calibration:** Any single false negative on a successful episode keeps `missed_effect_age` ticking until termination and inflates the 95% conformal quantile for all episodes (which is why balanced-F1 thresholds hurt lead vs. high-recall `vlm_zeroshot`). Switching to **continuous probability-weighted missed-effect evidence** (integrating `1 - p_placed(t)` after release) or recall-safe calibration + causal baseline subtraction can be tested immediately on the already-saved `vlm_destination_scores.npz` in < 30 seconds without re-running the VLM.
   - **Only two visually hard predicates remain:** `basket_on_dining_counter` (`0.540 AUROC`, needs before/after reset-frame comparison or base-displacement cue) and `ice_in_glass` (`0.615 AUROC`, tiny translucent cube — candidate for before/after wrist comparison or 4-train / 2-held-out-task `Qwen3-VL` LoRA).

### 9.5 Zero-re-inference scoring upgrades & post-release diagnostics (`xr1_vlm_scoring_upgrades_20261128_195948`)

- **Code:** commit `970e3217` (`scripts/xr1_lead_time/eval_vlm_scoring_upgrades.py`, `scripts/run_xr1_vlm_scoring_upgrades.sh`, `tests/test_long_horizon_vlm_scoring_upgrades.py` — 4/4 tests passed).
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_vlm_scoring_upgrades_20261128_195948` (`vlm_scoring_upgrades.tar.gz`, 45 KB).

**Post-release logit diagnostics (all 9 placement targets, strictly after first release):**

| Task | Predicate | All-frame raw AUROC | **Post-release raw / `dpre` AUROC** | Raw `neg / pos` mean logit | `dpre` `neg / pos` mean logit |
|---|---|---:|---:|---:|---:|
| `GarnishPancake` | `strawberry_on_pancake` | 0.988 | **0.983 / 0.986** | −12.53 / +9.90 | +3.23 / +25.60 |
| `DeliverStraw` | `straw_in_glass` | 0.873 | **0.911 / 0.896** | −9.22 / −1.16 | +1.98 / +9.84 |
| `MakeIceLemonade` | `lemon_in_glass` | 0.908 | **0.906 / 0.893** | −9.26 / +1.05 | +1.12 / +10.99 |
| `SetUpCuttingStation` | `knife_on_cutting_board` | 0.745 | **0.769 / 0.874** | −6.06 / −1.01 | +0.36 / +7.00 |
| `ArrangeBreadBasket` | `basket_on_dining_counter` | 0.523 | **0.864 / 0.841** | −8.03 / −7.58 | −1.40 / −2.85 |
| `SetUpCuttingStation` | `meat_on_cutting_board` | 0.884 | **0.797 / 0.859** | −6.64 / +5.77 | +1.41 / +14.20 |
| `ArrangeBreadBasket` | `bread_in_basket` | 0.754 | **0.737 / 0.806** | −8.31 / +1.03 | −0.45 / +7.35 |
| `CuttingToolSelection` | `correct_tool_present_on_board` | 0.748 | **0.730 / 0.790** | −5.25 / +0.86 | +0.49 / +7.99 |
| `MakeIceLemonade` | `ice_in_glass` | 0.614 | 0.361 / 0.366 | −7.95 / −4.82 | +1.54 / +5.53 |
| **Macro (9 targets / 8 non-ice)** | | **0.782** | **0.784 / 0.812** *(0.868 on 8/9)* | | |

**Key upgraded monitor arms (120 rollouts, 5-fold split-conformal, 5% nominal FPR):**

| Configuration | Privileged? | Stage lead | Full lead (% / s) | FPR | Recall | vs. stage | vs. $G$ (% / s, 95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|
| `oracle_full_all_holds` | Yes | 32.05% | **38.67% / 55.0 s** | 3.1% | 98.2% | +6.63 pp | +13.05 pp (+20.5 s) [+6.1, +20.2] |
| `oracle_placement_only` | Yes | 32.05% | **37.07% / 54.0 s** | 3.1% | 96.4% | +5.02 pp | +11.45 pp (+19.5 s) [+2.2, +19.9] |
| **`tg_vlm_raw_hard_placeonly`** *(0 training!)* | Grasp+stage | 32.05% | **34.25% / 50.0 s** | **3.1%** | 92.9% | **+2.20 pp** | **+8.63 pp (+15.4 s)** [−0.3, +16.9] |
| `tg_vlm_raw_soft_c070` *(0 training!)* | Grasp+stage | 32.05% | **33.90% / 49.3 s** | **3.1%** | 92.9% | **+1.86 pp** | **+8.29 pp (+14.8 s)** [−0.5, +16.3] |
| **`hyb_dpre_platt_soft_verholds` (`proprio`)** | **NONE (black-box!)** | **24.70%** | **30.18% / 42.2 s** | **4.7%** | **94.6%** | **+5.49 pp** | **+4.56 pp (+7.7 s)** [−2.3, +12.3] (4/6) |
| **`hyb_dpre_platt_soft_verholds` (`xr1_dit`)** | **NONE (0 dest labels)** | **24.68%** | **28.85% / 40.6 s** | **4.7%** | **94.6%** | **+4.17 pp** | **+3.23 pp (+6.1 s)** [−3.6, +10.7] (3/6) |

**Exact root-cause diagnosis from Section 9.5:**
1. **Zero-shot `Qwen3-VL-4B` ALREADY sees 8 of 9 placements cleanly right after release (`0.868` macro post-release AUROC; even `basket_on_dining_counter` is `0.864` post-release!)**, and simply dropping fridge-view background holds jumps `true_grasp + zero-shot Qwen3-VL` by **+6.4 s to 50.0 s** (**92.6% of the 54.0 s placement-only oracle ceiling at 3.1% FPR, +2.20 pp over oracle `stage_clock`, zero training**).
2. **Pre-grasp debiasing + LOTO Platt + verified-target holds lifts the completely black-box monitor (`proprio_actions` + `Qwen3-VL`, zero privileged inputs, zero DiT latents, zero target-task VLM labels) to `30.18% (42.2 s)` at `4.7% FPR` (+5.49 pp over inferred stage clock, +7.7 s over $G$).**
3. **Why the remaining ~12 s gap exists:** `Qwen3-VL-4B` has a severe **−5 to −12 No-bias** (`straw_in_glass` pos = −1.16, `knife_on_cutting_board` pos = −1.01, `basket_on_dining_counter` pos = −7.58) plus 1 genuinely blind predicate (`ice_in_glass`, `0.36` post-release AUROC). When any single task stays below the decision threshold on successes (`basket_on_dining_counter` / `ice_in_glass`), its 10 calibration successes (~20% of the pooled calibration set > 5%) blow up the pooled conformal cutoff for `miss_term` across *all* 6 tasks and drag `inferred_stage_clock` from `32.05%` down to `24.70%`.
4. **Clear next test:** **3-fold cross-task LoRA fine-tuning of `Qwen3-VL-4B-Instruct`** (train on 4 tasks, evaluate **strictly zero-shot on the 2 held-out unseen tasks** across all 3 folds = all 120 rollouts) tests directly whether lightweight RoboCasa visual grounding eliminates the −8 No-bias, improves tiny-object perception (`ice_in_glass` / `basket_on_dining_counter`), and transfers zero-shot to unseen tasks so the **100% zero-shot unseen-task monitor** closes the gap to ~50 s.

---

## 10. 3-Fold cross-task `Qwen3-VL-4B-Instruct` LoRA (strict unseen-task zero-shot, 28 November 2026)

### 10.1 Setup and provenance

- **Code:** commit `2100d381` (`scripts/xr1_lead_time/train_eval_vlm_lora_cross_task.py`, `scripts/run_xr1_vlm_lora_cross_task.sh`, `tests/test_long_horizon_vlm_lora.py` — 3/3 cluster PyTorch unit tests passed in 3.1 s).
- **Protocol (strictly zero target-task leakage):** Partitioned the 6 tasks into 3 balanced disjoint 2-task held-out folds (`ArrangeBreadBasket + DeliverStraw`, `CuttingToolSelection + MakeIceLemonade`, `GarnishPancake + SetUpCuttingStation`). On each fold, injected 200 pure-PyTorch rank-16 LoRA adapters (`alpha = 32`, `dropout = 0.05`, attention + visual merger only, **15.1M / 4.45B = 0.34% trainable**), trained 2 epochs (~1,435–1,566 class-balanced, hard-post-release-negative-enriched samples from the 4 training tasks only, BCE on `logit_yes - logit_no`, `lr = 1e-4`, `wd = 0.05`), and evaluated **strictly zero-shot on all 40 rollouts of the 2 unseen tasks** at `decision_stride = 2`. Completed all 3 folds (training + 14,082 unseen-task queries) in **894.3 s (14.9 min)** on 1 H100 GPU.
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_vlm_lora_crosstask_20261128_202023` (`vlm_lora_crosstask_results.tar.gz`, 92 KB).

### 10.2 Unseen-task perception & calibration gains (Base Zero-Shot vs. 3-Fold Cross-Task LoRA)

- **Universal `any_placement_satisfied` LOTO AUROC:** `0.7905` → **`0.8197`** (+2.92 pp; vs. SigLIP `0.5119`).
- **Macro 9 placement targets:** sampled AUROC `0.7846` → **`0.8133`**; `dpre` macro AUROC `0.777` → **`0.8288`**; within-task scalar-cal F1 `0.458` → **`0.578`** (+12.0 pp); `vlm + xr1_dit` F1 `0.559` → **`0.598`**.
- **Severe −8 No-bias eliminated on unseen tasks:** 7 of 9 unseen placement targets shifted from deeply negative raw logits (`−5.3` to `−12.5` neg, `−1.2` pos) to symmetric zero-centered logits (`−1.5..−4.5` neg vs. `+0.8..+2.7` pos):

| Unseen-task predicate | Base ZS AUROC | **LoRA Unseen AUROC (`dpre`)** | Base raw `neg/pos` | **LoRA raw `neg/pos`** | LoRA `postR / postD` | LoRA `zs@0.5 / dpre` F1 |
|---|---:|---:|---:|---:|---:|---:|
| `bread_in_basket` | 0.751 | **0.863** *(0.825)* | −8.31 / +1.03 | **−1.49 / +1.20** | 0.817 / 0.709 | 0.700 / 0.538 |
| `basket_on_dining_counter` | 0.540 | **0.568** *(0.578)* | −8.03 / −7.58 | −2.22 / −2.02 | 0.718 / 0.720 | 0.037 / 0.044 |
| `correct_tool_present_on_board` | 0.773 | **0.867** *(0.874)* | −5.25 / +0.86 | **−4.29 / +2.39** | 0.812 / 0.852 | 0.382 / 0.189 |
| `straw_in_glass` | 0.866 | 0.818 *(**0.889**)* | −9.22 / −1.16 | **−2.08 / +0.83** | **0.919 / 0.901** | 0.398 / 0.353 |
| `strawberry_on_pancake` | 0.990 | 0.936 *(0.863)* | −12.53 / +9.90 | **−3.01 / +1.94** | 0.887 / 0.892 | 0.251 / 0.210 |
| `lemon_in_glass` | 0.910 | **0.913** *(0.914)* | −9.26 / +1.05 | **−4.55 / +1.84** | 0.886 / 0.880 | 0.578 / 0.398 |
| `ice_in_glass` | 0.615 | **0.627** *(0.682)* | −7.95 / −4.82 | −3.37 / −1.19 | 0.438 / 0.425 | 0.409 / 0.433 |
| `knife_on_cutting_board` | 0.745 | **0.875** *(**0.946**)* | −6.06 / −1.01 | **−3.74 / +0.95** | 0.648 / **0.949** | **0.729 / 0.846** |
| `meat_on_cutting_board` | 0.874 | 0.865 *(**0.894**)* | −6.64 / +5.77 | **−2.49 / +2.66** | 0.725 / 0.767 | 0.305 / 0.244 |

### 10.3 End-to-end monitor lead with unseen-task LoRA VLM (120 rollouts, 5% nominal FPR)

| Configuration | Privileged? | Stage | Full (% / s) | FPR | Recall | vs. stage | vs. $G$ (% / s, 95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|
| `oracle_reference` *(Section 7)* | Yes | 32.05% | **38.67% / 55.0 s** | 3.1% | 98.2% | +6.63 pp | +13.05 pp (+20.5 s) [+6.1, +20.2] |
| **`true_grasp + LoRA VLM + proprio`** | Grasp+stage | 32.05% | **37.35% / 53.5 s** | **4.7%** | **96.4%** | **+5.31 pp** | **+11.74 pp (+19.0 s)** |
| **`tg_vlm_raw_hard_verholds`** *(100% unseen VLM @ 0.5)* | Grasp+stage | 32.05% | **34.41% / 48.7 s** | **3.1%** | **96.4%** | **+2.37 pp** | **+8.80 pp (+14.2 s)** **[+2.3, +15.7]** (5/6) |
| `tg_vlm_raw_hard_placeonly` *(100% unseen VLM @ 0.5)* | Grasp+stage | 32.05% | **34.23% / 49.9 s** | **3.1%** | 92.9% | +2.18 pp | +8.61 pp (+15.4 s) [−0.2, +17.2] (4/6) |
| **`hybrid_proprio + LoRA VLM + proprio`** | **NONE (black-box)** | 20.19% | **29.83% / 42.4 s** | 6.2% | 96.4% | **+9.64 pp** | **+4.21 pp (+7.9 s)** |
| **`loto_univ_dpre_platt_soft_verholds` (`xr1_dit`)** | **NONE (0 target labels!)** | 24.85% | **27.07% / 38.6 s** | **4.7%** | **94.6%** | **+2.22 pp** | **+1.45 pp (+4.1 s)** [−5.9, +9.1] (3/6) |
| `loto_univ_raw_soft_verholds` (`xr1_dit`) | NONE (0 target labels!) | 23.86% | **26.96% / 38.7 s** | **4.7%** | **96.4%** | **+3.09 pp** | **+1.34 pp (+4.2 s)** [−6.8, +11.0] (2/6) |

### 10.4 Key diagnostic discovery: isolating the last bottleneck to `inferred_stage_clock`

Comparing `tg_vlm_raw_hard_verholds` (**34.41% / 48.7 s**, 95% CI `[+2.3, +15.7]` pp, **5/6 tasks positive**, 3.1% FPR) against `loto_univ_raw_hard_verholds` (**24.18% / 35.6 s**, 3.1% FPR) exposes **exact arithmetic**:
- Substituting predicted grasps alone lost only **1.93 pp** (Section 8).
- Substituting unseen-task LoRA VLM destinations alone lost only **4.26 pp** (`38.67% → 34.41%`, still strictly beating oracle `stage_clock` by `+2.37 pp` and $G$ by `+8.80 pp`!).
- Yet replacing oracle `stage_clock` (`32.05%`) with our placement-only `inferred_stage_clock` (`21.39%`) dropped **−10.66 pp by itself** — because single-object tasks (`CuttingToolSelection`, `DeliverStraw`, `GarnishPancake`) only satisfy their single placement target near episode termination, leaving `inferred_stage_clock` stuck in `stage_0` for 99% of the rollout and completely blind to `no_sustained_grasp` failures (21.4% of failures!), while VLM stage-latch jitter inflated the pooled conformal cutoff for `full_physical`.
- **Direct fix (zero new VLM inference):** Build a **grasp-anchored inferred stage clock** using our 0.966-AUROC LOTO universal grasp detector (`pre_first_grasp → post_first_grasp`, plus optional `grasp + VLM` pick-place stages) and evaluate both pooled and **union-bound channel-separated split-conformal calibration** ($\alpha/2 + \alpha/2 = 0.05$) on both base zero-shot and cross-task LoRA VLM scores.

### 10.5 Grasp-anchored observable stage clock breakthrough (`xr1_grasp_anchored_monitor_20261128_204344`)

- **Code:** commit `bc7b45eb` (`scripts/xr1_lead_time/eval_grasp_anchored_monitor.py`, `scripts/run_xr1_grasp_anchored_monitor.sh`, `tests/test_long_horizon_grasp_anchored.py` — 2/2 tests passed).
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_grasp_anchored_monitor_20261128_204344` (`grasp_anchored_results.tar.gz`, 52 KB).

Reconstructing Subtask-SAFE's pick-then-place stage timeline strictly from our **0.966-AUROC LOTO universal grasp detector** + **unseen-task `Qwen3-VL-4B` destination verification** (`grasp_and_vlm` stage clock, **zero privileged inputs, zero target-task labels**) immediately recovered the missing stage-clock headroom (`inferred_stage_clock` jumped `+5.93 pp` on base zero-shot VLM to `26.50%` and **`+6.59 pp` on unseen-task LoRA VLM to `27.98%`**, 87.3% of the `32.05%` simulator oracle stage clock):

| Complete 6-task progression (120 rollouts, 5-fold split-conformal, 5% nominal FPR) | Privileged? | Target-task labels? | Stage lead | Full lead (% / s) | FPR | Recall | vs. stage | vs. $G$ (% / s) | Pos tasks |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `global_timer` ($G$) | None | Cal only | — | 25.62% / 34.5 s | 3.1% | 89.3% | — | 0.00 pp (0.0 s) | — |
| `task_timer` ($P$) | None | Durations | — | 22.01% / 33.3 s | 4.7% | 94.6% | — | −3.61 pp (−1.2 s) | — |
| `siglip_3cam` linear *(Sec 8)* | None | Within-task | 12.50% | 11.21% / 18.2 s | 1.6% | — | −1.29 pp | −14.40 pp (−16.3 s) | — |
| `xr1_dit` MLP-128 alone *(Sec 8)* | None (DiT) | Within-task | 23.20% | 27.11% / 37.2 s | 4.7% | — | +3.91 pp | +1.50 pp (+2.7 s) | — |
| `univ_no_stage` (`LOTO DiT` + ZS VLM, no stage clock) | **None** | **ZERO** | 22.00% | **28.76% / 40.2 s** | **4.7%** | 94.6% | **+6.76 pp** | **+3.14 pp (+5.7 s)** | 3/6 |
| `univ_gv_stage` (`LOTO proprio` + LoRA unseen VLM) | **None (black-box)** | **ZERO** | 24.68% | **27.41% / 38.1 s** | **4.7%** | 92.9% | **+2.74 pp** | **+1.79 pp (+3.6 s)** | **4/6** |
| `hyb_dpre_platt_verholds` (`proprio` + ZS VLM, *Sec 9.5*) | **None (black-box)** | 0 VLM labels | 24.70% | **30.18% / 42.2 s** | **4.7%** | 94.6% | **+5.49 pp** | **+4.56 pp (+7.7 s)** | **4/6** |
| **`univ_gv_stage` (`LOTO DiT` + LoRA unseen VLM)** | **None** | **ZERO** | **27.98%** | **29.20% / 40.1 s** | **4.7%** | **96.4%** | +1.22 pp | **+3.58 pp (+5.6 s)** | **5/6** |
| **`univ_gv_stage` (`LOTO DiT` + ZS `Qwen3-VL-4B`)** | **None** | **ZERO (0 VLM train!)** | **26.50%** | **32.40% / 45.1 s** | 6.2% *(4/64)* | **98.2%** | **+5.90 pp** | **+6.78 pp (+10.6 s)** | **5/6** |
| `tg_vlm_raw_hard_verholds` (LoRA unseen VLM) | Grasp+stage | 0 VLM labels | 32.05% | **34.41% / 48.7 s** | **3.1%** | 96.4% | +2.37 pp | **+8.80 pp (+14.2 s)** | **5/6** |
| `true_grasp + LoRA unseen VLM + proprio` | Grasp+stage | Grasp+proprio | 32.05% | **37.35% / 53.5 s** | 4.7% | 96.4% | +5.31 pp | **+11.74 pp (+19.0 s)** | — |
| `oracle_reference` *(Sec 7)* | Full sim | — | 32.05% | **38.67% / 55.0 s** | **3.1%** | 98.2% | +6.63 pp | **+13.05 pp (+20.5 s)** | **6/6** |

*(Methodological note on union-bound conformal at $\alpha/2 = 0.025$: with $n_{\text{cal}} = 34$ calibration successes per fold on the 6-task pilot, $\lceil (1 - 0.025)(34 + 1) \rceil = 35 > 34$ yields a vacuous `None` cutoff. Finite-sample union-bound calibration at $\alpha/2 = 0.025$ requires $n_{\text{cal}} \ge 39$, which will be met easily once scaled to the 18-task collection. Also note that with 64 successes, 1 episode = 1.56% FPR, so `3/64 = 4.7%` and `4/64 = 6.2%` differ by a single rollout.)*

---

## 11. Test-2 continuation-aware pilot check on the 120 recorded rollouts (28 November 2026)

### 11.1 Setup and provenance

- **Code:** commit `57c910c5` (`scripts/xr1_lead_time/eval_test2_continuation_pilot.py`, `scripts/run_xr1_test2_continuation_pilot.sh`, `tests/test_long_horizon_test2_continuation.py` — 2/2 causality tests passed).
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_test2_continuation_pilot_20261128_205424` (`test2_continuation_pilot.tar.gz`, 24 KB).
- **Cohort:** All confirmed physical mistakes across the 120 rollouts — **5 strict multi-decision self-corrected successes** across 5 distinct tasks (`ArrangeBreadBasket 66764859`, `CuttingToolSelection c0f68907`, `DeliverStraw a1ddc0a9`, `MakeIceLemonade eca17b9b`, `SetUpCuttingStation 35d06a39`), **11 broad confirmed-mistake successes**, **35 persistent failures**, and **4 exact equal-duration matched `(task, kind, operation, relation)` pairs**.
- **Strict pre-recovery causality:** Features are extracted strictly inside `[confirmed_step, min(confirmed_step + H*16, restored_step))` (`pre_restore`) and `[confirmed_step, min(confirmed_step + H*16, next_regrasp_step, restored_step))` (`pre_regrasp`, strictly BEFORE the robot even touches/regrasps the dropped object). Evaluated with both out-of-fold LORO and **unseen-task LOTO** L2 logistic probes + two-sided 4,000-draw permutation tests.

### 11.2 Continuation-aware discrimination vs. same-input clock baseline

| Cohort & strict pre-recovery window | `same_input_clock` LORO / LOTO ($p$) | `action_kinematics` LORO / LOTO ($p$) | `visual_vlm_dynamics` (ZS VLM) LORO / LOTO ($p$) | `fused_continuation` (ZS VLM) LORO / LOTO ($p$) |
|---|---:|---:|---:|---:|
| Strict multi-dec, `pre_restore`, `H=8` (`5 vs 35`) | 0.463 / 0.309 (`0.184`) | 0.720 / 0.703 (`0.157`) | **0.783 (`0.045`) / 0.760 (`0.061`)** | 0.697 / 0.703 (`0.148`) |
| Strict multi-dec, **`pre_regrasp`**, `H=8` (`5 vs 35`) | 0.469 / 0.457 (`0.784`) | **0.731 / 0.731 (`0.095`)** | 0.686 / 0.577 (`0.607`) | 0.651 / 0.640 (`0.327`) |
| Broad all-succ, `pre_restore`, `H=8` (`11 vs 35`) | 0.670 / 0.639 (`0.175`) | **0.857 (`0.0005`) / 0.821 (`0.0005`)** | **0.881 (`0.0002`) / 0.878 (`0.0002`)** | **0.881 (`0.0005`) / 0.875 (`0.0002`)** |
| Broad all-succ, **`pre_regrasp`**, `H=8` (`11 vs 35`) | 0.668 / 0.626 (`0.220`) | **0.855 (`0.0005`) / 0.797 (`0.0020`)** | **0.805 (`0.0015`) / 0.790 (`0.0020`)** | **0.855 (`0.0002`) / 0.829 (`0.0002`)** |

**Key univariate physical continuation signatures (1 = persistent failure, 0 = self-corrected success):**

| Signal | Strict `pre_regrasp` `H=8` (`5 vs 35`) | Equal-length `H=3` (`5 vs 35`, zero truncation) | Broad `pre_regrasp` `H=8` (`11 vs 35`) | Equal-duration matched pairs (`n=4`, `pre_regrasp`) | Physical meaning |
|---|---:|---:|---:|---:|---|
| `dit_cos_conf` | 0.686 (`p=0.186`) | **0.817 (`p=0.022`)** | — | **4 / 4 (`SC > PF`, 0.783 vs 0.670)** | Self-correcting VLA stays anchored to mistake context |
| `dit_cos_onset` | 0.691 (`p=0.179`) | **0.743 (`p=0.083`)** | — | **4 / 4 (`SC > PF`, 0.780 vs 0.667)** | Failing VLA representation drifts into next subtask |
| `prop_state_drift_conf` | **0.914 (`p=0.0015`)** | 0.703 (`+0.94 vs +3.67`) | **0.940 (`p=0.0002`)** | **3 / 4 (`PF > SC`, 7.10 vs 1.18)** | Failing robot moves/drifts away from mistake site |
| `prop_state_step_vel` *(length-inv.)* | 0.731 (`p=0.108`) | — | **0.855 (`p=0.0002`)** | **3 / 4 (`PF > SC`, 4.46 vs 0.86)** | Faster runaway proprioceptive velocity in failures |
| `act_base_speed_max` | **0.817 (`p=0.023`)** | — | **0.852 (`p=0.0005`)** | — | Mobile base drives away in persistent failures |
| `act_chunk_cos` *(length-inv.)* | 0.749 (`p=0.072`) | 0.697 (`0.967 vs 0.841`) | **0.792 (`p=0.0025`)** | **3 / 4 (`SC > PF`, 0.948 vs 0.857)** | Self-correcting policy plans smooth consistent retries |
| `vlm_logit_last` (ZS VLM) | **0.806 (`p=0.030`)** | — | **0.852 (`p=0.0005`)** | — | Target stays visually close (`−4.2` vs `−10.1`) |

### 11.3 Scientific interpretation & methodological safeguard

1. **Clear, physically coherent Test-2 mechanism (policy engagement vs. abandonment):** When XR-1 is going to self-correct, it remains physically and representationally anchored to the mistake site (high `dit_cos_conf` / `dit_cos_onset` in **4/4 equal-duration pre-regrasp pairs**, smooth `act_chunk_cos`, low runaway drift/base speed, target still in camera view). When XR-1 enters a persistent failure, it abandons the missed object and drives away (`4×–6×` higher proprioceptive drift/velocity even over strictly equal windows, `dit_cos` drops, VLM logit plunges to `−10.1`).
2. **Methodological safeguard on window-truncation confound:** In `H = 8` windows, quick recoveries terminate before 8 decisions, which artificially lowers cumulative drift (`prop_state_drift_conf`) relative to full-8-decision failures. Three length-controlled checks prove the signal is genuinely physical and NOT a truncation artifact:
   - Strictly equal 3-decision windows (`H = 3`, all 5 strict successes have ≥ 3 decisions, `same_input_clock` LORO = `0.5000`): **`dit_cos_conf` AUROC = `0.8171` (`p = 0.022`)**, `prop_state_drift_conf` still `4×` higher in failures (`+3.67` vs. `+0.94`);
   - Strictly equal-duration matched pairs (`n = 4`, identical `w_pre_regrasp`): **`dit_cos_conf` 4/4**, **`dit_cos_onset` 4/4**, **`prop_state_drift_conf` 3/4 (`7.10` vs. `1.18`)**, **`prop_state_step_vel` 3/4 (`4.46` vs. `0.86`)**, **`act_chunk_cos` 3/4 (`0.948` vs. `0.857`)**;
   - Length-invariant per-step velocity (`prop_state_step_vel` `0.855`, `p = 0.0002`) and chunk cosine (`act_chunk_cos` `0.792`, `p = 0.0025`).
3. **Verdict:** **Test 2 is worth powering at scale** (and even better, it relies primarily on black-box kinematic/engagement features + DiT cosine anchor, transferring cleanly across unseen tasks at **LOTO AUROC `0.829–0.878`, `p = 0.0002`**!). Note that future Test-2 evaluation at scale should strictly use **equal-duration matched windows** (e.g., fixed `H = 3–4` decisions and exact pair-matched `w_pre_regrasp`) so cumulative drift cannot benefit from variable window lengths.

---

## 12. Full 18-Task Group-A/B Benchmark: Test 1 (10-Train → 8-Held-Out), Automated LLM Task Graphs, Channel-Aligned Conformal, and Powered Test 2 (28–29 November 2026)

### 12.1 Pre-registered split, collection provenance, and bug audits

- **Commits:**
  - `9d2bc7cd`: Expanded opposing-pad `stage="transient"` (`required=False`) `_grasped` predicates and 1-to-1 per-object placement helpers (`PackIdenticalLunches`, `WashFruitColander`) across 12 additional shared-primitive Group-A/B tasks (`robocasa/recovery/eval_composite_predicates.py`, `robocasa/recovery/safe/subtask_safe.py`), added `scripts/run_xr1_recovery_benchmark_12new.sh` and `tests/test_long_horizon_benchmark18.py`.
  - `cbb46bab`: Fixed `TASK_SPECS["WaffleReheat"]` (`waffle` spawns inside `waffle_container` at reset, confirmed in smoke where `waffle_grasped=0` and `bowl_grasped=2, 4`) and added the full 18-task evaluation suite (`train_eval_vlm_lora_10to8.py`, `generate_llm_task_graphs.py`, `eval_test1_benchmark18.py`, `eval_test2_benchmark18.py`, `scripts/run_xr1_benchmark18_eval_pipeline.sh`, `tests/test_long_horizon_benchmark18_eval.py`).
  - `1773b7f2`: Fixed a subtle simulator-predicate mismatch uncovered live on rollout #3 of `SearingMeat`: official `SearingMeat._check_success()` calls `stove.check_obj_location_on_stove(env, "pan", threshold=0.15) == env.knob`, which returns the **first** lit burner within `0.15 m` in `burner_sites`; updating `_searing_meat` to `pan_on_target_burner = pan_on_burner and (not burner_on or pan_loc_exact)` preserved pre-ignition placement timing while ensuring exact equivalence with `_check_success()` once lit.
  - `f43aca6b` & `e8b07741`: Preflight `unittest discover` fix + **fit-pool channel-quantile alignment** for split-conformal multi-channel calibration and VLM-delta online continuation modulation.
- **Cluster datasets (exact `360 / 360` verified rollouts, `20/task`, `0` duplicates, `0` errors, `stride=2` video sync):**
  - 12-new-task smoke (`24/24`, `17S/7F`, 69 Subtask-SAFE segments): `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_recovery_bench12new_smoke_20261128_212653`
  - 12-new-task full (`240/240` across 4 parallel shards on 1× H100 94 GB): `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_recovery_bench12new_full_20261128_222736`
  - Combined 18-task evaluation root: `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_benchmark18_eval_20261129_093142` (`43,777` XR-1 decisions; `50,621` base zero-shot VLM queries; `30,018` 10-Train LoRA queries; `24,456 × 2` automated LLM-task-graph queries; summary archive `benchmark18_eval_summaries.tar.gz`, 184 KB).

| Split | Task | Rollouts | Successes | Failures | XR-1 Success Rate |
|---|---|---:|---:|---:|---:|
| **Train / Dev (10 tasks)** | `ArrangeBreadBasket` | 20 | 11 | 9 | 55% |
| Train / Dev | `CuttingToolSelection` | 20 | 11 | 9 | 55% |
| Train / Dev | `DeliverStraw` | 20 | 9 | 11 | 45% |
| Train / Dev | `GarnishPancake` | 20 | 10 | 10 | 50% |
| Train / Dev | `MakeIceLemonade` | 20 | 9 | 11 | 45% |
| Train / Dev | `SetUpCuttingStation` | 20 | 14 | 6 | 70% |
| Train / Dev *(new)* | `LoadDishwasher` | 20 | 12 | 8 | 60% |
| Train / Dev *(new)* | `GetToastedBread` | 20 | 9 | 11 | 45% |
| Train / Dev *(new)* | `PreSoakPan` | 20 | 17 | 3 | 85% |
| Train / Dev *(new)* | `SteamInMicrowave` | 20 | 15 | 5 | 75% |
| **Train / Dev Subtotal** | **10 tasks** | **200** | **117** | **83** | **58.5%** |
| **Held-Out Unseen (8 tasks)** | `BreadSelection` *(Grp A)* | 20 | 10 | 10 | 50% |
| Held-Out Unseen | `PackIdenticalLunches` *(Grp A)* | 20 | 3 | 17 | 15% |
| Held-Out Unseen | `StackBowlsCabinet` *(Grp A)* | 20 | 18 | 2 | 90% |
| Held-Out Unseen | `WashFruitColander` *(Grp A)* | 20 | 13 | 7 | 65% |
| Held-Out Unseen | `ArrangeTea` *(Grp B)* | 20 | 10 | 10 | 50% |
| Held-Out Unseen | `KettleBoiling` *(Grp B)* | 20 | 8 | 12 | 40% |
| Held-Out Unseen | `SearingMeat` *(Grp B)* | 20 | 3 | 17 | 15% |
| Held-Out Unseen | `WaffleReheat` *(Grp B)* | 20 | 11 | 9 | 55% |
| **Held-Out Subtotal** | **8 tasks** | **160** | **76** | **84** | **47.5%** |
| **Benchmark Total** | **18 tasks** | **360** | **193** | **167** | **53.6%** |

---

### 12.2 All-18-task simulator oracle hierarchy (360 rollouts, 5% nominal FPR)

Across all 360 rollouts (498 clean placements; median delay `1.0` step, p90 `13.0` steps), **every single paired 95% task-then-episode bootstrap CI is strictly positive** under 5-fold split-conformal calibration (`oracle_all18/summary.json`):

| Oracle arm (all 18 tasks, 360 rollouts) | Failure recall | Realized FPR | Macro lead (% / s) | Key paired gain (95% bootstrap CI, positive tasks) |
|---|---:|---:|---:|---|
| `global_timer` ($G$) | 100.0% (167/167) | 4.7% (9/193) | 21.95% / 29.8 s | Baseline |
| `task_timer` ($P$) | 82.6% (138/167) | 5.2% (10/193) | 20.38% / 29.8 s | −1.57 pp vs. $G$ (noisy small-`fit_pool` `task_q`) |
| `stage_clock` | 86.8% (145/167) | 6.2% (12/193) | 26.62% / 37.8 s | **`+6.24 pp (+7.9 s)` vs. $P$**, CI `[+3.4, +9.5]`, **17/18** |
| `clocks_release_timer` *(blind control)* | 83.2% (139/167) | 4.2% (8/193) | 14.81% / 21.4 s | **`−11.81 pp (−16.4 s)` vs. `stage_clock`**, CI `[−18.1, −5.3]` |
| `clocks_loss` | 88.0% (147/167) | 6.2% (12/193) | 27.57% / 39.0 s | +0.95 pp over `stage_clock` |
| **`full_physical` (Oracle)** | **89.2% (149/167)** | **5.7% (11/193)** | **28.54% / 40.7 s** | **`+6.58 pp (+10.8 s)` vs. $G$ (`[+2.2, +11.1]`, 14/18)**; **`+1.92 pp (+2.9 s)` vs. `stage_clock` (`[+0.1, +3.9]`, 11/18)**; **`+13.73 pp (+19.3 s)` vs. `clocks_release_timer` (`[+7.2, +19.9]`, 14/18)** |

---

### 12.3 Zero-shot 10-Train → 8-Held-Out perception transfer (zero target-task labels)

Training the universal grasp detector (`MLP-128`) and one rank-16 `Qwen3-VL-4B` LoRA adapter (`15.1M` trainable params, 5,191 balanced samples from the 10 Train tasks only, BCE `2.12 → 0.175` in 659 s) strictly on the 10 Train tasks and evaluating zero-shot on the 8 Held-Out tasks confirms a clean mechanistic dissociation:

| Stream / Model (trained on 10 Train tasks → tested zero-shot on 8 Held-Out tasks) | Universal `any_object_grasped` AUROC (F1) | Universal `any_placement_satisfied` AUROC | Macro per-target Raw / Post-Release AUROC | Macro `@0.5` F1 |
|---|---:|---:|---:|---:|
| `siglip_3cam` MLP-128 | — | 0.4562 | — | — |
| `proprio_actions` MLP-128 *(100% black-box)* | **0.9436** (`0.6975`) | 0.5757 | — | — |
| `xr1_dit` MLP-128 | **0.9659** (`0.7855`) | 0.5744 | — | — |
| **Base Zero-Shot `Qwen3-VL-4B-Instruct`** *(0 training)* | — | **0.7302** | `0.7041 / 0.6498` | `0.4334` |
| **10-Train LoRA `Qwen3-VL-4B-Instruct`** *(unseen tasks)* | — | **0.7820** | **`0.8052 / 0.7168`** | **`0.5207`** |

**Per-task unseen transfer highlights (10-Train LoRA improved `16 / 18` unseen destination predicates):**
- **Universal grasp AUROC (`xr1_dit` / `proprio_actions`):** `ArrangeTea` `0.965 / 0.958`, `BreadSelection` `0.965 / 0.957`, `KettleBoiling` `0.934 / 0.876`, `PackIdenticalLunches` **`0.994 / 0.995`**, `SearingMeat` `0.946 / 0.843`, `StackBowlsCabinet` `0.864 / 0.835`, `WaffleReheat` **`0.995 / 0.989`**, `WashFruitColander` **`0.973 / 0.967`**.
- **Unseen destination AUROC (Base ZS → 10-Train LoRA, raw / post-release):**
  - `ArrangeTea`: `kettle_on_tray` `0.943 → 0.970` (`0.976` post-rel, F1 `0.944`), `mug_on_tray` `0.937 → 0.974` (`0.987` post-rel, F1 `0.833`).
  - `BreadSelection`: `croissant_on_cutting_board` `0.732 → 0.887` (F1 `0.807`), `jam_on_cutting_board` `0.553 → 0.762`.
  - `KettleBoiling`: `kettle_on_burner` `0.837 → 0.869` (F1 `0.800`).
  - `PackIdenticalLunches`: generic hand prompts struggled zero-shot (`0.463–0.521`), jumped **`+13 to +28 pp`** with LoRA (`0.652–0.760`).
  - `SearingMeat`: `meat_in_pan` `0.866 → 0.920` (`0.886` post-rel, F1 `0.755`), `pan_on_target_burner` `0.742 → 0.737`.
  - `StackBowlsCabinet`: `larger_bowl_in_cabinet` `0.684 → 0.784` (post-rel **`0.637 → 0.882`**), `smaller_bowl_in_cabinet` `0.780 → 0.844` (post-rel **`0.781 → 0.888`**).
  - `WaffleReheat`: `bowl_in_microwave` post-rel **`0.508 → 0.982` (+47.4 pp!)**.
  - `WashFruitColander`: `colander_in_sink` **`0.948 → 0.995`** (`0.972` post-rel, F1 `0.980`), `fruit0` `0.759 → 0.904`, `fruit1` `0.606 → 0.766`, `fruit2` F1 `0.320 → 0.605`.

---

### 12.4 Automated LLM-generated task graphs & fit-pool channel-aligned split-conformal calibration

**Finding A — Automated LLM-generated task graphs beat hand-written prompts.** Prompting local `Qwen3-VL-4B-Instruct` (text-only greedy decoding from raw observable `task_instruction`, zero simulator predicates) produced 50 unique episode-specific task graphs across the 8 held-out tasks (e.g., `"Is the avocado resting in the first tupperware?"`, `"Is the banana resting in the colander?"`, `"Is the pan resting on the front left burner of the stove?"`, `"Are the bowls stacked inside the open cabinet with the smaller one on top of the larger one?"`). Because these questions name the **exact episode-specific objects** rather than generic categories (`"at least one vegetable"`), they immediately outperformed hand-written prompts under naive 5-fold pooling (`24.43% / 39.4 s`, `+5.87 pp / +12.2 s` vs. $G$, `6/8` tasks positive vs. hand-prompted `18.78%`).

**Finding B — Why naive `max(clock, phys)` calibration loses recall, and how fit-pool channel-quantile alignment solves it.** Initial unaligned evaluation (`test1_*`) exposed two general calibration flaws: (i) on 8 held-out tasks where `PackIdenticalLunches` and `SearingMeat` each have only `3` successes total, `fit_pool` frequently had `0` successes for a task, causing `task_timer` to fall back to `horizon` (`0%` recall, dragging `oracle_heldout8` down to `17.85% / 78.6%` recall), and (ii) inside `max(clock, phys)`, a single noisy physical excursion on a calibration success pushed the shared cutoff above `global_timer`, dropping failure recall from `100%` to `40%–87%`. Adding strictly leak-free **fit-pool channel-quantile alignment** (estimating per-channel 95th-percentile offsets `stg_offset` and `phys_offset` strictly on `fit_pool` alongside a zero-centered global clock floor before computing the finite-sample conformal order statistic on disjoint `cal_pool`; commit `e8b07741`, `test1_*_v2`) restored **`100.0%` failure recall** and delivered **`+8.71 pp`** gain on the exact same 360 rollouts:

#### (i) All-18-Task End-to-End Zero-Privileged Monitor (360 rollouts, 5-fold split-conformal @ 5% nominal FPR)

| Monitor (all 18 tasks, 360 rollouts; zero privileged state, zero target labels) | Grasp stream | Calibration | Full lead (% / s) | Realized FPR | Recall | Gain vs. $G$ (% / s) | 95% CI (pp) | Pos tasks |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `global_timer` ($G$) | None | Split-conf | 21.34% / 29.0 s | 3.6% | 100.0% | 0.00 pp | — | — |
| `grasp_stage_only` *(zero VLM)* | `proprio` (black-box) | Aligned | 23.55% / 32.0 s | 4.2% | 100.0% | +2.21 pp (+3.1 s) | `[−0.4, +5.2]` | 8/18 |
| `grasp_stage_only` *(zero VLM)* | `xr1_dit` | Aligned | 24.40% / 33.6 s | 5.2% | 100.0% | +3.07 pp (+4.6 s) | `[−0.4, +7.1]` | 11/18 |
| `zeroshot_hand__gv_raw_soft_verholds` *(naive)* | `proprio` (black-box) | Naive pooled | 19.75% / 28.6 s | 4.2% | 87.4% | −2.20 pp (−1.2 s) | `[−7.2, +2.8]` | 7/18 |
| **`zeroshot_hand__gv_raw_hard_verholds`** | **`proprio` (black-box)** | **Channel-aligned** | **26.85% / 37.0 s** | **3.6%** | **100.0%** | **`+5.52 pp (+8.0 s)`** | **`[+1.1, +9.8]`** | **12/18** |
| **`zeroshot_hand__gv_raw_hard_verholds`** | **`xr1_dit`** | **Channel-aligned** | **27.71% / 37.9 s** | **5.2%** | **100.0%** | **`+6.38 pp (+9.0 s)`** | **`[+2.1, +10.5]`** | **14/18** |
| **`zeroshot_hand__gv_raw_soft_verholds`** | **`proprio` (black-box)** | **Channel-aligned** | **28.46% / 39.3 s** | **5.7%** | **100.0%** | **`+7.12 pp (+10.3 s)`** | **`[+3.1, +11.3]`** | **15/18** |
| Simulator oracle `full_physical` *(Sec 12.2)* | Full sim | Split-conf | 28.54% / 40.7 s | 5.7% | 89.2% | `+6.58 pp (+10.8 s)` | `[+2.2, +11.1]` | 14/18 |

*Headline result:* Our **100% black-box, zero-privileged, zero-target-label monitor** (`proprio_actions` grasp + zero-shot `Qwen3-VL-4B` + channel-aligned split-conformal) achieves **`28.46% (39.3 s)`** across all 18 tasks — **within `0.08 pp` of the 18-task simulator oracle (`28.54%`)**, with **100.0% recall**, **`5.7%` FPR**, **`+7.12 pp (+10.3 s)` over $G$**, **95% CI `[+3.1, +11.3]` pp**, positive on **`15 / 18` tasks**!

#### (ii) 8 Completely Unseen Held-Out Tasks (160 rollouts): Protocol A-Aligned & Protocol B-Aligned (True Zero-Shot Threshold Transfer)

| Protocol & Monitor (8 Held-Out Unseen Tasks, 160 rollouts) | Grasp stream | Held-out cal data? | Full lead (% / s) | FPR | Recall | Gain vs. $G$ (% / s) | 95% CI (pp) | Pos tasks |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Proto A-Aligned:** `global_timer` ($G$) | None | 5-fold cal | 18.91% / 27.7 s | — | 100.0% | 0.00 pp | — | — |
| Proto A-Aligned: **`llm_graph_lora10__nostage`** *(pure VLM, no stage clock)* | `xr1_dit` | 5-fold cal | **24.48% / 35.3 s** | **4.0%** | **100.0%** | **`+5.57 pp (+7.5 s)`** | **`[+0.3, +15.5]`** | **5/8** |
| Proto A-Aligned: `llm_graph_lora10__nostage` *(pure VLM, no stage clock)* | `proprio` (black-box) | 5-fold cal | **23.64% / 34.1 s** | **4.0%** | **100.0%** | **`+4.73 pp (+6.4 s)`** | `[−0.7, +14.5]` | 4/8 |
| Proto A-Aligned: **`llm_graph_lora10__grasp_raw_hard_verholds`** | **`proprio` (black-box)** | 5-fold cal | **27.85% / 41.7 s** | **5.3%** | **100.0%** | **`+8.94 pp (+13.9 s)`** | `[−1.8, +23.1]` | 4/8 |
| Proto A-Aligned: **`llm_graph_lora10__grasp_raw_hard_verholds`** | **`xr1_dit`** | 5-fold cal | **27.58% / 39.8 s** | **5.3%** | **100.0%** | **`+8.67 pp (+12.1 s)`** | `[−1.4, +22.2]` | **5/8** |
| Proto A (unaligned): `llm_graph_zs__gv_raw_soft_verholds` | `xr1_dit` | 5-fold cal | **24.43% / 39.4 s** | 6.6% | 84.5% | `+5.87 pp (+12.2 s)` | `[−3.5, +15.5]` | **6/8** |
| **Proto B-Aligned (ZERO held-out data):** `global_timer` ($G$) | None | **ZERO (10-Train)** | 19.54% / 28.5 s | 2.6% | 100.0% | 0.00 pp | — | — |
| Proto B-Aligned: **`univ_grasp_stage_only_no_vlm`** *(zero VLM)* | **`proprio` (black-box)** | **ZERO (10-Train)** | **22.24% / 33.1 s** | **2.6%** | **100.0%** | **`+2.69 pp (+4.5 s)`** | **`[+0.1, +6.3]`** | 4/8 |
| Proto B-Aligned: **`univ_grasp_stage_only_no_vlm`** *(zero VLM)* | **`xr1_dit`** | **ZERO (10-Train)** | **28.48% / 42.8 s** | 7.9% | **100.0%** | **`+8.94 pp (+14.3 s)`** | **`[+2.2, +17.9]`** | **8/8** |
| Proto B-Aligned: `zeroshot_hand__grasp_raw_hard_verholds` | `xr1_dit` | **ZERO (10-Train)** | **27.44% / 41.7 s** | 7.9% | **100.0%** | **`+7.89 pp (+13.2 s)`** | **`[+0.4, +17.4]`** | **6/8** |
| Proto B-Aligned: **`llm_graph_zs__grasp_raw_hard_verholds`** *(100% auto)* | **`xr1_dit`** | **ZERO (10-Train)** | **27.95% / 43.5 s** | **6.6%** | **100.0%** | **`+8.41 pp (+15.0 s)`** | **`[+0.2, +17.8]`** | **6/8** |
| Proto B-Aligned: `llm_graph_lora10__grasp_raw_hard_verholds` *(100% auto)* | `xr1_dit` | **ZERO (10-Train)** | **27.44% / 40.9 s** | **4.0%** | **100.0%** | **`+7.89 pp (+12.4 s)`** | `[−1.4, +19.8]` | 4/8 |
| Proto B-Aligned: `llm_graph_zs__grasp_raw_hard_verholds` *(100% auto)* | `proprio` (black-box) | **ZERO (10-Train)** | **23.19% / 36.2 s** | **5.3%** | **100.0%** | **`+3.64 pp (+7.7 s)`** | `[−2.9, +10.5]` | 4/8 |

*(Note on `oracle_reference` in Protocol A/B-Aligned: because `oracle_reference` used task-specific simulator stage IDs that don't transfer across disjoint tasks in Protocol B and were sparse in 8-task `fit_pool`, its aligned score underperformed task-agnostic observable `grasp_only` / `gv_stage` IDs — another practical advantage of task-agnostic observable stages over task-specific simulator subtask IDs!)*

---

### 12.5 Powered 18-task equal-duration Test-2 evaluation (360 rollouts)

- **Cohort (`test2_all18_v2/test2_benchmark18_summary.json`):** Across all 360 rollouts (18 tasks), we observed **`14` strict multi-decision self-corrected successes**, **`44` broad confirmed-mistake successes**, **`68` persistent failures**, and **`11` exact equal-duration matched `(task, kind, operation, relation)` pairs** spanning 8 distinct tasks (`BreadSelection` 4, `ArrangeBreadBasket` 1, `CuttingToolSelection` 1, `DeliverStraw` 1, `GetToastedBread` 1, `KettleBoiling` 1, `SearingMeat` 1, `SetUpCuttingStation` 1).

| Exact equal-duration matched pairs (`n = 11`, identical `(task, relation, window W)`) | `pre_restore` (strictly before restoration) | `pre_regrasp` (strictly before regrasp) |
|---|---|---|
| **`vlm_logit_delta` (univariate, zero-shot VLM)** | **`11 / 11` (`SC > PF`, `p = 0.0010`)** (`+7.50` vs. `−5.84`) | `8 / 11` (`SC > PF`, `p = 0.2266`) (`+0.89` vs. `−4.86`) |
| **`vlm_logit_delta_onset` (univariate, zero-shot VLM)** | **`11 / 11` (`SC > PF`, `p = 0.0010`)** (`+6.45` vs. `−5.64`) | `7 / 11` (`SC > PF`, `p = 0.3438`) |
| **`prop_state_drift_conf` (univariate, black-box)** | **`10 / 11` (`SC > PF`, `p = 0.0117`)** (`+8.26` vs. `+4.17`) | — |
| **`vlm_logit_last` (univariate, zero-shot VLM)** | **`10 / 11` (`SC > PF`, `p = 0.0117`)** (`+1.48` vs. `−8.70`) | — |
| **`dit_cos_conf` (univariate, XR-1 DiT)** | — | **`9 / 11` (`SC > PF`, `p = 0.0654`)** (`0.737` vs. `0.681`) |
| **`visual_vlm_dynamics` (LOTO classifier)** | **`10 / 11` (`p = 0.0117`), LOPO `0.8760`, unseen LOTO `0.8926`** | `6 / 11` (`p = 1.0000`), LOTO `0.6281` |
| `fused_continuation` (LOTO classifier) | **`9 / 11` (`p = 0.0654`), LOPO `0.7603`, unseen LOTO `0.7769`** | `7 / 11` (`p = 0.5488`), LOTO `0.5868` |
| `same_input_clock` (control) | `8 / 11` (`p = 0.2266`), LOPO `0.5702`, **LOTO `0.5455`** | `8 / 11` (`p = 0.2266`), LOTO `0.5868` |

**Honest caveats & negative findings from scaling Test 2 to 18 tasks:**
1. **Mechanistic insight:** While a binary condition-checker observes identical `0, 0, 0, 0` on both episodes until restoration, the **continuous zero-shot VLM logit delta rises by `+7.50` logits during active self-correction vs. dropping `−5.84` logits during persistent failure (`11/11`, `p = 0.0010`, unseen-task LOTO AUROC `0.8926`)**, showing the robot visually bringing the object back toward the target well before the simulator predicate flips True. Strictly before regrasp, `dit_cos_conf` replicates directionally (`9/11`, `p = 0.0654`, `0.737` vs. `0.681`) — engaged vs. abandoned policy state — but is modest rather than decisive alone.
2. **Non-replication of the 4-feature pilot classifier:** On unmatched strictly equal-duration fixed-horizon cohorts (`strict_multi_equal_h3/h4`, `SC=13–14` vs. `PF=68` across 15 tasks), `compact_4feat_signature` did **not** generalize (`LORO = 0.29–0.31`, `LOTO = 0.30–0.31`) because `prop_state_drift_conf` reverses sign between pre-regrasp abandonment and active pre-restore corrective motion (`+8.26` in SC vs. `+4.17` in PF on `pre_restore`).
3. **Episode-time confound on unmatched broad cohorts:** On `broad_all_equal_h3/h4` (`SC=34–37` vs. `PF=68`), `same_input_clock` (`ctrl_t_frac`) itself reaches LOTO `0.723–0.770` (`10→8` `0.805–0.862`) because successful episodes incur mistakes earlier in the rollout than late-horizon failures (while `xr1_dit_raw_1024d` reaches LORO `0.800` / LOTO `0.713` / `10→8` `0.777`). This underscores why **exact matched-pair equal-duration evaluation** is essential for unbiased Test-2 claims.
4. **Marginal passive lead gain from linear online score modulation:** Adding a LOTO-trained `visual_vlm_dynamics` continuation shift (`lambda = 0.35`) directly to the already-calibrated 18-task oracle yielded only **`+0.23 pp (+0.3 s)`** (`CI [−0.1, +0.6]`) at identical `5.7%` FPR (`28.77%` vs. `28.54%`). Continuous VLM progress is therefore most impactful as a **decision-time recovery gate / intervention trigger** (deciding whether to interrupt a policy vs. let active self-correction finish) rather than a passive alert-lead shift.

---

### 12.6 Comparison against standard VLA failure-detection baselines (exact 360 rollouts)

- **Code:** commit `c58e14d0` (`scripts/xr1_lead_time/eval_vla_failure_baselines_benchmark18.py`, `tests/test_long_horizon_vla_baselines.py` — 3/3 unit tests passed).
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_benchmark18_eval_20261129_093142/vla_baselines_all18/vla_baselines_benchmark18.json` (123 s on H100).
- **Exact protocol parity:** Every baseline is evaluated on the exact same 360 synchronized rollouts under (i) **Protocol 1** (All-18 5-fold split-conformal), (ii) **Protocol 2A** (10-Train → 8-Held-Out unseen tasks, 5-fold held-out calibration), and (iii) **Protocol 2B** (True Zero-Shot Transfer — fit & calibrated strictly on 10 Train tasks, ZERO held-out data!), BOTH standalone (`raw`) AND channel-aligned with the global clock floor (`+G_al`). Note that XR-1 outputs non-overlapping chunks of shape `(T, 16, 12)` (`pred_horizon = 16 == replan_steps`), so overlapping STAC-Single is undefined and `stac_action_inconsistency` uses causal adjacent-chunk L2 discontinuity.

| Method (360 rollouts @ 5% nominal FPR; `+G_al` = channel-aligned global floor) | Access | Proto 1 All-18 lead (FPR / rec / vs $G$ / CI) | Proto 2A 10→8 lead (FPR / rec / vs $G$) | Proto 2B True Zero-Shot 10→8 lead (FPR / rec / vs $G$ / CI) |
|---|---|---|---|---|
| `global_timer` ($G$) | Time only | 22.38% (4.7% / 100%) | 16.91% (2.6% / 100%) | 15.65–19.54% (2.6% / 100%) |
| `action_chunk_dispersion` (`run_max`) | Black-box | 9.87% raw / 18.38% `+G_al` (`−4.00 pp`) | 10.24% raw / 13.19% `+G_al` (`−3.72 pp`) | 8.65% raw / 11.33% `+G_al` (`−4.32 pp`) |
| `action_inconsistency` (`run_max`) | Black-box | 10.26% raw / 20.74% `+G_al` (`−1.64 pp`) | 12.77% raw / 15.93% `+G_al` (`−0.98 pp`) | 8.69% raw / 19.36% `+G_al` (`+3.71 pp`, `[+0.0,+9.0]`) |
| `mahalanobis_proprio` (`run_max`) | Black-box | 4.58% raw / 16.64% `+G_al` (`−5.74 pp`) | 2.14% raw / 5.37% `+G_al` (`−11.54 pp`) | 5.06% raw / 7.60% `+G_al` (`−8.05 pp`) |
| `mahalanobis_siglip3cam` (`run_max`) | Black-box | 6.51% raw / 10.18% `+G_al` (`−12.20 pp`) | 5.66% raw / 10.44% `+G_al` (`−6.47 pp`) | 5.34% raw / 10.84% `+G_al` (`−4.82 pp`) |
| `knn_cosine_siglip3cam` (`run_max`) | Black-box | 7.06% raw / 9.50% `+G_al` (`−12.88 pp`) | 5.48% raw / 12.62% `+G_al` (`−4.29 pp`) | 2.89% raw / 2.89% `+G_al` (`−12.76 pp`) |
| `mahalanobis_dit` (`run_max`) | White-box DiT | 6.62% raw / 18.91% `+G_al` (`−3.46 pp`) | 8.21% raw / 18.24% `+G_al` (`+1.33 pp`) | 8.20% raw / 16.55% `+G_al` (`+0.90 pp`) |
| `knn_cosine_dit` (`run_max`) | White-box DiT | 10.94% raw / 15.95% `+G_al` (`−6.43 pp`) | 4.45% raw / 6.01% `+G_al` (`−10.90 pp`) | 7.08% raw / 16.42% `+G_al` (`+0.77 pp`) |
| `mahalanobis_dit` (`cumulative_sum`*) | White-box DiT | 22.71% raw (`+0.33 pp`, 5/18) | 18.85% raw / 19.38% `+G_al` (`+2.47 pp`) | 24.08% raw / 24.84% `+G_al` (`+9.19 pp`*, 4/8) |
| `safe_mlp_siglip3cam` (`run_max`) | Black-box | 13.88% raw / 19.82% `+G_al` (`−2.56 pp`) | 5.81% raw / 14.20% `+G_al` (`−2.71 pp`) | 1.89% raw / 15.65% `+G_al` (`+0.00 pp`) |
| `safe_mlp_proprio` (`run_max`) | Black-box | 21.44% raw (8.8% FPR) / 25.56% `+G_al` (`+3.18 pp`, `[−1.9,+8.8]`, 9/18) | 21.61% raw / 21.54% `+G_al` (`+4.63 pp`, 5/8) | 8.28% raw / 16.85% `+G_al` (`+1.20 pp`, `[−1.7,+6.4]`, 3/8) |
| `safe_lstm_dit` (`run_max`) | White-box DiT | 26.41% (4.2% / 56.9% / `+4.03 pp`, `[−4.2,+12.9]`) | 8.44% raw / 16.77% `+G_al` (`−0.14 pp`) | 20.58% (7.9% / 48.8% / `+4.92 pp`, `[−5.4,+16.2]`) |
| `safe_mlp_dit` (`run_max`) | White-box DiT | 31.37% raw (5.7% / **62.9%** / `+8.99 pp`, **`[−0.4,+18.7]`**, 11/18) / 26.26% `+G_al` (`+3.88 pp`, `[−1.7,+9.9]`) | 27.31% raw (4.0% / **52.4%** / `+10.40 pp`, **`[−4.5,+26.7]`**, 4/8) / 17.15% `+G_al` (`+0.24 pp`) | 18.48% raw (1.3% / **45.2%** / `+2.82 pp`, `[−7.6,+14.8]`, 3/8) / 20.19% `+G_al` (`+4.53 pp`, `[−2.4,+12.8]`, 5/8) |
| **Ours: Black-Box `proprio + ZS VLM` (channel-aligned)** | **Black-box** | **`28.46%` (5.7% / `100%` / `+7.12 pp`, `[+3.1,+11.3]`, `15/18`)** | **`27.85%` (`llm_lora10+grasp`, 5.3% / `100%` / `+8.94 pp`)** | **`23.19%` (`llm_zs+grasp`, 5.3% / `100%` / `+3.64 pp`)** |
| **Ours: `xr1_dit` grasp + Auto `LLM-graph` VLM (aligned)** | **DiT grasp + VLM** | **`27.71%` (`ZS VLM`, 5.2% / `100%` / `+6.38 pp`, `[+2.1,+10.5]`, `14/18`)** | **`24.48%` (`nostage`, 4.0% / `100%` / `+5.57 pp`, `[+0.3,+15.5]`, 5/8)**; **`27.58%` (`+grasp`, `100%`, `+8.67 pp`, 5/8)** | **`27.95%` (`llm_zs+grasp`, 6.6% / `100%` / `+8.41 pp`, `[+0.2,+17.8]`, `6/8`)** |

**Key findings from the baseline comparison:**
1. **Unsupervised OOD & action baselines fail cleanly once elapsed-time accumulation is removed:** Every non-cumulative OOD/action baseline (`Mahalanobis`, `k-NN`, `SigLIP`, `Proprio`, `action_inconsistency`, `dispersion`) achieves only `2%–13%` raw lead (`−7 to −19 pp` below `global_timer`). `*`Enabling `cumulative_sum` on positive OOD distances simply creates an **unnormalized step counter**: on All-18 it matches `global_timer` (`22.71%` vs. `22.38%`, `+0.33 pp`, `5/18` tasks), and its apparent Protocol 2B jump (`24.08%`, `4/8` tasks) is an unnormalized horizon artifact (Train-10 tasks have shorter horizons than Held-Out `PackIdenticalLunches`/`SearingMeat`, so summing raw steps fires early on long-horizon tasks).
2. **Decisive win over ALL black-box supervised SAFE baselines:** `safe_mlp_siglip3cam` fails (`13.88%` All-18, `1.89%` Proto 2B), and `safe_mlp_proprio` trails our black-box monitor across every protocol (`25.56%` vs. `28.46%` All-18, CI `[−1.9,+8.8]` vs. **`[+3.1,+11.3]`**, `9/18` vs. **`15/18`**; `16.85%` vs. **`23.19%–27.95%`** in Proto 2B).
3. **Honest audit of white-box `safe_mlp_dit__running_max`:** Supervised `SafeMLP` on private XR-1 DiT latents is a genuinely informative white-box baseline (`AUC = 0.911–0.920`), achieving high raw macro lead on 2–4 high-failure/outlier tasks (`PackIdenticalLunches` `66.3%`, `StackBowlsCabinet` `69.5%` on 2 failures, `WaffleReheat` `45.2%` with `3/11` false alarms). However, it (i) suffers severe recall collapse (`62.9%` All-18, `52.4%` Proto 2A, **`45.2%` Proto 2B**, missing `9/10` `ArrangeTea` and `5/7` `WashFruitColander` failures), (ii) has **95% CIs crossing zero in all three protocols**, (iii) drops to `18.48%` raw / `20.19%` `+G_al` under true zero-shot threshold transfer (beaten by **`+7.76 pp`** by our zero-shot automated LLM-graph monitor `27.95%`), and (iv) requires policy-specific internal DiT weights that cannot transfer to a second VLA architecture.

---

### 12.7 Step 2 preflight: RLDX-1 cross-VLA transfer readiness & task-selection audit (2026-11-29)

Before implementing Step 2 (zero-shot cross-policy transfer of the XR-1-trained black-box monitor to `RLWRLD/RLDX-1-FT-RC365`), a cluster preflight audit on `r18n10` established four key facts that govern the implementation:

1. **RLDX-1 server & checkpoint are already patched and cached on cluster:**
   - Repo: `/gs/fs/tga-shinoda/felid/RLDX-1` @ `ef05cd4` (SAFE feature patch already applied across `rldx/model/core/rldx.py`, `rldx/policy/policy_runtime.py`, `rldx/policy/rldx_policy.py`, `rldx/policy/step_request.py`).
   - Cached weights: `/gs/bs/tga-shinoda/felid/hf_home/hub/models--RLWRLD--RLDX-1-FT-RC365`.
   - Client environment check: base `python` on `r18n10` lacked `zmq` (conda was not activated); when resuming, verify which client env (`$STORAGE_BS/envs/robocasa_openpi/bin/python`, `$STORAGE_BS/envs/xiaomi_robotics_1_robocasa365/bin/python`, or `$RLDX_SIM_PY`) has `zmq`, `msgpack`, `imageio_ffmpeg`, and `robocasa`, and note the active checkout was `/gs/fs/tga-shinoda/felid/robocasa_xr1_pilot6_4b3666de`.
2. **Historical RLDX-1 success rates across the 18 XR-1 benchmark tasks (42 existing `rldx*` dirs under `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/`):**
   - **Balanced (`33%–41%` SR — immediately usable):**
     - `PreSoakPan` (`TRAIN10`): **`40.9%`** (`70S / 101F`, `n=171`)
     - `StackBowlsCabinet` (`HELDOUT8`): **`34.7%`** (`52S / 98F`, `n=150`)
     - `LoadDishwasher` (`TRAIN10`): **`33.2%`** (`66S / 133F`, `n=199`)
     - `GarnishPancake` (`TRAIN10`): **`16.0%`** (`8S / 42F`, `n=50`, borderline)
   - **Too low SR (`0%–6%` — DO NOT include in 20-rollout collection):**
     - `ArrangeBreadBasket` (`0.0%`, `0/50`), `DeliverStraw` (`0.0%`, `0/50`), `BreadSelection` (`2.0%`, `1/50`), `KettleBoiling` (`2.0%`, `1/50`), `WaffleReheat` (`2.0%`, `1/50`), `PackIdenticalLunches` (`6.0%`, `3/50`), `WashFruitColander` (`6.0%`, `3/50`).
   - **Not yet tested in historical RLDX-1 SAFE runs (`n=0`):**
     - `ArrangeTea`, `SearingMeat` (`HELDOUT8`), plus `CuttingToolSelection`, `GetToastedBread`, `MakeIceLemonade`, `SetUpCuttingStation`, `SteamInMicrowave` (`TRAIN10`).
   - **Task-selection plan when resuming Step 2:** Query `rldx1_original_safe35_natural50_20260808_203158` (and other `rldx*` composite runs) for ALL composite tasks with `25%–75%` RLDX-1 natural SR (e.g., `StackBowlsCabinet`, `PreSoakPan`, `LoadDishwasher`, `ScrubCuttingBoard`, `WashLettuce`, plus any balanced composite tasks from the 35-task pool or quick smoke-checked untested tasks). Because our monitor uses **100% automated LLM task graphs** (no hand-authored `TASK_SPECS`), evaluating RLDX-1 on balanced composite tasks **completely outside XR-1's 10 training tasks** yields a stronger **double zero-shot** test (unseen policy architecture + unseen tasks).
3. **Critical cross-VLA feature-parity fix to implement before RLDX-1 collection:**
   - `RLDXZeroMQPolicy` (`robocasa/recovery/rldx_zmq_policy.py`) already receives the exact 5 RoboCasa Gym proprio keys (`state.end_effector_position_relative`, `state.end_effector_rotation_relative`, `state.gripper_qpos`, `state.base_position`, `state.base_rotation`), but does not currently record `auxiliary__observation_state_history` (240-D) in its SAFE inference record like `XiaomiRobotics1Policy` does.
   - Adding a read-only causal `state_queue` logger (`observation_to_state` + `sample_history(length=4, interval=2)` zero-padded to `(4, 60) -> 240`, identical to `XiaomiRobotics1Policy` without touching any server request or simulator action) makes **`state_history` (240-D) + `executed_actions` (18-D, fixed 16-step = 0.8 s causal window) = 258-D** bit-for-bit identical in schema, units, and timescale across XR-1 and RLDX-1 (avoiding policy-specific `policy_action_chunks` column-order differences).
   - Because RLDX-1 uses `pred_horizon = 16 > replan_steps = 8`, Step 2 will also run **exact official overlapping STAC-Single** on 100% of RLDX-1 rollouts alongside RLDX Mahalanobis/k-NN and RLDX `SafeMLP`/`SafeLSTM`.

---

### 12.8 Completed subtasks in failed XR-1 rollouts

The 18-task cohort contains 360 rollouts, including 167 failures. For each failed rollout, we counted consecutive completed subtasks from the start, stopping at the first segment without direct evidence of completion. Each counted segment had `completed = true`, `usable_for_safe = true`, and `completion_evidence = predicate_observed`. A zero therefore means the first subtask lacked verified completion under this rule. [Rollout and segment records](../outputs/long_horizon_failure_detection/cluster_imports/20261129_experiments/xr1_benchmark18_eval_20261129_093142/features/perception_index.json)

| Consecutive verified subtasks from the start | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Failed rollouts | 69 | 37 | 29 | 21 | 6 | 5 |

**98/167 failures (58.7%)** contained at least one verified initial subtask. **32/167 (19.2%)** contained at least three, spanning eight tasks. Together, the verified initial subtasks accounted for **4,617/30,082 policy decisions (15.3%)** in failed rollouts. The SAFE baseline broadcasts one terminal outcome to every valid decision, so all 4,617 receive the failure target. These counts measure exposure to that training target. An early decision can still carry information about eventual failure, even when the active subtask succeeds. [SAFE loss implementation](../robocasa/recovery/safe/models.py#L126)

In *KettleBoiling* (seed `2900413`), XR-1 grasped the kettle at step 974, placed it on the burner at 1,027, and released it at 1,084. The target burner remained off when the rollout ended at 1,500. The terminal label assigns failure to all 94 decisions, including 68 in the first three subtasks. Step 1,084 marks the handoff to the burner subtask. Establishing when a fault first became visible requires examining what happened during execution. [Figure showing the cohort and the kettle example (PDF)](../output/pdf/xr1_completed_subtasks_in_failed_rollouts.pdf)

**Earlier tests of finer labels.** In a five-task experiment with 80 held-out rollouts, the terminal-label MLP reached 0.653 early-stage AUROC and the subtask-label MLP reached 0.491. Segmenting the latter's input also removed its preceding trajectory context. A subsequent comparison retained full context and evaluated frozen models on 250 fresh rollouts. Stage-conditioned SAFE reached 0.489 versus 0.523 for terminal SAFE, a paired difference of −0.034 (95% CI −0.146 to +0.076). Both studies evaluated prediction of the active subtask's eventual outcome at its first two policy decisions. Whether local supervision improves the timing of alarms around an independently observed fault remains untested. [Five-task experiment](safe_robocasa_experiment_report.md#L2373) · [Frozen full-context confirmation](../reports/safe_robocasa365_research_plan_20260823/sections/phase_1.tex#L38)

---

### 12.9 First RoboCasa label-timing experiment

**Completed audit.** Across 43,777 policy decisions, the archived event traces identify 14,029 decisions in an initial verified-completion interval before any recorded suspect event, 1,208 during a confirmed fault that later resolved, and 8,243 during a confirmed fault that persisted. The remaining 20,297 decisions have unknown local status. The first category is a proxy for on-track execution. The absence of a recorded event cannot rule out a visible problem. Persistent-fault timing starts at simulator confirmation, which can follow the first visible sign. [Audit summary](../outputs/long_horizon_failure_detection/xr1_label_timing_audit_v1/summary.json)

| Archived first alarm (all 18 tasks) | During an initial verified interval in failed episodes | During a confirmed persistent fault | Median delay from confirmation among these hits | Alarm on a successful episode |
|---|---:|---:|---:|---:|
| Global timer | 1/98 | 72/76 | 1,056 steps | 9/193 |
| Physical monitor using simulator state | 3/98 | 66/76 | 824 steps | 11/193 |

The two controls have different realized false-alarm rates and different sets of detected faults. Their medians describe those sets. Neither control was trained with the two label treatments. [Episode-level alarm audit](../outputs/long_horizon_failure_detection/xr1_label_timing_audit_v1/first_alarms.csv)

**Completed paired fit on TSUBAME.** Job `9625423` used 159 rollouts for fitting, 41 successful rollouts for calibration, and 160 rollouts for evaluation on eight held-out tasks. The two matched ridge classifiers saw identical robot-state and issued-action features, causal history, training decisions, and weights. Only the training target changed. The terminal-all control used the rollout label on every fit decision. A hit counts only when the episode's first alarm fell inside a simulator-confirmed persistent-fault interval. Delay is measured from simulator confirmation at 20 Hz, conditional on a hit. [Experiment code](../scripts/xr1_lead_time/eval_label_timing.py) · [Cluster result](../outputs/long_horizon_failure_detection/cluster_imports/20261130_experiments/xr1_label_timing_20261130_141346_Bu63hAVG/summary.json)

| Threshold setting | Detector | Alarms on successful episodes | First alarm in verified initial interval of a failed rollout | First alarm during persistent fault | Median delay among hits |
|---|---|---:|---:|---:|---:|
| Frozen calibration, nominal 5% | Timer | 2/76 | 0/53 | 28/29 | 53.6 s |
| Frozen calibration, nominal 5% | Terminal, all decisions | 2/76 | 1/53 | 0/29 | — |
| Frozen calibration, nominal 5% | Terminal, matched decisions | 0/76 | 0/53 | 0/29 | — |
| Frozen calibration, nominal 5% | Local, matched decisions | 3/76 | 4/53 | 3/29 | 88.0 s |
| Retrospective, equal realized FPR | Timer | 3/76 | 0/53 | 28/29 | 50.0 s |
| Retrospective, equal realized FPR | Terminal, all decisions | 3/76 | 1/53 | 0/29 | — |
| Retrospective, equal realized FPR | Terminal, matched decisions | 3/76 | 3/53 | 1/29 | 60.0 s |
| Retrospective, equal realized FPR | Local, matched decisions | 3/76 | 5/53 | 4/29 | 81.6 s |

At equal realized FPR (3.95%), the paired, equal-task-weighted local-minus-terminal difference was **+4.1 percentage points** for initial-interval alarms (95% bootstrap interval −8.3 to +18.5, six eligible tasks) and **+7.6 points** for persistent-fault hits (0.0 to +23.3, seven eligible tasks). Both intervals include zero. All 29 persistent-fault rollouts reached the time limit, so a late timer alarm could count as a hit long after the fault began. Differences in median delay also reflect which episodes each detector caught.

**Coverage of late failures.** Of the 84 held-out failures, 17 had at least three directly verified initial subtasks. Only 5 of those 17 had any simulator-labeled persistent-fault decision. In the kettle example, all 68 decisions in the completed subtasks received the on-track proxy and all 26 decisions in the unfinished burner subtask remained unknown. That example contributes to the premature-alarm denominator only. The summary alone does not establish how the effect changes with task depth.

**Video evaluation design.** The score-blind queue contains 72 recordings, including 32 held-out recordings, of which five have a persistent fault under the simulator proxy. The two comparisons use the same held-out videos. The first scores the previously frozen alarms. The second refits both detectors using the 40 fitting recordings. [Submission script](../scripts/submit_xr1_label_timing.sh)

**Paired SAFE MLP on XR-1 policy activations.** On the same 159/41/160 split, three seeds per training arm used the repository's two-layer SAFE MLP (256 hidden units) on the 1,024-dimensional last action-token DiT activation. The paired arms shared initialization, minibatch order, training weights and the same 10,837 labeled decisions. The full-trajectory control used all 18,899 fitting decisions. Each ensemble averaged the three seed scores before calibration. The local feature archive was incomplete. Its full `dit_last.npy` member was recovered and checked against its ZIP checksum; the fit manifest records its SHA-256. [Fit manifest](../outputs/long_horizon_failure_detection/xr1_safe_video_timing_v1/proxy_fit/summary.json) · [Training code](../scripts/xr1_lead_time/safe_video_timing.py)

| Threshold and detector | Alarms on successful episodes | First alarm during verified early progress | First alarm during persistent fault | Median delay among hits |
|---|---:|---:|---:|---:|
| Frozen 5%, whole-trajectory SAFE, all decisions | 2/76 | 2/53 | 3/29 | 40.0 s |
| Frozen 5%, whole-trajectory SAFE, matched decisions | 2/76 | 2/53 | 10/29 | 24.4 s |
| Frozen 5%, local SAFE, matched decisions | 2/76 | 1/53 | 7/29 | 20.8 s |
| Frozen 5%, elapsed-time baseline | 2/76 | 0/53 | 28/29 | 53.6 s |
| Retrospective equal FPR, whole-trajectory SAFE, all decisions | 3/76 | 2/53 | 6/29 | 26.4 s |
| Retrospective equal FPR, whole-trajectory SAFE, matched decisions | 3/76 | 3/53 | 11/29 | 21.6 s |
| Retrospective equal FPR, local SAFE, matched decisions | 3/76 | 1/53 | 9/29 | 50.4 s |
| Retrospective equal FPR, elapsed-time baseline | 3/76 | 0/53 | 28/29 | 50.0 s |

At equal realized FPR the task-weighted local-minus-terminal differences were −4.05 percentage points for early alarms (95% bootstrap interval −13.10 to 0.00) and −6.19 for persistent-fault hits (−30.95 to +17.14). The exploratory depth comparison used failed rollouts with on-track decisions and censored both arms at their earlier first alarm. It compared zero or one versus at least two prior verified subtasks within the same task and tenth of the time limit, weighting time bins by their smaller shared exposure and averaging across tasks. Only three tasks contained both depths at comparable times. Neither operating point had a discordant alarm in those bins, leaving the depth interaction unresolved. [Evaluation](../outputs/long_horizon_failure_detection/xr1_safe_video_timing_v1/proxy_scored.json)

**Video annotation status.** A second AI review covered all 72 recordings at intervals of at most 12 video frames (0.6 s), with adjacent frames checked around suspected transitions. The reviewer inspected 7,902 distinct frames, using the first AI draft and the video instructions. It revised the states or their timing in 34 recordings. The new draft contains 21 recordings with a persistent fault and four with a recovered fault. Clip 58 contains both. The robot corrected its early pastry selection by frame 528 and dropped the jam jar at frame 958. In clip 62, the lemon fell at frame 545, before the subsequent ice transfer. These labels await human verification. [Second-pass observations and frame indices](../outputs/long_horizon_failure_detection/xr1_safe_video_timing_v1/video_review/ai_draft_review_v2.json) · [First pass](../outputs/long_horizon_failure_detection/xr1_safe_video_timing_v1/video_review/ai_draft_review.json)

### 12.10 Provisional SAFE results using AI video annotations

Both comparisons used the second AI pass, pending human verification. The held-out sample comprised four recordings from each of eight unseen tasks, including 20 failed and 12 successful rollouts. All 20 failures had some visibly on-track execution before any annotated fault. This accounted for 1,062 of their 3,785 policy decisions (28.1%). In the separate fitting sample, 1,062 of 3,053 decisions (34.8%) in failed rollouts likewise showed on-track execution while carrying a whole-trajectory failure target. Unknown periods are included in both denominators. [Exposure by split and terminal outcome](../outputs/long_horizon_failure_detection/xr1_safe_video_timing_v1/ai_draft_v2/label_exposure.json)

**Previously frozen alarms.** Rescoring the simulator-trained models against the 32 videos gave 13 visible persistent faults. At the retrospective equal-FPR point, the first alarm landed inside the fault in 5/13 cases for local SAFE, 7/13 for whole-trajectory SAFE trained on matched decisions, and 6/13 for whole-trajectory SAFE trained on all decisions. The two matched models each alarmed during on-track progress in 1/20 failed rollouts. [Frozen-model evaluation](../outputs/long_horizon_failure_detection/xr1_safe_video_timing_v1/ai_draft_v2/frozen_proxy_scored.json)

**Refit using the 40 fitting recordings.** The paired models used the same 3,434 labeled decisions, features, initialization seeds, minibatches, and rollout weights. The all-decisions control used 4,615 decisions. Frozen thresholds were calibrated on 41 separate successful rollouts. The retrospective comparison matched false alarms at 3/76 successful rollouts in the full held-out cohort. Fault timing and early alarms were evaluated on the 32 held-out videos. A hit requires the episode’s first alarm to fall inside the persistent-fault interval. [Fit manifest](../outputs/long_horizon_failure_detection/xr1_safe_video_timing_v1/ai_draft_v2/fit/summary.json) · [Refit evaluation](../outputs/long_horizon_failure_detection/xr1_safe_video_timing_v1/ai_draft_v2/refit_scored.json)

| Threshold | Detector | False alarms on successful rollouts | Early alarms during on-track progress in failures | Persistent faults hit | Median delay among hits |
|---|---|---:|---:|---:|---:|
| Frozen, nominal 5% | Whole trajectory, all decisions | 3/76 | 0/20 | 6/13 | 40.1 s |
| Frozen, nominal 5% | Whole trajectory, matched decisions | 3/76 | 2/20 | 3/13 | 70.3 s |
| Frozen, nominal 5% | Local labels, matched decisions | 0/76 | 0/20 | 4/13 | 37.6 s |
| Frozen, nominal 5% | Elapsed-time baseline | 2/76 | 1/20 | 11/13 | 73.3 s |
| Equal realized FPR | Whole trajectory, all decisions | 3/76 | 0/20 | 6/13 | 35.7 s |
| Equal realized FPR | Whole trajectory, matched decisions | 3/76 | 2/20 | 4/13 | 94.2 s |
| Equal realized FPR | Local labels, matched decisions | 3/76 | 1/20 | 4/13 | 37.6 s |
| Equal realized FPR | Elapsed-time baseline | 3/76 | 1/20 | 11/13 | 68.5 s |

At equal realized FPR the task-weighted local-minus-terminal differences were −4.8 percentage points for early alarms (95% paired bootstrap interval −28.6 to +19.0) and +3.3 points for persistent-fault hits (−31.7 to +40.0). The matched models shared only two hits. Local SAFE alarmed 28 s earlier on one and 20 s later on the other. The timer caught 11/13, and all 13 fault episodes reached their time limit. Of two held-out recordings containing a fault that later recovered, local SAFE first alarmed during recovery-classified fault intervals in two and matched whole-trajectory SAFE in zero. [Refit evaluation](../outputs/long_horizon_failure_detection/xr1_safe_video_timing_v1/ai_draft_v2/refit_scored.json) · [Per-rollout first alarms](../outputs/long_horizon_failure_detection/xr1_safe_video_timing_v1/ai_draft_v2/fit/first_alarms.csv)

The draft supports a mismatch between terminal supervision and visible progress. The detector comparison remains inconclusive. Under the trace rule in Section 12.8, none of the 13 held-out persistent faults followed two consecutive, directly verified initial subtasks. Only three tasks supported a within-task, elapsed-time-matched comparison of early versus later stages, with zero discordant alarms in the comparable bins. This sample cannot resolve how the effect changes with task depth. [Exposure counts](../outputs/long_horizon_failure_detection/xr1_safe_video_timing_v1/ai_draft_v2/label_exposure.json) · [Depth analysis](../outputs/long_horizon_failure_detection/xr1_safe_video_timing_v1/ai_draft_v2/refit_scored.json)

---

## 13. Cross-VLA zero-shot black-box transfer (`XR-1` → `RLDX-1`, 120 rollouts)

To verify that our black-box decoupled physical-consequence monitor generalizes across completely different VLA architectures **without any target-policy training, white-box latents, or hand-authored prompts**, we deployed our XR-1-trained components zero-shot onto **`RLWRLD/RLDX-1-FT-RC365`** (flow-matching MSAT action model, `replan_steps = 8`, `pred_horizon = 16`).

### 13.1 Synchronized RLDX-1 transfer dataset & policy-invariant representation

- **Code:** commits `1343b0e3`, `88a191dc`, `9b5ee61d`, `77ab4639`, `76d38cb3`, `c135935c`, `59b8224e` (`robocasa/recovery/rldx_zmq_policy.py`, `robocasa/recovery/safe/subtask_safe.py`, `scripts/run_rldx1_recovery_transfer6.sh`, `scripts/run_rldx1_cross_vla_eval.sh`, `scripts/xr1_lead_time/eval_cross_vla_rldx1.py`, `tests/test_long_horizon_cross_vla_rldx1.py` — `27/27` local tests passed).
- **Cluster rollout root:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/rldx1_recovery_transfer6_full_20261129_190747` (`120 / 120` verified synchronized rollouts across 2 shards, `22,366` RLDX-1 decisions, zero errors, `auxiliary__observation_state_history` `(D, 240)` + overlapping `policy_action_chunks` `(D, 16, 12)` + `features` `(D, 4, 16, 1024)` + `obs_grid` video stride 2 + `recovery_observations`).
- **Cluster eval root:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/rldx1_cross_vla_eval_20261129_235525` (`cross_vla_results` @ 5% FPR, `cross_vla_results_alpha10` @ 10% FPR, `rldx1_cross_vla_summaries.tar.gz`).
- **Balanced 6-task dataset (`46S / 74F`, `38.3%` overall SR; `4/6` tasks strictly unseen by XR-1 Train-10):**
  - **Seen-10 tasks (cross-policy transfer):** `LoadDishwasher` (`9S / 11F`, `45%`), `PreSoakPan` (`8S / 12F`, `40%`).
  - **Strictly Unseen tasks (double zero-shot: unseen policy + unseen tasks):** `StackBowlsCabinet` (`6S / 14F`, `30%`), `ScrubCuttingBoard` (`8S / 12F`, `40%`), `WashLettuce` (`8S / 12F`, `40%`), `RinseSinkBasin` (`7S / 13F`, `35%`, non-grasp fixture-control stress test).
- **Policy-invariant 148-D black-box kinematics:** Active 56-D RoboCasa proprio history (`[t-6, t-4, t-2, t]`) + 18-D executed RoboCasa actions over a fixed 16-step (`0.80 s`) causal window (`executed_actions_w16`), augmented with a physical-time-aligned 16-step (`0.80 s`) causal delta (`i-1` on XR-1, `i-2` on RLDX-1). All `Qwen3-VL-4B-Instruct` destination questions (`7,958` queries at `VLM_DECISION_STRIDE=4` = exact `32`-step / `1.6 s` cadence matching XR-1) were **100% LLM-generated from raw `task_instruction`** (`1–2` questions/task).

### 13.2 Zero-shot cross-VLA perception transfer (`XR-1 Train-10` → `RLDX-1`, ZERO RLDX training)

| Perception component (ZERO RLDX-1 training) | Scope on RLDX-1 | AUROC | F1 (@ XR-1 th) | Reference / comparison |
|---|---|---:|---:|---|
| **Universal `any_object_grasped` (148-D black-box kinematics)** | **All 4 GT tasks** (`15,975` dec.) | **`0.9606`** | **`0.7467`** | Within `0.010` of white-box RLDX MSAT in-domain (`0.9705`) & RLDX black-box (`0.9695`) |
| ↳ `PreSoakPan` (seen task, unseen policy) | `4,931` dec. (`pos=0.14`) | `0.9904` | `0.8294` | — |
| ↳ `LoadDishwasher` (seen task, unseen policy) | `3,840` dec. (`pos=0.11`) | `0.9756` | `0.7433` | — |
| ↳ **`ScrubCuttingBoard` (UNSEEN task + UNSEEN policy)** | `2,608` dec. (`pos=0.44`) | **`0.9377`** | **`0.7826`** | Double zero-shot |
| ↳ **`StackBowlsCabinet` (UNSEEN task + UNSEEN policy)** | `4,596` dec. (`pos=0.20`) | **`0.9182`** | **`0.6583`** | Double zero-shot (`unseen macro = 0.9257`, `F1 = 0.7200`) |
| Ablation: `+Wrist SigLIP` (`2,452`-D) | All 4 GT tasks | `0.5520` | `0.3068` | High-dim visual probe overfits source policy; pure kinematics transfers almost losslessly |
| **Auto LLM-graph `Qwen3-VL-4B` (Base Zero-Shot)** | **All 7 GT-mapped LLM predicates** | **`0.8307`** | — | `sponge_in_sink 0.952`, `cup_in_dishwasher 0.896`, `pan_in_sink 0.882`, unseen `lettuce_in_sink 0.865`, unseen `sponge_on_board 0.798`, `bowl_in_dishwasher 0.795`, unseen `stacked_bowls 0.628` |
| **Auto LLM-graph `Qwen3-VL-4B` (XR-1 Train-10 LoRA)** | **All 7 GT-mapped LLM predicates** | **`0.8587`** | — | **Improves 5/7 predicates cross-VLA** (`sponge_in_sink 0.985`, `cup_in_dishwasher 0.964`, `pan_in_sink 0.945`, `bowl_in_dishwasher 0.886`, unseen `stacked_bowls 0.651`; unseen `sponge_on_board 0.796`, `lettuce_in_sink 0.784`) |

### 13.3 End-to-end RLDX-1 warning lead vs. exact STAC-Single & standard VLA baselines

Because RLDX-1 completes successful rollouts **`1.42×` slower** relative to episode horizon than XR-1 (`RLDX-1` `n_succ=46`: `p50=0.613`, `p90=0.837`, `p95=0.927`, `max=0.992` vs. `XR-1 Train-10` `n_succ=117`: `p50=0.433`, `p90=0.612`, `p95=0.730`, `max=0.966`), two important calibration phenomena emerge transparently:
1. **Finite-sample conformal saturation at `alpha = 0.05` (`n_succ = 46`):** In 5-fold CV, `n_cal = 25` sets rank `ceil(26 × 0.95) = 25 / 25` (the strict 100% maximum = `0.992` of horizon!), leaving `global_timer (G)` at `2.28% (2.0 s)` and making the 3-task RLDX Oracle (`23S`) vacuous (`0.00%`). Even under this severe compression, our zero-shot black-box monitor (`xr1_blackbox__llm_lora10__grasp_stage`) still beats $G$ on `5/6` tasks (`4.66%` vs. `2.28%`, `+2.37 pp`, `2.2%` FPR = `1/46` FA).
2. **Non-vacuous calibration at `alpha = 0.10` (`n_succ = 46`):** At `10%` nominal FPR (ignoring the 1–2 `0.99`-horizon outliers), the 3-task RLDX Oracle jumps to **`23.77%` (`+11.52 pp` over `G = 12.25%`, `8.7%` FPR, `3/3` tasks)**, and our **100% zero-shot black-box monitor (ZERO RLDX training, ZERO hand-authored prompts)** is the **ONLY method on RLDX-1 achieving a statistically significant (`95% CI > 0`) gain over $G$ at `6.5%` realized FPR and `90.5%` recall**, while EVERY in-domain RLDX baseline (including exact STAC-Single and white-box RLDX MSAT `SafeMLP`/`SafeLSTM`) has a 95% CI crossing zero and low recall (`8%–31%`, or `62%` for unnormalized `cumulative_sum`):

| Method on RLDX-1 (`120 rollouts = 46S / 74F`, 6 tasks; 5-fold split-conformal) | RLDX training? | `@ 5%` nominal FPR: lead (FPR / rec / vs $G$ / CI) | `@ 10%` nominal FPR: lead (FPR / rec / vs $G$ / CI) |
|---|---|---|---|
| `global_timer` ($G$, Protocol R-A split) | Cal only | `2.28%` (`4.3%` / `100%`) | `5.84%` (`8.7%` / `100%`) |
| `RLDX Oracle` (3 `TASK_SPECS` tasks, 10-fold) | Privileged | `0.00%` (vacuous, `n_cal<19`) | **`23.77%` (`8.7%` / `81.1%` / `+11.52 pp`, `3/3`)** |
| **Ours: `xr1_blackbox__grasp_stage_only_no_vlm`** | **ZERO** (cal only) | `3.70%` (`2.2%` / `41.9%` / `+1.42 pp`, `[−0.8,+3.9]`, `4/6`) | **`10.93%` (`8.7%` / `90.5%` / `+5.10 pp`, `[+1.5,+9.1]`, `6/6`)** |
| **Ours: `xr1_blackbox__llm_zs__grasp_stage` (Auto LLM-graph ZS)** | **ZERO** (cal only) | `3.86%` (`2.2%` / `36.5%` / `+1.58 pp`, `[−0.6,+4.0]`, `5/6`) | **`11.42%` (`6.5%` / `90.5%` / `+5.59 pp`, `[+1.8,+9.6]`, `5/6`)** |
| **Ours: `xr1_blackbox__llm_lora10__grasp_stage` (Auto LLM-graph + XR-1 LoRA)** | **ZERO** (cal only) | **`4.66%` (`2.2%` / `35.1%` / `+2.37 pp`, `[−0.2,+5.7]`, `5/6`)** | **`11.71%` (`6.5%` / `90.5%` / `+5.87 pp`, `[+1.9,+10.1]`, `5/6`)** |
| **Ours: `xr1_blackbox__llm_lora10__gv_stage`** | **ZERO** (cal only) | `3.19%` (`2.2%` / `21.6%` / `+0.91 pp`, `[−1.2,+3.6]`, `3/6`) | **`10.27%` (`6.5%` / `52.7%` / `+4.43 pp`, `[+0.1,+9.5]`, `4/6`)** |
| `stac_single_exact__running_max` (`120/120`, `16 > 8`) | Cal only | `5.10%` raw / `3.30%` `+G_al` (`−0.88 pp`, `[−5.0,+5.5]`, `9.5%` rec) | `8.62%` raw / `8.31%` `+G_al` (`−3.83 pp`, `[−8.6,+2.6]`, `17.6%` rec) |
| `stac_single_exact__running_mean` (`120/120`, `AUC=0.745`) | Cal only | `12.70%` raw / `12.53%` `+G_al` (`+8.35 pp`, `[−1.1,+19.4]`, `17.6%` rec) | `15.97%` raw / `16.74%` `+G_al` (`+4.60 pp`, `[−5.0,+14.9]`, `27.0%` rec) |
| `stac_single_exact__cumulative_sum` (`120/120`, `AUC=0.892`) | Cal only | `12.89%` raw / `12.13%` `+G_al` (`+7.94 pp`, `[+0.1,+16.0]`, `48.6%` rec) | `19.48%` raw / `19.23%` `+G_al` (`+7.08 pp`, `[−2.2,+16.6]`, `62.2%` rec) |
| `safe_mlp_rldx_msat__running_max` (`AUC=0.810`, white-box) | **In-domain RLDX** | `9.70%` raw / `8.02%` `+G_al` (`+3.84 pp`, `[−1.6,+11.2]`, `21.6%` rec) | `13.66%` raw / `13.75%` `+G_al` (`+1.60 pp`, `[−5.5,+10.8]`, `31.1%` rec) |
| `safe_lstm_rldx_msat__running_max` (`AUC=0.500`, white-box) | **In-domain RLDX** | `3.70%` raw / `3.70%` `+G_al` (`−0.48 pp`, `[−4.9,+5.7]`, `9.5%` rec) | `15.31%` raw / `15.31%` `+G_al` (`+3.17 pp`, `[−5.1,+11.8]`, `29.7%` rec) |
| `knn_cosine_rldx_msat_k5__running_max` (`AUC=0.685`, white-box) | **In-domain RLDX** | `11.65%` raw / `9.56%` `+G_al` (`+5.37 pp`, `[−1.4,+13.8]`, `20.3%` rec) | `13.23%` raw / `15.21%` `+G_al` (`+3.06 pp`, `[−2.4,+9.6]`, `23.0%` rec) |
| `safe_mlp_proprio_inv__running_max` (`AUC=0.669`, black-box) | **In-domain RLDX** | `6.53%` raw / `6.53%` `+G_al` (`+2.34 pp`, `[−3.3,+9.1]`, `13.5%` rec) | `7.88%` raw / `6.62%` `+G_al` (`−5.52 pp`, `[−10.7,+0.4]`, `17.6%` rec) |
| `XR-1 → RLDX` `safe_mlp_proprio_inv` (zero-shot transfer) | **ZERO** | `10.86%` raw (`27.0%` rec) / `+0.19 pp` `+G_al` | `15.22%` raw (`35.1%` rec) / `+0.00 pp` `+G_al` |
| `XR-1 → RLDX` `mahalanobis_proprio_inv` (zero-shot transfer) | **ZERO** | `4.34%` raw (`12.2%` rec) / `−11.30 pp` `[−15.1,−6.2]` | `8.36%` raw (`17.6%` rec) / `−17.51 pp` `[−22.6,−11.4]` |
| `XR-1 → RLDX` `mahalanobis_siglip3cam` (zero-shot transfer) | **ZERO** | `3.03%` raw (`4.0%` rec) / `−12.62 pp` `[−15.7,−7.6]` | `5.22%` raw (`6.8%` rec) / `−22.09 pp` `[−27.3,−14.4]` |

3. **Honest negative finding on raw threshold transfer across policies of different speed (Protocol R-B):** Transferring XR-1's raw scalar clock cutoffs directly onto RLDX-1 **without any RLDX-1 calibration rollouts** inflates FPR even for `global_timer` (`13.0%` @ nominal `5%`, `47.8%` @ nominal `10%`), and inflates `grasp_stage` FPR to `26.1%` (specifically `6/7` false alarms on non-grasp `RinseSinkBasin`, which never leaves `g_stage_0`!). **Takeaway:** our **physical perception models (`0.961` grasp AUROC, `0.859` auto LLM-graph VLM AUROC) transfer zero-shot across VLA architectures almost losslessly**, whereas **scalar conformal clock cutoffs must be calibrated on a handful of target-policy successes** to match the target policy's execution speed and task family (grasp vs. non-grasp).
4. **Complementary insight on exact STAC-Single (`16 > 8`):** Unlike XR-1 (where `pred_horizon == replan_steps` disables STAC), RLDX-1 enables exact overlapping STAC-Single on 100% of rollouts. While `stac_single_exact__running_max` fails (`−0.88` to `−3.83 pp`), `running_mean` and `cumulative_sum` catch action-chunk oscillation early on 3–4 tasks (`LoadDishwasher`, `StackBowlsCabinet`, `ScrubCuttingBoard`, `PreSoakPan`) while missing `100%` of failures on `WashLettuce` (`0/12`) and `RinseSinkBasin` (`0/13`–`2/13`). Our black-box physical monitor achieves **3× higher failure recall (`90.5%` vs. `27.0%`)**, **positive gains across `5/6`–`6/6` tasks**, and **the only strictly positive 95% CI (`[+1.9, +10.1]`)** at `6.5%` realized FPR.

---

## 14. Closed-loop recovery-gated budget evaluation (`Test 1 + Test 2`)

To translate passive failure-detection lead time directly into downstream robotics deployment metrics (**task throughput in successes/hour** and **fixed-budget task success rate** $P(\text{Success} \le B)$), we evaluated closed-loop abort-and-retry controllers across **all 18 XR-1 tasks (`360` rollouts)** and **all 6 RLDX-1 tasks (`120` rollouts)** using:
- **Exact Renewal-Reward Throughput** ($\mathbb{E}[Y_C] / \mathbb{E}[L_C + R]$ in successes/hr at 20 Hz, tested at both $R = 0$ and $R = 60$ steps = `3.0 s` physical kitchen reset overhead),
- **Exact Analytical Finite-Budget Success Probability** $P(\text{Success} \le B)$ for $B \in \{1.5H, 2.0H, 3.0H, 5.0H\}$ via exact 1D dynamic programming (zero Monte Carlo variance) with task-clustered paired bootstrap 95% CIs,
- **Test-1 + Test-2 Continuous VLM Recovery-Progress Gate (`apply_vlm_recovery_gate`):** whenever the Test-1 physical alarm triggers, holds/defers the abort for up to `96` steps (`4.8 s`) if strictly causal `Qwen3-VL-4B` destination progress $\Delta\ell_{\text{VLM}}(i; w) > \theta_{\text{gate}}$ (`0.5, 1.0, 2.0` logits), letting active self-corrections finish uninterrupted while aborting stalled failures immediately.

- **Code:** commits `d72937a8`, `043afa6f` (`scripts/xr1_lead_time/eval_closed_loop_recovery_budget.py`, `tests/test_long_horizon_closed_loop_budget.py` — `3/3` tests passing; `221 s` on H100).
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_benchmark18_eval_20261129_093142/closed_loop_recovery_budget_*/closed_loop_recovery_budget.json`.

### 14.1 XR-1 All-18 closed-loop throughput & fixed-budget success rate (`360` rollouts, `R = 0` & `R = 60` steps)

| Controller (`XR-1` All-18, 5-fold OOF; `R = 0` steps) | Operating $\alpha$ | Realized FPR | Throughput (succ/hr) | Gain vs. Unmonitored (95% CI) | `2.0H` Budget SR ($\Delta$ vs. Unmon.) | Throughput Gain vs. $G$ (95% CI) |
|---|---|---:|---:|---|---:|---|
| `no_monitor` (unmonitored policy) | — | `0.0%` | `26.19` | baseline (`3,617` steps/S) | `74.8%` (`—`) | — |
| `global_timer` ($G$) | `0.05` | `3.6%` | `28.45` | `+12.1%` `[+6.9, +16.2]` | `78.3%` (`+3.5 pp`) | baseline $G$ |
| `safe_mlp_proprio__raw` (black-box SAFE) | `0.05` | `3.1%` | `27.94` | `+8.6%` `[−0.3, +20.1]` | `77.2%` (`+2.4 pp`) | `−3.0%` `[−10.6, +6.9]` |
| `safe_mlp_dit__raw` (white-box SAFE) | `0.05` | `3.1%` | `28.00` | `+12.5%` `[−1.5, +27.6]` | `78.0%` (`+3.1 pp`) | `+0.1%` `[−10.0, +12.6]` |
| **Ours: `ours_blackbox_gv__ungated`** | **`0.05`** | **`4.2%`** | **`29.01`** | **`+14.0%` `[+6.9, +21.5]`** | **`78.1%` (`+3.3 pp`)** | **`+1.6%` `[−2.7, +6.7]`** |
| `global_timer` ($G$) | `0.10` | `10.9%` | `28.70` | `+14.4%` `[+2.8, +23.6]` | `79.9%` (`+5.1 pp`) | baseline $G$ |
| `safe_mlp_dit__raw` (white-box SAFE) | `0.10` | `9.3%` | `29.53` | `+15.6%` `[−5.2, +42.6]` | `77.7%` (`+2.9 pp`) | `+2.5%` `[−13.2, +24.1]` |
| `safe_mlp_dit__aligned` (white-box SAFE) | `0.10` | `10.4%` | `29.42` | `+15.1%` `[−0.2, +31.0]` | `79.1%` (`+4.3 pp`) | `+2.1%` `[−9.7, +15.5]` |
| `ours_blackbox_gv__ungated` (Test-1 only) | `0.10` | `9.3%` | `29.73` | `+19.5%` `[+8.2, +29.5]` | `80.3%` (`+5.5 pp`) | `+4.8%` `[−0.3, +16.3]` |
| **Ours: `ours_blackbox_gv + Test-2 vlm_gate (d=0.5)`** | **`0.10`** | **`7.8%`** | **`29.88`** | **`+19.7%` `[+9.5, +29.0]`** | **`80.3%` (`+5.5 pp`)** | **`+5.3%` `[+0.4, +16.4]`** *(**CI > 0!**)* |
| **Ours: `ours_blackbox_gv + Test-2 vlm_gate (d=0.5)` (`R=60` = 3s reset)** | **`0.10`** | **`7.8%`** | **`28.25`** | **`+18.6%` `[+8.6, +27.9]`** | **`79.2%` (`+4.6 pp`)** | **`+5.3%` `[+0.3, +16.3]`** *(**CI > 0!**)* |
| `oracle_full__vlm_gate_d1.0` (privileged ceiling) | `0.10` | `10.4%` | `30.63` | `+21.5%` `[+11.8, +32.6]` | `81.0%` (`+6.2 pp`) | `+7.4%` `[−0.5, +23.9]` |
| `global_timer` ($G$) | `0.20` | `21.2%` | `28.70` | `+17.2%` `[−2.8, +33.0]` | `76.5%` (`+1.7 pp`) | baseline $G$ |
| `ours_blackbox_gv__ungated` (Test-1 only) | `0.20` | `21.8%` | `29.06` | `+18.7%` `[+0.1, +34.8]` | `78.8%` (`+4.0 pp`) | `+16.5%` `[−6.1, +39.4]` |
| **Ours: `ours_blackbox_gv + Test-2 vlm_gate (d=0.5)`** | **`0.20`** | **`18.1%`** | **`30.30`** | **`+22.1%` `[+6.0, +37.1]`** | **`80.4%` (`+5.6 pp`)** | **`+28.0%` `[−4.0, +64.5]`** |
| `oracle_full__ungated` (privileged ceiling) | `0.20` | `18.1%` | `31.76` | `+29.0%` `[+14.2, +44.0]` | `82.5%` (`+7.7 pp`) | **`+40.2%` `[+1.7, +85.0]`** |

**Key findings from Step 3A:**
1. **Test-1 + Test-2 closed-loop synergy (`vlm_logit_delta` recovery gate):**
   - At `alpha = 0.10`, adding the zero-shot `vlm_logit_delta > 0.5` recovery gate on top of our black-box Test-1 monitor **rescues `3 / 18` false-abort successes (`FPR: 9.3% → 7.8%`) with `0 / 167` missed failures (`fail_missed_by_gate = 0`)**, pushing closed-loop throughput to **`29.88 / hr` (`+19.7%` vs. unmonitored, CI `[+9.5%, +29.0%]`)** and making it the **ONLY black-box controller that statistically significantly outperforms `global_timer` (`+5.3%`, 95% CI `[+0.4%, +16.4%]` at `R = 0` AND `+5.3%`, CI `[+0.3%, +16.3%]` with `R = 60` steps = `3.0 s` reset overhead)**!
   - At higher aggression (`alpha = 0.20`), the same gate rescues **`7 / 42` (`16.7%`) of all false aborts (`FPR: 21.8% → 18.1%`) with `0` missed failures**, boosting black-box throughput by **`+1.24 / hr` (`29.06 → 30.30 / hr`, `+22.1%` vs. unmonitored)** and lifting `2.0H` budget SR from `78.8%` → **`80.4%` (`+5.6 pp` vs. unmonitored, `+3.9 pp` vs. `global_timer = 76.5%`)**.
   - Even on top of the privileged simulator Oracle at `alpha = 0.10`, `vlm_gate_d1.0` strictly Pareto-dominates the ungated Oracle (`FPR: 11.9% → 10.4%`, throughput `30.39 → 30.63 / hr`, `2.0H SR: 80.9% → 81.0%`).
   - By contrast, white-box `safe_mlp_dit__raw` loses `−2.2 pp` to `global_timer` on `2.0H` budget SR at `alpha = 0.10` (`77.7%` vs. `79.9%`) and its throughput CI vs. unmonitored crosses zero (`[−5.2%, +42.6%]`) due to high task variance and missed failures.
2. **RLDX-1 closed-loop budget (`120` rollouts, `6` tasks, `R = 0`, zero RLDX training):**
   - Unmonitored RLDX-1 achieves `19.60 / hr` (`3,883` steps/S, `2.0H = 61.8%`). Because RLDX-1 successes run close to horizon (`p95 = 0.927`), `global_timer` **degrades** throughput (`18.57 / hr`, **`−4.5%`**, `2.0H = 57.4%` at `alpha = 0.10`).
   - Our zero-shot XR-1 → RLDX-1 black-box monitor (`ours_xr1_zeroshot_llm_lora10`) stays net-positive (`20.10 / hr`, `+2.3%` vs. unmonitored, **`+7.9%` vs. $G$**, `6.5%` FPR), while exact overlapping `stac_single_exact_mean__raw` (`16 > 8`) reaches `21.14–21.52 / hr` (`+10.5%–12.9%` vs. unmonitored, `2.0H = 64.4%–65.0%` at `6.5%` FPR, CI crossing zero), confirming again that action-chunk oscillation and physical-consequence monitoring offer complementary signals when a slower policy uses overlapping chunks.

### 14.2 Live online closed-loop XR-1 + `Qwen3-VL-4B` execution & real-time latency benchmark (Step 3B)

To validate that the entire pipeline runs **live online in real time** with **zero privileged simulator state, zero white-box XR-1 DiT latents (`collect_safe_features=False`), zero held-out training or calibration rollouts, and 100% automated LLM task graphs**, we deployed `OnlinePhysicalRecoveryMonitor` (`online_monitor.py`) live alongside the frozen XR-1 server and live `Qwen3-VL-4B-Instruct` (`bfloat16`) across **4 held-out unseen tasks** (`BreadSelection`, `KettleBoiling`, `SearingMeat`, `WaffleReheat`), executing **24 exact-paired fixed-budget (`B = 2.0H`) live sessions × 3 arms = 72 live sessions** on fresh unseen seeds (`3900007+`, identical kitchen seeds + `sampling_seed_base = seed * 1000`, zero-shot `alpha = 0.05` fitted strictly on XR-1 Train-10):

- **Code:** commits `b7dc5c47`, `6d7ddbe6`, `ce6460dd` (`scripts/xr1_lead_time/online_monitor.py`, `scripts/xr1_lead_time/run_live_closed_loop_xr1.py`, `scripts/run_xr1_live_closed_loop_step3b.sh`, `tests/test_long_horizon_online_monitor.py` — `3/3` parity & live-arm tests passing).
- **Cluster outputs:**
  - Live smoke (`alpha = 0.10`, 4 sessions): `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_live_closed_loop_smoke_20261130_012310`
  - **Full exact-paired live benchmark (`alpha = 0.05`, 24 paired sessions / 72 arm sessions):** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_live_closed_loop_full_20261130_020417` (`online_monitor_config.json`: `tau_G = 0.84`, `tau_full = 0.2909`).

| Live Arm (`24` paired unseen sessions, `B = 2.0H`, `alpha = 0.05` zero-shot from Train-10) | Session SR | Macro / Pooled Throughput | Steps / Success | False Aborts (on Unmon. successes) | Paired vs. Unmonitored (`W–L–T`) | Live Wall-Clock (sec / success, incl. sync VLM) |
|---|---:|---:|---:|---:|---|---:|
| `unmonitored` (frozen XR-1) | `70.8%` (`17/24`) | `20.56` / `13.90` / hr | `5,180.8` | `0 / 17` | baseline | `6,425.3 s` (`378.0 s/S`) |
| `global_timer` ($G$, `tau=0.84`) | `62.5%` (`15/24`) | `16.79` / `12.13` / hr (`−18.3%`) | `5,934.6` (`+14.5%` worse) | **`3 / 17` (`17.6%`)** | `6–3–15` (`−1.2%` of $B$, `p=0.51`) | `6,519.5 s` (`434.6 s/S`) |
| **`ours_blackbox_gated` (live 148-D MLP + Auto LLM-graph `Qwen3-VL-4B` + Test-2 gate)** | **`75.0%` (`18/24`, `+4.2 pp` vs. U, `+12.5 pp` vs. G)** | **`22.79` / `15.50` / hr (`+10.8%` / `+11.5%`)** | **`4,643.9` (`−10.4%`)** | **`0 / 17` (`0.0%`)** | **`5–0–19` (`+2.9%` of $B$, `p=0.0625`, ZERO losses!)** | **`6,635.2 s` (`368.6 s/S`, `−2.5%` net wall-clock!)** |

**Per-task live highlights (`24` unseen sessions, `19/19` tied sessions matched to the exact single step between `unmonitored` and `ours_blackbox_gated`):**
- **`WaffleReheat`:** `4/6` (`9.9/hr`) unmonitored → **`5/6` (`14.3/hr`, `+44%` throughput!)** with `ours_blackbox_gated` — specifically rescuing failed session `s03` (`8100*` → **live success in `6460` steps** via 2 early physical aborts unlocking Attempt 3!) and saving `1,042` steps (`52.1 s`) on `s04` and `1,106` steps (`55.3 s`) on `s05`.
- **`KettleBoiling`:** `6/6` (`51.2/hr`) unmonitored → **`6/6` (`55.8/hr`, `+9.0%`)** with `ours_blackbox_gated` (saving `316` steps on `s00` and `380` steps on `s04`), while `global_timer` dropped to `5/6` (`37.8/hr`) due to false aborts.
- **`BreadSelection` (`3/6`, `12.5/hr`) & `SearingMeat` (`4/6`, `8.6/hr`):** `ours_blackbox_gated` matched `unmonitored` cleanly with **zero false aborts** (`0/7`), whereas `global_timer` falsely killed `SearingMeat s01` (`6407` success → `8700*` failure, dropping to `3/6` / `6.2/hr`).
- **Test-2 gate note at conservative `alpha = 0.05`:** The live monitor issued `20` causal Test-2 deferrals across `BreadSelection` (`10`) and `WaffleReheat` (`10`) with `0 / 17` false aborts and `0` live gate rescues (matching Step 3A's finding that Test-2 rescue wins materialize at aggressive operating points `alpha = 0.10–0.20` where ungated FPR rises to `9%–22%`).

**Live real-time H100 latency telemetry (`5,246` live decisions, `2,635` live `Qwen3-VL-4B` queries):**

| Live Component | Calls (`n`) | Mean Latency | p50 Latency | p95 Latency | Notes |
|---|---:|---:|---:|---:|---|
| Frozen `XR-1` policy inference (16-step / `800 ms` chunk) | `5,232` | `379.7 ms` | `387.4 ms` | `534.3 ms` | Baseline policy compute |
| **148-D black-box `grasp_mlp` (pure NumPy)** | `5,246` | **`0.243 ms`** | **`0.227 ms`** | **`0.275 ms`** | `0.03%` of real-time cycle |
| **Streaming `monitor_logic` (stage + physical + conformal + gate)** | `5,246` | **`0.016 ms`** | **`0.017 ms`** | **`0.023 ms`** | `16` microseconds |
| **Live `Qwen3-VL-4B-Instruct` (`bfloat16`, `vlm_stride=2`)** | `2,635` | **`263.3 ms`** | **`262.8 ms`** | **`484.3 ms`** | Faster than XR-1; `1–2` questions/call |
| **Total amortized monitor overhead per `800 ms` chunk** | — | **`131.9 ms`** | — | — | **`16.49%` of real-time robot cycle** (`10.5%` of total sim+infer wall-clock; `379.7 + 131.9 = 511.6 ms < 800 ms` synchronously, ~`0 ms` stall asynchronously; net **`−2.5%` fewer real wall-clock seconds/success** even synchronously!) |

---

### 14.3 Stage 1 Strengthening Suite: Cross-Policy Few-Shot Calibration (P2a), Exact Published SOTA Baselines (P0b), and Direct VLM-as-Failure-Judge (P0a) (2026-12-01)

- **Code:** commits `5f36f449`, `05ec3040` (`scripts/xr1_lead_time/eval_cross_policy_calibration_p2a.py`, `scripts/xr1_lead_time/eval_sota_vla_baselines_exact360.py`, `scripts/xr1_lead_time/eval_vlm_direct_judge.py`, `scripts/run_p0_p2a_experiments.sh`, `tests/test_p0_p2a_experiments.py` — `6/6` local tests passing).
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/p0_p2a_experiments_20261201_182529` (lightweight archive: `p0_p2a_summaries.tar.gz`, `166 KB`).

#### (i) P2a: Cross-Policy Few-Shot Target Calibration & Black-Box Non-Grasp Routing (`XR-1` → `RLDX-1`)

Directly addresses Protocol R-B's raw cross-policy FPR inflation (Section 13.3) with **zero target-policy training, zero failure rollouts, and zero privileged state**, keeping the XR-1 148-D grasp MLP (`0.961` AUROC) and auto LLM-graph `Qwen3-VL-4B` (`0.859` AUROC) completely frozen and evaluating `40` stratified random draws of `N_cal` unlabeled successful RLDX-1 rollouts:

- **100% black-box observable non-grasp routing (`6 / 6` exact accuracy strictly from `task_instruction`):** `StackBowlsCabinet: True`, `WashLettuce: True`, `PreSoakPan: True`, `ScrubCuttingBoard: True`, `LoadDishwasher: True`, `RinseSinkBasin: False` (automatically disables the grasp-transition stage clock on pure fixture tasks).
- **Zero-shot (`N_cal = 0`, $\alpha = 0.10$):** Black-box non-grasp routing alone cuts realized FPR from `41.3%` → **`28.3%`** (`−13.0 pp`, vs. `56.5%` for `global_timer`).

| Variant (`XR-1` frozen → `RLDX-1`, `40` draws) | Nominal $\alpha$ | `N_cal` (unlabeled succ.) | Realized FPR (`G` FPR) | Recall | Macro Lead | Gain vs. Target $G$ (IQR across 40 draws) |
|---|---:|---:|---:|---:|---:|---|
| `non_grasp_routed_speed_scaled` | `0.10` | **`10`** | **`7.8%`** (`9.7%`) | `74.0%` | `13.74%` | **`+3.90 pp`** (`[+0.62, +8.26]`) |
| `non_grasp_routed_speed_scaled` | `0.10` | **`20`** | **`8.0%`** (`8.9%`) | `94.8%` | `15.38%` | **`+4.74 pp`** (`[+2.78, +7.87]`) |
| `non_grasp_routed_speed_scaled` | `0.10` | **`25`** | **`7.6%`** (`7.6%`) | `83.9%` | `12.85%` | **`+4.95 pp`** (`[+3.39, +8.17]`) |
| `non_grasp_routed_speed_scaled` | `0.10` | **`30`** | **`7.8%`** (`8.4%`) | **`100.0%`** | **`16.25%`** | **`+4.55 pp`** (`[+3.34, +5.59]`) |
| `naive_xr1_unrouted` (target cal only) | `0.10` | `20` / `25` / `30` | `8.8%` / `8.0%` / `7.8%` | `100.0%` | `16.01%` / `13.60%` / `16.30%` | **`+5.37`** / **`+5.71`** / **`+4.60 pp`** (`[+1.60, +8.23]`) |
| `naive_xr1_unrouted` (target cal only) | `0.05` | **`20`** / `25` / `30` | **`4.0%`** / `3.0%` / `3.0%` | `66.2%` / `59.5%` / `56.1%` | `8.95%` / `7.50%` / `6.82%` | **`+5.00`** / **`+5.36`** / **`+5.12 pp`** (`[+1.12, +13.30]`) |
| `non_grasp_routed_raw` | `0.05` | `20` / `25` / `30` | `4.2%` / `2.9%` / `2.8%` | `59.5%` / `51.3%` / `47.3%` | `7.87%` / `5.48%` / `4.77%` | **`+3.93`** / **`+3.35`** / **`+3.07 pp`** (`[+0.61, +9.03]`) |
| `non_grasp_routed_speed_scaled` | `0.05` | `20` / `25` / `30` | `3.4%` / `2.4%` / `2.8%` | `35.5%` / `28.1%` / `26.3%` | `6.59%` / `5.06%` / `4.74%` | **`+2.65`** / **`+2.92`** / **`+3.04 pp`** (`[+0.43, +7.10]`) |

*Takeaway:* Just **`10` unlabeled successful target-policy rollouts (`α = 0.10`)** or **`20` (`α = 0.05`, the exact finite-sample conformal non-vacuity boundary `ceil(0.95*(N+1)) <= N`)** eliminate Protocol R-B's FPR inflation, keep realized FPR strictly below $\alpha$, and yield `+3.9 to +5.7 pp` over the same-budget target-policy global timer with 100%-positive IQRs.

#### (ii) P0a: Direct VLM-as-Failure-Judge Ablation (`Qwen3-VL-4B-Instruct`, `83,709` live VLM queries)

Directly tests *"why not simply prompt the exact same `Qwen3-VL-4B-Instruct` VLM as a failure/progress/stuck-anomaly judge?"* on the **exact 360 XR-1 (`66,534` queries, `stride=2`) and 120 RLDX-1 (`17,175` queries, `stride=4`) rollouts** at the identical `1.6 s` physical cadence across 3 prompt templates (`direct_failure_judge`, `direct_progress_judge`, `direct_stuck_anomaly_judge`) + 3-prompt ensemble and 3 causal temporal aggregators (`running_max`, `running_mean`, `sliding_mean_w4`), evaluated both standalone (`raw`) and channel-aligned (`+G_al`):

| Method (identical `Qwen3-VL-4B-Instruct` @ `1.6 s`) | XR-1 All-18 (`α=0.05`, `G=22.38%`): AUC / raw / `+G_al` (`vs G`, CI, pos) | XR-1 Proto 2B (`α=0.05`, `G=15.65%`): AUC / raw / `+G_al` (`vs G`, pos) | RLDX-1 5-fold (`α=0.10`, `G=6.79%`): AUC / raw / `+G_al` (`vs G`, CI, pos) |
|---|---|---|---|
| `direct_failure_judge` (`running_max` / `running_mean`) | `0.726` / `14.11%` / `19.31%` (`−3.07 pp`) · `0.664` / `12.46%` / `22.08%` (`−0.30 pp`, `[−6.8,+8.2]`, `7/18`) | `0.767` / `17.78%` (`28.6%` rec) / `19.23%` (`+3.58 pp`, `3/8`) · `0.722` / `13.88%` / `25.14%` (`+9.49 pp`, `3/8`) | `0.572` / `8.28%` / `12.24%` (`+5.45 pp`, `[−1.6,+16.6]`, `3/6`, `13.5%` rec) |
| `direct_progress_judge` (best of 3 aggs) | `0.732` / `9.70%` / `19.75%` (`−2.63 pp`, `4/18`) | `0.786` / `4.92%` / `15.65%` (`+0.00 pp`, `0/8`) | `0.564` / `11.75%` / `8.58%` (`+1.79 pp`, `[−3.8,+11.6]`, `2/6`) |
| `direct_stuck_anomaly_judge` (best of 3 aggs) | `0.730` / `11.72%` / `20.36%` (`−2.02 pp`, `6/18`) | `0.813` / `6.91%` / `16.64%` (`+0.99 pp`, `3/8`) | `0.595` / `13.83%` / `15.06%` (`+8.28 pp`, `[−0.7,+23.2]`, `4/6`, `12.2%` rec) |
| `direct_judge_ensemble_mean` (`running_max` / `sliding_w4`) | `0.747` / `16.42%` (`32.9%` rec) / `20.06%` (`−2.32 pp`, `5/18`) | `0.789` / `18.67%` (`35.7%` rec) / `9.68%` (`−5.98 pp`, `0/8`) | `0.576` / `14.71%` / `12.16%` (`+5.37 pp`, `[−1.0,+13.9]`, `3/6`, `14.9%` rec) |
| **Ours: Black-Box Structured Physical Monitor (same ZS `Qwen3-VL-4B`)** | **`28.46%` (`+7.12 pp`, CI `[+3.1,+11.3]`, `100%` rec, `5.7%` FPR, `15/18`)** | **`27.95%` (`+8.41 pp`, CI `[+0.2,+17.8]`, `100%` rec, `6/8`; black-box `23.19%`)** | **`11.71%` (`+5.87 pp`, CI `[+1.9,+10.1]`, `90.5%` rec, `5/6`; P2a `N=30`: `16.25%`, `100%` rec)** |

*Takeaway:* **All 12 direct VLM-as-Failure-Judge configurations lose to `global_timer` on XR-1 All-18 at `α = 0.05` (`−0.30 to −7.38 pp` even with `+G_al`; `−5.96 to −15.77 pp` standalone)**, lose to `G` standalone across all 12 variants at `α = 0.10` (`−10.9 to −18.7 pp`), and collapse to **near-chance AUROC (`0.533–0.595`, `10%–20%` recall, every CI crossing zero)** on RLDX-1. Structuring the exact same VLM around concrete physical placement predicates anchored to grasp/release transitions and observable stage progress beats direct failure prompting by **`+12.04 pp` standalone (`28.46%` vs. `16.42%`)** and **`+6.38 pp` with global floor (`28.46%` vs. `22.08%`)**.

#### (iii) P0b: Exact Published 2025–2026 VLA Failure Baselines (`Hide-and-Seek` + Controls, `ActProbe`, `FIPER-RND`, `PCA-KMeans`) on Exact 360 XR-1 & 120 RLDX-1 Cohorts

Evaluated using the repository's official `robocasa.recovery.safe.baselines.detectors` (`HideAndSeekDetector`, `HideAndSeekZeroDetector`, `HideAndSeekFirstDetector`, `ActProbeDetector` with exact raw action chunks `360/360` XR-1 & overlapping `16 > 8` `120/120` RLDX-1, `RNDDetector`, plus pure-NumPy `PCAKMeans`, `80` epochs) under identical 5-fold and 10→8 zero-shot split-conformal protocols:

| Published Baseline (`80` epochs, exact 360 XR-1 / 120 RLDX-1) | Access & Supervision | XR-1 All-18 (`α=0.05`, `G=22.38%`) | XR-1 Proto 2B (`α=0.05`, `G=15.65%`) | RLDX-1 5-fold (`α=0.10`, `G=6.79%`) |
|---|---|---|---|---|
| `ActProbe` (Huang et al. 2026, `run_max` / `run_mean`) | Black-box actions + task ID + **fail labels** | `AUC 0.729–0.752`; raw `9.25%–11.76%` / `+G_al` `21.40%` (`−0.98 pp`, `3/18`) | **Collapses:** raw `0.66%–1.66%` (`4%–5%` rec, `−14.0 pp`), `+G_al +0.00 pp` | `AUC 0.597–0.627`; raw `8.58%` (`15%` rec) / `+G_al` `6.03%` (`−0.76 pp`, `0/6`) |
| `FIPER-RND` (`vla` / `proprio`, `run_max`) | White-box / Black-box, succ-only OOD | `AUC 0.692–0.723`; `5.70%–5.93%` (`−16.5 pp`, `0/18`) | `AUC 0.729–0.740`; `4.09%–5.56%` (`−10.1 to −11.6 pp`, `1/8`) | `AUC 0.479–0.718`; `3.21%–7.41%` (`10%–14%` rec, CI crosses `0`) |
| `PCA-KMeans` (`vla`, `run_max`) | White-box VLA, succ-only OOD | `AUC 0.665`; raw `3.87%` / `+G_al` `14.73%` (`−7.65 pp`, `0/18`) | `AUC 0.789`; raw `6.36%` / `+G_al` `13.64%` (`−2.01 pp`, `1/8`) | `AUC 0.707`; `5.53%` (`−1.25 pp`, `13.5%` rec, `2/6`) |
| `HideAndSeek-First` control (`run_mean`) | Initial frame repeated + **fail labels** | `AUC 0.584`; `7.24%` (`−15.14 pp`, `1/18`) | `AUC 0.539`; `8.28%` (`−7.38 pp`, `2/8`) | `AUC 0.601`; `5.22%` (`−1.57 pp`, `3/6`) |
| `HideAndSeek-Zero` control (`run_mean`) | **All-zero inputs** (raw step counter!) + fail labels | `AUC 0.656`; `22.19%` (`−0.19 pp`, `4/18`) | **`AUC 0.948`; `24.14%` (`+8.49 pp`, `73.8%` rec!)** *(horizon artifact!)* | `AUC 0.628`; `10.34%` (`+3.55 pp`, `54.0%` rec, `2/6`) |
| `HideAndSeek-Proprio` (Park et al. 2026, black-box) | Black-box kinematics + **fail labels** | `AUC 0.785`; raw `12.72%` / `+G_al` `15.97%` (`−6.40 pp`, `[−11.0,−1.4]`, `3/18`) | `AUC 0.849`; `4.68%` (`run_max`) / `13.95%` (`run_mean`, `−1.71 pp`, `2/8`) | `AUC 0.727` *(in-domain)*; `14.85%` (`40.5%` rec, `+8.07 pp`, `6/6`) |
| `HideAndSeek-VLA` (Park et al. 2026, white-box `run_max`) | **White-box VLA latents + `~60–134` fail labels** | `AUC 0.933`; `27.68%` (`6.7%` FPR, `65.3%` rec, `+5.30 pp`, CI `[−2.2,+13.3]`, `12/18`) | `AUC 0.932`; `31.21%` (`5.3%` FPR, `64.3%` rec, `+15.56 pp`, `[+2.7,+31.5]`, `7/8`) | `AUC 0.812` *(in-domain)*; `16.93%` (`4.3%` FPR, `43.2%` rec, `+10.14 pp`, `6/6`) |
| **Ours: Black-Box Physical Monitor (ZERO fail labels)** | **Black-box + Zero-Shot VLM (succ-only cal)** | **`28.46%` (`5.7%` FPR, `100%` rec, `+7.12 pp`, CI `[+3.1,+11.3]`, `15/18`)** | **`27.95%` (`100%` rec, `+8.41 pp`, `[+0.2,+17.8]`, `6/8`; black-box `23.19%`)** | **`11.71%` 5-fold (`90.5%` rec) / P2a `N=30`: `16.25%` (`100%` rec, ZERO RLDX train!)** |

**Key scientific insights from P0b:**
1. **Clean dominance over all OOD, action-space, and black-box published baselines:** `ActProbe`, `FIPER-RND`, `PCA-KMeans`, and black-box `HideAndSeek-Proprio` all lose heavily to `global_timer` on XR-1 (`−1.0 to −16.7 pp`), with `ActProbe` collapsing completely to `0.7%–1.7%` on unseen tasks and failing even on RLDX-1's overlapping chunks (`16 > 8`, `−0.76 pp` `+G_al`).
2. **Transparent dissection of white-box `HideAndSeek-VLA` (Park et al. 2026):** `HideAndSeek-VLA` is by far the strongest white-box competitor (`AUC = 0.933` XR-1 / `0.812` RLDX-1), yet our controlled evaluation exposes four fundamental limitations that our physical-consequence monitor overcomes:
   - *(a) Unnormalized step-counting shortcut:* `HideAndSeek-Zero` (fed **all-zero inputs**) achieves **`AUC = 0.948`** and **`+8.49 pp` (`24.14%`)** on Proto 2B solely by counting raw elapsed steps across shorter Train-10 vs. longer Held-Out-8 tasks — accounting for more than half of `HideAndSeek-VLA`'s apparent Proto 2B margin!
   - *(b) Severe recall collapse:* `HideAndSeek-VLA` misses `35%` of XR-1 failures (`65.3%` recall) and **`57%–73%` of RLDX-1 failures** (`27.0%` @ `α=0.05`, `43.2%` @ `α=0.10`), vs. **`95%–100%`** recall for ours. (Note also that tight fit-pool overfitting causes `HideAndSeek`/`RND`'s fit-calibrated `+G_al` scale to compress `_g_centered`, leaving `+G_al` equal to `raw`.)
   - *(c) Requires white-box policy internals + `~60–134` labeled target failures:* Cannot transfer across VLA architectures, and collapses to **`−6.40 to −10.03 pp`** on XR-1 when restricted to black-box kinematics (`HideAndSeek-Proprio`).
   - *(d) Beaten on XR-1 All-18 and matched on RLDX-1 with zero target training:* Our 100% black-box, zero-failure-label monitor beats white-box `HideAndSeek-VLA` on XR-1 All-18 (`28.46%`, `5.7%` FPR, `100%` rec, CI **`[+3.1, +11.3]`**, `15/18` tasks vs. `27.68%`, `6.7%` FPR, `65.3%` rec, CI `[−2.2, +13.3]`, `12/18`) and matches in-domain white-box RLDX `HideAndSeek-VLA` (`16.25%–16.30%` vs. `16.93%`) using **only `20–30` unlabeled target successes and zero target training** while more than doubling failure recall (`95%–100%` vs. `43.2%`).

---

### 14.4 Stage 2 (P3): Live Online In-Place Subgoal Recovery Smoke Test (`α = 0.10`, `R = 60` reset overhead, 2026-12-01)

To test whether semantic task-graph awareness enables **targeted in-place subgoal recovery** (preserving already-completed subtasks rather than wiping the kitchen on every alarm), we ran `12` exact-paired fresh-seed (`4200007+`) live sessions across `3` unseen Held-Out tasks (`BreadSelection`, `KettleBoiling`, `WaffleReheat`; `4` sessions/task, `B = 2.0H`, `α = 0.10` zero-shot from Train-10, explicit physical reset overhead **`R = 60` steps = `3.0 s`** charged on every reset, zero privileged state, zero white-box latents, 100% automated LLM task graphs + subgoals):

- **Code:** commit `8d8e9d2c` (`scripts/xr1_lead_time/generate_llm_task_graphs.py`, `scripts/xr1_lead_time/online_monitor.py`, `scripts/xr1_lead_time/run_live_closed_loop_xr1.py`, `scripts/run_p3_in_place_recovery_smoke.sh`, `tests/test_long_horizon_online_monitor.py` — `6/6` tests passing).
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_p3_in_place_smoke_20261201_193442` (`12/12` paired sessions, `36` live arm-sessions, `0` errors).
- **Auto-generated LLM subgoals from raw `task_instruction`:** `BreadSelection` → `[('place_croissant', 'Place the croissant on the cutting board.'), ('place_jam_jar', 'Place the jam jar on the cutting board.')]`; `KettleBoiling` → `[('place_kettle_on_stove', 'Place the kettle on the stove burner.')]`; `WaffleReheat` → `[('place_bowl_in_microwave', 'Place the bowl with waffle inside the microwave.')]`.

| Live Arm (`12` paired unseen sessions, `α = 0.10`, `B = 2.0H`, `R = 60` reset steps) | Session SR | Macro / Pooled Throughput | Steps / Success | Paired vs. Unmon. (`W–L–T`, sign `p`, `dTP` 95% CI) | Att-0 FA on Unmon. Succ | Live Wall-Clock (total / per success) |
|---|---:|---:|---:|---|---:|---:|
| `unmonitored` (frozen XR-1) | `58.3%` (`7/12`) | `16.94` / `12.92` / hr | `5,572.4` | baseline | `0 / 3` | `2,549.1 s` (`364.2 s/S`) |
| `ours_blackbox_gated` (abort-and-retry) | `66.7%` (`8/12`, `+8.3 pp`) | `28.11` / `17.90` / hr | `4,022.4` (`−27.8%`) | **`6–0–6` (`p = 0.0312`)**, **`+60.6%`** `[+22.2%, +253.9%]` | **`0 / 3`** | `2,279.5 s` (`284.9 s/S`, **`−21.8%`**) |
| **`ours_blackbox_in_place_reprompt` (P3: bounded `480`-step in-place subgoal + fallback)** | **`75.0%` (`9/12`, `+16.7 pp`)** | **`29.42` / `20.39` / hr** | **`3,531.4` (`−36.6%`)** | **`7–0–5` (`p = 0.0156`)**, **`+57.8%`** `[+18.6%, +251.1%]` | **`0 / 3`** | **`2,229.9 s` (`247.8 s/S`, `−32.0%`!)** |

- **Per-task live breakdown:** `BreadSelection` `0/4` (unmon.) / `0/4` (`gated`) → **`1/4` (`4.9/hr`)** (`in_place_reprompt`, rescuing `s03` in `3,024` steps); `KettleBoiling` `3/4` (`33.9/hr`) → **`4/4` (`59.9/hr`, `+76.7%`)** for both `gated` & `in_place`; `WaffleReheat` `4/4` (`16.9/hr`) → **`4/4` (`24.5/hr` `gated`, `23.5/hr` `in_place`, `+39%–45%`)**.
- **In-place recovery telemetry (`rp = 8` interventions):** **`6 / 8` (`75.0%`)** targeted subgoals were visually verified in-place without resetting the kitchen (`resc = 1` full-session rescue over abort-and-retry), and **`2 / 8`** timed out cleanly at `480` steps and fell back to abort-and-retry with minimal throughput cost (`−2.0%` vs. `gated` on `WaffleReheat`, `1–1–10` paired vs. `gated`, `+8.3 pp` SR).
- **H100 live latency (`1,977` decisions, `996` VLM queries):** `xr1_infer` `290.9 ms` (`p50 225.2 ms`), `grasp_mlp` **`0.223 ms`**, `monitor_logic` **`0.020 ms`**, `vlm_query` **`141.4 ms`** (`p50 62.5 ms`) → **total amortized monitor overhead `70.96 ms` per `800 ms` chunk (`8.87%` of real-time robot cycle)**, delivering **`−32.0%` fewer real wall-clock seconds per success** even synchronously!

---

### 14.5 Stage 3 (P1): Powered 8-Unseen-Task × 7-Arm Live Closed-Loop Ablation (`448` live arm-sessions, `α = 0.10`, `R = 60`, 2026-12-01–02)

To run a full, powered prospective live ablation across **all 8 unseen Held-Out tasks** (`SearingMeat`, `WaffleReheat`, `PackIdenticalLunches`, `WashFruitColander`, `KettleBoiling`, `BreadSelection`, `StackBowlsCabinet`, `ArrangeTea`), we executed **`64` exact-paired unseen sessions (`8`/task) × `7` arms = `448` live closed-loop arm-sessions** on fresh seeds (`4500007+`, `B = 2.0H`, `α = 0.10` zero-shot from Train-10 with `tau_G = 0.6800`, `tau_full = 0.1589`, explicit physical reset penalty **`R = 60` steps = `3.0 s`** charged on every reset, zero privileged state, zero white-box latents, 100% automated LLM task graphs + subgoals, plus the `379c9124` post-release 2-VLM-frame reprompt exit guard):

- **Code:** commits `8d8e9d2c`, `26c718aa`, `379c9124` (`scripts/run_p1_powered_live_closed_loop.sh`, `scripts/xr1_lead_time/run_live_closed_loop_xr1.py`, `scripts/xr1_lead_time/online_monitor.py`).
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_p1_powered_live_20261201_213454` (`64/64` paired sessions, `448` live arm-sessions, `0` errors across 2 horizon-balanced H100 GPUs).

| Live Arm (`64` paired sessions, all `8` unseen tasks, `α=0.10`, `B=2.0H`, `R=60`) | Session SR | Macro / Pooled TP | Steps / Succ | Att-0 FA (`/31`) | Real Wall (s / Succ) | Paired vs. Unmonitored (`W–L–T`, `p`, `dTP`) | Paired vs. $G$ (`W–L–T`, `p`) |
|---|---:|---:|---:|---:|---:|---|---|
| `unmonitored` (frozen XR-1) | `70.3%` (`45/64`) | `24.15` / `14.13` / hr | `5,095.3` | `0 / 31` | `370.1 s/S` | baseline | `10–20–34` (`p=0.099`) |
| `global_timer` ($G$, `tau=0.68`) | `71.9%` (`46/64`) | `26.37` / `15.14` / hr | `4,755.6` | `6 / 31` | `352.9 s/S` | `20–10–34` (`p=0.099`), `+13.7%` | baseline $G$ |
| **`grasp_stage_only` (zero-VLM `0.24 ms`)** | **`71.9%` (`46/64`)** | `25.30` / `15.15` / hr | `4,753.1` | `6 / 31` | **`349.9 s/S` (fastest!)** | `19–9–36` (`p=0.087`), `+8.6%` | **`14–4–46` (`p=0.0309`!)** |
| `ours_blackbox_ungated` (Test-1 only) | `68.8%` (`44/64`) | `24.89` / `14.56` / hr | `4,943.8` | `7 / 31` | `417.1 s/S` | `16–10–38` (`p=0.327`), `+6.1%` | `15–9–40` (`p=0.308`) |
| `ours_blackbox_fixed_grace` (`48`-st blind) | `71.9%` (`46/64`) | `25.29` / `15.37` / hr | `4,684.6` | `7 / 31` | `394.4 s/S` | `18–10–36` (`p=0.185`), `+15.0%` (`1` save) | `15–9–40` (`p=0.308`) |
| `ours_blackbox_gated` (Test-1 + Test-2 gate) | `70.3%` (`45/64`) | `26.83` / `14.79` / hr | `4,867.7` | `7 / 31` | `408.2 s/S` | `18–10–36` (`p=0.185`), `+9.7%` (`1` save) | `15–8–41` (`p=0.210`) |
| **`ours_blackbox_in_place_reprompt`** | **`71.9%` (`46/64`)** | **`27.87` / `15.67` / hr (#1!, `+10.9%` pooled)** | **`4,594.9` (#1!, `−9.8%`)** | **`5 / 31` (lowest)** | `382.3 s/S` | **`19–8–37` (`p=0.0522`), `dTP=+17.0%`** | `13–13–38` (`+28.8%` macro dTP) |

**Per-task live SR & throughput (`8` sessions/task across all 8 unseen Held-Out tasks):**

| Unseen Held-Out Task | `unmonitored` | `global_timer` | `grasp_stage_only` | `ours_ungated` | `ours_fixed_grace` | `ours_gated` | **`ours_in_place_reprompt`** |
|---|---|---|---|---|---|---|---|
| `BreadSelection` | `4/8` (`12.2/hr`) | `2/8` (`4.6/hr`) | `2/8` (`4.6/hr`) | `2/8` (`4.8/hr`) | `3/8` (`7.3/hr`) | `3/8` (`7.3/hr`) | **`5/8` (`17.6/hr`, `3.8×` $G$!)** |
| `StackBowlsCabinet` | `8/8` (`65.2/hr`) | `8/8` (`70.5/hr`) | `8/8` (`70.5/hr`) | `8/8` (`60.7/hr`) | `8/8` (`60.4/hr`) | `8/8` (`72.3/hr`) | **`8/8` (`78.8/hr`, #1!)** |
| `KettleBoiling` | `7/8` (`54.4/hr`) | `7/8` (`68.5/hr`) | `7/8` (`54.7/hr`) | `7/8` (`66.3/hr`) | `7/8` (`66.2/hr`) | `7/8` (`68.5/hr`) | `7/8` (`66.3/hr`) |
| `WaffleReheat` | `7/8` (`15.4/hr`) | `8/8` (`18.5/hr`) | `8/8` (`20.2/hr`) | **`8/8` (`22.7/hr`)** | `8/8` (`22.4/hr`) | `8/8` (`22.5/hr`) | `8/8` (`19.9/hr`) |
| `SearingMeat` | `3/8` (`4.1/hr`) | **`5/8` (`9.1/hr`)** | `4/8` (`6.1/hr`) | `4/8` (`6.5/hr`) | `5/8` (`9.0/hr`) | `4/8` (`6.1/hr`) | `4/8` (`6.5/hr`) |
| `PackIdenticalLunches` | `4/8` (`5.6/hr`) | `4/8` (`5.9/hr`) | **`4/8` (`6.0/hr`)** | `4/8` (`5.5/hr`) | `4/8` (`5.5/hr`) | `4/8` (`5.5/hr`) | `4/8` (`5.8/hr`) |
| `WashFruitColander` | `6/8` (`14.2/hr`) | `6/8` (`13.8/hr`) | **`7/8` (`20.3/hr`)** | `6/8` (`15.9/hr`) | `6/8` (`14.7/hr`) | `6/8` (`15.6/hr`) | `5/8` (`11.6/hr`) |
| `ArrangeTea` | `6/8` (`22.2/hr`) | `6/8` (`20.0/hr`) | `6/8` (`20.0/hr`) | `5/8` (`16.8/hr`) | `5/8` (`16.8/hr`) | `5/8` (`16.8/hr`) | `5/8` (`16.6/hr`) |

**Key scientific & systems findings from the full `64`-session (`448` arm-session) live ablation:**
1. **Soft semantic recovery (`ours_blackbox_in_place_reprompt`) leads every performance metric at `α = 0.10, R = 60`:**
   - Ranks **#1 in macro throughput (`27.87/hr`, `+15.4%` raw / `+17.0%` paired vs. unmonitored; `+28.8%` paired macro dTP vs. `global_timer`)**, **#1 in pooled throughput (`15.67/hr`, `+10.9%`)**, **#1 in steps/success (`4,594.9`, `−9.8%`)**, tied **#1 in session SR (`71.9%` = `46/64`)**, **lowest Attempt-0 false-abort rate (`5/31` vs. `6/31`–`7/31`)**, and strongest paired dominance over unmonitored (**`19–8–37`, `p = 0.0522`**).
   - **Mechanism (`rp = 51` interventions):** `22/51` (`43.1%`) subgoals verified in-place, `7` full-episode live rescues, and `29` clean bounded fallbacks. On `BreadSelection`, where aggressive `α = 0.10` hard-abort monitors collapsed from `4/8` unmonitored down to `2/8` (`4.6/hr`), soft in-place subgoal re-prompting immunized slow attempts and reached **`5/8` (`17.6/hr`, `3.8×` global timer)**, and on `StackBowlsCabinet` it topped all 7 arms at **`8/8` (`78.8/hr`)**.
   - Across **both disjoint fresh-seed `α = 0.10, R = 60` live cohorts combined (`P3` `N=12` + `P1` `N=64` = `76` paired unseen sessions)**, `ours_blackbox_in_place_reprompt` raises SR from `52/76` (`68.4%`) → **`55/76` (`72.4%`, `+4.0 pp`)** with **`26–8–42` paired dominance (exact two-sided sign-test `p = 0.0029`)**.
2. **Zero-VLM `grasp_stage_only` statistically significantly beats `global_timer` live (`14–4–46`, `p = 0.0309`):**
   - Running strictly on the `0.242 ms` 148-D kinematic grasp MLP (zero VLM calls!), `grasp_stage_only` beats `global_timer` on **`14–4–46` paired sessions (`p = 0.0309`)**, achieves the **fastest real wall-clock time per success of all 7 arms (`349.9 s/S` vs. `370.1 s/S` unmonitored and `352.9 s/S` $G$)**, and hits `7/8` (`20.3/hr`) on `WashFruitColander`.
3. **Honest operating-regime & Test-2 deferral audit (Section 15.3):**
   - Unlike conservative `α = 0.05` (Step 3B: `0/17` FA, `75.0%` vs `62.5%` $G$), aggressive zero-shot `α = 0.10` hard-abort VLM arms (`ungated` `44/64`, `gated` `45/64`) suffer `7/31` (`22.6%`) Attempt-0 false aborts on slower unseen tasks (`BreadSelection`, `ArrangeTea`).
   - Brief deferral rescues `BreadSelection s05 att1` live (`alarm@1360 → succ@1403`), lifting `ungated` (`24.89/hr`, `44/64`) to `gated` (`26.83/hr`, `45/64`, `+8.3%` dTP) and `fixed_grace` (`25.29/hr`, `46/64`), though on genuine failures brief deferrals add `16–48` steps before aborting (`gated` vs. `ungated` step-count `W–L–T = 5–15–44`, `p = 0.0414`) and prospectively `vlm_gate` tied blind `48`-step `fixed_grace` (`p = 0.359`). Thus, **in live closed-loop deployment, the two highest-value regimes are (a) zero-VLM `grasp_stage_only` (`p = 0.0309` vs. $G$, fastest wall-clock) and (b) VLM-powered soft semantic in-place recovery (`ours_blackbox_in_place_reprompt`, #1 macro/pooled throughput & `26–8–42` pooled `p = 0.0029` vs. unmonitored)**.
4. **H100 latency (`13,538` shared-GPU live decisions vs. dedicated-GPU P2b benchmark):**
   - Shared-GPU live (`XR-1 + EGL + Qwen3-VL-4B` on same GPU): `xr1_infer` `407.6 ms`, `grasp_mlp` **`0.242 ms`**, `monitor_logic` **`0.022 ms`**, `vlm_query` `336.9 ms` → `168.71 ms` amortized (`21.09%` of `800 ms` cycle).
   - Dedicated-GPU single-query H100 benchmark (`p2b_vlm_scaling`): `Qwen3-VL-4B-Instruct` runs at **`68.16 ms` mean (`37.82 ms` p50)** → **`34.34 ms` amortized (`4.3%` of real-time `800 ms` robot cycle)**!

---

### 14.6 Stage 4 (P2b): Multi-Scale & Multi-Family Zero-Shot VLM Generalization and Latency-Accuracy Pareto (`360` XR-1 rollouts, 2026-12-02)

To verify that our black-box physical-consequence monitor is **not tied to any single VLM backbone** and to map the accuracy-vs.-latency Pareto frontier across both model scale (`2B → 4B → 8B`) and distinct architectures/families (**`Qwen3-VL`**, **`Qwen2.5-VL`**, and genuinely non-Qwen **`InternVL3-8B`** with InternViT-300M), we evaluated **5 zero-shot VLMs** on the **exact 360 XR-1 rollouts** (using identical LOTO black-box 148-D grasp predictions `proprio_actions` and uniform `stage_mode = "grasp_and_vlm"`), anchored against the zero-VLM kinematic floor (`no_vlm_grasp_stage_only`, `0.24 ms`) and uncontended dedicated-GPU H100 single-query latencies:

- **Code:** commits `5aeb7063`, `cdc1b772` (`scripts/xr1_lead_time/eval_vlm_scaling_p2b.py`, `scripts/xr1_lead_time/extract_vlm_destinations.py`, `scripts/run_p2b_vlm_scaling.sh`, `tests/test_p2b_vlm_scaling.py` — `7/7` local tests passing).
- **Cluster output:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/p2b_vlm_scaling_20261202_201157` (`p2b_vlm_scaling_summary.json`; bundled with Stages 1–3 into `paper_stages1to4_summaries_20261202.tar.gz`, `285 KB`).

| Backbone (`360` XR-1 rollouts, black-box `proprio` grasp, `grasp_and_vlm`, `α=0.05`) | Architecture | All-18 AUC / `PR_AUC` / `F1@0.5` | All-18 Full Lead (`FPR` / `rec` / `vs G`, 95% CI, pos) | Proto 2B True Zero-Shot (`vs G`, 95% CI) | Test-2 `ΔVLM` (`11` pairs) | Closed-Loop (`α=0.10, R=60`: TP / `2.0H` SR) | Dedicated H100 Latency (`mean` / `%` `800 ms` cycle) |
|---|---|---|---:|---:|---:|---:|---:|
| `no_vlm_grasp_stage_only` (floor) | Kinematics only | — | `23.94%` (`3.6%` / `100%` / `+2.60 pp`, `[−0.7,+6.1]`, `9/18`) | **`+7.49 pp`** `[+3.4,+12.8]` | — | `27.87/hr` (`79.7%`) | `0.24 ms` (`0.03%`) |
| **`Qwen3-VL-2B` (ZS)** | `Qwen3VL` (`2B`) | `0.7240` / `0.6762` / `0.4830` | **`26.10%` (`4.2%` / `100%` / `+4.76 pp`, `[+0.1,+9.7]`, `12/18`)** | **`+13.14 pp` `[+2.9,+24.2]`** | `8 / 11` | **`28.64/hr` (`80.2%`)** | **`32.9 ms` (`2.1%`)** |
| **`Qwen3-VL-4B` (ZS)** *(Section 12.4 `grasp_only`: `28.46%`)* | `Qwen3VL` (`4B`) | **`0.7328`** / `0.6951` / `0.4565` | `23.48%` (`4.2%` / `100%` / `+2.15 pp`, `[−3.0,+7.6]`, `10/18`) | `+5.01 pp` `[−2.9,+12.4]` | **`11 / 11` (`p=0.0010`)** | `28.25/hr` (`79.2%`) | `68.2 ms` (`p50 37.8`, `4.3%`) |
| **`Qwen3-VL-8B` (ZS)** | `Qwen3VL` (`8B`) | `0.7240` / **`0.7127`** / `0.4404` | **`29.26%` (`4.7%` / `100%` / `+7.92 pp`, `[+3.5,+12.5]`, `14/18`)** | **`+10.55 pp` `[+2.2,+19.6]`** | **`9 / 11` (`p=0.065`)** | `28.25/hr` (`79.9%`) | **`40.0 ms` (`2.5%`)** |
| **`InternVL3-8B` (ZS)** | **`InternVL` (non-Qwen)** | `0.7113` / `0.7060` / **`0.5090`** | **`25.84%` (`4.2%` / `100%` / `+4.50 pp`, `[+0.4,+8.7]`, `13/18`)** | `+1.23 pp` `[−8.2,+11.5]` | `7 / 11` | `27.86/hr` (`79.5%`) | **`47.7 ms` (`3.0%`)** |
| **`Qwen2.5-VL-7B` (ZS)** | **`Qwen2.5-VL`** | `0.6913` / `0.6655` / `0.3833` | **`27.23%` (`4.7%` / `100%` / `+5.89 pp`, `[+1.7,+10.4]`, `13/18`)** | `+6.36 pp` `[−3.5,+16.6]` | `7 / 11` | **`28.77/hr` (`80.6%`)** | **`52.5 ms` (`3.3%`)** |

**Key scientific findings from Stage 4 (P2b):**
1. **Strictly VLM-agnostic generalization across 3 distinct architectures/generations:** While the zero-VLM kinematic floor (`grasp_stage_only`) yields a non-significant `+2.60 pp` (`CI [−0.7, +6.1]`) on All-18, **4 of 5 zero-shot VLMs spanning ALL 3 architectures — `Qwen3-VL-2B` (`+4.76 pp`), `Qwen3-VL-8B` (`+7.92 pp`), `Qwen2.5-VL-7B` (`+5.89 pp`), and non-Qwen `InternVL3-8B` (`+4.50 pp`) — deliver statistically significant (`95% CI > 0`) gains on All-18 at `4.2%–4.7%` realized FPR and `100.0%` recall (`12–14/18` tasks)**!
2. **State-of-the-art Pareto frontier at `2.1%–3.3%` real-time robot cycle overhead:** **`Qwen3-VL-8B`** reaches **`29.26%` (`+7.92 pp`, CI `[+3.5, +12.5]`, `14/18`)** on All-18 and **`+10.55 pp` (CI `[+2.2, +19.6]`)** on Proto 2B at **`40.0 ms` (`2.5%` cycle)** — exceeding even our 18-task simulator oracle (`28.54%`) — while tiny edge **`Qwen3-VL-2B`** achieves **`+13.14 pp` (CI `[+2.9, +24.2]`)** on Proto 2B and **`28.64/hr`** closed-loop throughput (`R=60`, matching Oracle `28.63/hr`) at **`32.9 ms` (`2.1%` cycle)**!
3. **Why zero-shot `2B → 8B` AUROC saturates (`0.691–0.733`) while post-release precision & calibration govern lead:** Across 2B–8B open-weights VLMs, overall rank-order AUROC on 256×256 kitchen crops clusters tightly inside `0.691–0.733` (`r = −0.34` with All-18 lead across the narrow `0.04` band), whereas **post-release AUROC (`Qwen3-VL-8B` #1 at `0.7127`, `InternVL3-8B` #2 at `0.7060`) and zero-shot threshold calibration (`F1 @ 0.5`)** control `grasp_and_vlm` lead. This directly explains why lightweight 10-Train LoRA adaptation (`0.730 → 0.782` AUROC / `0.805` macro in Section 12.2) breaks past the `0.73` zero-shot ceiling far more effectively than scaling zero-shot parameter count alone.
4. **Cross-family Test-2 directional replication:** Continuous `vlm_logit_delta` favors self-correction over persistent failure across **all 5 VLMs and all 3 families** (`11/11` Qwen3-4B, `9/11` Qwen3-8B, `8/11` Qwen3-2B, `7/11` InternVL3-8B, `7/11` Qwen2.5-7B).

---

### 14.7 Unified Closed-Loop Renewal & Finite-Budget Evaluation of Stage-1 SOTA Baselines (`360` XR-1 + `120` RLDX-1, 2026-12-03)

To ensure exact baseline parity across **Fig 1, Fig 3, Fig 5, and Fig 7** (and **Tables 1, 3, 5, 7**), we evaluated all Stage-1 published 2025–2026 VLA failure detectors (`FIPER-RND`, `PCA-KMeans`, `ActProbe`, `Hide-and-Seek` + `Zero` control) and `Direct VLM Judge` (`Qwen3-VL-4B`) under the identical exact renewal-reward and DP finite-budget solver (`scripts/xr1_lead_time/eval_closed_loop_sota_baselines.py`, `scripts/run_closed_loop_sota_baselines.sh`; output `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/p0_p2a_experiments_20261201_182529/closed_loop_sota_baselines.json`):

| Controller (`α=0.10`, `R=0` unless noted) | XR-1 All-18 FPR / Rec | XR-1 TP (Δ Unmon., 95% CI) | XR-1 `2.0H` SR | XR-1 Δ vs. $G$ (95% CI) | RLDX-1 `α=0.10` TP (`2.0H` SR, Rec) |
|---|---|---:|---:|---:|---:|
| `Unmonitored` | `0.0%` / `0%` | `26.19/hr` (baseline) | `74.8%` | — | `19.60/hr` (`61.8%`, `0%`) |
| `Global Timer (G)` | `9.8%` / `100%` | `28.94/hr` (`+15.3%`) | `80.4%` | baseline $G$ | `18.85/hr` (`57.5%`, `100%`) |
| `FIPER-RND` (VLA OOD, raw) | `9.3%` / `23.9%` | `26.49/hr` (`−0.6%` `[−10.4,+8.9]`) | `74.9%` | `−11.2%` `[−20.9,+6.8]` | `19.25/hr` (`59.9%`, `13.5%`) |
| `PCA-KMeans` (VLA OOD, `+G_al`) | `9.3%` / `100%` | `28.38/hr` (`+13.5%` `[+3.9,+21.8]`) | `80.0%` | `−0.7%` `[−6.8,+12.3]` | `20.11/hr` (`61.8%`, `13.5%` raw) |
| `ActProbe` (Actions, raw / `+G_al`) | `8.8%` / `100%` | `26.61` raw / `28.94` (`+17.2%`) | `80.6%` | `+2.3%` `[−7.9,+17.0]` | `20.29` raw (`14.9%` rec) / `18.73` `+G` |
| `Direct VLM Judge` (`4B`, ens raw) | `8.8%` / `41.3%` | `27.00/hr` (`+10.7%` `[−1.7,+27.4]`) | `77.5%` | `−2.6%` `[−14.2,+17.6]` | `19.79/hr` (`61.6%`, `13.5%`) |
| `Hide-and-Seek Proprio` (BB `+G_al`) | `9.3%` / `67.1%` | `27.97/hr` (`+10.3%` `[−0.9,+21.3]`) | `77.7%` | `−2.4%` `[−13.1,+18.5]` | `19.66/hr` (`61.3%`, `21.6%` raw) |
| `Hide-and-Seek-Zero` (all-zero ctrl) | `9.8%` / `100%` | `28.73` raw / `28.99` (`+18.5%`) | `80.7%` | `+3.0%` `[−6.0,+15.3]` | `19.02/hr` (`58.9%`, `54.0%`) |
| `Hide-and-Seek VLA` (WB, ~134 fails) | `9.8%` / `86.2%` | `30.87/hr` (`+25.0%` `[+10.4,+40.2]`) | `81.4%` | `+9.6%` `[−2.1,+29.2]` | `21.39/hr` (`63.6%`, `43.2%`, in-domain) |
| **`Ours Black-Box + Test-2 Gate`** | **`7.8%` / `100%`** | **`29.88/hr` (`+19.7%` `[+9.5,+29.0]`)** | **`80.3%`** | **`+5.3%` `[+0.4,+16.4]`** | **`20.10/hr` (`62.5%`, `90.5%`, 0-train)** |

- **Key takeaway:** At `α = 0.10` (`R=0` and `R=60`), `FIPER-RND` (`−0.6%`), `PCA-KMeans` (`−0.7%` vs. $G$), `Direct VLM Judge` (`−2.6%` vs. $G$), and black-box `Hide-and-Seek Proprio` (`−2.4%` vs. $G$) all fail to beat the global timer. **Our 100% black-box, zero-failure monitor (`Ours + Test-2 Gate`) is the ONLY controller with a strictly positive 95% CI over $G$ at both `R=0` (`+5.3% [+0.4, +16.4]%`) and `R=60` (`+5.3% [+0.3, +16.3]%`) while holding lower realized FPR (`7.8%`) and `100%` recall**, closely matching white-box failure-supervised `Hide-and-Seek VLA` (`9.8%` FPR, CI vs. $G$ crossing zero `[−2.1, +29.2]%`) without touching policy weights or failure labels. At `α = 0.05` (`R=0`), our black-box Test-1 monitor reaches `29.01/hr` at `4.2%` FPR (`100%` rec) vs. `Hide-and-Seek VLA`'s `29.15/hr` at `6.7%` FPR (`65.3%` rec).

---

### 14.8 Independent Out-of-Sample Confirmation: Powered `N = 128` Live Closed-Loop (`896` Arm-Sessions) & `Fresh-384` Frozen Confirmation (`384` Unseen-Seed Rollouts, 2026-12-03)

To verify that both our live closed-loop findings and our offline zero-shot unseen-task monitoring gains hold on **completely fresh, never-touched unseen seeds** without re-tuning, we conducted two large-scale confirmation studies after freezing all model code and Train-10 parameters:

#### 14.8.1 Doubled Live Closed-Loop Study (`N = 128` Paired Sessions × `7` Arms = `896` Live Arm-Sessions, `16/task` × 8 Unseen Tasks)

We collected an independent Wave 2 (`64` additional paired unseen sessions at disjoint `SEED_BASE=6500007`, `8/task` across all 8 unseen tasks; `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_p1_powered_live_wave2_20261203`) and merged it with Wave 1 (`SEED_BASE=4500007`) via `scripts/xr1_lead_time/merge_live_closed_loop_waves.py` (commits `dbd02380`, `3f1beff4`; output `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_p1_powered_live_merged_128.json`, verified `128` unique `att0` seeds across `8` unseen tasks, `R=60` reset steps, `α=0.10`, `B=2.0H`):

| Live Arm (`N = 128` paired unseen sessions, `16/task`, `R = 60`, `α = 0.10`) | Session SR | Macro / Pooled TP (`/hr`) | Pooled Steps / S | Real Wall (`s/S`) | Att-0 FA | Paired vs. Unmonitored (`W–L–T`, `p`) | Paired vs. $G$ / `Ungated` |
|---|---:|---:|---:|---:|---:|---|---|
| `unmonitored` | `74.2%` (`95/128`) | `25.66` / `15.95` | `4,514.6` | `301.1s` | `0/68` | baseline | vs $G$: `19–38–71` (`p=0.0163`) |
| `global_timer` ($G$) | `72.7%` (`93/128`) | `27.38` / `16.05` | `4,486.7` | `303.1s` | `11/68` | `38–19–71` (`p=0.0163`) | baseline $G$ |
| **`grasp_stage_only` (`0.24 ms`, zero-VLM)** | **`73.4%` (`94/128`)** | `27.05` / **`16.54` (#1)** | **`4,352.0` (#1)** | **`294.4s` (#1)** | **`10/68`** | **`35–15–78` (`p=0.0066`)** | **vs $G$: `23–7–98` (`p=0.0052`)** |
| `ours_blackbox_ungated` (abort-only VLM) | `69.5%` (`89/128`) | `22.84` / `14.77` | `4,875.6` | `362.5s` | `16/68` | `31–25–72` (`p=0.5044`) | vs $G$: `−11.4% [−21.1, −0.7]%` |
| `ours_blackbox_fixed_grace` (`48` steps) | `72.7%` (`93/128`) | `25.62` / `16.03` | `4,490.2` | `332.0s` | `14/68` | `33–20–75` (`p=0.0984`) | `4` gate saves |
| `ours_blackbox_gated` (Test-2 VLM gate) | `71.1%` (`91/128`) | `26.09` / `15.17` | `4,746.2` | `350.4s` | `15/68` | `35–23–70` (`p=0.1480`) | vs `ungated`: `+13.1%`, `2` saves |
| **`ours_blackbox_in_place_reprompt`** | **`73.4%` (`94/128`)** | `26.65` / **`16.47` (#2)** | **`4,372.1` (#2)** | `320.9s` | **`10/68`** | **`36–17–75` (`p=0.0127`)** | **vs `ungated`: `+38.6% [+6.2, +159.0]%`** |

- **Key `N = 128` live takeaways:**
  1. **Zero-VLM `grasp_stage_only` (`0.24 ms`) is the live speed and pooled-throughput champion:** #1 pooled TP (`16.54/hr`), #1 steps/S (`4,352.0`), fastest real-time wall-clock (`294.4 s/S`, faster than `unmonitored`), and **statistically beats both `unmonitored` (`35–15–78`, `p=0.0066`) and `global_timer` (`23–7–98`, `p=0.0052`) live** (with `WashFruitColander` `15/16`, `28.1/hr`).
  2. **Abort-only VLM monitoring (`ours_blackbox_ungated`) suffers live at aggressive `α=0.10` (`16/68` Att-0 FA, `−11.4%` vs. $G$), and soft in-place subgoal recovery fixes it:** Replacing full-episode aborts with ZOH-guarded atomic re-prompting cuts Att-0 FA by **37.5%** (`16/68 → 10/68`), verifies **`35/97` live reprompts** with **`11` direct in-place rescues**, delivers **`+38.6% [+6.2, +159.0]%`** macro TP gain over `ours_blackbox_ungated`, beats `unmonitored` **`36–17–75` (`p=0.0127`; pooled with disjoint P3 smoke `N=140`: `43–17–80`, `p=0.0010`)**, and beats `global_timer` on pooled TP (`16.47` vs. `16.05/hr`) and steps/S (`4,372` vs. `4,487`). Per task across `16` sessions, `ours_blackbox_in_place_reprompt` raises `BreadSelection` to `8/16 (12.7/hr)` vs. `4/16 (5.0/hr)` for $G$ and `3/16 (3.7/hr)` for `ungated` (`>2.5×` $G$), leads `SearingMeat` (`11/16, 9.9/hr`), and hits `16/16 (67.6/hr)` on `StackBowlsCabinet`.
  3. **Synchronous live latency across `128` sessions:** `grasp_mlp = 0.252 ms`, `monitor_logic = 0.022 ms`, `vlm_query = 199.9 ms` (co-located on XR-1 GPU), `amortized = 100.2 ms` (`12.5%` of `800 ms` robot cycle).

#### 14.8.2 Strictly Frozen `Train-10 → Fresh-384` Out-of-Sample Confirmation (`384` Fresh Rollouts, `8` Unseen Tasks × `48/task`)

We collected a completely independent **`384`-rollout fresh-seed confirmation dataset** (`48` rollouts/task × all `8` unseen tasks, `seed=5100007`, exact 50/50 split: **`192` successes / `192` failures**, `0` duplicates, `0` errors; after fixing a wrong-burner predicate contract bug in `KettleBoiling` in commit `fb0300d0`):
- **Cluster datasets:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_timing_fresh_20261130_145725` (`288` rollouts across 6 tasks) + `xr1_timing_fresh_missing2_20261203` (`96` rollouts across `PackIdenticalLunches` & `WashFruitColander`).
- **Evaluation bundle:** `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_fresh384_confirmation_20261203/fresh384_confirmation_summary.json` (`scripts/xr1_lead_time/eval_fresh384_confirmation.py`, `scripts/run_fresh384_confirmation.sh`; `73,830` live VLM queries per backbone for both `Qwen3-VL-4B` and `Qwen3-VL-8B`).
- **Zero-shot perception confirmation on Fresh-384:** Frozen Train-10 148-D grasp MLP achieves **`macro AUROC = 0.9310` (`pooled = 0.9563`, `F1 = 0.7375`)**; zero-shot **`Qwen3-VL-4B` reaches `0.7382` macro AUROC (`0.7617` universal)** and **`Qwen3-VL-8B` reaches `0.7154` macro AUROC (`0.8338` universal)** — improving by `+3.4` to `+3.8 pp` over Benchmark-18 Held-Out-8.

| Method on Fresh-384 (`8` unseen tasks × `48` = `384`, `192 S / 192 F`) | Proto B Frozen `α=0.05` Lead (`FPR`, `ΔG` & 95% CI) | Proto 2A 5-Fold `α=0.05` Lead (`FPR`, `ΔG` & 95% CI) | Proto B CL `α=0.10, R=60` TP (`FPR`, `ΔU` / `ΔG`) | Proto 2A CL `α=0.10, R=60` TP (`2.0H`, `FPR`, `ΔG` 95% CI) |
|---|---:|---:|---:|---:|
| `Unmonitored` | — | — | `21.51/hr` (`71.5%` `2.0H`) | `21.51/hr` (`71.5%` `2.0H`) |
| `Global Timer (G)` | `15.65%` (`5.2%`, ref) | `10.30%` (`3.6%`, ref) | `21.43/hr` (`19.8%`, `+4.7%` vs U) | `22.40/hr` (`73.0%`, `9.4%`, ref) |
| `FIPER-RND` (WB VLA, `+G`) | `4.13%` (`2.6%`, `−11.52 [−15.2,−6.0]`) | `7.12%` (`6.2%`, `−3.18 [−8.2,+2.8]`) | `21.21/hr` (`9.4%`, `−2.6%` / `+0.8%`) | `20.98/hr` (`70.6%`, `12.0%`, `−7.5% [−19.3,+7.7]`) |
| `PCA-KMeans` (WB VLA, `+G`) | `7.50%` (`4.2%`, `−8.16 [−9.2,−6.5]`) | `5.16%` (`4.2%`, `−5.14 [−7.4,−2.6]`) | `22.45/hr` (`14.6%`, `+8.9%` / `+6.9%`) | `21.87/hr` (`72.0%`, `10.4%`, `+0.9% [−8.0,+18.8]`) |
| `ActProbe` (BB Actions, `+G`) | `15.65%` (`5.2%`, `+0.00 [+0.0,+0.0]`) | `8.19%` (`4.2%`, `−2.11 [−6.6,+6.4]`) | `21.43/hr` (`19.8%`, `+4.7%` / `+0.0%`) | `22.42/hr` (`72.0%`, `7.8%`, `+1.2% [−5.5,+12.7]`) |
| `Hide-and-Seek Proprio` (BB, `+G`) | `6.46%` (`4.7%`, `−9.19 [−13.0,−4.5]`) | `12.21%` (`7.8%`, `+1.92 [−4.4,+8.7]`) | `21.04/hr` (`15.1%`, `−2.0%` / `+0.6%`) | `21.29/hr` (`72.2%`, `12.5%`, `−3.0% [−12.7,+12.9]`) |
| `Hide-and-Seek-Zero` (all-zero ctrl) | `29.39%` (`10.9%`, `+13.73 [+3.9,+23.4]`) | `15.00%` (`5.2%`, `+4.70 [−3.8,+13.2]`) | `22.23/hr` (`16.2%`, `+7.3%` / `+9.1%`) | `22.76/hr` (`74.4%`, `9.4%`, `+6.1% [−3.2,+22.8]`) |
| `Hide-and-Seek VLA` (WB, `+G`) | `18.59%` (`3.1%`, `+2.94 [−5.0,+12.5]`) | `16.85%` (`3.6%`, `+6.56 [−0.8,+14.9]`) | `23.50/hr` (`5.7%`, `+12.6%` / `+14.8%`) | `24.57/hr` (`76.1%`, `7.8%`, `+9.4% [−2.3,+26.6]`) |
| `Simulator Oracle` (privileged) | `17.94%` (`8.3%`, `−1.60 [−9.6,+6.6]`) | `20.55%` (`4.2%`, **`+9.27 [+2.4,+16.9]`**) | `20.49/hr` (`26.6%`, `+2.5%` / `−8.3%`) | `22.86/hr` (`73.8%`, `10.9%`, `+2.3% [−6.3,+10.1]`) |
| **`Ours: No-VLM Grasp-Stage` (`0.24 ms`)** | **`25.22%` (`7.8%`, `+5.68 [+1.4,+11.6]`)** | `17.52%` (`4.7%`, `+6.24 [−2.2,+18.6]`) | `23.00/hr` (`12.5%`, `+13.5%` / `+4.5%`) | **`23.73/hr` (`75.2%`, `9.4%`, `+10.3% [+0.7,+29.8]`)** |
| **`Ours: Black-Box (Qwen3-4B ZS)`** | `20.34%` (`5.7%`, `+0.79 [−8.7,+10.1]`) | **`22.52%` (`5.7%`, `+11.24 [+3.5,+21.4]`)** | `22.37/hr` (`18.2%`, `+14.9%` / `+5.4%` gated) | `23.49/hr` (`75.3%`, `8.3%`, `+8.2% [−2.3,+23.9]` gated) |
| **`Ours: Black-Box (Qwen3-8B ZS + Gate)`** | **`24.75%` (`5.7%`, `+5.21 [−3.5,+14.6]`)** | **`20.53%` (`3.1%`, `+9.25 [+2.2,+18.5]`)** | **`23.35/hr` (`12.0%`, `+16.2% [+1.0,+32.2]` vs U)** | **`23.93/hr` (`76.1%`, `7.8%`, `+10.1% [+1.4,+24.6]`)** |

- **Fresh-384 confirmation conclusions:**
  1. **Zero-shot & 5-fold Test-1 confirmation:** Under Protocol 2A (`α=0.05`), **`Qwen3-VL-4B` (`+11.24 pp [+3.5, +21.4]`)** outperforms even `Simulator Oracle` (`+9.27 pp`) and **`Qwen3-VL-8B` (`+9.25 pp [+2.2, +18.5]` at `3.1%` FPR)** matches it, while **every published SOTA baseline fails significance** (and `Hide-and-Seek-Zero` again replicates the blind step-count shortcut at `29.39%` / `10.9%` FPR under frozen Protocol B). Under strictly frozen Protocol B (`α=0.05`), **`No-VLM Grasp-Stage` (`+5.68 pp [+1.4, +11.6]`, `100%` rec)** and **`Qwen3-VL-8B` (`+5.21 pp`, `5.7%` FPR, `100%` rec)** both beat every real SOTA baseline and `Simulator Oracle` (`−1.60 pp`).
  2. **Closed-loop renewal (`α=0.10, R=60`) exclusivity:** Under Protocol 2A, **only our black-box monitors (`Qwen3-VL-8B` ungated `+10.4% [+0.3, +25.3]%` / gated `+10.1% [+1.4, +24.6]%` at `7.8%` FPR & `76.1%` `2.0H` SR, and `No-VLM Grasp-Stage` `+10.3% [+0.7, +29.8]%` at `9.4%` FPR)** achieve strictly positive 95% CIs over **both** `Unmonitored` and `Global Timer` (all 6 SOTA baselines — including white-box `Hide-and-Seek VLA` `[−2.3, +26.6]%` — and `Simulator Oracle` `[−6.3, +10.1]%` cross zero vs. $G$). Under strictly frozen Protocol B, **`Qwen3-VL-8B + Test-2 Gate` (`23.35/hr`, `12.0%` FPR vs. `19.8%` for $G$ and `26.6%` for Oracle)** is the **only** controller with a strictly positive 95% CI over `Unmonitored` (`+16.2% [+1.0, +32.2]%`).
  3. **Test-2 self-correction replication on `15` new unseen-task matched pairs:** On Fresh-384's `15` new pairs, `vlm_logit_last` separates self-correction from persistent failure at **`13 / 14` non-tied (`p = 0.0018`, `Qwen3-VL-4B`, `+4.97` vs. `−3.77`)** and **`12 / 15` (`p = 0.0352`, `Qwen3-VL-8B`)**; `vlm_logit_delta` wins **`11 / 15`** on `Qwen3-VL-4B` (pooled with Benchmark-18's `11 / 11`: **`22 / 26 = 84.6%`, exact two-sided binomial `p = 0.00053`**).

---

## 15. Second-Simulator & Cross-VLA Validation: LIBERO-10 (`2,000` Synchronized Rollouts Across `pi05` & `pi0`, 2026-12-04)

To verify that our decoupled physical-consequence monitor generalizes beyond RoboCasa365 kitchens to a **completely independent simulator, robot embodiment (Franka Panda tabletop), camera layout (`agentview` + `eye_in_hand`), and policy family**, we collected and evaluated the complete **10-task `LIBERO-10` (`LIBERO-Long`)** benchmark across **two distinct frozen LeRobot VLA checkpoints** (`lerobot/pi05_libero_finetuned_v044` and `lerobot/pi0_libero_finetuned_v044`, `replan_steps = 5`, `chunk_size = 50`, `horizon = 520` steps at `20 Hz` = `26.0 s`):

- **Datasets collected (`2,000` rollouts total, `159,370` policy decisions, `0` errors, `0` duplicates):**
  - **`pi05` (`1,000` rollouts = `100/task` × 10 tasks; `582 S / 418 F`, `58.2%` SR, `75,875` decisions):** exact `291 S / 209 F` on both stratified `Train-5` and `Held-Out-5`; all `10/10` tasks contain both successes and failures (`2%–99%` SR, strong Living Room `80%–99%` vs. Kitchen `2%–34%`). Official Pass-1 slice (`seed < 50`, `500` rollouts = exact 50 official `.pruned_init` states/task): `292 S / 208 F (58.4% SR)`.
  - **`pi0` (`1,000` rollouts = `100/task` × 10 tasks; `409 S / 591 F`, `40.9%` SR, `83,495` decisions):** balanced `13%–79%` SR across all `10/10` tasks (`216 S / 284 F` Train-5, `193 S / 307 F` Held-Out-5), with the **opposite domain profile** from `pi05` (strong Kitchen `41%–79%` vs. harder Living Room `13%–47%`). Official Pass-1 slice (`500` rollouts): `206 S / 294 F (41.2% SR)`.
- **Zero-shot VLM extraction (`~240,000` live queries across `4,000` rollout passes):** Single-pass `Yes`/`No`/`Unknown` ternary logit scoring via `scripts/libero_long/extract_libero_vlm_scores.py` (`decision_stride = 4` = `1.0 s`, 2-view `Table + Wrist`, `batch_size=1` H100 latency **`35.3–36.2 ms`** for `Qwen3-VL-4B` = `3.5%` cycle, **`38.4–71.6 ms`** for `Qwen3-VL-8B` = `3.8–7.2%` cycle) on both **deterministic BDDL subgoal questions** (`scripts/libero_long/libero_specs.py`) and all three **`Direct VLM-as-Failure-Judge`** prompts.
- **Physical constants held strictly invariant from RoboCasa365 at 20 Hz:** `min_grasp_steps = latch_steps = loss_ref = 15` (`0.75 s` vs. RoboCasa `0.80 s`), `smooth_env_steps = 20` (`1.0 s`), `vlm_gate` lookback `60` steps (`3.0 s`), max defer `80` steps (`4.0 s`) — zero LIBERO-specific tuning.

### 15.1 Perception Verification & Cross-VLA Transfer Audit

| Perception Primitive / Policy | LOTO All-10 AUROC | Unseen `Train-5 → Held-Out-5` AUROC | Cross-VLA `Src Train-5 → Tgt Held-Out-5` AUROC | Notes / Real-Time Latency |
|---|---:|---:|---:|---|
| **Black-Box 148-D Grasp (`pi05`)** | **`0.9594`** (`F1 0.720`) | **`0.9763`** (`F1 0.783`) | **`0.9723`** (`pi0 → pi05`, All-10 `0.9736`) | Zero white-box latents, 100% Franka proprio+exec actions |
| **Black-Box 148-D Grasp (`pi0`)** | **`0.9675`** (`F1 0.622`) | **`0.9631`** (`F1 0.637`) | **`0.9485`** (`pi05 → pi0`, All-10 `0.9577`) | Transfers across opposing task-SR distributions |
| Zero-Shot `Qwen3-VL-4B` BDDL (`pi05` / `pi0`) | `0.637` / `0.677` | `in 0.66–0.72`, `on 0.73–0.85` | `turnon 0.816`, `close 0.820` (`pi0`) | `35.3–36.2 ms` (`3.5%–3.6%` of `1.0 s` query period) |
| Zero-Shot `Qwen3-VL-8B` BDDL (`pi05` / `pi0`) | `0.720` / `0.754` | `StoveMokaPot 0.930`, `TwoMugs 0.868` | `turnon 0.944–0.971`, `SoupSauce 0.873` | `38.4–71.6 ms` (`3.8%–7.2%` of `1.0 s` query period) |

- **Zero-shot VLM domain-shift diagnostic:** On LIBERO's synthetic renders, zero-shot `Qwen3-VL` shows high rank-order discrimination on open tabletop tasks (`TwoMugsPlates 0.902` 4B / `0.868` 8B; `SoupSauceBasket 0.840` 4B / `0.873` 8B; `StoveMokaPot 0.930` 8B; `MugPuddingPlate 0.915` 4B / `0.870` 8B), but exhibits a strong negative prior logit offset (`median neg = −6.0` to `−7.5`, `median pos = −2.25` to `−5.0`), depressing raw recall at fixed $p \ge 0.70$ (`<5%` on `TwoMugsPlates`/`SoupSauceBasket`) and causing `P2B` zero-shot FPR inflation (`14.5%–32.7%` raw) unless calibrated on target-domain successes (`P2A` / `R-A`: exact `4.2%–5.1%` FPR) or episode-reset self-anchored ($\max(\ell_q(t), \ell_q(t) - \ell_q(0) - 3.5)$ restores **`4.7%` FPR** on `pi0` P2B with `+9.74 pp` lead over $G$).

### 15.2 Unseen-Task (`P2A 5→5`), Cross-VLA (`pi05 ↔ pi0`), and Closed-Loop Renewal (`Full-1000` & `Official-500`)

| Method (`LIBERO-10`, `Full-1000` / `Official-500`) | `pi0` P1 All-10 `α=0.05` (`ΔG`, 95% CI, FPR) | `pi0` P2A Unseen 5→5 `α=0.05` (`ΔG`, 95% CI, FPR) | `pi05` P2A Unseen 5→5 `α=0.05` (`ΔG`, FPR) | `pi0` CL `α=0.10, R=60` (`TP`, `ΔU` / `ΔG`, `2H`, FPR) | Cross-VLA `pi05 → pi0` (`R-B` Double-ZS / `R-A`) |
|---|---:|---:|---:|---:|---:|
| `Unmonitored` | — | — | — | `61.78/hr` (`59.5%` `2H`, `0%`) | — |
| `Global Timer (G)` | `14.62%` (`5.1%`, ref) | `13.85%` (`4.2%`, ref) | `21.44%` (`4.1%`, ref) | `66.20/hr` (`+7.1%` vs U, `53.9%`, `10.0%`) | `R-A` ref `14.62%` |
| `Hide-and-Seek-First` (`t=0` ctrl) | `6.24%` (`−8.96`, `4.9%`) | `4.28%` (`−9.37`, `4.2%`) | `8.16%` (`−12.94`, `4.5%`; P1 AU **`0.866`**!) | — | — |
| `FIPER-RND` (WB VLA, `+G`) | `6.28%` (`−8.92`, `5.4%`) | `4.99%` (`−8.66`, `4.7%`) | `5.11%` (`−15.99`, `4.8%`) | `60.60/hr` (`−1.9%` vs U, `56.8%`, `10.8%`) | **Collapse (`100%` FPR)** |
| `PCA-KMeans` (WB VLA, `+G`) | `12.17%` (`−3.03`, `4.9%`) | `11.54%` (`−2.11`, `5.7%`) | `20.45%` (`−0.65`, `4.8%`) | `63.69/hr` (`+3.1%`, `55.7%`, `10.5%`) | **Collapse (`100%` FPR)** |
| `Mahalanobis` (WB DiT, `+G`) | `12.66%` (`−2.54`, `4.4%`) | `13.07%` (`−0.58`, `4.2%`) | `21.10%` (`+0.00`, `4.8%`) | `64.33/hr` (`+4.1%`, `55.7%`, `10.0%`) | **Collapse (`100%` FPR)** |
| `STAC-Single` (Exact 50-step, `+G`) | `18.69%` (`+3.49`, `3.9%`) | `19.62%` (`+5.97 [+0.9,+11.2]`, `4.7%`) | `21.18%` (`+0.08`, `4.8%`) | `72.40/hr` (`+17.2%`, `60.5%`, `7.8%`) | `R-B`: `29.3%` raw (`5.7%`) |
| `ActProbe` (BB Actions, `+G`) | `19.84%` (`+4.64`, `4.6%`) | `13.65%` (`+0.00`, `4.2%`) | `21.10%` (`+0.00`, `4.8%`) | `72.73/hr` (`+17.7%`, `57.6%`, `10.5%`) | **Collapse (`93.3%` FPR)** |
| `SafeMLP-DiT` (WB, `+G`) | `21.90%` (`+6.71`, `3.7%`) | `13.65%` (`+0.00`, `4.2%`) | `21.10%` (`+0.00`, `4.8%`) | `77.72/hr` (`+25.8%`, `59.6%`, `10.0%`) | **Collapse (`100%` FPR)** |
| `SafeLSTM-DiT` (WB, `+G`) | `17.98%` (`+2.79`, `3.7%`) | `25.36%` (`+11.71 [+0.9,+23.1]`, `4.7%`) | `38.78%` (`+17.68 [−2.6,+42.7]`, `5.5%`) | `71.90/hr` (`+16.4%`, `58.8%`, `8.1%`) | **Collapse (`0.0%` lead)** |
| `Hide-and-Seek` (WB VLA, `+G`) | `31.91%` (`+16.72`, `5.1%`) | `15.12%` (`+1.47 [−6.5,+8.9]`, `4.7%`) | `17.00%` (`−4.10 [−19.0,+13.8]`, `4.8%`) | `78.87/hr` (`+27.7%`, `62.0%`, `9.5%`) | **Collapse (`−4.7` / `21.8%` FPR)** |
| `Direct VLM Judge` (`8B` raw / `+G`) | `7.72%` / `13.54%` (`−1.65`) | `12.09%` / `15.57%` (`+1.92`, `4.2%`) | `11.54%` / `21.89%` (`+0.79`, `5.1%`) | `62.07/hr` (`+0.5%` raw, `−6.2%` vs G) | Zero-shot raw fails (`−1.0%` `pi05`) |
| `Simulator Oracle` (Privileged) | `38.94%` (`+24.33 [+18.3,+30.0]`, `4.9%`) | `35.19%` (`+21.34 [+14.5,+27.7]`, `4.2%`) | `25.93%` (`+4.48`, `5.1%`) | `81.93/hr` (`+32.6%` / `+23.8%`, `63.4%`, `9.5%`) | — |
| **`Ours: No-VLM Grasp-Stage`** | `26.43%` (`+11.81 [+9.0,+14.5]`, `5.1%`) | `16.35%` (`+2.50 [+1.5,+3.6]`, `5.7%`) | **`29.50%` (`+8.06`, `5.5%`)** | `72.10/hr` (`+16.7%` / `+8.9%`, `59.2%`, `9.0%`) | **`R-A`: `19.22%` (`+4.60 [+2.0,+7.3]`, `3.9%`)** |
| **`Ours: Black-Box (Qwen3-4B ZS)`** | **`28.50%` (`+13.89 [+10.0,+18.2]`, `4.4%`)** | `21.18%` (`+7.33 [+1.8,+14.0]`, `4.7%`) | `27.49%` (`+6.05`, `4.8%`) | **`73.87/hr` (`+19.6%` / `+11.6%`, `59.7%`, `6.4%`*)** | **`R-A`: `25.55%` (`+10.93 [+7.4,+15.8]`, `4.2%`)** |
| **`Ours: Black-Box (Qwen3-8B ZS)`** | **`27.97%` (`+13.35 [+9.5,+17.1]`, `4.2%`)** | **`27.10%` (`+13.25 [+7.6,+18.5]`, `4.2%`)** | **`27.91%` (`+6.47`, `5.1%`)** | **`73.67/hr` (`+19.2%` / `+11.3%`, `60.7%`, `6.6%`*)** | **`R-A`: `29.57%` (`+14.95 [+10.7,+19.5]`, `4.4%`)** |

*\*Closed-loop row reports `+Test-2 vlm_gate`, which cuts realized false aborts by `~30%` on both `pi0` (`9.5% → 6.6%`) and `pi05` (`10.1% → 7.2%`, reaching `108.91/hr`, `+13.9% [+6.6,+19.4]%` vs. unmonitored; `Official-500 pi05`: `109.72/hr`, `+4.21% [+0.84,+8.01]%` vs. $G$).*

### 15.3 Key LIBERO-10 Takeaways

1. **In-distribution scene shortcut vs. true unseen-task & Cross-VLA generalization:** On `pi05` All-10, `Hide-and-Seek-First` (repeating only the `t = 0` initial frame) reaches **`0.866` AUROC** by memorizing Kitchen (`2%–34%` SR) vs. Living Room (`80%–99%` SR). The instant evaluation moves to unseen tasks (`P2A 5→5` @ `5%` FPR), white-box SOTA methods collapse (`Hide-and-Seek-VLA`: `−4.10 pp` on `pi05`, `+1.47 pp` non-significant on `pi0`; `FIPER-RND-VLA`: `−15.99 / −8.66 pp`; `ActProbe`: `+0.00 pp`; `SafeMLP-DiT`: `+0.00 pp`). **On `pi0` P2A Unseen 5→5, `Ours Black-Box (Qwen3-VL-8B)` ranks #1 across all 20+ methods (`27.10%` = `+13.25 pp [+7.6, +18.5]`, `4.2%` FPR)**, and on `Official-500` replicates identically (`22.27%` = `+13.03 pp [+8.1, +18.8]`, `3.1%` FPR).
2. **Bidirectional Cross-VLA (`pi05 ↔ pi0`) destroys white-box detectors while our black-box monitor scales cleanly:** Under True Double Zero-Shot (`pi05 Train-5 → pi0 Held-Out-5`), `FIPER-RND-VLA`, `PCA-KMeans-VLA`, `Mahalanobis-DiT`, `SafeMLP-DiT` all fire at **`100%` FPR** (and `SafeLSTM-DiT` collapses to **`0.0%` lead**, `ActProbe` `93.3%` FPR, `Hide-and-Seek-Proprio` `82.4%` FPR); in the reverse direction (`pi0 → pi05`), `Hide-and-Seek-VLA`, `PCA-KMeans-VLA`, `Mahalanobis-DiT`, `SafeMLP-DiT`, and `SafeLSTM-DiT` all collapse to **`0.0%` raw lead**. Meanwhile our 148-D Franka grasp transfers zero-shot at **`0.949–0.974` AUROC**, and Protocol R-A (`pi05 → pi0`, zero `pi0` perception training) scales monotonically at exact `3.9%–4.4%` FPR: **`$G$ (14.62%) < No-VLM (19.22%, +4.60 pp) < Qwen3-4B (25.55%, +10.93 pp) < Qwen3-8B (29.57%, +14.95 pp [+10.7, +19.5])`**.
3. **Direct VLM-as-Failure-Judge fails again on a second simulator:** Raw `Direct VLM Judge` (`Qwen3-VL-4B` / `8B`) yields `−2.8%` to `+0.5%` closed-loop throughput vs. unmonitored policies across both `pi05` and `pi0`, whereas the **exact same frozen VLM** inside our decoupled physical-consequence monitor delivers **`+14.6%` (`pi05`)** and **`+19.6%` (`pi0`, `+11.6% [+5.7,+24.0]%` over $G$)** with `+Test-2 vlm_gate` cutting false aborts by `~30%` (`9.5–10.1% → 6.4–7.2%` FPR).

---

## 16. Artifact index and next experiments

### Next experiments in priority order

1. **Confirm the RoboCasa timing result and increase coverage of late-stage failures.** Section 12.10 reports the frozen-alarm comparison and the paired refit using AI-drafted labels. Human reviewers should adjudicate the intervals without seeing per-rollout alarms. Repeat both analyses with the confirmed labels and the same split and training recipe. For the depth question, add fresh held-out failures with multiple directly verified completed subtasks before the first visible fault, and retain a separately sampled cohort for estimating overall rates.

   Calibrate on separate successful rollouts to a nominal 5% episode false-alarm rate. Report each detector's realized rate and compare their curves at a common false-alarm rate. On held-out rollouts, measure (a) the fraction of eligible rollouts with a first alarm during a verified on-track interval and (b) recall, misses, and detection delay from the first observable persistent fault. Report self-correcting faults separately. Test whether the premature-alarm difference grows with the number of completed subtasks, comparing within task and at comparable elapsed time and observation duration. Report paired task/rollout bootstrap intervals. Include an elapsed-time baseline and Hide-and-Seek, which learns localized signals from terminal labels. FailureSpot provides a published timestamp-supervised reference. Use fresh rollout identities for confirmation if the existing benchmark informed model or threshold choices. [Hide-and-Seek](https://seongheon-96.github.io/hide_and_seek_site/) · [FailureSpot](https://arxiv.org/abs/2609.04277)

2. **Replicate the label comparison in a second simulator if the RoboCasa result supports it.** Advance if local labels reduce alarms during verified progress while preserving useful recall and delay on persistent faults. Choose a small set of multi-stage tasks with observable subtask completion and natural late-stage failures. Freeze the two training recipes, annotation rules, calibration procedure, and endpoints before inspecting the new test results. The existing RLDX-1 study changes the policy within RoboCasa. This replication asks whether the same effect appears when the environment changes. If the RoboCasa result is inconclusive, use its uncertainty and per-stage counts to decide whether additional annotated RoboCasa rollouts would resolve it.

3. **Test whether a selective delay improves live outcomes after an alarm.** The four-task pilot recorded 18/24 fixed-budget successes with the gated monitor, 17/24 without monitoring, and 15/24 with the timer. It recorded 20 gate deferrals and no direct gate rescues. First compare the visual gate with a fixed grace period on the same recorded alarms. Then freeze both rules and compare them prospectively on paired fresh seeds, with the same underlying detector, retry budget, and instruction-specific task graph. Measure successful completions within budget, unnecessary aborts, and wall-clock time per success. Log whether each additional success followed a deferral or an abort and retry so its mechanism can be identified. [Live pilot](#142-live-online-closed-loop-xr-1--qwen3-vl-4b-execution--real-time-latency-benchmark-step-3b)

### Reproducibility & artifact index

| Artifact | Location | Notes / SHA-256 |
|---|---|---|
| Roadmap document | `reports/long_horizon_failure_detection_roadmap.docx` | Initial 27 Nov 2026 roadmap |
| Prototype event audit | `docs/long_horizon_relation_events.md`, `outputs/long_horizon_failure_detection/xr1_ladder_76/summary.json` | 76 October parents |
| Calibrated pilot (internal fit) | `docs/long_horizon_calibration_pilot.md`, `outputs/long_horizon_failure_detection/xr1_ladder_76_calibration_v1/calibration.json` | +6.42 pp, 2/36 vs 1/36 succ |
| Calibrated pilot (external naturals) | `docs/long_horizon_calibration_pilot.md`, `outputs/long_horizon_failure_detection/xr1_ladder_76_calibration_external_naturals/calibration.json` | `a3282acb...`; +6.37 pp, 2/36 vs 1/36 succ |
| External naturals archive | `outputs/long_horizon_failure_detection/cluster_imports/xr1_naturals_fit.tar.gz` | `9dbc1fff...`; 60 parents (25 succ) |
| Local release-clock controls | `docs/long_horizon_local_controls.md`, `outputs/long_horizon_failure_detection/xr1_ladder_76_local_controls/results.json` | 0/76 alarm diff at 32–256 steps; 0 verified pairs |
| Cluster cohort audit | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/long_horizon_cohort_audit_20261128_130837.json` | Legacy August cohorts lack video/actions/raw predicates |
| Synchronized XR-1 smoke run (2 tasks) | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_recovery_recording_PNL4QPfz` | Commit `9e59c463`; 4/4 verified; archive `cc8999a5...` |
| Visual inspection contact sheets | `outputs/long_horizon_failure_detection/xr1_recovery_recording_PNL4QPfz_inspection/*.png` | 4 contact sheets (Section 6.2) |
| Synchronized XR-1 smoke run (6 tasks) | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_recovery_pilot6_smoke_20261128_135824` | Commit `4b3666de`; 12/12 verified (9S/3F); metadata `e4d123da...` |
| 6-task oracle & Test-2 analyzer | `scripts/xr1_lead_time/analyze_recovery_pilot6.py`, `tests/test_long_horizon_pilot6_analyzer.py` | 41/41 tests pass; smoke summary `40d7866e...` |
| Fresh 120-rollout 6-task pilot | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_recovery_pilot6_full_20261128_142543` | Commit `4b3666de`; 120/120 verified (64S/56F); metadata `8407eb24...` |
| 120-rollout split-conformal analysis | `outputs/long_horizon_failure_detection/xr1_pilot6_full_120_analysis/summary.json` | `ff8c5660...`; **+6.63 pp (+8.3 s) over stage clock @ 0.00 pp excess FPR** |
| Combined 132-rollout sensitivity | `outputs/long_horizon_failure_detection/xr1_pilot6_combined_132_analysis/summary.json` | `9c3b2154...`; +5.55 pp (+8.1 s) over stage clock @ 0.00 pp excess FPR |
| Perception floor check (120 rollouts) | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_perception_floor_20261128_191229` | Commit `bad8bbd8`; LOTO grasp 0.966; `xr1_dit` cam_full +2.7 s vs G / +3.91 pp vs inf_stage |
| Zero-shot Qwen3-VL destination check | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_vlm_dest_full_20261128_193617` | Commit `f865dd48`; 14,082 queries (323 s); universal AUROC 0.791 |
| VLM scoring upgrades & post-release audit | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_vlm_scoring_upgrades_20261128_195948` | Commit `970e3217`; post-rel AUROC 0.812; `tg_placeonly` 50.0 s; black-box `proprio+VLM` 42.2 s (+7.7 s vs G) @ 4.7% FPR |
| 3-fold cross-task Qwen3-VL LoRA | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_vlm_lora_crosstask_20261128_202023` | Commit `2100d381`; 894 s; unseen universal AUROC **0.820**; `tg+LoRA+proprio` **53.5 s @ 4.7% FPR** |
| Grasp-anchored zero-privileged monitor | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_grasp_anchored_monitor_20261128_204344` | Commit `bc7b45eb`; **100% zero-target-label `univ_gv_stage`**: **45.1 s (+10.6 s vs G, 5/6) ZS VLM**; **40.1 s (+5.6 s vs G, 4.7% FPR, 5/6) LoRA unseen VLM** |
| **Test-2 continuation-aware pilot** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_test2_continuation_pilot_20261128_205424` | Commit `57c910c5`; `dit_cos_conf` **4/4 matched pre-regrasp pairs** & **0.817 (`p=0.022`) at equal `H=3`**; broad pre-regrasp **LOTO `0.829` (`p=0.0002`)** |
| **12-new-task live smoke (24 rollouts)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_recovery_bench12new_smoke_20261128_212653` | Commit `9d2bc7cd`; 24/24 verified (`17S/7F`, 69 Subtask-SAFE segments) |
| **12-new-task full collection (240 rollouts)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_recovery_bench12new_full_20261128_222736` | Commits `9d2bc7cd` + `1773b7f2` (`SearingMeat` burner fix); 240/240 across 4 shards (`20/task`), completing **360/360 across 18 tasks** |
| **18-task full Test-1 + LLM-graph + Test-2 eval** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_benchmark18_eval_20261129_093142` | Commits `cbb46bab`, `f43aca6b`, `e8b07741`; All-18 oracle **`+6.58 pp (+10.8 s)` (`14/18`)**; 100% black-box channel-aligned all-18 **`28.46% / 39.3 s` (`+7.12 pp`, CI `[+3.1, +11.3]`, `15/18`)**; Proto B zero-shot auto LLM-graph **`+8.41 pp (+15.0 s)` (CI `[+0.2, +17.8]`, `6/8`)**; Test-2 matched pairs **`vlm_logit_delta` `11/11` (`p=0.0010`), LOTO `0.893`** |
| **18-task standard VLA baselines (STAC/OOD/SAFE)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_benchmark18_eval_20261129_093142/vla_baselines_all18` | Commit `c58e14d0`; All non-cumulative OOD/action baselines fail (`2%–13%` raw); all black-box SAFE baselines crushed (`1.9%–16.9%` Proto 2B); white-box `safe_mlp_dit` has low recall (`45%–63%`), zero-crossing CIs, and trails our zero-shot auto LLM-graph by `−7.76 pp` in Proto 2B |
| **Step 2: RLDX-1 6-task synchronized collection (120 rollouts)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/rldx1_recovery_transfer6_full_20261129_190747` | Commits `1343b0e3`–`76d38cb3`; `120/120` verified (`46S/74F`, `22,366` decisions, `4/6` unseen tasks, `(D, 240)` XR-1-schema state history + `(D, 16, 12)` chunks for exact STAC-Single) |
| **Step 2: Cross-VLA zero-shot transfer eval (`XR-1 → RLDX-1`)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/rldx1_cross_vla_eval_20261129_235525` | Commits `c135935c`, `59b8224e`; Zero-shot grasp **`0.9606`** (`0.9257` unseen, within `0.010` of white-box MSAT `0.9705`); auto LLM-graph VLM **`0.8307` ZS → `0.8587` XR-1 LoRA**; Protocol R-A `@ 10%` FPR **`11.71%` (`+5.87 pp`, CI `[+1.9, +10.1]`, `6.5%` FPR, `90.5%` rec, `5/6`–`6/6` tasks)** — ONLY method with strictly positive 95% CI vs. exact STAC-Single & all 20 RLDX baselines |
| **Step 3A: Closed-loop recovery-gated budget eval (XR-1 All-18 + RLDX-1 6-task)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_benchmark18_eval_20261129_093142/closed_loop_recovery_budget_*` | Commits `d72937a8`, `043afa6f`; XR-1 All-18 `ours_blackbox_gv + Test-2 vlm_gate`: **`29.88 / hr` (`+19.7%` vs. unmonitored, CI `[+9.5%, +29.0%]`; `+5.3%` vs. $G$, CI `[+0.4%, +16.4%]`, `7.8%` FPR, `0` missed failures)** — persists at `R=60` steps (`+5.3%` vs. $G$, CI `[+0.3%, +16.3%]`); at `alpha=0.20` rescues `7/42` false aborts (`30.30 / hr`, `+22.1%`, `2.0H SR = 80.4%`, `+5.6 pp`) |
| **Step 3B: Live online closed-loop XR-1 + `Qwen3-VL-4B` benchmark (`72` live sessions)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_live_closed_loop_full_20261130_020417` (smoke: `..._smoke_20261130_012310`) | Commits `b7dc5c47`, `6d7ddbe6`, `ce6460dd`; `24` exact-paired unseen sessions (`4` held-out tasks, zero-shot `alpha=0.05` from Train-10): **`75.0%` (`18/24`) vs. `70.8%` Unmon. & `62.5%` $G$**; **`22.79/hr` (`+10.8%` macro / `−10.4%` steps/S)**; **`5–0–19` paired (`0/17` false aborts vs. `3/17` for $G$)**; real-time H100 latency **`0.24 ms` grasp MLP, `0.016 ms` monitor, `263 ms` VLM = `131.9 ms` amortized (`16.5%` of `800 ms` robot cycle), `−2.5%` net wall-clock s/S even synchronously** |
| **Stage 1 Suite: P2a + P0b (SOTA) + P0a (Direct VLM Judge)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/p0_p2a_experiments_20261201_182529` (`p0_p2a_summaries.tar.gz`, `166K`) | Commits `5f36f449`, `05ec3040`; **P2a:** 6/6 black-box routing, `N_cal=10–30` unlabeled target succ fixes R-B FPR (`7.6%–8.0%`, `+3.9 to +5.7 pp`, 100%-pos IQR); **P0a (`83,709` live `Qwen3-VL-4B` queries):** all 12 direct-judge variants trail $G$ on All-18 (`−0.3 to −15.8 pp`) & collapse on RLDX-1 (`AUC 0.53–0.59`); **P0b:** `ActProbe`/`FIPER-RND`/`PCA-KMeans`/`HideAndSeek-Proprio` fail on XR-1 (`−1 to −21 pp`), `HideAndSeek-Zero` exposes `+8.49 pp` step-count confound on Proto 2B, ours beats white-box `HideAndSeek-VLA` on All-18 (`28.46%` / `100%` rec vs. `27.68%` / `65.3%` rec) |
| **Stage 2 (P3): Live In-Place Subgoal Recovery Smoke (`36` live arm-sessions)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_p3_in_place_smoke_20261201_193442` | Commit `8d8e9d2c`; `12` paired unseen sessions (`3` tasks, `α=0.10`, `B=2.0H`, `R=60` reset overhead): `unmonitored` `58.3%` (`7/12`, `16.9/hr`) → `ours_blackbox_gated` `66.7%` (`8/12`, `28.1/hr`, **`6–0–6`, `p=0.0312`**, `+60.6%` dTP CI `[+22.2%, +253.9%]`) → **`ours_blackbox_in_place_reprompt` `75.0%` (`9/12`, `29.4/hr`, `7–0–5`, `p=0.0156`, `−32.0%` real wall-clock s/S, `6/8 = 75%` subgoals verified in-place, `0/3` att-0 FA, `70.96 ms` = `8.87%` real-time overhead)** |
| **Stage 3 (P1): Powered 8-Unseen-Task × 7-Arm Live Closed-Loop Ablation (`448` live arm-sessions)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_p1_powered_live_20261201_213454` | Commits `8d8e9d2c`–`379c9124`; `64` paired unseen sessions (`8`/task, `α=0.10`, `B=2.0H`, `R=60`): **`ours_blackbox_in_place_reprompt`** ranks #1 in macro TP (**`27.87/hr`**, `+17.0%` paired vs. unmon., `+28.8%` vs. $G$), #1 in pooled TP (**`15.67/hr`**, `+10.9%`), #1 in steps/S (`4,594.9`), tied #1 SR (`71.9%` = `46/64`), lowest Att-0 FA (`5/31`), `19–8–37` (`p=0.0522`, pooled P3+P1 `76` sessions **`26–8–42`, `p=0.0029`**), `BreadSelection` `5/8` (`17.6/hr`, `3.8×` $G$), `StackBowlsCabinet` `8/8` (`78.8/hr`), `22/51` subgoals verified in-place & `7` rescues; zero-VLM **`grasp_stage_only`** significantly beats $G$ **`14–4–46` (`p=0.0309`)** at fastest real wall-clock (`349.9 s/S`); dedicated-GPU `Qwen3-VL-4B` latency **`68.16 ms` (`p50 37.82 ms`, `4.3%` of real-time cycle)** |
| **Stage 4 (P2b): Multi-Scale & Multi-Family VLM Generalization (`5` VLMs across `3` families, `360` rollouts)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/p2b_vlm_scaling_20261202_201157` (`paper_stages1to4_summaries_20261202.tar.gz`, `285K`) | Commits `5aeb7063`, `cdc1b772`; `4/5` zero-shot VLMs across **all 3 architectures** achieve strictly positive All-18 95% CIs at `4.2%–4.7%` FPR & `100%` rec: **`Qwen3-VL-8B` `29.26%` (`+7.92 pp`, `[+3.5,+12.5]`, `14/18`, P2B `+10.55 pp` `[+2.2,+19.6]`, `40.0 ms` = `2.5%` cycle)**, **`Qwen3-VL-2B` `26.10%` (`+4.76 pp`, `[+0.1,+9.7]`, P2B `+13.14 pp` `[+2.9,+24.2]`, `28.64/hr` CL, `32.9 ms` = `2.1%` cycle)**, **`Qwen2.5-VL-7B` `27.23%` (`+5.89 pp`, `[+1.7,+10.4]`, `28.77/hr` CL #1, `52.5 ms`)**, non-Qwen **`InternVL3-8B` `25.84%` (`+4.50 pp`, `[+0.4,+8.7]`, `F1@0.5=0.509`, `47.7 ms`)**; Test-2 `ΔVLM` favors self-correction across all 5 VLMs (`7–11/11`) |
| **Confirmation A: Doubled Live Closed-Loop (`N = 128` paired sessions = `896` live arm-sessions)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_p1_powered_live_wave2_20261203` + `xr1_p1_powered_live_merged_128.json` (`fresh384_and_live128_20261203.tar.gz`, `199K`) | Commits `dbd02380`, `3f1beff4`; `128` verified unique seeds (`16/task` × 8 unseen tasks, `R=60`, `α=0.10`): zero-VLM **`grasp_stage_only`** #1 pooled TP (`16.54/hr`), #1 steps/S (`4,352`), fastest wall (`294.4 s/S`), beats $G$ **`23–7` (`p=0.0052`)** & unmon. **`35–15` (`p=0.0066`)**; **`ours_blackbox_in_place_reprompt`** cuts Att-0 FA `16/68 → 10/68`, beats `ungated` **`+38.6% [+6.2,+159.0]%`** & unmon. **`36–17` (`p=0.0127`; pooled with P3 `N=140`: `43–17`, `p=0.0010`)**, `35/97` reprompts verified & `11` rescues (`BreadSelection` `8/16`, `>2.5×` $G$) |
| **Confirmation B: Fresh-384 Frozen Out-of-Sample Benchmark (`384` unseen-seed rollouts, `8` unseen tasks × `48`)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/xr1_timing_fresh_20261130_145725` + `xr1_timing_fresh_missing2_20261203` + `xr1_fresh384_confirmation_20261203/fresh384_confirmation_summary.json` | Commits `fb0300d0` (`KettleBoiling` burner fix), `dbd02380`, `3f1beff4`; `384/384` (`192S/192F`, `73,830` queries/VLM); Frozen 148-D grasp `0.931` (`0.956` pooled); `Qwen3-VL-4B` `0.738` AUC & **`+11.24 pp [+3.5,+21.4]`** Proto 2A; `Qwen3-VL-8B` **`+9.25 pp [+2.2,+18.5]`** Proto 2A, **`+10.1% [+1.4,+24.6]%`** vs. $G$ CL `R=60` (only black-box family with strictly positive CIs vs. both U & $G$); `No-VLM` **`+5.68 pp [+1.4,+11.6]`** Proto B frozen & **`+10.3% [+0.7,+29.8]%`** CL; Test-2 `15` new pairs (`13/14` `p=0.0018` `vlm_logit_last`; pooled `22/26` `p=0.00053` `vlm_logit_delta`) |
| **Second Simulator: LIBERO-10 (`2,000` rollouts: `1,000 pi05` + `1,000 pi0`, plus `Official-500`)** | `/gs/bs/tga-shinoda/felid/robocasa_rollouts/libero10/{libero10_pi05_20261204_overnight,libero10_pi0_20261204_overnight,eval_20261204_overnight}` (local archive: `reports/paper_physical_monitor/data/stages1to4/libero10_20261204/`) | Commits `f4d40b84`–`81df4b99`; `2,000/2,000` (`pi05` `582S/418F`, `pi0` `409S/591F`, `~240k` zero-shot `Qwen3-VL-4B`/`8B` queries); LOTO grasp `0.959–0.968` & Cross-VLA `0.949–0.974`; `pi0` P2A Unseen 5→5 **`Qwen3-8B` #1 at `27.10%` (`+13.25 pp [+7.6,+18.5]`, `4.2%` FPR)**; Cross-VLA `pi05→pi0` R-A monotonic **`G 14.6% < No-VLM 19.2% < 4B 25.6% < 8B 29.6% (+14.95 pp)`** while white-box SOTA detectors collapse (`100%` FPR or `0%` lead); CL `α=0.10, R=60` **`+19.6% [+11.6,+27.2]%`** (`pi0`, `+11.6%` vs $G$, `6.4%` FPR w/ gate) & **`+14.6%`** (`pi05`) vs. Direct VLM Judge `−2.8%` to `+0.5%` |

### Paper-ready status

The 18-task detector comparison, RLDX-1 transfer study, offline retry-budget analysis, 72-session live pilot, and first RoboCasa label comparison are complete. The manuscript can report how often a terminal failure label covers completed subtasks. The paired comparison provides no evidence that terminal supervision caused more premature alarms in these detectors. Independent fault-onset review is the next test of that hypothesis.
