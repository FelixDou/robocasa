# Alarm-triggered recovery from self-harvested data (XR-1): plan

Written 5 November 2026, before any collection, code or scoring for it.
Status: **draft**, not yet frozen. Gates and thresholds below become binding
when this file is committed with the code it names.

Evidence behind it:
[ladder v1](recoverability_ladder_pilot_20261016.md),
[ladder v2](recoverability_ladder_v2_pilot_20261017.md),
[re-prompt trial 1](stage_gated_reprompt_results_20261030.md),
[trial 2](stage_gated_reprompt_trial2_results_20261105.md),
[entry-time gate](stage_gate_entry_predictor.md#results-5-november-2026),
[frozen exact-replay screens](exact_replay_frozen.md),
report sections 15.17, 15.21, 15.24 and 15.26
([`safe_robocasa_experiment_report.md`](safe_robocasa_experiment_report.md)).

## Question

When Hide-and-Seek + P raises an alarm, can XR-1 be switched into a
**recovery mode**, learned from its own successful continuations out of
similar states, that raises full-task success without hurting rollouts that
would have succeeded?

At deployment nothing privileged is used: the alarm reads the policy's own
features and the elapsed time, and the recovery mode is the same network with a
different prompt. Simulator snapshots are used only to harvest training data.

## Why this, and not inference-time fixes

What the current recovery operators achieve from failing XR-1 states:

| Operator | Result | Source |
|---|---|---|
| Pick the best of 4 action chunks at a failure snapshot | +0.0125 even with an oracle; mixed outcomes in 1/20 snapshots | Phase 3B (frozen) |
| Robot (arm) rewind | zero value, three times | ladder v1, v2, operator screen |
| Re-prompt with the stage instruction | +0.25 / +0.26 at BreadSelection's jam stage (replicated); harmful at ArrangeTea, GarnishPancake, ArrangeBreadBasket; no entry signal predicts benefit (AUROC 0.60–0.64, about 0.87 needed) | trials 1–2, entry-gate analysis |
| Re-prompt once the stage has stalled | rescued 4 of 58 | trial 2 |
| Retry the failed scene from reset | 0.245 (fresh scenes: 0.486) | 15.24 |
| Keep running 25% past the limit | 0.04 | 15.26 |
| Oracle world reset to stage entry | +0.29 at GarnishPancake's strawberry stage | ladder v2 |

Two observations from the ladder v2 branches (computed 5 November from
`outputs/xr1_ladder_v2_pilot_20261017_164537/`, failed parents, K = 4 resamples
per cell):

| Anchor | Mean success | Best of 4 continuations (oracle) | States with mixed outcomes |
|---|---:|---:|---:|
| Stage entry | 0.30 | 0.55 | 0.48 |
| Ladder detection | 0.09 | 0.20 | 0.17 |

1. Choosing among the policy's own samples has headroom only while the
   policy still produces successes from the state. Ranking cannot create
   behaviour the policy does not have.
2. The ladder still produced **276 successful continuations out of 1,412**
   resample and re-prompt branches from failed parents. 32 of the 40 failed
   parents had at least one. These are on-policy recovery demonstrations from
   failure-prone states, with paired failures from the same states.

**Caveat on the detector.** The ladder's detection anchor is its own
stage-overdue / regression rule, not Hide-and-Seek + P. That rule fired on 12
of 36 successful parents. On failed parents it fired at a median of 0.11–0.48
of the time limit on four tasks (0.93 on CuttingToolSelection). Hide-and-Seek +
P has a 0.061 false-alarm rate and a mean lead of 0.296 of the time limit
(confirmatory cohort, misses counted as 0, report 15.21). It therefore usually
fires later and much more selectively. **Recoverability at its alarm has not
been measured**, so Phase A measures it before anything is harvested.

## Related work and how this differs

| Work | What it does | Difference here |
|---|---|---|
| [Kintsugi-VLA](https://arxiv.org/html/2609.31048) (Sep 2026) | Branches from failed-rollout snapshots; a privileged PPO expert supplies recovery demos; one task, SmolVLA | No expert: demos are the policy's own successful branches; states chosen by a deployable detector; long-horizon composite tasks |
| [RaC](https://arxiv.org/pdf/2509.07953) (2025) | Human recovery and correction data; success scales with recovery maneuvers | Automatic, from simulator branches |
| [IntervenGen](https://arxiv.org/html/2405.01472v1) (2024) | Transforms a few human corrections into many with MimicGen-style replay | Fallback if the policy cannot produce its own recoveries (Phase A gate) |
| [π\*0.6 / RECAP](https://arxiv.org/abs/2511.14759) (2025) | Advantage-conditioned VLA: a good/bad indicator in the prompt, "good" at inference | Model M3 below, with outcome labels from paired same-state branches |
| [Backtrack](https://arxiv.org/abs/2610.32941) (Oct 2026) | Failure head on frozen-VLA features, then arm rewind and retry; LIBERO-Long | Arm rewind had zero value on RoboCasa365 three times |
| [RESCUE](https://arxiv.org/abs/2610.13516) (Oct 2026) | Counterfactual evaluation of monitor alarms on LIBERO; detection quality does not imply intervention value | Same lesson; here it is acted on with a learned recovery mode and a prospective trial |
| [DiVeR](https://arxiv.org/html/2610.04933v1) (Oct 2026) | Verifier best-of-16 at every step; +5.9 (π0), +11.6 (π0.5) on RoboCasa atomic tasks | Always-on selection; this plan intervenes only after an alarm |

## Scope

- **Policy:** XR-1 (main), the policy behind the detector, the ladder and both
  trials. Its fine-tuning is new to this project; Step 0 sets it up.
- **Tasks (pilot):** the five ladder tasks, all among the detector's 38 frozen
  tasks: ArrangeBreadBasket, ArrangeTea, BreadSelection, CuttingToolSelection,
  GarnishPancake. Base success 0.18–0.60 (ladder v1).
- **Alarm:** the frozen Hide-and-Seek + P of Amendment 2 (detector, per-task
  normalization, P timer at q = 0.95 with its conformal margin, chosen fused
  path (u, s)), read from the Amendment 2 run. Nothing is refitted.
- **Branching:** approximate state branching as in the ladder (no exact replay;
  [exact_replay_frozen.md](exact_replay_frozen.md)).

## Step 0: feasibility (before any code beyond what is listed)

XR-1 has never been fine-tuned in this project. The only earlier fine-tune is
π0 through OpenPI, on the full RoboCasa train set, which took several days.
Fine-tuning on a dataset of about 1,000 episodes is expected to be affordable,
but the XR-1 pipeline has to be set up first:

- Find the XR-1 training entry point and its data format in the Xiaomi-Robotics-1
  release, and check it can start from the RoboCasa365 checkpoint used here.
- Smoke-train on a few harvested-format episodes. Record the steps per hour,
  GPU memory, and the projected time for about 1,000 episodes.
- Sanity check: a checkpoint saved after a negligible update (for example a
  few steps at a tiny learning rate) must match base XR-1's success on about
  20 natural rollouts per task within noise. This shows the save/load and
  serving path does not change the policy.
- Confirm that the recorded ladder v2 features give the 1,024-d selector that
  Hide-and-Seek reads (last flow step, last action position), as the
  entry-gate `extract` step does for the trial features.
- If XR-1 cannot be fine-tuned, stop and revise. The fallback is π0 through
  OpenPI, whose fine-tuning is known to work here. It needs Hide-and-Seek
  retrained on π0 rollouts with failure labels first.

**Step 0 findings (26 November 2026, before any training code).** The cluster
checkout is pinned at `4da1db0`, the 2026-08-03 release commit that added the
post-training code. File contents were read from that commit on GitHub and
from the released RoboCasa365 checkpoint on Hugging Face.

- *Entry point.* `xr1/scripts/train.sh` runs `torchrun xr1/tools/train.py`
  with Hydra configs in `xr1/configs/` (`data/load_washer.yaml`,
  `model/posttrain.yaml`, `trainer/deepspeed.yaml`): PyTorch Lightning with
  DeepSpeed, bf16-mixed, FusedAdam, 500 warmup steps to a peak learning rate
  of 2e-5, 10,000 steps, batch 48. No option freezes part of the model. It
  logs to W&B, which is disabled here.
- *Starting checkpoint.* The trainer loads only a `.pt` state dict
  (`{"module": ...}`). `xr1/tools/weight_convert.py` converts the released
  RoboCasa365 folder into one. There is no converter back, and every
  collector here serves the Hugging Face folder through `deploy/server.py`,
  so a reverse converter is needed: strip the `model.` prefix, load the
  weights into the RoboCasa365 model, and save a derived folder with the
  SAFE-patched `modeling_mibot.py`.
- *Environment.* The server environment has no DeepSpeed, Lightning, Hydra or
  W&B. Training gets its own environment, so the serving one stays unchanged.
- *Data: the released trainer does not reproduce the RoboCasa365 inputs.* Its
  only dataset type (`json_dataset.py`, written for Xiaomi's two-arm robot)
  gives one still frame per camera, a one-step state scaled to [-1, 1] by
  q01/q99, and a 30-step action chunk z-scored with dataset statistics, in a
  left/right-arm layout. The RoboCasa365 checkpoint, as served and evaluated
  here, receives:
  - each of the three cameras as a four-frame video (frames t−6, t−4, t−2, t;
    0.95 centre crop; no resize and no colour jitter);
  - a four-step 14-d state (end-effector position and axis-angle, gripper,
    base position and axis-angle), zero-padded to 60 and not normalized
    (`state_length: 4` in its config);
  - a 16-step chunk whose dims 0–11 are RoboCasa's own 12-d action, with
    identity statistics (mean 0, std 1 on dims 0–11). The processor's
    `action_config` has one robot type, `robocasa365`.

  Fine-tuning through the released dataset type would train the checkpoint on
  inputs it never saw. A RoboCasa365 dataset class that builds each sample
  exactly as the eval client and the processor do is required. Whether the
  training model (`xr1/mibot/models/VLA/XR1.py`) and its collate accept video
  inputs and a four-step state is not yet known. Read by eye and still to
  confirm on the cluster: the shape of `action_config`, how
  `chat_template.jinja` inserts the state, and the second half of
  `modeling_mibot.py`.

Step 0 from here, in order (steps 2–5 superseded on 26 November by decision A
below):

1. Read `XR1.py` and `custom_collate.py` at `4da1db0`: video inputs,
   `state_length`, and the training loss.
2. Training environment, and weight conversion in both directions.
3. The RoboCasa365 dataset class, fed with observations as the policy
   receives them (Phase B records exactly these).
4. *Input-match check, before any update.* With the released weights and
   fixed flow noise, the training code path must predict the same action
   chunk as the served model on the same inputs, within bf16 rounding
   (tolerance fixed with the code), on at least 20 samples per pilot task.
5. The negligible-update sanity check above.

If step 1 shows that the training model cannot take these inputs without
being rewritten, or step 4 has not passed by 15 January 2027, Step 0 fails
and the fallback above applies (the roadmap also lists RLDX-1 before π0).

**Step 1 result (26 November 2026).** `XR1.py` and `custom_collate.py` at
`4da1db0` were read in full, and so was the checkpoint's `modeling_mibot.py`.
The cluster confirmed the versions (torch 2.8.0 and transformers 4.57.1 in the
server environment, as `xr1/assets/requirements.txt` pins), `action_config`
of shape 16 × 60, and that the checkpoint's chat template never mentions the
state. The released training model is not the model the RoboCasa365
checkpoint is served with:

- *Extra heads and losses.* Training adds choice and score heads
  (`state_projector_choice`, `action_projector_choice`,
  `score_projector_choice`) and two VLM embeddings (`action_embed`,
  `score_embed`), with losses on them next to the flow-matching loss. The
  checkpoint's weight index appears to have none of them (to confirm on the
  cluster), so `weight_convert.py`'s output would fail the trainer's strict
  load.
- *State.* Training also gives the state to the VLM as `<state>` tokens. The
  served model gives it only to the DiT.
- *DiT positions.* Training shifts the action tokens' positions by +10; the
  served model does not.
- *Video.* The VLM accepts video inputs, but the collate forwards only image
  tensors and computes positions for images only, so video items would be
  dropped without an error.

Shared by both: the modules the served model uses (`vlm`, `dit`,
`state_projector`, `action_projector`, `action_output_layer`, `t_embedder`,
`t_projector`, `sink`) and the flow-matching formulation (t ~ Beta(1.5, 1),
x_t = (1 − t)·noise + t·action, target action − noise).

Under the rule above this is "cannot take these inputs without being
rewritten". Two options were left: (A) a training forward on the served model
itself, or (B) the fallback now. (B) would redo the alarm, Gate A, R0 and R1
on a new policy before any recovery data exists.

**Decision (26 November 2026, author): (A).** Step 0 continues with our own
training forward on the served model, replacing steps 2–5 above:

2. *Reference sources.* Copy the served checkpoint's Python and config files
   and Xiaomi's eval client (`eval_robocasa365/entry.py`, `deploy/client.py`)
   next to the code, so the trainer is written against the exact files the
   server runs.
3. *Training forward* (a new module under `robocasa/recovery/`). Load the
   RoboCasa365 folder with `AutoModel`, as the server does. Run the VLM as the
   served forward does, without gradients. Sample t ~ Beta(1.5, 1) and noise,
   and call the model's own `dit_forward` on x_t. The loss is the
   flow-matching part of the released loss (0.5 · MSE + 1.0 · FFT magnitude)
   between its output and action − noise, over the active action dims (0–11).
   The VLM is frozen and the DiT and its projectors are trained; the
   trainable set and the optimizer are fixed with the code. Checkpoints
   are saved as a derived Hugging Face folder (the trained weights plus the
   SAFE-patched `modeling_mibot.py`), so every collector serves them
   unchanged and no `.pt` conversion is needed.
4. *Sample builder.* One builder for every training source. It turns recorded
   camera frames, state and actions into the exact processor call that
   `entry.py` makes: three four-frame videos (t−6, t−4, t−2, t, 0.95 crop), the
   same text, a four-step 14-d state padded to 60, and a 16 × 60 action target
   with dims 0–11 active. For Step 0 the source is the RoboCasa365 human
   demos of the five pilot tasks, which R1 already replays.
5. *Input-match check (gate).* On recorded frames, the sample builder and
   Xiaomi's client code must give identical processor outputs (token ids,
   video tensors and grids, state, action mask) on at least 20 samples per
   pilot task.
6. *Loss check (descriptive).* The released weights' loss on held-out demos,
   next to the same loss with actions taken from another episode, to show
   that the loss reads the task.
7. *Negligible-update sanity check*, as above, through the saved derived
   folder and the normal server.
8. *Smoke training:* steps per hour, GPU memory and the projected time for
   about 1,000 episodes.

The fail rule is unchanged: if step 5 or step 7 has not passed by 15 January
2027, Step 0 fails and the fallback applies.

*Code (26 November 2026, before any run).* `robocasa/recovery/xr1_samples.py`
(sample builder, LeRobot reading, the gate's comparison) and
`robocasa/recovery/xr1_finetune.py` (subcommands `input-match`, `loss-check`,
`train`, `diff-weights`), with simulator-free tests (`tests/test_xr1_samples.py`;
`tests/test_xr1_finetune.py`, whose loss and optimizer tests need PyTorch).
Choices fixed with this code:

- The reference for the gate is our deployed client,
  `XiaomiRobotics1Policy._make_request`, which every collector here uses and
  which reproduces Xiaomi's `entry.py` line for line. The gate feeds it the
  episode's observations frame by frame and compares its processor outputs
  with the builder's, tensor for tensor (`input_ids`, `attention_mask`,
  `pixel_values_videos`, `video_grid_thw`, `state`, `action_mask`): 5 held-out
  episodes × 4 frames per task, all identical.
- Demo actions are reordered from the LeRobot layout (base motion first,
  `meta/modality.json`) to the environment's 12-d layout that the model
  outputs and `convert_action` executes. States go through the client's own
  `observation_to_state`.
- A sample needs a full 16-step future, so the last 15 frames of an episode
  are never a sample's first frame and nothing is padded.
- Held-out demos: 10% of episodes, chosen by a hash of task and episode, never
  by frame.
- Training: the action expert (`dit`, `state_projector`, `action_projector`,
  `action_output_layer`, `t_embedder`, `t_projector`, `sink`), parameters in
  bfloat16 as served with float32 master weights; AdamW with the released
  schedule (warmup over 500 steps from 5e-7 to 2e-5, cosine to 5e-6), betas
  (0.9, 0.95), weight decay 0.1 on matrices, gradient clipping at 1.0.
  Gradients are averaged across GPUs; no DeepSpeed, Lightning or Hydra.
- Saved checkpoints copy every non-weight file from a template folder (the
  SAFE-patched checkpoint), and saving fails if the weight key set differs from
  the template's.

Not covered by the gate: whether the demo videos and states equal what the
environment gives the policy (image orientation, colour, the state fields).
The loss check shows it indirectly; a replay comparison is added if the loss
check looks wrong.

*Input-match gate (26 November 2026, commit `d2159376`): passed.* On the
cluster the tests passed with PyTorch (18), and `input-match` (output under
`robocasa_rollouts/recovery/xr1_step0/input_match_*`) found 20 of 20 samples
identical on each of the five tasks. Both the builder and the client give the
processor pre-sampled frames without video metadata, so the processor writes
its frame timestamps at its default 24 fps (it warns) in serving and in
training alike; training sees the same timestamp text as the server. The
demo folders are found without the dataset registry, whose import needs
robosuite: by the one dated `v1.0/target/composite/<Task>/*/lerobot` folder,
recorded in `input_match.json`.

*Loss check (26 November 2026, descriptive).* Released weights, 32 held-out
samples per task (8 episodes × 4 frames), the same noise and t for both
columns. Mean loss with the sample's own actions against actions from another
held-out episode of the same task (`loss_check_20261126_163933`):

| Task | Own | Other episode | Ratio | Own lower |
|---|---:|---:|---:|---:|
| ArrangeBreadBasket | 0.460 | 1.430 | 3.1 | 31/32 |
| ArrangeTea | 0.424 | 0.935 | 2.2 | 31/32 |
| BreadSelection | 0.392 | 0.830 | 2.1 | 25/32 |
| CuttingToolSelection | 0.302 | 1.182 | 3.9 | 32/32 |
| GarnishPancake | 0.508 | 1.444 | 2.8 | 28/32 |

The demos as built here read as the model's own inputs: with a wrong image
orientation, state field or action order, the own loss would sit near the
other-episode loss. This covers the gap the gate leaves, indirectly.

*Negligible-update run (26 November 2026).* 20 steps at learning rate 1e-12,
batch 4, one GPU: loss 0.25–0.75 (MSE 0.03–0.19), gradient norm 12–24 before
clipping, peak GPU memory 22.2 GB. Saved to
`robocasa_checkpoints/xr1_finetune/negligible_20261126_163933/checkpoints/step_000020`.
After the first step (10 s, including data-worker start), 76 samples took
4.5 s (about 17 samples per second), all from the workers' first buffers, so
whether video decoding keeps up over a long run is not measured yet.
`diff-weights` against the template: the same 1,120 weight names, the VLM's
713 tensors unchanged, and 50 tensors of the action expert changed by at most
2.9e-11 (bfloat16 resolves such steps only for weights near zero). Only the
trainable modules moved, and saving writes what was trained.

*Smoke training, step 8 (26 November 2026).* 300 steps, batch 8, one GPU, the
released schedule (learning rate 1.2e-5 at step 300):
`smoke_20261126_164734`. From step 25 to 300 every 25 steps took 7.9–8.0 s:
about 25 samples (3.1 steps) per second, with data loading keeping up over
2,400 samples (the workers' first buffers hold 192). Peak memory 22.2 GB, as
at batch 4. Loss 0.23–0.72 without drift, gradient norm 6–11 before
clipping. The released recipe's 480,000 samples (10,000 steps × 48) would take
about 5.3 h on one GPU.

Open for Step 0: the paired rollouts of step 7 (20 natural rollouts per task,
base and saved folder on the same seeds). They need two GPUs: the ladder
script keeps the simulator and the server apart.

*Step 7 design (26 November 2026, before any paired rollout).* The ladder
script's `naturals` mode with the pilot config (five tasks, pretrain split),
20 natural rollouts per task, base seed 560007 (environment seeds
560007–560026, sampling seeds derived from them as in every ladder run), once
with the SAFE-patched base checkpoint and once with the negligible-update
folder `negligible_20261126_163933/checkpoints/step_000020`, both served by the
same patched server. `xr1_finetune compare-rollouts` pairs the two runs by task
and environment seed. **Rule (frozen with that code):** the saved folder passes
if its pooled success rate over all pairs is within 0.10 of the base's and no
task differs by more than 0.25 (5 of 20). The weights differ by at most
2.9e-11, so a failure points at the serving path, not at training.

*Step 7 launched (26 November 2026, 23:11, node r9n7, at commit bf05db7).*
Both runs share GPU pair 0:1 (simulator on 0, both servers on 1), one shard
each: base on port 10460 into `robocasa_rollouts/recovery/xr1_step0_naturals_base`,
negligible folder on port 10470 into
`robocasa_rollouts/recovery/xr1_step0_naturals_negligible`. Logs in
`robocasa_logs/eval`: `xr1_step0_naturals_base_shard0_20261126_231110.log` and
`xr1_step0_naturals_negligible_shard0_20261126_231116.log`.

*Step 7 result (27 November 2026): passed.* `compare-rollouts` (written at
`robocasa_rollouts/recovery/xr1_step0_naturals_negligible/paired_comparison.json`)
paired all 100 rollouts, with none unpaired on either side. The two folders
succeeded on exactly the same pairs: no pair succeeded with only one of them.

| Task | Pairs | Base | Negligible folder | Difference |
|---|---:|---:|---:|---:|
| ArrangeBreadBasket | 20 | 11 | 11 | 0 |
| ArrangeTea | 20 | 12 | 12 | 0 |
| BreadSelection | 20 | 9 | 9 | 0 |
| CuttingToolSelection | 20 | 9 | 9 | 0 |
| GarnishPancake | 20 | 12 | 12 | 0 |
| Pooled | 100 | 53 | 53 | 0 |

Identical outcomes on every pair are what weights 2.9e-11 apart should give,
so the derived folder is served exactly like the base checkpoint. The base's
53/100 on these seeds is a separate, descriptive number for the pretrain split.

**Step 0 passed (27 November 2026).** Both gates (step 5, input match; step 7,
paired rollouts) passed before the 15 January 2027 deadline. XR-1 stays the
policy and the fallback is not used. Next: R2's checks on the cluster
(`probe-controls`, then self-replay and transfer), then Gate R.

## Phase A: recoverability at the Hide-and-Seek + P alarm (no new parents)

**A0 (CPU, offline).** Score the 76 ladder v2 parents with the frozen
Hide-and-Seek + P and record, per parent, the first alarm inference `a`,
which component fired (score or timer), and `a` against the ladder's anchors.

Integrity checks, all required (the export step stops on any failure):
- the retrained detector seeds, after saving and reloading, give the same
  alarm as the stored Amendment 2 trajectory on every rollout of the
  confirmatory test cohort, with raw scores within 1e-5 and recomputed
  normalizations within 1e-6. The spec uses the stored normalizations.
  Whether the reproduction was bit-exact is recorded;
- *Amended 5 November 2026, before any ladder parent was scored:* the first
  export required bit-exact reproduction (at most 1e-12). It stopped with the
  recomputed normalizations 3.0e-9 from the stored ones, which is float32
  rounding from retraining on a different CPU, so the criterion is now
  alarm identity;
- P and the fused path (u, s, lam), refitted with the registered
  `confirm_lead.py` code on the Amendment 2 calibration cohort, equal the
  values stored in `confirm_hide_and_seek.json`;
- on the ladder parents, only the alarm and its timing are read. AUROC and
  FPR are reported for description, not used for any decision.

**Float16 caveat (resolved).** The ladder v2 collector stored policy features
in float16, while Hide-and-Seek was trained and confirmed on float32. On the
1,526 confirmatory test rollouts, float16 rounding changed no alarm, so the A0
alarms on the v2 parents stand. New collections still set
`policy_feature_dtype: float32`.

**A0 result (5 November 2026).** Export `hs_p_alarm_spec_20261105_165327`:
- reproduction within float32 rounding (raw 5.8e-10, normalizations 3.0e-9)
  and 0 of 1,526 reference alarms changed;
- on all retained reference rollouts, 605/605 failures and 88/921 successes
  got an alarm.

Ladder v2 parents (`xr1_alarm_phaseA_20261105_170817/alarms.jsonl`):
- every one of the 40 failures got an alarm, and 1 of 36 successes did
  (GarnishPancake). The ladder's stage-overdue rule had 12 of 36;
- median alarm time on failures, as a fraction of the time limit, and the
  component that fired:

| Task | Median alarm time | Component | Alarm vs ladder detection |
|---|---:|---|---|
| ArrangeBreadBasket | 0.62 | score (8/8) | later in 8/8 (median +102 inferences) |
| ArrangeTea | 0.84 | score 5, timer 3 | later in 8/8 (+78) |
| BreadSelection | 0.99 | timer (8/8) | later in 8/8 (+108) |
| CuttingToolSelection | 0.99 | timer (8/8) | later in 8/8 (+4) |
| GarnishPancake | 0.51 | score (8/8) | earlier in 3, later in 5 (+9.5) |

On these tasks, Hide-and-Seek + P buys its precision with lateness. On
BreadSelection and CuttingToolSelection the alarm is effectively the timeout.

**A1 (simulator).** For every failed parent with an alarm, branch from its
saved snapshots at `a`, `a − 8` and `a − 16` inferences (clipped at stage entry),
K = 8 resamples each, policy context reset. Success controls with a false
alarm get the same cells (harm data). Estimated cost: about 1,000 branches,
15–20 worker-hours.

*Amended 5 November 2026, after A0 and before any branch:* the budget is a
fixed 0.5 × the time limit from the branch start (with the source run's
2,200-step cap on ArrangeBreadBasket), not the remaining horizon. With alarms
at 0.84–0.99 of the limit on three tasks, a remaining-horizon budget would
leave about 1–16% of the episode. Gate A would then measure the clock rather
than whether the state can be recovered from, and harvesting recovery data does
not depend on the benchmark clock. Each branch also records whether it
succeeded within the time the natural rollout had left; `analyze` reports
that deployment view next to Gate A.

The environment is rebuilt as the ladder built it (one env per task, then
`reset(seed)` for every attempt seed in order). A parent is branched only if
its reset state equals its saved first snapshot (max difference ≤ 1e-6);
mismatches are recorded and excluded from Gate A.

**Gate A** (decides where Phase B harvests):

| Share of alarmed failure states with ≥ 1 success in 8 resamples (fixed budget) | Decision |
|---|---|
| ≥ 0.30 at `a` or `a − 8` | harvest at `a`, `a − 8`, `a − 16` |
| ≥ 0.30 only at `a − 16` | harvest at `a − 16` only; the recovery mode must then generalize to later states |
| < 0.30 at every anchor | on-policy harvesting cannot supply alarm-state data; stop and redesign around expert data (IntervenGen-style) |

For reference, ladder v2 at its own detection anchor: 0.20 with K = 4.

**Gate A result (6 November 2026): fail, redesign around expert data.**
Run `xr1_alarm_phaseA_20261105_170817`, commit `8c9a5304`, fixed budget
0.5 H, K = 8. 41 parents branched (40 alarmed failures, 1 false-alarm
success), 952 branches, 0 errors, 41/41 scene checks matched, restore
residual 0.

| Anchor | Share with ≥ 1 success [95% CI] | Mean success | Share within remaining time |
|---|---|---|---|
| `a` | 0.200 [0.075, 0.325] | 0.106 | 0.075 |
| `a − 8` | 0.200 [0.075, 0.325] | 0.100 | 0.125 |
| `a − 16` | 0.200 [0.075, 0.325] | 0.091 | 0.125 |

What the result shows:

- **Branching earlier does not help.** The share is 0.20 at every anchor, as
  in ladder v2 at its own anchor with K = 4. Doubling K did not raise it.
- **Recoverability belongs to the episode, not the moment.** 11 of 40 failed
  parents have a success at some anchor. Five of them recover often (4–8 of
  8 at an anchor); the other six have 1–2 scattered successes. 29 parents
  never recover.
- **By task, any anchor:** ArrangeBreadBasket 2/8, ArrangeTea 0/8,
  BreadSelection 4/8, CuttingToolSelection 3/8, GarnishPancake 2/8. ArrangeTea
  branches all run to the budget; 85–100% make no further subtask progress.
  Per-task shares were not preregistered and are not used for decisions.
- **Consequence.** Own-branch harvesting would draw most recovery data from
  five episodes and nothing from the 29 states the policy never leaves.
  Fine-tuning on it would mostly teach recoveries the policy already makes by
  resampling.

## Redesign after Gate A: expert recoveries at the alarm states

Written 6 November 2026, after Gate A and before any of the steps below. The
question stays the same; only the source of recovery data changes. The
alarm, the tasks, the fixed branch budget and Phases C–E are unchanged,
except that Phase C trains on the data generated here.

**R0: failure audit (simulator restore of the saved snapshots, no policy).**
For each of the 40 alarmed failure states, read from the simulator state at
`a`: the current stage, where each task object is (on a support surface, on
the floor, outside the scene), whether it is tipped or grasped, and whether
any completed subtask has been undone. Camera images at the alarm and at the
end go with each state for a manual check. Classify each state as

1. recovered by resampling (the 11 above);
2. physically recoverable but never recovered (target reachable and
   resting, nothing irreversible);
3. not recoverable within the episode (object fallen, out of reach, or an
   irreversible event such as a dropped garnish).

Class 2 is the headroom expert data can address. **Gate R0:** if class 2
holds fewer than 10 of the 29 never-recovered states, expert data cannot
change the picture either; stop and report detection plus resampling (or
reset) as the recovery result.

**R1: source of expert actions (cluster check, no simulation).** Check in
this order and use the first that works for all five tasks:

1. *Segment replay (IntervenGen/MimicGen-style).* The RoboCasa v1.0
   composite human demos for the five tasks carry subtask boundaries
   (`annotation.human.subtask_idx`). This needs replayable simulator states
   or object poses per frame to make the segments object-relative. The
   RoboCasa MimicGen fork covers 64 of 65 atomic tasks but no composite
   task, so the subtask-to-object mapping is written here.
2. *Privileged scripted expert.* Per stuck subtask (pick, place, open, close),
   a motion script on privileged object poses through the existing IK stack.
   Only the subtasks that class-2 states are stuck on need scripts.

*R1 design (11 November 2026, before any R1 output).* Upstream RoboCasa
released its subtask annotation pipeline on 14 October 2026: a registered
labeler per composite task (all 300, including the five here) that replays a
demo's simulator states and writes per-frame labels (atomic-task name,
pick/place/navigate/execute stage, instruction). It was merged into this
fork; its only environment changes are an `ArrangeDrinkware` layout
exclusion and a duplicate `Sink` method removed (the two were identical), so
the five pilot tasks are untouched. Its labels need the whole demo and
assume it succeeds, so they are used only on expert demos. Our predicates
stay the stage definition everywhere else (ladder, alarm, R0, SAFE).

The LeRobot folders of the target human demos ship
`extras/episode_*/{states.npz, ep_meta.json, model.xml.gz}`, so the first R1
question is answered: the demos are replayable. `expert_segments index`
replays the first 100 demos per task with upstream's `reset_to`, and records
per frame upstream's labels, our predicates and every task object's pose.

Stage-to-segment join: the frame where a stage's predicate first becomes
true and stays true for 5 frames selects the upstream segment that completes
it. That is the containing segment, or the previous one when the frame is in
`done` or within 10 frames and the first quarter of a segment. The expert
segment is that segment plus the earlier segments of the same subtask (back
to its pick, navigation included). The moved object is the task object that
moves most over it (none below 3 cm: a fixture subtask). The join does not
use the ladder's order, because demonstrators reorder stages (ArrangeTea's
mug before the kettle). The ladder-ordered window is reported next to it.

**R1 decision rule (frozen with this code):** segment replay is the R1
source if every (task, stage) that holds a class-2 state has at least 10
usable segments that agree on the upstream subtask and the moved object, with
agreement at least 0.8 on each. Usable means a demo that ends in task success
and passes the labeler's own checks. Otherwise go to option 2 for the failing
stages. `expert_segments coverage` applies this to the R0 classes and writes
`stage_segments.jsonl`, the source table for R2.

**R0 decision (11 November 2026).** Gate R0 passed: 26 of the 29
never-recovered states are class 2 (threshold 10), 3 are class 3. All 40
scene checks matched and there were 0 errors. `decide` ran without manual
overrides; the review images were checked on 26 November (below).

**First R1 coverage run (11 November 2026).** The index replayed 100 demos
per task with 0 errors. All 500 demos succeed and none is flagged by
upstream's checks, and the replay agrees exactly with the labels upstream
published (1.0 on every task). Under the rule above, 4 stuck stages failed:

- `CuttingToolSelection:correct_tool_on_cutting_board` (5 states): the
  upstream subtask agreed in 100/100, but the moved object was the peeler in
  60 and the knife in 40. The correct tool depends on the food in the scene,
  so no single object can reach 0.8.
- `ArrangeBreadBasket:basket_on_dining_counter` (3 states): the subtask
  agreed in 99/99, but the bread rides in the basket and moves as far, so
  the most-moved object was the basket in only 0.535. The instruction always
  names the basket.
- `GarnishPancake:all_latched` (2) and `BreadSelection:all_latched` (1):
  every ladder stage had latched at the alarm without task success, so the
  state has no current stage.

**Amendment 1 (11 November 2026, after that run and before any R2 code).**
The first two failures come from the object rule, not from missing demos, so:

1. A segment's object is the first task object its instructions name
   (`pick up the {basket}`), and the most-moved object only when none is named
   (fixture subtasks).
2. A stage passes if at least 0.8 of its usable segments agree on the
   upstream subtask, objects that are targets in at least 0.2 of them cover at
   least 0.8 of them, and each such object has at least 10 segments of its
   own. R2 draws segments for the object the stuck state needs.
3. A class-2 `all_latched` state takes the first required stage undone at
   its alarm (R0 `regressed_at_alarm`). A state with nothing undone has no stage
   to replay. It is listed separately (decision
   `segment_replay_except_unstaged_states`), and its failure is checked on the
   R0 images before deciding whether R2 can address it.

The original rule's decision is still computed and reported next to the
amended one. In the first run, the unstaged state is GarnishPancake
`cf428856ba92f99d9d7d`: every stage latched, nothing undone, no flags.

The index also keeps upstream's instruction for every segment of the group
and each task object's display name. `coverage` reports, per stage, the
modal instruction sequence with object names as `{object_key}` (for example
`pick up the {obj} from the cabinet` → `place the {obj} on the tray`). These
are candidates for the stage instructions of later experiments (re-prompt,
the recovery-mode prompt). They are not used in R1's decision, and the
finished re-prompt trials keep the instructions they ran with.

**R0 image review (26 November 2026, after the first R1 run and before any R2
code).** All 29 never-recovered states were checked against their alarm and
final images and the simulator poses. No class changed: 26 class 2 and 3
class 3, so Gate R0 stands. `review.csv` keeps `manual_class` empty and has a
note per state. Findings:

- The policy's cameras show the task objects in about half of the states; at
  the alarm the robot often faces a cabinet or the fridge. The other states
  rest on the simulator poses.
- The three class-3 states have their objects on the floor (the kettle is
  visible in `b9268e5b`; basket and bread are at z ≤ 0.06 m in the other two).
- Two GarnishPancake states are uncertain and stay class 2: `863712cc`
  (strawberry in no camera, at 0.83 m, 16 cm below the pancake and 0.29 m
  from it) and `1e18b02a` (strawberry at 0.40 m, probably still in the
  fridge; on the floor by the end of the episode).
- `cf428856`, the unstaged state of Amendment 1, has a stage: the strawberry
  lies on the plate 8 cm from the pancake's centre and `strawberry_on_pancake`
  is false at the alarm. R0's undone list reads predicates only at saved
  snapshots, and this stage latched and came undone between two of them.
- The `tipped` flag carries no information for bread, croissants, knives and
  strawberries, which have no upright pose. It matters for the mug, kettle,
  jam and basket.

**Amendment 2 (26 November 2026, after the image review and before any R1
rerun or R2 code).** An `all_latched` class-2 state takes the stage undone at
its alarm (Amendment 1). If none is recorded, it takes the first required,
non-release stage that is false in R0's live predicates at the alarm
(`live_predicates_at_alarm`). On the current audit this changes only
`cf428856`, which gets `strawberry_on_pancake` (now 6 class-2 states); the
other `all_latched` states get the same stage either way. `coverage` reports
the class-2 states by stage source (`alarm`, `undone`, `live`, `none`).

**Amended R1 run (26 November 2026, commit `2c665401`).** `decide` was rerun
with the annotated review sheet (`r0_audit/review_20261126.csv`): 0 manual
overrides, the same 26 class 2 and 3 class 3, Gate R0 passed. `r1` then gave
**`segment_replay`**: all 26 class-2 states have a stage (23 from the alarm,
2 undone, 1 live), and no stuck stage fails the amended rule. So Amendment 1
fixed both object-rule failures (`correct_tool_on_cutting_board`,
`basket_on_dining_counter`), and Amendment 2 left no unstaged state. The
first report is kept in `r1_segments/coverage_before_amend2/`; the amended
one, with the per-stage table, is in `r1_segments/coverage/`. R1's source for
R2 is segment replay for every stuck stage. The R2 gaps listed below still
apply, since R1 only checks that enough consistent demo segments exist.

**R2: generation at the alarm states.** From each class-2 state at `a`:
an optional release-and-retreat prefix (open the gripper, lift, return to a
pre-grasp height) when the target is mis-grasped; the expert segment for the
current subtask only; then XR-1 under the task instruction for the remaining
subtasks. Success is full-task success within the fixed 0.5 H budget.
N = 10 attempts per state (different source segments or script seeds).

**Gate R** (thresholds frozen with the R2 code, before it runs): the share of
class-2 states with at least one generated success. Below 0.5, the generator
is the problem; fix it before generating training data.

*R2 design (draft, 11 November 2026; binding once committed with the R2
code).* The robot is a mobile manipulator, so plain MimicGen replay (fixed base,
object-relative arm poses) does not cover the stages that need driving
(`strawberry_on_pancake`, `basket_on_dining_counter`: 8 of the 25 staged
states). The design uses four facts from the code and the data:

- The alarm states and the demos are in different kitchens. The 5 pilot tasks
  have target-split human demos only (kitchens 1–10, target object
  instances), while the ladder runs XR-1 in the pretrain split (kitchens
  11–60, pretrain object instances). The R2a check confirmed it: 0 of the
  ~500 demos per task share a kitchen with any class-2 state. No demo
  world-frame base path can be reused, and the arm motions must transfer
  across kitchens and object instances.
- RoboCasa computes the base pose in front of a fixture with
  `EnvUtils.compute_robot_base_placement_pose(env, fixture, ref_object)`.
  NavigateKitchen uses it as its goal and counts success as base within
  0.20 m and `cos(yaw error) >= 0.98`. This gives a kitchen-independent
  goal for driving.
- `stage_segments.jsonl` splits each expert segment into upstream steps
  (pick, navigate, place, execute) with frame bounds, the target object and
  the instructions.
- The environment's 12-d action is an arm pose delta in the base frame,
  gripper, base velocity, torso and a base/arm mode switch. An executor that
  tracks pose targets produces actions in exactly the space XR-1 acts in, so
  the generated data can train XR-1 directly.

R2 has three parts:

1. **R2a source matching (no simulator).** For each class-2 state, read the
   R0 facts at the alarm (what the gripper holds, whether the target is
   tipped). Choose:
   - the first step to run: `pick` if the target is not held, the step after
     the pick if it is, with release-and-retreat first if the gripper holds
     anything else;
   - up to 10 source segments for the stage and the state's target object
     category, ranked by how close the target's pose relative to the robot
     base at the step's first frame is to the alarm state's (kitchen is not
     a criterion, since none match);
   - the stage's reference for each step: the target object for `pick`, and
     for `place` the receptacle named in the place instruction (or the
     stage predicate's fixture, e.g. the dining counter).
2. **R2b executor (simulator).** Restore the alarm snapshot. Then:
   - optional release-and-retreat: open the gripper, lift 10 cm, back off;
   - `navigate` (scripted, not replayed): in base mode, turn toward, drive to
     and align with `compute_robot_base_placement_pose(env, fixture,
     ref_object)` for the fixture holding the place reference, with a
     proportional controller on the base-velocity action; done when the
     NavigateKitchen test above holds;
   - `pick` / `place`: take the source end-effector poses relative to the
     step's reference at the step's first frame, transform them into the
     alarm scene, approach the first pose by interpolation, then track the
     poses with the arm's pose-delta action and the source's gripper
     commands;
   - stop the expert once the stage predicate holds for 5 steps, or after the
     source segment's length plus 50% (navigation: 300 steps).

   Then XR-1 takes over: task instruction, context reset, until success or
   the fixed budget (0.5 H from the alarm, expert time included). The
   observations are recorded as XR-1 receives them, with the executed actions,
   the source segment and the step boundaries.
3. **Executor checks before Gate R**:
   - *self-replay* (tests the controller): from a target demo's own state at
     the segment start, replaying its own segment must complete the stage in
     at least 0.9 of 20 demos per stage;
   - *pretrain transfer* (tests what the alarm states need: other kitchens,
     other object instances, scripted driving): 20 fresh pretrain-split
     resets per task, seeds disjoint from Phase A and Phase B; the executor
     runs every stage in order with sources from the target demos; per
     stage, the completion rate among runs that reached it must be at least
     0.7.

   Below these, the executor is the problem, and the alarm states are not run.

Gate R then uses N = 10 attempts per class-2 state (distinct source segments
where available) and reports two rates. The **expert rate** is the share of
attempts where the expert completes the stuck stage, which separates executor
failures from continuation failures. The **full rate** is the share of
attempts ending in full-task success; Gate R uses this one, at the 0.5
threshold above.

Open before the code:
- the arm controller's delta scaling and frame (OSC pose, base frame), read
  from the composite controller config at run time and tested in self-replay;
- whether pick grasps transfer from target to pretrain object instances of
  the same category; the pretrain-transfer check measures it, and a failing
  category falls back to a scripted top-down grasp on the object's bounding
  box;
- the GarnishPancake state `cf428856ba92f99d9d7d`: resolved by Amendment 2
  (stage `strawberry_on_pancake`);
- *removing the wrong tool*: in 4 of the 5 CuttingToolSelection class-2
  states the wrong tool lies on the cutting board
  (`wrong_tool_not_on_cutting_board` undone), for example the knife next to
  the carrot while the peeler is still in the drawer. Success needs it off the
  board, and no human demo has that step, since demonstrators never put the
  wrong tool there. R2 needs a pick from the board and a place on the counter
  for it, from pick segments of the same tool category or a script;
- *non-task objects in the gripper*: R0's `holding` lists task objects only.
  In `9aaa49f0` the robot holds a piece of ham from the fridge at the alarm
  (and in `4e582d6b` it grasps a coconut later). The release-and-retreat test
  must read the gripper itself (fingers closed on any body), not `holding`;
- *mugs on the tray's edge*: in 4 of the 7 ArrangeTea class-2 states the mug
  rests on the tray's rim (`mug_on_tray` false), and in one it stands on the
  counter beside the tray. The stage's demo segments pick the mug from a
  cabinet, so the pick must transfer to a mug on the counter or the tray. The
  pretrain-transfer check does not test this start, because its runs reach
  the stage with the mug still in the cabinet.

**R2 code (27 November 2026, before any R2 output; this makes the design
binding).** `robocasa/recovery/expert_recovery.py` implements R2a–R2b, the two
executor checks and Gate R with the thresholds above. Where the draft left a
choice open, the code fixes it as follows:

- *Facts at the alarm.* R2a reads them from the restored alarm snapshot, not
  from the R0 records, because R0 stores no orientations, no base pose and
  only task-object grasps. "Holds something" means both finger pads touch the
  same non-robot body, so the ham in `9aaa49f0` triggers the release.
- *Stage table.* For each (task, stage) the code lists the moved object and
  the reference, taken from the predicates. Two cases are special:
  - The correct and wrong tool come from the scene's food (`_CUTTING_MAP`).
  - Fixture stages (`cabinet_open`, `cabinet_closed`, `drawer_open`,
    `fridge_open`) navigate to the fixture first, then replay relative to the
    robot base.
  A stage stuck at `gripper_released` gets only the release.
- *Reference frames.* Each step is replayed in a frame that keeps a
  reference's position and heading and ignores its tilt:
  - pick: the target object;
  - place on an object: the receptacle;
  - place on a fixture (dining counter) or a fixture step: the robot base,
    after navigation.
- *Controller.* `probe-controls` measures the gains: the motion per step for
  each unit action, fitted by least squares for the arm in the base frame and
  for the base in its own frame. A passing probe has R² ≥ 0.9, condition
  number < 20 and no motion leaking between arm and base mode; the executor
  refuses gains from a probe that did not pass. The probe also measures the
  torso's effect on the base height, in both modes. This replaces reading the
  composite controller's config. All poses come from the observation's state
  keys, which the policy and the LeRobot demos share. Self-replay checks that
  shared convention at every segment start (difference ≤ 1e-3, otherwise the
  demo is reported as a mismatch). This settles the first open item above.

  *Probe amended (27 November 2026, after the first probe and before any
  executor run).* The first probe (ArrangeTea, pretrain seed 0) had R² 0.99,
  0.97 and 0.95 (arm position, arm rotation, base), condition numbers 1.3–3.1,
  arm-mode commands moving the base by at most 2e-5 m per step, and torso
  0.0077 m per step per unit in both modes. It failed only on base-mode commands
  moving the hand in the base frame: 0.013 m in one step against 5e-3.
  That rule measured the step-to-step change while the base accelerates, which
  cannot tell a lagging arm from one that holds its world pose. The executor
  re-approaches the first arm frame after base motion (beyond TRACK_TOL), so
  a transient lag does not matter; an arm left at its world pose would
  (carrying during navigation). The rule now: after each base-mode run, 20
  steps of zero motion, and the hand must be back within 5e-3 m of its
  starting pose in the base frame. A zero-motion run of the same length
  checks the restore itself (also within 5e-3 m). The per-step value is still
  reported, with each run's base travel, turn and settled offset. The other
  thresholds are unchanged.

  *Amended again (27 November 2026, after the second probe, still before any
  executor run).* The second probe gave the same gains, the largest base
  travel 0.062 m and turn 0.17 rad, and the hand 7.3 mm off after the base runs
  and 7.3 mm off after the zero-motion run. The arm is not left behind
  (that would be about 6 cm). The 7 mm happens with no command at all, so
  it is drift, not a leak from base mode, and a fixed 5e-3 m on the
  zero-motion run tested the wrong thing. What the executor needs instead:
  - *Base runs against the zero-motion run.* After each base run plus 20
    steps of zero motion, the hand must be within 5e-3 m of where the
    zero-motion run's hand is after the same number of steps (a difference
    of vectors, not of norms).
  - *Drift over a navigation.* The executor sends no arm command while the
    base drives, for up to 300 steps (`NAVIGATE_MAX_STEPS`). Zero-motion runs
    of 300 steps in each mode must keep the hand within 0.02 m (TRACK_TOL)
    of its start in the base frame. The probe reports the offset every 10
    steps and the final offset vector, so a drift that keeps growing is
    visible as such.

  *Third probe (27 November 2026): the 7 mm comes from the restore.* With
  the zero-motion runs first, straight after the environment reset, the hand
  drifted 8e-6 m over 300 steps in either mode. The same run made after
  the motion runs (second probe) drifted 7.3 mm, and every base run, each
  restored after the previous one, ended 7.3 mm off. `restore_world` (the
  evaluator's `env_to_last_good`, through the wrapper's `reset_to` with
  states only) sets the simulator state and does not touch the robot's
  controllers, so their goals, and any frame they keep, carry over from the
  previous run. Gate R restores alarm snapshots this way on a reused
  environment, and so did every ladder branch. `probe-restore`
  (`r2-probe-restore`, diagnostic only) measures the hand's motion after a
  restore that follows each kind of motion (arm, base, turn, torso, none),
  with and without `reset_controllers` (each part controller's goal set to
  the current state), checks whether a forward base command still points
  forward after the base has turned, and lists the controllers' goal and
  frame attributes. Until it has run, the probe stays failed and no executor
  check runs.

  *First restore probe (27 November 2026), read against robosuite's source.*
  The composite controller (`HybridMobileBase`) gives the arm every action
  slice in both modes but switches its goal update: "achieved" (current
  hand + delta) in arm mode, "desired" (previous goal + delta) in base mode.
  So in base mode the arm holds the goal of its last arm-mode step, and after
  a restore that is the previous run's hand pose: with zero motion in base
  mode the hand moved 49–53 mm after an arm move, 0 mm in arm mode. robosuite's
  `reset_goal` made it worse (330–357 mm in base mode): it writes the
  world-frame hand pose into a goal that this base-frame controller reads in
  the base frame. Smaller offsets remain after base and torso motion (7.5 mm
  after driving, 20 mm after turning, 10.7 mm after the torso, in arm mode),
  which the arm goal does not explain. The base controller
  (`LegacyMobileBaseJointVelocityController`) rotates each planar command by
  the heading change since the episode reset (`init_ori`, set at reset).
  Whether that keeps commands in the current base frame is not settled: the
  one forward command after a 0.51 rad turn moved 2.7 mm instead of 28.7 mm,
  probably blocked.

  Second version of the diagnostic: `reset_controllers` now sets the arm goal
  to the current hand pose in the base frame, the torso goal to its current
  position, and the base's velocity goal to zero, and keeps the base's heading
  reference, as in the original rollout. It is compared with a plain restore
  and with a full reload (`reset_to` with the model XML, then
  `reset_controllers`). The turn test drives forward, back, left and right
  after turns of ±0.5 rad, marks a command that moves less than half as far as
  at the start pose as blocked, and takes the median heading change over the
  rest. Next: the restore used by the probe and by Gate R follows from it.

  *Second restore probe (27 November 2026).* With `reset_controllers` after
  the restore, every trial stayed within 0.01 mm, in both modes, after every
  perturbation; the full reload gave the same. Without it: 49–53 mm in base
  mode after an arm move, and 8.5 mm (driving), 20.2 mm (turning) and 15.4 mm
  (torso) in arm mode, so the arm goal is not the only stale state. In arm
  mode the goal is the current hand pose read in the arm's origin frame, and
  robosuite refreshes that origin only inside `run_controller`, after
  `set_goal`; `reset_controllers` refreshes it first. The turn test was
  spoiled by contact at the start pose (half the commands blocked, the rest
  between -0.30 and +0.52 rad).

  **Decision (27 November 2026, before any executor run).** Every R2 world
  (`SimWorld`: probe, self-replay, transfer, Gate R) calls `reset_controllers`
  after the reset or restore it is built on, without a physics step. A fresh
  `env.reset()` needs it too: robosuite's own `reset_goal` leaves the arm's
  base-mode goal in the world frame, so a base-mode command before the first
  arm-mode one would swing the arm. The probe now also backs away from the
  start pose (40 steps), then checks forward, back, left and right after
  turns of ±0.5 rad. A command is blocked if the base touches anything but
  the robot and the floor, or moves less than half as far as before the
  turn. The probe passes only if every direction is free before the turn and,
  after each turn, at least two are free with a median direction change
  within 0.1 rad. Commands kept in a frame fixed at the episode reset would
  change by about -0.5 rad and fail it.

  *Fourth probe (27 November 2026).* With `reset_controllers`, every check
  passed except the turn check: R² 0.99/0.98/0.95, condition numbers
  1.3–3.1, arm commands moving the base by 2e-5 m per step, the hand 0.27 mm
  off after base runs, drift at most 7.5e-6 m over 300 steps, and no
  direction blocked after backing off. After turns of +0.52 and -0.52 rad
  every direction changed by -0.39 to -0.53 rad and +0.39 to +0.53 rad
  (medians ∓0.45). So RoboCasa's base controller takes planar commands in
  the heading it had at the episode reset (`init_ori`), not in the current
  one. Part of the spread came from the test: the reference drives started
  while the base was still rolling back from the back-off.

  **Decision (27 November 2026, before any executor run).** The executor
  rotates each planar base command by the heading change since the base
  controller's reference (read from the controller as `command_frame_yaw`),
  in navigation and in tracked base-mode frames. The probe fits the base
  gains in that command frame. Its turn check starts each drive from rest
  (10 zero-motion steps) and now tests this model: after each turn, the
  median gap between the observed direction change and minus the change in
  `command_frame_yaw` must be within 0.1 rad. The probe reports each check by
  name (`checks`).

  *Bug found while making this change.* Navigation sent its base commands
  with the gripper open, so navigating while holding something (a navigate
  step between a pick and a place, or navigating first when the target is
  already held) would have dropped it. The executor now keeps the last
  commanded gripper state, starting closed when the gripper holds something.
  A test covers it and fails on the old code.

  *Fifth probe (27 November 2026, commit ab278cf): passed.* Every check
  passed (`control_probe.json`): R² 0.990, 0.978 and 0.950 (arm position,
  arm rotation, base), condition numbers 1.34, 1.39 and 3.09, arm commands
  moving the base by 2.1e-5 m per step, the hand 0.27 mm off after base runs
  (5.6 mm peak lag in a step), drift at most 7.5e-6 m over 300 steps, torso
  0.0077 m per step per unit in both modes. Turn check: all four directions
  free before and after turns of ±0.521 rad, direction changes ∓0.46 to
  ∓0.49 rad, model gap median ±0.047 rad and at most 0.061 rad. The
  remaining gap is systematic: the commands turn by about 0.92 of the
  heading change, which navigation corrects in closed loop. Self-replay
  started at 10:33 on r9n7, GPU 0
  (`..._r2_self-replay_20261127_103314.log`).

  *First self-replay (27 November 2026, commit 1503bdf): failed.* It ran
  11 stages × 20 demos with no errors. The convention residual was at most
  1.8e-7. Stages completed out of 20:

  | Stage | Done | Stops |
  | --- | --- | --- |
  | ArrangeBreadBasket cabinet_open | 12 | 8 program_end |
  | ArrangeBreadBasket bread_in_basket | 14 | 6 program_end |
  | ArrangeBreadBasket basket_on_dining_counter | 2 | 16 program_end, 2 cap |
  | ArrangeTea kettle_on_tray | 20 | |
  | ArrangeTea mug_on_tray | 19 | 1 cap |
  | ArrangeTea cabinet_closed | 0 | 18 program_end, 2 cap |
  | BreadSelection croissant_on_cutting_board | 6 | 14 program_end |
  | BreadSelection jam_on_cutting_board | 7 | 13 program_end |
  | CuttingToolSelection correct_tool_on_cutting_board | 15 | 5 program_end |
  | GarnishPancake fridge_open | 10 | 6 program_end, 4 cap |
  | GarnishPancake strawberry_on_pancake | 0 | 20 cap |

  Only kettle_on_tray reaches the 0.9 bar. In strawberry_on_pancake episode 0,
  the pick tracked all 264 frames at one step each but ended without a grasp.
  The navigation to the pancake then drove 300 steps toward a goal 4 m away
  and did not reach it.

  The records cannot say why a stage failed, so nothing was changed on a
  guess. The findings and changes from reading the code:
  - *Bug: the grasp check was read as always true.* `SimWorld.holding`
    returned `gripper_holds_any`'s (bool, bodies) tuple, which is always
    truthy. Every simulator run therefore started navigation with the
    gripper commanded closed. It now returns the bool. A test covers a check
    that returns the bodies.
  - *Amendment: a tail hold.* A stage segment ends with its subtask, but
    R1 matches a predicate that turns true up to `BOUNDARY_TOLERANCE` = 10
    frames after a boundary to the earlier segment. The executor needs the
    predicate for 5 steps. A replay that ends with the segment can therefore
    miss a stage the demo completed. After the last phase, the executor now
    holds still for 15 steps (`TAIL_STEPS`, counted beyond the cap) and
    watches the predicate. This applies to transfer and Gate R too.
  - *Diagnostics.*
    - Each record now stores how many frames after the segment end the demo's
      predicate became stable (`first_true_after_end`).
    - Track phases log the hand's lag when each frame is passed (median and
      maximum position and rotation error), frames that needed more than one
      step, the pose error at each gripper close, and whether a pick ends
      holding something.
    - Navigation logs its start and final distance, its final heading error,
      and steps with base contact.
  - *Control: the demo's own actions.* `self-replay --action-replay`
    restores the same state again and replays the demo's recorded actions
    open loop, plus the same tail. If those complete the stage, the restore
    is sound and the executor is at fault. If they do not, the restore or
    the stage segment is.
  - `--record N` writes videos of the first N demos per stage (executor and
    action replay). `--stages` limits the run.

  Next: `r2-self-replay-diag` (5 demos per stage, the action-replay control,
  2 videos per stage). The full 20-demo self-replay reruns after the
  executor fixes that the diagnostics point to.
  The first diagnostic launch (commit 629fab8) crashed on every demo: the
  video-count argument and the per-demo record shared a name. The argument
  is now `videos`, and a test runs the whole self-replay loop on the
  kinematic test world, so loop code no longer meets its first run in the
  simulator. The crashed run's output was moved aside, not resumed.

  *Diagnostic self-replay (27 November 2026, commit 463160a, 5 demos per
  stage).* Stages completed by the executor, then by the demo's own actions
  from the same restore:

  | Stage | Executor | Demo actions |
  | --- | --- | --- |
  | ArrangeBreadBasket cabinet_open | 4/5 | 5/5 |
  | ArrangeBreadBasket bread_in_basket | 3/5 | 5/5 |
  | ArrangeBreadBasket basket_on_dining_counter | 0/5 | 5/5 |
  | ArrangeTea kettle_on_tray | 5/5 | 5/5 |
  | ArrangeTea mug_on_tray | 5/5 | 5/5 |
  | ArrangeTea cabinet_closed | 0/5 | 2/5 |
  | BreadSelection croissant_on_cutting_board | 5/5 | 5/5 |
  | BreadSelection jam_on_cutting_board | 4/5 | 3/5 |
  | CuttingToolSelection correct_tool_on_cutting_board | 4/5 | 4/5 |
  | GarnishPancake fridge_open | 4/5 | 5/5 |

  Readings:
  - *The restore is sound and tracking is close.* The demo's own actions
    complete 43 of 50 stages. The hand trails the source frames by a median
    of 1–6 mm (at most 2 cm, the tolerance). At most gripper closes it is
    within 7 mm of the demo pose.
  - *Navigation is the main executor failure.* In basket_on_dining_counter,
    all five navigations ran 300 steps without arriving, with base contact
    on 215–292 of the steps. In one the robot ended farther from the goal
    than it started (1.15 m, then 2.44 m). The demo actions complete all five.
  - *Stages that settle after the segment.* cabinet_closed settles 1–3 frames
    after R1's segment end, and the two jam failures 5 and 7 frames after.
    Holding still for 15 steps does not complete them, even with the demo's
    actions. The demo needed those frames' motion, not just time.
  - *The finger-pad grasp check misses grasps.* It reported no grasp after
    picks that then completed their place (kettle, croissant, mug).

  Changes (amendments):
  - A source now runs on past R1's segment end to the frame where the demo's
    predicate has held for `STABLE_FRAMES` (`first_true + 5`) when that is
    later. The executor and the action control replay those frames too. The
    15-step tail stays.
  - `SimWorld.holding` is true if the finger pads hold one body *or*
    RoboCasa's `check_obj_grasped` holds for any task object.
  - Navigation logs a trace every 10 steps (pose, command-frame heading,
    contact), its path length, and the cosine between the wanted and the
    actual displacement direction per step. A blocked base and a base driving
    the wrong way look different in it.

  Next: a targeted diagnostic run on the failing stages (`R2_STAGES`), and the
  basket_on_dining_counter videos. Navigation is redesigned on that evidence,
  not before.

  *The basket videos (episodes 0 and 1).* The recorded base positions and the
  camera frames show the base was blocked; it did not drive the wrong way.
  - Episode 0: the command stayed saturated for more than 200 steps while the
    base stood at (3.46, −2.55), beside the dining counter's corner.
  - Episode 1: the base was pinned against the island's end after 0.75 m, with
    the basket held over the floor.
  - The demo's own actions drove about 100 base steps around to the
    counter's long side and placed the basket there.
  The straight line toward RoboCasa's placement pose cuts across the corner of
  the fixture it drives to.

  *Amendment: planned navigation (`robocasa/recovery/base_planner.py`).*
  - *Obstacles.* Every fixture whose bounding box (`get_ext_sites`) spans the
    base's height band (bottom below 0.60 m, top above 0.05 m), projected to
    its floor-plane hull. Floors are excluded. A footprint containing the start
    or the goal is dropped and logged, since the base cannot stand inside a
    real obstacle.
  - *Grid.* 5 cm cells storing their distance to the nearest footprint.
  - *Search.* A* over 8-connected cells. Cells closer than 0.10 m to a
    footprint are excluded. Cells closer than 0.45 m cost extra (up to 21
    times a free cell), so the path keeps clear of furniture. A start or goal
    inside the excluded band, such as a robot standing against a counter,
    joins the nearest allowed cell.
  - *Following.* The controller aims at a point 0.3 m ahead on the path,
    keeping the goal heading, and drives the last stretch straight to the goal
    pose. The step limit is 1.5 times the planned length at 0.02 m per step,
    at least 300 and at most 600. The probe's drift check covered 300 steps;
    it measured 7.5 µm over that span.
  - *Fallback.* The old straight drive when no obstacles are known or no path
    exists. The log says which was used (`plan`), with the planned and
    straight-line lengths, the start and goal clearances, and the path.
  - *Tests.* In a test world where an island physically stops the base, the
    straight drive is blocked on more than 100 steps and never arrives; the
    planned drive arrives without touching it. The fixture footprints, the
    clearance band and the A* search have not yet run in the simulator.

  *First planned navigation (self-replay-diag3, basket episode 0, commit
  cacf4df).* 39 fixture footprints, none dropped; the start and the goal 0.19
  and 0.21 m from the nearest footprint; a 1.79 m path against 1.62 m
  straight. The stage completed, but the base stopped 0.72 m from the goal,
  in contact for 248 of 300 steps.

  The trace shows the base did not follow the path. The path runs straight
  along x = 4.81 m, but as the robot turned to the goal heading (−π/2), the
  base drifted in −x and pinned at (4.08, −2.55). At yaw −1.57 the follower
  wanted (+0.29, −0.30) and the base moved (−0.23, −0.27), about 85° off.

  *The base command frame, measured from recordings.* In the four recorded
  basket runs (executor and demo actions, episodes 0 and 1), base-mode steps
  were binned by heading. In every bin, the world angle of the motion minus
  the angle of the command equals the current heading: −1.59 at −1.57,
  −1.57 at −1.54, −2.96 at −3.12, −0.20 at −0.07. The human demonstrators'
  own actions behave this way too. In these restored episodes the base
  therefore takes commands in its current body frame. The reset-heading
  model from the fourth probe, measured in a fresh pretrain-split reset with
  a state-only restore, rotated every command by the full heading change
  here.

  *Amendment: the command frame is measured while driving.* Every base step
  (navigation, and base-mode frames inside a tracked step) compares the
  motion with the motion the gains predict for the command. The gap from the
  model's command-frame angle goes into a filtered offset (30% per step),
  and the next command uses the model corrected by that offset. Steps moving
  less than 4 mm, or with the base in contact, are not measured. Each
  navigate and base-mode track log reports the final offset and the median
  gap. That records which convention held in each environment (self-replay,
  transfer, Gate R) without assuming one.

  In a test world with body-frame commands and a model claiming the reset
  heading, a drive with a half turn arrives, and the offset reaches π. With
  the filter off, the same drive misses. A world matching its model keeps a
  zero offset.

  *Targeted reruns (27 November 2026).* diag3 ran on commit cacf4df (planned
  path, extended sources), diag4 on 54f5313 (plus the measured frame). Stages
  completed by the executor / by the demo's actions, 5 demos each:

  | Stage | diag3 | diag4 |
  | --- | --- | --- |
  | bread_in_basket | 3 / 5 | |
  | basket_on_dining_counter | 1 / 5 | 3 / 5 |
  | cabinet_closed | 0 / 5 (4 task_success) | |
  | jam_on_cutting_board | 5 / 4 | |
  | strawberry_on_pancake | 0 / 4 | 2 / 4 |

  - *Extended sources work.* The demo actions now complete cabinet_closed
    5/5 (2/5 before) and jam 4/5. The executor completes jam 5/5.
  - *Counting bug.* cabinet_closed is ArrangeTea's last stage. In 4 runs the
    task succeeded with it, and the executor stopped on `task_success`
    before the 5-step hold, so the stage was not counted. A stage whose
    predicate is true when the task succeeds now counts as completed.
  - *The measured frame works.* With it, navigation reached the goal in 6 of
    10 drives (0 of 10 in diag3). The final offsets were −1.71, −3.07, 2.81,
    −3.03, 1.51 and −1.46 rad, which matches body-frame commands, as the
    recordings showed.
  - *All four remaining navigation failures were open doors.* The base
    pressed on `fridge_main_group_fridge_door` (strawberry episodes 0 and 4,
    424 of 429 steps) or on a cabinet's door (basket episode 1, strawberry
    episode 2). The previous stage had opened them. Fixture boxes cover the
    closed fixture, not a door standing open.

  *Amendment: door obstacles.* Navigation obstacles now also include each
  body with "door" in its name: the bounding boxes of its collision geoms at
  their current pose, projected to the floor. Boxes, spheres, cylinders,
  capsules and ellipsoids come from the geom sizes, meshes from MuJoCo's
  `geom_aabb`. The same height band applies (bottom below 0.60 m).

  Still open, executor-side: bread_in_basket episodes 0 and 1 and basket
  episode 4. The demo actions complete them; the executor reaches the place
  step and does not complete it. One pick ended without a grasp despite
  closing 3.7 mm from the demo pose. Their videos come next.

  *diag5 (commit b955034, 5 demos per stage).* Executor / demo actions:
  bread_in_basket 3 / 5, basket_on_dining_counter 3 / 5, cabinet_closed 4 / 5
  (the task-success count now applies), strawberry_on_pancake 4 / 4 (0 in
  diag3). Navigation reached 8 of 10 goals. Both misses again pressed on a
  door: basket episode 1 on a cabinet door for 294 steps, strawberry
  episode 2 for 450.

  *The bread videos (episodes 0 and 1).* Both executor failures drop the
  bread in transport after a good grasp. In episode 1 the bread is in the
  gripper at step 165 in both runs; by step 230 the executor's bread is
  falling while the demo-action run still holds it. In episode 0 it sits
  tilted on the fingertips by step 200. The recorded actions show the
  executor's commands are much rougher than the demo's over the same frames.
  Step-to-step change, median (maximum): 0.158 (1.73) against 0.050 (0.25),
  and 0.256 (0.85) against 0.071 (0.35). Rotation command medians: 0.388
  against 0.066, and 0.265 against 0.209. Commanding the whole remaining
  error each step, with the arm controller's lag, overshoots and chatters.
  The hand stays within millimetres on average but shakes the bread loose.

  *Amendment: feedforward tracking.* In arm-mode frames the executor now
  sends the demo's own arm action for the frame, carried to here, plus 30%
  of the current pose error (`FEEDBACK_GAIN`). "Carried to here" means the
  motion the gains predict for the demo action, rotated from the demo's base
  frame through the source-to-here transform into the current base frame.
  In self-replay that rotation is the identity, so the demo action comes
  back unchanged. A frame is passed when the hand is within 2 cm of the
  next frame's pose. Until then, only 50% of that error is sent
  (`CATCHUP_GAIN`), and the demo action is never sent twice. The last frame
  of a step finishes once its action is sent, since no later pose was
  recorded. Base-mode frames are unchanged. Tests:
  - in an exact world, self-replay sends exactly the demo's actions;
  - from a moved and turned base, the hand follows the transformed path
    exactly;
  - an arm reaching 70% of each command stays within tolerance through the
    correction alone;
  - one reaching 30% needs catch-up steps but stays within tolerance, with
    no command reversals.

  *Amendment: the start escape cannot cross obstacles.* A start or goal
  closer than 0.10 m to a footprint joins the nearest clear cell. That
  search used 8-neighbours through any cell, so it could jump across a thin
  open door. It now uses 4-neighbours and never passes a cell within half a
  cell diagonal (3.5 cm) of a footprint. A test reproduces the trap: a
  robot boxed in a 17 cm pocket between an open door and a neighbouring
  fixture. The old search jumped across the door; the new one leaves down
  the pocket. Whether this was the cause of the two door misses is not yet
  confirmed; their traces were not inspected.

  *Second self-replay (27 November 2026, commit ce40259, 20 demos per
  stage): failed on two stages.* No errors; every convention residual is
  below 2e-7. Nine stages pass:
  - 20 / 20: bread_in_basket, kettle_on_tray, mug_on_tray,
    croissant_on_cutting_board, jam_on_cutting_board;
  - 19 / 20: cabinet_open, cabinet_closed, correct_tool_on_cutting_board,
    fridge_open.

  Two fail: basket_on_dining_counter 12 / 20 (0.60) and
  strawberry_on_pancake 11 / 20 (0.55). All nine strawberry failures stop
  at the expert cap (1.5 x the executed source frames, navigation apart),
  not at a wrong stage end. Feedforward tracking fixed the bread drops
  (3 / 5 in diag5, 20 / 20 here).

  *Phase breakdown of the two failing stages.* Every pick in both stages
  ends holding the object, with a median lag of at most 0.6 mm.
  - strawberry_on_pancake: all nine failures are navigation failures. None
    reached the goal; the cap then ran out on the place step, from a base
    1.7 to 4.5 m from its goal. Eight pressed on an open door for most of
    the drive:
    - the open fridge door: episodes 6, 8, 10, 18 and 19, about 280 to 290
      contact steps each;
    - stack_1_front's left door: episodes 2, 9 and 16, 395 to 451 contact
      steps.

    Episode 3 ran its 300 steps with no contact and ended 2.07 m from the
    goal. All eleven successes reached the goal.
  - basket_on_dining_counter: of eight failures, two are navigation
    failures. Episodes 1 and 6 pressed on stack_1's right door for 294 and
    298 of 300 steps. Episode 11 also missed its goal on a door and still
    succeeded. The other six reached the goal and then failed to place:
    - episodes 4, 7, 12 and 15 ran the place step to its end without the
      basket on the counter;
    - episodes 10 and 19 ran out the cap during it.

    Their place lag is far above the pick's. Median 0.13 to 1.4 cm against
    0.02 to 0.06 cm, up to 2 cm. Episode 7 held one frame for 22 steps.

  So two problems remain. Open doors still stop navigation with the door
  obstacles in place. And the basket place, carried to a base pose other
  than the demo's, does not finish in six of twenty episodes. Next: the
  navigation plan logs of the failing episodes (was a path planned, was the
  door dropped as containing the start or goal), and a diagnostic run of
  both stages (all 20 demos, the action-replay control, videos).

  *The plan logs.* Every failing drive had a planned path, and no obstacle
  was dropped. The base pinned on the door within about 30 steps, while
  turning to the goal heading. The cause is the robot model. The planner
  treated the base as a point that must stay 10 cm from footprints. In
  robosuite's Omron base the collision box (`pedestal_feet_col`) is
  0.70 x 0.50 m, centred 0.20 m behind the pose the controller steers, and
  the yaw joint is 0.21 m behind it. The rear corners reach 0.60 m from the
  steered point and swing through doors as the base turns.

  *Amendment: the planner moves the base's box.* Search states are
  (cell, heading), with 16 headings. Moves go to the 8 neighbouring cells at
  a fixed heading or turn one heading bin in place about the yaw axis.
  - For each heading, a grid holds the box's clearance with its yaw axis at
    each cell. It is the minimum of the footprint distance field over the
    box's cells, widened by half a cell diagonal. On a cell centre (every
    planned state) it matches the exact box gap to within 3.5 cm.
  - A state needs `HARD_GAP` = 3 cm of clearance. Below `SOFT_GAP` = 15 cm
    it costs extra. A heading bin costs 5 cm of travel.
  - Door footprints are rasterised conservatively (every cell they touch
    reads 0), so a box cannot slip through a 2 cm door between cells.
  - A start or goal box closer than 3 cm (parked against a counter's
    overhang) first moves straight out at its own heading. It never comes
    closer to what it touches, nor closer than 2 cm to a door.
  - The follower aims 0.15 m ahead along the path (a radian counts 0.3 m)
    and returns the controller pose, heading included. The base turns where
    the path turns, not straight away.
  - The navigation step limit counts turning as well as distance.

  `SimWorld.base_shape` measures the box and the yaw-joint position from the
  model (the mobile base's collision geoms in its body frame) and falls back
  to the robosuite numbers. The plan log records it (`base_shape`) with the
  planned turn. Tests:
  - the grid's box clearance matches the exact gap at all 16 headings;
  - a 2 cm door through the box is never missed;
  - the path goes around an island with no box overlap anywhere along it;
  - the base turns lengthwise before a 0.62 m corridor it cannot cross
    sideways;
  - the base leaves a counter it is parked 2 cm from;
  - a base parked 1.5 cm beside an open door never crosses it;
  - the executor drives around an island where the straight line pins.

  The grid and the search take about 0.5 s on a 10 x 8 m scene.

  *diag7 (commit 009b95b, the two failing stages, 20 demos each, videos).*
  The box planner reads the base shape from the model as expected (half
  0.35 x 0.25 m, centre -0.20 m, yaw axis -0.21 m).
  - strawberry_on_pancake: 18 / 20, the same as the demo's own actions
    (18 / 20). It passes; all nine earlier failures were door pins.
  - basket_on_dining_counter: 13 / 20, against 20 / 20 for the demo's
    actions. Every drive reached its goal with no contact (episode 1 had
    pinned on a door for 294 steps before). All seven failures are at the
    place.

  *The basket videos.* In six failures (episodes 1, 4, 7, 10, 15, 19) the
  executor sets the basket down in the dining counter's sink. In episode 8
  it lands tilted on a small object on the counter. The hand goes as low as
  in the demo; the place point is wrong. The drive stops at RoboCasa's
  placement pose, centred on the fixture. A place on a fixture is replayed
  in the base frame, so it lands wherever the base stands: in these
  kitchens, the sink in the middle of the island. The demo had stood
  elsewhere along the counter (in episode 1, 1.2 m away).

  *Amendment: a drive before a place on a fixture chooses where along it to
  stop.* The navigate phase names the place step (`stage_phases`).
  `place_offset` is where the source's place leaves the object (or the hand),
  in the base frame at the step's start. `choose_place_goal` slides
  RoboCasa's pose along the fixture's front in 2.5 cm steps, nearest the
  centre first, and takes the first base position where:
  - the place point is at least 8 cm inside the fixture's top;
  - it is at least 12 cm from any other fixture at the top's height (a
    sink, a cooktop; not the cabinets below nor wall cabinets above);
  - it is at least 15 cm from objects standing there, apart from what the
    hand carries;
  - the base box does not overlap other footprints.

  If no position qualifies, the centred pose is kept, and the log says why
  per reason (`place_rejected`). `SimWorld.place_goal` builds these from the
  fixture boxes and the scene. The navigation log records the shift, the
  place point and the offset. Object-referenced places are unchanged. The
  change affects the two fixture places, basket_on_dining_counter and
  plate_on_table. Tests:
  - a free centre is kept;
  - a place over the sink moves off it by the least slide, still facing the
    fixture;
  - an object on one side, or a fixture blocking the base on that side,
    sends it to the other;
  - with no free spot the centred goal is kept and reported;
  - the offset is where the demo left the object;
  - the phase names the place step;
  - the executor drives to the world's chosen goal.

  *diag8 (commit 3fffd0e, basket_on_dining_counter, 20 demos): 20 / 20.*
  The drive slid 0.33 to 0.53 m off the sink (`sink_island_group`) in the
  six episodes that had placed into it before (1, 4, 7, 10, 15, 19), and in
  episode 6. In episodes 8, 12 and 18 it slid 2.5 to 12.5 cm to clear a
  distractor object on the counter (`dstr_dining2`). The other ten kept the
  centred pose. The
  full 20-demo self-replay of all eleven stages reran next, since the box
  planner and the place spot change every stage that drives.

  *Third self-replay (commit 0750d99, 220 records, 27 November 2026):
  passed, all eleven stages at or above 0.9.* Errors 0; the largest
  convention residual was 1.8e-7.

  | Task | Stage | Completed / 20 |
  | --- | --- | --- |
  | ArrangeBreadBasket | basket_on_dining_counter | 20 |
  | ArrangeBreadBasket | bread_in_basket | 20 |
  | ArrangeBreadBasket | cabinet_open | 19 |
  | ArrangeTea | cabinet_closed | 19 |
  | ArrangeTea | kettle_on_tray | 20 |
  | ArrangeTea | mug_on_tray | 20 |
  | BreadSelection | croissant_on_cutting_board | 20 |
  | BreadSelection | jam_on_cutting_board | 20 |
  | CuttingToolSelection | correct_tool_on_cutting_board | 19 |
  | GarnishPancake | fridge_open | 19 |
  | GarnishPancake | strawberry_on_pancake | 18 |

  strawberry_on_pancake sits exactly at the threshold, as in diag7 (18 / 20).
  One of its two misses, episode 6, stopped at the cap. Executor
  check 1 is passed; the pretrain-transfer check (check 2) runs next.

  *Pretrain transfer (commit e33dca8, 100 runs, 28 November 2026): failed.*
  Rates are completed / reached per stage; a run stops at its first failed
  stage.

  | First stage | Completed / reached | How the misses ended |
  | --- | --- | --- |
  | ArrangeBreadBasket cabinet_open | 1 / 20 | 13 cap inside the replay; 6 replayed to the end, door shut |
  | GarnishPancake fridge_open | 0 / 20 | 9 cap inside the replay; 11 replayed to the end, door shut |
  | BreadSelection croissant_on_cutting_board | 1 / 20 | 15 cap inside the pick; 4 cap after the pick |
  | ArrangeTea kettle_on_tray | 7 / 20 | 7 cap inside the pick; 5 picks closed on nothing |
  | CuttingToolSelection | 0 runs | 20 errors: no sources for `drawer_open` |

  Later stages were reached too rarely to rate: mug_on_tray 1 / 7, and one
  run each for bread_in_basket, cabinet_closed and jam_on_cutting_board.

  What the records show:
  - *Fixture stages.* In 37 of the 40 runs the reset already counts as at
    the fixture, so the robot does not move. The demo's hand path, replayed
    in the robot's base frame, is tracked to within 1–3 mm (median lag) in
    all 17 runs that finish it. Yet the door stays shut: the hand follows the
    demo's path relative to where the demo's base stood, not relative to this
    door. Sources are not ranked for fixture stages (distance infinite), so
    reset *i* takes the *i*-th demo in episode order.
  - *Pick stages.* Most misses hit the cap inside the first pick, before its
    log is written. The robot does not drive when the ranked distance is
    under 0.25 m (here 0.06–0.31 m), so the object-relative hand path can lie
    where this base cannot reach it. Five kettle picks closed on nothing.
  - *CuttingToolSelection.* The R1 index has no usable `drawer_open`
    segment, so every reset raised before its first stage. Self-replay never
    noticed: its summary lists only stages that have records, and
    `drawer_open` had none.
  - Self-replay restores each demo's own state, so none of these could show
    there.

  *Amendment: base alignment and door frames (28 November 2026, before the
  second transfer run).* It replaces the rule above that fixture stages replay
  relative to the robot base.
  - *Base alignment.* Before each step replayed relative to an object or a
    door, the base drives (box planner) to the source's base pose at the step's
    start, carried through the same transform as the hand path. The hand path
    is then the demo's own in the base frame. The goal is the mobile pose that
    puts the robot base there; the planar offset between the two is read live.
    If the box does not fit at the goal, the goal moves to the nearest pose
    within 0.20 m (2.5 cm grid, same heading) where it does. If none fits, the
    base stays put and the log says `goal_blocked`. The drive counts as
    navigation, not against the step cap. Self-replay is unchanged: there the
    transform is the identity, so alignment is skipped.
  - *Door frames.* A fixture stage's steps replay relative to the door the
    source opened. That door is the fixture joint (RoboCasa's
    `door_joint_names`) that moves most over the source's segment, read once
    from the restored demo and cached in `r2/source_doors.jsonl`. The first 40
    sources per stage (episode order) are measured; the rest rank last.
    - The frame sits on the handle (mean of the handle geoms below the joint's
      body) at the joint's zero, so a partly open door gives the same frame.
    - Its x axis is the handle's horizontal opening direction, which points
      out of the fixture's front for either hinge side.
    - Sources rank by how unlike the door is: 1.0 for another type or hinge
      side, plus the difference in hinge radius and handle height, plus 0.1 for
      another door of the fixture.
    - Without a measured door (here or in the source), the step falls back to
      the base frame and is not aligned.
  - *Logs.* A stop inside a step now logs that step: the frame it reached, the
    hand's error then, and the grasp after a pick.
  - *Self-replay summary.* Every R2 stage of the tasks run is listed. A stage
    with fewer than 20 demos, none included, fails. The one exception is a
    stage whose predicate holds at the first frame of every clean demo: there
    is nothing to replay, and it passes untested (`true_at_start`). Self-replay
    writes one `no_sources` row per stage without demos, carrying that share.
    GarnishPancake's `pancake_on_plate` and `plate_on_table` are the expected
    cases.
  - *drawer_open is skipped.* CuttingToolSelection is RoboCasa's
    `ManipulateDrawer` with `behavior="close"`, whose reset opens the drawer to
    27–30% of its travel. `drawer_open` is `is_open`, which asks for 90% (of
    0.55 × the drawer's depth). It is false in every reset and in all 100 clean
    demos. Every demo segments as pick and place, and the first instruction
    reads "pick up the peeler from the right open drawer". No one performs the
    stage, and the ladder runs already exclude it (`exclude_predicates`). R2
    skips it in transfer and self-replay (`EXCLUDED_STAGES`). The third
    self-replay predates the `no_sources` rows; resuming it adds them without
    replaying anything. Resumed at 2c60536 (28 November): both GarnishPancake
    stages hold at the start of all clean demos (share 1.0), and the summary
    still passes. The records' own commit is kept in
    `git_commit_records_0750d99.txt`.

  *Pretrain transfer, aligned (commit 2c60536, 100 runs, 28 November 2026):
  failed.* No errors. Ten stages fail, and the rates barely move from the
  first run:

  | Stage | Completed / reached (aligned) | First run |
  | --- | --- | --- |
  | ArrangeBreadBasket cabinet_open | 2 / 20 | 1 / 20 |
  | GarnishPancake fridge_open | 1 / 20 | 0 / 20 |
  | BreadSelection croissant_on_cutting_board | 2 / 20 | 1 / 20 |
  | ArrangeTea kettle_on_tray | 7 / 20 | 7 / 20 |
  | CuttingToolSelection correct_tool_on_cutting_board | 0 / 20 | not reached |
  | ArrangeTea mug_on_tray | 2 / 7 | 1 / 7 |

  The rest were reached once or twice. GarnishPancake's `pancake_on_plate`
  and `plate_on_table` held at the start of the one run that reached them.

  The alignment does its job:
  - of the 100 aligned steps that drove, 97 end within 5 cm;
  - 9 were already aligned;
  - 36 goals are blocked (`goal_blocked`), and those steps stay unaligned;
  - the hand still tracks closely: median lag 3 mm per step, and 8 mm at
    the 90th percentile.

  Two causes remain. Both come from the pretrain split, which samples every
  object instance but the last 4 of each category, in other kitchens. No
  pretrain reset holds a demo's own object or door. This is the case the
  alarm states need, so the check stands.
  - *Doors of another size.* A door stage completes in 3 of the 5 runs whose
    best source door is within 0.10 of this one (`door_distance`, mostly the
    hinge-radius difference), and in 0 of the 35 further off. The replay
    moves the demo's hand arc rigidly to this door's handle. On a door of
    another radius the arc leaves the handle's circle. Of the 37 misses, 27
    stall against the door until the cap, and in 10 the hand slips off and
    the replay ends with the door shut.
  - *Objects of another shape.* In 38 of the 73 logged picks the gripper
    never closes, mostly because the cap falls during the approach. The hand
    path fits the demo's instance, not this one; that it runs into the
    object or its surroundings is the likely reading, not yet checked on
    video. Of the 35 picks that close, 23 hold the object. Picks that
    close and hold, out of logged picks: kettle 9 / 20, mug 4 / 7, croissant
    5 / 20, correct cutting tool 4 / 20.

  *Amendment: door-angle replay and the scripted grasp (28 November 2026,
  before the third transfer run).* Self-replay is unchanged; transfer and
  Gate R use both changes.
  - *Door-angle replay.* A door step's hand path is no longer moved
    rigidly. The source door's joint is read at every frame of the step from
    the demo's own states (MuJoCo's flattened [time, qpos, qvel]). The read
    is kept only if it agrees with the restored simulator, to within 1e-3, at
    the step start and the segment end; `q_track` is None otherwise. Frame
    *k*'s hand pose is held fixed relative to the source handle at the
    source's joint value. It is then placed on this door's handle at this
    door's start value plus the source's change since the step start. That
    change is signed by each door's opening direction and clipped to this
    door's range. On a door of another radius, the hand stays on the handle
    and swings on this door's circle.
    - Base alignment, base-mode frames and the torso still use the closed
      door's frame.
    - A door step without a joint track keeps the rigid replay
      (`door_track: false`).
    - `source_doors.jsonl` rows now carry the hinge axis, the anchor, the
      joint's state column and the track (`door_format: 2`). Older rows are
      measured again.
  - *Scripted grasp.* This is the fallback named above for a category whose
    grasps do not transfer, and every rated pick stage failed. It is a
    top-down grasp on the object's bounding box.
    - The fingers close across the box's narrower horizontal side, over its
      centre. The pads close 3 cm below its top, and at least 1 cm above its
      bottom.
    - The gripper's approach and closing axes are read from the finger pads
      and the gripper body, not assumed.
    - The hand moves 10 cm above the grasp, then down, closes for 15 steps
      and lifts 12 cm. This adds 150 steps to the expert cap.
    - An object whose narrower side exceeds 7 cm (the gripper opens to about
      8 cm) keeps the replayed pick, logged as `grasp_skipped: too_wide`.
      Mugs and kettles may land here.
  - *Object-path place.* Whenever the executor holds the stage's object at a
    place step, the hand moves so that the *object* follows the source
    object's path, carried to this receptacle. The hand holds the object as
    it does now. From the frame where the source opens the gripper, the hand
    repeats the source hand's motion from there. The demo's arm action
    still leads each frame, since the hand moves with the object it holds.
    This applies after either kind of pick, and to Gate R states that start
    holding the object.
  - *Logs.* A pick logs `grasp` (`scripted` or `replay`), the box width, the
    pad height and the hand's error at the grasp. A door step logs
    `door_track` and the joint values here and in the source. A place logs
    `place: object_path`.
  *Pretrain transfer, door-angle replay and scripted grasp (commit cc024a7,
  28 November 2026).* 100 resets, 0 errors. Failed again: no rated stage
  reached 0.7.

  | Stage | aligned run (2c60536) | this run |
  |---|---|---|
  | ArrangeBreadBasket cabinet_open | 1/19 | 1/19 |
  | GarnishPancake fridge_open | 1/20 | 1/20 |
  | ArrangeTea kettle_on_tray | 7/20 | 7/20 |
  | ArrangeTea mug_on_tray | 2/7 | 2/7 |
  | BreadSelection croissant_on_cutting_board | 2/20 | 4/20 |
  | CuttingToolSelection correct_tool_on_cutting_board | 0/20 | 0/20 |

  - *Doors: door-angle replay changed nothing.* All door steps had a
    checked joint track (`door_track: true`), and the hand targets followed
    this door's circle. The hand still stalls at the same point: the median
    share of frames reached is 0.41 for doors at d < 0.20 (0.43 before) and
    0.63 beyond (0.66 before). Of the 5 doors at d < 0.10, 2 were completed
    (3 before). So the stall is not the door radius. The log does not show
    where the door was when the hand stalled, nor what the robot was
    touching.
  - *Scripted grasp works on open counters.* Croissants on the counter: the
    hand reached the grasp to within 1 cm in 8/8, and held 7/8. The replayed
    croissant pick held 2/12.
  - *It fails where something is above the object.* Jam on a cabinet shelf:
    the hand stopped 17–43 cm short in 3/4. Tools in the open drawer: 23 cm
    short in 11/14, held 2/14 (the replayed pick held 2/6).
  - *Too wide.* 12/20 croissants measured 7.1–8.5 cm on the narrow side and
    went to the replayed pick. All kettles (11.7–19.3 cm) and mugs
    (7.7–10.7 cm) did too.
  - *Object-path place works once the object is held.* Stage completed after
    a held pick: kettle 7/8, croissant 4/8, mug 2/6, tool 0/4.

  *Amendment: diagnostics, ceiling check, wider span (28 November 2026,
  before the fourth transfer run).*
  - *Door diagnostics.* A door step logs `door_samples`: [frame, wanted
    joint value, actual joint value] every 25 frames, at the end and at a
    stop. Any stopped phase logs `contacts_at_stop`, the robot's contacts
    with anything but the floor.
  - *Ceiling check.* Before a scripted grasp, rays are cast upward from five
    points at pad height: the centre, both fingers and both hand edges. They
    skip the object, the robot and visual-only geoms. A collision geom within
    25 cm of the pads keeps the replayed pick, logged as `grasp_skipped:
    {blocked, clearance}`. If the check raises, the grasp proceeds and logs
    `ceiling_error`.
  - *Short grasps.* A scripted grasp that ends more than 2 cm from its target
    logs `grasp_offset` (eef minus target) and `grasp_contacts`.
  - *Span.* The widest narrow side for a scripted grasp goes from 7.0 to
    7.6 cm (the fingers open to 8 cm). This takes the croissants and mugs
    measured at 7.1–7.6 cm.
  - *Videos.* `transfer --record N` records the first N resets per task under
    `videos/<task>/seed_<seed>`. The launcher takes `R2_TAG` (a separate
    output folder) and `R2_ARGS` (extra arguments).

  *Pretrain transfer, diagnostic run (commit 0354fb2, `transfer_diag`, 28
  November 2026).* 100 resets, 0 errors, 0 `ceiling_error`. The stage rates
  match the third run (cabinet_open 1/19, fridge_open 1/20, kettle 7/20, mug
  2/7, croissant 4/20, tools 0/20). The door samples and the videos (seeds
  710007 and 710008) show three distinct door failures, none of them the
  door's radius:

  | Door failure | fridge_open (20) | cabinet_open (19) |
  |---|---|---|
  | Hand never reaches the handle: door at 0, fingers on the door panel | 11 | 5 |
  | Hand swings, door does not follow (grip on nothing, or slipped early; under a quarter of the wanted angle) | 1 | 7 |
  | Door follows, then stalls: slip, or the door hits the arm or base | 7 | 6 |
  | Completed | 1 | 1 |

  - In the first group the stop log lists the fingers touching the door
    panel (`*_door_main`, `fridge_*_door`), not its handle. In seed 710008
    the hand ends at the edge of the right fridge door, far from the handle
    bars, and the base touches the island.
  - Where the door follows, it tracks the wanted angle to within a few
    hundredths of a radian until the stall. So door-angle replay works once
    the handle is held.
  - The arm or base hits the swinging door in 3 runs (`robot0_link0`–`link4`
    or `mobilebase0` against the door).

  Picks:
  - The ceiling check keeps the jam on the cabinet shelf (3/3, shelf
    `level1` 23–24 cm above the pads) and some tools in drawers on the
    replayed pick. The replayed pick still fails them.
  - For tools in the drawer, the scripted grasp stops about 23 cm above its
    target, with the fingers on the counter top (`island_main`,
    `counter_*_main`). The counter's front edge is not above the object, so
    the rays miss it, but the hand comes down against it.
  - Croissants: the 7.6 cm span took 2 more to the scripted grasp; it held
    8/10. 10/20 still measured over 7.6 cm.

  For the Gate R statistic: with p the per-attempt stage rate, the chance
  that at least one of 10 attempts completes the stage is 1 − (1 − p)^10.
  That is 0.99 at p = 0.35 (kettle), 0.89 at 0.2 (croissant), 0.40 at 0.05
  (doors) and 0 at 0 (tools, jam).

  *Every checked door (found 28 November 2026, from the same run).*
  RoboCasa's `is_open` is true only when *every* door joint it checks is at
  0.90 of its range or more. For a fridge it checks the fridge doors, not the
  freezer's. The executor opened one door per stage: the one matched to the
  source's. In 26 of the 39 open stages the fixture here has two doors (left
  and right), so the stage could not complete. In seed 710008 the matched
  door was the freezer's.

  *Amendment: scripted door opening (28 November 2026, before the fifth
  transfer run).* It is used in transfer and Gate R; self-replay is
  unchanged. It applies to the open stages (`fridge_open`, `cabinet_open`).
  `cabinet_closed` keeps the door-angle replay.
  - *Which doors.* All the joints the predicate checks (for a fridge, the
    fridge doors), nearest first. A door already at 0.90 is skipped.
  - *Stance.* The base drives to where the source base stood relative to its
    own handle when it closed on it (x, y, yaw in the handle's frame). This
    is carried to this door's handle at its current angle. When the two doors
    are hinged on opposite sides, the stance is mirrored across the handle's
    normal.
  - *Grasp.* `SimWorld.doors` now reads each door's handle bar: of the door's
    handle geoms, the one standing farthest out, with its long axis and half
    length (MuJoCo's geom bounding box). The hand comes in from 10 cm in
    front of the bar, against the door's outward normal, with the fingers
    closing across the bar. On a mostly vertical bar the pads go to the
    point nearest the hand's current height, 3 cm inside the bar's ends;
    otherwise to the bar's centre. The gripper closes for 15 steps.
  - *Pull.* The closed hand is carried with the door along this door's own
    arc (or slide), in 0.04 rad (0.01 m) steps, toward 0.97 of the range.
  - *A pull stops* at the goal; at `reach`, when the next hand pose would
    come within 0.25 m of the robot base, or farther than 0.85 m from it,
    horizontally; or at `slip`, when the door trails the wanted angle by
    more than 0.25 rad (0.05 m).
  - *Release and repeat.* The hand opens, backs off 10 cm along the door's
    normal, and the cycle (stance, grasp, pull) repeats from the door's new
    angle, up to 3 cycles per door. Each cycle adds 900 steps to the expert
    cap.
  - *Logs.* `door_script: true` and, per door, its joint, radius,
    `fraction_start`, `fraction_end`, and per cycle the stance (`align`,
    `mirror`), `grasp_error`, `stop`, `q_wanted` and `q_end`. A stop logs
    `door_fractions_at_stop`.

  *Pretrain transfer, scripted doors (commit 5abb460, `transfer_door`, 28
  November 2026).* GarnishPancake and ArrangeBreadBasket only, 40 resets,
  0 errors. fridge_open 1/20, cabinet_open 0/19: no better at the stage
  level, but the doors now move.
  - 64 doors in 38 stages, 180 cycles. The hand reached the bar to within
    5 cm in 154 cycles. Pulls ended at `reach` 88 times, at `slip` 82 times
    and at `goal` 9 times.
  - 15 doors ended at 0.90 or more. Many more ended between 0.5 and 0.9 with
    every cycle used, each cycle gaining 0.3–0.5 rad.
  - In 3 stages every door ended at 0.90 or more, yet the stage failed: the
    door opened first was no longer open when the last one was. Doors
    swinging back between cycles of the same door were rare (4 of 116 by
    more than 0.1 rad).
  - Of the 82 slips, 4 were the door running ahead of the pull and 78 were
    the door trailing the hand.
  - Cabinet stances on later cycles were often `goal_blocked`, and the pull
    then ended at `reach` with no gain.

  *Amendment (28 November 2026, before the sixth transfer run).*
  - 5 cycles per door instead of 3.
  - Two passes over the checked doors. The second pass reopens any door that
    is again below 0.90.
  - A door that runs ahead of the pull is no longer a slip: the next wanted
    angle steps on from the door's actual angle. A slip is only the door
    trailing the hand by more than 0.25 rad.
  - Logs: every cycle records `fractions` (all checked doors at its start)
    and `door_ahead_steps`. A slip records `bar_distance` (from the pad
    midpoint to the bar) and `slip_contacts`. The stage records
    `fractions_start` and `fractions_end`.

  *Pretrain transfer, two passes and five pulls (commit cddfe77, `transfer_door2`,
  28 November 2026).* GarnishPancake and ArrangeBreadBasket only, 40 resets,
  0 errors. fridge_open 4/20 (from 1/20), cabinet_open 1/20 (from 0/19).
  - 38 door stages, 114 door visits (64 first pass, 50 second), 478 pulls.
    Pulls ended at `reach` 243 times, at `slip` 193 times and at `goal` 38
    times. 40 visits left their door at 0.90 or more.
  - The 4 completed fridge stages are all single-door fridges (4 of 7). No
    two-door fridge completed (0 of 12), yet in 9 of them every door stood at
    0.90 or more at some point. Two-door cabinets: 0 of 14, 2 with every door
    at 0.90 or more at some point. Single-door cabinets: 0 of 5.
  - *Why opened doors close.* 34 times a door that was open fell by more than
    0.3 of its range during a pull on *another* door; only 5 times during its
    own pulls. In the recording of GarnishPancake seed 710007, the left door
    reaches 0.97, the hand releases it and backs off, then moves straight to
    the right door's handle. A door opened past about 90 degrees has its
    handle face turned away from the other door, so that straight path runs
    through the open door and pushes it shut (0.97 to 0.36). The same happens
    when the hand comes back to an open door from behind it (ArrangeBreadBasket
    seed 710008, a cabinet door from 0.74 to 0.03 during its own second-pass
    pull).
  - *Grasps.* 364 pulls began within 3 cm of the bar, 110 farther. The far
    ones gained nothing on average (the hand blocked behind the other door, or
    against the cabinet). Of the 109 slips after a good grasp, about 60 were
    on a closed door that did not move at all; the hand ended 9–25 cm from
    the bar, so the bar slid out of the fingers on the first steps of the pull.
  - *Reach.* Several cabinet doors (seeds 710009, 710012, 710017, 710018) ended
    every pull at `reach` with no gain: from the stance, the first pull pose is
    already out of the arm's range.

  *Amendment (28 November 2026, before the seventh transfer run).* The hand
  goes around the free edge of an open door instead of through it.
  - `SimWorld.doors` records each hinged door's `width`: how far its geoms reach
    from the hinge axis, horizontally (MuJoCo's geom bounding boxes). Without
    one, the handle radius plus 0.10 m.
  - For a hinged door opened at least 0.35 rad, the route has two points at
    the hand's height, 0.12 m beyond the door's width: one 0.12 m in front of
    the door's face (the handle's side), one 0.12 m behind it.
  - *Leaving a door.* After the last pull on a door, the open hand goes to the
    front point, then the back point (logged `around_edge: "out"`).
  - *Coming to a door.* After the stance, if the hand is behind this open door
    and within its width, it goes to the back point, then the front point,
    before the pre-grasp pose (logged per pull, `around_edge: "in"`).
  - Each pass around an edge adds 300 steps to the expert cap. Slips from a
    closed door and out-of-reach cabinet stances are not addressed yet.

  *Pretrain transfer, around the door's edge (commit 1478a26, `transfer_door3`,
  28 November 2026).* GarnishPancake and ArrangeBreadBasket only, 40 resets,
  0 errors.

  | Stage | transfer_door2 | transfer_door3 |
  |---|---|---|
  | fridge_open | 4/20 | **14/20 (0.70, passes)** |
  | cabinet_open | 1/20 | 4/20 |
  | pancake_on_plate | 4/4 | 14/14 |
  | plate_on_table | 4/4 | 14/14 |
  | strawberry_on_pancake | 0/4 | 1/14 |
  | bread_in_basket | 0/1 | 0/4 |

  - Two-door fridges: 9 of 12 completed (0 of 12 before); single-door
    fridges 5 of 7. The hand went around a door's edge 54 times on leaving
    and once on coming back. An open door fell by more than 0.3 of its range
    during a pull on another door 4 times (34 before).
  - Cabinets: 3 of 19 door stages completed (1 of 5 single-door, 2 of 14
    two-door). Of 272 cabinet pulls, 171 ended at `reach`, 94 at `slip`, 7 at
    `goal`, and the pulls that ended at `reach` lost 0.03 rad on average.
    From the source's stance the arc leaves the arm's range: often at the
    first step (38 of the `reach` stops began at a closed door), the rest at
    every angle up to 0.9 of the range.
  - The stages after the doors now fail on their picks, which the door work
    does not touch: strawberry_on_pancake ended at the step cap in 11 of its
    13 failures, bread_in_basket in 3 of 4. Not yet inspected.

  *Amendment (28 November 2026, before the eighth transfer run).* The base
  stands where the whole pull stays in the arm's reach.
  - Before each pull, the hand's grasp point is carried along the door's arc
    from its current angle to 0.97 of its range, in pull steps.
    `door_arc_reach` is how far that arc gets before the hand would leave the
    pull's reach of a given base pose (by a 0.05 m margin), or the door's
    leaf would come within 0.40 m of the base centre.
  - If the source's stance (as before) covers the whole arc, it is kept.
    Otherwise base poses are tried on a 0.05 m grid 0.35–1.10 m in front of
    the closed handle and up to 0.60 m to either side, facing the fixture or
    turned 0.5 rad either way. The one whose arc gets farthest (then the one
    nearest the source's stance) replaces the source's if it gets at least
    0.10 rad farther.
  - Logged per pull as `stance_plan`: `source_reach`, `needed`, `planned`,
    and for a planned stance `planned_reach` and `stance` (x, y, yaw in the
    closed handle's frame).

  *Pretrain transfer, planned stances (commit c16af51, `transfer_door4`,
  28 November 2026).* GarnishPancake and ArrangeBreadBasket only, 40 resets,
  0 errors.

  | Stage | transfer_door3 | transfer_door4 |
  |---|---|---|
  | fridge_open | 14/20 | 14/20 (0.70, passes) |
  | cabinet_open | 4/20 | 3/20 |
  | pancake_on_plate | 14/14 | 14/14 |
  | plate_on_table | 14/14 | 14/14 |
  | strawberry_on_pancake | 1/14 | 0/14 |
  | bread_in_basket | 0/4 | 0/3 |

  - The planner replaced the source's stance on 278 of 279 cabinet pulls: from
    the source's stance no cabinet pull could take one step inside the 0.05 m margin (source reach
    0). On fridges it replaced it on 122 of 137 pulls. The base drove to the
    stance on 123 cabinet pulls and was already there on 115; on 41 the
    stance was blocked (`goal_blocked`: the planner does not check the
    base's footprint against the kitchen) and the base stayed put. Fridges:
    86 drove, 27 already there, 22 blocked.
  - Cabinet pulls ending at `reach` fell from 171 of 272 to 33 of 279, but 236
    now end at `slip` (8 at `goal`), and the pulls still gain nothing on
    average (−0.02 rad). The arm can now follow the arc; the bar does not stay
    in the hand.
  - *Slips.* 135 of the 236 cabinet slips followed a grasp within 1 cm of its
    target. At the slip, 212 had no finger contact at all and the pads were
    0.08–0.20 m from the bar (median 0.12): the bar had left the fingers. In
    the recording of ArrangeBreadBasket seed 710008, the fingers close around
    the right door's bar, the door follows for about 0.1 rad, then the bar
    slides out between the fingers along the pull. Every cycle on that door
    repeats this (five pulls, 0.0 to 0.08 of its range).
  - strawberry_on_pancake ended at the step cap in 13 of its 14 failures,
    bread_in_basket in 2 of 3. Not yet inspected.

  *Diagnostic (28 November 2026, before the ninth transfer run).* Before
  changing the grasp, each pull logs its grip, as `grip`: right after the
  fingers close, after each of the first 10 pull steps, and at the slip.
  Each sample holds the wanted and actual door angle, the pad midpoint's
  offset from the bar (depth out of the door from the bar's axis, across the
  bar, along the bar), the finger opening, and the bodies each finger
  touches. The run is ArrangeBreadBasket only.

  *Grip traces (commit b5a869e, `transfer_grip1`, 28 November 2026).*
  ArrangeBreadBasket only, 20 resets, 0 errors. The run repeats
  `transfer_door4` step for step (the same 279 cabinet pulls, cabinet_open
  3/20), now with the grip logged.
  - *Missed grasps.* 121 of the 279 pulls closed the fingers on nothing. In
    54 of them the hand stopped 5 cm or more from its grasp target. 41 came
    to a partly open door that the approach pushed away from the fingers. These cabinets are wall cabinets above the counter.
    The scripted door stage never moves the torso, so the hand reaches up to
    the handle from whatever height the base was left at.
  - *Lost grips.* 158 pulls closed on the bar (both fingers touching its
    handle). In the 124 of them that ended at `slip`, the door followed for a
    while (median 0.09 rad), then stopped while the hand went on along the
    arc, and the bar was pulled out of the fingers. The hand tracked its arc
    throughout, so the door met resistance it could not pass. What it met is
    not logged. In the recording of seed 710008, the forearm rises to the
    handle from below, in front of the doors.

  *Amendment (28 November 2026, before the tenth transfer run).* The base
  stands as far below the handle as the source's did.
  - `source_stance` also returns the source base's height above its handle
    when the source closed on it.
  - Before each grasp, the torso moves the base to this handle's height plus
    that offset, the hand held still relative to the base (at most 200 steps,
    stopping after 10 steps without 2 mm of progress). Logged per pull as
    `torso`: `dz` (the height change wanted), `left` and `steps`. On a robot
    whose torso the probe could not move, nothing changes (`steps` 0).
  - Each grip sample also lists the rest of the robot's contacts (not the
    fingers'), to see what stops a held door.

  *Torso (commit ced6f6e, `transfer_torso1`, 28 November 2026).*
  ArrangeBreadBasket only, 20 resets, 0 errors. cabinet_open 3/20,
  bread_in_basket 0/3: no change.
  - The torso moved on 212 of 257 cabinet pulls, but the height change wanted
    was only −0.05 to +0.04 m: the base already stood about as far below the
    handle as the source's did. Height was not what stopped the grasps.
  - 156 pulls closed on the bar, 101 on nothing (43 of those with the hand
    5 cm or more from its target, some with the hand's orientation 0.3 rad
    off).
  - Of the 116 held pulls that ended at `slip`, none had a robot contact
    other than the fingers when the door stopped. The arm does not block the
    door.
  - The door slows as it opens while the hand keeps to its arc: the lag grows
    step by step, the pads move out of the bar's axis by a few millimetres,
    and at about 1 cm the bar leaves the fingers. Released, some doors then
    creep back toward closed with nothing touching the robot (seed 710008's
    right door: 0.178 to 0.173 rad over five steps). RoboCasa's hinges have
    damping only (2 N m s/rad), no spring. A door pushed back toward closed
    points to a contact on the door itself, for instance its hinge-side edge
    against a neighbouring fixture (seed 710008's cabinet stands next to a
    fridge housing). (The next run ruled this out; see below.)
  - Some doors stall at the same angle on every pull (710008 right door
    0.1–0.3 rad over 10 pulls, 710016 right door 0.11–0.14, 710014 right door
    about 0.2), others gain on each pull (710008 left door, opened on the
    second pass).

  *Diagnostic (28 November 2026, before the eleventh transfer run).* Each
  grip sample also records what the door touches, apart from the robot: the
  bodies in contact with it (count and deepest penetration), and the
  generalized forces on its hinge from constraints (contacts and limits)
  and from damping.

  *Door contacts (commit 4d8de10, `transfer_doortouch1`, 28 November 2026).*
  ArrangeBreadBasket only, 20 resets, 0 errors; outcomes as in
  `transfer_torso1` (cabinet_open 3/20, bread_in_basket 0/3).
  - No cabinet door touched anything but its own cabinet body, and that only
    lightly (penetration under 1 mm). Released, it pushes the door back
    toward closed with about 0.02 N m, which is the slow creep seen before.
    The neighbouring-fixture explanation above is wrong.
  - While a door is held, the hinge's constraint torque (the fingers' pull)
    and its passive torque (damping) balance at about ±1 N m (seed 710008's
    right door: +0.99 and −0.97 on the first pull step). The pull moves the
    hand up to 1 cm and 0.05 rad per control step, which on a 0.04 rad
    waypoint is two steps: about 0.4 rad/s of door speed, or 0.8 N m against
    the 2 N m s/rad damping. Then the bar slides out of the fingers and the
    torque drops to zero. Over the 116 held cabinet pulls that ended at
    `slip`, the peak torque before the loss had median 0.74 N m (quartiles
    0.14 and 1.02). The grip holds about 1 N m; the pull asks for that much
    by going too fast. A quarter of the held slips lost the bar at under
    0.14 N m; that is not explained.

  *Amendment (28 November 2026, before the twelfth transfer run).* The hand
  pulls a door slowly: at most 0.006 rad of turn and 4 mm of travel per
  control step while it is closed on the bar (about 0.12 rad/s at 20 Hz, a
  quarter of the damping torque), instead of the approach's 0.05 rad and
  1 cm. A full pull of 1.5 rad takes about 250 steps.

  *Pretrain transfer, slow pull (commit ae678cc, `transfer_slowpull1`,
  28 November 2026).* GarnishPancake and ArrangeBreadBasket only, 40 resets,
  0 errors, 110 minutes.

  | Stage | transfer_door4 | transfer_slowpull1 |
  |---|---|---|
  | fridge_open | 14/20 | 15/20 (0.75, passes) |
  | cabinet_open | 3/20 | 6/20 |
  | pancake_on_plate | 14/14 | 15/15 |
  | plate_on_table | 14/14 | 15/15 |
  | strawberry_on_pancake | 0/14 | 0/15 |
  | bread_in_basket | 0/3 | 0/6 |

  - Cabinet pulls: 213 (279 before); 147 ended at `slip` (236), 46 at
    `reach` (33), 15 at `goal` (8). The mean gain per pull doubled, from
    0.08 to 0.16 rad. Fridge pulls gained 0.32 rad on average (0.28).
  - Over the 80 held cabinet pulls that ended at `slip`, the peak hinge
    torque before the loss fell to a median of 0.22 N m (0.74 before). The
    damping no longer strips the grip. What remains is mixed:
    - *Fingers pried open* (24): as the door turns, the hand drifts up to
      3 cm along the fingers' closing axis and the opening grows by 1 cm or
      more until the bar escapes.
    - *Shallow grasps* (seed 710013, every pull): the pads close 9 mm in
      front of the bar's axis instead of on it, and the bar slides out at
      almost no load.
    - *The hand stops, not the grip* (seeds 710009, 710015, 710018): the door
      follows the hand cleanly (seed 710015: pads within 1.5 mm of the bar,
      0.22 N m, to 0.40 rad and on), then stops at about 0.93–1.25 rad with
      the bar still in the fingers and no load. The hand no longer reaches
      its pull targets, though the stance planner's reach model said it
      would; the lag passes 0.25 rad and the pull is counted as a slip. The
      next pull's planned stance was blocked by the kitchen (`goal_blocked`),
      so the base stayed and the door stopped at the same angle again.
  - strawberry_on_pancake ended at the step cap in 14 of its 15 failures,
    bread_in_basket in 5 of 6. Not yet inspected.

  *Diagnostic (29 November 2026, before the full transfer run).* Each grip
  sample after a pull step also records the hand's position and rotation
  error from that step's target (`track`), to tell a hand that cannot
  follow from a bar that leaves the fingers.

  *Picks inside fixtures (`transfer_slowpull1`, 29 November 2026).* The two
  stages after the doors fail on the pick, for the same reason: the object
  sits inside an enclosure with little headroom.
  - *strawberry_on_pancake* (0/15): the strawberry is on a fridge shelf,
    pads at 1.0–1.4 m. 13 of 15 resets used the scripted top-down grasp, and
    in all 13 the hand stopped 0.17–0.84 m from its target and held nothing.
    In the recording of seed 710007, the hand starts outside the fridge at
    door-handle height and heads straight for the pose 15 cm above the
    strawberry; that line rises through the glass shelf the strawberry sits
    on, and the hand stays under it. The other 2 had a shelf within 0.25 m
    above (`grasp_skipped: blocked`) and replayed the source's pick (held
    1 of 2, then ran out of steps). Without the strawberry, the place step
    tracks the source's object path from its first frame until the step
    cap.
  - *bread_in_basket* (0/6): every pick replayed the source's grasp, because
    the loaf is too wide for a top-down grasp (7.8–8.6 cm, `too_wide`) or the
    cabinet's shelf is 0.20 m above it (`blocked`). The replayed grasp held
    once in 6. In the recording of seed 710008, the hand hangs top-down over
    the loaf on the wall cabinet's floor and does not come down.
  - Both need a grasp that enters the fixture horizontally through its open
    front at the object's height, rather than from above. Not yet written.

  *Diagnostic (29 November 2026, before the full transfer run).* The ceiling
  rays of a scripted grasp look up to 0.60 m (the grasp is still skipped only
  under 0.25 m). A scripted pick logs `headroom`: the body over the object
  and its clearance, or null if nothing is within 0.60 m.

  *Pretrain transfer, all five tasks (commit cdd3ab0, `transfer_full_slow1`,
  28 November 2026).* 100 resets, 0 errors, 2 h 22 min. Failed: only
  GarnishPancake's stages before the strawberry pass.

  | Stage | cc024a7 (last full run) | cdd3ab0 |
  |---|---|---|
  | ArrangeBreadBasket cabinet_open | 1/19 | 6/20 |
  | ArrangeBreadBasket bread_in_basket | – | 0/6 |
  | GarnishPancake fridge_open | 1/20 | **15/20 (0.75)** |
  | GarnishPancake pancake_on_plate, plate_on_table | – | 15/15 (already true) |
  | GarnishPancake strawberry_on_pancake | – | 0/15 |
  | ArrangeTea kettle_on_tray | 7/20 | 7/20 |
  | ArrangeTea mug_on_tray | 2/7 | 2/7 |
  | ArrangeTea cabinet_closed | – | 0/2 |
  | BreadSelection croissant_on_cutting_board | 4/20 | 4/20 |
  | BreadSelection jam_on_cutting_board | – | 0/4 |
  | CuttingToolSelection correct_tool_on_cutting_board | 0/20 | 0/20 |

  - Every failing stage after the doors is a pick and place. By pick:
    - *Strawberry* (fridge shelf): 13 scripted top-down picks, none held
      (hand 0.17–0.84 m short); headroom over the strawberry 0.27–0.35 m.
      2 replayed (shelf under 0.25 m), 1 held.
    - *Kettle, mug* (counter): all replayed (too wide, 11.7–19 cm and over
      7.6 cm). Kettle held 10/20, completed 7; mug held 6/7, completed 2.
    - *Croissant* (counter under wall cabinets, headroom 0.41–0.43 m or
      none): scripted 10 (held 8, completed 4), replayed 10 (too wide, held 1).
    - *Jam* (cabinet shelf): 3 replayed (shelf 0.23–0.24 m above), none held;
      1 scripted (0.30 m), not held.
    - *Tool* (drawer): 5 replayed with the counter 0.002–0.15 m above, 6
      replayed too wide, 9 scripted with the hand 0.03–0.27 m short; 3 held,
      none completed.
    - *Bread* (wall cabinet floor, shelf 0.20 m above, 7.8–8.6 cm wide): all
      replayed, 1 held.

  *Amendment (29 November 2026, before the next transfer run).* A grasp from
  the front for objects under a shelf.
  - When the ceiling rays find something 0.08–0.38 m over the pads, the hand
    comes in horizontally instead: `front_grasp_plan` points the approach from
    the robot base toward the box's centre, level, and closes the fingers
    sideways across the box (at most 7.6 cm), at the box's mid-height but at
    least 1.2 cm above its bottom.
  - The approach starts at an entry pose back along the approach, 0.45 m from
    the robot base (at least 0.12 m in front of the grasp). Before choosing
    it, four rays are cast from the grasp back to the entry (the pads' line,
    both fingers' lines, the hand's top 3.5 cm up), ignoring the object and
    the robot. If one hits (a drawer front, a door bin, another object), the
    front grasp is not used: under 0.25 m the source's pick is replayed as
    before, above it the top-down grasp is kept. The reason is logged as
    `front`.
  - `front_pick`: to the entry, straight in, close, lift 2 cm, straight back
    out to the entry, then the place step as before. Logged with
    `grasp: "front"`, `entry_error`, `grasp_error` and `holding_after`.
  - Objects 0.38 m or more under a shelf (the croissants) keep the top-down
    grasp.

  *Pretrain transfer, front grasp (commit 2c3b9df, `transfer_full_front1`,
  29 November 2026).* 100 resets, 0 errors, 2 h 22 min. Every stage as in
  `transfer_full_slow1`: the front grasp changed no count.
  - *Strawberry*: 7 front grasps, none held; 6 picks had the way in blocked
    and kept the top-down grasp (none held); 2 were too wide from the front.
    The way in was blocked by a fridge door each time (`front: blocked`,
    0.08–0.41 m from the strawberry), and in the front grasps the arm hit an
    open fridge door: elbow and wrist links (2–7) or the fingers, in 9 of
    the 13 grasps that had contacts. The hand stopped 0.07–0.42 m short of
    its entry pose. The robot stands where the source stood relative to the
    strawberry, and from there the line to it crosses a door the robot has
    just opened.
  - *Jam*: 1 front grasp, held, but the place step then pressed the hand
    against the open cabinet door and its handle and stayed on its first
    frame until the step cap (seed 710021). 3 others were refused as too wide
    from the front (0.080–0.096 m): the box's diagonal, for a jar 6.8 cm
    across.
  - *Bread*: still too wide or replayed.

  *Amendment (29 November 2026, before the next transfer run).* A stance for
  the front grasp, and round objects.
  - `pick_stance`: before a front grasp, or when one was refused because
    something blocks the way in, the base looks for a stance with a clear
    corridor to the object. Candidates put the robot base 0.50–0.70 m from
    the object, facing it, every 15 degrees within 120 degrees of its
    current direction. A candidate needs four rays from the object toward
    the robot base to be free up to 0.15 m from it (at the pads' height and
    0.09 m to either side for the hand's breadth, and 0.15 m higher for the
    forearm), and the base box at least 0.05 m from every obstacle footprint
    (the doors where they stand now included). Of those, the one the base
    reaches with the least driving; the base drives there and the grasp is
    planned again. Logged per pick as `pick_stance` (`tried`, `clear`,
    `turn`, `direction`, `distance`, `goal`, `align`, `moved`, or `skipped`).
  - A box whose two horizontal sides differ by less than 15 % is taken as
    round: across any approach it is as wide as its longer side, not its
    diagonal.
  - Still open: a place step that starts inside a fixture can catch the
    hand on its open door (jam, seed 710021).

  *Pretrain transfer, pick stance (commit 5ab1411, `transfer_full_stance1`,
  29 November 2026).* 100 resets, 0 errors, 2 h 24 min. Every stage count as
  in the two runs before (fridge_open 15/20, pancake and plate 15/15 pass;
  cabinet_open 6/20, kettle 7/20, mug 2/7, croissant 4/20, jam 0/4, tool
  0/20, strawberry 0/15, bread 0/6, cabinet_closed 0/2).
  - *Jam*: all 4 picks went to a stance with a clear corridor (2–12 of 85
    candidates clear) and grasped from the front; 2 held (none held before).
    Neither was placed. Seed 710021: after a 2.7 m drive to the board, the
    sideways hand pressed against a cabinet door there and never reached the
    place path's first frame. Seed 710024: 90 of 283 frames, then 463 steps
    on one frame, 1.5 cm off in position but turned: the object path asks
    the hand to follow the source hand's turns, made top-down.
  - *Strawberry*: 8 of 15 picks moved to a clear stance (2–10 of 85
    candidates clear), 7 found none. From the new stance the arm still hit
    the open fridge doors (links 2–6 or the gripper), and the hand stopped
    0.03–0.50 m short of its entry pose. The corridor rays (±9 cm, and 15 cm
    up) do not cover the elbow's sweep between the doors. None held.
  - *Tool* (drawers): unchanged; scripted picks stop 0.06–0.27 m short with
    the fingers on the counter or island over the drawer.

  *Decision (29 November 2026, before Gate R): Gate R runs as a measurement
  before the transfer check passes.* After five full transfer runs, three of
  them with no change in any stage count, 3 of 12 stages pass (fridge_open,
  and pancake_on_plate and plate_on_table, already true at the start). None
  of the 26 class-2 states is stuck on one of those stages, so restricting
  Gate R to the stages that pass would attempt nothing. The class-2 states
  are stuck on strawberry_on_pancake (6; transfer 0/15),
  correct_tool_on_cutting_board (5; 0/20), mug_on_tray (4; 2/7),
  jam_on_cutting_board (3; 0/4), basket_on_dining_counter (3; never
  reached), kettle_on_tray (2; 7/20), and bread_in_basket, croissant and
  cabinet_closed (1 each; 0/6, 4/20, 0/2).
  - Gate R runs now, unchanged: 10 attempts per class-2 state, full-task
    success within 0.5 H, passed at a share of 0.5 (13 of 26 states). The
    transfer check is kept as a report and no longer blocks the launch
    (`R2_SKIP_CHECKS=1`); self-replay had passed.
  - Expected from the transfer rates (1 − (1 − p)^10 for at least one expert
    completion in 10 attempts): the mug, kettle and croissant states
    (7) are likely to get one, jam and basket perhaps; strawberry and tools
    (11) are not. So Gate R is not expected to pass. It is run for what it
    measures that the transfer runs do not: the expert at the real alarm
    states, XR-1 finishing the task after it, the recorded successes, and
    per state where the expert fails.

  *Offline analysis of `transfer_full_stance1` (3 December 2026, before the
  next transfer run).*
  - *Place after held picks.* 30 held picks reached a place phase (all
    object-referenced): 13 completed (kettle 7/8, croissant 4/9, mug 2/6,
    bread 0/1, jam 0/2, tool 0/4) and 17 failed (0 of 32 unheld picks
    completed). Three distinct causes show in the logs and videos:
    - *Stuck on frame 0* (12 of 17: all 4 tools, 4/5 croissant misses, 3/4
      mug misses, jam 710021). `track` re-runs `move_to(targets[0])` on
      every iteration whenever `i == 0` and position error exceeds 2 cm,
      looping 4–12 times until the cap (including mug 710016 at 2.33 cm with
      no obstacle contact). `targets[0]` asks the hand to move the object to
      the demo's pick pose relative to this receptacle and to match the
      demo's object orientation (up to 1.4 rad wrist twist; in the recording
      of CuttingToolSelection seed 710008 the arm swings far left and twists
      sideways into the counter instead of moving 15 cm to the board). In 6
      of the 17 misses `place.align` was `goal_blocked` because the demo's
      base pose in the receptacle's frame fell inside a fixture here; in
      tool 710019 `place.align` pinned the base on the open drawer for 290
      steps.
    - *Stalled mid-path* (4 of 17: mug 710007 at 23/96, kettle 710009 at
      16/121, croissant 710022 for 324 steps at 2.15 cm with no contact, jam
      710024 for 463 steps at 90/283 because the front-grasped wrist cannot
      copy a top-down source's rotations).
    - *Dropped outside the receptacle* (1 of 17: bread 710007). In the
      recording, `object_path` tracked all 137 frames cleanly and dropped
      the loaf 10 cm beside the small square basket because the demo's
      basket had a different size/offset. In ArrangeTea seed 710008 the
      kettle also grazed the tray edge and fell onto the counter after
      `kettle_on_tray` latched.
  - *Cabinet grip `track` logs* (71 initially held cabinet slips out of 147
    slips total): 34 were hand tracking stalls (`track` pos ≥ 3 cm or rot ≥
    0.15 rad, 23 of them still touching the bar at the slip), and 37 were
    bar escapes with the hand tracking closely (29 started shallow with
    `|depth| > 6 mm`, 13 had fingers pried open by > 8 mm). Not addressed
    in this amendment.

  *Amendment (3 December 2026, before the next transfer run).* Scripted
  object-receptacle place (`scripted_grasp=True`, transfer and Gate R;
  self-replay and fixture-referenced places are unchanged).
  - When a `PLACE` step targets an object receptacle (`reference[0] ==
    "object"`), the gripper holds something, and `object_box` returns boxes
    for both the held object and the receptacle, `try_scripted_place` runs
    before the demo's base alignment and replaces `object_path`:
    - *Target spot (`occupying_objects`, `scripted_place_spot`).* An empty
      receptacle takes its centre. Objects resting on or inside the
      receptacle (overlapping horizontally, bottom within `[recep_bottom -
      3 mm, recep_top + 6 cm]`, excluding supporting containers below such
      as the plate under the pancake and objects on upper shelves above) are
      avoided: candidates on a 2 cm grid inside the receptacle and within
      0.62 of its `horizontal_radius` (predicate threshold 0.70) maximise
      clearance up to 4 cm, then proximity to the centre.
    - *Clear the pick zone.* If upward ceiling rays from the hand or object
      top hit within 0.15 m (0.18 m over the object), the hand pulls
      horizontally toward the base in 5 cm steps (up to 0.20 m) until clear
      of the shelf or counter lip. If the object's bottom is below
      `recep_top + 0.12 m` (e.g. a tool in a drawer), the hand lifts
      straight up first (capped 0.12 m below any ceiling). If the base needs
      to drive and the object starts more than 0.10 m above `recep_top +
      0.12 m` (e.g. a jar from an upper cabinet), the hand lowers to
      `recep_top + 0.12 m` (stopping 4 cm above any downward ray hit) so it
      travels below open wall-cabinet doors.
    - *Place stance (`place_stance`).* Driving is skipped when the target
      spot is already comfortably in front of the base (`x ≥ 0.28 m`,
      `r ≤ 0.72 m`, `|y| ≤ 0.32 m`, angle ≤ 0.75 rad). Otherwise an extended
      hand (> 0.55 m) tucks in to 0.45 m, and the base drives to
      `navigation_goal(("object", receptacle))` (facing the fixture, slid to
      the receptacle), falling back to a free-stance ring (`r ∈ {0.55, 0.65,
      0.75}` m every 15°, base clearance ≥ `HARD_GAP`, preferring a clear
      ray at carry height) if blocked or still out of reach.
    - *Carry, lower, release, retreat (`scripted_place_poses`).* Keeping the
      hand's current orientation (no demo wrist twist), the hand translates
      live poses to put the object's bottom at `recep_top + 0.12 m` (capped
      0.12 m under any ceiling over the receptacle, at least `+0.04 m`),
      lowers to `recep_top + 0.02 m`, opens for 10 steps, and retreats
      0.10 m along `-approach` (straight up for top-down grasps, straight
      back for front grasps). Adds `PLACE_STEPS = 200` to the expert cap
      (Gate R's frozen `0.5 H` budget is unchanged).
  - Logged as `place: "scripted"` with `occupying`, `place_xy`,
    `place_offset`, `retract`, `lift`, `place_stance`, `headroom`,
    `above_error`, `place_error`, `place_contacts` and
    `holding_before_release`. If either box is absent, `object_path` runs as
    before.

  *Pretrain transfer, scripted place (`transfer_place1_pnp` and
  `transfer_place1_abb`, commit d64ebad3, 3 December 2026).* 80 resets
  across the four tasks with held picks (ArrangeTea, BreadSelection,
  CuttingToolSelection on GPU 0; ArrangeBreadBasket on GPU 1; GarnishPancake
  omitted as it had 0/15 held strawberry picks in `full_stance1`), 0 errors.
  30 `place: "scripted"` attempts ran; 21/30 completed (up from 13/30 in
  `full_stance1`), including the first transfer completions ever for
  `jam_on_cutting_board` (3 ending in full `task_success`) and
  `correct_tool_on_cutting_board`:

  | Stage | `full_stance1` | `place1` (all) | `place1` (after held pick) |
  |---|---|---|---|
  | BreadSelection croissant_on_cutting_board | 4/20 | **8/20 (0.40)** | 8/9 (0.89) |
  | BreadSelection jam_on_cutting_board | 0/4 | **4/8 (0.50)** | 4/5 (0.80) |
  | CuttingToolSelection correct_tool_on_cutting_board | 0/20 | **2/20 (0.10)** | 2/4 (0.50) |
  | ArrangeTea kettle_on_tray | 7/20 | 6/20 (0.30) | 6/8 (0.75) |
  | ArrangeTea mug_on_tray | 2/7 | 1/6 (0.17) | 1/3 (0.33) |
  | ArrangeBreadBasket bread_in_basket | 0/6 | 0/6 (0.00) | 0/1 (0.00) |

  Logs and videos show four specific mechanical causes for all 9 misses and
  for the drop in held mug picks (6 → 3):
  - *Wrist margin under wall cabinets (`kettle` 710016/710022, all 4
    cabinet-bumping kettle completions, and `mug` picks 710007/710008/710013).*
    `PLACE_CEIL_MARGIN` (0.12 m) assumed the wrist sat 12 cm above `eef`,
    whereas for a downward gripper `right_gripper` and `link7` extend ~0.25 m
    above the pads (`GRASP_CEILING`). Lifting kettles to `recep_top + 0.12 m`
    under a 1.38 m wall cabinet pushed `right_gripper`/`link7` into the
    cabinet underside (`ab_err` 0.12–0.34 m; dropped the kettle in 710016
    and 710022). In 710007, 710008 and 710013 `kettle_on_tray` succeeded
    while the gripper pressed up against the cabinet, and `run_transfer`'s
    subsequent `release()` (`RELEASE_LIFT = 0.10 m`) jammed the arm further
    into the cabinet so `mug_on_tray` never reached frame 0 of its pick.
  - *Descending through an overhanging shelf (`bread_in_basket` 710007).*
    The bread starts on an open shelf (`level0`, z = 1.38 m) directly above
    the basket (`recep_top` = 1.09 m). Moving straight toward `above_z =
    1.25 m` drove `robot0_link7` into `level0` and dropped the loaf.
  - *Long tool tip under counter lip (`tool` 710008).* In the recording,
    the knife blade extends inward under the marble counter while its centre
    is clear; the 2-point ceiling check missed it (`retract: None`), so the
    vertical lift (`+0.24 m`) scraped the blade on the counter lip and
    dropped the knife before an otherwise accurate (6.8 mm) place.
  - *`occupying_objects` floor margin and over-tucking.* In `mug` 710019
    and `tool` 710022, an object sitting on the receptacle had its box bottom
    slightly below `recep_bottom - 3 mm` and was missed (`occupying: []`),
    dropping mug 710019 directly onto the kettle (`right_gripper>obj2_main`)
    and letting tool 710022's ceiling ray hit `food_main` at 3.6 cm. In
    `croissant` 710011, `place_stance` tucked the hand 27.9 cm back before
    a 28 cm drive and dropped the croissant (`pl_err` 4.5 mm).

  *Amendment (3 December 2026, before the next transfer run).* Five fixes to
  scripted place and `release()` from `place1`:
  - *Orientation-aware ceiling margin and lower carry height.* `PLACE_ABOVE`
    drops from 0.12 to 0.07 m (`PLACE_MIN_ABOVE` 0.03 m). Overhead clearance
    uses `PLACE_CEIL_MARGIN_DOWN = 0.25 m` for a downward gripper (matching
    `GRASP_CEILING`) interpolated to `PLACE_CEIL_MARGIN = 0.14 m` for a
    horizontal front grasp, probed on a 5-point ring (`±0.08 m`) starting
    0.15 m above `recep_top` (so objects sitting on the receptacle are not
    mistaken for ceilings). `ExpertRun.release()` clamps its upward lift
    against the same ceiling check before backing off.
  - *C-shaped shelf descent (`shelf_clear`).* When the held object starts
    above a ceiling overhanging the receptacle (`obj_bottom > ceiling_z -
    0.05 m`), the hand pulls horizontally `toward_base` in 5 cm steps (up to
    0.25 m) until downward rays from the object and hand clear the shelf,
    lowers vertically to `above_z`, then moves horizontally over the
    receptacle.
  - *Four-corner retract check.* Step 1's overhead check casts rays from all
    four top corners of the held object plus its top centre and `eef` (up to
    0.25 m pull-out), catching knife blades and long tools under counter
    lips before lifting.
  - *`occupying_objects` tolerance.* Allows `obot >= rbot - 0.025 m` while
    still excluding larger supporting containers underneath (`obot < rbot -
    0.002 m` and `orad >= 0.85 * rr`, e.g. plate under pancake).
  - *Tuck limit.* `place_stance` only tucks when `reach > 0.65 m` (down to
    0.55 m, capped at 0.12 m).

  *Pretrain transfer, scripted place refinements (`transfer_place2_pnp` 60/60
  and `transfer_place2_abb` 17/20 synced at inspection, commit cf2aa727,
  3 December 2026).* 0 errors. Stage totals in the three pick-and-place tasks
  were numerically unchanged from `place1` (`kettle_on_tray` 6/20, `mug_on_tray`
  1/6, `croissant_on_cutting_board` 8/20, `jam_on_cutting_board` 4/8,
  `correct_tool_on_cutting_board` 2/20, `cabinet_closed` 0/1; `bread_in_basket`
  0/6 on the synced ArrangeBreadBasket resets), **so `place2` did not move the
  headline counts**, though logs and recordings show each of the five changes
  worked mechanically and narrowed the remaining place misses to two small
  geometry bugs while confirming that `too_wide` picks are now the dominant
  bottleneck:
  - *What improved.* `kettle` 710022 and `mug` 710007 flipped FAIL → PASS: in
    the `ArrangeTea` 710007 video, the kettle lands cleanly on the tray with no
    cabinet jam, `release()` backs off cleanly, the mug is picked, `shelf_clear`
    pulls 5 cm out from under the cabinet shelf, descends cleanly, and sets the
    mug upright beside the kettle (`ab_err` 5.5 mm, `pl_err` 8.0 mm). `tool`
    710008's four-corner retract pulled 5 cm out from under the counter lip
    (`clearance` 6.9 mm) and carried the knife without dropping (`hbr` true,
    `pl_err` 5.8 mm). `occupying_objects` caught `obj2` on every mug attempt
    and `food` on every tool attempt. `bread_in_basket` 710007 executed
    `shelf_clear` (`pulled` 0.25 m) and reached `place` holding the loaf
    (`ab_err` 0.7 mm, `pl_err` 8.2 mm, `hbr` true), though the predicate still
    remained false after release.
  - *Two remaining place edge cases exposed by recordings.*
    1. *Shallow hollow tray + capped vertical retreat (`kettle` 710008 flipped
       PASS → FAIL; `kettle` 710016 hit `link6` on the cabinet).* In 710008,
       the kettle reached the tray cleanly (`ab_err` 1.2 mm, `pl_err` 8.4 mm),
       but `place_bottom = recep_top + 0.02` left the kettle bottom ~5.5 cm
       above the hollow blue tray's floor, and the wall cabinet capped vertical
       retreat to `place_z`, leaving the kettle hooked by its arched handle on
       the open fingers until `program_end`.
    2. *Over-pushed narrow tool offset (`tool` 710008).* Using `obj_r =
       0.5 * (hx + hy)` inflated a 24 cm × 1.5 cm knife to a 7 cm radius circle
       with `PLACE_IN_RECEP_SHARE = 0.62`, pushing the knife to the extreme
       board corner (`place_offset = [-0.101, -0.055]`), where its handle
       overhung the edge ~1 cm past `0.70 * horizontal_radius` despite lying
       flat on the board.
  - *Dominant bottleneck now: `too_wide` picks.* Scripted place already
    completes 21/29 held picks in the three pick-and-place tasks (croissant
    8/9, jam 4/5, kettle 6/8), while bounding-box `too_wide` blocks 10/20
    croissants, 20/20 kettles, 7/7 mugs, 6/20 tools (Y-peelers and diagonal
    knives), and 4/6 bread loaves, forcing fallback to demo replay that fails
    on new object instances and orientations.

  *Amendment (4 December 2026, before the `wide1` transfer run).* Geometry-based
  top-down grasping for wide objects plus the two place refinements from
  `place2`:
  - *Collision-geometry surface sampler (`SimWorld.object_points`).* Iterates
    all collision geoms (`contype` or `conaffinity`) beneath `obj_body_id[name]`,
    uniformly samples mesh vertices and triangle interiors (`_sample_mesh_points`,
    barycentric grid at 12 mm spacing so large flat faces and vertical walls are
    fully covered) plus primitive box/cylinder/capsule/sphere/ellipsoid surfaces,
    transforms into world coordinates, and voxel-deduplicates at 4 mm.
  - *Collision-checked feature grasp (`geom_grasp_plan`).* Triggered in
    `ExpertRun.plan_grasp` when `grasp_plan` returns `too_wide` and
    `world.object_points(name)` is available. Scans 12 closing angles (15°
    step), tangential strips centred on the object's horizontal centre of mass
    (`±14 mm` strip, 15 mm step), and up to 4 pad heights from top down. Splits
    each strip along the closing axis at gaps > 18 mm into contiguous 1-D
    clusters (`2–72 mm` wide), isolating kettle top arch handles, hollow mug
    rim walls, crescent croissant arches, Y-peeler handles, diagonal knives,
    and tapered upper halves of domed bread loaves. Rejects candidates unless:
    (a) solid points span both halves of the finger pad (`cn.min <= n0 - 4 mm`,
    `cn.max >= n0 + 4 mm`) with cross-section taper `|w_pos - w_neg| <= 14 mm`
    (blocking unstable tangent-chord pinches on wide solid cylinders),
    (b) zero points above `z_pad - 12 mm` enter either open-finger descent box
    (`|g - g_mid| in [38, 56] mm`, `|n - n0| <= 18 mm`)—which rejects false
    interior grasps on closed solid bodies while letting one open finger enter
    an open hollow mug cavity, and (c) zero points enter the palm box above
    `z_pad + 42 mm`. Scores valid grasps by `dist_com + 0.25 * |z_pad -
    target_z| + 0.10 * width` (tie-broken by minimal wrist rotation from
    `hand_R`), and flows through the existing `ceiling` headroom check so
    low-shelf cabinet mugs and under-lip tools still fall back safely to replay.
    Logged with `grasp_source: "geom"`, `bbox_width`, and `dist_com`.
  - *Headroom-clamped top-down pick (`ExpertRun.scripted_pick`).* When a
    top-down pick has a logged overhead `headroom` clearance, clamps both the
    pre-grasp `above` height and post-grasp `GRASP_LIFT` to
    `max(0.04, clearance - PLACE_CEIL_MARGIN_DOWN)` so picks under 1.38 m wall
    cabinets do not brush the cabinet underside.
  - *Two scripted-place refinements.* (1) `scripted_place_spot` tightens
    `PLACE_IN_RECEP_SHARE` from 0.62 to 0.52, `PLACE_CLEAR_TARGET` from 0.04 to
    0.025 m, and uses the narrow half-width `min(hx, hy)` instead of
    `0.5 * (hx + hy)` so long narrow tools sit cleanly beside food inside the
    board. (2) For shallow receptacles (`recep_top - recep_bottom <=
    PLACE_SHALLOW_DEPTH = 0.06 m`), `try_scripted_place` probes `target_xy`
    with a downward ray to find the true inner surface (`recep_surface`,
    lowering kettles onto hollow tray floors while leaving solid cutting boards
    at `recep_top`), and `scripted_place_poses` backs off horizontally along
    `toward_base` (`0.10 m`) whenever an overhead ceiling caps vertical retreat
    below 4 cm.

  *Pretrain transfer, geometry-based wide grasps (`transfer_wide1_pnp` 60/60
  and `transfer_wide1_abb` 20/20, commit e6a1cb88, 4 December 2026).* 0 errors.
  `BreadSelection:croissant_on_cutting_board` **passed the 0.70 threshold
  (15/20 = 0.75)**, kettle holds jumped from 8/20 to **18/20 (90%)**, and
  kettle/mug/jam completions all climbed:

  | Stage | `place2` | `wide1` | `wide1` held picks |
  |---|---|---|---|
  | BreadSelection croissant_on_cutting_board | 8/20 (0.40) | **15/20 (0.75) PASS** | 16/20 (geom 8/10, 8/8 placed) |
  | BreadSelection jam_on_cutting_board | 4/8 (0.50) | **7/15 (0.47)** | 9/15 (all `front`) |
  | ArrangeTea kettle_on_tray | 6/20 (0.30) | **10/20 (0.50)** | **18/20** (all `geom`) |
  | ArrangeTea mug_on_tray | 1/6 (0.17) | **3/10 (0.30)** | 6/10 (all `replay`) |
  | ArrangeTea cabinet_closed | 0/1 | 0/3 (0.00) | — |
  | CuttingToolSelection correct_tool_on_cutting_board | 2/20 (0.10) | 1/20 (0.05) | 5/20 |
  | ArrangeBreadBasket cabinet_open | 6/20 (0.30) | 6/20 (0.30) | — |
  | ArrangeBreadBasket bread_in_basket | 0/6 (0.00) | 0/6 (0.00) | 0/6 |

  Logs and recordings (`ArrangeTea` 710007/710008, `BreadSelection` 710007,
  `CuttingToolSelection` 710008) exposed four specific, directly fixable root
  causes across the remaining pick-and-place failures:
  - *Straight-down wrist hits wall cabinets on tall kettles (all 10/10 kettle
    failures).* `geom_grasp_plan` held 18/20 kettles (`height` 0.145–0.230 m)
    by their top arch handles, but holding straight down put `robot0_link6` /
    `link7` / `right_gripper` ~27 cm straight above `eef` (`z ≈ 1.41 m`),
    wedging into the 1.38 m wall cabinet on both unheld picks (710012, 710015;
    `clearance` 0.27 m) and all 8 held-kettle place failures (710010, 710011,
    710016, 710019, 710021, 710022, 710024, 710025; visible directly in
    `ArrangeTea` 710007). Also `recep_surface` fired 0/20 times because trays
    are 6.5–8.5 cm tall, exceeding `PLACE_SHALLOW_DEPTH = 0.06 m`.
  - *Upside-down wrist flip in `front_grasp_plan` (`jam_on_cutting_board`).*
    Selecting between `sgn in (+1, -1)` solely by geodesic distance from
    `hand_R` flipped the gripper 180° upside down (`R[2, 0] = -1` instead of
    the natural Panda upright posture `R[2, 0] = +1` seen in all recorded
    horizontal demo grasps) whenever the prior croissant pick ended with a
    rotated yaw, hitting joint limits with zero external contacts (`710017`
    `e_err = 0.228 m`, `710019` `e_err = 0.169 m`) and stalling 0.23–0.28 m
    above the board during place.
  - *28%-open drawer hides cutting tools under the counter overhang (18/19
    `CuttingToolSelection` failures).* Trying to drop open fingers into a
    partially open drawer either hit the marble counter/island overhang
    (710007, 710010, 710011, 710013, 710017, 710019, 710020, 710026) or was
    blocked by `ceiling` (7/20). Meanwhile `CuttingToolSelection._check_success`
    does not restrict the drawer joint, and the drawer is a straight-line
    `slide` joint with a horizontal handle bar already exposed in front of the
    counter.
  - *Long tool overhang along the board's long axis (`CuttingToolSelection`
    710008).* With `obj_r = min(hx, hy)` and no full-footprint boundary check,
    `scripted_place_spot` shifted the 24 cm knife 8 cm along the board's front-
    to-back axis (`off = [-0.081, 0.0]`), leaving the handle hanging ~4 cm off
    the front edge instead of placing it beside the broccoli (`[0.0, ±0.07]`)
    with zero overhang.

  *Amendment (4 December 2026, before the `wide2` transfer run).* Four fixes
  targeting `kettle_on_tray`, `jam_on_cutting_board`, and
  `correct_tool_on_cutting_board`:
  - *Base-tilted approach for tall objects (`geom_grasp_plan`) + tray surface
    depth + Step-2 lift cap.* When `base` is given and `top - bottom >=
    GEOM_GRASP_TILT_MIN_HEIGHT = 0.12 m` (kettles, leaving croissants/tools/
    bread vertical), `geom_grasp_plan` tests pitching the approach back toward
    `base` by `GEOM_GRASP_TILTS = (50, 40, 30, 20, 0)` deg and keeps the
    largest angle whose tilted open-finger and palm boxes have zero collision
    with `points` (dropping `link6` ~9 cm and shifting it ~18 cm forward out
    from under wall cabinets). Pre-grasp `above` stands along `-approach_dir`;
    `plan_grasp` shifts ceiling rays horizontally to the tilted wrist and uses
    the orientation-aware ceiling margin; `scripted_pick` caps tall-object lift
    at 0.08 m; `PLACE_SHALLOW_DEPTH` increases from 0.06 to 0.10 m so 6.5–8.5 cm
    trays probe their inner floor; and `try_scripted_place` Step 2 also caps
    upward lift against the receptacle's overhead ceiling when already in reach.
  - *Upright wrist selection in `front_grasp_plan` (and tilted `geom_grasp_plan`).*
    Between the two `±1` closing-axis signs, prefers the one with larger
    `R[2, 0]` (`+x_eef` pointing world-up, matching Panda's natural horizontal
    kinematics) when they differ by > 0.2, preventing upside-down joint-limit
    flips.
  - *Slide-drawer opener before tool picks (`ExpertRun.ensure_drawer_open_for_pick`).*
    On a scripted `PICK`, if `world.doors("drawer")` has a `slide` drawer under
    `DRAWER_PICK_TRIGGER = 0.70` within 0.65 m horizontally and 0.25 m
    vertically of the target object, stands `DRAWER_PICK_STANDOFF = 0.44 m` in
    front of the opened handle pose, pulls the drawer to `DRAWER_PICK_GOAL =
    0.88` (up to 2 cycles), backs off and lifts 15 cm, shifts laterally if the
    exposed tool sits > 20 cm off-centre, and skips demo `align_base` (which
    would drive into the open drawer) before running `plan_grasp`.
  - *Full-footprint overhang penalty in `scripted_place_spot`.* Projects the
    held object's horizontal box onto the receptacle's `(u, v)` axes
    (`ext_u, ext_v`) and penalizes `overhang = max(0, |du| + ext_u - hx) +
    max(0, |dv| + ext_v - hy)` by `1.5 * overhang`, placing long knives flat
    inside the cutting board beside food with zero overhang.

  *Pretrain transfer, tilted grasps and drawer opener (`transfer_wide2_b` 60/60,
  `transfer_wide2_a` 40/40 resumed at 69d9a578 after 21, commit 1a829726,
  4–5 December 2026).* 0 errors. The pick-and-place tasks completed 39 stages,
  against 36 in `wide1`, with no stage lower except the tool (1 → 0).
  GarnishPancake (first run since `full_stance1`) repeated `full_stance1` seed by
  seed, and ArrangeBreadBasket repeated `wide1` seed by seed:

  | Stage | `wide1` | `wide2` |
  |---|---|---|
  | BreadSelection croissant_on_cutting_board | 15/20 PASS | 15/20 (0.75) PASS |
  | BreadSelection jam_on_cutting_board | 7/15 | 8/15 (0.53) |
  | ArrangeTea kettle_on_tray | 10/20 | 10/20 (0.50) |
  | ArrangeTea mug_on_tray | 3/10 | 5/10 (0.50) |
  | ArrangeTea cabinet_closed | 0/3 | 1/5 (0.20) |
  | CuttingToolSelection correct_tool_on_cutting_board | 1/20 | 0/20 |
  | GarnishPancake fridge_open (`full_stance1`) | 15/20 PASS | 15/20 PASS |
  | GarnishPancake strawberry_on_pancake (`full_stance1`) | 0/15 | 0/15 |
  | ArrangeBreadBasket cabinet_open | 6/20 | 6/20 (0.30) |
  | ArrangeBreadBasket bread_in_basket | 0/6 | 0/6 (0.00) |

  With `pancake_on_plate` and `plate_on_table` already true at every start, 4
  of 12 stages pass. The records show:
  - *Kettle: the tilt fixed the carry but costs picks and releases.* 13 of the
    15 held kettles reached the place pose within 1 cm (3 of 18 in `wide1`,
    where `link6` met the wall cabinet). But 5 picks held nothing (2 in `wide1`:
    710010, 710013, 710018, 710021, 710026), all at the 50° tilt with the hand
    stopping 2.7–8.1 cm from the grasp pose; 710011 dropped the kettle during
    the carry; and 4 kettles placed within 1 cm and held until the release
    still ended off the tray (710012, 710015, 710020, 710024). These seeds have
    no recording; the arched handle hooking on the open fingers during the
    horizontal retreat (as in `place2` 710008) is the likely cause.
  - *Drawer opener: the handle slips.* `ensure_drawer_open_for_pick` reached
    `DRAWER_PICK_GOAL` in 5 of 20 resets; in 12 the grip slipped off the handle
    on both cycles with the joint unmoved, and in 3 the stance was
    `goal_blocked`. None of the 5 picks from a fully open drawer held the tool
    (grasp error 3 and 1 mm in 710007/710008, which have recordings; 17 and
    27 cm in 710016/710026; replay in 710014).
  - *Strawberry: reach, not grasp.* The 15 strawberry picks (10 front, 4
    top-down with `pick_stance` `none_clear`, 1 replay) ended with the hand
    0.05–0.69 m from the grasp pose, as in `full_stance1`; no change since
    5ab1411a addresses it. 2 of the 6 class-2 strawberry states are in the
    fridge.

  Gate R runs on this commit (decision above).

  *Gate R progress (`r2/gate_r`, launched at 69d9a578 with the expert of
  1a829726, 5 December 2026).* Shard 1's XR-1 server (GPU 3) found no CUDA
  device in the allocation and exited before any attempt
  (`worker_failure.json`). Shard 0 (ArrangeBreadBasket and BreadSelection, 8
  states) finished all 80 attempts with 0 errors in about 80 minutes: 6 of its 8
  states had a full-task success (basket 38b8d0fe 10/10, c5fc9cb6 4/10,
  67e455a2 8/10; jam 9acd07a3 7/10, 40aeec7d 10/10; bread c758a46e 1/10). The two
  states with none: jam 9a4d7a92, where 8 of 10 picks ended with the hand
  0.92 m from the jam and the expert used the whole 975-step budget; and
  croissant caaac8b7, where the expert placed the croissant in 5 of 10 attempts
  but XR-1 did not finish the task in any. In 6 attempts at basket 38b8d0fe,
  XR-1 finished the task after the expert stopped without completing its
  stage (5 at the cap, 1 at the program's end). Shard 1 (ArrangeTea,
  CuttingToolSelection and GarnishPancake, 18 states) is rerun alone with
  `R2_NUM_SHARDS=2 R2_SHARDS=1`, which keeps the two-shard task split and
  shard 0's registered plan. Gate R needs 7 of these 18.
- *Ranking and navigation.* Sources are ranked by d = the distance between
  the first executed step's reference positions in the base frame, plus
  0.1 m per radian of heading difference. If even the best d exceeds 0.25 m,
  the robot first drives to the fixture that holds that reference. The goal is
  that fixture's `compute_robot_base_placement_pose` without a reference
  object, slid along the fixture's front until the robot faces the object's
  current position. With a reference object, the helper uses the object's
  initial placement instead. The navigation controller:
  - is a holonomic proportional controller, limited to 0.02 m and 0.05 rad
    per step;
  - drives on to 5 cm and 0.05 rad, or stops at 300 steps;
  - reports the NavigateKitchen test (0.20 m, cos ≥ 0.98).
- *Tracking.* The arm approaches a step's first pose at most 1 cm and
  0.05 rad per step, then plays the source frames, holding each frame until
  the end effector is within 2 cm of it. Frames where the demonstrator
  switched to base mode inside a step are replayed on the base: the demo's
  base pose, moved through the step's reference frame, within 2 cm and
  0.05 rad. The torso follows the demo's base height relative to the
  reference (beyond 1 cm), in whichever mode the probe found it moves, and
  is left alone if the probe found none. The expert cap counts the executed
  source frames (scripted release and set-aside count as 60 each) and adds
  50%. Navigation is capped separately, per phase.
- *Wrong tool on the board (gap 1).* The wrong tool is picked with the pick
  step of a demo whose correct tool it was. It is then lifted 15 cm, moved
  30 cm sideways away from the board, lowered 10 cm and released. This
  happens before the correct tool's pick, or after its place if it is
  already held.
- *Mug on the tray's edge (gap 3).* There is no special code: the pick is
  object-relative, so it starts wherever the mug is. Gate R records each
  object's pose in the base frame, so results can be split by where the mug
  started.
- *Gate R statistic.* Gate R is the share of class-2 states with at least one
  attempt ending in full-task success, threshold 0.5. "Gate R uses this one"
  above means the full outcome decides, not the expert one. The expert rate
  and full rate per attempt are reported but not gated.
- *Pretrain-transfer seeds.* 710007–710026; Phase B must not use them. A
  transfer run tries stages in the ladder's order and stops at the first that
  fails. Reset *i* uses the *i*-th ranked source.
- *Recording (27 November 2026).* Gate R records every attempt as XR-1 saw it,
  unless `--no-record` is passed. Frame *t* is the observation before action
  *t*, and each attempt keeps:
  - the three camera videos (mp4, 20 fps);
  - the named states and the executed 12-d actions, with gripper and control
    mode stored as −1/1 (the demos' raw robosuite convention, whatever the
    executor or XR-1 emitted);
  - a phase per frame (expert or policy).
  `export-lerobot` turns the recorded attempts (successes by default) into one
  LeRobot folder per task. The folder uses the demos' modality layout and adds
  an `annotation.r2.phase` column, so the Step 0 sample builder and trainer
  read it unchanged (`--lerobot-dir TASK=PATH`). Which frames train which
  model is decided in Phase C. Recording Gate R attempts does not make them
  training data. They are Phase A states, and whether they may be used is a
  Phase C decision.

The same commit fixes `stage_segments.jsonl`. Each segment's own `stage` key
(upstream's pick/place label) overwrote the predicate name in the row, so
rows written before 27 November carry the upstream label. The label is now
`upstream_stage`. R2 reads the index directly, not that file.

**What changes downstream.**

- Phase B keeps its parent collection (fresh seeds until 30 alarmed failed
  parents per task). Training data at those states comes from R2. Own-branch
  successes stay as a tagged secondary source.
- Phase C trains M1 on generated recoveries plus own-branch successes, and M3
  adds the failed own resamples from the same states as "bad". Recorded
  observations are rendered as the policy receives them; the actions are the
  executed ones.
- Gate B compares against resampling at the alarm, the deployable baseline
  measured here: share within remaining time 0.075 at `a`.

## Phase B: harvest

- **Parents:** fresh seeds (new base seed), natural XR-1 rollouts with
  features, until 30 failed parents per task have an alarm (expected about
  40–120 parents per task, depending on the task's success rate; about 10–15
  worker-hours).
- **Branches:** the Gate A anchors, K = 8 resamples under the task instruction.
  Re-prompt branches (stage instruction) are a tagged secondary source and
  are relabelled with the task instruction only in the ablation model.
- **Recorded per branch, success or failure:** the observations exactly as
  the policy received them, the executed actions, instruction, anchor, parent,
  seed and outcome.
- **Expected yield:** at 15–20% branch success, 3,600 branches give about
  540–720 recovery demonstrations (about 110–145 per task) and about 2,900
  failed continuations from the same states. Cost about 60–75 worker-hours
  (about 15–19 h on 4 workers; ladder v2 averaged 77 s per branch).
- **Replay data:** the policy's own successful natural parents from Phase B,
  to keep normal behaviour (self-distillation, no human demos).

Dataset health checks before training (all required): sample count per task
and per anchor, task coverage and balance, zero collection errors, no
duplicate branch IDs, every artifact present and readable, restore residuals,
and no parent shared between the harvest and the held-out sets.

## Phase C: training (two models, one recovery prompt)

Recovery mode is a fixed suffix appended to the task instruction (exact text
frozen in the code). Without the suffix the model should behave like base
XR-1.

| Model | Training data | Use |
|---|---|---|
| **M1: filtered BC** | successful branches with the suffix + successful naturals without it (mix frozen in the config) | suffix after the alarm |
| **M3: advantage-conditioned** | successful branches with a "good" indicator, failed branches from the same states with a "bad" indicator, naturals without either | "good" indicator after the alarm |
| M1-rp (ablation, if compute allows) | M1 + relabelled re-prompt successes | as M1 |

Every model starts from the same XR-1 checkpoint and uses one frozen training
budget.

## Phase D: held-out states (Gate B)

- **States:** 20 alarmed failed parents per task from new seeds (never used
  for training), branched at `a`. Harm states: false-alarm successes of the
  same cohort at their alarm, or at the matched time if there are too few.
- **Arms per state, K = 4 each, paired by state:** base XR-1 (task
  instruction), M1 (recovery prompt), M3 (recovery prompt).
- **Primary:** recovery success, model minus base. Parent bootstrap 95% CI,
  Holm across M1 and M3.

**Gate B:** a model passes if both hold:
1. on alarmed failure states, its gain over base is at least +0.10 with the
   CI above 0;
2. on harm states, its point loss against base is at most 0.10 and the CI
   lower bound is above −0.20.

If both models pass, the larger gain goes to Phase E. If neither passes,
report and stop, with the per-anchor and per-task tables.

Why +0.10: assuming the alarm catches about 90% of failures and failure rates
are around 0.5, a +0.10 gain on alarmed states projects to about +0.04 on
full-task success, minus harm on false alarms (0.061 × about 0.5 × the harm
rate). With trial-like discordance (about 12% of pairs), that is roughly the
smallest effect a 600-pair trial detects.

## Phase E: prospective trial (Gate C, preregistered after Gate B)

Fresh seeds; the five tasks; paired arms from the same environment seed and
sampling-seed schedule, as in the re-prompt trials:

| Arm | Model | Prompt |
|---|---|---|
| `baseline` | base XR-1 | task instruction |
| `alarm_recovery` | chosen model | task instruction; recovery prompt from the first Hide-and-Seek + P alarm to the end |
| `ft_plain` | chosen model | task instruction throughout (drift control) |
| `always_recovery` | chosen model | recovery prompt throughout |

- **Primary:** full-task success, `alarm_recovery − baseline`, macro over
  tasks. Exact McNemar on pooled pairs at α = 0.05, and paired bootstrap CI.
- **Secondary:**
  - `ft_plain − baseline` (does fine-tuning change normal behaviour);
  - `alarm_recovery − always_recovery` (value of waiting for the alarm);
  - rescue among baseline failures, harm among baseline successes;
  - per task, and by which alarm component fired.
- **Size:** fixed before the run with the trial planner from the Gate B
  estimates. The rough projection is 120–200 seeds per task.
- **Online alarm:** the client computes Hide-and-Seek + P live. Its alarm
  inference must match the offline scorer on every smoke rollout before the
  trial starts.

## Code to write (with simulator-free tests)

1. **Done (Phase A):** `robocasa/recovery/hs_p_alarm.py`. It exports the frozen
   Hide-and-Seek + P (PCA, LSTM seeds 0–2, normalization, P timers, fused path)
   with the reproduction checks, and scores ladder parents offline
   (`score-ladder`). Still to do: the online scorer for the XR-1 client
   (Phase E).
2. **Done (Phase A):** `robocasa/recovery/alarm_branching.py`. It branches
   ladder parents from saved snapshots at alarm-relative anchors (`alarm`,
   `alarm_minus_n`) through the ladder's `run_branch`, with a scene-identity
   check, resume and sharding, and computes Gate A (`analyze`). Phases B and
   D reuse it. Re-prompt branches are not supported yet: the saved
   snapshots do not record regressed predicates.
3. Ladder `record_branch_trajectories`: per-branch observation/action files,
   and a converter to the XR-1 training format from Step 0. **Done for R2**
   (`AttemptRecorder` and `export-lerobot` in `expert_recovery.py`); Phase B's
   own-branch resamples can reuse the recorder. The ladder now
   accepts `policy_feature_dtype` (`float16` by default, `float32` for new
   runs).
4. Harvest dataset builder with the health checks above.
5. XR-1 training configs for M1, M3 and M1-rp.
6. An `alarm_switch` gate in the stage-gated trial collector.
7. **Done (R0):** `robocasa/recovery/failure_audit.py`. `audit` rebuilds each
   alarmed failure's scene (simulator only), restores its first, alarm and
   terminal snapshots, and records per task object the position,
   uprightness, grasp, counter contact and floor or out-of-scene status; at
   the alarm it also records live predicates, undone subtasks and the
   policy's camera images. Provisional class: 1 if an A1 branch succeeded, 3
   if a task object is on the floor (z < 0.3 m) or outside the scene, else
   2. Tipped objects, grasps and undone subtasks are flags only. `decide`
   applies the hand-filled `manual_class` column of `review.csv` (class 1
   cannot be changed) and computes Gate R0.
8. **Done (R1):** `robocasa/recovery/expert_segments.py`. `index` replays the
   target human demos (CPU, sharded, resumable) with upstream's labelers and
   our predicates; `coverage` joins them with the R0 classes, writes
   `r1_coverage.{json,md}` and `stage_segments.jsonl`, and applies the R1
   decision rule. Demo health in the report: clean demos, labeler flags,
   frame/row mismatches and agreement with the labels upstream published in
   the parquet `subtask_idx` column.
9. **Written (R2):** `robocasa/recovery/expert_recovery.py`. Commands:
   - `probe-controls`: measures the action gains;
   - `self-replay` and `transfer`: the executor checks (simulator, no
     policy);
   - `gate-r`: expert plus XR-1 at the class-2 alarm states (simulator and
     policy server);
   - `analyze`: recomputes the summaries.
   The executor runs on a world adapter. Its tests run it on a kinematic
   stand-in with a source recorded in another scene and rotated gains.

Tests (simulator- and PyTorch-free; the detector save/load test runs only
where PyTorch is installed):

```bash
python -m unittest tests.test_hs_p_alarm tests.test_alarm_branching tests.test_failure_audit tests.test_recoverability_ladder tests.test_expert_segments tests.test_expert_recovery tests.test_base_planner
```

### Phase A runbook (cluster)

`scripts/run_alarm_branching_xr1.sh` wraps every step. Defaults: Amendment 2
run `xr1_amend2_hide_and_seek_20261022_214209`, E1 lead calibration
`xr1_lead_calibration_20261020_001108/lead_analysis`, ladder v2 pilot
`xr1_ladder_v2_pilot_20261017_164537` (shards 0 and 1), K = 8, offsets 8 and
16, fixed budget 0.5 H (`ALARM_BUDGET_MODE`, `ALARM_BUDGET_FRACTION`), workers
`0:1 2:3`, ports from 10380.

```bash
cd /gs/fs/tga-shinoda/felid/robocasa && git pull origin main
export PYTHONPATH=$PWD
/gs/bs/tga-shinoda/felid/envs/vla_safe/bin/python -m unittest tests.test_hs_p_alarm tests.test_alarm_branching
```

A0, step 1: export the frozen alarm. This is CPU-only and runs in the
background; expect a few hours, comparable to the Amendment 2 scoring.

```bash
bash scripts/run_alarm_branching_xr1.sh export
```

The log must end with `EXPORT OK`. To rerun without retraining, point
`ALARM_REUSE_DETECTORS` at the `detectors/` folder of an earlier export
(it must be a new `ALARM_SPEC`). Before going on, record the `float16`
block it prints, then set `ALARM_SPEC` to the printed directory.

A0, step 2: score the ladder v2 parents (CPU, minutes).

```bash
export ALARM_SPEC=/gs/bs/tga-shinoda/felid/robocasa_checkpoints/safe/hs_p_alarm_spec_<stamp>
bash scripts/run_alarm_branching_xr1.sh score
```

Check `alarms_summary.json`:
- `length_mismatches` and `feature_snapshot_mismatches` should be 0;
- the per-task counts give failures with an alarm, false alarms, and where the
  alarm falls relative to the ladder's own detection.

A1: plan, then branch (GPU; one allocation with four GPUs).

```bash
bash scripts/run_alarm_branching_xr1.sh plan
bash scripts/run_alarm_branching_xr1.sh start
bash scripts/run_alarm_branching_xr1.sh status
```

Resume after a stop with `resume`, never with `start`. Gate A:

```bash
bash scripts/run_alarm_branching_xr1.sh analyze
```

R0 failure audit (one GPU for rendering, no policy server; about one
minute per state):

```bash
bash scripts/run_alarm_branching_xr1.sh audit
```

Then open `$ALARM_ROOT/r0_audit/review.md` and its images, fill
`manual_class` (1, 2 or 3) in `review.csv` only where the images contradict
the provisional class, and run:

```bash
ALARM_REVIEW=$ALARM_ROOT/r0_audit/review.csv bash scripts/run_alarm_branching_xr1.sh decide
```

R1 expert segments (CPU only, no GPU or policy server; 5 shards by default,
`R1_SHARDS`, `R1_MAX_EPISODES`). The index can run before R0 is decided; the
decision needs `decide` first.

```bash
bash scripts/run_alarm_branching_xr1.sh segments
bash scripts/run_alarm_branching_xr1.sh segments-status
bash scripts/run_alarm_branching_xr1.sh r1
```

`r1` writes `$ALARM_ROOT/r1_segments/coverage/r1_coverage.md`. Check the
demo-health table first: errors 0, row mismatches 0, and agreement with the
published labels near 1 (a low value means the replay differs from
upstream's).

R2 runs in order and does not move past a step that fails. The probe, the
self-replay and the transfer check each use one GPU for rendering and no
policy server (`R2_GPU`, default 0). Gate R uses ladder workers
(`R2_GPU_PAIRS`, ports from `R2_PORT_BASE`, default 10480). It refuses to
start until both executor checks have passed.

```bash
bash scripts/run_alarm_branching_xr1.sh r2-probe          # must print "ok": true
bash scripts/run_alarm_branching_xr1.sh r2-self-replay
bash scripts/run_alarm_branching_xr1.sh r2-self-replay-diag   # diagnostic: control + videos (R2_DEMOS, R2_RECORD, R2_STAGES)
bash scripts/run_alarm_branching_xr1.sh r2-transfer
bash scripts/run_alarm_branching_xr1.sh r2-status
bash scripts/run_alarm_branching_xr1.sh r2-analyze
bash scripts/run_alarm_branching_xr1.sh r2-gate
```

Outputs are under `$ALARM_ROOT/r2/`:
- `control_probe.json`;
- `self-replay/self_replay_summary.json`;
- `transfer/transfer_summary.json`;
- `gate_r/shard*/`, with `gate_r.{json,md}` per shard. `r2-analyze` pools the
  shards. Recordings are in `gate_r/shard*/recordings/<state>/k<NN>/`.
  `r2-export` writes the LeRobot folders under
  `$STORAGE_BS/robocasa_failure_datasets/r2_recoveries_<stamp>/`.

Outputs:
- the spec under `$STORAGE_BS/robocasa_checkpoints/safe/hs_p_alarm_spec_*`;
- alarms, branches and `gate_a/` under
  `$STORAGE_BS/robocasa_rollouts/recovery/xr1_alarm_phaseA_*`;
- logs under `$STORAGE_BS/robocasa_logs/eval`.

Every run follows
[`cluster_experiment_runbook.md`](cluster_experiment_runbook.md) for storage:
- harvested data under `$STORAGE_BS/robocasa_failure_datasets/`;
- checkpoints under `$STORAGE_BS/robocasa_checkpoints/`;
- rollouts under `$STORAGE_BS/robocasa_rollouts/recovery/`;
- logs under `$STORAGE_BS/robocasa_logs/eval`.

Runs go from a pinned worktree if other recovery runs share the checkout.

## Not in this plan

- Using the Hide-and-Seek score as flow guidance. It predicts failure, not
  which action helps, and gradients through a detector invite out-of-
  distribution actions.
- Best-of-K chunk reranking. It has an existing, never-run pilot
  ([xr1_safe_best_of_k_recovery.md](xr1_safe_best_of_k_recovery.md)) and
  little headroom at failure states.
- World-state failures that the policy never recovers from by itself
  (GarnishPancake's strawberry stage). Gate A failed, so these are now in
  scope through the redesign (R0 class 2); class 3 stays out.
- A learned stage estimator. It is not needed: neither the alarm nor the
  recovery mode reads simulator predicates.

## Open items

- Step 0 answers: XR-1 fine-tuning entry point and data format (answered 26
  November, see Step 0 findings); whether the training model takes the
  RoboCasa365 inputs, the input-match check, run time and the sanity-check
  result (answered 27 November: Step 0 passed).
- *Ladder restores (found 27 November 2026).* Every ladder branch was
  restored with `restore_world` alone on a reused environment, so XR-1's first
  steps in a branch ran with controller state left by the previous branch:
  in base mode the previous arm goal, and in arm mode an arm origin from
  before the restore. The diagnostic measured 8–20 mm after short motions.
  After a whole branch it could be larger. How much this moved the ladder's
  branch outcomes is open. A check: rerun a sample of ladder branches with
  `reset_controllers` after the restore and compare.
- Exact recovery-prompt text and the replay mixing ratio, frozen with the
  training code.
- Whether ladder v2 snapshots on `/gs/bs` are complete for all 76 parents
  (A1 needs them). Answered: all 41 branched parents had complete snapshots.
- R1 answers: whether the composite human demos for the five tasks include
  replayable states or object poses (answered: yes, per-frame simulator
  states in the LeRobot `extras/`), and which subtasks the class-2 states
  are stuck on (answered 26 November: nine stages across the five tasks, all
  with enough segments; `r1_coverage.md`).
