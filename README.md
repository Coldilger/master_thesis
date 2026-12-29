# Does Foresight Drive Action?

**Master's thesis (working draft).** Several recent robot policies predict the
future — an image, a video or a latent forecast — before they choose an
action, and report better results than action-only policies. This thesis
asks *why*: does the policy actually read its own forecast at the moment it
acts, or did learning to forecast only make its representations better,
with the forecast itself unused at inference?

Three models with three different kinds of forecast are put through one
shared set of experiments.

![Deployed success of each model next to its cleanest forecast-changing condition](figures/fig_overview.png)

## What is in this repository

| Path | Content |
|---|---|
| [`thesis.md`](thesis.md) | The thesis text. Updated whenever a result lands in one of the model repositories. |
| [`figures/`](figures) | One figure per experiment, plus [`make_figures.py`](figures/make_figures.py), which rebuilds all of them from the reported numbers (no raw data needed). |
| [`slides/`](slides) | Status-update deck for the advisor (16.12.2026, source of the Slides artifact) and [`make_slide_figures.py`](slides/make_slide_figures.py), which draws the three-model figures below in one style. |
| [`notes/`](notes) | Working notes: status of the advisor's task list ([`advisor_tasks_status.md`](notes/advisor_tasks_status.md)), summaries of individual points for the advisor (`point*_summary_for_advisor.md`), explanations of individual checks. Partly in Russian; dated notes are snapshots of that day. |

Code, logs and the full per-experiment write-ups live in the three model
repositories:

| Model | Class (Shen et al., 2026, arXiv:2606.20781) | Repository and branch | Experiment records |
|---|---|---|---|
| F1-VLA | Render-and-Decode | [Coldilger/F1-VLA @ `bridge-finetune`](https://github.com/Coldilger/F1-VLA/tree/bridge-finetune) | [`eval/bridge/`](https://github.com/Coldilger/F1-VLA/tree/bridge-finetune/eval/bridge) |
| mimic-video | Latent-Only | [Coldilger/mimic-video @ `main`](https://github.com/Coldilger/mimic-video/tree/main) | [`eval/bridge/`](https://github.com/Coldilger/mimic-video/tree/main/eval/bridge) |
| LDA-1B | Video-Generation-Free | [Coldilger/LDA-1B @ `bridge-finetune`](https://github.com/Coldilger/LDA-1B/tree/bridge-finetune) | [`eval/bridge/`](https://github.com/Coldilger/LDA-1B/tree/bridge-finetune/eval/bridge), [`eval/robocasa/`](https://github.com/Coldilger/LDA-1B/tree/bridge-finetune/eval/robocasa) |

F1-VLA is "Render-and-Decode" as its paper describes it. In the released
code it does not render: the image decoder is never called
([`modeling_f1.py#L636`](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/f1_vla/src/models/modeling_f1.py#L636)),
the action expert reads only the keys and values of the forecast tokens, and
only 4 of the 10 scales are generated
([`#L610`](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/f1_vla/src/models/modeling_f1.py#L610)),
too coarse for an image. In practice it acts on a coarse latent forecast,
like mimic-video (thesis §2.2, §3.1;
[`notes/f1_category_code_check.md`](notes/f1_category_code_check.md)). The
placement of the three models in the survey's classes still has to be
checked against its Tables 1–2.

## Findings so far

None of the three models gives evidence that a *predicted future* it
generated itself is what makes its actions succeed; how each one depends on
its forecast differs.

- **F1-VLA reads the forecast's positions, not its content.** Every
  replacement of the forecast — another episode, another task, another
  scene, its own forecast from earlier or later, even the real future frame
  — leaves success within ±2.4 pp of the control (Experiments 1, 6, 7);
  a forecast made for a competing instruction does not redirect the action
  (Experiment 8); more forecast scales buy nothing (Experiment 9); and a
  finetune without the forecasting loss succeeds as often (139/288 vs.
  140/288, Experiment 11). Removing the forecast tokens costs 14 pp, but the
  action-only finetune loses the same, so the cost comes from the missing
  input, not from lost forecast content.
- **mimic-video acts on its future tokens.** Replacing them breaks the
  policy (another episode of the same task 18/96, one decision too early or
  late 13/96, against 46/96), its action follows the instruction encoded in
  them (Experiment 8), and with the same observed tokens the real next
  frames give 44/96 while a still future gives 1/96 (Experiment 7): the
  decoder reads the motion in these tokens. They are, however, also its
  main view of the scene, and the real future does not beat its own
  forecast. Deeper forecasts hurt (9/96 at 16 denoising steps,
  Experiment 9).
- **LDA-1B's deployed policy does not forecast at all.** Switching the
  forecast on changes nothing measurable (62/150 vs. 67/150), costs 30–212%
  more time per decision, and replacing it with other forecasts or the real
  future has no significant effect; only a real past or current frame in that slot
  hurts (−18 to −20 pp). Co-training with forecasting objectives makes the
  policy worse at equal compute (24/150 vs. 42/150 action-only,
  Experiment 11).

All closed-loop numbers are paired (same episodes and seeds) with Wilson
and bootstrap 95% intervals and exact McNemar tests (thesis §4.4).

**Under check (2026-12-13).**
- *mimic-video rests on one decoder noise sample.* Its pipeline fixes the
  starting noise for the whole run (seed 0 in every experiment). With seed 1
  the deployed policy gives 25/96 and with seed 2 1/96, against 46/96; the
  collapse comes from the decoder's noise, not the video model's (seed 2 only
  in the video model: 44/96, n.s.; only in the decoder: 1/96). How typical
  seed 0 is has not been measured
  ([`seed_check`](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/seed_check/README.md)).
- *Experiment 4 ridge probe lacked an intercept (fixed and rerun for all
  three, 2026-12-14).* The −250% current-pose gains were an artefact. Fixed:
  F1-VLA current +12%, future −1%; mimic-video +3%, 0%; LDA-1B +82%, +59%
  (Experiment 4 below).

## Experiments

Benchmarks: SimplerEnv Bridge, 4 tasks × 24 episodes (F1-VLA with 3 seeds =
288, mimic-video = 96); RoboCasa GR1 tabletop, 150 seeded episodes (LDA-1B).
Every condition runs on the same episodes as its baseline; intervals are
Wilson 95%, differences are paired.

Experiments 1–5 are the shared framework the thesis started with.
Experiments 6–12 follow up the advisor's list of ten points (numbered in
when the list was added to the thesis, 2026-11-02):

| Advisor's point | Where |
|---|---|
| 1 — replace the forecast (same task / other task / other scene) | Experiment 6 |
| 2 — internal checks of every ablation | inside Experiment 1 |
| 3 — same episodes and seeds, paired differences, intervals | rule for every experiment (thesis §4.4) |
| 4 — generation steps, detail, replanning vs. latency | Experiment 9 |
| 5 — action-only model | Experiment 11 |
| 6 — forecast for an earlier or later horizon | Experiment 7 |
| 7 — change the instruction, swap forecasts | Experiment 8 |
| 8 — perturbed starts, object displacement | Experiment 10 (in progress) |
| 9 — audit of the BridgeData pipelines | Experiment 12 |
| 10 — results by task type | rule for every experiment (thesis §4.5); see the end of this section |

### Experiment 1 — Ablation: replace or remove the forecast

![Experiment 1, all three models](slides/fig/q1_exp1.png)

*Same layout for every closed-loop figure: grey = control (dashed line at its level), Wilson 95% intervals, the paired difference above each bar or n.s., faded bars not significant. All conditions: [`fig_exp1_ablation.png`](figures/fig_exp1_ablation.png).*

Also covers advisor's point 2 (internal checks of each ablation); point 3
(paired episodes and intervals) is a rule for every experiment.
F1-VLA is indifferent to forecast content, mimic-video collapses under every
replacement, LDA-1B is unaffected. Thesis §5.1 ·
[F1-VLA](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment1_ablation/README.md) ·
[mimic-video](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/experiment1_ablation/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/robocasa/RESULTS.md)

### Experiment 2 — Oracle: give the model the real future

![Experiment 2](figures/fig_exp2_oracle.png)

In a typical decision the content of the forecast does not change F1-VLA's or
LDA-1B's action (medians 0.1–0.2% for every replacement, below another action noise draw);
mimic-video's action does react to the content of its future tokens. Recomputed
2026-12-01 (matched observation and noise, all episodes). Offline
comparisons with dataset actions are not used anywhere. ·
[F1-VLA](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment2_oracle/README.md) ·
[mimic-video](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/experiment2_oracle/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/robocasa/experiment2_oracle/README.md)

### Experiment 3 — Cost of one decision

![Experiment 3](figures/fig_exp3_cost.png)

Thesis §5.3 ·
[F1-VLA](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment3_cost/README.md) ·
[mimic-video](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/experiment3_cost/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/bridge/experiment3_cost/README.md)

### Experiment 4 — Probing: can the pose be read from the hidden state?

![Experiment 4](figures/fig_exp4_probing.png)

Only LDA-1B's hidden state lets a probe recover the pose, current (+86%
[83, 89]) and future (+70% [65, 74]; 48 episodes), and the true current pose
alone predicts the future change almost as well (+69% [60, 76]; Experiment 5).
F1-VLA (+5% [−0.1, +9.6] / 0%) and mimic-video (0% / 0%) carry barely any of
the current pose and none of the future. Every episode held out once, 95%
CI by bootstrap over episodes (single-split numbers, +12% for F1-VLA and +3%
for mimic-video, came from a favourable split and are superseded). *Probe flaw, fixed
2026-12-14:* the old ridge probe had no intercept on standardised features
and uncentred targets, so it could not output the targets' mean; that alone
produced the old −250% current-pose gains in all three models (each
reproduced exactly before the fix). The figure shows the corrected probe
(intercept, episode-grouped CV).
Thesis §5.4 ·
[F1-VLA](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment4_probing/README.md) ·
[mimic-video](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/experiment4_probing/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/bridge/experiment4_probing/README.md)

### Experiment 5 — Concept erasure

Rerun 2026-12-15 with the corrected probe. Erasing which episode it is
removes F1-VLA's small current-pose signal (+12% → −1%); mimic-video has none
to begin with. In LDA-1B the "future" readout (+59%) is almost entirely the
current pose implying the next movement: the true current pose alone predicts
the future change by +66%, and the part it does not explain is readable from
the features by only +3%. The last bar per model in the Experiment 4 figure
shows this residual. A nonlinear (MLP) probe agrees: adding the features to the true current pose
lowers the future gain in all three models (−4 to −8 points; LDA-1B on 16
episodes). *Update 2026-12-17:* on 48 LDA-1B episodes the linear conditional
gain turns positive, +4.0 points [+0.4, +8.5] (residual +10%): a small amount
of information about the next movement beyond the current pose, possibly the
recent motion from the frame history; not yet tested which.
In F1-VLA the full, uncompressed forecast tokens are null too (conditional
−0.3 points), while the action expert's hidden state predicts the next five
steps (+25 to +29 points beyond the true pose): a positive control, since its
output is the action plan itself.
Thesis §5.5 ·
[F1-VLA](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment5_erasure/README.md) ·
[mimic-video](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/experiment5_erasure/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/bridge/experiment5_erasure/README.md)

### Experiment 6 — Forecast from another episode, task or scene (advisor's point 1)

![Experiment 6, all three models](slides/fig/q2_exp6.png)

*Same layout for every closed-loop figure: grey = control (dashed line at its level), Wilson 95% intervals, the paired difference above each bar or n.s., faded bars not significant. Black tick: control of the 3-task subset. Last bar: the real future at the trained horizon (oracle, Experiment 2 in closed loop).*

The forecast is replaced in closed loop by one made for another episode of
the same task, for another task in the same scene, or for another scene.
F1-VLA is unaffected (125–131 of 288 against 124/288); mimic-video
collapses under every replacement (18/96, 8/72, 0/96 against 46/96);
LDA-1B (forecast-on mode) is unaffected (56–62 of 150 against 62/150);
its "another task, same scene" donor is Experiment 8's instruction swap
(same run, shown again), since each RoboCasa episode is its own kitchen.
Thesis §6.1 ·
[F1-VLA](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment6_7_swap/README.md) ·
[mimic-video](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/experiment6_7_swap/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/robocasa/experiment6_7_swap/README.md)
(Experiments 6 and 7 share one folder per repository.)

### Experiment 7 — Forecast for an earlier or later horizon (advisor's point 6)

![Experiment 7, all three models](slides/fig/q3_exp7.png)

*Same layout for every closed-loop figure: grey = control (dashed line at its level), Wilson 95% intervals, the paired difference above each bar or n.s., faded bars not significant. −2…+2: own forecast from that many decisions earlier or later; real now = current frame repeated (no motion); the oracle (Experiment 2) is in the Experiment 6 figure. All real-frame offsets: [`fig_exp7_three_models.png`](figures/fig_exp7_three_models.png).*

The forecast is replaced by the model's own forecast from 1–2 decisions
earlier or later, or by a real camera frame from the past, the present or
the future (including the trained horizon, an oracle). F1-VLA is
unaffected (119–129 of 288 against 124/288). mimic-video breaks with its
own forecast one decision off (13/96) and with a still current frame
(1/96), but works with the real next frames (44/96 against 46/96): the
decoder reads the motion in its future tokens. LDA-1B is hurt only by
real past or current frames (32/150 and 35/150 against 62/150). Thesis
§6.2 · same folders as Experiment 6.

### Experiment 8 — Instruction–foresight conflict (advisor's point 7)

![Experiment 8, single decisions](figures/fig_exp8_conflict.png)

![Experiment 8, closed loop](figures/fig_exp8_conflict_closed_loop.png)

The action follows the instruction it reads directly. At a single decision
a forecast generated under another instruction moves the action no more
than a re-drawn forecast under the same instruction (about 0.3% of what
changing the instruction does). In closed loop the mirrored instruction
sends the robot to the other object (40/96 episodes), and swapping the
forecast between the two instructions changes neither success (+1.0 pp
[−7.3, +9.4]) nor which object is moved. Thesis §6.3 ·
[F1-VLA](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment8_conflict/README.md).

![Experiment 8, all three models](slides/fig/q4_exp8.png)

*Task-A success for instruction read directly · instruction the forecast was made for (mimic-video: observed-frame tokens · future tokens). Same layout for every closed-loop figure: grey = control (dashed line at its level), Wilson 95% intervals, the paired difference above each bar or n.s., faded bars not significant.*

LDA-1B behaves like F1-VLA (the text it reads decides; a forecast made for
another goal changes nothing). mimic-video, which has no direct route for
the instruction, follows the instruction encoded in its imagined future:
with the future of the mirrored instruction it never completes the task.
[mimic-video](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/experiment8_conflict/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/robocasa/closed_loop/RESULTS_exp8_exp9.md).

### Experiment 9 — Compute vs. performance (advisor's point 4)

![Experiment 9, all three models](slides/fig/q5_exp9.png)

*Success against seconds per decision; filled point = deployed setting; band = Wilson 95% interval.*

F1-VLA (1–6 forecast scales, 288 paired episodes each) and LDA-1B (0–16
forecast steps, 150 paired episodes each) are flat: more forecast compute
costs latency and buys no success. [F1-VLA](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment9_scales/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/robocasa/closed_loop/RESULTS_exp8_exp9.md).

![Experiment 9, replanning frequency](figures/fig_exp9_replanning_three_models.png)

Replanning more often than deployed buys no success in any model.
Replanning at every step costs F1-VLA −15.6 pp [−22.2, −9.0] (95/288 vs.
140/288) and gives mimic-video 0/96; LDA-1B stays within noise from 4 to
16 executed actions (54–65 of 150 vs. 62/150). Thesis §6.4.

mimic-video in detail (denoising depth, seeds, replanning):

![Experiment 9, open loop](figures/fig_exp9_open_loop.png)

![Experiment 9, closed loop](figures/fig_exp9_closed_loop.png)

Success is flat for 0–4 denoising steps and falls from 8 steps on, while
latency grows from 1.4 s to 9.3 s. Averaging the action over four imagined
futures at 16 steps brings success back (47/96). Executing only 1–2 planned
actions gives 0/96 because the grasp sits in the later steps of the plan;
executing plan step 5 at every step recovers 17/96. Thesis §6.4 ·
[mimic-video](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/experiment9_depth/README.md).

### Experiment 10 — Perturbed starts and object displacement (advisor's point 8)

![Experiment 10, F1-VLA pilot](slides/fig/q7_exp10_pilot.png)

The object is moved sideways mid-episode (as in Diffusion Policy's
perturbation tests, Chi et al., 2023); the test is whether the forecast's
effect (with minus without) is larger after a displacement than without one.
Pairs: F1-VLA deployed vs. its action-only finetune, LDA-1B forecast on vs.
off, mimic-video 1 vs. 0 denoising steps, and for all three a stale forecast
(the last one before the displacement, kept for 2 decisions). F1-VLA pilot
(seed 0, 96 episodes): a 6 cm move at step 8, before any grasp, costs
−26.0 pp [−36.5, −15.6]; 3 cm −11.5 pp (n.s.); at step 16 almost half the
episodes have already grasped. A 0 cm run reproduces the baseline in all 96
episodes. F1-VLA main runs (step 8, 6 cm, 288 episodes): deployed − action-only
+0.3 pp without the move, +6.6 [+1.0, +12.5] with it, interaction +6.2
[−2.4, +14.9]; stale − control +0.3 and +1.0, interaction +0.7 [−4.9, +6.2]. LDA-1B pilot (50 scenes, 2026-12-14): 6 cm at
step 24, before any grasp (first grasp ≥ step 75), drops success from 48% to
12%, 3 cm to 42%; at step 72 the moved cup lands in the hand, so it is not
used. LDA-1B main runs (2026-12-18, 150 scenes): the move costs about 24 points with the forecast off or on; forecast on − off is −3.3 pp without the move and −2.0 pp with it (interaction +1.3 [−11.3, +14.0]); stale forecast − control −1.3 vs 0.0 pp (interaction +1.3 [−6.7, +9.3]). No sign that the forecast matters more after a displacement. mimic-video waits for the decoder-seed check. Thesis §6.5 ·
[F1-VLA](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment10_displace/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/robocasa/experiment10_displace/README.md)

### Experiment 11 — Training without forecasting (advisor's point 5)

![Experiment 11, all three models](slides/fig/q6_exp11.png)

*Same layout for every closed-loop figure: grey = control (dashed line at its level), Wilson 95% intervals, the paired difference above each bar or n.s., faded bars not significant.*

F1-VLA finetuned without its forecasting loss: 139/288 vs. 140/288.
mimic-video without its Bridge video finetune: 1/96 vs. 46/96, but that
stage is also its only adaptation to Bridge images. LDA-1B trained on
actions only: 42/150 vs. 24/150 co-trained (+12.0 pp [+4.0, +20.0]); at an
equal number of policy samples (34/150) co-training is at most 1.3 pp
better; with its forecast on at inference the co-trained model reaches
28/150 (+2.7 pp [−3.3, +8.7]), still below action-only (−9.3 pp,
p = 0.044). Thesis §6.6 ·
[F1-VLA](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment11_nogenloss/README.md) ·
[mimic-video](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/experiment11_backbone/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/robocasa/experiment11/README.md)

### Experiment 12 — BridgeData pipeline audit (advisor's point 9)

LDA-1B's Bridge wrapper had a 90° orientation-convention bug (the arm moved
77° off the true direction on ground-truth deltas); fixing it leaves
success at 0/288, so LDA-1B's 0% on Bridge stays unexplained. F1-VLA's two
departures from training (approximate rotation state, history spacing)
change success by +4.9 pp [−1.0, +10.4] and +0.3 pp. Thesis §6.7 ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/bridge/experiment12_audit/README.md)

Related check, LDA-1B and camera viewpoint:

![LDA-1B camera viewpoint](figures/fig_lda_camera_viewpoint.png)

Swapping RoboCasa's egocentric camera for a third-person one drops LDA-1B
from 48% to 0/50: a checkpoint finetuned on egocentric frames does not
work zero-shot from another viewpoint. This does not explain the Bridge 0%
(LDA-1B was finetuned there on third-person frames). Thesis §5.6 · [LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/robocasa/RESULTS.md)

### Results by task (advisor's point 10)

All four Bridge tasks are one type (short single-stage pick-and-place) and
LDA-1B's RoboCasa sample is one task, so no comparison by task type is
possible within the shared samples. Split by task, no effect of
Experiments 1, 6–9 and 11 differs significantly between the four Bridge tasks
(F1-VLA p ≥ 0.12, mimic-video p ≥ 0.056). A supplementary LDA-1B run on
five more trained tasks finds no forecast effect in either type. Thesis
§4.5, §5.1 ·
[F1-VLA](https://github.com/Coldilger/F1-VLA/tree/bridge-finetune/eval/bridge/point10_by_task) ·
[mimic-video](https://github.com/Coldilger/mimic-video/tree/main/eval/bridge/point10_by_task) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/robocasa/closed_loop/RESULTS_by_task_type.md)

### Not done yet

| Experiment | Question | Thesis |
|---|---|---|
| 10 — Object displacement | Is foresight useful when the robot has to adapt? | §6.5 — LDA-1B done: no forecast × displacement interaction (+1.3 pp [−11.3, +14.0]); F1-VLA done: interaction +6.2 pp [−2.4, +14.9] (deployed − action-only), +0.7 [−4.9, +6.2] (stale − control); mimic-video after the seed check |
| mimic-video decoder seeds | How typical is the one noise sample all mimic results use? | §4.1, §7.3 — 3 seeds measured |
| Probe intercept | Are the −250% probe gains an artefact? | §5.4 — yes, all three: current pose F1-VLA +12%, mimic-video +3%, LDA-1B +82%; future −1%, 0%, +59% |

Deadlines: thesis upload and approval request 15 February 2027, graduation session 24–25 March 2027.

## Rebuilding the figures

```bash
python figures/make_figures.py        # per-experiment figures
python slides/make_slide_figures.py   # three-model figures in one style
```
