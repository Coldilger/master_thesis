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
| 8 — perturbed starts, object displacement | Experiment 10 (not started) |
| 9 — audit of the BridgeData pipelines | Experiment 12 |
| 10 — results by task type | rule for every experiment (thesis §4.5); see the end of this section |

### Experiment 1 — Ablation: replace or remove the forecast

![Experiment 1](figures/fig_exp1_ablation.png)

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

Only LDA-1B's hidden state lets a probe recover the end-effector pose.
Thesis §5.4 ·
[F1-VLA](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment4_probing/README.md) ·
[mimic-video](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/experiment4_probing/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/bridge/experiment4_probing/README.md)

### Experiment 5 — Concept erasure

![Experiment 5](figures/fig_exp5_erasure.png)

Erasing episode identity does not make the pose readable in F1-VLA or
mimic-video; in LDA-1B most of the pose signal is one linear direction.
Thesis §5.5 ·
[F1-VLA](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment5_erasure/README.md) ·
[mimic-video](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/experiment5_erasure/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/bridge/experiment5_erasure/README.md)

### Experiment 6 — Forecast from another episode, task or scene (advisor's point 1)

![Experiment 6, all three models](figures/fig_exp6_three_models.png)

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

![Experiment 7, all three models](figures/fig_exp7_three_models.png)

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

![Experiment 8, all three models](figures/fig_exp8_three_models.png)

LDA-1B behaves like F1-VLA (the text it reads decides; a forecast made for
another goal changes nothing). mimic-video, which has no direct route for
the instruction, follows the instruction encoded in its imagined future:
with the future of the mirrored instruction it never completes the task.
[mimic-video](https://github.com/Coldilger/mimic-video/blob/main/eval/bridge/experiment8_conflict/README.md) ·
[LDA-1B](https://github.com/Coldilger/LDA-1B/blob/bridge-finetune/eval/robocasa/closed_loop/RESULTS_exp8_exp9.md).

### Experiment 9 — Compute vs. performance (advisor's point 4)

![Experiment 9, all three models](figures/fig_exp9_three_models.png)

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

Not started.

### Experiment 11 — Training without forecasting (advisor's point 5)

![Experiment 11, all three models](figures/fig_exp11_three_models.png)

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
| 10 — Perturbed starts | Is foresight useful when the robot has to adapt? | §6.5 — not started |

## Rebuilding the figures

```bash
python figures/make_figures.py
```
