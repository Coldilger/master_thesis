# Point 6 — forecast for an earlier or later horizon (Experiment 7)

**Point:** Inject futures predicted for earlier or later horizons than the
action branch expects. This checks whether the timing of the predicted
event matters.

## What was done

1. The horizon each model forecasts is fixed in training, so a model
   cannot be asked to forecast another horizon directly. Instead, at every
   decision its own forecast is replaced by its own forecast from an
   earlier or a later decision of the same episode. That forecast shows
   the scene earlier or later than the action part expects:
   - F1-VLA (expects the frame 3 control steps ahead; a decision every 4
     steps): forecasts from 2 / 1 decisions earlier and 1 / 2 decisions
     later show the frame at t−5 / t−1 / t+7 / t+11 instead of t+3;
   - mimic-video (expects the next 56 frames; a decision every 5 steps):
     the future part of the decoder's context from 2 / 1 decisions earlier
     and 1 / 2 later, i.e. the predicted window shifted by −10 / −5 / +5 /
     +10 steps; the part for the observed frames stays the decision's own;
   - LDA-1B (expects the frame 16 steps ahead; a decision every 12 steps;
     run in the mode where it forecasts and the action is computed from the
     forecast, as in Experiment 8): forecasts from 2 / 1 decisions earlier
     and 1 / 2 later show t−8 / t+4 / t+28 / t+40 instead of t+16.
   A later forecast does not exist yet in the closed loop: a second copy of
   the simulator is put into the exact current state (checked: identical),
   the normal policy runs ahead in it, and its forecast is taken. Nothing
   of this copy reaches the real episode.
2. In addition, the forecast is replaced by the real camera frame at
   different times, from the past to far ahead, including the trained
   horizon (the true future, an oracle):
   - F1-VLA: t−4, t, t+1, t+3 (trained horizon), t+8, t+16;
   - mimic-video: the true next 56 frames, and a "future" without motion
     (the current frame repeated 56 times);
   - LDA-1B: t−12, t, t+4, t+16 (trained horizon), t+48, t+96.
3. Measured as in Experiment 6: closed-loop success on the same episodes,
   paired with a control that feeds the model's own forecast back through
   the same route; and at single decisions, the change of the action
   (same state, same action noise) as a multiple of the change from
   re-drawing the own forecast with another seed.

## Results

Success with Wilson 95% CI; paired difference against the control
(bootstrap 95% CI, exact McNemar p; for mimic-video Holm-corrected over all
conditions of the experiment; for LDA-1B uncorrected, with the Holm-corrected
value added where the uncorrected one is below 0.1; for F1-VLA uncorrected,
where nothing is significant either way). Single decision: change of the action
as a multiple of the change from re-drawing the own forecast.

- **F1-VLA** (288 episodes; control 124/288 [37, 49]%)
  - own forecast, 2 / 1 decisions earlier: 121/288 [36, 48]%, −1.0 pp
    [−5.2, +3.1], p = 0.75; 128/288 [39, 50]%, +1.4 pp [−2.8, +5.6],
    p = 0.63;
  - own forecast, 1 / 2 decisions later: 126/288 [38, 50]%, +0.7 pp
    [−3.5, +4.9], p = 0.88; 124/288 [37, 49]%, +0.0 pp [−4.9, +4.9],
    p = 1.0;
  - real frames t−4 / t / t+1: 121, 129, 119 of 288 (−1.7 to +1.7 pp,
    p ≥ 0.50);
  - real frame t+3 (trained horizon, true future): 123/288 [37, 48]%,
    −0.3 pp [−4.5, +4.2], p = 1.0;
  - real frames t+8 / t+16: 123, 125 of 288 (−0.3 and +0.3 pp, p = 1.0);
  - single decision: 0.95–1.01× for every condition.
- **mimic-video** (96 episodes; control 46/96 [38, 58]%)
  - own future, 2 / 1 decisions earlier: 1/96 [0, 6]%, −46.9 pp
    [−55.2, −38.5], Holm p < 0.0001; 13/96 [8, 22]%, −34.4 pp
    [−43.8, −25.0], Holm p < 0.0001;
  - own future, 1 / 2 decisions later: 13/96 [8, 22]%, −34.4 pp
    [−44.8, −24.0], Holm p < 0.0001; 0/96 [0, 4]%, −47.9 pp
    [−56.2, −39.6], Holm p < 0.0001;
  - true next 56 frames: 44/96 [36, 56]%, −2.1 pp [−10.4, +6.2],
    Holm p = 0.82;
  - future without motion: 1/96 [0, 6]%, −46.9 pp [−55.2, −38.5],
    Holm p < 0.0001;
  - single decision: own futures 2.5–4.7× (the further the shift, the
    larger), future without motion 5.5×, true future 1.3×.
- **LDA-1B** (RoboCasa, 150 episodes; control 62/150 [34, 49]%)
  - own forecast, 2 / 1 decisions earlier: 66/150 [36, 52]%, +2.7 pp
    [−3.3, +8.7], p = 0.50; 57/150 [31, 46]%, −3.3 pp [−10.0, +3.3],
    p = 0.42;
  - own forecast, 1 / 2 decisions later: 56/150 [30, 45]%, −4.0 pp
    [−12.0, +4.0], p = 0.42; 59/150 [32, 47]%, −2.0 pp [−10.0, +6.0],
    p = 0.74;
  - real frame t−12: 32/150 [16, 29]%, −20.0 pp [−29.3, −10.7],
    p < 0.0001 (Holm 0.0010); real frame t: 35/150 [17, 31]%, −18.0 pp
    [−26.0, −10.0], p < 0.0001 (Holm 0.0012);
  - real frame t+4: 49/150 [26, 41]%, −8.7 pp [−16.7, −0.7], p = 0.06
    (Holm 0.66);
  - real frame t+16 (trained horizon, true future): 52/150 [28, 43]%,
    −6.7 pp [−14.0, +0.7], p = 0.12;
  - real frames t+48 / t+96: 52/150 [28, 43]%, −6.7 pp [−14.7, +0.7],
    p = 0.13; 57/150 [31, 46]%, −3.3 pp [−12.7, +6.0], p = 0.59;
  - single decision: own forecasts 1.1–1.5×, real frames 2.8× (t+16) to
    5.9× (t+4);
  - where the loss of the current frame sits: executing only the arm and
    waist part of its action (the rest from the own forecast) gives 30/150,
    −21.3 pp [−30.0, −13.3], p < 0.0001, against the control; only the
    hand part gives 59/150, −2.0 pp [−6.7, +3.3], p = 0.61.

## Figures

- `figures/fig_exp7_three_models.png`: closed-loop success (Wilson 95%
  CI) of the control, the own forecast from earlier or later decisions,
  and the real frames, for all three models (grey: control).

## Interpretation

- **F1-VLA: the timing does not matter.** A forecast for an earlier or
  later moment, or even the true future at the trained horizon, changes
  neither success nor the action beyond the natural variation of its own
  forecast. This agrees with Experiment 6: F1-VLA's action does not use the
  content of the forecast.
- **mimic-video: the timing matters strongly.** Its own future shifted by
  only 5 steps loses 34 of 46 successes, shifted by 10 steps nearly all.
  The true next frames work as well as its own forecast, and a future
  without motion fails. The cleanest comparison is the last two (same
  construction, same observed frames): the motion in the future part
  decides the action.
- **LDA-1B: the timing of its forecast does not matter, but real past or
  current frames in its place hurt** (−18 to −20 pp), through the arm and
  waist part of the action. The true future does not help (−6.7 pp,
  not significant).

Limits: the shifted forecasts are the model's own forecasts from other
decisions, so they also come from another state of the episode, not only
from another horizon. mimic-video: the shifted future part is computed
from the observed frames of that other decision, so it also carries what
the model saw then; real frames were run only as the true future and the
future without motion (other shifts would need 56+ frames of lookahead per
decision); one seed; at the first decisions a missing earlier forecast is
replaced by the nearest one (13% of decisions for 2 earlier, 7% for 1),
which can only make the losses smaller; the future without motion is an
unusual input. LDA-1B: tested in the forecasting mode, not in the deployed
one; the intervals of the shifted forecasts allow losses of up to 12 pp;
why real past or current frames hurt is not shown (arm and waist were not
separated). F1-VLA: control 124/288, below the deployed 140/288 for the
reason given in Experiment 6.
