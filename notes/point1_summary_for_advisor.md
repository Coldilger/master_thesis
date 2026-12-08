# Point 1 — forecast from another episode, task or scene (Experiment 6)

**Point:** Replace native foresight with a future from the same task and
scene, a different task in the same scene, or an unrelated scene. Compare
actions at identical saved states, then evaluate the most informative
conditions in closed loop.

## What was done

1. At every decision of an episode, the model's own forecast was replaced
   by a forecast the same model had made elsewhere, at the same decision
   number of that other episode (so the donor is from the same phase of
   the task). Everything else the action part reads (current image, robot
   state, instruction, random seeds) stays the decision's own. Three
   donors, as in the point:
   - **same task and scene:** another episode of the same task;
   - **different task, same scene:** another task in the same scene;
   - **unrelated scene:** a task in another scene.
2. What these donors are in each benchmark:
   - SimplerEnv-Bridge (F1-VLA, mimic-video): Carrot, Spoon and Stack share
     one table scene with different objects, Eggplant is a sink scene, the
     only other scene. Same task = the next episode of that task (objects
     placed differently); different task = Carrot → Spoon → Stack → Carrot
     on the same table (not defined for Eggplant, so only 3 of the 4 tasks:
     216 episodes for F1-VLA, 72 for mimic-video); unrelated scene = Eggplant's forecast for
     the table tasks and Carrot's for Eggplant.
   - RoboCasa (LDA-1B, cup task): each episode is its own generated
     kitchen, so same task = the next scene of our set. No other task
     exists in the same kitchen, so the only possible "different task, same
     scene" donor is the same kitchen with the forecast generated for
     another instruction, "pick up the can …". This is exactly the
     instruction swap of Experiment 8; its run is reused here, not
     repeated (no can is present, so this other task cannot be carried
     out, see Experiment 8's limitation). Unrelated scene = the forecast of
     another trained task, milk to microwave (another fixture and object).
3. What "forecast" means per model:
   - F1-VLA: the forecast image tokens (as in Experiment 8);
   - mimic-video: the future part of what the action decoder reads from
     the video model; the part for the observed frames stays its own;
   - LDA-1B: the deployed policy does not forecast, so this runs in the
     mode where it forecasts the frame 16 steps ahead and the action is
     computed from it (as in Experiments 8 and 9).
4. **Identical saved states:** at every decision the action is computed
   twice from the same state and the same action noise: once with the own
   forecast, once with the donor's. The change is compared with the change
   caused by drawing the own forecast again with another seed (the
   natural variation of the model's own forecast).
5. **Closed loop:** all three donors were run in closed loop (not only the
   most informative ones), on the same episodes, each paired with a
   control that feeds the model's own forecast back through the same
   route. The control must reproduce the normal action at every decision
   (checked).

## Results

Success with Wilson 95% CI; paired difference against the control
(bootstrap 95% CI, exact McNemar p; for mimic-video Holm-corrected over
all conditions of the experiment, for F1-VLA and LDA-1B uncorrected, and
none of them is significant either way). Single decision: change of the action with the donor's
forecast, as a multiple of the change from re-drawing the own forecast.

- **F1-VLA** (288 episodes; control 124/288 [37, 49]%)
  - same task, another episode: 131/288 [40, 51]%, +2.4 pp [−2.1, +6.9],
    p = 0.36; single decision 1.0×;
  - same table, another task: 78/216 [30, 43]% against 73/216 for the
    same episodes, +2.3 pp [−1.9, +6.5], p = 0.41; 1.0×;
  - other scene: 125/288 [38, 49]%, +0.3 pp [−4.2, +4.9], p = 1.0; 1.14×
    (the only donor above the natural variation, CI of the difference
    [+0.0002, +0.0010]).
  - In absolute terms every one of these changes is about 0.2% of the
    action's size.
- **mimic-video** (96 episodes; control 46/96 [38, 58]%)
  - same task, another episode: 18/96 [12, 28]%, −29.2 pp [−38.5, −19.8],
    Holm p < 0.0001; single decision 4.4×;
  - same table, another task: 8/72 [6, 20]% against 25/72, −23.6 pp
    [−33.3, −13.9], Holm p = 0.0004; 5.1×;
  - other scene: 0/96 [0, 4]%, −47.9 pp [−56.2, −39.6], Holm p < 0.0001;
    5.7×.
- **LDA-1B** (RoboCasa, 150 episodes; control 62/150 [34, 49]%)
  - same task, another scene: 56/150 [30, 45]%, −4.0 pp [−10.7, +2.7],
    p = 0.36; single decision 2.3×;
  - same scene, another instruction (Experiment 8's run): 62/150
    [34, 49]%, +0.0 pp [−8.7, +8.7], p = 1.0 (single decision: see
    Experiment 8);
  - other scene and task: 57/150 [31, 46]%, −3.3 pp [−10.7, +4.0],
    p = 0.49; 2.6×.

## Figures

- `figures/fig_exp6_three_models.png`: closed-loop success (Wilson 95%
  CI) of the control and the three donors for all three models (grey:
  control; black tick: control of the other-task subset).

## Interpretation

- **F1-VLA and LDA-1B do not depend on whose forecast they get.** Even a
  forecast of another scene leaves success unchanged. In F1-VLA a
  replaced forecast moves the action no more than re-drawing its own
  forecast does; in LDA-1B about twice as much, still too little to change
  the outcome.
- **mimic-video fails with any forecast that is not its own**, and the
  further the donor is from the episode, the worse: another episode of
  the same task keeps 18 of 46 successes, the other scene none.
- This agrees with Experiment 8 (instruction swap): a forecast made for another goal does not
  redirect F1-VLA's or LDA-1B's action. Their actions are not driven by
  the forecast's content.

Limits: in mimic-video the donor's future part is computed from the
donor's own images and instruction, so it also carries what the donor
saw, not only what it forecast; a drop cannot be read as "the decoder
needs the correct forecast" without this caveat (Experiment 7, forecasts
for other horizons, is the cleaner test). LDA-1B is tested in the forecasting mode, not in the deployed one;
its intervals allow losses of up to 11 pp. mimic-video one seed; at the
first decisions of an episode a missing donor is replaced by the nearest
one (up to 20% of decisions for the other scene), which can only make the
losses smaller. F1-VLA's control (124/288) is 5.6 pp below its deployed
run (140/288; [−12.2, +0.7], p = 0.11) because the control draws a second
forecast at each decision; every condition is therefore paired with the
control, not with the deployed run.
