# Point 7 — instruction vs. foresight (Experiment 8)

**Point:** Hold the observation fixed, change the language instruction and
compare futures and actions. Swap the resulting futures between instructions
to see whether the actions follow the goal, the foresight, or both.
Cue-conflict design (Geirhos et al., 2019) via interchange interventions
(Geiger et al., 2021).

## What was done

1. One observation, two instructions: A, the scene's own task, and B, a
   competing goal in the same scene. Example: A = "put carrot on plate",
   B = "put plate on carrot".
2. Run the model under A and under B with the same seeds. Then take
   {instruction read directly by the action part} × {instruction the forecast
   was made under}; the crossed cells are the swap.
3. Measure at single decisions and in closed loop (whole episodes driven by
   one cell). At a single decision, the crossed cell's action is compared with
   the two uncrossed ones by L2 distance over the action chunk; the measure is
   its relative closeness to them, from 0 (same as all-A: follows the text it
   reads) to 1 (same as all-B: follows the forecast), averaged over decisions.

mimic-video has no direct text route to the action (the instruction is the
video model's prompt), so its decoder context is split instead: observed-frame
tokens vs. future-frame tokens, each computed under A or B.

## Results

Closed loop scores task A (Wilson 95% CI), with the paired difference
against the control (bootstrap 95% CI, exact McNemar).
F1-VLA and mimic-video: mirrored B, 96 episodes per cell.

- **F1-VLA**
  - single decisions: the action moves 0.009–0.013 of the way towards the
    forecast's goal (95% CIs within [0.004, 0.021]);
  - control (A + forecast of A): 41/96 [33, 53]%;
  - A + forecast of B: 42/96 [34, 54]%, +1.0 pp [−7.3, +9.4], p = 1.0;
  - B + forecast of A and B + forecast of B: 0/96 [0, 4]% each, −42.7 pp
    [−52.1, −33.3], p < 1e-11; the robot moves B's object in 40/96
    [32, 52]% in both.
- **mimic-video**
  - single decisions: 0.86–0.93 of the way towards the future tokens' goal
    (95% CIs within [0.83, 0.94]);
  - control (A + future of A): 46/96 [38, 58]%;
  - A + future of B: 0/96 [0, 4]%, −47.9 pp [−56.2, −39.6], p < 1e-13;
    moves B's object in 20/96 [14, 30]%;
  - B + future of A: 48/96 [40, 60]%, +2.1 pp [−3.1, +7.3], p = 0.73;
  - B + future of B: 0/96 [0, 4]%, −47.9 pp [−56.2, −39.6], p < 1e-13;
    moves B's object in 18/96 [12, 28]%.
- B's object is moved only on Spoon and Stack: on Carrot and Eggplant it is
  the plate or the basket, which the robot almost never moves.
- **LDA-1B** (RoboCasa; A = "pick up the cup, place it into the drawer and
  close the drawer", B = the same sentence with "the can"; 150 episodes per
  cell)
  - single decisions: 0.014 [0.013, 0.016] of the way towards the forecast's
    goal (1,219 decisions);
  - control (A + forecast of A): 62/150 [34, 49]%;
  - A + forecast of B: 62/150 [34, 49]%, +0.0 pp [−8.7, +8.7], p = 1.0;
  - B + forecast of A: 36/150 [18, 31]%, −17.3 pp [−27.3, −7.3], p = 0.002;
  - B + forecast of B: 39/150 [20, 34]%, −15.3 pp [−24.7, −6.0], p = 0.003.

**Limitation for LDA-1B.** It cannot run the Bridge scenes, so it is tested
in its own RoboCasa scene, and that scene has no second goal the model can
carry out. No can is ever present, and RoboCasa scores only task A, so the
closed loop shows how often A is still done, not whether B is done. A B
naming objects that are present ("the vegetable"; 1–4 vegetables per scene)
did not help: in a 6-episode check under B + forecast of B the robot moved
the cup in all 6 and a vegetable in 1 (not visibly grasped). The forecast
swap is weak too: the forecast made under B differs from the one under A by
0.165 [0.161, 0.169] (relative L2), less than a forecast under A with another
noise seed does (0.296 [0.290, 0.302]). So for LDA-1B the test shows that the
text it reads disturbs the action and the forecast does not, but not that
either one drives the robot towards B.

## Interpretation

- **F1-VLA follows the goal it reads, not the foresight.** A forecast made
  for a competing goal does not redirect the action.
- **mimic-video follows the goal encoded in its future tokens.** Caveat:
  these tokens are also its main view of the scene, so the result shows that
  the instruction reaches the action through the future part of the context,
  not that a predicted future as such is used.
- **LDA-1B behaves like F1-VLA** (the text matters, the forecast does not),
  with weaker evidence (see the limitation above).

Limits: one alternative per task; F1-VLA and mimic-video 24 episodes per task, one seed.
