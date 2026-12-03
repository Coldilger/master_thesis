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

Mirrored B; closed loop scores task A over 96 episodes (Wilson 95% CI), with
the paired difference against the control (bootstrap 95% CI, exact McNemar).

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

LDA-1B: in progress (B names a vegetable that is present in every scene).

## Interpretation

- **F1-VLA follows the goal it reads, not the foresight.** A forecast made
  for a competing goal does not redirect the action.
- **mimic-video follows the goal encoded in its future tokens.** Caveat:
  these tokens are also its main view of the scene, so the result shows that
  the instruction reaches the action through the future part of the context,
  not that a predicted future as such is used.

Limits: one alternative per task, 24 episodes per task, one seed.
