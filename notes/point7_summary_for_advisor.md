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
3. Measure at single decisions (how far the action moves towards the
   forecast's goal: 0 = follows the text it reads, 1 = follows the
   forecast) and in closed loop (whole episodes driven by one cell).

mimic-video has no direct text route to the action (the instruction is the
video model's prompt), so its decoder context is split instead: observed-frame
tokens vs. future-frame tokens, each computed under A or B.

## Results

| | F1-VLA | mimic-video |
|---|---|---|
| single decisions: share towards the forecast's goal | 0.01–0.02 | 0.79–0.93 |
| closed loop, task A completed: A + forecast of A (control) | 41/96 | 46/96 |
| A + forecast of B | 42/96 | 0/96 |
| B + forecast of A | 0/96 | 48/96 |
| B + forecast of B | 0/96 | 0/96 |

Under B the robot goes for B's object: F1-VLA moves the other object in
40/96 episodes in both B rows; mimic-video in 20/96 (A + forecast of B) and
18/96 (B + forecast of B), and never in the two rows with the forecast of A.
On Carrot and Eggplant B's "object" is the plate or the basket, which the
robot almost never moves, so these counts come from Spoon and Stack.

LDA-1B: in progress (B names a vegetable that is present in every scene).

## Interpretation

- **F1-VLA follows the goal it reads, not the foresight.** A forecast made
  for a competing goal does not redirect the action.
- **mimic-video follows the goal encoded in its future tokens.** Caveat:
  these tokens are also its main view of the scene, so the result shows that
  the instruction reaches the action through the future part of the context,
  not that a predicted future as such is used.

Limits: one alternative per task, 24 episodes per task, one seed.
