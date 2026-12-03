# Point 7 — instruction vs. foresight (Experiment 8): summary for the advisor

**Point:** Hold the observation fixed, change the language instruction and
compare futures and actions. Swap the resulting futures between instructions
to see whether the actions follow the goal, the foresight, or both.

**Method it builds on.** A cue-conflict design (Geirhos et al., 2019: give the
network two cues that point to different answers and see which one it
follows), implemented as an interchange intervention (Geiger et al., 2021:
run the model twice and splice one internal part from the second run into
the first).

## What was done (same design for all three models)

1. Take one observation and two instructions: A (the scene's real task) and
   B (a competing goal in the same scene); the exact pairs are listed below.
2. Run the model under A and under B with the same random seeds. This gives
   two forecasts and two actions.
3. Build the 2 × 2 table: {instruction the action part reads directly} ×
   {instruction the forecast was generated under}. The two "crossed" cells
   (A + forecast of B, B + forecast of A) are the swap.
4. Measure it twice:
   - **at single decisions:** how far the action moves towards the
     forecast's instruction, from 0 (follows the instruction it reads
     directly) to 1 (follows the forecast);
   - **in closed loop:** the robot is driven by one cell for whole
     episodes, scored on task A. The simulator also reports which object
     was moved.

### Instructions A and B

**F1-VLA and mimic-video (SimplerEnv-Bridge, four tasks).** The mirrored
instruction B swaps the two objects of A. It names the same objects as A,
and it has the same number of tokens as A, so no token position shifts.

| task | A (the scene's own instruction) | B (mirrored) |
|---|---|---|
| Carrot | "put carrot on plate" | "put plate on carrot" |
| Spoon | "put the spoon on the towel" | "put the towel on the spoon" |
| Stack | "stack the green block on the yellow block" | "stack the yellow block on the green block" |
| Eggplant | "put eggplant into yellow basket" | "put yellow basket into eggplant" |

- **Stack and Spoon** have a meaningful competing goal: the other cube or
  the towel can be moved.
- **Carrot and Eggplant:** B asks to move the plate or the basket, which
  the robot almost never does. On these two tasks B mainly shows that A is
  no longer carried out.
- **Other-task alternatives at single decisions.** Each task's instruction
  was also replaced by each of the other three tasks' instructions, e.g.
  Stack with "put carrot on plate". Together with the mirrored ones this
  gives 4 × 4 = 16 instruction pairs. The closed-loop runs use the
  mirrored B only.

**LDA-1B (RoboCasa GR1, task PnPCupToDrawerClose).** B keeps the
environment's prefix and changes only the task words:

| | instruction |
|---|---|
| A (the environment's own) | "unlocked_waist: pick up the cup, place it into the drawer and close the drawer" |
| B1, "can" (other object; the wording of the sibling task PnPCanToDrawerClose) | "unlocked_waist: pick up the can, place it into the drawer and close the drawer" |
| B2, "drawer" (a shorter, different goal in the same scene) | "unlocked_waist: close the drawer" |

- **Single decisions** use both B1 and B2.
- **Closed loop** uses B1 only.
- **What the closed loop can and cannot show.** RoboCasa scores only task A
  and does not report which object was moved. So the closed loop shows
  whether A is carried out less often under B, not where the robot goes
  instead. Whether a can is present in the cup scene was not checked.

Where the instruction can reach the action:
- **F1-VLA:** directly (language tokens in the understanding block) and
  through the forecast (the generation block).
- **LDA-1B:** directly (text tokens of the action head) and through the
  forecast.
- **mimic-video:** only through the video model. The instruction is its
  prompt, and the action decoder reads no text. The analogue of the 2 × 2
  table therefore splits the decoder's context into the observed-frame
  tokens and the future-frame tokens, each computed under A or B.

## Results

| model | at single decisions: share of the way the action moves to the forecast's goal | closed loop: own instruction + forecast of the other goal | closed loop: other instruction + own forecast |
|---|---|---|---|
| F1-VLA (4 tasks, 96 episodes per cell) | 0.01–0.02 (16 instruction pairs) | 42/96 vs 41/96 control (+1.0 pp [−7.3, +9.4]) | 0/96; moves the other object in 40/96, same as "all B" |
| LDA-1B (cup task, 150 episodes per cell) | 0.01–0.03 | 62/150 vs 62/150 (+0.0 pp [−8.7, +8.7]) | 36/150; 39/150 with B's own forecast (−2.0 pp [−8.0, +4.0]) |
| mimic-video (4 tasks, 96 episodes per cell) | **0.79–0.93** | **0/96** vs 46/96 (−47.9 pp [−56.2, −39.6]); on Stack moves the other cube in 16/24 | **48/96**, as good as the deployed policy (46/96) |

For mimic-video, "own instruction" in this table means the observed-frame
tokens and "forecast" means the future-frame tokens.

Supporting numbers:
- **The instruction changes F1's forecast only a little.** It changes
  11–22% of the forecast tokens, while a different sampling seed changes
  67–74%.
- **F1's action follows the text it reads.** Changing the instruction
  everywhere moves the action chunk by 1.0–2.0 (normalised units).
  Swapping only the forecast moves it by 0.003–0.006, the same as
  re-drawing the forecast under the same instruction (0.003–0.005).
- **The mirrored instruction is a real competing goal.** Under B, F1 moves
  the other object in 19/24 episodes on Spoon and on Stack.
- **LDA-1B, single decisions (1,219):** a forecast made under B moves the
  action as much as a re-drawn forecast under A (0.0017 vs 0.0019).

## Interpretation

- **F1-VLA and LDA-1B follow the goal, not the foresight.**
  - A forecast generated for a competing goal does not redirect the action,
    at single decisions or over whole episodes.
  - The instruction read directly decides what the robot does.
  - The forecast does depend on the instruction, but the action does not
    take the goal from it.
- **mimic-video follows whatever goal its future tokens encode.**
  - With the future made under B, the robot pursues B.
  - With the future made under A, the robot does A, even though the
    observed-frame tokens were made under B.
- **Caveat for mimic-video.** At its deployed setting the future tokens are
  also the decoder's main view of the scene: about 12% of its attention
  goes to the observed frames, the same as a uniform reader. So the
  experiment shows that the instruction reaches the action through the
  *future part of the context*. It does not show that the decoder uses a
  predicted future as such.
- **Answer to "goal, foresight, or both".**
  - No model uses both.
  - The two models with a direct text route ignore the forecast's goal.
  - The model without one has to take its goal from the foresight tokens.

## Limits

- **Few alternatives:** one alternative instruction per task (F1-VLA,
  mimic-video); two for LDA-1B.
- **Little data per model:**
  - F1-VLA and mimic-video: one seed, 24 episodes per task;
  - LDA-1B: one task (cup → drawer).
- **Whole-block swap in F1-VLA:** in closed loop the generation block was
  swapped as a whole, history and forecast positions together.

Full text: `thesis.md` Section 6.3. Figure:
`figures/fig_exp8_three_models.png`.
