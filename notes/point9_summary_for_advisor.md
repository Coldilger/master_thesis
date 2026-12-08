# Point 9 — the two BridgeData processing pipelines (Experiment 12)

**Point:** Check episode overlap, language annotations, frame sampling,
action coordinates, and orientation corrections across the two BridgeData
processing pipelines.

## What was done

1. The two pipelines: the Open X-Embodiment export `bridge_orig_lerobot`
   (F1-VLA; our LDA-1B Bridge finetunes use a copy converted from it) and
   the authors' export of the raw BridgeData V2 (mimic-video).
2. The F1-VLA and LDA-1B copies were compared on 300 random episodes;
   mimic-video's copy is not available, so its pipeline was checked from
   the authors' code. Each of the five items was checked at training and at
   evaluation (our SimplerEnv wrappers).
3. Every mismatch found was tested in closed loop on the same 288 episodes
   (paired).

LDA-1B's other experiments run on RoboCasa; this audit concerns our LDA-1B
Bridge finetunes, which score 0% on SimplerEnv.

## Results

- **Episode overlap.** LDA-1B's copy is identical to F1-VLA's (difference
  0 in state, actions and gripper; same image files), but LDA-1B drops the
  episodes without an instruction: 14,532 of 53,192 (27.3%). mimic-video:
  same raw episodes, overlap not countable.
- **Language annotations.** F1-VLA and LDA-1B read the same instructions.
  The evaluation tasks' objects are named in 1.0% (Carrot), 0.8% (Spoon),
  0.2% (Stack) and 0% (Eggplant) of the training instructions.
- **Frame sampling.** LDA-1B and mimic-video match training at evaluation.
  F1-VLA is trained with history frames 0.6 s apart but evaluated with
  consecutive frames (0.2 s); with the training spacing: 141/288 [43, 55]%
  against the deployed 140/288 [43, 54]%, +0.3 pp [−3.8, +4.5], p = 1.0.
- **Action coordinates.** F1-VLA (world-frame steps) and mimic-video (poses
  in the simulator's convention) are converted correctly. LDA-1B predicts
  motion in the tool's own frame, which needs the orientation correction
  below.
- **Orientation corrections.** Bridge stores the tool orientation rotated
  by 90° from the simulator's.
  - LDA-1B: our wrapper did not apply this rotation; on the true motion of
    the data it moves the arm 77° (median) off the true direction, 0° when
    corrected. A new finetune scores 0/288 [0, 1.3]% with the corrected and
    with the old wrapper.
  - F1-VLA: actions unaffected; its rotation state is 28° (median) off the
    trained value. With the exact state: 154/288 [48, 59]%, +4.9 pp
    [−1.0, +10.4], p = 0.13.
  - mimic-video: trained in the simulator's convention, consistent.

## Figures

None.

## Interpretation

- mimic-video's pipeline matches its evaluation in every item.
- F1-VLA's two departures from training do not change success
  significantly.
- LDA-1B had a real orientation error in our Bridge wrapper; correcting it
  leaves Bridge success at 0%, so the cause of that 0% stays open. Its
  RoboCasa results are not affected.

Limits: mimic-video's data was checked from code only (episodes and
instructions not counted); instructions were checked for presence and
object names, not wording; the RoboCasa pipeline (authors' data and
checkpoint) was not audited; one LDA-1B Bridge finetune with the corrected
wrapper.
