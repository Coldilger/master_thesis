# Point 9 — the two BridgeData processing pipelines (Experiment 12)

**Point:** Check episode overlap, language annotations, frame sampling,
action coordinates, and orientation corrections across the two BridgeData
processing pipelines.

## What was done

1. The two pipelines and the models that use them:
   - the Open X-Embodiment pipeline: F1-VLA trains on `bridge_orig_lerobot`
     (a LeRobot export of the Open X-Embodiment version of BridgeData V2;
     53,192 episodes, 5 frames per second, 256×256 images); our Bridge
     finetunes of LDA-1B train on a copy converted from it by LDA-1B's own
     script;
   - the raw-data pipeline: mimic-video was trained by its authors on their
     own export of the raw BridgeData V2 (480×640 images).
2. The two local copies (F1-VLA, LDA-1B) were compared on 300 random
   episodes with an instruction. mimic-video's copy is not available, so
   its pipeline was checked from the authors' processing code.
3. The five items of the point were checked at training and at evaluation
   (our SimplerEnv wrappers):
   - episode overlap: which episodes each copy keeps;
   - language annotations: missing instructions, and how often the
     evaluation tasks' objects are named in the training instructions;
   - frame sampling: camera, history frames and forecast target at
     training against evaluation;
   - action coordinates: in which frame each model predicts the motion and
     how the wrapper turns it into a simulator command;
   - orientation corrections: the convention of the tool orientation in the
     data against the simulator.
4. Every mismatch found was tested in closed loop on the same 288 episodes
   (4 tasks × 24 × 3 seeds, paired): for LDA-1B the wrapper was corrected
   and a new Bridge finetune was run with the corrected and the old wrapper;
   for F1-VLA the deployed checkpoint was run with each departure removed.

LDA-1B's other experiments run on RoboCasa with the authors' checkpoint;
this audit concerns our LDA-1B finetunes on Bridge, which score 0% on
SimplerEnv.

## Results

- **Episode overlap**
  - F1-VLA uses all 53,192 episodes.
  - LDA-1B's copy is identical to F1-VLA's on the checked episodes (state,
    action targets and gripper differ by 0; the same image files), but
    LDA-1B's data loader drops the episodes with an empty instruction:
    14,532 of 53,192 (27.3%), so it trains on 38,660.
  - mimic-video: built from the same raw episodes; the authors report
    about 13% without an instruction; the overlap with the other copy
    cannot be counted (copy not available).
- **Language annotations**
  - F1-VLA and LDA-1B read the same instructions.
  - Training episodes whose instruction names the evaluation task's
    objects: Carrot 551 (1.0%), Spoon 444 (0.8%), Stack 96 (0.2%),
    Eggplant 0 (eggplant alone: 418, mostly with a pot, pan or plate).
    The same raw episodes underlie all three models.
- **Frame sampling**
  - F1-VLA: training uses 4 history frames 0.6 s apart and forecasts the
    frame 0.6 s ahead; evaluation feeds 4 consecutive frames (0.2 s apart),
    a choice made earlier on one 24-episode run.
  - LDA-1B: 2 history frames 1.0 s apart, forecast 1.0 s ahead, training
    samples every 3rd frame; evaluation matches training.
  - mimic-video: 5 history frames at 5 Hz, 56 future frames; evaluation
    matches training.
  - F1-VLA with the training spacing in closed loop: 141/288 [43, 55]%
    against the deployed 140/288 [43, 54]%, +0.3 pp [−3.8, +4.5], p = 1.0.
- **Action coordinates**
  - F1-VLA predicts world-frame position steps and differences of Euler
    angles (checked against the data: exact up to 4e-9 and 1e-8) and is
    converted like SimplerEnv's own replay script: correct.
  - LDA-1B predicts motion in the tool's own frame; the wrapper adds it to
    the simulator's tool pose (see orientation).
  - mimic-video predicts poses relative to the current one (rotation as a
    6-D matrix part), in the simulator's convention: no conversion needed.
- **Orientation corrections**
  - Bridge stores the tool orientation rotated by a fixed 90° from the
    simulator's (SimplerEnv's replay script applies this rotation). Check:
    the simulator's start pose is 99° from Bridge's mean start orientation,
    11° after the rotation is applied.
  - LDA-1B: our wrapper did not apply the rotation. Fed the true motion of
    the data, it moves the arm 77° (median; 90th percentile 90°) away from
    the true direction; with the rotation, 0°. Closed loop, new finetune
    (150k steps, same recipe): 0/288 [0, 1.3]% with the corrected wrapper
    and 0/288 with the old one; the correct object is moved in 10 and 9
    episodes.
  - F1-VLA: its actions need no rotation; its rotation state is
    approximate, 28° (median; 90th percentile 82°) from the value it was
    trained with. Closed loop with the exact state: 154/288 [48, 59]%
    against 140/288, +4.9 pp [−1.0, +10.4], p = 0.13.
  - mimic-video: trained in the simulator's convention, consistent.

## Figures

None for this experiment.

## Interpretation

- **mimic-video:** its pipeline matches the evaluation in every checked
  item.
- **F1-VLA:** two departures from training (approximate rotation state,
  history spacing); removing either does not change success significantly.
  The exact state points upward (+14 episodes), but its interval includes
  zero. The other experiments keep the deployed settings and compare
  conditions under the same settings.
- **LDA-1B:** one real error in our Bridge wrapper (the 90° rotation),
  now corrected; it is not the cause of the 0% on Bridge, which stays
  unexplained. It does not touch LDA-1B's RoboCasa results.
- For all three models the evaluation tasks are rare in the training
  instructions (at most 1%); Eggplant's object pair never occurs.

Limits: mimic-video's data was not available, so its episodes and
instructions were not counted and its pipeline was checked from code only.
Instructions were checked for presence and object names, not for wording.
The offline checks use 300 episodes. The RoboCasa pipeline used for LDA-1B's
other experiments (the authors' data and checkpoint) was not audited. One
LDA-1B Bridge finetune with the corrected wrapper.
