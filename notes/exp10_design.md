# Experiment 10 — object displacement: design (agreed 2026-12-08)

**Point 8:** Evaluate from perturbed starting states or after an unexpected
object displacement. Foresight may be especially useful when the robot must
adapt.

Agreed scope: start with the mid-episode displacement; perturbed starting
states later if needed. Prior work: mid-episode object displacement as a
robustness test, e.g. Diffusion Policy (Chi et al., 2023); here combined
with the paired protocol (Experiment 1) and forecast conditions from
Experiments 7 and 11.

## Question and test

Displacement alone measures robustness, not the role of the forecast. The
test is an interaction: the success difference "with forecast − without"
in displaced episodes against the same difference in undisplaced ones
(paired bootstrap over episodes of the difference of paired differences).

## Displacement

- The manipulated object (carrot, spoon, green cube, eggplant; RoboCasa:
  the cup) is moved by a fixed distance in the table plane, perpendicular
  to the line to the target (left on even episodes, right on odd), after a
  fixed number of control steps, before the grasp. Height and orientation
  kept, velocities zeroed; the next observation shows the moved object.
- Not moved if already grasped (recorded).
- Size and time chosen by a pilot with the deployed model: deployed success
  should drop clearly but not to zero.
- Logged per step: tool position, so the arm's direction after the
  displacement (toward the old or the new position) can be measured.

## "With / without forecast" per model (cleanest available)

- F1-VLA: model trained with vs without forecasting (Experiment 11 pair,
  140 vs 139 of 288 undisplaced). Inference-time removal is not clean
  (Experiment 11: the drop comes from the missing input).
- LDA-1B (RoboCasa): authors' checkpoint, forecast off (deployed) vs on
  (Experiment 1: 67 vs 62 of 150).
- mimic-video: k = 1 vs k = 0 (Experiments 9/11: 46 vs 43 of 96).

## Stale forecast (all three)

For the first 2 decisions from the displacement on, the model gets the
forecast of the last decision before it (made before the object moved);
afterwards fresh again. Run with and without displacement (the same
decisions stale in both), against the forecast-route control of
Experiments 6–7. If the action follows the forecast, the arm heads to the
old position during these decisions.

## Samples

F1-VLA 288 (4 tasks × 24 × seeds 0–2), LDA-1B 150 RoboCasa cup scenes,
mimic-video 96 (seed 0) or 288 if the seed check (seeds 1–2,
`mimic-video/eval/bridge/seed_check`) shows the policy works on other
seeds.

## Code

- F1-VLA: `eval/bridge/experiment10_displace/` (`displace.py`,
  `main_inference_displace.py`, `displace_closed_loop.slurm`).
- LDA-1B: `eval/robocasa/experiment10_displace/` (`displace_rc.py`, `run_client_displace.py`,
  `analyze_exp10.py`, `analyze_direction.py`); results in its README.
- mimic-video: to follow.
