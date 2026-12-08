# Point 5 — action-only model (Experiment 11)

**Point:** If compute permits, train an otherwise matched action-only
baseline with the same data and training budget. Compare it with a jointly
trained model both with and without its generation branch at inference.

## What was done

1. For each model, a model trained with forecasting is compared with a
   model trained only for actions on the same data with the same number of
   training steps:
   - F1-VLA: we finetuned the pretrained F1 checkpoint (before any Bridge
     training) on Bridge twice, 100k steps each, with the same data order
     and settings: once with the forecasting loss (weight 0.1, the deployed
     model) and once without it (weight 0).
   - mimic-video: here the forecast is learned in a separate stage (the
     video model is finetuned on Bridge videos) before the action decoder
     is trained on the frozen video model with the action loss only, so
     there is no joint loss to switch off. Leaving out the forecasting
     stage gives the action-only variant. The authors released this pair
     (decoder trained on the video model with and without the Bridge
     video finetune, same decoder settings); we evaluated both, nothing
     was trained by us.
   - LDA-1B: we finetuned the authors' general pretrained checkpoint
     (`LDA-pretrain`, not finetuned on RoboCasa) on the RoboCasa cup task
     twice, 100k steps each, with the same data order and settings:
     once on all four training objectives (actions, predicting the result
     of an action, inferring the action between two frames, forecasting
     the future image; the authors' recipe) and once on actions only.
     Extra control: actions only for 25k steps, because co-training gives
     the action objective about a quarter of the samples.
2. Each model trained with forecasting is run with its forecast on and
   off at inference:
   - F1-VLA: forecast on vs. the forecast positions removed (Experiment 1,
     `zero`);
   - mimic-video: the decoder cannot run without the video model; the
     closest to "forecast off" is reading the video model before its first
     denoising step, when the future part is still pure noise (k = 0,
     Experiment 9), against the deployed k = 1;
   - LDA-1B: our co-trained model with the forecast off (as the authors
     deploy their policy) and on.
3. Success is measured in closed loop on the same episodes as the deployed
   model (paired); one training run per variant.

## Results

Success with Wilson 95% CI; paired difference against the model trained
with forecasting in its deployed inference mode (F1-VLA and mimic-video:
forecast on; LDA-1B: forecast off), bootstrap 95% CI, exact McNemar.

- **F1-VLA** (288 episodes)
  - trained with forecasting, forecast on (deployed): 140/288 [43, 54]%;
  - trained with forecasting, forecast positions removed: 100/288
    [29, 40]%, −13.9 pp [−20.5, −7.6], p < 0.0001;
  - trained for actions only: 139/288 [43, 54]%, −0.3 pp [−6.6, +5.9],
    p = 1.0;
  - the forecast of the actions-only model is no longer a forecast: the
    future image is predicted as a grid of codes from a fixed vocabulary,
    and the share of codes that match the real future frame drops from
    31% to 2%;
  - removing the forecast positions costs the actions-only model as much
    as the deployed one: 101/288, −13.2 pp [−19.1, −7.3], although its
    forecast positions hold no forecast.
- **mimic-video** (96 episodes)
  - trained with forecasting, k = 1 (deployed): 46/96 [38, 58]%;
  - trained with forecasting, k = 0 (no denoising step): 43/96 [35, 55]%,
    −3.1 pp [−10.4, +3.1], p = 0.55;
  - without the forecasting stage: 1/96 [0, 6]%, −46.9 pp [−55.2, −38.5],
    p < 0.0001; the robot grasps the object in 11/96 episodes vs. 61/96.
- **LDA-1B** (RoboCasa, 150 episodes)
  - co-trained, forecast off: 24/150 [11, 23]%;
  - co-trained, forecast on: 28/150 [13, 26]%, +2.7 pp [−3.3, +8.7],
    p = 0.52;
  - actions only, 100k: 42/150 [21, 36]%, +12.0 pp [+4.0, +20.0], p = 0.008;
    against co-trained with forecast on +9.3 pp [+1.3, +18.0], p = 0.044;
  - actions only, 25k: 34/150 [17, 30]%, +6.7 pp [−1.3, +15.3], p = 0.16;
    against co-trained with forecast on +4.0 pp [−4.0, +12.0], p = 0.43;
    −5.3 pp [−13.3, +2.7] against 100k actions only, p = 0.26;
  - for reference, the authors' RoboCasa checkpoint (co-trained, more
    tasks and its own training length, so not matched): forecast off
    67/150 [37, 53]%, on 62/150 [34, 49]%, −3.3 pp [−12.7, +6.0], p = 0.58
    (Experiment 1).

## Figures

- `figures/fig_exp11_three_models.png`: task success (Wilson 95% CI) for
  all three models: the model trained with forecasting in its deployed
  inference mode (grey), the same model with its forecast switched off
  (on for LDA-1B), and the models trained without forecasting.

## Interpretation

- **F1-VLA: forecasting in the finetune does not help the policy.** The
  forecast is destroyed and success is unchanged. Experiment 1's drop when
  the forecast positions are removed is the same without forecasting, so
  it comes from a missing input of the usual form, not from lost forecast
  content.
- **mimic-video needs its forecasting stage, but not a generated
  forecast at inference**: k = 0 is as good as k = 1. The forecasting stage
  (Bridge video finetune) is also the only stage in which the video model
  sees Bridge images.
  Removing it removes forecasting and adaptation to Bridge images together,
  so this comparison cannot say which of the two the decoder needs.
- **LDA-1B: co-training with forecasting makes the policy worse at equal
  compute** (−12 pp). At an equal number of policy samples co-training is
  at most 1.3 pp better (upper end of the CI), so the forecasting
  objectives give the policy no measurable benefit per policy sample.
  Switching the forecast on at inference does not change this (28/150,
  still 9 pp below 100k action-only training).

Limits: one training run per variant (run-to-run training noise not
measured). F1-VLA: only the finetune is varied; both models inherit
forecasting from pretraining. mimic-video: k = 0 is our closest stand-in
for "forecast off" (the video model still runs once to see the current
frames). LDA-1B: both 100k runs are short of the
authors' checkpoint (67/150), and how much of the 12 pp comes from fewer
policy samples vs. the forecasting objectives themselves stays open.
