# Point 5 — action-only model (Experiment 11)

**Point:** (advisor's exact wording)

Prior work: a matched action-only model is the standard control for
auxiliary objectives (Jaderberg et al., 2017). F1-VLA's own "No-Gen"
variant (F1 paper: Bridge 27.1% vs. 59.4%) also skips pretraining stages
and changes the input layout, so it is not matched; LDA-1B's authors
compare policy-only and co-trained models by held-out action error
(Sec. V-C, Fig. 10), not by task success.

## What was done

1. For each model, the training stage in which it learns to forecast was
   repeated without forecasting, everything else kept the same (data,
   data order, steps, optimiser, architecture):
   - F1-VLA: the Bridge finetune from the same pretrained checkpoint, 100k
     steps, with the forecasting loss weighted 0 instead of 0.1.
   - mimic-video: the authors' matched pair without the Bridge video
     finetune (generic Cosmos-Predict2 video model, action decoder trained
     on it with the same layer, learning rate, batch and iterations). The
     video model learns to forecast robot futures only in that finetune.
   - LDA-1B: two finetunes of LDA-pretrain on the RoboCasa cup task,
     100k micro-batches each: all four objectives (policy, forward and
     inverse dynamics, visual forecasting) vs. the policy only. Because
     co-training gives the policy about a quarter of the samples, a third
     run trains the policy only for 25k micro-batches (as many policy
     samples as the co-trained run).
2. Success is measured in closed loop on the same episodes as the
   deployed model (paired); one training run per variant.

## Results

Success with Wilson 95% CI; paired difference against the model trained
with forecasting (bootstrap 95% CI, exact McNemar).

- **F1-VLA** (288 episodes)
  - with forecasting loss (deployed): 140/288 [43, 54]%;
  - without: 139/288 [43, 54]%, −0.3 pp [−6.6, +5.9], p = 1.0 (44 episodes
    lost, 43 gained);
  - without the loss the forecast stops forecasting (token accuracy at the
    end of training 0.31 → 0.02, near chance); the action loss is the same
    (0.122 in both runs);
  - removing the forecast positions (Experiment 1, `zero`) costs the
    model trained without forecasting as much as the deployed one
    (−13.2 pp [−19.1, −7.3] vs. −13.9 pp [−20.5, −7.6]), although its
    forecast positions hold no forecast.
- **mimic-video** (96 episodes)
  - with the Bridge video finetune (deployed): 46/96 [38, 58]%;
  - without: 1/96 [0, 6]%, −46.9 pp [−55.2, −38.5], p < 0.0001 (45 lost,
    none gained); the robot grasps the object in 11/96 episodes vs. 61/96.
- **LDA-1B** (RoboCasa, 150 episodes, forecast off at inference as
  deployed)
  - co-trained with forecasting, 100k: 24/150 [11, 23]%;
  - policy only, 100k: 42/150 [21, 36]%, +12.0 pp [+4.0, +20.0] against
    co-trained, p = 0.008;
  - policy only, 25k (equal policy samples): 34/150 [17, 30]%, +6.7 pp
    [−1.3, +15.3] against co-trained, p = 0.16; −5.3 pp [−13.3, +2.7]
    against 100k policy only, p = 0.26.

## Figures

- `figures/fig_exp11_three_models.png`: task success (Wilson 95% CI) with
  and without forecasting in training for all three models (grey: with
  forecasting).

## Interpretation

- **F1-VLA: forecasting in the finetune does not help the policy.** The
  forecast is destroyed and success is unchanged. Experiment 1's drop when
  the forecast positions are removed is the same without forecasting, so
  it comes from a missing input of the usual form, not from lost forecast
  content.
- **mimic-video needs its Bridge video finetune**, but that finetune is
  also the only stage in which the video model sees Bridge images.
  Removing it removes forecasting and adaptation to Bridge images together,
  so this comparison cannot say which of the two the decoder needs.
- **LDA-1B: co-training with forecasting makes the policy worse at equal
  compute** (−12 pp). At an equal number of policy samples co-training is
  at most 1.3 pp better (upper end of the CI), so the forecasting
  objectives give the policy no measurable benefit per policy sample.

Limits: one training run per variant (run-to-run training noise not
measured). F1-VLA: only the finetune is varied; both models inherit
forecasting from pretraining. LDA-1B: both 100k runs are short of the
authors' checkpoint (67/150), and how much of the 12 pp comes from fewer
policy samples vs. the forecasting objectives themselves stays open.
