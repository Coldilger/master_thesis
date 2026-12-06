# Point 4 — compute vs. performance (Experiment 9)

**Point:** Vary generation steps, prediction detail, and replanning
frequency. Plot task success against full inference latency.

Prior work: mimic-video's own denoising-depth analysis; F1-VLA's own
variation of forecast scales (F1 paper: 2 / 4 / 6 scales, one run, no
intervals).

## What was done

1. For each model, the knob that sets how much compute goes into the
   forecast was varied at inference, everything else kept as deployed:
   - F1-VLA: number of forecast scales (coarse-to-fine image tokens;
     deployed 4 of 10): 1 / 2 / 4 / 6. This is both more steps and more
     detail.
   - mimic-video: denoising depth of the video model, i.e. after how many of
     35 steps the decoder reads the forecast (deployed k = 1): 0 / 1 / 2 / 4
     / 8 / 16; and the replanning rate (planned actions executed per
     decision; deployed 5): 1 / 2 / 5 / 10.
   - LDA-1B: denoising steps of the forecast (deployed checkpoint: 4): 1 / 4
     / 16, and the authors' policy that does not forecast at all (0).
2. Success is measured in closed loop on the same episodes as the deployed
   setting (paired), latency as the median time per decision on one GPU
   type.
3. F1-VLA only: a different number of scales also shifts the position ids
   of the action tokens, which by itself can cost success (Experiment 1).
   Every count is therefore run twice: as is, and with the action tokens'
   positions matched to the deployed layout.

## Results

Success with Wilson 95% CI; paired difference against the deployed setting
(bootstrap 95% CI, exact McNemar).

- **F1-VLA** (288 episodes per condition; positions matched)
  - 1 scale (no forecast positions left at all): 143/288 [44, 55]%,
    +1.0 pp [−3.8, +5.9], p = 0.78; 173 ms;
  - 2 scales: 136/288 [42, 53]%, −1.4 pp [−5.9, +3.1], p = 0.65; 186 ms;
  - 4 scales (deployed): 140/288 [43, 54]%; 213 ms;
  - 6 scales: 143/288 [44, 55]%, +1.0 pp [−3.5, +5.6], p = 0.77; 239 ms;
  - with positions not matched the loss is at most −4.2 pp [−10.1, +1.7]
    (1 scale, p = 0.21).
- **mimic-video** (96 episodes per condition)
  - depth k = 0 / 1 (deployed) / 2 / 4: 43, 46, 47, 41 of 96 (all intervals
    within [33, 59]%; every paired difference contains 0); 0.8–3.0 s;
  - k = 8: 30/96 [23, 41]%, −16.7 pp [−26.0, −7.3], p = 0.014; 5.1 s;
  - k = 16: 9/96 [5, 17]%, −38.5 pp [−47.9, −29.2], p < 0.0001; 9.3 s;
  - k = 16 with the action averaged over 4 video seeds: 47/96 [39, 59]%,
    +1.0 pp [−10.4, +12.5] against k = 1, at about 4 × 9.3 s. So the drop at
    one seed comes from the decoder following one specific imagined future,
    and extra compute only gets back to what k = 1 gives in 1.4 s;
  - replanning: executing 10 planned actions instead of 5: 38/96 [30, 50]%,
    −8.3 pp [−17.7, +1.0], p = 0.15. Executing 1 or 2: 0/96, because the
    grasp command sits in later plan steps (not evidence against frequent
    replanning; replanning every step but executing plan step 5 gives
    17/96).
- **LDA-1B** (RoboCasa, 150 episodes per condition)
  - no forecast (authors' policy): 67/150 [37, 53]%; 257 ms;
  - forecast in 1 step: 57/150 [31, 46]%, −6.7 pp [−16.0, +2.0], p = 0.19;
    334 ms;
  - 4 steps: 62/150 [34, 49]%, −3.3 pp [−12.7, +6.0], p = 0.58; 430 ms;
  - 16 steps: 63/150 [34, 50]%, −2.7 pp [−12.0, +6.0], p = 0.68; 803 ms.

## Figures

- `figures/fig_exp9_three_models.png`: task success (Wilson 95% CI)
  against latency per decision for all three models (F1-VLA: forecast
  scales; mimic-video: denoising depth; LDA-1B: forecast steps; * =
  deployed).
- Replanning frequency for all three models: figure added when the F1-VLA
  and LDA-1B runs are in.

## Interpretation

- **More forecast compute buys no success in any model.** F1-VLA and LDA-1B
  are flat over a 1.4× and 3.1× range of latency; LDA-1B without any
  forecast is as good as with one, while the forecast adds 30–212% to the
  time per decision.
- **mimic-video gets worse with more compute.** Deeper forecasts commit to
  one specific imagined future (seeds disagree more, the forecast gets no
  closer to the real future) and the decoder follows it. The deployed
  shallowest setting is also the best one.

Limits: prediction detail is varied for F1-VLA only (for mimic-video
resolution and clip length are fixed by the decoder's training, for LDA-1B
by the checkpoint); one seed for mimic-video. Replanning frequency for
F1-VLA and LDA-1B: running (same episodes as above).
