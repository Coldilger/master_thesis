# Does Foresight Drive Action? Testing Whether Inference-Time World Models Are Causally Used by Vision-Language-Action Policies (working title)

*Working draft. Chapters 4–6 hold the results as they land; the abstract,
the discussion (Chapter 7) and the conclusion (Chapter 8) are not yet
written in full. Numbers are copied from the experiment records in the
three model repositories (linked per section); where a result is under
re-check, the text says so.*

---

## Abstract

Several recent robot policies generate a prediction of the future — an
image, a video, or a latent forecast — before choosing an action. They
report better performance than action-only policies, but it is not clear
*why*. Either the policy actually reads its own forecast when it decides
what to do, or training to forecast simply teaches better internal
representations, and the forecast itself is unused at inference time.

This thesis separates these two explanations with one shared protocol
applied to three architecturally different models, F1-VLA, mimic-video and
LDA-1B, one from each class of a recent survey of world-action models. In
closed-loop simulation, on paired episodes, we remove or replace the
forecast (with other episodes', other tasks', mistimed or real future
ones), give the model a forecast made for a competing instruction, vary
how much compute goes into the forecast, and retrain without the
forecasting objective; probing and concept erasure examine what the
internal representation encodes.

*Headline finding (to be finalized):* no model shows that a future it
predicts itself is what makes its actions succeed, and the three depend
on their forecasts in different ways. F1-VLA reads the forecast's
positions but not their content: no replacement, not even the real
future, changes success (all within ±2.4 pp), a forecast made for another
instruction does not redirect the action, and a finetune without the
forecasting loss succeeds as often (139/288 vs. 140/288); the 14 pp cost
of deleting the forecast tokens comes from the missing input, since the
action-only model loses the same. mimic-video acts on its future tokens:
wrong or mistimed ones break the policy, its action follows the
instruction encoded in them, and it reads the motion they carry (real
next frames 44/96, a still future 1/96, control 46/96) — but these tokens
are also its main view of the scene, and the real future does no better
than its own forecast. LDA-1B's deployed policy does not forecast;
switching the forecast on adds 30–212% latency and no success, and
training with the forecasting objectives makes the policy worse at equal
compute (24/150 vs. 42/150). Removing a forecast, the usual evidence for
its use, overstates (F1-VLA) or confounds (mimic-video) its role.

---

## 1. Introduction

### 1.1 Motivation
Robot foundation models increasingly "imagine before they act". This is
expensive: generating a forecast can multiply the time per decision. If
the forecast is not actually used, that compute is wasted, and the claimed
benefit of world models is really a training-time effect.

### 1.2 Research question
**Does the world-model computation performed at inference time carry
causal weight for action selection — or is the benefit entirely a
training-time representational effect?**

### 1.3 Approach in one paragraph
Instead of comparing models by their final success rate, we intervene on
the forecast inside each model and watch how the actions change, in
closed-loop simulation. Causal claims come only from closed-loop success
(or from actions compared at identical states), never from offline
prediction error on training data, which memorization can explain.

### 1.4 Contributions
1. A shared, model-agnostic protocol for testing whether a policy uses
   its own foresight: five core experiments (Chapter 5) and seven
   follow-ups (Chapter 6), all on paired episodes with confidence
   intervals.
2. Its application to three models with different foresight mechanisms
   (image tokens, video-diffusion features, latent dynamics).
3. Evidence that "uses its world model" is not one property: the three
   models depend on foresight in qualitatively different ways.
4. Negative and methodological results recorded as findings, e.g. that
   LDA-1B's representation does not transfer across camera viewpoint.

### 1.5 Thesis outline
Chapter 2 reviews related work, Chapter 3 the three models, Chapter 4 the
shared protocol, Chapter 5 the results, Chapter 6 the follow-up
experiments, Chapter 7 discussion and limitations.

---

## 2. Background and Related Work

### 2.1 Vision-language-action policies
Policies that map camera images and a language instruction to robot
actions, usually built on a pretrained vision-language model. Key
reference point: π0 (Black et al., 2024), on which F1-VLA builds.

### 2.2 World models and foresight inside policies
The three models are chosen to cover the three classes of the taxonomy in
"World Action Models: A Survey" (Shen et al., 2026, arXiv:2606.20781),
which sorts methods by what they must generate at inference:
*Render-and-Decode* (the video backbone runs to pixel output before the
action — F1-VLA as described in its paper; in the released code it does not,
see below), *Latent-Only* (the inference path stops before pixel
decoding — mimic-video) and *Video-Generation-Free* (no video-generation
backbone on the predictive path; forecasting is learned in a feature latent
— LDA-1B). The survey argues the field is moving toward generating less of
the future while keeping what control needs; our Experiment 9 tests this
directly for mimic-video. In the released code F1-VLA does not render: the
image decoder is never called (`modeling_f1.py` L636 is commented out), the
action expert reads only the keys and values of the forecast tokens, and only
4 of the 10 scales are generated (finest grid 4×4, not the full 16×16 token
map an image needs; Section 3.1). In practice it therefore acts on a coarse
latent forecast, like mimic-video, and the two differ in the kind of latent
(discrete image tokens vs. video-diffusion features) rather than in whether
pixels are produced. *TODO: check each model's placement against the
survey's Tables 1–2.*

Models that predict future observations and condition actions on them:
F1-VLA (Lv et al., 2025, arXiv:2509.06951), mimic-video (Pai et al., 2025,
arXiv:2512.15692), LDA-1B (Lyu et al., 2026, arXiv:2602.12215). The papers
already contain versions of three of our experiments: mimic-video's oracle
case study (Sec. III; ground-truth future latents give near-perfect
success) and its sweep of the video flow time (Fig. 6; success peaks at the
noisiest setting), and F1-VLA's ablation table (2, 4 or 6 forecast scales
at inference; a No-Gen variant trained without the generation expert). They
are single runs on 24 episodes per task; our contribution is the paired
protocol and the tests that separate explanations (Sections 5–6).

### 2.3 Causal interventions on neural networks
Ablation and activation patching (Heimersheim & Nanda, 2024), interchange
interventions (Geiger et al., 2021), and the warning that zero-ablation can
push a network off its activation distribution.

### 2.4 Probing and concept erasure
Linear and nonlinear probes for what a representation encodes; LEACE
concept erasure (Belrose et al., 2023); amnesic probing (Elazar et al.,
2021) as the causal follow-up.

### 2.5 Evaluating robot policies in simulation
SimplerEnv (Li et al., 2024) for BridgeData V2 tasks (Walke et al., 2023);
RoboCasa (Nasiriany et al., 2024) for LDA-1B. Statistical reporting
following Agarwal et al. (2021).

*TODO: verify every citation against the published version and build the
bibliography.*

---

## 3. Models Under Study

One short section per model: what the forecast is, where it enters the
action decoder, and what "removing it" means mechanically.

### 3.1 F1-VLA
Three experts in one decoder-only transformer: understanding (image and
language), generation (next-scale VAR forecast of a future frame) and
action (flow matching), with attention flowing understanding → generation →
action only. The paper describes the forecast as decoded into a future
image that conditions the action. In the released code the image decoder
is not called: the action expert reads the keys and values of the forecast
positions in the shared cache. As the paper states, inference generates 4
of the 10 scales; of these, the tokens of scales 1–3 (14 tokens, finest
grid 3×3) reach the action expert and the scale-4 tokens are sampled but
not fed back. The generation block the action expert reads is 680 tokens of
history frames followed by 29 forecast positions. Finetuned by us on Bridge
(chunk size 4, 100k steps; 48.6% against the paper's 59.4%).

### 3.2 mimic-video
A video-diffusion backbone (Cosmos-Predict2) is partially denoised; hidden
activations from one layer (`crossattn_emb`) condition a flow-matching
action decoder through cross-attention. The paper calls the decoder an
inverse dynamics model. It is trained on activations computed from the
*ground-truth* future video noised to a random flow time, and is told that
flow time. Operating point: one denoising step (`stop=1`). Our baseline
reproduces the paper's SIMPLER-Bridge result (47.9% vs. 46.9%).

### 3.3 LDA-1B
One MM-DiT co-trained on four tasks — policy, forward dynamics, inverse
dynamics and visual forecasting in DINO latent space — selected by a task
embedding. The authors' inference uses the policy task only, with a
register token in the future-state slot. Our "forecast on" condition is our
own composition of two trained tasks: the visual-forecasting output is fed
to the inverse-dynamics task, which in training only ever saw the real
future frame. Pretraining data is mostly egocentric (the paper names this
as a limitation) but includes Open X-Embodiment. Our Bridge finetunes
reached 0%, cause not established (Section 5.6); experiments run on the
authors' RoboCasa checkpoint (67/150 = 44.7% on our seeded scenes).

---

## 4. Shared Experimental Protocol

### 4.1 Benchmarks and tasks
SimplerEnv-Bridge, four tasks × 24 episodes: F1-VLA with three seeds
(288 episodes), mimic-video with the authors' fixed seed (96). That seed
fixes one starting noise for the whole run, so every mimic-video result is
conditional on one noise sample; with seeds 1 and 2 the deployed policy gives
25/96 and 1/96 instead of 46/96, and the difference comes from the action
decoder's noise, not the video model's (Section 7.3). RoboCasa-GR1
tabletop, the cup-to-drawer task, 150 seeded scenes (LDA-1B).

### 4.2 The five experiments
1. **Ablation** — remove or replace the forecast; measure closed-loop
   success.
2. **Oracle injection** — feed the true future through the model's own
   pipeline; compare the resulting actions.
3. **Cost per decision** — latency with and without the forecast.
4. **Representation probing** — can current and future end-effector pose
   be decoded from a frozen hidden state?
5. **Concept erasure** — erase episode identity (LEACE); does pose become
   decodable?

### 4.3 What counts as evidence
Closed-loop success, or actions compared at identical states. Offline
prediction error on training episodes is not used anywhere (no held-out
split, memorization-confounded).

### 4.4 Statistics (shared rule for all experiments)
Every condition runs on the same task instances and simulator seeds as
its baseline. For RoboCasa this required seeding the scene of every
episode ourselves: the published evaluation client leaves it random. We report successes out of total trials, paired differences
between conditions, and confidence intervals (Agarwal et al., 2021). Small
gaps such as 48.6% vs 50.0% are only interpreted if the interval excludes
zero. Experiment 1 was rerun under this rule for all three models, and
every later closed-loop experiment follows it.

### 4.5 Reporting by task type (shared rule)
Results are reported per task and per task type, not only as an average.
Task types are defined by what success requires:
- **reaching:** bringing the hand to a target is enough; no object is
  moved;
- **contact-rich:** besides grasping and releasing an object, success needs
  sustained contact or force on it (pushing, closing a door or drawer,
  inserting);
- **long-horizon:** two or more subgoals in sequence, each of which is
  checked.

The comparison is made within the task samples every experiment uses, not
on tasks drawn for it. By these definitions both samples hold one type
only. The four SimplerEnv-Bridge tasks are short, single-stage
pick-and-place: stacking needs a more precise placement but no contact
beyond the grasp, and Eggplant has more steps (120 instead of 60) because of
its other scene, not more subgoals. LDA-1B's RoboCasa-GR1 scene (cup into
drawer, then close it) is a single place-and-close task, long-horizon and
contact-rich at once. No sample has a reaching task. A comparison by type is
therefore not possible here; for F1-VLA and mimic-video results are split
by task and tested for a difference between tasks, and for LDA-1B, with one
task, no split exists.

As a supplementary check outside the shared samples, LDA-1B's Experiment 1
was repeated on five more of the 24 tasks its checkpoint was trained on,
chosen to cover both groups present there (place-and-close and single-stage
pick-and-place). These tasks are used in no other experiment.

---

## 5. Results

### 5.1 Experiment 1 — Ablation
- **F1-VLA:** removing the foresight tokens lowers success from 140/288
  (48.6%) to 100/288 (34.7%): −13.9 pp, paired 95% CI [−20.1, −7.3]. A
  foresight from a wrong episode gives 144/288 (50.0%): +1.4 pp [−3.1,
  +5.9], indistinguishable from baseline, and only 44 of 288 paired
  episodes change outcome. Replacing the foresight with its task average
  — same length, positions and masks, no episode content — gives 139/288
  (−0.3 pp [−4.5, +3.8]), so the removal cost comes from the unseen,
  shorter sequence, not from lost information. The model does not use the
  content of its foresight at inference: it needs the slot filled, not
  informative. Internal diagnostics (1800 replans on identical inputs)
  explain both halves. Removal also shifts the action tokens' position
  ids by ~709, a layout never seen in training. And the action queries
  put only 1.6% of their attention on the 29 forecast positions (28% goes
  to the 680 encoded history-frame positions of the same block, 49% to
  the understanding block), and their output barely depends on what the
  block contains: the wrong-episode replacement changes the forecast
  positions' values by 15% and the action by 0.3%; the task-average
  replacement changes the forecast positions by 27% and the history
  positions by 38%, and the action by 0.9%. Note that removal and the
  task average act on the whole generation block — encoded history frames
  and forecast together — so the invariance holds for both parts.
- **mimic-video:** every intervention on the forecast gives 0% (baseline
  46/96 = 47.9%, rerun on identical episodes). A sanity check requested by
  the advisor shows that plain zeroing is not clean evidence: it makes all
  context tokens identical, cross-attention uniform, and the decoder's
  rotations invalid — the computation breaks. But controls that keep the
  decoder on its normal activation range collapse just as completely:
  the task-average forecast (0/96; the robot barely moves), a
  coherent clip from another episode, and the original per-step shuffle
  (both 0/96, paired difference −47.9 pp, 95% CI [−56.2, −39.6]). Under
  the shuffles the robot moves normally but never touches the correct
  object. Reusing the episode's own first forecast for the whole episode
  also fails (0/96), though it is the only intervention that still
  reaches the correct object sometimes (12/96). But the context these
  interventions replace is the decoder's only view of the scene and the
  task, so they remove perception together with the forecast. A follow-up
  test (16 real Bridge clips, open loop) shows the two cannot be separated
  at the deployed operating point (`stop=1`, sigma 68 of 80): the decoder
  reads almost everything from the 14 future frames' tokens (dropping the
  observed frames' tokens changes the action by 5%), and those tokens start
  from input-independent noise, so what they carry is the video model's
  processed view of the observed frames and the prompt. Every way of
  removing the future — dropping it after the video model, running the
  video model on the observed frames only, or swapping in the average
  future — gives a near-static policy (translation 0.004–0.027 vs 0.069).
  Conclusion: mimic-video's decoder depends on the video model's context,
  but Experiment 1 cannot show that it uses *predicted future* content;
  that question moves to Experiment 9 (how far the forecast is generated).
- **LDA-1B:** turning the dormant forecast *on* gives 62/150 vs 67/150
  for the baseline on identical scenes (−3.3 pp, 95% CI [−12.7, +6.0],
  p = 0.58): no measurable effect. The original 44% vs 48% compared
  different random scenes, because the authors' RoboCasa client never
  seeded its environment; the rerun fixes the scenes per episode.
  Internal diagnostics (180 decisions on identical states) show the
  world-model-on path runs correctly — expected shapes, no attention
  masks, the forecast in the same range as a real next frame (cosine
  0.88) and contributing ~29% of the merged observation tokens. *Corrected
  2026-12-01:* the earlier figures (0.06–0.29%, against 133% between
  consecutive decisions) were taken over 138 output dimensions, 109 of which
  are unused padding holding the initial noise. On the 12 executed steps ×
  29 used dimensions, replacing the forecast changes the action by a median
  of 0.11–0.14% (oracle, zeros, noise, another episode's forecast; own
  forecast vs placeholder 0.14%), but by tens of percent in single decisions
  (maximum 5.9–48%); consecutive decisions differ by a median of 1.0%. The
  whole-image swap changes it by a mean of 11–20%, and replacing the current
  frame's tokens at the forecast's input by zeros by a mean of 1.8% (median
  0.7%). So the head reacts little to this input in the typical decision;
  that the rare large changes do not matter is not shown — Experiment 7
  finds that a real current or previous frame in this slot costs 18–20 pp.

  *Supplementary: five more trained tasks (Section 4.5).* Outside the
  shared sample, the same comparison on five more trained tasks (50 paired
  scenes each), giving three of each group:

  | task | type | no forecast | forecast on | paired diff [95% CI] | McNemar p (Holm) |
  |---|---|---|---|---|---|
  | Cup → drawer | place-and-close | 67/150 | 62/150 | −3.3 pp [−12.7, +6.0] | 0.58 (1.00) |
  | Potato → microwave | place-and-close | 19/50 | 22/50 | +6.0 pp [−8.0, +22.0] | 0.61 (1.00) |
  | Bottle → cabinet | place-and-close | 37/50 | 31/50 | −12.0 pp [−24.0, 0.0] | 0.11 (0.66) |
  | Plate → bowl | pick-and-place | 26/50 | 25/50 | −2.0 pp [−20.0, +16.0] | 1.00 (1.00) |
  | Tray → pot | pick-and-place | 19/50 | 21/50 | +4.0 pp [−10.0, +18.0] | 0.79 (1.00) |
  | Cutting board → basket | pick-and-place | 30/50 | 27/50 | −6.0 pp [−26.0, +14.0] | 0.70 (1.00) |

  Per type, weighting the three tasks equally: place-and-close −3.1 pp
  [−10.2, +4.0] (250 pairs), pick-and-place −1.3 pp [−11.3, +8.7] (150
  pairs); the difference between the types is −1.8 pp [−14.2, +10.4]. The
  forecast has no measurable effect on any task or type, although the
  tasks' base success differs (38–74%). With 50 pairs a task, only large
  per-task effects (above ~15 pp) would be detected, three tasks per
  type do not represent the type as a whole, and the result belongs to this
  extra sample, not to the cup scene used everywhere else.

*By task, SimplerEnv-Bridge (Section 4.5).* For F1-VLA and mimic-video every
key condition of Experiments 1 and 6–11 was split into the four tasks
(pairs: task × seed × episode, 72 per task for F1-VLA, 24 for mimic-video)
and tested for a difference between tasks (exact permutation test on the
discordant pairs). No effect differs significantly between tasks (F1-VLA:
heterogeneity p ≥ 0.12 over 11 conditions; mimic-video: p ≥ 0.056,
uncorrected, over 17). F1-VLA's zero costs most on Stack (29 → 10 of 72,
−26.4 pp [−38.9, −13.9]) against −6.9 to −13.9 pp elsewhere (p = 0.24
for the difference); all other F1-VLA conditions stay within ±8.3 pp of
their reference on every task, except the action-only finetune (Carrot
+9.7, Stack −12.5 pp, p = 0.12). Every mimic-video condition that collapses
the policy does so on all four tasks (0–1 of 24 each); a forecast taken from
another Eggplant episode still succeeds on Eggplant (18/24 vs 21/24) while
the same swap gives 0/24 on the other three tasks (p = 0.056). Tables:
`eval/bridge/point10_by_task/` in both repositories.

![Experiment 1, all three models](slides/fig/q1_exp1.png)

*Figure: Experiment 1. Closed-loop success after removing or replacing the forecast. Grey: control, with a dashed line at its level; Wilson 95% intervals; above each bar its success and the paired difference to the control, or n.s.; faded bars are not significant. mimic-video's per-step shuffle and frozen first context (both 0/96) are in `figures/fig_exp1_ablation.png`.*

### 5.2 Experiment 2 — Oracle injection
- **F1-VLA** *(recomputed 2026-12-01 with matched observation and noise, 288
  episodes, 5400 decisions)*: the real frame 3 steps ahead changes the action
  by 0.3% of its norm, exactly like another sample of the model's own forecast,
  the current frame or another episode's frame (0.3% each, medians 0.2%;
  paired differences within ±0.03 pp); another action start noise changes it by
  79%. In a typical decision the content of the forecast positions does not
  change the action (tail up to 44%).
- **mimic-video** *(recomputed 2026-12-01 with matched observation, state and
  seeds, 96 episodes, 1440 decisions)*: the real future changes the action by
  10.4% of its norm (95% CI 9.4–11.7), against 8.4% for another sample of the
  model's own forecast, 13.7% for another episode's future, 26.4% for the
  current frame repeated (43.1% where all 56 real future frames exist) and
  26.1% for another decoder noise. Paired, oracle − own resample is +2.0 pp
  [+1.2, +3.0] (the oracle context is built differently from the sampler's,
  and that difference was not measured separately) and oracle − static −16.0
  pp [−17.3, −14.7]: here the content of the future tokens does move the
  action, but these tokens also carry what the model saw.

*Closed loop (run together with Experiment 7, same paired episodes and
control).* Driving the robot with the real future at the trained horizon in
place of the forecast does not raise success for any model: F1-VLA 123/288
against 124/288 (the frame 3 steps ahead); mimic-video 44/96 against 46/96
(−2.1 pp [−10.4, +6.2], p = 0.82; the true next 56 frames through the
training construction); LDA-1B 52/150 against 62/150 (−6.7 pp [−14.0, +0.7],
p = 0.12; the frame 16 steps ahead, forecast-on mode). The true future is no
better than the model's own forecast.
- **LDA-1B: withdrawn 2026-12-01.** The reported 0.90 vs 0.75 L1 (oracle and
  forecast actions against a zero-action baseline, "far from each other")
  averages over all 138 output dimensions, 109 of them padding noise drawn
  anew for every call: two independent draws differ by 1.13 on average and one
  draw from zero by 0.80, which gives 0.89 and 0.63 for the padding alone.
  They are not a measurement of the policy. *Recomputed on the executed 12 x 29
  dimensions with matched noise (150 scenes, 8850 decisions, 2026-12-01):* the
  real frame 16 steps ahead changes the action by 0.29% (95% CI 0.25–0.33) of
  its norm, the model's own forecast by 0.22%, the current frame by 0.65%,
  another episode's future by 0.50%, and another action noise draw by 1.58%
  (medians 0.13–0.15%, policy2 0.90%). In a typical decision the content of the
  slot does not matter more than noise; the tail is larger (up to 47–113%).

![Experiment 2. Change of the action when the model is given the real future, next to a reference size for each model (actions compared at identical states, never to dataset actions).](figures/fig_exp2_oracle.png)

*Figure: Experiment 2. Change of the action when the forecast is replaced (filled dot and number: mean; open dot: median; line: 95% CI). Same observation and action noise; log scale. The size is relative to each model's own action representation, so panels are not compared with each other. LDA-1B is measured against its deployed mode without a forecast.*

### 5.3 Experiment 3 — Cost per decision
F1-VLA 215.7 ms median per control step; mimic-video 1060 ms per decision
at `stop=1` (~4–5× F1/LDA); LDA-1B 254.7 ms, rising to 428.2 ms (+68%)
with the forecast turned on.

![Experiment 3. Median latency of one decision.](figures/fig_exp3_cost.png)

*Figure: Experiment 3. Median latency of one decision.*

### 5.4 Experiment 4 — Representation probing
With the corrected linear probe (intercept, episode-grouped CV; below),
cross-fitted so that every episode is held out once (4 folds by episode, 5
repeats, 95% CI by bootstrap over episodes; `probe_ci.py`), F1-VLA's
features carry little of the current pose (+5.0% over a constant predictor
[−0.1, +9.6]), mimic-video's none (−0.1% [−4.9, +3.9]), and neither carries
the future pose change (0.0% [−0.2, +0.2] and 0.0% [−0.2, +0.3]). LDA-1B's
carry both (+86.3% [+82.8, +88.8] and +70.1% [+64.8, +74.3]; 48 episodes),
and the true current pose alone predicts the future change almost as well
(+68.9% [+60.2, +75.8]); most of its future readout follows from the current
pose, with a small remainder (§5.5). On the first 16 episodes the values were
+79.3%, +56.8% and +65.7%. The single-split numbers reported first (F1-VLA +12.3%,
mimic-video +2.9%, LDA-1B +81.7% / +58.7%) came from one favourable split of
the episodes and are superseded by these.

*Flaw in the ridge probe, tested for all three models (2026-12-14).* The ridge probe
has no intercept, its features are standardised on the train split and its
targets are not centred, so its predictions have mean zero on the train split
and it cannot output the targets' mean. On re-extracted F1-VLA features the
original probe reproduces the old numbers (current pose −254% on 40 episodes ×
10 frames, −144% on 1000 × 1); adding the intercept and grouping the
cross-validation folds by episode gives +12.3% and +7.2% for the current pose
and −0.9% and +0.1% for the future delta. So the large negative gains were an
artefact of the probe. The F1-VLA conclusion does not change (nothing of the
future delta is decodable), but it now reads "the pooled features carry a
little of the current pose and none of the future", which is a weaker readout
than the old figure suggested. LDA-1B rerun (2026-12-14, 16 new live episodes): the
original probe again gives −254% for the current pose and +48.5% for the
future delta; with the intercept and episode-grouped CV, +81.7% and +58.7%. So
LDA-1B's features carry current and future pose linearly too, and the earlier
"only nonlinearly" reading was an artefact. mimic-video rerun (same 40 × 10
features, original reproduced exactly at −251.4%): +2.9% for the current pose
and −0.2% for the future delta ([details](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment4_probing/README.md)).

![Experiment 4. Gain of the corrected linear pose probe over a constant predictor on held-out episodes; near zero means the pose cannot be read.](figures/fig_exp4_probing.png)

*Figure: Experiment 4. Gain of the corrected linear pose probe (intercept, episode-grouped CV) over a constant predictor on held-out episodes; near zero means the pose cannot be read. Hatched bars: the same probe fed the robot's true current pose instead of hidden states, predicting the future change (how much of the next movement follows from where the arm is now).*

### 5.5 Experiment 5 — Concept erasure
Rerun on 2026-12-15 with the corrected probe of §5.4 (the earlier pose numbers
were measured with the flawed probe). LEACE (Belrose et al., 2023) is fit on
the train split only; gains over the constant on held-out episodes, current /
future pose change.

| | F1-VLA | mimic-video | LDA-1B |
|---|---|---|---|
| before erasure | +12.3% / −0.9% | +2.9% / −0.2% | +81.7% / +58.7% |
| episode identity erased (id accuracy) | −1.1% / −0.4% (1.00 → 0.01) | −6.7% / +0.2% (1.00 → 0.05) | +71.3% / +55.6% (0.98 → 0.57) |
| current pose erased | 0.0% / −1.8% | 0.0% / −0.3% | 0.0% / −0.1% |
| random subspace of the same rank erased (5 draws, mean) | +10.1% / −0.7% | −2.9% / −0.2% | +21.6% / −9.7% |
| future from the true current pose alone | +2.6% | +2.1% | +66.3% |
| future beyond its linear prediction from the true current pose, from the features | −1.1% | −0.1% | +3.0% |

F1-VLA's small current-pose signal goes with episode identity; mimic-video's
is at noise level; neither carries future information. In LDA-1B the pose is
not a by-product of scene identity, and erasing the current pose removes the
future readout, but erasing a random subspace of the same size (116 of 5120
dimensions, 600 samples) also damages it, so the erasure alone is not
decisive. The residual test is: the true current pose predicts the future
change better (+66%) than the features (+59%), and what it leaves unexplained
is barely readable from the features (+3%, one split). LDA-1B's hidden state
therefore mostly encodes where the body is, from which the next movement
follows; on 48 episodes a small remainder beyond the pose appears (below). On Bridge even the true
current pose predicts the future change by only 2-3%, so for F1-VLA and
mimic-video this target leaves little room to show future information.

With intervals (cross-fitted as in §5.4), conditional probing with the
linear probe gives F1-VLA −0.5 points [−1.9, +1.2], mimic-video −0.5
[−1.8, +1.1]: adding the features to the true current pose does not help
(residual version F1-VLA +0.3 [−0.1, +0.6], mimic-video +0.1 [−0.2, +0.4]).
For LDA-1B the answer depends on the sample size. On 16 episodes the
features made the prediction worse (−5.3 [−10.1, −1.2]; residual +1.2
[+0.5, +2.3]): too few episodes to fit 5120 inputs. On 48 episodes (32 more
live RoboCasa episodes, scene seeds 7016–7047) they add a small, significant
amount: +4.0 points [+0.4, +8.5], residual +10.0% [+7.3, +13.3]. So LDA-1B's
hidden state holds a little information about the next movement beyond the
current pose. What it is has not been tested: the model sees a short frame
history, so the remainder may be the recent motion (velocity) rather than a
forecast. The direct test is to condition on the current and the previous
pose as well.

A nonlinear probe gave the same answer as the linear one at the same sample size (LDA-1B: the first 16 episodes; `mlp_probes.py`; two-layer MLP,
weight decay and epochs chosen by episode-grouped cross-validation on the
training episodes, 3 initialisation seeds). In conditional probing (Hewitt et
al., 2021), adding the features to the true current pose lowers the
future-change gain in every model (F1-VLA −4.4, mimic-video −8.3, LDA-1B −5.2
points): the features add nothing beyond the pose, only more inputs to
overfit. LDA-1B's MLP reads the future change better than ridge (+73% vs
+59%), but the true current pose through the same MLP reaches +80%. F1-VLA's
MLP matches its linear probe (+11% vs +12% current pose); mimic-video's falls
below the constant predictor.

*Other F1-VLA hidden states (2026-12-16).* To check that the F1-VLA null is
not caused by the readout (30 forecast tokens compressed to 32 random
directions each), the same 400 frames were re-extracted with the forecast
tokens uncompressed (30 × 1024) and with the action expert's output at the
action-chunk positions (first and last of the 10 denoising steps), and
probed with the same cross-fitted probe. The full forecast tokens give the
same null: future change +0.2% [−0.2, +0.6], conditional −0.3 points
[−1.9, +1.4]. The action expert's hidden state does predict the next five
steps of motion beyond the true current pose (conditional +29.1 points
[+24.8, +33.3] at the first denoising step, +24.9 [+20.5, +29.1] at the
last). This is a positive control, not evidence of foresight use: the action
expert receives the robot state as input and its output is the action chunk
for exactly these steps. It shows that the probe finds future-motion
information where F1-VLA has it, and that this information is not readable
from the forecast tokens the action expert attends to
([details](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment5_erasure/README.md)).

### 5.6 LDA-1B and camera viewpoint
Swapping RoboCasa's egocentric camera for a third-person one drops success
from 48% to 0/50, with a self-occlusion caveat. This shows that a
checkpoint finetuned on egocentric frames does not work zero-shot from
another viewpoint; it does not explain the Bridge 0%, where the model was
finetuned on third-person frames and had seen such data in pretraining.
The cause of the Bridge result is not established (viewpoint and
pretraining, or a data-pipeline difference). Experiment 12 found an
orientation-convention bug in our LDA-1B Bridge wrapper; fixing it leaves
success at 0/288, so it is not the cause (§6.7).

![LDA-1B on RoboCasa with its training (egocentric) camera and with a third-person camera.](figures/fig_lda_camera_viewpoint.png)

*Figure: LDA-1B on RoboCasa with its training (egocentric) camera and with a third-person camera.*

*Sources: `eval/bridge/EXPERIMENTS.md` and `experiment*/README.md` in each
repository; `LDA-1B/eval/robocasa/RESULTS.md`.*

---

## 6. New Experiments (from the advisor's list)

Follow-ups that ask a new question get their own experiment number.
Status 2026-12-13: all done for the three models except Experiment 10
(in progress). The
ablation sanity check stays part of Experiment 1, and paired statistics
and per-task reporting are shared rules (Sections 4.4–4.5).

### 6.1 Experiment 6 — Graded foresight replacement
Replace the native forecast with one from the same task and scene, a
different task in the same scene, or an unrelated scene. Compare actions
at identical saved states, then run the most informative conditions in
closed loop. Extends Experiment 1's shuffle into a scale of "how wrong";
method: interchange interventions (Geiger et al., 2021).

*F1-VLA (2026-11-25, `F1-VLA/eval/bridge/experiment6_7_swap`).* The
forecast tokens that reach the action expert are replaced in the closed
loop (4 tasks × 24 episodes × 3 seeds), each condition paired with a
control that feeds back F1's own tokens through the same hook. A forecast
from another episode of the same task gives 131/288 against 124/288
(+2.4 pp [−2.1, +6.9]), one from another task on the same table 78/216
against 73/216, one from the other scene 125/288 (+0.3 pp); none is
significant. At a single decision a replaced forecast changes the action
as much as resampling F1's own forecast (0.004 in normalised units, 0.2%
of the action's size); only the other-scene forecast exceeds that floor,
by 15%. F1-VLA's action expert reads the forecast positions but not
their content.

*LDA-1B (2026-11-30, `LDA-1B/eval/robocasa/experiment6_7_swap`).*
The deployed policy never reads a forecast, so the replacement runs in the
world-model-on mode of Experiments 1 and 8, where the inverse-dynamics task
acts on `video_gen()`'s latent forecast of the frame 16 steps ahead. Same
design as for F1-VLA on the 150 paired RoboCasa episodes: the own forecast
of another scene of the set (same task), Experiment 8's forecast under
another instruction in the same scene (another task, same scene: each
RoboCasa episode is its own kitchen, so this is the only possible donor of
this kind; it is Experiment 8's run, reused, not repeated), and the
forecast of another trained task in another scene (milk to microwave),
each paired with a control that feeds back the own forecast. Future donors are simulated in a second environment put into the
main one's exact state (checked to be bit-identical over 96 steps).
Result (150 pairs, control 62/150): same task, another scene 56 (-4.0 pp
[-10.7, +2.7], p = 0.36); same scene, another instruction (Experiment 8's run) 62
(+0.0 pp [-8.7, +8.7]); another task and scene 57 (-3.3 pp [-10.7, +4.0],
p = 0.49). No significant effect; losses up to ~11 pp are not excluded.
In a single decision these donors change the action about twice as much as
resampling the own forecast.

*mimic-video (2026-12-02, `mimic-video/eval/bridge/experiment6_7_swap`).*
Only the 16,800 future tokens of the decoder's context are replaced; the
observed tokens, state, instruction and decoder seed stay the decision's own.
Donors use the same start noise, so they differ by content. 4 tasks × 24
episodes, paired with a control that feeds back the own tokens (46/96, the
same outcome as the deployed policy in every episode). Another episode of the
same task: 18/96 (−29.2 pp [−38.5, −19.8], Holm p = 7e-07); another task on the
same table: 8/72 against 25/72 (−23.6 pp, Holm p = 4e-04); the other scene:
0/96 (−47.9 pp). Unlike F1-VLA and LDA-1B, every wrong forecast breaks the
policy. The donors' tokens also carry what the donor saw, so this alone does
not separate forecast from perception (6.2 has the cleaner pair).

![Experiment 6, all three models](slides/fig/q2_exp6.png)

*Figure: Experiment 6. Closed-loop success when the forecast comes from another episode, task or scene, and (last bar, Experiment 2's oracle in closed loop) when it is the real future at the trained horizon; the control feeds back the decision's own forecast. Grey: control, with a dashed line at its level; Wilson 95% intervals; above each bar its success and the paired difference to the control, or n.s.; faded bars are not significant. Black tick: control of the 3-task subset.*

### 6.2 Experiment 7 — Horizon-shifted foresight
Inject futures predicted for earlier or later horizons than the action
branch expects: does the *timing* of the predicted event matter?

*F1-VLA (2026-11-25, "later" conditions rerun 2026-11-28; same runs as
6.1).* F1's own forecast from 1–2 decisions earlier or later, and the real
camera frame from 4 steps before to 16 steps after the current one,
including the trained horizon t+3 (the oracle condition, reported with Experiment 2 in §5.2), all stay
within ±1.7 pp of the control (119–129/288, all p ≥ 0.50). Timing does not
matter, and neither does knowing the real future. The "later" conditions
simulate the future in a separate copy of the environment that replays the
episode's actions. In the first runs this copy was reused across episodes
and drifted from the main one at most Eggplant and Spoon decisions; the
rerun builds a fresh copy for every look ahead and matches the main
environment exactly at all 32,400 such decisions. The first runs gave the
same result.

*LDA-1B (2026-11-30, same runs as 6.1).* Own forecast 1–2
decisions (12–24 steps) earlier or later; the real frame 12 steps before,
now, and 4, 16 (the trained horizon, an oracle), 48 and 96 steps ahead,
encoded by the action head's own DINOv3 as in Experiment 2.
Own forecasts 2 / 1 decisions earlier and 1 / 2 later: 66 / 57 / 56 / 59 of
150 (control 62; +2.7 to -4.0 pp, p >= 0.42). Real frames: t-12 32 (-20.0 pp
[-29.3, -10.7], Holm p = 0.00095), t 35 (-18.0 pp [-26.0, -10.0], Holm
p = 0.0012), t+4 49 (-8.7 pp, p = 0.060), t+16 (oracle) 52 (-6.7 pp
[-14.0, +0.7], p = 0.12), t+48 52 (-6.7 pp, p = 0.13), t+96 57 (-3.3 pp,
p = 0.59). Unlike F1-VLA, the slot's content can matter for this mode: a real
past or current frame in place of the forecast costs ~20 pp. The true future
does not help. Feeding an encoded frame instead of forecast tokens is not the
cause (same actions to 9e-6 on 180 decisions) and the arm's path is not
shorter, so the reason was tested in closed loop by executing the `real:0` action only
in some dimensions (150 scenes each): hand dims only 59/150 (-2.0 pp vs control
[-6.7, +3.3], p = 0.61), arm + waist dims only 30/150 (-21.3 pp [-30.0, -13.3],
Holm p = 1.3e-05; vs the full real-frame action -3.3 pp, p = 0.18). The loss sits
in the arm + waist part, although the hand carries 98% of the action distance.
Why the arm/waist command is worse is not shown.

*mimic-video (2026-12-02, same runs as 6.1).* Own future tokens from 2 / 1
decisions earlier and 1 / 2 later (5 steps per decision): 1 / 13 / 13 / 0 of 96
(control 46; −34 to −48 pp, all Holm p ≤ 5e-07). Future tokens built from real
video with the training construction: the current frame repeated (no motion)
1/96 (−46.9 pp), the true next 56 frames 44/96 (−2.1 pp [−10.4, +6.2],
p = 0.82). The last pair has the same construction and the same observed
tokens and differs only in the motion of the future, so the decoder reads
the motion in the future tokens, and it has to match the episode's actual next
moments: one decision off costs about a third of the successes. The real
future does not do better than the model's own forecast. (A still video is
unusual input; seed 0 only.)

![Experiment 7, all three models](slides/fig/q3_exp7.png)

*Figure: Experiment 7. Closed-loop success with the model's own forecast from 1–2 decisions earlier (−) or later (+), and the real current frame (no motion); the oracle (real future) is in the Experiment 6 figure. Grey: control, with a dashed line at its level; Wilson 95% intervals; above each bar its success and the paired difference to the control, or n.s.; faded bars are not significant. Every real-frame offset is in `figures/fig_exp7_three_models.png`.*

### 6.3 Experiment 8 — Instruction–foresight conflict
Keep the observation, change the instruction, compare futures and actions;
then swap the futures between instructions. Does the action follow the
goal, the foresight, or both? (Cue-conflict design, Geirhos et al., 2019;
the swap is an interchange intervention, Geiger et al., 2021.)

*F1-VLA, single decisions (1785 replanning decisions, 4 tasks).* The
instruction reaches the action expert directly (language tokens in the
understanding block) and through the forecast (the generation block is
produced while attending to the language). On the same observation, the
same forecast sampling seed and the same action start noise, the policy is
run under the scene's instruction A and under an instruction B, and the
action is decoded again from every combination of "understanding block of
one run, generation block of the other". B is either the mirrored
instruction (the two objects swapped, e.g. "stack the yellow block on the
green block"; same token count, so no position shifts) or the instruction
of another task.

- *The instruction changes the forecast less than resampling does.* A
  different instruction changes 11–22% of the 30 forecast tokens; a
  different sampling seed under the same instruction changes 67–74%.
- *The action follows the instruction it reads directly.* Changing the
  instruction everywhere moves the action chunk by 1.0–2.0 (mean L2 per
  step, normalised units). Putting the generation block of the other
  instruction under an unchanged understanding block moves it by
  0.004–0.010, and swapping only the 29 forecast positions by 0.003–0.006
  — the size of the change caused by a re-drawn forecast under the same
  instruction (0.003–0.005). The share of the way the action moves towards
  the forecast's instruction is 0.01–0.02 in all 16 instruction pairs, in
  both directions.
- *Layout confirmed from data.* Two sampling seeds never differ before
  position 984 of 1013: the generation block is 680 history positions
  followed by 29 forecast positions.

*F1-VLA, closed loop (mirrored instruction, 96 episodes per combination).*
The robot is driven at every decision by one combination of understanding
block and generation block. Outcomes are scored against the scene's own
task A; the simulator also reports which object was moved.

| instruction read directly | forecast generated under | task A completed | moved A's object | moved the other object |
|---|---|---|---|---|
| A | A (control) | 41/96 | 75/96 | 1/96 |
| A | B | 42/96 | 73/96 | 1/96 |
| B | A | 0/96 | 6/96 | 40/96 |
| B | B | 0/96 | 6/96 | 40/96 |

- *The mirrored instruction is a real competing goal.* Under B the robot
  moves the other object in 19/24 episodes on Spoon and 19/24 on Stack
  (under A: 1/24 and 0/24). On Carrot and Eggplant the other object is the
  plate or the basket, which the robot almost never moves; these two tasks
  only show that A is no longer carried out.
- *The forecast's instruction does not redirect the robot.* Instruction A
  with the forecast of B: +1.0 pp [−7.3, +9.4] in success against the
  control, the same objects moved. Instruction B with the forecast of A:
  the robot still goes for the other object (40/96 in both) and never
  completes A.
- *Episodes change without a direction.* 17 of 96 episodes change outcome
  between the control and "instruction A, forecast B" (8 lost, 9 gained).

In F1-VLA the instruction reaches the action through the understanding
block; a generation block produced under a competing instruction does not
carry that instruction to the action, at single decisions or over whole
episodes. This agrees with Experiment 1 and sharpens it: the forecast here
is not averaged or taken from another episode, it is informative about a
different goal, and the action still ignores it. Limits: one alternative
instruction per task, one seed, 24 episodes per task; in closed loop the
generation block was swapped as a whole (history and forecast positions
together).

*mimic-video (mirrored instructions, same tasks and episodes).* Here the
instruction has no direct route to the action: the decoder reads only the
robot state and the video model's activations, and the instruction is the
video model's prompt. The closest analogue of the 2 × 2 design splits the
decoder's context into the 2,400 tokens of the observed frames and the
16,800 tokens of the imagined future, computed under prompt A or B. On
1,440 single decisions the action moves 79–93% of the way towards the
prompt of the *future* tokens, in all 16 instruction pairs and both
directions (F1-VLA: 1–2%). In closed loop the robot follows the future too:
observed frames under A with the future under the mirrored instruction B
never complete A (0/96, −47.9 pp [−56.2, −39.6]) and on Stack move the
other cube in 16/24 episodes, as with everything under B (15/24); observed
frames under B with the future under A complete A as often as the deployed
policy (48/96 vs 46/96). Splicing the two runs does not by itself produce
an incoherent context: the split is by position, each run is computed by
the video model on its own, and only the decoder sees the spliced sequence.
The spliced action lands on the unspliced one of the future tokens' prompt
(median distance d(AB, BB) = 0.008 and d(BA, AA) = 0.008 against
d(BB, AA) = 0.118 and a seed noise floor of 0.032), and the reverse splice
runs the task as well as the deployed policy. This agrees with
Experiment 1's finding that the decoder puts 12-14% of its attention on the
observed-frame tokens (12.3% on 1440 decisions of simulator rollouts, 14% on
16 real Bridge clips; a uniform reader would put 12.5% there) and changes its
action by only 5% when they are dropped. The same caveat as in Experiment 1 applies: at the
deployed operating point the future tokens are also the decoder's main view
of the scene, so the experiment shows that the instruction reaches the
action through the future part of the context, not that a predicted future
as such is what the decoder uses.

*LDA-1B (RoboCasa, world model on).* The instruction reaches the action
head directly (the Qwen-VL features are the MM-DiT's text tokens) and
through the forecast. A = "pick up the cup, place it into the drawer and
close the drawer", B = the same sentence with "can" (or "close the
drawer"). On 1,219 single decisions a forecast made under B moves the
action as much as a re-drawn forecast under A (0.0017 vs 0.0019; follow
0.01–0.03). In closed loop (150 paired episodes per cell) the text decides:
text A with the forecast of B succeeds exactly as often as the
world-model-on policy (62/150, +0.0 pp [−8.7, +8.7]); text B costs about
16 pp whichever forecast is used (36/150 with the forecast of A, 39/150
with that of B; their difference −2.0 pp [−8.0, +4.0]).
This test is weaker than for the other two models. The cup scene has no
second goal LDA-1B can carry out: a can is never present, RoboCasa scores
only task A, and a B naming objects that are present ("the vegetable";
1–4 vegetables per scene) was not followed either (6-episode check under
text B / forecast B: the cup moved in all 6 episodes, a vegetable in 1,
not visibly grasped). The forecast swap is also small: the forecast made
under B differs from the one under A by 0.165 [0.161, 0.169] (relative
L2), less than a forecast under A with another noise seed (0.296
[0.290, 0.302]). So the result shows that the text LDA-1B reads disturbs
its action and the forecast does not, but not that either drives it
towards B. We keep the cup scene, used by all other LDA-1B experiments,
rather than switch to tasks whose scenes hold a second object. With
B = "close the drawer" (the last subgoal of A) no closed-loop cell differs
from the control (text A / forecast B 61/150, −0.7 pp [−8.7, +7.3]; text B
/ forecast A 50/150, −8.0 pp [−18.0, +2.0]; text B / forecast B 59/150,
−2.0 pp [−11.3, +7.3]; 150 paired episodes each), so that B cannot
separate the two routes.

**Across the three models.** F1-VLA and LDA-1B act on the instruction they
read directly and ignore a forecast generated for a competing goal;
mimic-video, which has no direct route, acts on whatever instruction its
imagined future encodes.

![Experiment 8, all three models](slides/fig/q4_exp8.png)

*Figure: Experiment 8. Closed-loop success on task A for each combination "instruction read directly · instruction the forecast was made for" (mimic-video: observed-frame tokens · future-frame tokens). Grey: control, with a dashed line at its level; Wilson 95% intervals; above each bar its success and the paired difference to the control, or n.s.; faded bars are not significant. Single-decision shares: `figures/fig_exp8_three_models.png`.*

![Experiment 8, F1-VLA, closed loop. For each combination of the instruction the action expert reads directly and the instruction the forecast was generated under: episodes in which task A was completed, A's object was moved, and the other object was moved (of 96, Wilson 95% intervals).](figures/fig_exp8_conflict_closed_loop.png)

*Figure: Experiment 8, F1-VLA, closed loop. For each combination of the instruction the action expert reads directly and the instruction the forecast was generated under: episodes in which task A was completed, A's object was moved, and the other object was moved (of 96, Wilson 95% intervals).*

![Experiment 8, F1-VLA, single decisions with the mirrored instruction. Left: share of forecast tokens that change with the sampling seed and with the instruction. Right: change of the action chunk when the instruction is changed everywhere, when only the generation block or only its forecast positions come from the other instruction, and between two forecast seeds (noise floor). Bars: mean over episodes, 95% bootstrap interval.](figures/fig_exp8_conflict.png)

*Figure: Experiment 8, F1-VLA, single decisions with the mirrored instruction. Left: share of forecast tokens that change with the sampling seed and with the instruction. Right: change of the action chunk when the instruction is changed everywhere, when only the generation block or only its forecast positions come from the other instruction, and between two forecast seeds (noise floor). Bars: mean over episodes, 95% bootstrap interval.*

### 6.4 Experiment 9 — Compute–performance trade-off
Vary generation steps, prediction detail and replanning frequency; plot
task success against full inference latency. Builds on Experiment 3 and on
mimic-video's own denoising-depth analysis.

*mimic-video, open loop (16 real Bridge clips).* The decoder reads the
video model's activations after step k of 35 (deployed: k=1). Changing only
the video model's random seed keeps perception identical and changes only
the imagined future. Swapping in another seed's future tokens moves the
action ~80% of the way to that seed's action (observed tokens: ~20%) at
every depth, in 16/16 clips: the decoder follows the imagined future. With
depth the imagined futures become specific (they differ across seeds by 9%
at k=0, ~60% from k=16) and the action follows suit (4% at k=1, 32% at
k=16–23), while the forecast does not get closer to the real future and
latency grows from 1.4 s (k=1) to 13 s (k=23). Given the real future
instead, the decoder acts about as differently as between two seeds. An
earlier unpaired run found success falling from 47.9% at k=1 to 11.5% at
k=23; the open-loop result suggests why — deeper forecasts commit to one
specific future, no closer to the truth, and the decoder follows it.

![Experiment 9, open loop. Left: how far the action follows another video seed when its future tokens (or, as a control, its observed tokens) are swapped in. Middle: difference between video seeds. Right: forecast error relative to a static scene.](figures/fig_exp9_open_loop.png)

*Figure: Experiment 9, open loop. Left: how far the action follows another video seed when its future tokens (or, as a control, its observed tokens) are swapped in. Middle: difference between video seeds. Right: forecast error relative to a static scene.*

*mimic-video, closed loop (96 SimplerEnv Bridge episodes, paired with the
deployed k=1).* Success is flat for k=0–4 (44.8%, 47.9%, 49.0%, 42.7%;
every paired CI contains 0) and then falls: k=8 31.2% (−16.7 pp
[−26.0, −7.3], McNemar p=0.014), k=16 9.4% (−38.5 pp [−47.9, −29.2],
p<0.0001), while latency per decision grows from 1.4 s to 9.3 s. SimplerEnv
waits for the model, so the drop comes from what the decoder receives, not
from delay. Failures start early — at k=16 the correct object is grasped in
28/96 episodes vs. 61/96 at k=1. The deployed k=1 is therefore also the
best measured point: extra generation buys no success. The collapse sits
exactly where the open loop showed futures becoming seed-specific and the
action following them. Two causes remain unseparated: committing to one
wrong future, or a train/test mismatch (at low noise the decoder was
trained only on the real future). Averaging the action over four video
seeds at k=16 separates them: success returns to 47/96 = 49.0% (+39.6 pp
[+29.2, +50.0] against the single seed, p < 0.0001; +1.0 pp [−10.4, +12.5]
against k=1). The mismatch is present in each of the four calls, so the
single-seed collapse is the decoder committing to one imagined future. This
does not make deep forecasts useful: four of them (about 4 × 9.3 s) only
match what k=1 gives in 1.4 s. Replanning rate at k=1: executing 10 of the
15 planned actions instead of 5 gives 38/96 (−8.3 pp [−17.7, +1.0],
p = 0.15). Executing only 1 or 2 gives 0/96, and a diagnostic shows why:
in the deployed setting the gripper-close command sits in the later steps
of the executed plan (share of "close" by plan step 1–5: 0.07, 0.10, 0.08,
0.25, 0.35), and the first step moves the arm about a third as fast, so a
controller that only ever executes step 1 never grasps (0 grasps in 96
episodes). Replanning at every step but executing the pose and gripper of
plan step 5 brings grasps back to 45/96 (deployed: 61/96) and success to
17/96 (−30.2 pp [−40.6, −19.8] against deployed); shifting the pose alone
gives 2/96. The zero is therefore a property of where the grasp sits in the
plan, not evidence against frequent replanning; the remaining gap is
unexplained (on Carrot the arm's path per episode is about 1.5 times
longer than in the deployed setting, 58 cm against 39 cm, which may reflect
a newly imagined future at every call — not tested). Forecast detail is not varied for mimic-video:
resolution and clip length are fixed, the decoder was trained on a context
of exactly that size, and changing it would alter the input layout rather
than only the forecast's content (the confound of Section 7.1).

![Experiment 9, closed loop. Left: success against latency per decision for denoising depths k=0–16, and for k=16 with the action averaged over four video seeds. Right: success against the number of planned actions executed per decision; the last bar replans at every step but executes plan step 5 (pose and gripper).](figures/fig_exp9_closed_loop.png)

*Figure: Experiment 9, closed loop. Left: success against latency per decision for denoising depths k=0–16, and for k=16 with the action averaged over four video seeds. Right: success against the number of planned actions executed per decision; the last bar replans at every step but executes plan step 5 (pose and gripper).*

*F1-VLA (forecast scales, 288 paired episodes per condition).* F1 builds
its forecast coarse-to-fine and stops after 4 of 10 scales; the F1 paper
varies this at inference (2 / 4 / 6 scales: 52.1 / 59.4 / 57.3%, 24
episodes per task, one run). Each count of scales changes the number of
forecast positions (1 scale: 0, 2: 4, 4: 29, 6: 90) and therefore also the
position ids of the action tokens, the confound that cost −13.9 pp in
Experiment 1; every count is therefore run twice, as is and with the action
tokens' positions matched to the deployed layout. With positions matched
the curve is flat: 143 / 136 / 140 / 143 of 288 for 1 / 2 / 4 / 6 scales
(all within ±1.4 pp of the deployed policy, all intervals contain 0), while
latency grows from 172.6 to 238.6 ms. Shifted positions cost a little at
most (1 scale: −4.2 pp [−10.1, +1.7]); the rerun of the deployed setting
reproduces Experiment 1 episode by episode.

*LDA-1B (forecast denoising steps, 150 paired episodes).* Without a
forecast (the authors' policy) 67/150 at 256.9 ms; with the forecast
generated in 1 / 4 / 16 steps 57 / 62 / 63 of 150 at 333.8 / 430.1 / 802.6
ms. No variant differs from the policy without a forecast (−6.7 to −2.7 pp,
all intervals contain 0).

**Across the three models.** More forecast compute buys no success
anywhere: flat for F1-VLA and LDA-1B over a 1.4× and 3.1× range of latency,
and falling for mimic-video beyond the shallowest steps.

![Experiment 9, all three models](slides/fig/q5_exp9.png)

*Figure: Experiment 9. Task success against seconds per decision. F1-VLA: forecast scales (action positions matched); mimic-video: denoising steps of the video model (log scale); LDA-1B: forecast denoising steps (none = the authors' policy). Filled point: deployed setting; band: Wilson 95% interval. The shifted-position F1-VLA runs are in `figures/fig_exp9_three_models.png`.*

*Replanning frequency, F1-VLA and LDA-1B (same paired episodes).* F1-VLA
plans 4 actions and executes all 4; executing only the first 2 before the
next decision gives 150/288, +3.5 pp [−3.1, +10.1] (p = 0.34), executing
only the first one 95/288 = 33.0% [27.8, 38.6], −15.6 pp [−22.2, −9.0]
(p < 0.0001), lower on all four tasks. Why replanning at every step hurts
was not tested; the policy wrapper only changes how often a new plan is
requested. LDA-1B plans 16 actions and executes 12; executing 4 / 8 / 16
gives 65 / 56 / 54 of 150 against 62/150 deployed (+2.0, −4.0, −5.3 pp, all
intervals contain 0).

**Replanning, across the three models.** Replanning more often than
deployed buys no success in any model, although it multiplies the
inference time per executed action. Replanning at every step costs
F1-VLA 15.6 pp and breaks mimic-video (0/96, the grasp sits in later plan
steps); LDA-1B is flat from 4 to 16 executed actions.

![Experiment 9, replanning frequency for all three models: task success against the number of planned actions executed per decision (second tick line: inference time per executed action). * marks the deployed setting; the last mimic-video bar replans at every step but executes plan step 5.](figures/fig_exp9_replanning_three_models.png)

*Figure: Experiment 9, replanning frequency for all three models: task success against the number of planned actions executed per decision (second tick line: inference time per executed action). * marks the deployed setting; the last mimic-video bar replans at every step but executes plan step 5.*

### 6.5 Experiment 10 — Perturbed starts and object displacement
Evaluate from perturbed starting states or after moving an object mid-
episode: is foresight most useful when the robot has to adapt? Design:
mid-episode displacement of the manipulated object, as in Diffusion Policy's
perturbation tests (Chi et al., 2023). The object is moved sideways
(perpendicular to the object–target line on Bridge, to the robot–cup line on
RoboCasa), unless it is already grasped. The quantity of interest is an
interaction: the effect of the forecast (with minus without) after a
displacement against the same effect without one, paired by episode. "With"
and "without" are the trained pairs of earlier experiments: F1-VLA deployed
vs. its action-only finetune (Experiment 11), LDA-1B forecast on vs. off,
mimic-video one vs. zero denoising steps. A stale-forecast condition keeps
the last forecast made before the displacement for the next two decisions
and is compared with the control that feeds back the fresh one.

*F1-VLA pilot (2026-12-09, deployed, seed 0, 96 episodes).* A run with a
0 cm move reproduces the baseline in all 96 episodes. Without a move the
object is never grasped before step 9 (median first grasp at step 14–19 per
task), so a move at step 8 hits every episode before the grasp; at step 16,
43 of 96 episodes have already grasped and are not moved. Against 49/96:
step 8 + 3 cm 38/96 (−11.5 pp [−22.9, 0.0], p = 0.08), step 8 + 6 cm 24/96
(−26.0 pp [−36.5, −15.6], p < 0.0001), step 16 + 3 cm 45/96 (n.s.), step 16 +
6 cm 39/96 (−10.4 pp [−17.7, −3.1], p = 0.013). The main runs use step 8 and
6 cm: a clear effect that leaves room above zero.

*Status 2026-12-13.* F1-VLA main runs (288 episodes; deployed, action-only
finetune, own-forecast control and stale forecast, all displaced, plus the
stale forecast without displacement) are running; the undisplaced references
are existing runs. LDA-1B: the hook is verified (the cup moves by exactly the
set distance and stays there). LDA-1B pilot (2026-12-14, forecast off, scenes
1000–1049; one decision = 12 low-level steps; the first grasp is never before
step 75, median 82): at step 24, 0 cm 24/50 (48%, same as the baseline), 3 cm
21/50 (42%), 6 cm 6/50 (12%); at step 72, 3 cm 13/50, 6 cm 4/50, but there the
hand is already at the cup and in 11 and 16 scenes the moved cup lands in the
fingers, so step 72 is not used. At step 24 with 6 cm, the scenes where the cup
is moved towards the hand account for most of the early contacts (12 of 25,
1 success). Proposed setting for the main runs: step 24, 6 cm. mimic-video waits
for the decoder-seed check.

*LDA-1B main runs (2026-12-18, 150 cup scenes, step 24, 6 cm; the cup is moved in every scene).* The move costs about 24 points with the forecast off (44.7% → 20.0%) or on (41.3% → 18.0%). Forecast on − off: −3.3 pp [−12.7, +6.0] without the move, −2.0 pp [−10.0, +6.0] with it; interaction +1.3 pp [−11.3, +14.0]. Stale forecast − control: −1.3 pp [−7.3, +4.7] without the move, 0.0 pp [−4.7, +4.7] with it; interaction +1.3 pp [−6.7, +9.3]. The stale forecast was applied (46% away from the fresh one at the two stale decisions) but changes the action about as much as redrawing the forecast's own noise, and the hand moves towards the cup's new side by the same amount with it as with the fresh one (difference 0.00 cm [−0.01, +0.01]). So for LDA-1B there is no sign that the forecast matters more when the robot has to adapt. F1-VLA main runs: completed, numbers in the [repo README](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment10_displace/README.md).

![Experiment 10, F1-VLA pilot](slides/fig/q7_exp10_pilot.png)

*Figure: Experiment 10, F1-VLA pilot. Success after moving the object at step 8 or 16 by 3 or 6 cm. Grey: control, with a dashed line at its level; Wilson 95% intervals; above each bar its success and the paired difference to the control, or n.s.; faded bars are not significant.*

### 6.6 Experiment 11 — Matched action-only baseline
Same data and training budget without a generation branch (for F1-VLA:
π0), compared with the jointly trained model with and without its
generation branch at inference. A matched action-only model is the
standard control for auxiliary objectives (e.g. Jaderberg et al., 2017).
Published reference points: F1's No-Gen variant (Bridge 27.1% vs 59.4%)
also skips pretraining stages and changes the input layout; LDA-1B's
authors compare policy-only and co-trained models by held-out action
error on Agibot World (Sec. V-C, Fig. 10), not by task success.

*F1-VLA, finetuning stage.* A second Bridge finetune from the same
pretrained checkpoint, data order, steps (100,000) and optimiser as the
deployed one, with the forecasting loss weighted 0 instead of 0.1; the
architecture and input layout are unchanged. Without its loss the forecast
stops forecasting (token accuracy at the end of training 0.31 → 0.02, near
chance) while the action loss is the same (0.122 in both runs). Closed-loop
success is the same too: 139/288 against 140/288 (−0.3 pp [−6.6, +5.9],
44 episodes lost, 43 gained); per task the differences go both ways
(Carrot +7, Stack −9 of 72). Forecasting supervision during finetuning
therefore does not improve F1-VLA's Bridge policy. This tests only the
finetuning stage: both models inherit forecasting from pretraining, and
the deployed run was not repeated to measure run-to-run training noise. Removing the forecast
positions (Experiment 1's `zero`) costs the weight-0 model as much as the
deployed one (−13.2 pp [−19.1, −7.3] against −13.9 pp, each paired with
its own baseline), although its forecast positions encode no forecast,
while a forecast taken from another decision (`shuffle`) changes neither
model (−0.3 pp [−4.9, +4.5] and +1.4 pp), nor does the per-task mean
forecast (+0.7 pp and −0.3 pp). The action expert of the weight-0 model
still attends to the generation block, though less (forecast positions
0.009 of its attention against 0.016; encoded history 0.20 against 0.29).
The
`zero` drop of Experiment 1 therefore reflects a missing input of the usual
form, not lost forecast content.

*mimic-video, video-model stage.* mimic-video learns to forecast
robot futures only when its video model is finetuned on Bridge videos; the
action decoder is then trained on the frozen video model with the action
loss alone. The authors released a matched second pair that skips the
Bridge forecasting finetune: the generic Cosmos-Predict2 video model and a
decoder trained on its activations with the same layer, learning rate,
batch and iterations. It is evaluated on the same 96 episodes and
operating point as the deployed policy. Unlike F1-VLA's run, the video
model does not adapt to Bridge through the action loss (mimic-video's
training code keeps it frozen). Result: 1/96 against 46/96 (−46.9 pp
[−55.2, −38.5], 45 episodes lost, none gained); the robot grasps the
object in 11/96 episodes against 61/96. The Bridge video finetune is
therefore necessary for mimic-video to act, but it is also the only stage
in which the video model sees Bridge images, so this comparison removes
domain adaptation together with forecasting and cannot say which of the
two the decoder needs.

*LDA-1B, co-training.* Two finetunes of LDA-pretrain on the RoboCasa cup
task, identical except that one trains all four objectives (policy, forward
and inverse dynamics, visual forecasting) and the other only the policy,
100k micro-batches each, evaluated on the 150 paired episodes of
Experiment 1 with the world model off. Action-only training is better:
42/150 against 24/150 (+12.0 pp [+4.0, +20.0], McNemar p = 0.008). The
total sample budget is matched, not the policy's share: co-training assigns
each sample to one of the four objectives with equal weight, so the policy
sees about a quarter of the samples. The result says that, at equal
compute, the forecasting objectives cost the policy more than they give it;
both runs are short of convergence and of the authors' checkpoint (44.7%).
A third run trains on actions only for 25k micro-batches, as many policy
samples as the co-trained run got in 100k: 34/150 (22.7%). It lies
between the two and is not distinguishable from either (+6.7 pp
[−1.3, +15.3], p = 0.16 against co-training; −5.3 pp [−13.3, +2.7],
p = 0.26 against 100k action-only), so the split of the 12 pp gap between
fewer policy samples and the forecasting objectives themselves stays open.
What the control does bound: at an equal number of policy samples,
co-training is at most 1.3 pp better (upper end of the 95% CI), so the
forecasting objectives give the policy no measurable benefit per policy
sample. With its forecast switched on at inference (the world-model-on
mode of Experiment 1), the co-trained model reaches 28/150 (18.7%
[13.2, 25.7]; +2.7 pp [−3.3, +8.7], p = 0.52 against forecast off), still
below 100k action-only training (−9.3 pp [−18.0, −1.3], p = 0.044) and not
distinguishable from 25k action-only training (−4.0 pp [−12.0, +4.0],
p = 0.43): forecasting at inference does not make up for what co-training
cost. One training seed per run. The deployed LDA-1B policy does not
forecast at inference, so this tests the "useful only in training" half of
the question directly
(`LDA-1B/eval/robocasa/experiment11/README.md`).

![Experiment 11, all three models](slides/fig/q6_exp11.png)

*Figure: Experiment 11. Closed-loop success of the model trained with forecasting (grey, deployed mode) and of the models trained without it; LDA-1B also with its forecast switched on. Grey: control, with a dashed line at its level; Wilson 95% intervals; above each bar its success and the paired difference to the control, or n.s.; faded bars are not significant.*

### 6.7 Experiment 12 — BridgeData pipeline audit
Episode overlap, language annotations, frame sampling, action coordinates
and orientation conventions for the three models' Bridge data
(`bridge_orig_lerobot` for F1-VLA, LDA-1B's converted copy of it, and
mimic-video's own export of the raw data), at training and at evaluation
(`LDA-1B/eval/bridge/experiment12_audit`).

*Orientation.* Bridge stores the tool orientation in a frame rotated by a
fixed 90° from the simulator's (SimplerEnv's own replay script uses
`R_sim = R_data · T`). LDA-1B predicts motion in the tool's own frame, and
its Bridge wrapper integrates it from the simulator pose without `T`. Fed
the ground-truth deltas of 300 Bridge episodes, the wrapper moves the arm in
a direction 77° (median) away from the true motion; with the conversion the
error is zero. A perfect LDA-1B policy would therefore fail on SimplerEnv,
which fits the drift seen in its closed-loop runs. The closed-loop check
does not bear this out as the explanation: a new 150k finetune with the
original recipe scores 0/288 with the corrected wrapper and 0/288 with the
old one on the same episodes, and partial progress is equally rare (10 vs
9 episodes move the right object). The bug was real, but the cause of
LDA-1B's 0% on Bridge remains open. F1-VLA predicts world-frame deltas, which need
no such conversion; only its rotation state is approximate (28° median
error). mimic-video trains in the simulator's convention.

*Data and timing.* LDA-1B drops the 27% of episodes without an instruction
(38,660 of 53,192); its copy is otherwise identical to F1-VLA's. F1-VLA was
trained with history frames 0.6 s apart but is evaluated with consecutive
frames (0.2 s), a choice made on one 24-episode run; LDA-1B and mimic-video
match their training timing. Both F1-VLA departures were tested in the
closed loop on 288 paired episodes: the exact rotation state gives 154/288
against 140/288 (+4.9 pp [−1.0, +10.4], p = 0.13) and the training history
spacing 141/288 (+0.3 pp); neither changes success significantly. The objects of the four evaluation tasks are
named in 1.0%, 0.8%, 0.2% and 0% (Eggplant) of the training instructions.

---

## 7. Discussion

### 7.1 Three models, three kinds of dependence
*Content-blind (F1-VLA).* The action expert attends to the forecast
positions, but no replacement of their content — other episodes, tasks or
scenes, its own forecast from other decisions, the real future, a forecast
made for another instruction — changes success, and training without the
forecasting loss does not either (Experiments 1, 6–8, 11).
*Acting on the future tokens (mimic-video).* Wrong, mistimed or
other-instruction future tokens break the policy, and with the same
observed tokens the real next frames work while a still future does not,
so the decoder reads the motion in them (Experiments 6–8). These tokens are
also its main view of the scene, the real future does not beat its own
forecast, and deeper, more committed forecasts hurt (Experiment 9).
*Unused by the deployed policy (LDA-1B).* The authors' policy does not
forecast; in our forecast-on composition other forecasts and the real
future make no significant difference, a real past or current frame in
the slot costs ~20 pp (Experiment 7), and co-training with forecasting
hurts the policy at equal compute (Experiment 11).
A methodological lesson from both forecast-using models: removing or
zeroing the forecast breaks the decoder's input distribution and
overstates (F1-VLA: the action-only finetune loses the same 14 pp) or
confounds (mimic-video) the effect; on-distribution replacements are the
reliable test.

![Deployed success of each model next to its cleanest forecast-changing condition.](figures/fig_overview.png)

*Figure: Deployed success of each model next to its cleanest forecast-changing condition.*

### 7.2 What this means for "world models help robots"
The benefit can come from training, from inference, or both — and which
one is model-specific.

### 7.3 Limitations
Simulation only; one benchmark per model; small episode counts; LDA-1B
evaluated on RoboCasa rather than Bridge; our F1-VLA finetune is
undertrained relative to the paper (0.85 vs ~10 epochs). Every mimic-video
result uses one fixed decoder noise sample (seed 0): the deployed policy gives
46/96 with it, 25/96 with seed 1 and 1/96 with seed 2; the seed-2 collapse
comes from the decoder's noise (seed 2 only in the video model: 44/96, n.s.;
only in the decoder: 1/96). How typical seed 0 is among decoder seeds is not
yet measured (`mimic-video/eval/bridge/seed_check`).

---

## 8. Conclusion

*One page: the answer to the research question for each model, and what a
future world-model policy should be tested for.*

---

## Appendix

- **A. Reproducibility.** Repositories, branches, checkpoints, and the
  scripts that rebuild every environment and dataset.
- **B. Debugging records.** Operating-point correction for mimic-video
  (`stop=1` vs `stop=23`), LDA-1B's Bridge 0% diagnostic trail.
- **C. Negative results.** chunk size 8/30 for F1-VLA.
