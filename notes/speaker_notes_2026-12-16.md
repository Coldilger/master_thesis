# Speaker notes — status meeting 16.12.2026

One block per slide: **the point** (one sentence to land), then the 2–3
facts to say. Detailed Q&A: `meeting_prep_2026-12-16.md`.

---

## 1 · Cover
- **Point:** status of all experiments, organised by research question, not by the list of ten points.
- Every results slide has the same layout: one takeaway and one panel per model.

## 2 · Research question
- **Point:** is the forecast used *at inference* to pick the action, or does forecasting only help *during training*?
- Method: intervene on the forecast only, keep everything else fixed, measure closed-loop success.

## 3 · Three models
- **Point:** one model per class of the WAM survey, three different ways a forecast reaches the action.
- F1 = discrete image tokens, the action expert attends to them. mimic = video-diffusion features after 1 of 35 steps, and they are the decoder's **only** view of the scene. LDA = forecast is a side task; the deployed policy does **not** forecast.
- Baselines: F1 48.6% (our finetune, paper 59.4%), mimic 47.9%, LDA 44.7% on RoboCasa (Bridge 0%, cause open).

## 4 · Protocol
- **Point:** removal alone cannot prove use; on-distribution replacements can.
- Removing the forecast changes the input's shape (never seen in training). So we replace it with another forecast of the same form, with a control that feeds the model's own forecast through the same code.
- Paired episodes (same scenes in every condition), Wilson CI, paired bootstrap, exact McNemar, Holm.

## 5 · Experiment map
- **Point:** every question has an experiment; all done except Experiment 10 (adaptation).
- Points 3 and 10 (statistics, per-task split) are rules applied to every experiment.

## 6 · Q1 — Is the forecast needed? (Exp 1)
- **Point:** removal hurts F1 and mimic, but for the wrong reasons.
- F1: removing the tokens −14 pp, but any filler of the right shape (other episode, task average) costs nothing → the slot must be filled, the content not.
- mimic: every intervention → 0%, but it also removes the decoder's only view of the scene → forecast and perception cannot be separated here.
- LDA: deployed without forecast; switching it on: 62 vs 67/150, n.s.

## 7 · Q2 — Does content matter? (Exp 6 + Exp 2, success)
- **Point:** F1 and LDA are blind to content; mimic is not, but the true future is no better than its own.
- Ladder of wrongness: other episode → other task (same table) → other scene.
- mimic: wrong content −24 to −48 pp; real future 44/96 vs 46/96.
- F1, LDA: wrong or true future, all n.s.

## 8 · Q2b — Action change at identical states (Exp 2)
- **Point:** same picture at the level of single actions.
- F1: any replacement moves the action 0.3%, same as re-drawing its own forecast; another noise draw moves it 79%.
- mimic: content moves the action (10–26%). LDA: 0.2–0.7%, below noise.
- Compare only inside a panel (each model's action units differ).

## 9 · Q3 — Does timing matter? (Exp 7)
- **Point:** only mimic reads the motion in its forecast.
- mimic: one decision off −34 pp, still frame (“nothing will move”) −47 pp; it is an inverse-dynamics decoder.
- F1: no effect. LDA: own shifts no effect; a real *current* frame −18 pp (why: not tested).

## 10 · Q4 — Goal or forecast? (Exp 8)
- **Point:** F1 and LDA follow the instruction they read; mimic follows its forecast.
- Cue-conflict design (Geirhos 2019); swapping = interchange intervention (Geiger 2021).
- mimic has no direct text route: observed A + future B → 0/96; observed B + future A → 48/96.
- LDA caveat: its scene has no second feasible goal, so it shows that text disturbs, forecast does not.

## 11 · Q5 — More forecast compute? (Exp 9 + 3)
- **Point:** no model buys success with more forecast compute.
- F1 flat over 1–6 scales. mimic best at the shallowest step; k = 16 → 9%. LDA: forecast adds 30–212% latency, no success.
- mimic's collapse = committing to one imagined future (averaging 4 video seeds restores 49%).

## 12 · Q6 — Does training with forecasting help? (Exp 11)
- **Point:** not measurably; for LDA it costs at equal compute.
- F1: forecast loss weight 0.1 → 0, same 100k steps: 139 vs 140/288, though the forecast stops forecasting (token acc. 0.31 → 0.02).
- mimic: confounded — its video model learns Bridge only by forecasting.
- LDA: action-only +12 pp at equal compute, equal at equal action samples. (Lower than Exp 1: our own 1-task runs, not the authors' checkpoint.)

## 13 · Q7 — Does it help to adapt? (Exp 10, in progress)
- **Point:** the one place foresight could still matter; pilots chose a displacement that hurts but leaves room.
- Test = interaction: (with − without forecast) when displaced vs not displaced. Plus a stale-forecast test.
- F1 pilot: 6 cm at step 8 → −26 pp. LDA pilot: 6 cm at step 24 → 48% → 12%.
- Status today: F1 49/60 runs done, LDA 9/15, mimic not started.

## 14 · Exp 4 — Probing
- **Point:** only LDA's hidden state holds the pose, and its “future” readout is barely better than the current pose alone.
- F1 +5% current pose (CI touches 0), mimic 0; neither holds the future.
- LDA (48 episodes): current +86%, future +70%; true current pose alone predicts the future +69% (hatched bar).
- Every episode held out once; earlier single-split numbers were favourable and are superseded.

## 15 · Exp 5 — Erasure and conditional probing
- **Point:** F1 and mimic hold no information about their future beyond the present state; LDA a little (updated 17.12).
- Conditional probing (Hewitt 2021): adding hidden states to the true pose: F1 −0.5, mimic −0.5, LDA +4.0 [+0.4, +8.5] on 48 episodes (−5.3 on 16: too few episodes). LDA's remainder may be recent motion; untested.
- New row (F1): full uncompressed forecast tokens — still null (−0.3). Action expert — +29 points: positive control (it gets the state and outputs the plan). The probe finds future information where it exists, just not in the forecast tokens.
- So a causal “erase the future” test has no target.

## 16 · Exp 12 — Pipeline audit (point 9)
- **Point:** no data-pipeline difference explains any result.
- Every mismatch tested in closed loop on 288 paired episodes (history spacing, rotation): no effect.
- LDA's Bridge 0% stays unexplained → its experiments run on RoboCasa.

## 17 · Point 10 — By task
- **Point:** no effect differs significantly between tasks.
- Bridge has one task type, so split by task; only LDA has a type comparison (place-and-close vs pick-and-place: −1.8 pp [−14.2, +10.4]).
- Largest gap: F1 removal costs most on Stack (−26 pp), p = 0.24.

## 18 · Summary
- **Point:** three models, three kinds of dependence.
- F1 content-blind (reads the slot, ignores what is in it). mimic acts on its future tokens, but they are also its view of the scene, and accuracy of the future does not help. LDA does not use it at inference.
- Methodological lesson: removal overstates (F1) or confounds (mimic) the role of the forecast.

## 19 · Answer to the research question
- **Say the sentence as written:** the content of the model's own foresight does not measurably drive closed-loop success.
- Contribution = the finding + the method (on-distribution replacements with paired statistics).
- Scope honestly: simulation, one task type, mimic one decoder seed, F1 0.85 epochs; Exp 10 still open.

## 20 · Open issues
- **Point:** what could still change the picture.
- mimic on one frozen noise sample (seeds 0/1/2 → 46/25/1 of 96, the decoder's noise decides). LDA Bridge 0%. F1 undertrained.
- Bridge has no scene seed: episode index fixes the layout; a seed is always the policy's randomness.

## 21 · Next steps — questions for her
- Finish Exp 10 for all three (mimic: pilot first).
- **mimic noise** — ask three things, not “try or not”:
  1. Is the claim about the released system (seed 0 is the model) or about the method (random noise)?
  2. Is departing from the authors' setup (fresh noise every decision) acceptable?
  3. Priority against Exp 10 and writing (upload 15 Feb).
  My proposal: pilot with fresh noise every decision; if it works, three seeds = 288 episodes for the key conditions and Exp 10.
- Is the question-by-question structure right for the thesis chapter?
