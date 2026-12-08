# Point 10 — results by task type

**Point:** Report results separately for reaching, contact-heavy
manipulation, and longer-horizon tasks rather than relying only on average
success.

## What was done

1. Task types defined by what success requires: reaching (the hand reaches
   a target, nothing is moved), contact-rich (sustained contact or force
   beyond the grasp: pushing, closing a door or drawer, inserting),
   long-horizon (two or more checked subgoals in sequence).
2. The task samples used by all experiments were sorted into these types:
   - F1-VLA and mimic-video, SimplerEnv-Bridge: Carrot, Spoon, Stack and
     Eggplant are all short, single-stage pick-and-place (Stack needs a more
     precise placement but no extra contact; Eggplant is longer because of
     its scene, not because of more subgoals);
   - LDA-1B, RoboCasa: one task, "pick up the cup, place it into the drawer
     and close the drawer" (long-horizon and contact-rich at once).
   - No sample has a reaching task.
3. Each sample therefore holds one type, and a comparison between types is
   not possible within them. Instead, for F1-VLA and mimic-video every key
   closed-loop condition of Experiments 1, 6, 7, 8, 9 and 11 was split
   by task and tested for whether its effect differs between the four tasks
   (pairs: task × seed × episode; exact permutation test on the episodes
   where only one of the two conditions succeeded).

## Results

- **F1-VLA** (72 pairs per task, 24 for Experiment 8; 11 conditions): no effect differs
  significantly between tasks (heterogeneity p ≥ 0.12). Largest spread:
  removing the forecast (zero) costs most on Stack, 29 → 10 of 72,
  −26.4 pp [−38.9, −13.9], against −6.9 to −13.9 pp on the other tasks
  (p = 0.24 for the difference).
- **mimic-video** (24 pairs per task, 17 conditions): no effect differs
  significantly between tasks (p ≥ 0.056, uncorrected). Every condition that
  collapses the policy does so on all four tasks. Closest case: a forecast
  from another episode of the same task keeps Eggplant at 18/24 (control
  21/24, −12.5 pp [−33.3, +8.3]) but gives 0/24 on the other three tasks
  (p = 0.056).
- **LDA-1B:** one task, no split possible.
- **Supplementary, outside the shared samples (LDA-1B only):** Experiment 1
  (forecast off vs. on) repeated on five more trained RoboCasa tasks,
  giving three place-and-close and three pick-and-place tasks; these tasks
  are used in no other experiment. No effect in any task (−12.0 to +6.0 pp,
  Holm p ≥ 0.66) or type: place-and-close −3.1 pp [−10.2, +4.0],
  pick-and-place −1.3 pp [−11.3, +8.7], difference between types −1.8 pp
  [−14.2, +10.4].

## Interpretation

- Within our samples the question by type cannot be answered: each model's
  sample holds one type.
- Per task, no result of Experiments 1, 6–9 and 11 is carried by a single task; the
  conclusions hold across all four Bridge tasks.
- Supplementary LDA-1B run: the forecast has no effect in either type, so
  there is no effect for the type to change; the interval of the
  difference between types (±12 pp) does not rule out a moderate
  difference. This is no evidence that task type does not matter in
  general.

Limits: 24 (mimic-video) to 72 (F1-VLA) pairs per task detect only large
differences between tasks; the supplementary LDA-1B run has 50 pairs per
new task and three tasks per type.
