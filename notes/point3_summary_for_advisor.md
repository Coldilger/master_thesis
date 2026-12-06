# Point 3 — paired protocol and confidence intervals

**Point:** (advisor's exact wording)

Prior work: statistical reporting for few-run evaluations (Agarwal et al.,
2021).

## What was done

1. Every condition runs on the same episodes as its reference: the same
   task, object placement and simulator seed, so each episode gives a pair
   (reference, condition) that differs only in the intervention.
   - F1-VLA: 288 episodes = 4 Bridge tasks × 24 placements × 3 seeds.
   - mimic-video: 96 episodes = 4 tasks × 24 placements × seed 0 (the seed
     is fixed in the authors' code; reruns gave identical outcomes, checked
     on Carrot and Stack).
   - LDA-1B: 150 episodes = 150 RoboCasa scenes (3 sets of 50). The
     authors' evaluation client draws a random scene each time, so we
     seed every episode's scene ourselves.
2. Every result is reported as successes out of N with a Wilson 95% CI;
   a difference between two conditions as a paired difference with a
   bootstrap 95% CI over episodes (stratified by seed or scene set) and an
   exact McNemar test on the episodes where only one of the two succeeded;
   Holm correction where several conditions share one reference
   (Experiments 6–7, point 10).
3. Determinism checks: rerunning the deployed setting reproduces the
   reference episode by episode (F1-VLA, in Experiment 9; mimic-video, see
   above).

## Results

- Deployed references: F1-VLA 140/288 [43, 54]%, mimic-video 46/96
  [38, 58]%, LDA-1B 62/150 [34, 49]% (with forecast) and 67/150 [37, 53]%
  (authors' policy, no forecast).
- Applied to every closed-loop experiment of points 1, 4, 5, 6, 7 and 10,
  and
  (bootstrap over decisions or episodes) to every single-decision measure.
- Example of why it matters: feeding F1-VLA the exact rotation state
  (instead of the simulator's approximate one) raises success from 140 to
  154 of 288, which looks like +4.9 pp, but
  the paired 95% CI is [−1.0, +10.4] (p = 0.13), so it is not reported as
  an effect.

## Limits

- mimic-video has one seed (rerun with seeds 0–2 postponed; to be done if
  needed).
- LDA-1B episodes are paired by scene only: the policy's sampling noise is
  not fixed across conditions.
- Episodes of the same task and seed are treated as independent.
