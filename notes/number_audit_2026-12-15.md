# Number audit of the status deck (2026-12-15)

Question: does every number in the slides come from a real measurement?
Method: every closed-loop analysis script of the three repositories was
rerun from the raw episode outcomes (SimplerEnv result videos named
`success_…` / `failure_…`, RoboCasa per-episode files), via
`notes/audit_rerun_analyses.slurm` (job 836105, log `audit_rerun-836105.out`).
Then `git diff` checked whether any stored summary changed. Experiments
without a script (F1 and mimic Experiment 1) were recounted from the raw
videos directly.

## Result

Every success count on the slides was reproduced exactly from raw data:

| slide | numbers checked | source recomputed |
|---|---|---|
| q1 | F1 100 / 144 / 139 vs 140 of 288; mimic all 0/96 vs 46/96; LDA 62 vs 67 of 150, −3.3 pp, p = 0.58 | raw videos / episode files |
| q2 | F1 124: 131, 78 vs 73 of 216, 125, oracle 123; mimic 46: 18, 8 vs 25 of 72, 0, oracle 44; LDA 62: 56, 62, 57, oracle 52 | analyze_exp67.py (all three) |
| q2b | F1 0.3% vs 79%; mimic 8.4 / 10.4 / 13.7 / 26.4 vs 26.1%; LDA 0.22 / 0.29 / 0.50 / 0.65 vs 1.58% | analyze_exp2.py (all three) |
| q3 | F1 119–129; mimic 1 / 13 / 13 / 0, still frame 1; LDA 56–66, real now 35, −12 → 32, +4 → 49 | analyze_exp67.py |
| q4 | F1 42 vs 41; Spoon/Stack 19/24 other object; mimic 0/96 and 48/96; LDA 62 / 62 / 36 / 39 | analyze_conflict*.py |
| q5 | F1 143 / 136 / 140 / 143, replan −15.6 pp; mimic k = 8 31%, k = 16 9%, 4 seeds 47/96; LDA 67, 57 / 62 / 63, 65 / 56 / 54 | analyze_scales.py, analyze_closed_loop.py, episode files |
| q6 | F1 139 vs 140; mimic 1/96; LDA 42 vs 24, 34, 28 | analyze_exp11.py, episode files |
| q7 | F1 pilot 49/96, −26 pp, 43/96 grasped by step 16; LDA pilot 24 / 21 / 6, 13 / 4 of 50 | analyze_pilot.py, episode files |
| audit | F1 +4.9 pp (154 vs 140), +0.3 pp; LDA Bridge 0/288 both wrappers | analyze_exp12.py, analyze_closed_loop.py |
| rep, erase | probe and erasure gains | JSON outputs of jobs 832298–835540 (written today) |

## Discrepancies found

1. Bootstrap intervals differ in the first decimal between runs (F1 Exp 1
   zero: stored [−20.1, −7.3], rerun [−20.5, −7.6]); resampling noise, the
   counts and McNemar p are identical.
2. Wording: q2 said mimic's wrong content costs "29–48 pp"; the other-task
   condition costs 23.6 pp (8 vs 25 of 72). Fixed to "24–48 pp".
3. Wording: q3 and thesis.md said Holm p ≤ 4e-07; the largest is 4.1e-07.
   Fixed to ≤ 5e-07.
4. Tool bug (no slide number affected): LDA's `paired_stats_robocasa.py`,
   `analyze_exp67.py` and `analyze_conflict.py` loaded episode files by
   prefix (`wm_on_*`), which later also matched `wm_on_act4_*` etc. and
   `exp11full_wm_on_*`. A fresh rerun therefore gave wm_on 56 instead of 62
   in the check line of `exp67_summary.json`. All published numbers were
   computed before the colliding files existed and match exact-name counts
   (wm_on 62, exp11full 24). Globs fixed to `{label}_[0-9]*`.

Not recomputed here: LDA latency overheads (+30% to +212%), the exact
two-decimal action-shift values of F1 (the rerun prints one decimal: 0.3%).
