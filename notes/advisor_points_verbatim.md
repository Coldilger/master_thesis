# The advisor's ten points — verbatim

Pasted by the user (2026-11); copy point text from here exactly, never
reword it.

Here is a list of possible experiments:

1) Replace native foresight with a future from the same task and scene, a different task in the same scene, or an unrelated scene. Compare actions at identical saved states, then evaluate the most informative conditions in closed loop.

2) For each ablation, check shapes, masks, attention, activation values, and whether the action branch still runs correctly. Investigate mimic-video’s reported drop to 0% before attributing it to the loss of world-model information.

3) Run conditions on the same task instances and simulator seeds. Report successes out of total trials, paired differences, and confidence intervals. Small differences such as 48.6% versus 50% need this check.

4) Vary generation steps, prediction detail, and replanning frequency. Plot task success against full inference latency.

5) If compute permits, train an otherwise matched action-only baseline with the same data and training budget. Compare it with a jointly trained model both with and without its generation branch at inference.

6) Inject futures predicted for earlier or later horizons than the action branch expects. This checks whether the timing of the predicted event matters.

7) Hold the observation fixed, change the language instruction, and compare futures and actions. Swap the resulting futures between instructions to see whether the action follows the goal, the foresight, or both.

8) Evaluate from perturbed starting states or after an unexpected object displacement. Foresight may be especially useful when the robot must adapt.

9) Check episode overlap, language annotations, frame sampling, action coordinates, and orientation corrections across the two BridgeData processing pipelines.

10) Report results separately for reaching, contact-heavy manipulation, and longer-horizon tasks rather than relying only on average success.
