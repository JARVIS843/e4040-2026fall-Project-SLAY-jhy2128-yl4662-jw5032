# Phase 3 · Frozen checkpoint inference

This stage starts after the [0.40 → 0.30 version of C6.5](<../C6.5 - Two-step plateau 0.40 to 0.30/README.md>) and its C7–C9 follow-ups pass verification. It retains the frozen C0–C6 models. An interrupted run, an earlier 0.50 → 0.40 schedule or a mismatched parent checkpoint fails verification. All eleven cases use the existing Seed 7 trajectory. This stage leaves weights and BatchNorm statistics unchanged.

For each case, compare raw predictions with a fixed temperature of **1.5** for both the first maximum of validation accuracy and the final checkpoint. Also average class probabilities for the accuracy-selected model with each of three checkpoints separately, at epochs 252, 283 and 500. The first two come from the shared prefix.

One additional comparison pairs C6.5’s own minimum-loss checkpoint at epoch 403 with its maximum-accuracy checkpoint at epoch 494. Average their class probabilities with equal weights and compare against epoch 494 alone.

Evaluate equal-weight ensembles across three groups under both selection rules.

| Group | Cases |
| --- | --- |
| Original six | C0–C5 |
| New four | C6.5, C7, C8 and C9 |
| All eleven | C0–C6, C6.5, C7, C8 and C9 |

Each member retains its own inference scaling and BatchNorm state. When multiple branches select the same snapshot, count it once. C7 and C9 branch from C0 at epoch 300. C8 branches from C6.5 at epoch 350. The saved C6.5 checkpoint digests identify the current baseline and the C8 branch point.

The [evaluation program](../phase3.py) will verify the raw scores and replace this plan with the measured results, a chart and a CSV containing 84 fixed comparisons on each of validation and test, or 168 rows in total. It will report accuracy, error, cross-entropy, 15-bin expected calibration error, the number of forward passes and paired changes in mistakes. The test results do not determine the inference rules.
