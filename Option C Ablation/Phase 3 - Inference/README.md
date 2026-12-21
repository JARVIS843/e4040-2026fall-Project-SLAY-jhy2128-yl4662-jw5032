# Phase 3 · Frozen checkpoint inference

<!-- REVIEW:START -->
**C9 at epoch 487 with temperature 1.5 gave the lowest cross-entropy and calibration error on both validation and test.** It kept the same 94.77% test accuracy with one forward pass. Averaging C9 at 487 with C0 at 283 reached the highest observed test accuracy, **94.83% (5.17% error)**. That pair needed two passes and made two fewer test mistakes than the best single checkpoint, C1 at 500.

The GPU replay reproduced **all 196 archived measurements exactly**. The [fixed plan](../phase3.py) evaluated 98 settings on each of 5,000 validation and 10,000 test images. It covered the 13 current Seed 7 cases, including the 0.40 → 0.30 C6.5 control. No weights, BatchNorm statistics, mixture weights or temperatures were fitted in Phase 3.

## Which result matters for our goal?

| Inference choice | Passes | Validation accuracy | Test accuracy | Test error | Test loss | Test ECE |
|---|---:|---:|---:|---:|---:|---:|
| C9 at 487 | 1 | 94.94% | 94.77% | 5.23% | 0.21352 | 3.14% |
| C9 at 487, T = 1.5 | 1 | 94.94% | 94.77% | 5.23% | **0.16769** | **1.87%** |
| C9 at 500, T = 1.5 | 1 | 94.76% | 94.79% | 5.21% | 0.16774 | 1.90% |
| C1 at 500, T = 1.5 | 1 | 94.78% | 94.81% | 5.19% | 0.18436 | 2.50% |
| C9 at 487 + C0 at 252 | 2 | 94.56% | 94.43% | 5.57% | 0.19291 | 2.32% |
| C9 at 487 + C0 at 283 | 2 | 94.74% | **94.83%** | **5.17%** | 0.20939 | 2.75% |
| C9 at 487 + C9 at 500 | 2 | 94.86% | 94.81% | 5.19% | 0.21062 | 3.02% |

**For the original loss problem, keep C9 at 487 and apply T = 1.5.** Dividing logits by a positive temperature above one softens the class probabilities and preserves their ranking. C9’s validation loss fell from 0.21932 to 0.17131, and its validation ECE fell from 3.09% to 1.93%. All 26 single checkpoints improved on both measures on both splits, with every top-1 prediction unchanged. Overconfidence therefore explains a meaningful part of the loss. Scaling cannot repair classification mistakes or change how the model converged during training.

**For accuracy, the two-pass advantage is uncertain.** Adding C0 at 283 to C9 at 487 corrected 55 test mistakes and introduced 49, a net gain of six images over C9 alone. On validation it corrected 17 and introduced 27. The same pair slightly raised validation loss from 0.21932 to 0.21982. Its observed lead on test is worth checking on independent seeds before paying for the additional pass.

**The baseline changes the conclusion about ensembling.** Every epoch-500 model already beat its own validation-selected checkpoint on test. Adding the final checkpoint beat the selected model in 13 of 13 cases, yet beat the final model alone in just four. The selected checkpoint had the advantage of being chosen on these validation images. Test and validation rankings can diverge, and the branches share a large part of their training history. Treat the test leaders below as descriptive results.
<!-- REVIEW:END -->

## What does each pair add?

Each pair averages the selected checkpoint’s probabilities with one other checkpoint’s. Epochs 252 and 283 come from the shared C0 prefix. Epoch 500 comes from the same branch. The right panel compares each pair with that branch’s final model alone.

![Accuracy differences on validation and test against selected and final models](pair-gains.png)

Wins, ties and losses count branches. Each median is the change in accuracy in percentage points.

| Added checkpoint | Validation vs selected | Median | Test vs selected | Median | Test vs final | Median |
|---|---:|---:|---:|---:|---:|---:|
| C0 at 252 | 0 / 0 / 13 | -0.38 | 4 / 0 / 9 | -0.05 | 0 / 0 / 13 | -0.17 |
| C0 at 283 | 0 / 0 / 13 | -0.20 | 12 / 0 / 1 | +0.10 | 5 / 1 / 7 | -0.01 |
| Same branch at 500 | 1 / 0 / 12 | -0.10 | 13 / 0 / 0 | +0.09 | 4 / 2 / 7 | -0.03 |

### Test accuracy by branch

| Case | Selected | Final | Selected + 252 | Selected + 283 | Selected + 500 |
|---|---:|---:|---:|---:|---:|
| C0 | 94.71% | 94.78% | 94.63% | **94.81%** | 94.78% |
| C1 | 94.52% | **94.81%** | 94.54% | 94.62% | 94.65% |
| C2 | 94.57% | **94.70%** | 94.50% | 94.67% | **94.70%** |
| C3 | 94.64% | 94.72% | 94.60% | 94.72% | **94.73%** |
| C4 | 94.72% | **94.80%** | 94.58% | 94.60% | 94.76% |
| C5 | 94.62% | 94.69% | 94.57% | **94.74%** | 94.70% |
| C6 | 94.65% | 94.75% | 94.56% | 94.74% | **94.76%** |
| C6.5 | 94.44% | 94.67% | 94.51% | **94.73%** | 94.60% |
| C7 | 94.50% | **94.78%** | 94.55% | 94.70% | 94.61% |
| C7.5 | 94.56% | **94.68%** | 94.52% | 94.65% | 94.60% |
| C8 | 94.50% | **94.68%** | 94.51% | 94.67% | 94.62% |
| C9 | 94.77% | 94.79% | 94.43% | **94.83%** | 94.81% |
| C9.5 | 94.58% | 94.65% | 94.52% | **94.75%** | 94.62% |

Bold marks the highest observed accuracy in each row, including ties. Choosing a different method per row using these test scores would bias the result.

## Temperature scaling

Fixed temperature scaling lowered test cross-entropy for **13 of 13** validation-selected checkpoints. Every top-1 prediction stayed the same. Each model keeps its own survival scales and BatchNorm statistics.

![Classification error, cross-entropy and calibration for all thirteen cases through C9.5](comparison.png)

### Test results for validation-selected checkpoints

| Case | Checkpoint | Accuracy | Raw loss | T = 1.5 loss | Raw ECE | T = 1.5 ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C0 | C0@496 | 94.71% | 0.23373 | 0.17806 | 3.43% | 2.31% |
| C1 | C1@464 | 94.52% | 0.25984 | 0.19266 | 3.79% | 2.79% |
| C2 | C2@492 | 94.57% | 0.25555 | 0.18998 | 3.68% | 2.70% |
| C3 | C3@496 | 94.64% | 0.24536 | 0.18361 | 3.66% | 2.59% |
| C4 | C4@484 | 94.72% | 0.23525 | 0.17826 | 3.54% | 2.39% |
| C5 | C5@486 | 94.62% | 0.23193 | 0.17625 | 3.60% | 2.43% |
| C6 | C6@496 | 94.65% | 0.24884 | 0.18586 | 3.60% | 2.58% |
| C6.5 | C6.5@494 | 94.44% | 0.23527 | 0.17902 | 3.65% | 2.50% |
| C7 | C7@494 | 94.50% | 0.23795 | 0.18029 | 3.64% | 2.51% |
| C7.5 | C7.5@425 | 94.56% | 0.22940 | 0.17598 | 3.48% | 2.28% |
| C8 | C8@494 | 94.50% | 0.23331 | 0.17836 | 3.50% | 2.34% |
| C9 | C9@487 | 94.77% | 0.21352 | 0.16769 | 3.14% | 1.87% |
| C9.5 | C9.5@496 | 94.58% | 0.22957 | 0.17561 | 3.50% | 2.34% |

## Test changes from each validation-selected model

Each row summarizes thirteen paired comparisons on the same images. Positive accuracy changes are gains in percentage points. Negative loss changes indicate lower cross-entropy. Ties count as unchanged.

| Inference rule | Higher accuracy | Median accuracy change | Lower loss | Median loss change |
| --- | ---: | ---: | ---: | ---: |
| Fixed temperature | 0/13 | +0.000 | 13/13 | -0.05625 |
| Add early loss minimum | 4/13 | -0.050 | 13/13 | -0.03897 |
| Add early accuracy peak | 12/13 | +0.100 | 13/13 | -0.01525 |
| Add final checkpoint | 13/13 | +0.090 | 13/13 | -0.00391 |

## C6.5 accuracy and loss checkpoints

The equal-weight mean of **C6.5@494 + C6.5@403** reached 94.59% test accuracy with cross-entropy 0.21735 and ECE 3.27%. Relative to the validation-accuracy checkpoint it corrected 33 mistakes and introduced 18.

On validation the same pair corrected 6 mistakes and introduced 14. On test, C6.5 at 500 alone reached 94.67%, and pairing the selected C6.5 model with C0 at 283 reached 94.73%. The early loss minimum within C6.5 is distinct from the shared C0 minimum at 252.

## Equal-weight ensembles across branches

| Group | Checkpoints | Passes | Accuracy | Error | Loss | ECE | Highest member accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0–C5 | Selected | 6 | 94.67% | 5.33% | 0.22630 | 3.36% | 94.72% |
| C0–C5 | Final | 6 | 94.77% | 5.23% | 0.22779 | 3.32% | 94.81% |
| C6.5–C9.5 | Selected | 6 | 94.65% | 5.35% | 0.21865 | 3.25% | 94.77% |
| C6.5–C9.5 | Final | 6 | 94.79% | 5.21% | 0.22177 | 3.27% | 94.79% |
| C0–C9.5 | Selected | 13 | 94.70% | 5.30% | 0.21877 | 3.21% | 94.77% |
| C0–C9.5 | Final | 13 | 94.79% | 5.21% | 0.22070 | 3.24% | 94.81% |

Across the six group comparisons, 0 ensembles exceeded their strongest member’s test accuracy. The last column gives a retrospective comparison. The models share a training prefix, so additional passes can combine highly similar predictions.

## How to interpret the comparison

The full group includes C0–C6 and the six cases on the 0.40 → 0.30 schedule. The latter group comprises C6.5, C7, C7.5, C8, C9 and C9.5. C7 and C9 branch from C0 at epoch 300. C8 inherits C6.5 through epoch 350. C7.5 and C9.5 branch from C6.5 at epoch 400. C7.5 trains with the frozen C6.5 epoch-403 teacher. C9.5 uses a weighted mean of softened teacher probabilities, with 25% from C0 epoch 283 and 75% from C6.5 epoch 403. Only the students contribute predictions for these two cases.

The [score table](scores.csv) includes both selection rules. The selected model is the first maximum of validation accuracy. The final model uses the last epoch. The three within-run pairs combine the selected prediction with the shared early loss minimum, early accuracy peak or final checkpoint. Every ensemble averages class probabilities. Repeated copies of the same snapshot count once. Passes measure forward evaluations per image. Corrected and introduced errors use the first listed member as the reference.

ECE is expected calibration error in 15 equal-width confidence bins. Lower values indicate closer agreement between confidence and accuracy. The fixed temperature divides logits before softmax. Ensembles use unscaled probabilities.

These comparisons share a screened seed and a common training trajectory. Earlier validation checks informed the plan, and the same test images have been used in earlier reports. The inference rules and temperature were fixed before this comparison. No test scores were used to select members, adjust weights or fit a temperature. Independent seeds would help establish whether the differences repeat.

## Reproduction

From the [ablation directory](../README.md), run `../.venv/bin/python -B -u phase3.py --verify-only` to recompute the fixed plan with the local checkpoints and compare every measurement with [scores.csv](scores.csv). The check leaves the published results in place. Use `--report-only` to rebuild the figures and tables from that CSV without model evaluation. Omitting both flags reruns inference and publishes the scores and report.
