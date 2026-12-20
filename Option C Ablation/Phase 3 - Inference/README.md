# Phase 3 · Frozen checkpoint inference

Fixed temperature scaling lowered test cross-entropy for **13 of 13** validation-selected checkpoints. Every top-1 prediction stayed the same. Each model keeps its own survival scales and BatchNorm statistics.

![Classification error, cross-entropy and calibration for all thirteen cases through C9.5](comparison.png)

## Test results for validation-selected checkpoints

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

## Changes from each validation-selected model

Each row summarizes thirteen paired comparisons on the same images. Positive accuracy changes are gains in percentage points. Negative loss changes indicate lower cross-entropy. Ties count as unchanged.

| Inference rule | Higher accuracy | Median accuracy change | Lower loss | Median loss change |
| --- | ---: | ---: | ---: | ---: |
| Fixed temperature | 0/13 | +0.000 | 13/13 | -0.05625 |
| Add early loss minimum | 4/13 | -0.050 | 13/13 | -0.03897 |
| Add early accuracy peak | 12/13 | +0.100 | 13/13 | -0.01525 |
| Add final checkpoint | 13/13 | +0.090 | 13/13 | -0.00391 |

## C6.5 accuracy and loss checkpoints

The equal-weight mean of **C6.5@494 + C6.5@403** reached 94.59% test accuracy with cross-entropy 0.21735 and ECE 3.27%. Relative to the validation-accuracy checkpoint it corrected 33 mistakes and introduced 18.

## Equal-weight ensembles across branches

| Group | Checkpoints | Passes | Accuracy | Error | Loss | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C0–C5 | Selected | 6 | 94.67% | 5.33% | 0.22630 | 3.36% |
| C0–C5 | Final | 6 | 94.77% | 5.23% | 0.22779 | 3.32% |
| C6.5–C9.5 | Selected | 6 | 94.65% | 5.35% | 0.21865 | 3.25% |
| C6.5–C9.5 | Final | 6 | 94.79% | 5.21% | 0.22177 | 3.27% |
| C0–C9.5 | Selected | 13 | 94.70% | 5.30% | 0.21877 | 3.21% |
| C0–C9.5 | Final | 13 | 94.79% | 5.21% | 0.22070 | 3.24% |

## How to interpret the comparison

The full group includes C0–C6 and the six cases on the 0.40 → 0.30 schedule. The latter group comprises C6.5, C7, C7.5, C8, C9 and C9.5. C7 and C9 branch from C0 at epoch 300. C8 inherits C6.5 through epoch 350. C7.5 and C9.5 branch from C6.5 at epoch 400. C7.5 trains with the frozen C6.5 epoch-403 teacher. C9.5 uses a weighted mean of softened teacher probabilities, with 25% from C0 epoch 283 and 75% from C6.5 epoch 403. Only the students contribute predictions for these two cases.

The [score table](scores.csv) includes both selection rules. The selected model is the first maximum of validation accuracy. The final model uses the last epoch. The three within-run pairs combine the selected prediction with the shared early loss minimum, early accuracy peak or final checkpoint. Every ensemble averages class probabilities. Repeated copies of the same snapshot count once. Passes measure forward evaluations per image. Corrected and introduced errors use the first listed member as the reference.

ECE is expected calibration error in 15 equal-width confidence bins. Lower values indicate closer agreement between confidence and accuracy. The fixed temperature divides logits before softmax. Ensembles use unscaled probabilities.

These comparisons share a screened seed and a common training trajectory. Earlier validation checks informed the plan, and the same test images have been used in earlier reports. The inference rules and temperature were fixed before this comparison. No test scores were used to select members, adjust weights or fit a temperature. Independent seeds would help establish whether the differences repeat.

Run `../.venv/bin/python -B -u phase3.py` from the [ablation directory](../README.md) with all thirteen completed runs available locally to reproduce these measurements.
