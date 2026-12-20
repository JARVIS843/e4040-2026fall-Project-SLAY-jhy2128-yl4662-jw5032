# C3 · Survival plateau and cosine learning rate

Does gradually reducing the learning rate as survival approaches its plateau improve convergence? Compare C3 with C1 to isolate the learning-rate change and with C2 to isolate the survival change. For accuracy, the interaction estimate is (C3 − C2) − (C1 − C0).

<!-- RESULTS:START -->
## Completed results for training seed 7

| Selection | Epoch | Validation loss | Validation accuracy | Test accuracy | Test error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Highest validation accuracy | 496 | 0.257837 | 94.98% | 94.64% | 5.36% |
| Lowest validation loss | 252 | 0.230851 | 93.36% | — | — |
| Final epoch | 500 | 0.261793 | 94.66% | 94.72% | 5.28% |

The full trajectory used 176,000 updates and 7,713,696 student branch executions. This run trained 200 epochs locally in 52.2 minutes (55.5 including validation).

![Training and validation history](results/history.png)

The dashed line marks the shared checkpoint. Loss axes are logarithmic.

See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Findings against the controls

**The combined schedule beat both individual schedules under the primary selection rule.** C3 corrected 64 errors and introduced 52 relative to C1, and corrected 70 and introduced 63 relative to C2. That is 12 and seven fewer mistakes respectively. It still made seven more mistakes than C0. At epoch 500 it trailed C1 by nine images and beat C2 by two.

The interaction in test accuracy, (C3 − C2) − (C1 − C0), was +0.26 percentage points at validation-selected checkpoints and −0.01 at the endpoints. The ranking depends strongly on when the models are sampled. The combined schedule had the highest mean validation loss over the last 40 epochs (0.26753). From epochs 376–400 to 461–500, training loss fell from 0.02614 to 0.02289 while validation loss rose from 0.25894.

**Next check.** Compare C1 with C3 from an identical epoch-350 checkpoint. Repeat across seeds before interpreting the interaction. Slowing the survival decline may help late loss, but would also change computation.

| Case | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 · Baseline | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C1 · Plateau | 5.48% | 5.19% | 94.7900% | 0.26508 | 3.593% | 52.3 |
| C2 · Cosine | 5.43% | 5.30% | 94.7855% | 0.25765 | 3.570% | 53.9 |
| C3 · Plateau + cosine | 5.36% | 5.28% | 94.8030% | 0.26753 | 3.596% | 52.2 |

Late metrics average epochs 461–500. Calibration error uses 15 confidence bins on validation. Training time covers epochs 301–500 and excludes validation. The minimum-loss model at epoch 252 is common to every case and predates every intervention.

![C3 and its controls after epoch 300, comparing accuracy, loss and calibration](../analysis/C3-comparison.png)

Lines show trailing 10-epoch means. Shading marks the cosine transition window, and the dotted line marks the baseline learning-rate drop at 376. The training curves use hard-label cross-entropy for all cases. See the [full analysis](../README.md), [window measurements](../analysis/windows.csv) and [image-level error comparisons](../analysis/paired-errors.csv). These observations come from one selected seed.

## Intervention

Linearly reduce final-block survival from C0’s epoch-300 value of 0.6004 to 0.40 at epoch 400. Hold 0.40 through epoch 500. The 54 block probabilities continue to decline linearly with block depth.

Use learning rate 0.01 through epoch 350. Apply a single cosine decay with no restart from 0.01 at epoch 350 to 0.001 at epoch 400. At epoch t in that interval, the rate is 0.001 + 0.0045 × (1 + cos(π × (t − 350) / 50)). Keep 0.001 through epoch 500.

Optimize hard-label cross-entropy throughout. The student trains without a teacher.

## Reproduction

The [screen](<../C0 - Linear baseline/seed-screen/README.md>) selected Seed 7. This run restored its [epoch-300 state](<../C0 - Linear baseline/README.md>) and completed 70,400 further updates. See the [training log](logs/training.log) and [configuration](results/config.json). The original command from the repository root was `bash 'Option C Ablation/screen.sh' --case C3`. It skips completed runs. The [study guide](../README.md#verification-and-reproduction) explains how to verify scores and rebuild charts without training.
