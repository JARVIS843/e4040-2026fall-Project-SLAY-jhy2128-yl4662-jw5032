# C5 · Survival plateau, cosine learning rate and self-distillation

Does the complete intervention outperform the individual modifications? Compare C5 with C3 for the incremental effect of distillation, with C4 for the joint schedule change and with C0 for the overall difference. Compare with C1 and C2 before attributing a gain to the combination.

<!-- RESULTS:START -->
## Completed results for training seed 7

| Selection | Epoch | Validation loss | Validation accuracy | Test accuracy | Test error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Highest validation accuracy | 486 | 0.239999 | 94.88% | 94.62% | 5.38% |
| Lowest validation loss | 252 | 0.230851 | 93.36% | — | — |
| Final epoch | 500 | 0.243412 | 94.68% | 94.69% | 5.31% |

The full trajectory used 176,000 updates and 7,713,696 student branch executions. This run trained 200 epochs locally in 80.1 minutes (83.3 including validation).

![Training and validation history](results/history.png)

The dashed line marks the shared checkpoint. Loss axes are logarithmic.

See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Findings against the controls

**Combining all three changes lowered loss relative to C3, but did not improve classification.** At their selected checkpoints, C5 corrected 50 C3 errors and introduced 52. Relative to C4, C5 corrected 41 and introduced 51. At epoch 500 it made three more mistakes than C3 and 11 more than C4.

Distillation reduced C3's late mean validation loss from 0.26753 to 0.25040. C5 also had the lowest test cross-entropy among the six accuracy-selected models (0.23193). However, C4 alone reached a lower late validation loss of 0.24414. The teacher can shift probabilities without changing which class wins. At epoch 500, C5's test calibration error was 3.49% versus 3.59% for C3 and 3.35% for C4. C5 took about 28 more training minutes than C3 after the shared checkpoint.

**Next check.** Add the two missing pairs, plateau with distillation and cosine with distillation. C5 versus C4 changes both schedules at once, so these results cannot identify which one interacted with the teacher. Test a weaker or fading teacher only after that comparison.

| Case | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 · Baseline | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C3 · Plateau + cosine | 5.36% | 5.28% | 94.8030% | 0.26753 | 3.596% | 52.2 |
| C4 · Distillation | 5.28% | 5.20% | 94.6935% | 0.24414 | 3.561% | 81.2 |
| C5 · All three | 5.38% | 5.31% | 94.6975% | 0.25040 | 3.569% | 80.1 |

Late metrics average epochs 461–500. Calibration error uses 15 confidence bins on validation. Training time covers epochs 301–500 and excludes validation. The minimum-loss model at epoch 252 is common to every case and predates every intervention.

![C5 and its controls after epoch 300, comparing accuracy, loss and calibration](../analysis/C5-comparison.png)

Lines show trailing 10-epoch means. Shading marks the cosine transition window, and the dotted line marks the baseline learning-rate drop at 376. The training curves use hard-label cross-entropy for all cases. See the [full analysis](../README.md), [window measurements](../analysis/windows.csv) and [image-level error comparisons](../analysis/paired-errors.csv). These observations come from one selected seed.

## Intervention

Linearly reduce final-block survival from C0’s epoch-300 value of 0.6004 to 0.40 at epoch 400. Hold 0.40 through epoch 500. The 54 block probabilities continue to decline linearly with block depth.

Use learning rate 0.01 through epoch 350. Apply a single cosine decay with no restart from 0.01 at epoch 350 to 0.001 at epoch 400. At epoch t in that interval, the rate is 0.001 + 0.0045 × (1 + cos(π × (t − 350) / 50)). Keep 0.001 through epoch 500.

From epochs 301–500, freeze the first maximum-validation-accuracy model from C0’s first 300 epochs. The teacher uses its own checkpoint scaling in evaluation mode on exactly the student’s augmented images. Use temperature T = 2 and minimize 0.85 × hard-label cross-entropy + 0.15 × T² × KL(teacher ‖ student), with both distributions softened at T. The recorded training loss remains the hard-label cross-entropy. The separate objective column records the combined loss. Evaluation uses only the student.

## Reproduction

The [screen](<../C0 - Linear baseline/seed-screen/README.md>) selected Seed 7. This run restored its [epoch-300 state](<../C0 - Linear baseline/README.md>) and completed 70,400 further updates. See the [training log](logs/training.log) and [configuration](results/config.json). The original command from the repository root was `bash 'Option C Ablation/screen.sh' --case C5`. It skips completed runs. The [study guide](../README.md#verification-and-reproduction) explains how to verify scores and rebuild charts without training.
