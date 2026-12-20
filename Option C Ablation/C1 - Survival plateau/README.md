# C1 · Survival probability plateau

Does holding survival constant for the final 100 epochs reduce late validation loss or improve final accuracy? Compare C1 with C0. The change also makes survival fall about twice as fast during epochs 301–400 and reduces the number of active residual branches.

<!-- RESULTS:START -->
## Completed results for training seed 7

| Selection | Epoch | Validation loss | Validation accuracy | Test accuracy | Test error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Highest validation accuracy | 464 | 0.261794 | 95.00% | 94.52% | 5.48% |
| Lowest validation loss | 252 | 0.230851 | 93.36% | — | — |
| Final epoch | 500 | 0.260195 | 94.78% | 94.81% | 5.19% |

The full trajectory used 176,000 updates and 7,713,696 student branch executions. This run trained 200 epochs locally in 52.3 minutes (55.6 including validation).

![Training and validation history](results/history.png)

The dashed line marks the shared checkpoint. Loss axes are logarithmic.

See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Findings against the controls

**The plateau produced the lowest epoch-500 test error, but its validation-selected model trailed C0.** At epoch 464, C1 corrected 55 of C0's selected-model errors and introduced 74. At epoch 500 the same comparison was 47 corrected and 44 introduced. The 29-image swing between C1's two checkpoints is much larger than its three-image endpoint advantage over C0.

Mean validation loss improved relative to C0 over epochs 376–400 (0.25208 versus 0.26173), then rose to 0.26508 over 461–500 while C0 reached 0.25104. Holding survival at 0.40 did not sustain the initial loss improvement. C1 saved 97,185 branch executions over 200 epochs, about 3.4%, with almost identical measured training time.

**Next check.** Repeat this comparison across matched seeds. A later arrival at 0.40, for example epoch 450, would test a gentler decline with a shorter plateau.

| Case | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 · Baseline | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C1 · Plateau | 5.48% | 5.19% | 94.7900% | 0.26508 | 3.593% | 52.3 |

Late metrics average epochs 461–500. Calibration error uses 15 confidence bins on validation. Training time covers epochs 301–500 and excludes validation. The minimum-loss model at epoch 252 is common to every case and predates every intervention.

![C1 and its controls after epoch 300, comparing accuracy, loss and calibration](../analysis/C1-comparison.png)

Lines show trailing 10-epoch means. Shading marks the cosine transition window, and the dotted line marks the baseline learning-rate drop at 376. The training curves use hard-label cross-entropy for all cases. See the [full analysis](../README.md), [window measurements](../analysis/windows.csv) and [image-level error comparisons](../analysis/paired-errors.csv). These observations come from one selected seed.

## Intervention

Linearly reduce final-block survival from C0’s epoch-300 value of 0.6004 to 0.40 at epoch 400. Hold 0.40 through epoch 500. The 54 block probabilities continue to decline linearly with block depth.

Keep the original learning rate of 0.01 through epoch 375 and 0.001 from epoch 376 through 500.

Optimize hard-label cross-entropy throughout. The student trains without a teacher.

## Reproduction

The [screen](<../C0 - Linear baseline/seed-screen/README.md>) selected Seed 7. This run restored its [epoch-300 state](<../C0 - Linear baseline/README.md>) and completed 70,400 further updates. See the [training log](logs/training.log) and [configuration](results/config.json). The original command from the repository root was `bash 'Option C Ablation/screen.sh' --case C1`. It skips completed runs. The [study guide](../README.md#verification-and-reproduction) explains how to verify scores and rebuild charts without training.
