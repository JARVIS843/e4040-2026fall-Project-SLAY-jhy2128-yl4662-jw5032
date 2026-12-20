# C2 · Cosine learning rate

Does smoothing the second learning-rate reduction improve validation accuracy or loss while the network continues to skip more branches? Compare C2 with C0. The first reduction at epoch 251 remains unchanged.

<!-- RESULTS:START -->
## Completed results for training seed 7

| Selection | Epoch | Validation loss | Validation accuracy | Test accuracy | Test error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Highest validation accuracy | 492 | 0.260240 | 94.96% | 94.57% | 5.43% |
| Lowest validation loss | 252 | 0.230851 | 93.36% | — | — |
| Final epoch | 500 | 0.248857 | 94.76% | 94.70% | 5.30% |

The full trajectory used 176,000 updates and 7,810,881 student branch executions. This run trained 200 epochs locally in 53.9 minutes (57.2 including validation).

![Training and validation history](results/history.png)

The dashed line marks the shared checkpoint. Loss axes are logarithmic.

See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Findings against the controls

**Smoothing the second learning-rate drop did not improve the primary result.** C2 made 14 more test errors than C0 at their respective validation peaks and eight more at epoch 500. At the selected checkpoints it corrected 47 errors and introduced 61.

Over epochs 376–400, C2 achieved lower training loss than C0 (0.01484 versus 0.01645) but higher validation loss (0.27409 versus 0.26173). The cosine rate was lower than the step rate before epoch 376 and higher immediately afterward. The smoother transition improved the fit to training examples in this window without a corresponding validation gain.

**Next check.** Save the exact C0 state at epoch 350 and fork both LR schedules there. In this run the two models already differed slightly at epoch 301 while their settings still matched. Only then test a shorter cosine transition.

| Case | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 · Baseline | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C2 · Cosine | 5.43% | 5.30% | 94.7855% | 0.25765 | 3.570% | 53.9 |

Late metrics average epochs 461–500. Calibration error uses 15 confidence bins on validation. Training time covers epochs 301–500 and excludes validation. The minimum-loss model at epoch 252 is common to every case and predates every intervention.

![C2 and its controls after epoch 300, comparing accuracy, loss and calibration](../analysis/C2-comparison.png)

Lines show trailing 10-epoch means. Shading marks the cosine transition window, and the dotted line marks the baseline learning-rate drop at 376. The training curves use hard-label cross-entropy for all cases. See the [full analysis](../README.md), [window measurements](../analysis/windows.csv) and [image-level error comparisons](../analysis/paired-errors.csv). These observations come from one selected seed.

## Intervention

Continue C0’s linear final-block survival schedule through epoch 500. For epoch t, q(t) = 0.90 − 0.50 × (t − 1) / 499.

Use learning rate 0.01 through epoch 350. Apply a single cosine decay with no restart from 0.01 at epoch 350 to 0.001 at epoch 400. At epoch t in that interval, the rate is 0.001 + 0.0045 × (1 + cos(π × (t − 350) / 50)). Keep 0.001 through epoch 500.

Optimize hard-label cross-entropy throughout. The student trains without a teacher.

## Reproduction

The [screen](<../C0 - Linear baseline/seed-screen/README.md>) selected Seed 7. This run restored its [epoch-300 state](<../C0 - Linear baseline/README.md>) and completed 70,400 further updates. See the [training log](logs/training.log) and [configuration](results/config.json). The original command from the repository root was `bash 'Option C Ablation/screen.sh' --case C2`. It skips completed runs. The [study guide](../README.md#verification-and-reproduction) explains how to verify scores and rebuild charts without training.
