# C4 · Self-distillation

Can predictions from an earlier checkpoint preserve accuracy as stochastic skipping becomes more aggressive? Compare C4 with C0 at the same epochs. Inspect validation cross-entropy and calibration as well as accuracy, and report teacher computation separately from student branch counts.

<!-- RESULTS:START -->
## Completed results for training seed 7

| Selection | Epoch | Validation loss | Validation accuracy | Test accuracy | Test error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Highest validation accuracy | 484 | 0.240847 | 94.90% | 94.72% | 5.28% |
| Lowest validation loss | 252 | 0.230851 | 93.36% | — | — |
| Final epoch | 500 | 0.238386 | 94.60% | 94.80% | 5.20% |

The full trajectory used 176,000 updates and 7,810,881 student branch executions. This run trained 200 epochs locally in 81.2 minutes (84.4 including validation).

![Training and validation history](results/history.png)

The dashed line marks the shared checkpoint. Loss axes are logarithmic.

See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Findings against the controls

**Distillation alone had the lowest selected test error and the lowest late validation loss.** Its test advantage over C0 was one image at the selected checkpoints and two at epoch 500. The selected model corrected 53 errors and introduced 52. Mean validation loss over epochs 461–500 fell from 0.25104 to 0.24414, while mean accuracy fell by 0.1355 percentage points.

At epoch 500, test cross-entropy fell from 0.23578 to 0.22639 and test calibration error fell from 3.39% to 3.35%. Validation calibration error went the other way, from 3.31% to 3.51%. Lower loss did not imply a consistent calibration gain. The teacher added 70,400 forward passes over training batches. C4 took 28.9 more training minutes than C0 for the same student branch count.

**Next check.** Repeat C0 and C4 across matched seeds. Compare a fixed teacher weight with a taper from 0.15 to zero over epochs 401–500 to test whether late supervision constrains classification.

| Case | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 · Baseline | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C4 · Distillation | 5.28% | 5.20% | 94.6935% | 0.24414 | 3.561% | 81.2 |

Late metrics average epochs 461–500. Calibration error uses 15 confidence bins on validation. Training time covers epochs 301–500 and excludes validation. The minimum-loss model at epoch 252 is common to every case and predates every intervention.

![C4 and its controls after epoch 300, comparing accuracy, loss and calibration](../analysis/C4-comparison.png)

Lines show trailing 10-epoch means. Shading marks the cosine transition window, and the dotted line marks the baseline learning-rate drop at 376. The training curves use hard-label cross-entropy for all cases. See the [full analysis](../README.md), [window measurements](../analysis/windows.csv) and [image-level error comparisons](../analysis/paired-errors.csv). These observations come from one selected seed.

## Intervention

Continue C0’s linear final-block survival schedule through epoch 500. For epoch t, q(t) = 0.90 − 0.50 × (t − 1) / 499.

Keep the original learning rate of 0.01 through epoch 375 and 0.001 from epoch 376 through 500.

From epochs 301–500, freeze the first maximum-validation-accuracy model from C0’s first 300 epochs. The teacher uses its own checkpoint scaling in evaluation mode on exactly the student’s augmented images. Use temperature T = 2 and minimize 0.85 × hard-label cross-entropy + 0.15 × T² × KL(teacher ‖ student), with both distributions softened at T. The recorded training loss remains the hard-label cross-entropy. The separate objective column records the combined loss. Evaluation uses only the student.

## Reproduction

The [screen](<../C0 - Linear baseline/seed-screen/README.md>) selected Seed 7. This run restored its [epoch-300 state](<../C0 - Linear baseline/README.md>) and completed 70,400 further updates. See the [training log](logs/training.log) and [configuration](results/config.json). The original command from the repository root was `bash 'Option C Ablation/screen.sh' --case C4`. It skips completed runs. The [study guide](../README.md#verification-and-reproduction) explains how to verify scores and rebuild charts without training.
