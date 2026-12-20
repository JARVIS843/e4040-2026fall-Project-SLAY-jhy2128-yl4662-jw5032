# C6.5 · Two-step plateau

Does spending 100 epochs at 0.50 before switching to 0.40 improve on C6’s immediate drop?

## Design

All four runs retain the first 300 epochs of the [Seed 7 baseline](<../C0 - Linear baseline/README.md>). The deepest block’s survival probability changes from 0.6004 at epoch 300 to **0.50 for epochs 301–400** and **0.40 for epochs 401–500**. Survival declines linearly across the 54 blocks. The expected number of active blocks per training minibatch falls from 43.01 to 40.25 and then 37.50. Evaluation uses all blocks with checkpoint-specific residual scaling.

The learning rate is 0.01 at epoch 301 and falls to 0.001 at epoch 376. Use hard-label cross-entropy. C0 reaches 0.40 at epoch 500 and C1 reaches it at 400. C6 sets 0.40 immediately at epoch 301. Relative to C6, C6.5 changes only survival in epochs 301–400. The higher survival adds 2.75 expected active blocks per minibatch in that interval, so the comparison also changes cumulative computation.

<!-- RESULTS:START -->
## Verified checkpoints

| Selection | Epoch | Validation accuracy | Validation loss | Test accuracy | Test error |
|---|---:|---:|---:|---:|---:|
| Highest validation accuracy | 484 | 94.92% | 0.258896 | 94.67% | 5.33% |
| Lowest validation loss | 252 | 93.36% | 0.230851 | — | — |
| Final epoch | 500 | 94.82% | 0.258275 | 94.69% | 5.31% |

This branch trained 200 epochs locally in 52.0 minutes, or 55.3 with validation. It executed 2,737,581 student residual blocks. The complete trajectory includes 176,000 optimizer updates.

![Full training history](results/history.png)

The dashed line marks epoch 300. The loss axes use logarithmic scales. See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Comparison with the controls

Compared with C6, C6.5 made **2 fewer errors** at the validation-selected checkpoints and **6 more errors** at epoch 500 on 10,000 images. Over epochs 461–500, the difference (C6.5 − C6) was -0.019 percentage points in validation accuracy and -0.00831 in validation cross-entropy. The minimum-loss checkpoint at epoch 252 predates this intervention. After the first full epoch of this intervention (301), validation accuracy moved from 94.10% to 94.22% and loss moved from 0.26565 to 0.24873. Within epochs 301–500, validation loss reached its minimum of 0.23690 at epoch 407. Across the second survival change, mean validation accuracy over epochs 391–400 and 401–410 was 94.666% and 94.624% respectively. Mean loss went from 0.27517 to 0.24598.

| Epochs | Training loss | Validation loss | Validation accuracy | Calibration error |
|---|---:|---:|---:|---:|
| 301–310 | 0.03101 | 0.25636 | 94.146% | 3.803% |
| 311–350 | 0.02573 | 0.27656 | 94.191% | 3.933% |
| 351–375 | 0.02235 | 0.28217 | 94.149% | 4.045% |
| 376–390 | 0.01658 | 0.27331 | 94.613% | 3.816% |
| 391–400 | 0.01450 | 0.27517 | 94.666% | 3.785% |
| 401–410 | 0.03077 | 0.24598 | 94.624% | 3.557% |
| 411–460 | 0.02693 | 0.25501 | 94.639% | 3.664% |
| 461–500 | 0.02365 | 0.26263 | 94.761% | 3.633% |

| Case | Peak epoch | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 · Linear | 496 | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C1 · Ramp to 400 | 464 | 5.48% | 5.19% | 94.7900% | 0.26508 | 3.593% | 52.3 |
| C6 · Immediate 0.40 | 496 | 5.35% | 5.25% | 94.7795% | 0.27094 | 3.717% | 50.2 |
| C6.5 · Two steps | 484 | 5.33% | 5.31% | 94.7605% | 0.26263 | 3.633% | 52.0 |

Selection uses the first maximum validation accuracy over all 500 epochs. Final scores use epoch 500. Late metrics average epochs 461–500, with calibration error measured in 15 equal-width confidence bins. Training minutes cover epochs 301–500, including any teacher passes and excluding validation.

![C6.5 and controls after the shared checkpoint](results/comparison.png)

Lines show trailing 10-epoch means. The dotted line marks the original learning-rate drop at epoch 376. Green shading starts at the second survival change at epoch 401.

These comparisons share one screened seed and a validation split already used for selection. Small differences may reflect numerical variability or checkpoint choice. Confirm them across matched seeds. A lower cross-entropy can reflect less confident mistakes even when accuracy falls.

## Reproduction

From the repository root, run `bash 'Option C Ablation/followup.sh' --case C6.5`. See the [follow-up study](../followup.md) and [original ablation](../README.md).
