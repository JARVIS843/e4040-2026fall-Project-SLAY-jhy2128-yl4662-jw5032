# C8 · 0.40 to 0.30 and earlier learning rate

Does reducing the learning rate 25 epochs earlier improve late convergence?

<!-- REVIEW:START -->
**The earlier learning-rate drop gave C8 a 25-epoch advantage that disappeared once C6.5 caught up.** C8 branched from the exact state C6.5 saved at epoch 350. During the only interval when their learning rates differed, C8 had lower validation loss in all 25 epochs. Over the next 25 epochs, it had lower loss only once.

| Epochs | C8 / C6.5 learning rate | C8 / C6.5 validation loss | C8 / C6.5 validation accuracy |
|---|---|---|---|
| 351–375 | 0.001 / 0.01 | 0.25052 / 0.26359 | 94.3736% / 94.2144% |
| 376–400 | 0.001 / 0.001 | 0.25241 / 0.24771 | 94.5360% / 94.7808% |

By epochs 461–500, C8 trailed C6.5 by 0.2155 percentage points in validation accuracy. Its final test advantage was one image. The evidence favors keeping the epoch-376 drop for a 500-epoch run. An earlier drop might still be useful for a shorter budget, which would need its own fixed stopping point and evaluation.
<!-- REVIEW:END -->

## Design

This run retains the first 300 epochs of the [Seed 7 baseline](<../C0 - Linear baseline/README.md>) and follows the [C6.5 rerun](<../C6.5 - Two-step plateau 0.40 to 0.30/README.md>). The deepest block’s survival probability changes from 0.6004 at epoch 300 to **0.40 for epochs 301–400** and **0.30 for epochs 401–500**. Survival declines linearly across the 54 blocks. The expected number of active blocks per training minibatch falls from 43.01 to 37.50 and then 34.75. Evaluation uses all blocks with checkpoint-specific residual scaling.

The learning rate is 0.01 at epoch 301 and falls to 0.001 at epoch 351. C8 restored the C6.5 state at epoch 350, including optimizer momentum and random states. C8 changes only the learning rate in epochs 351–375 relative to C6.5. Both use hard-label cross-entropy. Differences after epoch 375 can persist even though the rates match again.

<!-- RESULTS:START -->
## Verified checkpoints

| Selection | Epoch | Validation accuracy | Validation loss | Test accuracy | Test error | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| Highest validation accuracy | 494 | 94.90% | 0.241230 | 94.50% | 5.50% | 0.233308 |
| Lowest validation loss | 403 | 94.52% | 0.219147 | — | — | — |
| Final epoch | 500 | 94.70% | 0.240056 | 94.68% | 5.32% | 0.228632 |

The first epoch with the highest validation accuracy selects the primary model. The minimum-loss row is a validation diagnostic. The training study scored only the primary and epoch-500 checkpoints on the test set.

This branch trained 150 epochs locally in 37.5 minutes, or 40.0 with validation. It executed 1,884,279 student residual blocks. The complete trajectory includes 176,000 optimizer updates.

![Full training history](results/history.png)

The dashed line marks epoch 300. The loss axes use logarithmic scales. See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Comparison with the controls

Compared with C6.5, C8 made **6 fewer errors** at the validation-selected checkpoints and **1 fewer error** at epoch 500 on 10,000 images. Over epochs 461–500, the difference (C8 − C6.5) was -0.2155 percentage points in validation accuracy and +0.00035 in validation cross-entropy.

After the first full epoch of this intervention (351), validation accuracy moved from 93.92% to 94.08% and loss moved from 0.26927 to 0.25883. Within epochs 351–500, validation loss reached its minimum of 0.21915 at epoch 403.

Across the second survival change, mean validation accuracy over epochs 391–400 and 401–410 was 94.584% and 94.502% respectively. Mean loss went from 0.25316 to 0.22468.

| Epochs | Training loss | Validation loss | Validation accuracy | Calibration error |
|---|---:|---:|---:|---:|
| 301–310 | 0.05453 | 0.23620 | 94.138% | 3.524% |
| 311–350 | 0.04268 | 0.25938 | 94.094% | 3.843% |
| 351–375 | 0.02812 | 0.25052 | 94.374% | 3.756% |
| 376–390 | 0.02566 | 0.25190 | 94.504% | 3.675% |
| 391–400 | 0.02502 | 0.25316 | 94.584% | 3.620% |
| 401–410 | 0.05209 | 0.22468 | 94.502% | 3.369% |
| 411–460 | 0.04674 | 0.23414 | 94.554% | 3.453% |
| 461–500 | 0.04244 | 0.24201 | 94.664% | 3.448% |

### Checkpoint scores and training cost

| Case | Peak epoch | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 · Linear | 496 | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C6 · Immediate 0.40 | 496 | 5.35% | 5.25% | 94.7795% | 0.27094 | 3.717% | 50.2 |
| C6.5 · 0.40 → 0.30 | 494 | 5.56% | 5.33% | 94.8795% | 0.24166 | 3.362% | 49.8 |
| C8 · Earlier LR drop | 494 | 5.50% | 5.32% | 94.6640% | 0.24201 | 3.448% | 50.3 |

Selection uses the first maximum validation accuracy over all 500 epochs. Final scores use epoch 500. Late metrics average epochs 461–500, with calibration error measured in 15 equal-width confidence bins. Training minutes cover epochs 301–500, including any teacher passes and excluding validation. C8’s time here includes 50 epochs reused from C6.5.

![C8 and controls after the shared checkpoint](results/comparison.png)

Lines show trailing 10-epoch means. The dotted line marks the original learning-rate drop at epoch 376. Green shading starts at the second survival change at epoch 401. Blue shading marks the epochs when C8 uses a lower rate than C6.5.

These comparisons share one screened seed and a validation split already used for selection. Small differences may reflect numerical variability or checkpoint choice. Confirm them across matched seeds. A lower cross-entropy can reflect less confident mistakes even when accuracy falls.

## Reproduction

From the repository root, run `bash 'Option C Ablation/followup.sh' --case C8`. See the [follow-up study](../followup.md) and [full ablation](../README.md).
