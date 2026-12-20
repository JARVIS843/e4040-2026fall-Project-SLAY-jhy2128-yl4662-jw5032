# C9.5 · 0.40 to 0.30 and delayed ensemble distillation

Does a delayed ensemble improve on C7.5’s single teacher while preserving late accuracy?

<!-- REVIEW:START -->
**Adding the epoch-283 teacher to the delayed run gave no consistent gain.** Against [C7.5](<../C7.5 - 0.40 to 0.30 and delayed distillation/README.md>), the two-teacher mix had lower validation loss in just 2 of 64 teacher-active epochs, then in 0 of 26 epochs after the teacher weight reached zero. The active-period means were 0.23691 versus 0.23636. The minimum at epoch 403 preceded both interventions.

The two students peaked at the same 95.06% validation accuracy. C9.5 first reached it at epoch 496 and repeated it at 498. C7.5 first reached it at 425. The mixture saved two test mistakes under the first-peak rule and made three more at epoch 500. It added 6.2 training minutes over the same 100 epochs. C7.5 is the cheaper delayed option.

C9.5 averaged 0.1365 percentage points higher late validation accuracy than [C9](<../C9 - 0.40 to 0.30 and ensemble teacher/README.md>), yet had higher late loss and more test errors under both rules. The teacher pair, mixture, timing and maximum weight all changed between those runs. Their scores cannot isolate the effect of waiting until epoch 411.
<!-- REVIEW:END -->

## Design

This run retains the first 300 epochs of the [Seed 7 baseline](<../C0 - Linear baseline/README.md>) and follows the [C6.5 rerun](<../C6.5 - Two-step plateau 0.40 to 0.30/README.md>). The deepest block’s survival probability changes from 0.6004 at epoch 300 to **0.40 for epochs 301–400** and **0.30 for epochs 401–500**. Survival declines linearly across the 54 blocks. The expected number of active blocks per training minibatch falls from 43.01 to 37.50 and then 34.75. Evaluation uses all blocks with checkpoint-specific residual scaling.

The learning rate is 0.01 at epoch 301 and falls to 0.001 at epoch 376. C9.5 restored the same complete C6.5 state at epoch 400 as C7.5. The learning rate remains 0.001 for all 100 new epochs. Option B combines softened class probabilities from two frozen teachers, **25% from C0 epoch 283 and 75% from C6.5 epoch 403**. The first teacher had the highest validation accuracy through epoch 300. The second had the lowest validation loss across the completed C6.5 trajectory. The mixture weights apply within the teacher target. The student’s distillation weight peaks at 0.05. Compare with C7.5 to measure the effect of adding C0’s predictions under the same delayed schedule. C9 uses different teachers, timing and strength. C6.5 provides the hard-label control.

Teacher and student receive the same augmented images. With temperature 2, the student minimizes (1 − w) × hard-label cross-entropy + w × 2² × KL(teacher ‖ student) on softened probabilities. Only the student is needed at inference.

| Epochs | Teacher weight w | Student objective |
|---|---:|---|
| 401–410 | 0 | Hard labels only while adapting to 0.30 |
| 411–425 | 0.05 | Hard labels and frozen teacher predictions |
| 426–474 | 0.05 × (475 − epoch) / 50 | Decreasing teacher influence |
| 475–500 | 0 | Hard labels only |

The linear taper reaches zero at epoch 475. Distillation contributes to 64 of 100 new epochs.

<!-- RESULTS:START -->
## Verified checkpoints

| Selection | Epoch | Validation accuracy | Validation loss | Test accuracy | Test error | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| Highest validation accuracy | 496 | 95.06% | 0.237731 | 94.58% | 5.42% | 0.229571 |
| Lowest validation loss | 403 | 94.66% | 0.216389 | — | — | — |
| Final epoch | 500 | 94.88% | 0.240565 | 94.65% | 5.35% | 0.231963 |

The first epoch with the highest validation accuracy selects the primary model. The minimum-loss row is a validation diagnostic. The training study scored only the primary and epoch-500 checkpoints on the test set.

This branch trained 100 epochs locally in 39.7 minutes, or 41.3 with validation. It executed 1,224,291 student residual blocks. The complete trajectory includes 176,000 optimizer updates.

![Full training history](results/history.png)

The dashed line marks epoch 300. The loss axes use logarithmic scales. See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Comparison with the controls

Compared with C7.5, C9.5 made **2 fewer errors** at the validation-selected checkpoints and **3 more errors** at epoch 500 on 10,000 images. Over epochs 461–500, the difference (C9.5 − C7.5) was -0.0015 percentage points in validation accuracy and +0.00050 in validation cross-entropy.

Compared with C9, C9.5 made **19 more errors** at the validation-selected checkpoints and **14 more errors** at epoch 500 on 10,000 images. Over epochs 461–500, the difference (C9.5 − C9) was +0.1365 percentage points in validation accuracy and +0.02465 in validation cross-entropy.

Compared with C6.5, C9.5 made **14 fewer errors** at the validation-selected checkpoints and **2 more errors** at epoch 500 on 10,000 images. Over epochs 461–500, the difference (C9.5 − C6.5) was +0.0015 percentage points in validation accuracy and +0.00115 in validation cross-entropy.

The student trained independently from epoch 401. Teacher supervision started at 411.

The minimum-loss checkpoint at epoch 403 predates this intervention.

After the first full epoch of this intervention (411), validation accuracy moved from 94.82% to 94.72% and loss moved from 0.21889 to 0.22093. Within epochs 411–500, validation loss reached its minimum of 0.22093 at epoch 411.

Across the second survival change, mean validation accuracy over epochs 391–400 and 401–410 was 94.822% and 94.774% respectively. Mean loss went from 0.24816 to 0.22210.

| Epochs | Training loss | Validation loss | Validation accuracy | Calibration error |
|---|---:|---:|---:|---:|
| 301–310 | 0.05453 | 0.23620 | 94.138% | 3.524% |
| 311–350 | 0.04268 | 0.25938 | 94.094% | 3.843% |
| 351–375 | 0.03609 | 0.26359 | 94.214% | 3.849% |
| 376–390 | 0.02738 | 0.24742 | 94.753% | 3.482% |
| 391–400 | 0.02427 | 0.24816 | 94.822% | 3.469% |
| 401–410 | 0.04967 | 0.22210 | 94.774% | 3.281% |
| 411–425 | 0.04548 | 0.23021 | 94.836% | 3.274% |
| 426–474 | 0.04076 | 0.23896 | 94.826% | 3.388% |
| 475–500 | 0.03757 | 0.24456 | 94.903% | 3.384% |

### Does the loss improvement last?

Compare validation loss just before distillation with the final 26 epochs, after C9.5 returns to hard labels alone. A positive change means loss rose.

| Case | Epochs 401–410 | Epochs 475–500 | Change |
|---|---:|---:|---:|
| C7.5 | 0.22212 | 0.24415 | +0.02203 |
| C9 | 0.20179 | 0.22102 | +0.01923 |
| C6.5 | 0.22211 | 0.24363 | +0.02152 |
| C9.5 | 0.22210 | 0.24456 | +0.02247 |

### Checkpoint scores and training cost

| Case | Peak epoch | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 · Linear | 496 | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C6 · Immediate 0.40 | 496 | 5.35% | 5.25% | 94.7795% | 0.27094 | 3.717% | 50.2 |
| C6.5 · 0.40 → 0.30 | 494 | 5.56% | 5.33% | 94.8795% | 0.24166 | 3.362% | 49.8 |
| C7.5 · Delayed teacher | 425 | 5.44% | 5.32% | 94.8825% | 0.24231 | 3.378% | 59.2 |
| C9 · Two teachers | 487 | 5.23% | 5.21% | 94.7445% | 0.21817 | 3.143% | 99.4 |
| C9.5 · Delayed ensemble | 496 | 5.42% | 5.35% | 94.8810% | 0.24281 | 3.384% | 65.4 |

Selection uses the first maximum validation accuracy over all 500 epochs. Final scores use epoch 500. Late metrics average epochs 461–500, with calibration error measured in 15 equal-width confidence bins. Training minutes cover epochs 301–500, including any teacher passes and excluding validation. C7.5’s time here includes 100 epochs reused from C6.5. C9.5’s time here includes 100 epochs reused from C6.5.

![C9.5 and controls after the shared checkpoint](results/comparison.png)

Lines show trailing 10-epoch means from epoch 391. The dashed vertical line marks the switch to 0.30 at epoch 401. Dark orange shading marks constant teacher weight from 411 to 425 and pale orange marks its decline to zero at 475.

These comparisons share one screened seed and a validation split already used for selection. Small differences may reflect numerical variability or checkpoint choice. Confirm them across matched seeds. A lower cross-entropy can reflect less confident mistakes even when accuracy falls.

## Reproduction

From the repository root, run `bash 'Option C Ablation/followup.sh' --case C9.5`. See the [follow-up study](../followup.md) and [full ablation](../README.md).
