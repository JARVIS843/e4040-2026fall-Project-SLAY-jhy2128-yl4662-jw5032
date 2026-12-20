# C7.5 · 0.40 to 0.30 and delayed distillation

Can a short period of low-weight distillation preserve the early loss improvement at 0.30?

<!-- REVIEW:START -->
**Delayed distillation preserved late accuracy but did little to slow the rise in validation loss.** The minimum at epoch 403 came eight epochs before the teacher began contributing. C6.5 reached its minimum at the same epoch with hard labels alone. The early improvement coincided with the survival change.

During all 64 epochs with positive teacher weight, C7.5 had higher validation loss than C6.5, averaging 0.23636 versus 0.23408. After the teacher switched off, the means were 0.24415 versus 0.24363. Late validation accuracy differed by only +0.003 percentage points.

The 95.06% validation peak occurred at **425, 494, 496 and 498**. The first occurrence selected epoch 425. Compared with C6.5, the resulting test advantage of 12 images shrank to one at epoch 500. Compared with [C7](<../C7 - 0.40 to 0.30 and decaying distillation/README.md>), the direction reversed. The different teacher and lower weight prevent a conclusion about delay alone.
<!-- REVIEW:END -->

## Design

This run retains the first 300 epochs of the [Seed 7 baseline](<../C0 - Linear baseline/README.md>) and follows the [C6.5 rerun](<../C6.5 - Two-step plateau 0.40 to 0.30/README.md>). The deepest block’s survival probability changes from 0.6004 at epoch 300 to **0.40 for epochs 301–400** and **0.30 for epochs 401–500**. Survival declines linearly across the 54 blocks. The expected number of active blocks per training minibatch falls from 43.01 to 37.50 and then 34.75. Evaluation uses all blocks with checkpoint-specific residual scaling.

The learning rate is 0.01 at epoch 301 and falls to 0.001 at epoch 376. Option B restores the complete C6.5 state at epoch 400. The learning rate remains 0.001 for all 100 new epochs. The frozen teacher is the C6.5 epoch-403 checkpoint (`best_loss.pt`), selected retrospectively by minimum validation loss across the completed C6.5 run. It comes from a separate trajectory after the fork. Compare with C6.5 to assess adding delayed distillation. Compared with C7, the teacher, weight and timing all change, so a difference cannot be attributed to timing alone.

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
| Highest validation accuracy | 425 | 95.06% | 0.236417 | 94.56% | 5.44% | 0.229399 |
| Lowest validation loss | 403 | 94.66% | 0.216366 | — | — | — |
| Final epoch | 500 | 94.92% | 0.240022 | 94.68% | 5.32% | 0.231445 |

The first epoch with the highest validation accuracy selects the primary model. The minimum-loss row is a validation diagnostic. The training study scored only the primary and epoch-500 checkpoints on the test set.

This branch trained 100 epochs locally in 33.5 minutes, or 35.2 with validation. It executed 1,224,291 student residual blocks. The complete trajectory includes 176,000 optimizer updates.

![Full training history](results/history.png)

The dashed line marks epoch 300. The loss axes use logarithmic scales. See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Comparison with the controls

Compared with C6.5, C7.5 made **12 fewer errors** at the validation-selected checkpoints and **1 fewer error** at epoch 500 on 10,000 images. Over epochs 461–500, the difference (C7.5 − C6.5) was +0.0030 percentage points in validation accuracy and +0.00065 in validation cross-entropy.

Compared with C7, C7.5 made **6 fewer errors** at the validation-selected checkpoints and **10 more errors** at epoch 500 on 10,000 images. Over epochs 461–500, the difference (C7.5 − C7) was +0.0635 percentage points in validation accuracy and -0.00251 in validation cross-entropy.

The student trained independently from epoch 401. Teacher supervision started at 411.

The minimum-loss checkpoint at epoch 403 predates this intervention.

After the first full epoch of this intervention (411), validation accuracy moved from 94.80% to 94.74% and loss moved from 0.21895 to 0.22099. Within epochs 411–500, validation loss reached its minimum of 0.22099 at epoch 411.

Across the second survival change, mean validation accuracy over epochs 391–400 and 401–410 was 94.822% and 94.774% respectively. Mean loss went from 0.24816 to 0.22212.

| Epochs | Training loss | Validation loss | Validation accuracy | Calibration error |
|---|---:|---:|---:|---:|
| 301–310 | 0.05453 | 0.23620 | 94.138% | 3.524% |
| 311–350 | 0.04268 | 0.25938 | 94.094% | 3.843% |
| 351–375 | 0.03609 | 0.26359 | 94.214% | 3.849% |
| 376–390 | 0.02738 | 0.24742 | 94.753% | 3.482% |
| 391–400 | 0.02427 | 0.24816 | 94.822% | 3.469% |
| 401–410 | 0.04967 | 0.22212 | 94.774% | 3.261% |
| 411–425 | 0.04550 | 0.23003 | 94.833% | 3.273% |
| 426–474 | 0.04081 | 0.23829 | 94.818% | 3.374% |
| 475–500 | 0.03760 | 0.24415 | 94.905% | 3.383% |

### Does the loss improvement last?

Compare validation loss just before distillation with the final 26 epochs, after C7.5 returns to hard labels alone. A positive change means loss rose.

| Case | Epochs 401–410 | Epochs 475–500 | Change |
|---|---:|---:|---:|
| C6.5 | 0.22211 | 0.24363 | +0.02152 |
| C7 | 0.23105 | 0.24662 | +0.01558 |
| C7.5 | 0.22212 | 0.24415 | +0.02203 |

### Checkpoint scores and training cost

| Case | Peak epoch | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 · Linear | 496 | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C6 · Immediate 0.40 | 496 | 5.35% | 5.25% | 94.7795% | 0.27094 | 3.717% | 50.2 |
| C6.5 · 0.40 → 0.30 | 494 | 5.56% | 5.33% | 94.8795% | 0.24166 | 3.362% | 49.8 |
| C7 · One teacher | 494 | 5.50% | 5.22% | 94.8190% | 0.24483 | 3.441% | 78.1 |
| C7.5 · Delayed teacher | 425 | 5.44% | 5.32% | 94.8825% | 0.24231 | 3.378% | 59.2 |

Selection uses the first maximum validation accuracy over all 500 epochs. Final scores use epoch 500. Late metrics average epochs 461–500, with calibration error measured in 15 equal-width confidence bins. Training minutes cover epochs 301–500, including any teacher passes and excluding validation. C7.5’s time here includes 100 epochs reused from C6.5.

![C7.5 and controls after the shared checkpoint](results/comparison.png)

Lines show trailing 10-epoch means from epoch 391. The dashed vertical line marks the switch to 0.30 at epoch 401. Dark orange shading marks constant teacher weight from 411 to 425 and pale orange marks its decline to zero at 475.

These comparisons share one screened seed and a validation split already used for selection. Small differences may reflect numerical variability or checkpoint choice. Confirm them across matched seeds. A lower cross-entropy can reflect less confident mistakes even when accuracy falls.

## Reproduction

From the repository root, run `bash 'Option C Ablation/followup.sh' --case C7.5`. See the [follow-up study](../followup.md) and [full ablation](../README.md).
