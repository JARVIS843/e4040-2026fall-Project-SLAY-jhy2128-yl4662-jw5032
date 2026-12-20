# C7 · 0.40 to 0.30 and decaying distillation

Can a frozen teacher improve convergence as survival drops to 0.30?

<!-- REVIEW:START -->
**The single teacher helped the final test score but slowed progress on validation.** C7 ended at 94.78% test accuracy, 11 more correct classifications than the hard-label C6.5 control. Both first reached a 20-epoch mean of 94.5% validation accuracy at epoch 385. Reaching 94.8% took C7 until epoch 460, compared with 398 for C6.5.

C7 had higher validation loss in 185 of 200 epochs after the fork. During **every epoch from 401 to 500**, C7 had lower hard-label training loss and higher validation loss. Across those 100 epochs, training loss averaged 0.03427 versus 0.04218, while validation loss averaged 0.24156 versus 0.23537. Test loss was also higher under both checkpoint rules. Fitting training labels more closely did little to control the late rise in loss.

The teacher added 28.3 training minutes after epoch 300 (+57%). [C9](<../C9 - 0.40 to 0.30 and ensemble teacher/README.md>) kept the same weight schedule and added a second teacher. Its validation loss was lower than C7’s throughout the continuation, making teacher choice worth investigating.
<!-- REVIEW:END -->

## Design

This run retains the first 300 epochs of the [Seed 7 baseline](<../C0 - Linear baseline/README.md>) and follows the [C6.5 rerun](<../C6.5 - Two-step plateau 0.40 to 0.30/README.md>). The deepest block’s survival probability changes from 0.6004 at epoch 300 to **0.40 for epochs 301–400** and **0.30 for epochs 401–500**. Survival declines linearly across the 54 blocks. The expected number of active blocks per training minibatch falls from 43.01 to 37.50 and then 34.75. Evaluation uses all blocks with checkpoint-specific residual scaling.

The learning rate is 0.01 at epoch 301 and falls to 0.001 at epoch 376. The frozen teacher is the first validation-accuracy peak through epoch 300, at epoch 283. Compare C7 with C6.5 to measure the effect of adding this teacher and its decaying weight.

Teacher and student receive the same augmented images. With temperature 2, the student minimizes (1 − w) × hard-label cross-entropy + w × 2² × KL(teacher ‖ student) on softened probabilities. Only the student is needed at inference.

Distillation starts at epoch 301. The weight w is 0.15 through epoch 350 and decreases linearly to zero at 500.

<!-- RESULTS:START -->
## Verified checkpoints

| Selection | Epoch | Validation accuracy | Validation loss | Test accuracy | Test error | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| Highest validation accuracy | 494 | 95.04% | 0.244318 | 94.50% | 5.50% | 0.237952 |
| Lowest validation loss | 403 | 94.66% | 0.226691 | — | — | — |
| Final epoch | 500 | 94.82% | 0.242565 | 94.78% | 5.22% | 0.233439 |

The first epoch with the highest validation accuracy selects the primary model. The minimum-loss row is a validation diagnostic. The training study scored only the primary and epoch-500 checkpoints on the test set.

This branch trained 200 epochs locally in 78.1 minutes, or 81.4 with validation. It executed 2,543,895 student residual blocks. The complete trajectory includes 176,000 optimizer updates.

![Full training history](results/history.png)

The dashed line marks epoch 300. The loss axes use logarithmic scales. See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Comparison with the controls

Compared with C6.5, C7 made **6 fewer errors** at the validation-selected checkpoints and **11 fewer errors** at epoch 500 on 10,000 images. Over epochs 461–500, the difference (C7 − C6.5) was -0.0605 percentage points in validation accuracy and +0.00317 in validation cross-entropy.

After the first full epoch of this intervention (301), validation accuracy moved from 94.10% to 94.28% and loss moved from 0.26565 to 0.23859. Within epochs 301–500, validation loss reached its minimum of 0.22669 at epoch 403.

Across the second survival change, mean validation accuracy over epochs 391–400 and 401–410 was 94.760% and 94.702% respectively. Mean loss went from 0.24798 to 0.23105.

| Epochs | Training loss | Validation loss | Validation accuracy | Calibration error |
|---|---:|---:|---:|---:|
| 301–310 | 0.05341 | 0.26766 | 94.076% | 3.915% |
| 311–350 | 0.04005 | 0.27720 | 94.105% | 4.004% |
| 351–375 | 0.03150 | 0.26646 | 94.320% | 3.811% |
| 376–390 | 0.02253 | 0.25155 | 94.709% | 3.547% |
| 391–400 | 0.02015 | 0.24798 | 94.760% | 3.485% |
| 401–410 | 0.03957 | 0.23105 | 94.702% | 3.363% |
| 411–460 | 0.03507 | 0.24104 | 94.768% | 3.421% |
| 461–500 | 0.03194 | 0.24483 | 94.819% | 3.441% |

### Checkpoint scores and training cost

| Case | Peak epoch | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 · Linear | 496 | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C6 · Immediate 0.40 | 496 | 5.35% | 5.25% | 94.7795% | 0.27094 | 3.717% | 50.2 |
| C6.5 · 0.40 → 0.30 | 494 | 5.56% | 5.33% | 94.8795% | 0.24166 | 3.362% | 49.8 |
| C7 · One teacher | 494 | 5.50% | 5.22% | 94.8190% | 0.24483 | 3.441% | 78.1 |

Selection uses the first maximum validation accuracy over all 500 epochs. Final scores use epoch 500. Late metrics average epochs 461–500, with calibration error measured in 15 equal-width confidence bins. Training minutes cover epochs 301–500, including any teacher passes and excluding validation.

![C7 and controls after the shared checkpoint](results/comparison.png)

Lines show trailing 10-epoch means. The dotted line marks the original learning-rate drop at epoch 376. Green shading starts at the second survival change at epoch 401.

These comparisons share one screened seed and a validation split already used for selection. Small differences may reflect numerical variability or checkpoint choice. Confirm them across matched seeds. A lower cross-entropy can reflect less confident mistakes even when accuracy falls.

## Reproduction

From the repository root, run `bash 'Option C Ablation/followup.sh' --case C7`. See the [follow-up study](../followup.md) and [full ablation](../README.md).
