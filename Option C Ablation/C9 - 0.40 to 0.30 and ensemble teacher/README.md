# C9 · 0.40 to 0.30 and ensemble teacher

Does adding the epoch-252 teacher to the epoch-283 teacher improve on C7?

<!-- REVIEW:START -->
**The two-teacher student achieved 94.77% test accuracy at epoch 487 and 94.79% at epoch 500.** It had the lowest validation-selected test error in the full ablation. It also had the lowest late validation loss (0.21817) and calibration error (3.143%). The clearest improvement was in predicted probabilities.

Against [C7](<../C7 - 0.40 to 0.30 and decaying distillation/README.md>), which has the same timing and weight, C9 had lower validation loss in **all 200 epochs** after the fork. The gap was visible before the second survival reduction. In epochs 391–400, loss averaged 0.20691 versus 0.24798. C9 also beat C6.5 on loss in 193 of 200 epochs. Its own loss still rose from 0.20179 in epochs 401–410 to 0.22102 in 475–500.

The classification gain depended on the checkpoint. C9 made 27 fewer test errors than C7 at the selected checkpoints and only one fewer at epoch 500. It reached a 20-epoch mean of 94.5% validation accuracy at epoch 380, five epochs ahead of C6.5, but never reached 94.8% on that measure. Lower cross-entropy can come from assigning more probability to the correct class even when the top prediction stays the same.

Training after epoch 300 took 99.4 minutes, 27% more than C7 and nearly twice C6.5’s 49.8 minutes. The strongest reason to replicate C9 is the sustained loss improvement. Its selected and final advantages over C0 amounted to six images and one image respectively.
<!-- REVIEW:END -->

## Design

This run retains the first 300 epochs of the [Seed 7 baseline](<../C0 - Linear baseline/README.md>) and follows the [C6.5 rerun](<../C6.5 - Two-step plateau 0.40 to 0.30/README.md>). The deepest block’s survival probability changes from 0.6004 at epoch 300 to **0.40 for epochs 301–400** and **0.30 for epochs 401–500**. Survival declines linearly across the 54 blocks. The expected number of active blocks per training minibatch falls from 43.01 to 37.50 and then 34.75. Evaluation uses all blocks with checkpoint-specific residual scaling.

The learning rate is 0.01 at epoch 301 and falls to 0.001 at epoch 376. C9 averages the softened class probabilities from the frozen epoch-252 and epoch-283 models with equal weights. They minimize validation loss and maximize validation accuracy respectively within the shared prefix. C7 uses only epoch 283. Compare C9 with C7 to isolate the teacher change and with C6.5 to assess the full cost of distillation.

Teacher and student receive the same augmented images. With temperature 2, the student minimizes (1 − w) × hard-label cross-entropy + w × 2² × KL(teacher ‖ student) on softened probabilities. Only the student is needed at inference.

Distillation starts at epoch 301. The weight w is 0.15 through epoch 350 and decreases linearly to zero at 500.

<!-- RESULTS:START -->
## Verified checkpoints

| Selection | Epoch | Validation accuracy | Validation loss | Test accuracy | Test error | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| Highest validation accuracy | 487 | 94.94% | 0.219321 | 94.77% | 5.23% | 0.213518 |
| Lowest validation loss | 402 | 94.60% | 0.199384 | — | — | — |
| Final epoch | 500 | 94.76% | 0.222770 | 94.79% | 5.21% | 0.213233 |

The first epoch with the highest validation accuracy selects the primary model. The minimum-loss row is a validation diagnostic. The training study scored only the primary and epoch-500 checkpoints on the test set.

This branch trained 200 epochs locally in 99.4 minutes, or 102.5 with validation. It executed 2,543,895 student residual blocks. The complete trajectory includes 176,000 optimizer updates.

![Full training history](results/history.png)

The dashed line marks epoch 300. The loss axes use logarithmic scales. See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Comparison with the controls

Compared with C7, C9 made **27 fewer errors** at the validation-selected checkpoints and **1 fewer error** at epoch 500 on 10,000 images. Over epochs 461–500, the difference (C9 − C7) was -0.0745 percentage points in validation accuracy and -0.02666 in validation cross-entropy.

After the first full epoch of this intervention (301), validation accuracy moved from 94.10% to 94.24% and loss moved from 0.26565 to 0.22642. Within epochs 301–500, validation loss reached its minimum of 0.19938 at epoch 402.

Across the second survival change, mean validation accuracy over epochs 391–400 and 401–410 was 94.720% and 94.674% respectively. Mean loss went from 0.20691 to 0.20179.

| Epochs | Training loss | Validation loss | Validation accuracy | Calibration error |
|---|---:|---:|---:|---:|
| 301–310 | 0.05152 | 0.23881 | 94.162% | 3.508% |
| 311–350 | 0.03733 | 0.23073 | 94.264% | 3.397% |
| 351–375 | 0.02933 | 0.21821 | 94.446% | 3.210% |
| 376–390 | 0.02353 | 0.20999 | 94.764% | 2.984% |
| 391–400 | 0.02172 | 0.20691 | 94.720% | 2.945% |
| 401–410 | 0.04165 | 0.20179 | 94.674% | 2.843% |
| 411–460 | 0.03736 | 0.21057 | 94.701% | 3.059% |
| 461–500 | 0.03397 | 0.21817 | 94.745% | 3.143% |

### Checkpoint scores and training cost

| Case | Peak epoch | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 · Linear | 496 | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C6 · Immediate 0.40 | 496 | 5.35% | 5.25% | 94.7795% | 0.27094 | 3.717% | 50.2 |
| C6.5 · 0.40 → 0.30 | 494 | 5.56% | 5.33% | 94.8795% | 0.24166 | 3.362% | 49.8 |
| C7 · One teacher | 494 | 5.50% | 5.22% | 94.8190% | 0.24483 | 3.441% | 78.1 |
| C9 · Two teachers | 487 | 5.23% | 5.21% | 94.7445% | 0.21817 | 3.143% | 99.4 |

Selection uses the first maximum validation accuracy over all 500 epochs. Final scores use epoch 500. Late metrics average epochs 461–500, with calibration error measured in 15 equal-width confidence bins. Training minutes cover epochs 301–500, including any teacher passes and excluding validation.

![C9 and controls after the shared checkpoint](results/comparison.png)

Lines show trailing 10-epoch means. The dotted line marks the original learning-rate drop at epoch 376. Green shading starts at the second survival change at epoch 401.

These comparisons share one screened seed and a validation split already used for selection. Small differences may reflect numerical variability or checkpoint choice. Confirm them across matched seeds. A lower cross-entropy can reflect less confident mistakes even when accuracy falls.

## Reproduction

From the repository root, run `bash 'Option C Ablation/followup.sh' --case C9`. See the [follow-up study](../followup.md) and [full ablation](../README.md).
