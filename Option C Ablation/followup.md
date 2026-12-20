# Two-step survival schedule · 0.40 then 0.30 · Seed 7

<!-- REVIEW:START -->
**C9 was the strongest of the five completed follow-ups under both checkpoint rules.** Its single student made 523 mistakes on 10,000 test images at the validation-selected checkpoint and 521 at epoch 500. Relative to the C6.5 control, those are improvements of 33 and 12 images. The margin over the original linear C0 was six and one.

## What changed after the fork?

| Comparison | Observation | Interpretation |
|---|---|---|
| C7 vs C6.5 | Higher validation loss in 185 of 200 epochs, 11 fewer final test mistakes | The single teacher improved final classification despite worse loss. |
| C8 vs C6.5 | Lower validation loss in 25 of 25 epochs at the earlier rate, then 1 of the next 25 | The gain faded once both rates reached 0.001. |
| C7.5 vs C6.5 | Higher validation loss throughout the 64 teacher-active epochs, one fewer final test mistake | The delayed teacher added little to the hard-label control. |
| C9 vs C7 | Lower validation loss in all 200 epochs, 27 fewer selected and one fewer final test mistake | The clearest effect of the second teacher was on probability estimates. |
| C9.5 vs C7.5 | Lower validation loss in 2 of 64 teacher-active epochs, three more final test mistakes | The second teacher added 6.2 minutes with no consistent gain. |

![Validation loss and accuracy for early and delayed teachers against C6.5](analysis/teacher-histories.png)

The left panels hold the early weight schedule fixed. The right panels hold the delayed schedule fixed. Shading marks positive delayed teacher weight at epochs 411–474. The delayed runs inherit C6.5 through epoch 400. Both reached minimum validation loss at 403 during the hard-label interval. The near-overlap on the right continues after the teachers switch on. Comparing across columns also changes teacher identity and maximum weight.

## Training cost

| Execution order | Restored state | New epochs | Training minutes | Including validation |
|---|---|---:|---:|---:|
| C7 | C0 at 300 | 200 | 78.14 | 81.38 |
| C8 | C6.5 at 350 | 150 | 37.45 | 40.05 |
| C7.5 | C6.5 at 400 | 100 | 33.51 | 35.17 |
| C9 | C0 at 300 | 200 | 99.44 | 102.46 |
| C9.5 | C6.5 at 400 | 100 | 39.70 | 41.25 |

Restoring the later C6.5 checkpoints saved 250 epochs across these branches. The **750 newly trained epochs** took 4 h 48 min 15 s of training and 5 h 00 min 19 s including validation, summed from the unrounded epoch timers. This excludes checkpoint verification, test evaluation, queue overhead and Phase 3. The score table below includes reused epochs to compare equal 200-epoch windows. See the [full training data summary](analysis/training-summary.csv).

All five branches completed and passed verification. The queue also completed [Phase 3](<Phase 3 - Inference/README.md>) automatically. That separate report contains the frozen-model comparisons.
<!-- REVIEW:END -->

## Design and reports

The final block uses 0.40 for epochs 301–400 and 0.30 for epochs 401–500. The [C6.5 rerun](<C6.5 - Two-step plateau 0.40 to 0.30/README.md>) is the control for C7, C8 and C7.5. C7.5 restores C6.5 at epoch 400 and uses its epoch-403 teacher from 411 to 474. C9 uses the same decaying teacher weight as C7 and changes only the teacher predictions. C9.5 uses the same initial state and delayed schedule as C7.5 with 25% of its teacher probability mass from C0 epoch 283 and 75% from C6.5 epoch 403.

[C6](<C6 - Immediate plateau/README.md>) is the verified historical reference. It switched to 0.40 at epoch 301 and stayed there through epoch 500.

| Experiment | Question | Results |
|---|---|---|
| [C7 - 0.40 to 0.30 and decaying distillation](<C7 - 0.40 to 0.30 and decaying distillation/README.md>) | Can a frozen teacher improve convergence as survival drops to 0.30? | Verified |
| [C8 - 0.40 to 0.30 and earlier learning rate](<C8 - 0.40 to 0.30 and earlier learning rate/README.md>) | Does reducing the learning rate 25 epochs earlier improve late convergence? | Verified |
| [C7.5 - 0.40 to 0.30 and delayed distillation](<C7.5 - 0.40 to 0.30 and delayed distillation/README.md>) | Can a short period of low-weight distillation preserve the early loss improvement at 0.30? | Verified |
| [C9 - 0.40 to 0.30 and ensemble teacher](<C9 - 0.40 to 0.30 and ensemble teacher/README.md>) | Does adding the epoch-252 teacher to the epoch-283 teacher improve on C7? | Verified |
| [C9.5 - 0.40 to 0.30 and delayed ensemble distillation](<C9.5 - 0.40 to 0.30 and delayed ensemble distillation/README.md>) | Does a delayed ensemble improve on C7.5’s single teacher while preserving late accuracy? | Verified |

## Verified scores

| Case | Peak epoch | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 · Linear | 496 | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C6 · Immediate 0.40 | 496 | 5.35% | 5.25% | 94.7795% | 0.27094 | 3.717% | 50.2 |
| C6.5 · 0.40 → 0.30 | 494 | 5.56% | 5.33% | 94.8795% | 0.24166 | 3.362% | 49.8 |
| C7 · One teacher | 494 | 5.50% | 5.22% | 94.8190% | 0.24483 | 3.441% | 78.1 |
| C8 · Earlier LR drop | 494 | 5.50% | 5.32% | 94.6640% | 0.24201 | 3.448% | 50.3 |
| C7.5 · Delayed teacher | 425 | 5.44% | 5.32% | 94.8825% | 0.24231 | 3.378% | 59.2 |
| C9 · Two teachers | 487 | 5.23% | 5.21% | 94.7445% | 0.21817 | 3.143% | 99.4 |
| C9.5 · Delayed ensemble | 496 | 5.42% | 5.35% | 94.8810% | 0.24281 | 3.384% | 65.4 |

Selection uses the first maximum validation accuracy over all 500 epochs. Final scores use epoch 500. Late metrics average epochs 461–500, with calibration error measured in 15 equal-width confidence bins. Training minutes cover epochs 301–500, including any teacher passes and excluding validation. C8’s time here includes 50 epochs reused from C6.5. C7.5’s time here includes 100 epochs reused from C6.5. C9.5’s time here includes 100 epochs reused from C6.5.

These comparisons share one screened seed and a validation split already used for selection. Small differences may reflect numerical variability or checkpoint choice. Confirm them across matched seeds. A lower cross-entropy can reflect less confident mistakes even when accuracy falls.

## Phase 3

The [Phase 3 report](<Phase 3 - Inference/README.md>) covers frozen models, temperature scaling and probability ensembles. All training scores above use one student with its original predictions.

Run `bash 'Option C Ablation/followup.sh'` from the repository root for the queue and subsequent inference study. The [full ablation](README.md) documents the shared Seed 7 checkpoint and CIFAR-10 split.
