# C6 · Immediate plateau

Does reaching 0.40 in one step improve convergence over the gradual C1 ramp?

**C6 reached high validation accuracy earlier, but the loss improvement was short-lived.** Using complete 20-epoch windows after the fork, C6 first averaged 94.8% validation accuracy at epoch 404. [C1](<../C1 - Survival plateau/README.md>) reached the same threshold at 494. C6 also saved about two minutes of training over epochs 301–500.

The lowest loss came immediately at epoch 301. During every one of the final 40 epochs, C6 had lower training loss and higher validation loss than C1. Their late validation accuracies were within 0.011 percentage points. C6 made fewer test errors at the validation-selected checkpoint, while C1 led at epoch 500. The earlier crossing did not translate into a lasting lead.

The [0.40 → 0.30 follow-up](<../C6.5 - Two-step plateau 0.40 to 0.30/README.md>) tested whether a second reduction could contain the late rise. It lowered validation loss relative to C6 throughout epochs 401–500, with more test errors under both selection rules.

## Design

C6 retains the first 300 epochs of the [Seed 7 baseline](<../C0 - Linear baseline/README.md>). At epoch 301 the deepest block’s survival probability drops from 0.6004 to 0.40 and stays there through epoch 500. Survival still declines linearly across the 54 blocks. The expected number of active blocks per training minibatch falls from 43.01 to 37.50. Evaluation uses all blocks with checkpoint-specific residual scaling.

The learning rate is 0.01 at epoch 301 and falls to 0.001 at epoch 376. C6 uses hard-label cross-entropy. C0 reaches 0.40 at epoch 500 and C1 reaches it at 400. C6 gets 75 epochs at 0.40 before the learning rate drops. It also executes fewer blocks on average, so this comparison changes both transition timing and cumulative regularization.

<!-- RESULTS:START -->
## Verified checkpoints

| Selection | Epoch | Validation accuracy | Validation loss | Test accuracy | Test error | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| Highest validation accuracy | 496 | 95.00% | 0.260484 | 94.65% | 5.35% | 0.248836 |
| Lowest validation loss | 301 | 94.36% | 0.220830 | — | — | — |
| Final epoch | 500 | 94.78% | 0.264682 | 94.75% | 5.25% | 0.251994 |

This branch trained 200 epochs locally in 50.2 minutes, or 53.5 with validation. It executed 2,640,573 student residual blocks. The complete trajectory includes 176,000 optimizer updates.

![Full training history](results/history.png)

The dashed line marks epoch 300. The loss axes use logarithmic scales. See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Comparison with the controls

Compared with C1, C6 made **13 fewer errors** at the validation-selected checkpoints and **6 more errors** at epoch 500 on 10,000 images. Over epochs 461–500, the difference (C6 − C1) was -0.011 percentage points in validation accuracy and +0.00586 in validation cross-entropy. After the first full epoch of this intervention (301), validation accuracy moved from 94.10% to 94.36% and loss moved from 0.26565 to 0.22083. Within epochs 301–500, validation loss reached its minimum of 0.22083 at epoch 301.

| Epochs | Training loss | Validation loss | Validation accuracy | Calibration error |
|---|---:|---:|---:|---:|
| 301–310 | 0.05451 | 0.23577 | 94.138% | 3.527% |
| 311–350 | 0.04254 | 0.25907 | 94.099% | 3.826% |
| 351–375 | 0.03613 | 0.26498 | 94.212% | 3.871% |
| 376–400 | 0.02601 | 0.25384 | 94.752% | 3.539% |
| 401–460 | 0.02108 | 0.26563 | 94.820% | 3.612% |
| 461–500 | 0.01890 | 0.27094 | 94.779% | 3.717% |

| Case | Peak epoch | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 · Linear | 496 | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C1 · Ramp to 400 | 464 | 5.48% | 5.19% | 94.7900% | 0.26508 | 3.593% | 52.3 |
| C6 · Immediate plateau | 496 | 5.35% | 5.25% | 94.7795% | 0.27094 | 3.717% | 50.2 |

Selection uses the first maximum validation accuracy over all 500 epochs. Final scores use epoch 500. Late metrics average epochs 461–500, with calibration error measured in 15 equal-width confidence bins. Training minutes cover epochs 301–500, including any teacher passes and excluding validation.

![C6 and controls after the shared checkpoint](results/comparison.png)

Lines show trailing 10-epoch means. The dotted line marks the original learning-rate drop at epoch 376.

These comparisons share one screened seed and a validation split already used for selection. Small differences may reflect numerical variability or checkpoint choice. Confirm them across matched seeds. A lower cross-entropy can reflect less confident mistakes even when accuracy falls.

## Reproduction

The current queue reads C6 as a completed control. Its original launcher is archived locally under `.archive/immediate-plateau/` in the ablation directory. To reproduce the cross-run figures from saved metrics, run `../.venv/bin/python -B training_overview.py` from `Option C Ablation/`. See the [follow-up study](../followup.md) and [full ablation](../README.md).
