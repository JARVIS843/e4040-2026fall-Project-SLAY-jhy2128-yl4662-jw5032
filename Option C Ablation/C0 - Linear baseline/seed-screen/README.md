# C0 seed screen · Seed 7 selected

**Seed 7 ranked third at epoch 30 and first at epoch 100.** It finished 500 epochs and supplied the [C0 ablation baseline](../README.md). At the original Seed 1 stopping point, Seed 7 achieved 94.64% validation accuracy versus 94.06% for Seed 1. The gain was 29 correct predictions on the same 5,000 validation images.

## Seed 7 versus paused Seed 1

The original [Seed 1 attempt](paused-seed-1.csv) stopped at epoch 405. It was excluded from the ten candidates. The plot truncates [Seed 7](seed-7.csv) at the same epoch. Both runs used split seed 1, the same model, survival probabilities and learning-rate schedule. Training seeds changed initialization, shuffling, augmentation and block sampling.

![Seed 7 and paused Seed 1 through epoch 405, showing validation accuracy, validation loss and training loss](matched-seeds.png)

Faint curves show individual epochs. Bold curves show trailing means of up to ten epochs, restarting at the learning-rate drops at 251 and 376. The dashed vertical line marks epoch 300. The right panels zoom in from epoch 251.

| Epochs | Seed 1 accuracy | Seed 7 accuracy | Change in points | Seed 1 loss | Seed 7 loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 21–30 | 84.468% | 85.260% | +0.792 | 0.498241 | 0.469391 |
| 91–100 | 89.102% | 89.034% | −0.068 | 0.373126 | 0.378097 |
| 281–300 | 93.812% | 94.099% | +0.287 | 0.283289 | 0.269745 |
| 300 | 93.98% | 94.10% | +0.12 | 0.292472 | 0.265653 |
| 376–405 | 94.048% | 94.638% | +0.590 | 0.291024 | 0.261993 |
| 405 | 94.06% | 94.64% | +0.58 | 0.283804 | 0.262598 |

The table uses validation metrics, averaged over each named window. Seed 7 trailed slightly at the second screening window but led after the learning-rate drops. Over epochs 376–405, it reduced mean validation loss by 0.02903 and mean training loss from 0.01845 to 0.01643. Through epoch 405, its peak validation accuracy was 94.86% at epoch 394, compared with 94.22% at epoch 384 for Seed 1. Minimum validation losses were much closer, 0.230851 at epoch 252 versus 0.231382 at epoch 253.

The paused run has no matched epoch-500 or verified test result. These data cannot tell us how that run would have finished or whether the seed alone caused the difference.

## How Seed 7 advanced

Training seeds 2–11 each ran 30 epochs. The top three resumed through epoch 100, and the winner continued through epoch 500. Each stage ranked mean validation accuracy over the last ten epochs, followed by lower mean validation cross-entropy and then smaller seed number. No test scores entered either decision.

| Rank at 30 | Training seed | Accuracy, 21–30 | Loss, 21–30 | Accuracy, 91–100 | Loss, 91–100 | Rank at 100 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | [Seed 5](seed-5.csv) | 85.542% | 0.452137 | 88.562% | 0.401208 | 2 |
| 2 | [Seed 4](seed-4.csv) | 85.528% | 0.460745 | 88.382% | 0.411383 | 3 |
| 3 | [Seed 7](seed-7.csv) | 85.260% | 0.469391 | 89.034% | 0.378097 | 1 |
| 4 | [Seed 10](seed-10.csv) | 85.194% | 0.458423 | — | — | — |
| 5 | [Seed 2](seed-2.csv) | 85.144% | 0.470878 | — | — | — |
| 6 | [Seed 11](seed-11.csv) | 85.100% | 0.470986 | — | — | — |
| 7 | [Seed 8](seed-8.csv) | 84.982% | 0.469498 | — | — | — |
| 8 | [Seed 9](seed-9.csv) | 84.914% | 0.464920 | — | — | — |
| 9 | [Seed 3](seed-3.csv) | 84.668% | 0.480954 | — | — | — |
| 10 | [Seed 6](seed-6.csv) | 84.450% | 0.490632 | — | — | — |

Seed 5 led the [first stage](ranking-30.csv). Seed 7 overtook it by 0.472 percentage points in the [finalist round](ranking-100.csv). Compared with the separate [historical 0.90 → 0.40 reference](<../../../0.9-0.4 Optimizations/results/full-500/metrics.csv>), Seed 7 was 0.222 points ahead over epochs 21–30 and 0.132 points behind over 91–100. The reference was a benchmark, and promotion depended on rank among candidates. The seven eliminated seeds have no later scores. The screen cannot establish which seed would have won after 500 epochs.

<!-- RESULTS:START -->
## Completed results for training seed 7

| Selection | Epoch | Validation loss | Validation accuracy | Test accuracy | Test error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Highest validation accuracy | 496 | 0.240117 | 95.10% | 94.71% | 5.29% |
| Lowest validation loss | 252 | 0.230851 | 93.36% | — | — |
| Final epoch | 500 | 0.242247 | 94.84% | 94.78% | 5.22% |

The full trajectory used 176,000 updates and 7,810,881 student branch executions. Seed 7 trained for 500 epochs in 143.5 minutes (151.5 including validation).

![Training and validation history](results/history.png)

The dashed line marks the shared checkpoint. Loss axes are logarithmic.

See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

## Cost and records

The screen ran from December 19 at 9:59:52 pm to December 20, 2026 at 2:41:41 am EST. It used 300 initial epochs, 210 additional finalist epochs and 400 additional winner epochs. The [total cost](total-cost.json) was 910 epochs, 15,082,049 training branch executions, 4h 35m 04s of training and 4h 49m 33s including validation. The timing counters sum intervals inside epochs. The wall clock shows a shorter span, so the recorded durations and timestamps should be treated separately.

The [selection record](winner.json) points to the verified shared checkpoint. The [C0 report](../README.md) contains the four-run comparison and branch instructions. Rebuild the matched plot from the repository root with `.venv/bin/python -B 'Option C Ablation/C0 - Linear baseline/plot_baseline.py'`.
