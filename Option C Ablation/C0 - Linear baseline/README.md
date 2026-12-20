# C0 · Seed 7 baseline for the Option C ablation

**Use 5.29% test error at epoch 496 as the primary C0 comparison for C1–C5.** This was the first checkpoint to reach 95.10% validation accuracy. For comparisons at exactly 500 epochs, use **5.22% test error**. The two checkpoints differ by seven correct predictions on the 10,000-image test set.

Seed 7 completed 500 epochs on December 20, 2026. All five interventions start from its verified **epoch-300 checkpoint** and begin changing training at or after epoch 301. The [seed screen](seed-screen/README.md) explains how Seed 7 was selected and compares it with the first C0 attempt, paused at epoch 405. The historical 0.90 → 0.40 reference is a separate completed run.

## Completed ablation

All five branches finished. C4 led on validation-selected test error by one image over C0. C1 led at epoch 500 by three images. C0 retained the highest mean validation accuracy over epochs 461–500 (94.829%). See the [six-case analysis](../README.md) and [paired error counts](../analysis/paired-errors.csv) before interpreting the rankings.

![Selected and final test error and post-300 training time for all six cases](../analysis/overview.png)

## Which checkpoint should each comparison use?

| Role | Epoch | Last-block survival | Validation loss | Validation accuracy | Test loss | Test accuracy | Test error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lowest validation loss | 252 | 0.6485 | **0.230851** | 93.36% | — | — | — |
| Frozen teacher for C4 and C5 | 283 | 0.6174 | 0.260002 | 94.48% | — | — | — |
| Shared training state | 300 | 0.6004 | 0.265653 | 94.10% | — | — | — |
| Highest validation accuracy | 496 | 0.4040 | 0.240117 | **95.10%** | 0.233732 | **94.71%** | **5.29%** |
| Final epoch | 500 | 0.4000 | 0.242247 | 94.84% | 0.235780 | **94.78%** | **5.22%** |

Loss is mean cross-entropy per image. A dash indicates no test evaluation. The runner reloaded the accuracy, loss and final checkpoints and reproduced their validation scores. It scored only the accuracy-selected and final checkpoints on test. Expected calibration error over 15 equal-width confidence bins was 3.24% on validation and 3.43% on test at epoch 496, versus 3.31% and 3.39% at epoch 500. See the [verified scores and model hashes](seed-screen/results/summary.json).

## Comparison with the three completed controls

All four runs used CIFAR-10 ResNet-110 and 500 epochs. Fixed 0.50 and fixed 0.45 refer to **final-block survival held constant over time**. Both still randomly skip residual branches, with probabilities varying by depth. The separate constant-depth network in the repository executes every block.

| Run and history | First peak epoch | Peak validation accuracy | Test error at peak | Final validation accuracy | Final test error | Training branch executions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Fixed 0.50](../../results/cifar110/cifar10-d110-linear-p050/seed-1/metrics.csv) | 418 | 94.68% | 5.50% | 94.48% | 5.30% | 7,084,073 |
| [Fixed 0.45](../../results/cifar10-p045/cifar10-d110-linear-p045/seed-1/metrics.csv) | 465 | 94.60% | 5.77% | 94.38% | 5.83% | 6,842,682 |
| [0.90 → 0.40 reference](<../../0.9-0.4 Optimizations/results/full-500/metrics.csv>) | 495 | 94.92% | **5.25%** | 94.74% | 5.34% | 7,809,689 |
| [C0 · Seed 7](seed-screen/results/metrics.csv) | 496 | **95.10%** | 5.29% | **94.84%** | **5.22%** | 7,810,881 |

![Test error at the first validation accuracy peak and at epoch 500 for all four runs](results/baseline-test.png)

**Checkpoint choice changes the ranking.** With the same validation-accuracy rule, Seed 7 made 21 fewer test errors than fixed 0.50 and 48 fewer than fixed 0.45. It made four more than the [reference at epoch 495](<../../0.9-0.4 Optimizations/results/full-500/comparison.csv>). At epoch 500, Seed 7 made 8, 61 and 12 fewer errors respectively. The reference study originally selected by loss. Here we use its accuracy-selected checkpoint to match C0.

### Learning and computation

![Full and late validation accuracy, training loss and active branches for the four completed runs](results/baseline-four.png)

The left panels show all epochs and the right panels start at 251. Lines show trailing means of up to ten epochs, restarting at the learning-rate drops marked by dotted lines. The dashed vertical line marks epoch 300. The two declining schedules overlap closely in branch activity.

The fixed runs ended with lower training loss. Seed 7 still reached the highest validation accuracy. Training loss measures predictions on augmented minibatches with randomly skipped branches. Validation uses the complete network. Seed 7 executed about 10.3% more training branches than fixed 0.50. Counts for the fixed runs are reconstructed from the recorded mean active branches and 352 batches per epoch. These counts exclude evaluation and do not measure GPU time.

### Did Seed 7 reduce validation loss?

![Validation cross-entropy and training accuracy for Seed 7 and the historical reference, including individual epochs and trailing averages](results/baseline-detail.png)

Only the two declining schedules logged per-epoch validation loss and training accuracy. Faint lines show individual epochs. The fixed-run archives provide validation error, converted to accuracy as 100% minus error in the four-run chart.

**Seed 7 improved final accuracy while finishing with slightly higher validation loss than the reference** (0.242247 versus 0.238122). Seed 7's minimum loss came at epoch 252. Mean loss rose from 0.23608 over epochs 251–260 to 0.28154 over 331–350, then declined to 0.25104 over 461–500. Mean validation accuracy in the last 40 epochs reached 94.829%, compared with 94.692% for the reference. Cross-entropy also reflects confidence, so an accuracy gain alone cannot establish better calibration or less overfitting.

## Handoff to C1–C5

The local [epoch-300 state](runs/seed-7/shared.pt) contains model weights, BatchNorm buffers, optimizer momentum, random and data-loader states, history, and the two selected snapshots through epoch 300. The [manifest](runs/seed-7/shared.json) and [winner record](seed-screen/winner.json) identify the source. The first 300 saved epochs match the completed C0 trajectory exactly. The verified SHA-256 digest is

```text
91c86a082a700f343fa54c48c62d3e0a51a946100ae2f174222b89faa873f322
```

At the handoff, training accuracy was 99.46%, training loss was 0.01862 and the model had completed 105,600 updates. **C4 and C5 must use the epoch-283 accuracy snapshot inside the shared state.** The final best-accuracy file contains epoch 496, which would introduce information from later training.

| Case | Change after the shared state | Comparison |
| --- | --- | --- |
| C0 | Continue linear survival and standard learning-rate steps | Control for every branch |
| C1 | Reach survival 0.40 at epoch 400 and hold it | C1 versus C0 |
| C2 | Replace the second step with cosine decay over epochs 350–400 | C2 versus C0 |
| C3 | Combine the plateau and cosine decay | C3 versus C1 and C2 |
| C4 | Add the frozen teacher to C0 | C4 versus C0 |
| C5 | Add the same teacher to C3 | C5 versus C3 |

Compare each branch with C0 under the same checkpoint rule, then compare the endpoints separately. All branches can select a checkpoint from the shared first 300 epochs. Report the best post-300 accuracy as well if that occurs. For error, a positive improvement in percentage points is C0 error minus branch error. For the interaction between the schedules, compare the accuracy gain of C3 over C2 with the gain of C1 over C0.

| C0 measurement | Epochs 301–500 |
| --- | ---: |
| Mean validation accuracy | 94.5433% |
| Mean validation loss | 0.265416 |
| Optimizer updates | 70,400 |
| Student branch executions | 2,833,847 |
| Training time | 52m 14s |
| Training plus validation | 55m 25s |

Use these 200 epochs for incremental cost comparisons. Include teacher inference time for C4 and C5. The plateau also changes the rate of survival decline and total computation. The six cases cannot isolate every interaction. The same validation split selected both the seed and the checkpoint, so this is a comparison conditional on one selected trajectory. Repeated matched seeds would be needed to estimate run-to-run uncertainty.

## Reproduction and cost

- **Data.** CIFAR-10 with split seed 1, 45,000 training, 5,000 validation and 10,000 test images. Training uses training-set normalization, random crops with four pixels of padding and horizontal flips.
- **Optimizer.** Training seed 7, batch size 128, 352 updates per epoch, Nesterov SGD, momentum 0.9, weight decay 0.0001 and hard-label cross-entropy. No early stopping, plateau, cosine decay or teacher. Learning rate is 0.1 through epoch 250, 0.01 through 375 and 0.001 through 500.
- **Survival.** For epoch t from 1 to 500, q(t) = 0.90 − 0.50 × (t − 1) / 499. Block l from 1 to 54 survives with probability 1 − (l / 54) × (1 − q(t)). Each block draws one gate per minibatch. Evaluation runs all branches and scales each residual by its checkpoint probability.
- **Environment.** RTX 5080 Laptop GPU, Python 3.13.16, PyTorch 2.8.0+cu128, CUDA 12.8, four CPU threads and zero loader workers. The [configuration](seed-screen/results/config.json) records source hashes.
- **Budget.** Seed 7 used 176,000 updates, 2h 23m 30s of training and 2h 31m 30s including validation. The [entire screen](seed-screen/total-cost.json) used 910 epochs and 4h 49m 33s including validation. Five 200-epoch continuations brought the study to 1,910 epochs, excluding the earlier paused attempt.

From the repository root, rebuild the charts with `.venv/bin/python -B 'Option C Ablation/C0 - Linear baseline/plot_baseline.py'`. To launch a future branch from Seed 7, use `bash 'Option C Ablation/screen.sh' --case C1` with the appropriate case identifier. The original `run.sh` uses Seed 1. See the [study protocol](../README.md) and [selection report](seed-screen/README.md) for recovery and selection details.

## Archived Seed 1 attempt

<!-- RESULTS:START -->
The original C0 run paused at epoch 405. Its [matched comparison with Seed 7](seed-screen/README.md#seed-7-versus-paused-seed-1), [log](logs/training.log) and [status](runs/seed-1/status.json) remain separate from the selected baseline. The earlier [loss](results/loss-comparison.png), [training](results/training-comparison.png) and [validation](results/validation-comparison.png) plots compare the paused attempt with the historical reference.
<!-- RESULTS:END -->
