# Option C optimization with 0.90 to 0.40 survival and early stopping

Does a gentler decline in residual-block survival lower CIFAR-10 validation cross-entropy while preserving or improving validation accuracy? This experiment changes the schedule and adds early stopping to [Option C](<../0.9-0.3 depth/README.md>). Batch size stays at 128.

<!-- RESULTS:START -->
## Results

The model completed **415 epochs**. Validation loss went 40 consecutive epochs without a new minimum. The final block’s survival probability at the stop was **0.4852**. The minimum-loss checkpoint at **epoch 252** achieved **0.204432 validation cross-entropy**, **93.84% validation accuracy**, and **93.70% test accuracy** (6.30% test error).

| Model and selection | Epoch | Survival | Validation loss | Accuracy | Calibration error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original C, best accuracy | 424 | 0.3914 | 0.240168 | 94.84% | 3.30% |
| Original C, final | 500 | 0.3000 | 0.224120 | 94.44% | 3.31% |
| 0.90–0.40, best loss | 252 | 0.6485 | 0.204432 | 93.84% | 2.71% |
| 0.90–0.40, best accuracy | 290 | 0.6104 | 0.248728 | 94.80% | 3.19% |
| 0.90–0.40, final | 415 | 0.4852 | 0.264879 | 94.44% | 3.83% |

## Did the schedule and stopping rule help?

**Loss.** Compared with the lower-loss of the two saved original C models (epoch 500), validation loss at the new primary checkpoint was 0.0197 lower. The original run retained only the accuracy-selected and final checkpoints. Its full loss trajectory cannot be reconstructed, so this comparison favors the new run’s ability to select directly on loss.

**Accuracy.** Compared with original C’s 94.84% peak validation accuracy, the new loss-selected checkpoint was 1.0000 percentage points lower. Comparing like-for-like accuracy-selected checkpoints, the new peak was 0.0400 percentage points lower. At the end of each run, validation accuracy was unchanged for the new run. Only the loss-selected checkpoint was scored on the test set for this experiment.

**Generalization.** At the primary checkpoint the clean training loss was 0.014560 and clean training accuracy was 99.62%. The validation minus training loss gap was 0.189871. A gap at one epoch cannot identify when overfitting began.

## Convergence and cost

Over epochs 366–415, validation loss averaged 0.26150 (SD 0.01089). Validation accuracy averaged 94.496% (SD 0.150 percentage points), versus 94.518% (SD 0.196) for original C over the same epochs. These describe fluctuations across epochs in one run. They do not estimate variation across seeds.

Training took 2.010 hours and training plus validation took 2.118 hours. The run used 146,080 updates and 6,652,161 training branch executions (45.538 per batch). It used 415 of the 500 available epochs. Original C used 7,567,630 branch executions. Branch counts approximate training work and exclude evaluation.

![Validation metrics and branch activity by epoch](results/curves.png)

The loss panel shows the last training phase because early loss can be much larger. Dots for original C mark the only two recoverable validation losses. The other panels compare observed metrics over each run’s actual duration.

See the [checkpoint comparison](results/comparison.csv), [epoch log](results/metrics.csv), [summary](results/summary.json), [settings](results/config.json), [original C reference](baseline.json) and [file hashes](results/provenance.json).
<!-- RESULTS:END -->

## Protocol

Train CIFAR-10 ResNet-110 from scratch with training and split seeds of 1. Keep the original 45,000/5,000/10,000 split, training-set normalization, random crop with four pixels of zero padding, and horizontal flipping. Use Nesterov SGD with momentum 0.9, weight decay 0.0001 and learning rates 0.1 through epoch 250, 0.01 through 375, then 0.001. Use 128 images per training and evaluation batch, no gradient accumulation, zero loader workers, four CPU threads and full precision.

For epoch `t = 1, …, 500` and block `l = 1, …, 54`:

```text
q(t) = 0.90 - 0.50 × (t - 1) / 499
p_l(t) = 1 - (l / 54) × (1 - q(t))
```

The decline is linear from the first epoch. It reaches 0.40 only if all 500 epochs run. Early stopping leaves the original denominator in place. Every training minibatch draws one independent gate per block shared across images. A closed gate skips the residual convolutions and BatchNorm. Validation and test inference use all branches, scaling each residual by its checkpoint-epoch probability.

**Primary outcome.** Select the first minimum validation cross-entropy across all epochs. Compute mean unsmoothed cross-entropy over images, including the short last batch. After epoch 375, start counting consecutive epochs without a strict improvement over the all-time best. Stop at 40 such epochs (earliest stop at 415) or 500, whichever comes first. A tie does not reset patience. Reload the loss-selected checkpoint for the final test evaluation.

**Secondary outcomes.** Keep the first highest-validation-accuracy checkpoint and the last epoch separately. Record validation accuracy, calibration error (15 equal-width confidence bins), training loss and accuracy under augmentation and gating, per-block executions, gradient magnitude, and time per epoch. Recheck the saved models on clean training and validation images. Only the primary model receives a test evaluation, after selection. Training time excludes validation, checkpoint writes and final checks. Total epoch time includes validation. Original C evaluated the test set every epoch, so its total epoch times cover more work.

## Running and recovery

From the repository root, use the existing isolated Python environment and extracted CIFAR-10 dataset. The launcher directs outputs and caches into this directory. It reads the shared model, data, and training utilities without modifying them.

```bash
bash '0.9-0.4 Optimizations/run.sh' --list
bash '0.9-0.4 Optimizations/run.sh' --baseline
bash '0.9-0.4 Optimizations/run.sh' --smoke
bash '0.9-0.4 Optimizations/run.sh'
```

The original two local Option C checkpoints are only needed to recompute `baseline.json`. The smoke test uses four minibatches per phase for two epochs in `runs/smoke/`. The full run uses `runs/seed-1/`. Existing checkpoints are protected from accidental overwrites.

For the detached run, follow `logs/training.log`. Stop with SIGINT to the active PID in `runs/seed-1/status.json`. Resume using `bash '0.9-0.4 Optimizations/run.sh' --resume`. The latest completed epoch in `last.pt` contains optimizer, model, RNG and loader states, metrics, and both selected models. An unfinished epoch is repeated. The individual `best_loss.pt` and `best_accuracy.pt` files include epoch-specific scales. Use `--report` to verify and rebuild a completed run’s report.

## Interpretation limits

The endpoint was motivated by prior validation results. This is an exploratory single-seed comparison on a reused validation split. The new schedule changes probabilities throughout training, alters the expected computation per batch and changes inference scales. Early stopping can also change the number of updates. This combined experiment cannot isolate which change caused a difference. A matched run without early stopping and repeated seeds would help separate those effects. Original C’s minimum validation cross-entropy over all epochs is unknown.
