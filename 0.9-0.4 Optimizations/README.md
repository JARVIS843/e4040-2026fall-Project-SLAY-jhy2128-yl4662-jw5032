# Option C optimization with 0.90 to 0.40 survival

We trained CIFAR-10 ResNet-110 with a gentler survival schedule than [Option C](<../0.9-0.3 depth/README.md>). The original early-stopping rule halted training at epoch 415. We then continued the same run for 85 more epochs to see whether further training improved validation loss or accuracy.

## Training histories for all five settings

The continued 0.90 → 0.40 run had the lowest test error **when selecting by validation accuracy** (5.25% at epoch 495). At the final epoch, fixed 0.50 had the lowest test error (5.30% versus 5.34% for the continued run). That final gap amounts to four images out of 10,000 in this single-seed comparison.

| Final-block survival | Last epoch | First epoch at peak validation accuracy | Peak validation accuracy | Test error at that peak | Test error at last epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original 0.50](../results/cifar110/cifar10-d110-linear-p050/seed-1/metrics.csv) | 500 | 418 | 94.68% | 5.50% | **5.30%** |
| [Fixed 0.45](../results/cifar10-p045/cifar10-d110-linear-p045/seed-1/metrics.csv) | 500 | 465 | 94.60% | 5.77% | 5.83% |
| [0.90 → 0.30](<../0.9-0.3 depth/results/cifar10-d110-linear-p090-to-p030/seed-1/metrics.csv>) | 500 | 424 | 94.84% | 5.52% | 5.61% |
| [0.90 → 0.40, early stop](results/metrics.csv) | 415 | 290 | 94.80% | 5.75% | 5.47% |
| [0.90 → 0.40, continued](results/full-500/metrics.csv) | 500 | 495 | **94.92%** | **5.25%** | 5.34% |

The table uses the same accuracy-based selection rule for all five rows. The original 0.90 → 0.40 experiment selected by validation loss, which still picks epoch 252. The [checkpoint scores](results/full-500/comparison.csv) include both rules.

### Training loss and classification error

The two 0.90 → 0.40 histories share every epoch through 415. Purple shows that shared history up to the dashed line. Red follows the same run for the remaining 85 epochs. Dotted lines mark learning-rate reductions at epochs 251 and 376.

![Training loss, validation error and test error for all five settings, with full histories on the left and epochs 251–500 on the right](results/full-500/training-histories.png)

Curves show trailing 10-epoch means, restarting at each learning-rate change. Diamonds show individual test evaluations for 0.90 → 0.40 at epochs 252, 290, 415, 495 and 500. The earlier three runs recorded test error every epoch but did not log per-epoch validation loss. The [validation loss chart below](#late-training) therefore covers only the 0.90 → 0.40 run.

### Survival and branch activity

![Final-block survival probability and observed active residual branches per minibatch across all five settings](results/full-500/survival-histories.png)

The left panel shows the scheduled probability for the last block. The right panel shows the observed number of active branches out of 54 per batch, averaged over the same trailing windows. At the early stop, final-block survival was 0.4852. Only the continuation reached 0.40.

To rebuild both figures from the archived CSVs and configurations, run `.venv/bin/python -B '0.9-0.4 Optimizations/plot_histories.py'` from the repository root.

<!-- FULL:START -->
## What changed after epoch 415?

Training reached **epoch 500** and final-block survival **0.40**. The epoch-500 model scored **94.66% test accuracy** (5.34% error). The primary model, selected by lowest validation loss, came from epoch 252 and scored **93.70%**. Selecting by highest validation accuracy chose epoch 495 with **94.75%** test accuracy.

| Epoch budget | Selection | Epoch | Survival | Validation loss | Validation accuracy | Test accuracy | Test error |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 415 | Lowest loss | 252 | 0.6485 | 0.204432 | 93.84% | 93.70% | 6.30% |
| 415 | Highest accuracy | 290 | 0.6104 | 0.248728 | 94.80% | 94.25% | 5.75% |
| 415 | Endpoint | 415 | 0.4852 | 0.264879 | 94.44% | 94.53% | 5.47% |
| 500 | Lowest loss | 252 | 0.6485 | 0.204432 | 93.84% | 93.70% | 6.30% |
| 500 | Highest accuracy | 495 | 0.4050 | 0.234892 | 94.92% | 94.75% | 5.25% |
| 500 | Endpoint | 500 | 0.4000 | 0.238122 | 94.74% | 94.66% | 5.34% |

**Checkpoint selection.** During epochs 416–500, the lowest validation loss was 0.234892 at epoch 495 and the highest validation accuracy was 94.92% at epoch 495. Across all 500 epochs, the best loss was unchanged and peak accuracy was 0.12 percentage points higher compared with the first 415 epochs. Rows with the same epoch refer to the same model.

**Endpoint comparison.** Relative to epoch 415, epoch 500 validation loss was 0.026756 lower, validation accuracy was 0.30 percentage points higher, and test accuracy was 0.13 percentage points higher.

### Late training

| Epochs | Mean validation loss | Mean validation accuracy |
| --- | ---: | ---: |
| 376–415 | 0.257575 | 94.555% |
| 461–500 | 0.247001 | 94.692% |

![Validation cross-entropy and accuracy before and after the stop](results/full-500/validation.png)

The light lines show individual epochs and the dark lines show trailing 10-epoch means. Dots mark the best validation scores. The dotted line marks the learning-rate drop at epoch 376, and shading covers the continuation after the dashed line at 415.

**Additional cost.** The remaining 85 epochs added 29,920 updates and 1,157,528 residual branch executions. They required 21.9 minutes of training and 23.3 minutes including validation. The comparison uses the same seed and training trajectory. It does not estimate the benefit of extra epochs across seeds.

See the [full metrics](results/full-500/metrics.csv), [checkpoint scores](results/full-500/comparison.csv), [summary](results/full-500/summary.json), [configuration](results/full-500/config.json) and [provenance](results/full-500/provenance.json).
<!-- FULL:END -->

## Did early stopping cut training short?

**For accuracy, yes.** Selecting the highest validation accuracy moved the checkpoint from epoch 290 to 495. That amounts to six more correct predictions on the 5,000 validation images. Test accuracy under this selection rule rose from 94.25% to 94.75%, a gain of 0.50 percentage points. The smaller 0.13-point gain in the table compares the two endpoints directly.

**For the original loss objective, the selected model stayed the same.** Loss improved late in training, but even the best additional epoch remained above epoch 252’s loss of 0.204432. Cross-entropy accounts for the probability assigned to the true class, so a model can classify more images correctly while scoring worse on loss. The late improvement shows there was still progress at epoch 415. It does not establish that the model had converged by epoch 500.

### How did this compare with Option C?

With both runs trained for 500 epochs and checkpoints selected by validation accuracy, [original Option C](<../0.9-0.3 depth/results/cifar10-d110-linear-p090-to-p030/seed-1/summary.json>) reached 94.84% validation and 94.48% test accuracy at epoch 424. The 0.90–0.40 schedule gained 0.08 and 0.27 percentage points respectively. At epoch 500, however, its validation loss was **higher** than [Option C’s](baseline.json) (0.238122 versus 0.224120). The schedule did not reduce final validation loss in this run.

## Continuation protocol

We restored model weights, optimizer state, random number generators and data loader state from epoch 415. We set patience to 501 to prevent another stop while retaining the original wait counter. Each additional epoch processes 45,000 training images in 352 batches at learning rate 0.001. The survival schedule keeps its original epoch index and reaches 0.40 at epoch 500.

We compare the first minimum validation loss, the first maximum validation accuracy, and the last checkpoint available under each budget. The loss-selected model remains the primary result. To examine checkpoint selection separately from training duration, we also evaluate the accuracy-selected and endpoint models on the same 10,000 test images after training. These additional comparisons are exploratory. Test scores do not select weights or control termination.

Use `bash '0.9-0.4 Optimizations/continue.sh'` from the repository root to continue the saved run or resume after interruption. Use `--report` with the same command to regenerate the completed comparison. This requires the original local epoch-415 checkpoint. Files under `runs/seed-1/` and `results/` retain the early-stop run. The new checkpoints are under `runs/full-500/seed-1/` and the new archive is under `results/full-500/`.

## Early-stop archive

<!-- RESULTS:START -->
The [original report](README-early-stop.md) preserves the epoch-415 analysis, including calibration, training loss and compute comparisons. Its hash matches the README entry in the [original provenance](results/provenance.json). The [original summary](results/summary.json) and [metrics](results/metrics.csv) remain available separately.
<!-- RESULTS:END -->

## Original training protocol

Train CIFAR-10 ResNet-110 from scratch with training and split seeds of 1. Keep the original 45,000/5,000/10,000 split, training-set normalization, random crop with four pixels of zero padding, and horizontal flipping. Use Nesterov SGD with momentum 0.9, weight decay 0.0001 and learning rates 0.1 through epoch 250, 0.01 through 375, then 0.001. Use 128 images per training and evaluation batch, no gradient accumulation, zero loader workers, four CPU threads and full precision.

For epoch `t = 1, …, 500` and block `l = 1, …, 54`, we computed survival probabilities as follows.

```text
q(t) = 0.90 - 0.50 × (t - 1) / 499
p_l(t) = 1 - (l / 54) × (1 - q(t))
```

The decline is linear from the first epoch. It reaches 0.40 only if all 500 epochs run. Early stopping leaves the original denominator in place. Every training minibatch draws one independent gate per block shared across images. A closed gate skips the residual convolutions and BatchNorm. Validation and test inference use all branches, scaling each residual by its checkpoint-epoch probability.

**Primary outcome.** Select the first minimum validation cross-entropy across all epochs. Compute mean unsmoothed cross-entropy over images, including the short last batch. After epoch 375, start counting consecutive epochs without a strict improvement over the all-time best. Stop at 40 such epochs (earliest stop at 415) or 500, whichever comes first. A tie does not reset patience. Reload the loss-selected checkpoint for the final test evaluation.

**Secondary outcomes.** Keep the first highest-validation-accuracy checkpoint and the last epoch separately. Record validation accuracy, calibration error (15 equal-width confidence bins), training loss and accuracy under augmentation and gating, per-block executions, gradient magnitude, and time per epoch. Recheck the saved models on clean training and validation images. At the original stop, we tested only the loss-selected model. The follow-up added the comparisons above. Training time excludes validation, checkpoint writes and final checks. Total epoch time includes validation. Original C evaluated the test set every epoch, so its total epoch times cover more work.

## Running and recovering the original experiment

From the repository root, use the existing isolated Python environment and extracted CIFAR-10 dataset. The launcher directs outputs and caches into this directory. It reads the shared model, data, and training utilities without modifying them.

```bash
bash '0.9-0.4 Optimizations/run.sh' --list
bash '0.9-0.4 Optimizations/run.sh' --baseline
bash '0.9-0.4 Optimizations/run.sh' --smoke
bash '0.9-0.4 Optimizations/run.sh'
```

The original two local Option C checkpoints are only needed to recompute `baseline.json`. The smoke test uses four minibatches per phase for two epochs in `runs/smoke/`. The full run uses `runs/seed-1/`. Existing checkpoints are protected from accidental overwrites.

For the detached run, follow `logs/training.log`. Stop with SIGINT to the active PID in `runs/seed-1/status.json`. Resume using `bash '0.9-0.4 Optimizations/run.sh' --resume`. The latest completed epoch in `last.pt` contains optimizer, model, RNG and loader states, metrics, and both selected models. An unfinished epoch is repeated. The individual `best_loss.pt` and `best_accuracy.pt` files include epoch-specific scales. The original launcher’s `--report` flag rebuilds the early-stop section. Use `continue.sh --report` for the 500-epoch comparison.

## Interpretation limits

We chose the 0.40 endpoint after reviewing earlier results on the same validation split. The comparison uses one seed. Additional epochs also change survival probabilities and inference scaling, so we cannot isolate the contribution of each change. Repeating both schedules with matched seeds would help estimate how consistent the gains are. Only two original Option C checkpoints were available for loss evaluation, so its minimum validation loss across all epochs remains unknown.
