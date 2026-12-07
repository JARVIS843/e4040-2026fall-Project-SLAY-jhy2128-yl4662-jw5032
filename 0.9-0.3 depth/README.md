# Experiment C: final-block survival decreases from 0.90 to 0.30

This directory implements the November 21 Experiment C plan in the [project README](../README.md). It trains one CIFAR-10 ResNet-110 from scratch for 500 epochs with training seed 1 and split seed 1. Experiments A, B, and the constant-depth control are read from the existing result archives.

<!-- RESULTS:START -->
## Completed result

Completed **500 epochs**. Training started on **December 06, 2026 at 12:44 pm EST**, and finished at **3:34 pm EST** that day. The first minimum-validation checkpoint is epoch **424**, with **5.16% validation error** and **5.52% test error**. Its final-block inference scale is **0.391383**. Reloading `best.pt` with that epoch's probabilities reproduced both scores on all validation and test images.

| Method | Selected epoch | Validation error | Test error | Training time | Training + evaluation time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant depth | 312 | 5.92% | 6.04% | 4h 51m 51s | 5h 10m 13s |
| A: fixed 0.50 | 418 | 5.32% | 5.50% | 3h 53m 34s | 4h 12m 15s |
| B: fixed 0.45 | 465 | 5.40% | 5.77% | 3h 43m 35s | 4h 01m 51s |
| C: 0.90 to 0.30 | 424 | 5.16% | 5.52% | 2h 25m 08s | 2h 50m 04s |

Durations are recorded observations. C used a laptop GPU under WSL; A/B and the constant-depth control record a desktop GPU. They do not establish a controlled wall-clock speedup.

## Research questions

**B vs A — does stronger fixed skipping improve generalization?** In these archived seed-1 runs, B has 0.27 percentage points higher test error than A (5.77% versus 5.50%). Thus it did not improve the observed generalization result. Its archived training time is 4.27% lower. This is an observed accuracy–time tradeoff for one seed, not a statistical conclusion.

**C vs A and B — does running more blocks early and skipping more later improve the accuracy–training-cost tradeoff?**

Compared with **A: fixed 0.50**, C's test error is 0.02 percentage points higher, with 6.83% more actual training branch executions. C has higher observed test error and greater branch-count cost in this run; this is not evidence of a statistically reliable accuracy difference.

Compared with **B: fixed 0.45**, C's test error is 0.25 percentage points lower, with 10.59% more actual training branch executions. C trades additional branch executions for lower observed error; it does not dominate on both axes.

The A–C test-error gap of 0.02 percentage points corresponds to just **2 misclassifications in aggregate out of 10,000 test images**. C has lower selected validation error (5.16% versus 5.32%), but that validation advantage does not establish better test generalization. Repeated seeds are needed to distinguish a stable accuracy difference from run-to-run variation.

Relative to constant depth, C has 0.52 percentage points lower observed test error and 20.37% fewer training branch executions. This supports an observed benefit over the constant-depth control, but does not demonstrate that the temporal schedule improves on fixed stochastic depth.

These comparisons do not isolate the proposed early-feature-learning/late-regularization mechanism. The higher average survival probability, changing inference scales, single seed, and hardware difference limit causal claims. A fixed-0.60 control and repeated seeds on the same hardware are the appropriate next checks.

## Selected checkpoint versus the final epoch

Epoch 500 has **5.56% validation error** and **5.61% test error**, at final survival 0.30. The reported 5.52% test error belongs to epoch 424, whose final survival is 0.391383. Continuing to the most aggressive skipping endpoint did not produce the validation-selected model in this run. This observation does not isolate the cause: training duration, learning-rate changes, gating, and inference scaling all vary along the trajectory.

## Training cost and execution counts

| Method | Expected active branches/batch | Observed active branches/batch | Total observed branch executions | Median epoch (s) |
| --- | ---: | ---: | ---: | ---: |
| Constant depth | 54.000 | 54.000 | 9,504,000 | 37.12 |
| A: fixed 0.50 | 40.250 | 40.250 | 7,084,073 | 29.82 |
| B: fixed 0.45 | 38.875 | 38.879 | 6,842,682 | 28.82 |
| C: 0.90 to 0.30 | 43.000 | 42.998 | 7,567,630 | 20.33 |

C's expected total is 7,568,000 branch executions over 176,000 minibatches. The observed total comes from exact per-block integer counters. Control totals are reconstructed from their archived mean active branches and 352 minibatches per epoch. Neither measure includes inference branches.

![Training loss, validation error, and test error](figures/comparison.png)

Dots identify validation-selected checkpoints; dotted vertical lines mark learning-rate reductions.

![Survival schedule, actual branch counts, and accuracy versus training branch executions](figures/schedule-and-cost.png)

The portable C archive is [results/cifar10-d110-linear-p090-to-p030/seed-1](results/cifar10-d110-linear-p090-to-p030/seed-1/). Metrics and summary are copied byte-for-byte; only the archived configuration's data path is normalized. [comparison.csv](comparison.csv) contains numeric comparisons, and [provenance.json](provenance.json) records source/control hashes, completion time, and the checkpoint verification.



## Protocol fixed before training

The trainer prints one-based epochs `t = 1, ..., 500`; the meeting notes use `e = t - 1`. At the beginning of each epoch:

```text
q(t) = 0.90 - 0.60 * (t - 1) / 499
p_l(t) = 1 - (l / 54) * (1 - q(t)), l = 1, ..., 54
```

Every minibatch samples 54 independent Bernoulli gates, one per residual branch, shared across all images in that minibatch. Closed branches skip their convolutions and BatchNorm. During validation and testing every residual branch executes and its output is multiplied by `p_l(t)` at that checkpoint's training epoch. Thus the selected checkpoint uses its own epoch's probabilities, which may differ from the final epoch's probabilities.

The model, split, augmentation, optimizer, and learning-rate schedule match the archived controls: 45,000 training, 5,000 validation, and 10,000 test images; normalized CIFAR-10, random crop with four-pixel zero padding and horizontal flip; effective and microbatch size 128; Nesterov SGD, momentum 0.9, weight decay 0.0001; initial learning rate 0.1, reduced to 0.01 at epoch 251 and 0.001 at epoch 376. Worker count is 0, CPU thread count is 4, and the protocol is `paper`. No mixed precision or shortened schedule is used. The first checkpoint attaining the minimum validation error is selected; test error does not select checkpoints or alter training.

Expected active residual branches per minibatch decrease from 51.25 to 34.75. Over 500 equal-length epochs, C averages 43.00 active branches, compared with A's 40.25 and B's 38.875. These are branch counts, not FLOP measurements: branch costs and minibatch sizes can differ, and the stem, shortcuts, classifier, data loading, and evaluation add work.

## Run on Ubuntu / WSL

From the repository root, using the separate environment configured for this project:

```bash
conda activate "$PWD/.venv"
bash '0.9-0.3 depth/run.sh' --list
bash '0.9-0.3 depth/run.sh' --smoke
bash '0.9-0.3 depth/run.sh'
```

The launcher runs the full training job, then reloads `best.pt`, verifies its validation/test scores on the real dataset, and generates the tables, figures, archive, and research answers in this README. The smoke test uses two epochs and four minibatches per phase at batch size 128, with its own output directory. Smoke tests preserve the full 500-epoch probability schedule; they do not compress it into two epochs.

Monitor the launched job from the repository root:

```bash
tail -f '0.9-0.3 depth/logs/training.log'
```

## Pause, resume, and evaluate

Use Ctrl+C in an attached training terminal to stop. For the detached job, send SIGINT to the `training_pid` recorded in `status.json`. Checkpoints are saved atomically after every completed epoch; an interrupted partial epoch is repeated. Resume with:

```bash
bash '0.9-0.3 depth/run.sh' --resume
```

Supply the same `--data-dir` or `--device` if changed at launch. Resume restores model and optimizer states, Python/NumPy/PyTorch RNG states, loader RNG states, metrics, the best checkpoint, and the epoch's survival probabilities. The launcher checks source hashes against the initial snapshot. A duplicate launcher is prevented by a file lock. WSL and the host must remain running for a detached process to continue.

For C, both `last.pt` and `best.pt` contain the model weights, run configuration, checkpoint epoch, and explicit survival probabilities. `last.pt` additionally contains the optimizer and RNG state needed to resume. Load either using the helper below; legacy A/B `best.pt` files retain their original bare-weight format.

```python
import torch
from stochastic_depth.model import build_checkpoint_model

checkpoint = torch.load(
    '0.9-0.3 depth/runs/cifar10-d110-linear-p090-to-p030/seed-1/best.pt',
    map_location='cpu', weights_only=False,
)
model = build_checkpoint_model(checkpoint).eval()
```

Regenerate and verify the completed report with:

```bash
.venv/bin/python '0.9-0.3 depth/report.py' --verify-device cuda
```

## Files and project structure

| Location | Purpose |
| --- | --- |
| `../stochastic_depth/` | Shared experiment definitions, residual network, training/checkpoint loop, dataset preparation, and general reporting. |
| `../data/` | Downloaded datasets; C reuses the verified CIFAR-10 archive. |
| `../results/cifar110/` | Archived CIFAR-10/CIFAR-100 controls; C reads the CIFAR-10 constant-depth and A records. |
| `../results/cifar10-p045/` | Archived Experiment B records used for comparisons. |
| `../0.45 depth/` | Completed Experiment B workflow owned by another teammate; read only for this task. |
| `../runs/`, `../reports/` | Earlier environment smoke tests and generated general reports. |
| `../.venv/` | Isolated Python 3.13 environment with pinned PyTorch/CUDA dependencies. |
| `run.sh`, `run.py` | WSL entry point and training/completion-report launcher. |
| `runs/cifar10-d110-linear-p090-to-p030/seed-1/` | C's live `config.json`, `metrics.csv`, `last.pt`, `best.pt`, and final `summary.json`. |
| `runs/smoke/` | Short real-data verification runs, excluded from the research comparison. |
| `logs/`, `status.json` | Detached process logs and lifecycle status. |
| `provenance/` | Launch environment, package versions, source snapshot, and hashes. |
| `results/`, `figures/`, `comparison.csv`, `provenance.json` | Created after full completion: portable metrics/configuration archive, comparison plots/table, and checksums. |
| `tests/` | Schedule, execution, inference-scaling, and exact resume regression tests. |

`metrics.csv` records training loss, validation/test error, epoch duration, training-only duration, learning rate, `final_survival`, expected/actual mean active branches, total block executions, minibatch count, and a 54-element JSON array of per-block execution counts. Counts refer to executed training residual branches, excluding inference. With the specified batch size there are 352 training minibatches per epoch, including the last batch of 72 images.

Run the behavioral checks from the repository root:

```bash
.venv/bin/python -m unittest discover -s '0.9-0.3 depth/tests' -v
```

## Interpretation and limitations

The research questions compare B's generalization with A and C's accuracy–training-cost tradeoff with A and B. The archived B result (5.77% test error) is 0.27 percentage points worse than A (5.50%) for seed 1, while using less logged training time on the archived hardware. Interpret the completed results subject to the following limitations.

1. C averages final survival 0.60, whereas A uses 0.50 and B uses 0.45. Its expected branch executions are 6.83% higher than A and 10.61% higher than B. This experiment confounds the timing of skipping with its total amount. A fixed-0.60 control would match expected branch counts, but is outside the stated plan and is not run here.
2. The controls record `NVIDIA GeForce RTX 5080`; C runs on `NVIDIA GeForce RTX 5080 Laptop GPU` under Ubuntu 20.04 WSL. Report measured durations, but do not infer a causal speedup from cross-machine wall-clock comparisons. Power, thermals, OS, drivers, and other workloads can also affect time. Epoch-loop timers exclude setup, checkpoint writes, pauses, and the final verification pass; training-only timers also exclude validation/testing.
3. One seed per method provides no estimate of run-to-run variance or statistical significance. Matched seeds and splits help comparability but do not establish robustness. The endpoint choices were fixed before this run and are not tuned using the test set.
4. Inference scaling changes with checkpoint epoch, so comparisons assess the complete training-and-inference procedure. They cannot isolate training regularization from changed inference scaling; BatchNorm statistics also reflect the history of branch execution.
5. Gate counts are a computation proxy, not measured FLOPs, energy, or end-to-end runtime. The controls preserve mean active counts but not per-block counts. C records the latter explicitly. The scope is one CIFAR-10 ResNet-110 experiment and does not establish behavior on other datasets or architectures.
