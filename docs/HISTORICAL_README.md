# Historical project notes

Preserved from snapshot `e55dbec`. This is an archive, not current experiment status. See the root README for the completed workflow.

# e4040-2026fall-Project-SLAY-jhy2128-yl4662-jw5032

ECBM4040 Final Project

The [reproduction guide](<../REPRODUCTION.md>) covers the PyTorch implementation in this repository, including setup, the four main CIFAR runs, checkpoint recovery, and result reporting. The meeting notes below record the original team plan, including its proposed TensorFlow/Keras implementation.

## Completed CIFAR reproduction

All four ResNet-110 experiments completed 500 epochs with data augmentation, batch size 128, training seed 1, split seed 1, and the `paper` protocol on one NVIDIA GeForce RTX 5080. Each dataset uses 45,000 training, 5,000 validation, and 10,000 test images. The reported test error is taken from the first checkpoint attaining the lowest validation error.

| Dataset | Method | Selected epoch | Validation error | Test error | Paper test error | Difference (percentage points) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CIFAR-10 | Constant depth | 312 | 5.92% | 6.04% | 6.41% | −0.37 |
| CIFAR-10 | Stochastic depth | 418 | 5.32% | 5.50% | 5.25% | +0.25 |
| CIFAR-100 | Constant depth | 330 | 26.88% | 26.97% | 27.76% | −0.79 |
| CIFAR-100 | Stochastic depth | 458 | 24.94% | 24.97% | 24.98% | −0.01 |

Stochastic depth uses linearly decaying survival probabilities with a final survival probability of 0.5. It reduced local test error by 0.54 percentage points on CIFAR-10 and 2.00 percentage points on CIFAR-100. These are single-seed results. The CIFAR-100 baseline reference follows Table 1, which gives 27.76%; the same paper labels Figure 3 with 27.88% and states 27.22% in the text. [Paper, Table 1 and Section 4](<https://arxiv.org/pdf/1603.09382v3#page=7>)

### Completion timestamps and timing

Completion timestamps are the original summary-file modification times in Eastern Standard Time (UTC−05:00).

| Dataset | Method | Completed (EST) | Training time | Training and evaluation time |
| --- | --- | --- | ---: | ---: |
| CIFAR-10 | Constant depth | 2026-11-13 20:20:25 | 4h 51m 51s | 5h 10m 13s |
| CIFAR-10 | Stochastic depth | 2026-11-14 00:33:28 | 3h 53m 34s | 4h 12m 15s |
| CIFAR-100 | Constant depth | 2026-11-14 17:15:56 | 4h 39m 49s | 4h 57m 10s |
| CIFAR-100 | Stochastic depth | 2026-11-14 09:22:35 | 3h 45m 31s | 4h 2m 50s |

Logged training time decreased by 20.0% on CIFAR-10 and 19.4% on CIFAR-100. The timers measure work inside the epoch loop. Paused time, environment setup, and checkpoint serialization are excluded. CIFAR-100 constant-depth training resumed after epoch 8. Some early CIFAR-10 baseline epochs overlapped timing probes, so the timing reductions are observational measurements.

### Archived results

The [results archive](<../results/cifar110/README.md>) includes per-epoch metrics, summaries, portable run settings, completion timestamps, source hashes, and generated comparison and timing tables. The [reproduction guide](<../REPRODUCTION.md>) includes commands for training and regenerating the figures.

![CIFAR-10 and CIFAR-100 test-error and training-loss curves](<../results/cifar110/figures/figure3-cifar.png>)

## Completed experiment B: survival probability 0.45

The CIFAR-10 ResNet-110 run with fixed final-block survival probability 0.45 completed 500 epochs on December 5, 2026 at 09:28:04 EST (UTC−05:00). It uses training and split seeds of 1, batch size 128, and the same `paper` protocol as the archived controls. The validation-selected checkpoint is epoch 465, with 5.40% validation error and 5.77% test error.

| CIFAR-10 method | Test error | Logged training time | Logged training and evaluation time |
| --- | ---: | ---: | ---: |
| Constant depth | 6.04% | 4h 51m 51s | 5h 10m 13s |
| Stochastic depth, final survival 0.50 | 5.50% | 3h 53m 34s | 4h 12m 15s |
| Stochastic depth, final survival 0.45 | 5.77% | 3h 43m 35s | 4h 1m 51s |

Compared with the 0.50 run, the 0.45 run had 0.27 percentage points higher test error and 4.27% lower logged training time. Its test error was 0.27 percentage points below the constant-depth baseline. These are single-seed observations; timers exclude setup, pauses, and checkpoint writes.

The [experiment B archive](<../results/cifar10-p045/README.md>) includes the complete metrics, summary, portable configuration, completion timestamp, checksums, and the three-run comparison. Launch and resume instructions are in the [0.45 experiment guide](<../0.45 depth/README.md>).

![CIFAR-10 constant-depth and stochastic-depth comparisons](<../results/cifar10-p045/figures/comparison.png>)

## Project meeting notes

[E4040_Meeting_Notes_and_Timeline.md](<https://github.com/user-attachments/files/34602162/E4040_Meeting_Notes_and_Timeline.md>)
## Meeting notes — November 9, 2026 at 5:02

### Reproduction plan

- **Set up the shared environment.** Use one private GitHub Classroom repository, Python, TensorFlow/Keras, and a `requirements.txt`. Load CIFAR-10 and CIFAR-100 (100 fine labels). For each dataset, fix the same 45,000 training, 5,000 validation, and 10,000 test images across runs.
- **Reproduce CIFAR-10 first and CIFAR-100 second.** Train ResNet-110 with constant depth and with stochastic depth on each dataset. These are four main runs. Use ResNet-20 for quick implementation checks. The paper reports **5.25% test error on CIFAR-10** and **24.98% on CIFAR-100** with stochastic depth. [Original paper, Table 1](<https://arxiv.org/pdf/1603.09382#page=7>)

| ResNet-110 benchmark with data augmentation | Constant-depth test error | Stochastic-depth test error |
|---|---:|---:|
| CIFAR-10 | 6.41% | 5.25% |
| CIFAR-100 | 27.76% | 24.98% |

- **Scope question for the TA.** Do the two CIFAR comparisons plus one controlled extension meet the expected scope, or are additional tables or datasets required? The handout asks us to compare our results with the paper and explain any differences. It gives no table-by-table rerun requirement.
- **Fair comparison.** Within each pair, use the same initialization, data order, augmentation, optimizer, batch size, epoch count, and hardware. Select checkpoints using validation results. Report test error, time per epoch, total training time, and the gap from Table 1. The paper used 500 epochs for the main CIFAR experiments. Time a pilot on our hardware and document any shorter schedule. [Paper, Section 4](<https://arxiv.org/pdf/1603.09382#page=8>)

### Five project ideas

1. **Test why the paper flips a coin.** A block's survival probability is its chance of running on a training batch. Try final-block survival probabilities of 0.5 and 0.9 using the validation set. At one chosen setting, compare random skipping with an evenly spaced schedule that runs each block exactly as often as it ran in the random experiment. This isolates the effect of when blocks run. [Paper, Figure 8](<https://arxiv.org/pdf/1603.09382#page=13>)
2. **Extend Table 1 with Mixup.** Compare ordinary training, stochastic depth alone, Mixup alone, and both together. This tests whether stochastic depth adds value when training images and labels are already mixed. [Mixup paper](<https://arxiv.org/abs/1710.09412>)
3. **Test a newer architecture.** After reproducing ResNet, try a small ConvNeXt adapted to CIFAR images. Train it from scratch with DropPath off and on, then compare the size of that change with ResNet's. ConvNeXt already uses DropPath in its published training recipe. [ConvNeXt training recipe](<https://github.com/facebookresearch/ConvNeXt/blob/main/TRAINING.md>)
4. **Reimplement the reference code in TensorFlow.** Use the authors' Torch 7/Lua code to check our own Python implementation. Verify that 100% survival reproduces the ordinary block, that a skipped training branch bypasses its convolutions, and that inference uses every branch with the paper's survival-probability scaling. [Authors' code](<https://github.com/yueatsprograms/Stochastic_Depth>)
5. **Test a function that decides when to flip the coin.** As a first design, use the previous block's mean absolute output for the minibatch. Above a threshold, always run the next block. Below it, use the original coin flip. The outer decision is deterministic. A fully coin-free alternative would skip directly below the threshold. Select thresholds on validation data and compare policies at similar per-block execution rates. [Related work on input-dependent gating](<https://arxiv.org/abs/1711.09485>)

### Proposed timeline

These are working dates. Adjust them once the course posts the submission deadline.

| Dates | Work | Deliverable |
|---|---|---|
| Nov 9–15 | Set up both datasets, clarify scope, run ResNet-20 for 1–2 epochs in both modes, and time a ResNet-110 pilot. | A command every teammate can run and a training-time estimate. |
| Nov 16–22 | Run the two CIFAR-10 ResNet-110 experiments. | Two checkpoints, learning curves, and a first comparison with 6.41% and 5.25%. |
| Nov 23–29 | Repeat on CIFAR-100 using a 100-class output layer. | A four-run comparison table with test errors and training times. |
| Nov 30–Dec 6 | Prioritize the fixed-schedule comparison in idea 1. Pilot idea 5 on CIFAR-10. Add Mixup or ConvNeXt if compute permits. | One completed extension and a comparison with the matched baseline. |
| Final three days before submission | Verify the code from a fresh checkout, finish the course-template report, and package the model and PDF. | A runnable Classroom repository, a contribution table, and the PDF ready for each member to upload to CourseWorks. |

**Suggested leads.** Member 1 leads data preparation and evaluation. Member 2 leads the ResNet implementation and baseline training. Member 3 leads the skipping policies and timing. Each member also runs an experiment, reviews another member's work, and writes up their results.


## Meeting notes — November 21, 2026

### Decision: two new survival-probability experiments

We will run two additional CIFAR-10 ResNet-110 experiments:

| Experiment | Final-block survival probability | Status |
| --- | --- | --- |
| A: Original stochastic depth | Constant 0.50 | Completed |
| B: Stronger fixed skipping | Constant 0.45 | Completed, 5.77% test error |
| C: Time-dependent skipping | Linearly decreases from 0.90 to 0.30 | Completed, 5.52% test error |

These values refer to the final residual block. Within each epoch,
survival probability still decreases with block depth:

p_l(e) = 1 - (l / 54) × (1 - q(e))

For 500 epochs, indexed e = 0, ..., 499:
- Experiment B: q(e) = 0.45.
- Experiment C: q(e) = 0.90 - 0.60 × e / 499.

Experiment B is registered as `cifar10-d110-linear-p045`. Its [run guide](<../0.45 depth/README.md>) includes the launch, smoke-test, and resume commands.

### Experiment C: implementation details

We use a linear schedule over 500 epochs, indexed from e = 0 to 499.
The final-block survival probability is:

q(e) = 0.90 - 0.60 × e / 499

For residual block l = 1, ..., 54:

p_l(e) = 1 - (l / 54) × (0.10 + 0.60 × e / 499)

At the beginning of each epoch, update all block survival probabilities.
For every training minibatch, independently sample one Bernoulli gate
per residual block using its current survival probability:

- Gate = 1: execute the residual branch.
- Gate = 0: bypass the residual branch and retain the shortcut.

The gate is shared across all images in the minibatch. A skipped
residual branch must bypass its convolution and BatchNorm operations.

For validation and testing, execute all residual branches and scale
each branch output by its survival probability at the checkpoint's
training epoch. Save the epoch and schedule configuration with each
checkpoint so evaluation and resumed training use the correct values.

This evaluation rule is a design choice for our extension. Since
scaling varies across checkpoints and methods, comparisons evaluate
the complete training-and-inference procedure.

Our hypothesis is that frequent block execution early in training
supports feature learning, while increased random skipping later
may improve generalization. The endpoints 0.90 and 0.30 are experimental
hyperparameters; improved performance is not guaranteed.

### Research questions

- B vs A: Does stronger fixed skipping improve generalization?
- C vs A and B: Does running more blocks early and skipping more
  blocks later improve the accuracy–training-cost tradeoff?

### Comparison limitation

B and C do not have equal expected training computation.
C has an average final-block survival probability of 0.60,
whereas B uses 0.45 throughout training. Therefore, any accuracy
difference cannot be attributed solely to the schedule.

A constant-0.60 experiment would provide a matched expected-compute
comparison for C, but it is not included in the current two-run plan.

### Next steps

- Implement the two settings and verify scheduling and checkpoint recovery.
- Train both models from scratch for 500 epochs, initially using seed 1.
- Keep the existing data split, batch size, augmentation, optimizer,
  and learning-rate schedule unchanged.
- Define and document validation/test scaling before training.
- Select checkpoints using validation error.
- Record training loss, validation error, selected-checkpoint test error,
  training time, and actual block execution counts.
- Compare with the archived baseline and stochastic-depth results.
