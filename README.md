# e4040-2026fall-Project-SLAY-jhy2128-yl4662-jw5032

ECBM4040 Final Project

The [reproduction guide](REPRODUCTION.md) covers the PyTorch implementation in this repository, including setup, the four main CIFAR runs, checkpoint recovery, and result reporting. The meeting notes below record the original team plan, including its proposed TensorFlow/Keras implementation.

## CIFAR-10 reproduction results

Both ResNet-110 runs used CIFAR-10 with augmentation, 500 epochs, batch size 128, training and split seeds of 1, and the `paper` protocol on one NVIDIA GeForce RTX 5080. The reported test error comes from the checkpoint with the lowest validation error. Completion timestamps come from the saved run summaries and use Eastern Standard Time (UTC−05:00).

| Method | Completed (EST) | Selected epoch | Validation error | Test error | Paper test error | Training time | Train and evaluation time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant depth | 2026-11-13 20:20:25 | 312 | 5.92% | 6.04% | 6.41% | 4h 51m 51s | 5h 10m 13s |
| Stochastic depth, linear decay to 0.5 | 2026-11-14 00:33:28 | 418 | 5.32% | 5.50% | 5.25% | 3h 53m 34s | 4h 12m 15s |

Stochastic depth reduced test error by 0.54 percentage points and logged training time by 20.0% relative to the local constant-depth baseline. The reproduced stochastic-depth error was 0.25 percentage points above the paper's result. [Paper, Table 1](https://arxiv.org/pdf/1603.09382v3#page=7)

## Project meeting notes

[E4040_Meeting_Notes_and_Timeline.md](https://github.com/user-attachments/files/34602162/E4040_Meeting_Notes_and_Timeline.md)
## Meeting notes — November 9, 2026 at 5:02

### Reproduction plan

- **Set up the shared environment.** Use one private GitHub Classroom repository, Python, TensorFlow/Keras, and a `requirements.txt`. Load CIFAR-10 and CIFAR-100 (100 fine labels). For each dataset, fix the same 45,000 training, 5,000 validation, and 10,000 test images across runs.
- **Reproduce CIFAR-10 first and CIFAR-100 second.** Train ResNet-110 with constant depth and with stochastic depth on each dataset. These are four main runs. Use ResNet-20 for quick implementation checks. The paper reports **5.25% test error on CIFAR-10** and **24.98% on CIFAR-100** with stochastic depth. [Original paper, Table 1](https://arxiv.org/pdf/1603.09382#page=7)

| ResNet-110 benchmark with data augmentation | Constant-depth test error | Stochastic-depth test error |
|---|---:|---:|
| CIFAR-10 | 6.41% | 5.25% |
| CIFAR-100 | 27.76% | 24.98% |

- **Scope question for the TA.** Do the two CIFAR comparisons plus one controlled extension meet the expected scope, or are additional tables or datasets required? The handout asks us to compare our results with the paper and explain any differences. It gives no table-by-table rerun requirement.
- **Fair comparison.** Within each pair, use the same initialization, data order, augmentation, optimizer, batch size, epoch count, and hardware. Select checkpoints using validation results. Report test error, time per epoch, total training time, and the gap from Table 1. The paper used 500 epochs for the main CIFAR experiments. Time a pilot on our hardware and document any shorter schedule. [Paper, Section 4](https://arxiv.org/pdf/1603.09382#page=8)

### Five project ideas

1. **Test why the paper flips a coin.** A block's survival probability is its chance of running on a training batch. Try final-block survival probabilities of 0.5 and 0.9 using the validation set. At one chosen setting, compare random skipping with an evenly spaced schedule that runs each block exactly as often as it ran in the random experiment. This isolates the effect of when blocks run. [Paper, Figure 8](https://arxiv.org/pdf/1603.09382#page=13)
2. **Extend Table 1 with Mixup.** Compare ordinary training, stochastic depth alone, Mixup alone, and both together. This tests whether stochastic depth adds value when training images and labels are already mixed. [Mixup paper](https://arxiv.org/abs/1710.09412)
3. **Test a newer architecture.** After reproducing ResNet, try a small ConvNeXt adapted to CIFAR images. Train it from scratch with DropPath off and on, then compare the size of that change with ResNet's. ConvNeXt already uses DropPath in its published training recipe. [ConvNeXt training recipe](https://github.com/facebookresearch/ConvNeXt/blob/main/TRAINING.md)
4. **Reimplement the reference code in TensorFlow.** Use the authors' Torch 7/Lua code to check our own Python implementation. Verify that 100% survival reproduces the ordinary block, that a skipped training branch bypasses its convolutions, and that inference uses every branch with the paper's survival-probability scaling. [Authors' code](https://github.com/yueatsprograms/Stochastic_Depth)
5. **Test a function that decides when to flip the coin.** As a first design, use the previous block's mean absolute output for the minibatch. Above a threshold, always run the next block. Below it, use the original coin flip. The outer decision is deterministic. A fully coin-free alternative would skip directly below the threshold. Select thresholds on validation data and compare policies at similar per-block execution rates. [Related work on input-dependent gating](https://arxiv.org/abs/1711.09485)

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
