# C6.5 rerun · 0.40 then 0.30

Does a second reduction to 0.30 lower late validation loss while preserving classification accuracy? This pass has its own checkpoints, logs and results. The [original C6.5 pass](<../C6.5 - Two-step plateau/README.md>) remains separate.

## Training design

This CIFAR-10 ResNet-110 experiment restores the [Seed 7 C0 state](<../C0 - Linear baseline/README.md>) after epoch 300, including optimizer momentum, BatchNorm statistics and random generator states. It uses hard-label cross-entropy, batch size 128 and the original learning-rate schedule. Each epoch uses 45,000 training images and 5,000 validation images. The accuracy-selected and final models are evaluated on the 10,000 test images after training.

| Epochs | Deepest block survival | Expected active blocks per training batch | Learning rate |
|---|---:|---:|---:|
| 301–375 | 0.40 | 37.50 | 0.01 |
| 376–400 | 0.40 | 37.50 | 0.001 |
| 401–500 | 0.30 | 34.75 | 0.001 |

Survival declines linearly across 54 residual blocks. Each minibatch samples a fresh set of gates. Inference evaluates all branches and scales each by its checkpoint probability. The first maximum validation accuracy selects the primary checkpoint. The final checkpoint gives a second comparison at a fixed training budget. Test scores do not guide selection.

<!-- RESULTS:START -->
## Completed results for training seed 7

| Selection | Epoch | Validation loss | Validation accuracy | Test accuracy | Test error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Highest validation accuracy | 494 | 0.241879 | 95.08% | 94.44% | 5.56% |
| Lowest validation loss | 403 | 0.216391 | 94.66% | — | — |
| Final epoch | 500 | 0.239870 | 94.92% | 94.67% | 5.33% |

The full trajectory used 176,000 updates and 7,520,929 student branch executions. This run trained 200 epochs locally in 49.8 minutes (53.2 including validation).

![Training and validation history](results/history.png)

The dashed line marks the shared checkpoint. Loss axes are logarithmic.

See the [metrics](results/metrics.csv), [configuration](results/config.json) and [verified scores](results/summary.json).
<!-- RESULTS:END -->

<!-- COMPARISON:START -->
## Comparison with the controls

| Schedule | Peak epoch | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error |
|---|---:|---:|---:|---:|---:|---:|
| C0 · Linear | 496 | 5.29% | 5.22% | 94.829% | 0.25104 | 3.481% |
| C6 · 0.40 | 496 | 5.35% | 5.25% | 94.779% | 0.27094 | 3.717% |
| C6.5 · 0.50 → 0.40 | 484 | 5.33% | 5.31% | 94.761% | 0.26263 | 3.633% |
| C6.5 · 0.40 → 0.30 | 494 | 5.56% | 5.33% | 94.880% | 0.24166 | 3.362% |

Late metrics average epochs 461–500. Calibration error uses 15 equal-width bins. The selected checkpoint is the first maximum of validation accuracy across all 500 epochs.

![Four schedules compared after epoch 300](results/comparison.png)

Lines show trailing 10-epoch means. The dotted line marks the learning-rate reduction at epoch 376. Shading starts at the second survival change at epoch 401.

## Effect of the second step

Against C6, the rerun changed the number of mistakes on 10,000 test images by **+21** at the selected checkpoints and **+8** at epoch 500. The late validation accuracy difference was +0.100 percentage points and the late validation loss difference was -0.02928.

Against the original C6.5, the rerun changed the number of mistakes on 10,000 test images by **+23** at the selected checkpoints and **+2** at epoch 500. The late validation accuracy difference was +0.119 percentage points and the late validation loss difference was -0.02097.

These differences subtract the reference from the rerun. Negative changes in mistakes or loss favor the rerun. The following windows use only the rerun.

| Epochs | Survival | Training loss | Validation loss | Validation accuracy | Calibration error |
|---|---:|---:|---:|---:|---:|
| 301–375 | 0.40 | 0.04206 | 0.25769 | 94.140% | 3.803% |
| 376–390 | 0.40 | 0.02738 | 0.24742 | 94.753% | 3.482% |
| 391–400 | 0.40 | 0.02427 | 0.24816 | 94.822% | 3.469% |
| 401–410 | 0.30 | 0.04967 | 0.22211 | 94.772% | 3.275% |
| 411–460 | 0.30 | 0.04340 | 0.23299 | 94.832% | 3.323% |
| 461–500 | 0.30 | 0.03877 | 0.24166 | 94.880% | 3.362% |

## Interpretation limits

[C6](<../C6 - Immediate plateau/README.md>) holds 0.40 through epoch 500, so it is the closest control for the change at epoch 401. The two runs share the first 300 epochs and use the same schedule through 400. Numerical variation can still lead to different weights before the second step. Both plateaus differ from the original C6.5. A lower cross-entropy can reflect more cautious predictions even when accuracy falls. One screened seed cannot establish that a difference will repeat.
<!-- COMPARISON:END -->

## Reproduction

The [training log](logs/training.log) and [current state](runs/seed-7/status.json) track this pass independently of the earlier queue. Full checkpoints at epochs 350 and 400 allow future branches before the learning-rate change or the second survival reduction. The latest completed epoch is saved in `runs/seed-7/last.pt`.

From the repository root, run `bash 'Option C Ablation/C6.5 - Two-step plateau 0.40 to 0.30/run.sh'` to launch or resume this pass. Once its verified results are available, `.venv/bin/python -B 'Option C Ablation/C6.5 - Two-step plateau 0.40 to 0.30/report.py'` rebuilds the comparison from saved measurements without training.
