# CIFAR ResNet-110 results

These four completed runs use one NVIDIA GeForce RTX 5080, PyTorch 2.8.0 with CUDA 12.8, batch size 128, 500 epochs, and training and split seeds of 1. CIFAR-10 and CIFAR-100 each use 45,000 training images, 5,000 validation images, and 10,000 official test images. Both methods use the `paper` protocol and standard CIFAR augmentation. The stochastic-depth survival probability decreases linearly to 0.5.

| Dataset | Method | Selected epoch | Validation error | Test error | Paper test error | Completed (EST) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| CIFAR-10 | Constant depth | 312 | 5.92% | 6.04% | 6.41% | 2026-11-13 20:20:25 |
| CIFAR-10 | Stochastic depth | 418 | 5.32% | 5.50% | 5.25% | 2026-11-14 00:33:28 |
| CIFAR-100 | Constant depth | 330 | 26.88% | 26.97% | 27.76% | 2026-11-14 17:15:56 |
| CIFAR-100 | Stochastic depth | 458 | 24.94% | 24.97% | 24.98% | 2026-11-14 09:22:35 |

The selected epoch has the lowest validation error, with the first occurrence used for ties. Its test error is the reported result. Each method has one completed seed. The CIFAR-100 constant-depth reference uses Table 1, which differs from the numbers printed in Figure 3 and the paper's prose. [Paper, Table 1 and Section 4](https://arxiv.org/pdf/1603.09382v3#page=7)

`comparison.csv` contains the four completed comparisons. `timing.csv` contains the paired training durations. The logged training-time reductions are 19.97% on CIFAR-10 and 19.41% on CIFAR-100. These are observations from the local runs. `training_seconds` excludes evaluation, and `elapsed_seconds` includes training and evaluation. Both exclude setup, pauses between processes, and checkpoint serialization. The CIFAR-100 constant-depth run was resumed from its saved epoch-8 checkpoint. Some early CIFAR-10 constant-depth epochs overlapped timing probes.

Completion times use America/New_York, Eastern Standard Time (UTC-05:00). They come from the original run summaries' file modification times. `provenance.json` records these timestamps and SHA-256 hashes of the source and packaged files. Each run directory contains the complete 500-epoch `metrics.csv`, final `summary.json`, and settings in `config.json`. The `data_dir` field is normalized to `data/cifar10` or `data/cifar100` for portability. All other configuration fields retain their recorded values, and the metrics and summaries are copied byte-for-byte.

The repository's `.gitattributes` preserves file bytes in this archive across operating systems so that the recorded SHA-256 checksums remain valid.

The learning curves show test error as solid lines, training loss as dashed lines on the right-hand logarithmic axis, and the validation-selected checkpoints as dots.

![CIFAR-10 and CIFAR-100 test error and training loss](figures/figure3-cifar.png)

The gradient plot records the mean absolute weight gradient of the first convolution in the first residual block. Closed-gate updates contribute zero, and the dotted lines mark observed learning-rate drops.

![CIFAR-10 gradient magnitudes](figures/figure7-gradients.png)

To regenerate the report from the repository root, use the packaged settings and metrics as inputs.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m stochastic_depth.report --runs-dir results/cifar110 --output-dir reports
```

The report command lists the full experiment matrix, including pending experiments. The committed `comparison.csv` retains the four completed runs. The two included figures are generated from these runs.
