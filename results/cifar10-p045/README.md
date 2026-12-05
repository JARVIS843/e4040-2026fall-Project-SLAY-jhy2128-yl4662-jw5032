# Experiment B results: final-block survival 0.45

The CIFAR-10 ResNet-110 run completed 500 epochs on **2026-12-05 at 09:28:04 EST (UTC-05:00)**. The validation-selected checkpoint is epoch **465**, with **5.40% validation error** and **5.77% test error**. The final epoch's test error is 5.83%; checkpoint selection uses validation error.

| CIFAR-10 ResNet-110 | Selected epoch | Validation error | Test error | Logged training time | Logged training and evaluation time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant depth | 312 | 5.92% | 6.04% | 4h 51m 51s | 5h 10m 13s |
| Final survival 0.50 | 418 | 5.32% | 5.50% | 3h 53m 34s | 4h 12m 15s |
| Final survival 0.45 | 465 | 5.40% | 5.77% | 3h 43m 35s | 4h 1m 51s |

Relative to the archived 0.50 run, the 0.45 run has 0.27 percentage points higher test error and 4.27% lower logged training time. Its test error is 0.27 percentage points lower than the constant-depth baseline. Each setting has one completed seed, and these observations describe the recorded runs. The timers exclude environment setup, checkpoint serialization, and time paused between processes. Some early constant-depth baseline epochs overlapped timing probes.

The three runs use the same recorded training settings, including seeds 1, batch size 128, CIFAR augmentation, 45,000/5,000/10,000 train/validation/test images, 500 epochs, the `paper` protocol, and an RTX 5080. Final-block survival is held fixed across epochs, while each block's survival decreases linearly with block depth. Expected active-branch counts per minibatch are 54 for constant depth, 40.25 for final survival 0.50, and 38.875 for final survival 0.45. `comparison.csv` includes the observed minibatch-weighted averages.

![Test error for constant depth and final survival probabilities 0.50 and 0.45](figures/comparison.png)

Dots mark the test errors at validation-selected checkpoints. Dotted vertical lines mark learning-rate reductions. The right panel expands the later training epochs.

## Archived files

The `cifar10-d110-linear-p045/seed-1/` directory contains the complete 500-epoch `metrics.csv`, final `summary.json`, and portable `config.json`. Only `config.json:data_dir` is normalized to `data/cifar10`; all other configuration fields retain their recorded values. Metrics and summary files are copied byte-for-byte. The original checkpoints remain in the local run directory.

`provenance.json` records original and packaged SHA-256 hashes and the original summary file's modification time converted to America/New_York. The comparison controls are referenced from the [original results archive](../cifar110/README.md), and their files are retained there. `comparison.csv` and the figure are derived from those control records and the new 0.45 run.

The repository `.gitattributes` preserves archived file bytes across operating systems so the recorded checksums remain valid.
