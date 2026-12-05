# Deep Networks with Stochastic Depth

This PyTorch implementation reproduces the ResNet experiments described by Huang et al. The four main course runs compare constant and stochastic depth on CIFAR-10 and CIFAR-100. Additional configurations cover SVHN, ImageNet, ResNet-1202, and the paper's survival-probability sweep. The planned course extensions are described in the team notes. [Paper, arXiv v3](https://arxiv.org/abs/1603.09382v3) · [Authors' Torch7 implementation](https://github.com/yueatsprograms/Stochastic_Depth/tree/286bb50aaaa6f1254585e31e2ddca0cc3dcbb25b) · [Referenced ResNet implementation](https://github.com/facebookarchive/fb.resnet.torch/tree/985e569d468d23baeef5b952954dcdf3c61c5e73)

## Set up the environment

Use 64-bit Python 3.13. Run commands from the repository root. On Windows, the setup script installs PyTorch 2.8.0 and TorchVision 0.23.0 with CUDA 12.8 and installs the pinned dependencies. For a CPU-only environment, run `./setup.ps1 -Cpu` in PowerShell.

```powershell
.\setup.ps1
$py = '.\.venv\Scripts\python.exe'
& $py -m stochastic_depth.train --list
```

On Linux, create the same environment using a CUDA wheel index supported by your NVIDIA driver. Substitute `/whl/cpu` and `--device cpu` for a CPU-only run. In the commands below, replace `& $py` with `python` after activating the environment. [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Check the CIFAR pipeline

The synthetic smoke test exercises the training loop without a download. The real-data smoke test downloads the Python CIFAR archives, validates them through TorchVision, and runs a small number of batches. Remove `--download` when the dataset is already present. Pass `--data-dir` to use an existing parent directory containing `cifar10/`, `cifar100/`, and, if needed, `svhn/`. [CIFAR dataset](https://www.cs.toronto.edu/~kriz/cifar.html) · [SVHN dataset](https://ufldl.stanford.edu/housenumbers/)

```powershell
& $py -m stochastic_depth.train --experiment cifar10-d20-linear-p050 --device cpu --synthetic --smoke-steps 2
& $py -m stochastic_depth.train --experiment cifar10-d20-constant --experiment cifar10-d20-linear-p050 --device cuda --download --smoke-steps 4 --runs-dir runs/smoke-real
```

## Run the four CIFAR comparisons

Each command runs the constant-depth and stochastic-depth models sequentially. The default schedule is 500 epochs per model at batch size 128. Both methods use the same 45,000 training images, 5,000 validation images, and 10,000 official test images. The reported test error comes from the epoch with the lowest validation error.

```powershell
& $py -m stochastic_depth.train --device cuda --download --experiment cifar10-d110-constant --experiment cifar10-d110-linear-p050
& $py -m stochastic_depth.train --device cuda --download --experiment cifar100-d110-constant --experiment cifar100-d110-linear-p050
```

| Paper benchmark | Constant-depth test error | Stochastic-depth test error |
| --- | ---: | ---: |
| CIFAR-10, ResNet-110 | 6.41% | 5.25% |
| CIFAR-100, ResNet-110 | 27.76% | 24.98% |

The CIFAR-100 constant-depth reference uses Table 1. Figure 3 labels it 27.88%, and the text gives 27.22%. [Paper, Table 1 and Section 4](https://arxiv.org/pdf/1603.09382v3#page=7)

## Inspect the completed runs

All four CIFAR ResNet-110 experiments have completed 500 epochs. The [main README](README.md) compares the measured errors with the paper. The [results archive](results/cifar110/README.md) contains the per-epoch metrics, summaries, run settings, completion timestamps, and figures.

Experiment B with final-block survival probability 0.45 also completed 500 epochs. Its validation-selected test error is 5.77%. The [experiment B archive](results/cifar10-p045/README.md) records its results and comparisons with the CIFAR-10 controls.

Regenerate reports directly from the archived records using the command below.

```powershell
& $py -m stochastic_depth.report --runs-dir results/cifar110 --output-dir reports/cifar110
```

## Resume and report

Stop training with **Ctrl+C** in the PowerShell window running it. A checkpoint is written after each completed epoch. Resume a single interrupted experiment with its original arguments, including any custom data directory, batch size, seed, protocol, or output directory. Repeat `--download` if useful. After the resumed experiment finishes, start any remaining experiments by name.

```powershell
& $py -m stochastic_depth.train --device cuda --experiment cifar100-d110-constant --resume
& $py -m stochastic_depth.report --runs-dir runs --output-dir reports
```

Each run writes settings to `config.json`, metrics to `metrics.csv`, an epoch-boundary checkpoint to `last.pt`, and final metrics to `summary.json` under `runs/<experiment>/seed-<seed>/`. Completed CIFAR and SVHN runs also save the selected model as `best.pt`. The report command builds the comparison table, timing table, and plots for completed experiments. Use a separate `--runs-dir` for a new run of the same experiment and seed.

## Optional paper experiments

| Group | Configurations |
| --- | --- |
| `main` | Six CIFAR-10, CIFAR-100, and SVHN runs |
| `noaug` | Four CIFAR runs without augmentation |
| `deep` | Two CIFAR-10 ResNet-1202 runs |
| `imagenet` | Two ImageNet ResNet-152 runs with results at epochs 90 and 120 |
| `sensitivity` | 49 survival-probability and depth configurations, two shared with `main` |
| `extensions` | Experiment B, CIFAR-10 ResNet-110 with final-block survival probability 0.45 |

`--group all` selects 62 distinct configurations, including the original 61 paper configurations and Experiment B. The [0.45 experiment guide](<0.45 depth/README.md>) provides its launch and resume commands. `--group GROUP --list` inspects a group without training. For SVHN, `--download` retrieves the Format 2 train, extra, and test files. The validation set contains 400 train and 200 extra examples per class. Keeping the default `--workers 0` avoids replicating the large SVHN arrays across Windows worker processes.

For ImageNet, use the ILSVRC 2012 classification archives and keep the devkit beside the image archives. The preparation command verifies the archives, unpacks them, and uses the official devkit to label the validation images. An existing class-organized dataset can be supplied via `--imagenet-dir` and must have matching WordNet class directories across `train/` and `val/`. Allow about 310 GB for assembly and extraction. [Official ILSVRC 2012 downloads](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php) · [TorchVision archive checksums](https://github.com/pytorch/vision/blob/v0.23.0/torchvision/datasets/imagenet.py)

| File in `data/imagenet/` | MD5 |
| --- | --- |
| `ILSVRC2012_img_train.tar` | `1d675b47d978889d74fa0da5fadfb00e` |
| `ILSVRC2012_img_val.tar` | `29b22e2961454d5413ddabcf34fc5622` |
| `ILSVRC2012_devkit_t12.tar.gz` | `fa75699e90414af021442c21a62c3abf` |

```powershell
& $py -m stochastic_depth.data prepare-imagenet --data-dir data/imagenet
& $py -m stochastic_depth.train --group imagenet --device cuda --micro-batch-size 16 --eval-batch-size 16
```

The optional `prepare_imagenet.ps1 -Split train` and `prepare_imagenet.ps1 -Split val` commands download or resume the image archives from a pinned mirror and then extract them. They require `curl` and the locally supplied devkit for validation extraction. The equivalent archive downloader is `python -m stochastic_depth.fetch_imagenet --split train` or `--split val`. [Pinned archive mirror](https://huggingface.co/datasets/presencesw/ILSVRC2012/tree/2afe4287506139972bd229e0d87446b7223aa0c2)

## Reproduction details

- Training samples one Bernoulli gate per residual block and minibatch, bypassing closed residual branches. Evaluation runs all branches and multiplies each residual output by its survival probability. The main stochastic-depth schedule decays linearly to 0.5.
- `--protocol paper` follows the paper's learning-rate boundaries and skips optimizer updates on closed residual branches. `--protocol torch7` uses the authors' one-based CIFAR and SVHN learning-rate boundaries and applies momentum and weight decay to skipped parameters through zero gradients. The paper and referenced ResNet code inform the separately reconstructed ResNet-1202 and ImageNet configurations.
- Use the same `--seed`, `--split-seed`, batch settings, and hardware for matched comparisons. PyTorch and Torch7 use different random streams and numerical kernels.
- For ResNet-1202 or ImageNet, `--micro-batch-size 16 --eval-batch-size 16` lowers memory use while preserving the effective training batch size of 128. BatchNorm sees each microbatch. The trainer runs on one device, while the original ImageNet experiment used four GPUs.
