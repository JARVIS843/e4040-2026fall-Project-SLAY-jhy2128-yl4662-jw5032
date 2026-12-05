# Experiment B: final-block survival probability 0.45

This experiment follows the November 21 project decision. It trains CIFAR-10 ResNet-110 with 54 residual blocks for 500 epochs. The final block's survival probability stays at 0.45 throughout training. For block index l = 1, ..., 54, the survival probability is p_l = 1 - (l / 54) * 0.55.

The expected number of active residual branches per minibatch is 38.875. Training samples one gate per block for the entire minibatch and bypasses closed residual branches. Validation and testing execute every branch and multiply its output by its survival probability.

The run uses the archived 0.50 experiment's settings, including training seed 1, split seed 1, batch size 128, CIFAR augmentation, 45,000/5,000/10,000 train/validation/test images, and the `paper` protocol. Nesterov SGD uses learning rate 0.1, momentum 0.9, and weight decay 0.0001. Learning rate drops to 0.01 at epoch 251 and 0.001 at epoch 376. The selected test error is taken from the first epoch achieving the minimum validation error.

## Completed result

The run completed 500 epochs on **December 5, 2026 at 09:28:04 EST (UTC-05:00)**. The first checkpoint with the lowest validation error was epoch **465**, with **5.40% validation error** and **5.77% test error**. Logged training took **3h 43m 35s**; training plus evaluation took **4h 1m 51s**.

The archived 0.50 control reached 5.50% test error. This run used 4.27% less logged training time and had 0.27 percentage points higher test error. Each setting has one seed.

The [result archive](../results/cifar10-p045/README.md) includes per-epoch metrics, the summary, portable settings, source checksums, and comparisons with both controls. The local checkpoints remain available under the run directory described below.

## Run in PowerShell

From the repository root, create the environment using `setup.ps1`, then run this command. Missing CIFAR-10 data is downloaded into `data/cifar10/`.

```powershell
& '.\0.45 depth\run.ps1'
```

To reuse this machine's existing environment and dataset, supply their paths.

```powershell
& '.\0.45 depth\run.ps1' -PythonPath 'E:\Deep Networks with Stochastic Depth\.venv\Scripts\python.exe' -DataDir 'E:\Deep Networks with Stochastic Depth\data'
```

Add `-List` to inspect the configuration. Add `-Smoke` to run four batches for each of training, validation, and testing, with outputs under `runs/smoke/` in this directory.

## Pause and resume

Press Ctrl+C in the training terminal to stop. Each completed epoch is checkpointed. Run the same command with `-Resume` to continue from the last saved epoch, including the original Python and data paths if supplied.

```powershell
& '.\0.45 depth\run.ps1' -Resume
```

## Results

Outputs are written under `0.45 depth/runs/cifar10-d110-linear-p045/seed-1/`, including `config.json`, `metrics.csv`, `last.pt`, `best.pt`, and the final `summary.json`. Runs and reports are ignored by Git.

After training, generate the result table from the repository root using the same Python environment.

```powershell
& '.\.venv\Scripts\python.exe' -m stochastic_depth.report --runs-dir '.\0.45 depth\runs' --output-dir '.\0.45 depth\reports'
```

The experiment name is `cifar10-d110-linear-p045`. Its expected paper error is unspecified because this is a project extension. The archived 0.50 control is under [results/cifar110](../results/cifar110/README.md).
