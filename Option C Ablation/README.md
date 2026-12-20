# Option C ablation on CIFAR-10

The study compares six ResNet-110 training procedures that share their first 300 epochs. C0 starts from scratch and supplies the checkpoint. Each of C1–C5 starts separately at epoch 301. Running C0 never starts another experiment.

| Experiment | Survival after epoch 300 | Learning rate after epoch 350 | Frozen teacher |
| --- | --- | --- | --- |
| [C0 · Linear baseline](<C0 - Linear baseline/README.md>) | Linear to epoch 500 | Step | No |
| [C1 · Survival plateau](<C1 - Survival plateau/README.md>) | Plateau from epoch 400 | Step | No |
| [C2 · Cosine learning rate](<C2 - Cosine learning rate/README.md>) | Linear to epoch 500 | Cosine | No |
| [C3 · Plateau and cosine](<C3 - Plateau and cosine/README.md>) | Plateau from epoch 400 | Cosine | No |
| [C4 · Self-distillation](<C4 - Self-distillation/README.md>) | Linear to epoch 500 | Step | Yes |
| [C5 · Plateau, cosine and distillation](<C5 - Plateau cosine and distillation/README.md>) | Plateau from epoch 400 | Cosine | Yes |

## Current seed selection

C0 seed 1 remains paused at epoch 405. The [ten-seed screen](<C0 - Linear baseline/seed-screen/README.md>) uses training seeds 2–11 and keeps the split fixed at 1. To start or resume that screen, use `bash 'Option C Ablation/screen.sh'`. Use `screen.sh --case C1` through `--case C5` for future branches from its winner. The original `run.sh` commands below use the older seed-1 state.

The new budget is 910 epochs to select and complete C0 plus 1,000 for five later branches, for 1,910 epochs if all six experiments run. This excludes the historical seed-1 experiment. Within a selected seed, the branches share the same epoch-300 checkpoint. Their results are conditional on the screening rule.

## Shared protocol

We use the existing isolated environment and CIFAR-10 data, with split seed 1 and the training seed specified by each run. Training uses 45,000 images, validation uses 5,000 and testing uses 10,000. Each full epoch has 352 updates with batch size 128, including the last 72 images. Training uses random crops after four pixels of padding, horizontal flips, Nesterov SGD with momentum 0.9 and weight decay 0.0001. All cases run to epoch 500 without early stopping.

For one-based epoch t, the final block has survival q(t) = 0.90 − 0.50 × (t − 1) / 499 through epoch 300. Each of 54 residual blocks uses p(l,t) = 1 − l/54 × (1 − q(t)). Gates are independent across blocks and shared across the minibatch. Inference executes every branch and scales its output by its checkpoint probability. All cases use learning rate 0.1 for epochs 1–250 and 0.01 for epochs 251–350.

C0 saves a separate copy of the entire training state at epoch 300 in `C0 - Linear baseline/runs/seed-1/shared.pt`. This includes model and BatchNorm buffers, optimizer momentum, all recorded epochs, the first best loss and accuracy snapshots, Python, NumPy, CPU and GPU random states, and data-loader generators. The runner verifies the copy against the live checkpoint and records a SHA-256 digest in `shared.json`. Other cases read that copy and verify it against the digest and C0 settings. Each maintains its own `last.pt` to recover after interruption.

Without screening, one seed requires 300 shared epochs plus six sets of 200 epochs, or 1,500 epochs of actual training. The 50% reduction against six independent runs counts epochs. The plateau changes branch counts, and distillation adds a teacher forward pass per batch. Report actual training time and student block executions separately. Hardware and numerical nondeterminism can affect comparisons with historical runs.

## Evaluating the changes

The primary checkpoint is the first epoch with maximum validation accuracy over all 500 epochs. We also retain the first minimum validation cross-entropy and the final model. After training, the runner verifies all three on validation and evaluates the accuracy-selected and final models on test. The test set plays no role in selection. An early shared checkpoint can win across multiple cases, so also compare final accuracy, validation loss and the trajectories after epoch 300. Compare the same selection rule across cases.

- Compare C1 and C2 individually with C0 to assess each schedule change. C1 also increases the speed of survival decay before the plateau.
- Compare the C3 gain over C2 with the C1 gain over C0 to assess whether the schedule changes interact.
- Compare C4 with C0 and C5 with C3 to assess distillation under the two schedule pairs. The six cases cannot separately estimate every interaction involving distillation.
- Compare C5 with each individual intervention and the control. A single shared seed cannot establish how stable any gain is across seeds.

## Original seed-1 launch and recovery

From the repository root use `bash 'Option C Ablation/run.sh' C0` to start a fresh baseline. Substitute the case identifier to run one future experiment once the shared checkpoint is available. Append `--resume` to resume an interrupted case from its own last completed epoch. The launcher protects existing checkpoints and locks each run directory. An incomplete epoch will repeat. During a run, see the case’s `runs/seed-1/status.json` and `metrics.csv`. A completed run publishes the results in its own README and `results/` directory.

The optional `--smoke` mode uses separate `runs/smoke/` directories, four batches per phase and two epochs with a miniature fork at epoch 1. It never scores the test set or publishes results. The launcher reads the model, training and data utilities from the repository, including the [previous experiment](<../0.9-0.4 Optimizations/experiment.py>). It directs caches and outputs to this study.
