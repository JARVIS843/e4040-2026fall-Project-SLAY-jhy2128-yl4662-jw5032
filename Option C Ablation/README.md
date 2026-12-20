# Option C ablation on CIFAR-10

The [current C7–C9 study](followup.md) uses the completed [C6.5 run with 0.40 → 0.30 survival](<C6.5 - Two-step plateau 0.40 to 0.30/README.md>) as its control. The queue runs **C7 → C8 → C9 → [Phase 3 inference](<Phase 3 - Inference/README.md>)**. See the [launch and recovery instructions](#running-the-two-step-plateau-study).

The [earlier C6.5 run](<C6.5 - Two-step plateau/README.md>) used 0.50 → 0.40. Both completed passes retain their original reports, metrics and checkpoints in separate folders.

## Original C0–C5 results

All five experiments completed on their first attempt on December 20, 2026. Each resumed Seed 7 from the same C0 epoch-300 state and trained another 200 epochs. **C4 had the lowest validation-selected test error (5.28%), one fewer mistake than C0. C1 had the lowest epoch-500 test error (5.19%), three fewer mistakes than C0.** Those small differences do not establish a reliable winner.

![Test error under both checkpoint rules and training minutes for epochs 301–500, C0 through C5](analysis/overview.png)

The vertical dotted lines mark C0. Training time excludes validation and includes the teacher forward pass for C4 and C5. See the [exact scores and changes from C0](comparison.md) and each report below.

| Experiment | Survival after epoch 300 | Learning rate after epoch 350 | Frozen teacher |
| --- | --- | --- | --- |
| [C0 · Linear baseline](<C0 - Linear baseline/README.md>) | Linear to epoch 500 | Step | No |
| [C1 · Survival plateau](<C1 - Survival plateau/README.md>) | Plateau from epoch 400 | Step | No |
| [C2 · Cosine learning rate](<C2 - Cosine learning rate/README.md>) | Linear to epoch 500 | Cosine | No |
| [C3 · Plateau and cosine](<C3 - Plateau and cosine/README.md>) | Plateau from epoch 400 | Cosine | No |
| [C4 · Self-distillation](<C4 - Self-distillation/README.md>) | Linear to epoch 500 | Step | Yes |
| [C5 · Plateau, cosine and distillation](<C5 - Plateau cosine and distillation/README.md>) | Plateau from epoch 400 | Cosine | Yes |

## What happened when we combined strategies?

The primary rule selects the first maximum validation accuracy over 500 epochs. The secondary rule compares all models at epoch 500. Both evaluate exactly 10,000 test images, so 0.01 percentage points corresponds to one image. A lower error is better.

| Case | Selected epoch | Selected test error | Final test error | Mean validation accuracy, 461–500 | Mean validation loss, 461–500 | Training minutes, 301–500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 · Baseline | 496 | 5.29% | 5.22% | **94.829%** | 0.25104 | 52.2 |
| C1 · Plateau | 464 | 5.48% | **5.19%** | 94.790% | 0.26508 | 52.3 |
| C2 · Cosine | 492 | 5.43% | 5.30% | 94.7855% | 0.25765 | 53.9 |
| C3 · Both schedules | 496 | 5.36% | 5.28% | 94.803% | 0.26753 | 52.2 |
| C4 · Distillation | 484 | **5.28%** | 5.20% | 94.6935% | **0.24414** | 81.2 |
| C5 · All three | 486 | 5.38% | 5.31% | 94.6975% | 0.25040 | 80.1 |

**The two schedule changes helped each other under the primary rule.** C3 made 12 fewer errors than C1 and seven fewer than C2, though it still made seven more than C0. The accuracy interaction, (C3 − C2) − (C1 − C0), was +0.26 percentage points for the selected models and −0.01 at epoch 500. C1 alone moved by 29 test images between its selected and final checkpoints. This is why we keep the selection rule fixed across cases.

![C0 to C3 validation accuracy, validation loss, training loss and calibration after the shared checkpoint](analysis/C3-comparison.png)

**The plateau changed when loss improved.** Over epochs 376–400, validation loss was lower for C1 than C0 (0.25208 versus 0.26173). Over 461–500 the order reversed. C3 showed a similar late rise. Between those two windows C3 training loss fell from 0.02614 to 0.02289 while validation loss rose from 0.25894 to 0.26753. This is consistent with a widening generalization gap. The design changes both the rate of decline and how long survival stays at 0.40, so we cannot attribute the rise to either one alone.

**Distillation helped probability estimates more than classification.** Adding the teacher to C3 reduced mean late validation loss by 0.01713, yet C5 made two more selected-checkpoint test errors and three more final errors. A model can assign higher probability to the true class without changing the most probable class. The teacher was frozen at epoch 283, when validation accuracy was 94.48%. Its predictions may preserve useful confidence information while also preserving some mistakes. We did not isolate that mechanism.

![C5 compared with the baseline, both schedules and distillation alone](analysis/C5-comparison.png)

Curves show complete trailing 10-epoch means starting at epoch 310. Shading marks epochs 351–400, the period when cosine replaces the step schedule. The dotted line marks the baseline learning-rate reduction at 376. Training loss is hard-label cross-entropy for every case. Validation calibration error uses 15 equal-width bins. See the [window measurements](analysis/windows.csv).

## How much confidence should we place in the differences?

- **The same images changed in both directions.** Against C4, the selected C5 model corrected 41 errors and introduced 51. At epoch 500 it corrected 26 and introduced 37. The [paired error counts](analysis/paired-errors.csv) give two-sided exact McNemar p-values of 0.348 and 0.207 respectively. None of the 15 pairwise test comparisons under either rule reached 0.05, even before adjusting for multiple comparisons. This does not establish equivalence. These comparisons address image-level disagreement on one test set, not variability across training seeds.
- **Runs diverged before the cosine change.** C1 and C3 already differed at epoch 301 (validation loss 0.26990 versus 0.26982). C0 and C2 also differed then. Each pair had matching block execution counts and identical scheduled settings through 350. The first learning-rate difference is at 351. Numerical nondeterminism is plausible, but the logs cannot identify its cause. Matching per-block totals alone cannot prove identical minibatch masks.
- **Seed 7 was selected.** These are five comparisons with one shared trajectory. Neither the seed screen nor the 200 post-branch epochs supply independent replicates. All six minimum-loss checkpoints were the same epoch-252 model, before any intervention. Use post-300 metrics to study loss.

## Follow-up questions from C0–C5

The two missing combinations from the original factorial design and the additional seed runs below remain open research questions. The current queue compares teacher choices and learning-rate timing under one survival schedule.

1. **Measure repeatability first.** Replay the same branch twice from epoch 300 and compare the first update, batch order, masks and model weights. Enable deterministic operations where supported. For the cosine comparison, fork C0/C2 and C1/C3 separately at epoch 350, immediately before their learning rates diverge.
2. **Repeat matched seeds.** Use the saved seed-4 and seed-5 finalists for an initial check and fresh prespecified seeds for confirmation. For each seed, train its own common prefix once, then compare paired differences. Keep validation-selected accuracy primary, track validation loss and calibration separately, and reserve test evaluation until choices are fixed.
3. **Separate the missing combinations.** Add plateau with distillation and step LR, then cosine with distillation and linear survival. These complete the eight combinations and show whether either schedule changes the teacher's effect.
4. **Test one adjustment at a time.** If late loss is the priority, compare C4's constant teacher weight of 0.15 with a taper to zero over epochs 401–500. If the plateau is the priority, try reaching 0.40 at epoch 450, shortening the plateau and slowing the preceding decline. Keep the other settings fixed. Neither change has been tested here.

For an accuracy-focused baseline, retain C0 until the small differences replicate. For lower validation loss, C4 is the strongest follow-up, at about 55% more training time after epoch 300.

## C6 and the motivation for two steps

[C6](<C6 - Immediate plateau/README.md>) dropped the deepest block’s survival probability directly to 0.40 at epoch 301. Its validation loss reached a minimum of 0.22083 that epoch, then averaged 0.27094 over epochs 461–500. C6 recorded 5.35% test error at the validation-selected checkpoint and 5.25% at epoch 500. The completed C6 run remains the single-step control.

The first C6.5 run delayed the drop to 0.40 until epoch 401. The second C6.5 run matched C6’s schedule through epoch 400 and reduced survival to 0.30 at epoch 401. Comparing these passes changes both plateau values. C6 provides the closest control for the second reduction in the new run.

| C6.5 schedule | Peak validation accuracy | Peak epoch | Selected test error | Final test error | Mean validation loss, 461–500 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0.50 → 0.40](<C6.5 - Two-step plateau/README.md>) | 94.92% | 484 | 5.33% | 5.31% | 0.26263 |
| [0.40 → 0.30](<C6.5 - Two-step plateau 0.40 to 0.30/README.md>) | 95.08% | 494 | 5.56% | 5.33% | 0.24166 |

The second pass reduced late validation loss and raised peak validation accuracy. It made 23 more test errors at the validation-selected checkpoint and two more at epoch 500. Both passes used the same screened seed.

## Running the two-step plateau study

From the repository root, run `bash 'Option C Ablation/followup.sh'` to launch or resume the detached `option-c-followup` tmux session in the existing isolated environment. The queue runs C7, C8 and C9 on one GPU, then evaluates the frozen checkpoints. It reads the completed 0.40 → 0.30 C6.5 control without retraining it. The separate `overnight.sh` launcher covers only C1–C5.

The control and all three branches share C0 through epoch 300. The deepest block’s survival probability stays at **0.40 for epochs 301–400** and **0.30 for epochs 401–500**. Survival still declines linearly across the 54 residual blocks.

| Case | Change relative to the 0.40 → 0.30 control | First epoch at LR 0.001 | New training epochs |
| --- | --- | ---: | ---: |
| [C7](<C7 - 0.40 to 0.30 and decaying distillation/README.md>) | Frozen epoch-283 teacher with decaying influence | 376 | 200 |
| [C8](<C8 - 0.40 to 0.30 and earlier learning rate/README.md>) | Earlier learning-rate reduction, hard labels only | 351 | 150 |
| [C9](<C9 - 0.40 to 0.30 and ensemble teacher/README.md>) | Frozen epoch-252 and epoch-283 teachers with the same decay as C7 | 376 | 200 |

C7 and C9 independently restore C0 at epoch 300. C8 restores the complete epoch-350 state from the 0.40 → 0.30 C6.5 run, including optimizer momentum and random generator states. This keeps the runs identical until their learning rates diverge and saves 50 epochs. The three branches require **550 new training epochs**.

The teachers and student receive the same augmented batch. C7 and C9 use temperature 2 and a teacher weight of 0.15 through epoch 350. The weight then decreases by 0.001 per epoch to zero at epoch 500. C9 averages the two teachers’ softened class probabilities with equal weights. Compare C7 and C8 with C6.5, and C9 with C7 to isolate the teacher change.

The [queue status](logs/followup.json) and [queue log](logs/followup.log) track each stage. Each branch records progress in `logs/training.log` and `runs/seed-7/status.json` inside its own directory. The queue checks each run, publishes its report, retries a failed stage once and continues independent work. After interruption, repeat the launch command to restore the last completed epoch and skip verified training. Keep WSL running. A Windows idle sleep request cannot prevent forced sleep or shutdown.

Append `--case C7`, `--case C8` or `--case C9` to run one branch in the foreground. C8 requires the 0.40 → 0.30 C6.5 epoch-350 checkpoint. Append `--case phase3` for inference alone once all required runs are verified. Use `--smoke` for the separate miniature series with validation only and no published results.

### Phase 3 inference

[Phase 3](<Phase 3 - Inference/README.md>) compares 11 cases from Seed 7, covering C0–C6, the completed 0.40 → 0.30 C6.5 control and its three follow-ups. It checks raw scores, fixed temperature scaling at 1.5, checkpoint pairs and equal-weight ensembles across branches. One additional pair combines C6.5’s lowest-loss checkpoint at epoch 403 and highest-accuracy checkpoint at epoch 494. Compare their mean class probabilities with epoch 494 alone. The [fixed plan](phase3.py) produces 84 measurements per split, or 168 rows across validation and test. No additional seeds or model updates are involved.

### Preserved earlier runs

The original single-step C7 stopped after epoch 328. Its local files and launcher are archived in `.archive/immediate-plateau/`. The 0.50 → 0.40 series stopped during C7 after epoch 316. Its C7–C9 directories remain separate from the current study, with the previous queue logs and overview under `.archive/two-step-050-040/`. A verified copy of the earlier C6.5 control is under `.archive/C6.5-050-040/`. The current queue and inference comparisons exclude those superseded attempts.

## Verification and reproduction

The [queue log](logs/overnight.log) and [status](logs/overnight.json) record the completed cases. All six histories match the shared prefix and their intended 500-epoch schedules. The audit checked the saved checkpoint hashes and reproduced validation and test accuracy and cross-entropy for all 12 previously evaluated models using frozen weights. Each paired comparison uses the same images in the same order. For the [exact McNemar test](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html), the two discordant counts are compared against equal probability using a two-sided binomial test.

From this directory, run `../.venv/bin/python -B plot_ablation.py` to regenerate charts and window statistics from CSVs. Run `../.venv/bin/python -B audit_results.py` to repeat the paired audit with the local checkpoints and dataset. Neither command trains a model.

Run `bash 'Option C Ablation/overnight.sh'` from the repository root to launch the queue or recover after a shutdown. It runs C1 → C2 → C3 → C4 → C5 in a detached tmux session named `option-c-overnight`. Each case starts independently at epoch 301 using the same C0 state. Previously completed cases are checked and skipped. An interrupted case resumes from its own saved epoch. A failed process gets one automatic retry before the queue records the error and moves on. Check the final status for `complete` or `finished_with_errors`.

On WSL with Windows PowerShell available, the queue requests that Windows stay awake during idle periods. It allows the display to turn off and releases the request on exit. Closing the lid, forcing sleep or shutting down WSL can still interrupt training. Use `--smoke` to check the five cases with the separate miniature checkpoint.

## Current seed selection

C0 seed 1 remains paused at epoch 405. The [ten-seed screen](<C0 - Linear baseline/seed-screen/README.md>) uses training seeds 2–11 and keeps the split fixed at 1. To start or resume that screen, use `bash 'Option C Ablation/screen.sh'`. Seed 7 won and supplied the shared state for C1–C5. The original `run.sh` commands below use the older seed-1 state.

The study used 910 epochs to select and complete C0 plus 1,000 for five branches, or 1,910 epochs in total. This excludes the historical seed-1 experiment. Within a selected seed, the branches share the same epoch-300 checkpoint. Their results are conditional on the screening rule.

## Shared protocol

We use the existing isolated environment and CIFAR-10 data, with split seed 1 and the training seed specified by each run. Training uses 45,000 images, validation uses 5,000 and testing uses 10,000. Each full epoch has 352 updates with batch size 128, including the last 72 images. Training uses random crops after four pixels of padding, horizontal flips, Nesterov SGD with momentum 0.9 and weight decay 0.0001. All cases run to epoch 500 without early stopping.

For one-based epoch t, the final block has survival q(t) = 0.90 − 0.50 × (t − 1) / 499 through epoch 300. Each of 54 residual blocks uses p(l,t) = 1 − l/54 × (1 − q(t)). Gates are independent across blocks and shared across the minibatch. Inference executes every branch and scales its output by its checkpoint probability. All cases use learning rate 0.1 for epochs 1–250 and 0.01 for epochs 251–350.

C0 saves a separate copy of the entire training state at epoch 300 in `C0 - Linear baseline/runs/seed-7/shared.pt`. This includes model and BatchNorm buffers, optimizer momentum, all recorded epochs, the first best loss and accuracy snapshots, Python, NumPy, CPU and GPU random states, and data-loader generators. The runner verifies the copy against the live checkpoint and records a SHA-256 digest in `shared.json`. Other cases read that copy and verify it against the digest and C0 settings. Each maintains its own `last.pt` to recover after interruption.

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
