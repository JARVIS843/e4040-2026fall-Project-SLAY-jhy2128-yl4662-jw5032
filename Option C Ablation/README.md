# Option C ablation on CIFAR-10

**C9 had the lowest test error under the primary checkpoint rule.** Its two frozen teachers trained a single ResNet-110 student. At epoch 487, that student achieved **94.77% test accuracy (5.23% error)**, six fewer mistakes than the linear C0 baseline on 10,000 images. At exactly 500 epochs, **C1 led with 94.81% accuracy (5.19% error)**, three fewer mistakes than C0. C9 finished at 94.79% (5.21% error).

The stronger finding concerns **validation loss**. C9 had lower cross-entropy than both C0 and the single-teacher C7 in every epoch from 301 to 500. It also took 99.4 minutes to train those epochs, compared with 52.2 for C0. For an accuracy-focused comparison, keep C0 as the baseline. For a study of loss and calibration, C9 is the strongest candidate to replicate. All runs share one screened training seed.

[Training scores](#all-completed-training-runs) · [Five follow-ups](followup.md) · [Phase 3 inference](#phase-3-inference) · [Study design](#shared-protocol) · [Reproduction](#verification-and-reproduction)

![Selected and fixed-epoch test errors, late validation loss and training time for all 14 completed runs](analysis/training-overview.png)

The highlighted rows lead under the two checkpoint rules. Each line connects two scores for the same run. A longer line means checkpoint choice mattered more. The two C6.5 rows are separate completed runs.

## All completed training runs

The **selected** model is the first epoch attaining the highest validation accuracy over all 500 epochs. **Final** always means epoch 500. Both test columns report error, so lower is better. A difference of 0.01 percentage points is one test image. The minimum validation loss is a separate diagnostic. The training study evaluated only the selected and final models on test.

| Experiment and report | Selected epoch | Peak validation accuracy | Selected test error | Final test error | Late validation accuracy | Late validation loss | Training min |
|---|---:|---:|---:|---:|---:|---:|---:|
| [C0 · Linear baseline](<C0 - Linear baseline/README.md>) | 496 | **95.10%** | 5.29% | 5.22% | 94.8290% | 0.25104 | 52.2 |
| [C1 · Ramp to 0.40](<C1 - Survival plateau/README.md>) | 464 | 95.00% | 5.48% | **5.19%** | 94.7900% | 0.26508 | 52.3 |
| [C2 · Cosine learning rate](<C2 - Cosine learning rate/README.md>) | 492 | 94.96% | 5.43% | 5.30% | 94.7855% | 0.25765 | 53.9 |
| [C3 · Ramp and cosine](<C3 - Plateau and cosine/README.md>) | 496 | 94.98% | 5.36% | 5.28% | 94.8030% | 0.26753 | 52.2 |
| [C4 · One fixed teacher](<C4 - Self-distillation/README.md>) | 484 | 94.90% | 5.28% | 5.20% | 94.6935% | 0.24414 | 81.2 |
| [C5 · Ramp, cosine and teacher](<C5 - Plateau cosine and distillation/README.md>) | 486 | 94.88% | 5.38% | 5.31% | 94.6975% | 0.25040 | 80.1 |
| [C6 · Immediate 0.40](<C6 - Immediate plateau/README.md>) | 496 | 95.00% | 5.35% | 5.25% | 94.7795% | 0.27094 | 50.2 |
| [C6.5 · 0.50 → 0.40 (original)](<C6.5 - Two-step plateau/README.md>) | 484 | 94.92% | 5.33% | 5.31% | 94.7605% | 0.26263 | 52.0 |
| [C6.5 · 0.40 → 0.30](<C6.5 - Two-step plateau 0.40 to 0.30/README.md>) | 494 | 95.08% | 5.56% | 5.33% | 94.8795% | 0.24166 | **49.8** |
| [C7 · Early single teacher](<C7 - 0.40 to 0.30 and decaying distillation/README.md>) | 494 | 95.04% | 5.50% | 5.22% | 94.8190% | 0.24483 | 78.1 |
| [C7.5 · Delayed single teacher](<C7.5 - 0.40 to 0.30 and delayed distillation/README.md>) | 425 | 95.06% | 5.44% | 5.32% | **94.8825%** | 0.24231 | 59.2 |
| [C8 · Earlier rate drop](<C8 - 0.40 to 0.30 and earlier learning rate/README.md>) | 494 | 94.90% | 5.50% | 5.32% | 94.6640% | 0.24201 | 50.3 |
| [C9 · Early teacher pair](<C9 - 0.40 to 0.30 and ensemble teacher/README.md>) | 487 | 94.94% | **5.23%** | 5.21% | 94.7445% | **0.21817** | 99.4 |
| [C9.5 · Delayed teacher pair](<C9.5 - 0.40 to 0.30 and delayed ensemble distillation/README.md>) | 496 | 95.06% | 5.42% | 5.35% | 94.8810% | 0.24281 | 65.4 |

Late metrics average epochs 461–500. Training minutes cover epochs 301–500, including reused epochs and teacher forward passes, excluding validation. Bold values mark the best observation in each metric column. The [detailed summary](analysis/training-summary.csv) includes test accuracy, loss and calibration under both rules, minimum-loss epochs, time to each convergence threshold, newly trained epochs and student block counts.

There are **13 current cases** plus the preserved original C6.5 pass. From here on, C6.5 refers to the **0.40 → 0.30** control. All five follow-ups used this schedule. Every score in the table above comes from an individual trained model before inference adjustments.

## What improved convergence?

### C0–C5 · Gradual schedules and a fixed teacher

C0 lowers the deepest block’s survival probability linearly from 0.90 to 0.40 over 500 epochs. C1 accelerates the decline after epoch 300, reaches 0.40 at 400 and holds it there. C2 retains linear survival and replaces the last learning-rate step with a cosine decay from 0.01 at epoch 350 to 0.001 at 400. C3 uses both changes. C4 adds the frozen epoch-283 teacher to C0, and C5 adds it to C3. Both use a constant distillation weight of 0.15 from epoch 301.

**The two schedule changes partly offset each other’s costs.** At the selected checkpoints, C3 made 12 fewer test errors than C1 and seven fewer than C2, yet seven more than C0. The accuracy interaction, (C3 − C2) − (C1 − C0), was +0.26 percentage points under the primary rule and −0.01 at epoch 500. C1 alone moved by 29 test images between its two checkpoints. A claim that the schedules reliably help each other would depend too heavily on which checkpoints we compare.

**Lower training loss did not prevent late overfitting.** From epochs 376–400 to 461–500, C3’s hard-label training loss fell from 0.02614 to 0.02289 while validation loss rose from 0.25894 to 0.26753. C1 initially had lower validation loss than C0 (0.25208 versus 0.26173 in epochs 376–400), but the ordering reversed in the final 40 epochs. Reaching 0.40 earlier changes both the rate of decline and the time spent at the plateau.

**The teacher improved probability estimates more consistently than classification.** C4 led these six runs at the selected checkpoint by one test image over C0. Adding its teacher to C3 reduced late validation loss from 0.26753 to 0.25040, while C5 made two more selected and three more final test mistakes than C3. All six minimum-loss checkpoints came from the same epoch-252 model. Their post-300 trajectories reveal the differences that the shared minimum hides.

See the [original score differences](comparison.md), [six-case overview](analysis/overview.png), [schedule histories](analysis/C3-comparison.png), [teacher histories](analysis/C5-comparison.png) and [window averages](analysis/windows.csv).

### C6 and both C6.5 runs · Earlier reductions in survival

C6 dropped immediately to 0.40 at epoch 301. Its validation loss fell from 0.26565 to 0.22083 in that epoch and then rebounded to a late mean of 0.27094, the highest in the study. C6 first averaged 94.8% validation accuracy over 20 consecutive epochs at epoch 404, compared with 494 for C1. C1 had the lower final test error.

The two C6.5 passes changed survival at epochs 301 and 401. The original used 0.50 then 0.40. The rerun used 0.40 then 0.30. The rerun reduced late validation loss by 0.02097 and raised peak validation accuracy from 94.92% to 95.08%, yet made 23 more selected and two more final test mistakes. Because both plateau values changed, **C6 is the closer control for the second drop**.

C6.5 had lower validation loss than C6 throughout epochs 401–500. Across the switch to 0.30, its mean loss fell from 0.24816 in epochs 391–400 to 0.22211 in 401–410. By the last 40 epochs it was back to 0.24166. The second step reduced the late loss level and left a residual upward trend. C6 and C6.5 already differed numerically before epoch 401, so part of the gap could have developed earlier.

### C7–C9.5 · One teacher, two teachers or a different learning rate?

![Validation loss and accuracy for the early and delayed teacher comparisons against C6.5](analysis/teacher-histories.png)

The curves show trailing 10-epoch means. The dotted vertical line marks the drop to 0.30. Shading marks the 64 epochs with positive delayed teacher weight. The right-hand curves overlap through epoch 400 because they share the same training state. See the [follow-up report](followup.md) for the five direct comparisons and their separate training costs.

- **C7 vs C6.5.** The single teacher lowered hard-label training loss and raised validation loss in every epoch from 401 to 500. C7 still made 11 fewer final test mistakes. Its 20-epoch mean validation accuracy reached 94.8% at epoch 460, 62 epochs after the control.
- **C8 vs C6.5.** Moving the learning-rate drop from epoch 376 to 351 lowered validation loss in all 25 epochs when the rates differed, then in only one of the next 25. C8 finished one test image ahead and averaged 0.2155 percentage points less late validation accuracy.
- **C9 vs C7.** Replacing the single teacher target with an equal mixture of two reduced mean late validation loss from 0.24483 to 0.21817 and calibration error from 3.441% to 3.143%. C9 made 27 fewer selected test mistakes and one fewer at epoch 500. It also had the lowest test cross-entropy under both rules (0.21352 and 0.21323).
- **C7.5 and C9.5.** Both reached minimum validation loss at epoch 403, eight epochs before distillation began. C7.5 never beat C6.5 on loss while the teacher was active. C9.5 beat C7.5 in just two of those 64 epochs. They tied at 95.06% peak validation accuracy but first reached it at epochs 425 and 496 respectively. C9.5 made two fewer selected test mistakes and three more final mistakes than C7.5.

### Why the rankings differ

**Cross-entropy measures the probability assigned to the true class.** A model can become less confident on its mistakes, or more confident on correct predictions, without changing which class ranks first. C9’s late validation accuracy was 94.7445%, below C7.5’s 94.8825%, while its loss and calibration error were both lower. Aggregate metrics alone cannot tell us which examples changed confidence.

**A faster start depends on the target.** The table gives the first endpoint of a complete trailing 20-epoch window from epoch 301 onward whose mean validation accuracy met each threshold. A dash means no qualifying window by epoch 500. These are descriptive thresholds. The runs continued for the full budget.

| Case | 94.5% | 94.7% | 94.8% |
|---|---:|---:|---:|
| C0 | 390 | 411 | 486 |
| C1 | 389 | 459 | 494 |
| C6 | 387 | 394 | 404 |
| C6.5 | 385 | 392 | 398 |
| C7 | 385 | 395 | 460 |
| C8 | 391 | 498 | — |
| C9 | 380 | 391 | — |

C9 reached 94.5% first by epoch count, but its teachers made each epoch more expensive. From epoch 301, reaching that threshold took **40.4 training minutes for C9, 24.3 for C0 and 21.8 for C6.5**. C9 never sustained a 94.8% mean. C6.5 reached 94.8% in 25.1 minutes, compared with 48.8 for C0. Both delayed branches inherited the C6.5 crossing before they started independent training.

## Phase 3 inference

The [frozen-model study](<Phase 3 - Inference/README.md>) evaluated 98 inference settings on validation and test across all 13 current cases. An independent replay of the same checkpoints reproduced [all 196 measurements](<Phase 3 - Inference/scores.csv>) exactly. These evaluations required no further training.

| Inference setting | Passes | Validation accuracy | Test accuracy | Test error | Test loss | Test calibration error |
|---|---:|---:|---:|---:|---:|---:|
| C9 at 487, original | 1 | 94.94% | 94.77% | 5.23% | 0.21352 | 3.14% |
| C9 at 487, T = 1.5 | 1 | 94.94% | 94.77% | 5.23% | **0.16769** | **1.87%** |
| C1 at 500, T = 1.5 | 1 | 94.78% | 94.81% | 5.19% | 0.18436 | 2.50% |
| C9 at 487 + C0 at 283 | 2 | 94.74% | **94.83%** | **5.17%** | 0.20939 | 2.75% |
| All 13 final models | 13 | 94.88% | 94.79% | 5.21% | 0.22070 | 3.24% |

**Temperature scaling most directly addressed the original loss problem.** With T = 1.5, all 26 individual checkpoints had lower cross-entropy and calibration error on both splits. Every predicted class stayed the same. C9 at 487 had the lowest loss and calibration error on both splits after scaling. Its validation loss fell from 0.21932 to 0.17131. This is evidence of overconfidence in the trained model. It leaves the underlying training trajectory unchanged.

**The observed accuracy gain from ensembling was small.** Averaging C9 at 487 with C0 at 283 corrected 55 test mistakes and introduced 49 relative to C9 alone. It made two fewer mistakes than C1 at 500, the strongest single model on test, but lost ten correct predictions on validation relative to C9 alone. Pairing each selected model with its final checkpoint beat the selected model in all 13 test comparisons and the final model alone in just four. None of the six larger ensembles beat its strongest member on test accuracy.

For one-pass inference focused on reliable probabilities, the strongest result is C9 at 487 with T = 1.5. The two-pass accuracy result needs independent confirmation. See the [checkpoint comparisons](<Phase 3 - Inference/pair-gains.png>) for how the answer changes with the baseline.

## How much confidence should we place in the differences?

1. **One selected seed.** The [seed screen](<C0 - Linear baseline/seed-screen/README.md>) trained seeds 2–11 to epoch 30 and continued the top three to 100. Each stage ranked the last ten epochs by mean validation accuracy, then lower mean loss and then smaller seed number. Seed 7 rose from third to first. All branches share its first 300 epochs. Each epoch and each related branch is a repeated observation on this trajectory.
2. **Checkpoint and study selection.** Test scores played no role in choosing a checkpoint within a run. We did see earlier test results while designing later experiments, and the same 5,000 validation images informed screening, teacher selection and model selection. The rankings are exploratory. A difference of a few images can easily change under another selection rule.
3. **The original significance tests cover C0–C5 only.** The [paired audit](analysis/paired-errors.csv) found that selected C5 corrected 41 of C4’s mistakes and introduced 51. At epoch 500 it corrected 26 and introduced 37. Two-sided exact McNemar p-values were 0.348 and 0.207. None of the 15 test pairs under either checkpoint rule fell below 0.05 before correction. Phase 3 reports descriptive counts of corrected and introduced mistakes. Neither comparison measures variation across seeds.
4. **Numerical variation and design limits.** C1 and C3 differed at epoch 301 even though their learning rates first differed at 351. Matching per-block execution counts cannot establish identical minibatch masks or bitwise reproducibility. The original six cases omit two combinations of schedules and distillation. The delayed runs change teacher identity and weight as well as timing. Their comparisons with early runs cannot isolate the effect of delay.

For confirmation, repeat C0, C1, C7 and C9 on the same prespecified independent seeds, sharing the prefix separately within each seed. Compare C9 with C7 for teacher choice and with C0 for the overall gain and training cost. Keep the checkpoint rule fixed, report paired differences across seeds, and reserve a fresh evaluation set for the final comparison. To isolate delay, keep the teacher pair, weights and total exposure matched while shifting the supervision window.

## Shared protocol

- **Model and data.** CIFAR-10 ResNet-110 with 54 residual blocks, split seed 1, 45,000 training images, 5,000 validation images and 10,000 test images. Training uses random crops after four pixels of padding and horizontal flips. Each epoch has 352 updates at batch size 128, including the last 72 images, for 176,000 updates in a full trajectory. All completed runs reached 500 epochs without early stopping.
- **Survival.** At one-based epoch t, the deepest block uses q(t) = 0.90 − 0.50 × (t − 1) / 499 through epoch 300, where q is approximately 0.6004. C0 continues that line to 500. Block l has survival p(l,t) = 1 − (l / 54) × (1 − q(t)). Gates are independent across blocks and shared across each minibatch. Inference executes every block and scales the residual by its checkpoint probability. The expected active block count falls from 43.01 at epoch 300 to 37.50 at q = 0.40 and 34.75 at q = 0.30.
- **Optimization.** Nesterov SGD uses momentum 0.9 and weight decay 0.0001. The default learning rate is 0.1 for epochs 1–250, 0.01 for 251–375 and 0.001 for 376–500. C2, C3 and C5 use the cosine change above. C8 switches to 0.001 at 351. Training loss in the comparisons always means hard-label cross-entropy. Expected calibration error uses 15 equal-width confidence bins.
- **Distillation.** Teachers are frozen and see the same augmented batch as the student. At temperature 2 the student minimizes (1 − w) × hard-label cross-entropy + w × 2² × KL(teacher ‖ student) on softened probabilities. Only the student is used to report test scores. All reported training times include any teacher computation.

| Case | Training state restored | Teacher probabilities | Distillation weight w |
|---|---|---|---|
| C4, C5 | C0 at 300 | C0 at 283 | 0.15 through 500 |
| C7 | C0 at 300 | C0 at 283 | 0.15 through 350, then linear to zero at 500 |
| C9 | C0 at 300 | 50% C0 at 252 and 50% C0 at 283 | Same as C7 |
| C7.5 | C6.5 at 400 | C6.5 at 403 | Zero through 410, 0.05 at 411–425, then linear to zero at 475 |
| C9.5 | C6.5 at 400 | 25% C0 at 283 and 75% C6.5 at 403 | Same as C7.5 |

Epochs 252 and 283 were the first minimum loss and first maximum accuracy within the shared prefix. The delayed teacher came from the completed C6.5 control, selected by minimum validation loss over its full run. The delayed students trained independently from 401 and received teacher supervision only at 411–474. C8 restored C6.5 at 350 and used hard labels alone.

### Actual training budget

| Stage | Newly executed epochs |
|---|---:|
| Ten candidates to 30, three to 100, one to 500 | 910 |
| C1–C5 from the shared epoch-300 checkpoint | 1,000 |
| C6 and the current C6.5, 200 each | 400 |
| C7, C8, C7.5, C9, C9.5 | 750 |
| **Current study including screening** | **3,060** |
| Preserved original C6.5 | 200 |
| **Completed runs and screening including both C6.5 passes** | **3,260** |

The 13 current trajectories required 2,650 epochs excluding the extra 410 spent screening other seeds. Restoring C6.5 at 350 and 400 saved another 250 epochs relative to starting all five follow-ups from 300. Those five took a combined 4 h 48 min 15 s of training, or 5 h 00 min 19 s with validation. These sums exclude queue overhead, checkpoint verification and test evaluation. They are measured on the recorded RTX 5080 Laptop GPU. Interrupted historical attempts are excluded.

## Verification and reproduction

All 14 archived histories contain 500 ordered epochs. The review checked the 7,000 rows against their run histories, the saved schedules and shared prefixes, the first validation maxima and minima, and the recorded checkpoint digests. Many rows are inherited. The earlier paired audit also reproduced the stored scores of the 12 selected and final C0–C5 models from frozen weights.

### Rebuild reports from saved data

Run these commands from `Option C Ablation/` in the existing isolated environment. They read the stored results and produce plots and tables without training or model evaluation.

```bash
../.venv/bin/python -B training_overview.py
../.venv/bin/python -B plot_ablation.py
../.venv/bin/python -B phase3.py --report-only
```

[training_overview.py](training_overview.py) rebuilds both study-wide figures and the summary CSV. [plot_ablation.py](plot_ablation.py) rebuilds the original C0–C5 charts and window statistics. For a separate frozen-model re-evaluation of those six cases, `../.venv/bin/python -B audit_results.py` requires the local checkpoints and CIFAR-10 data. The individual reports link to archived metrics, configurations and verified summaries.

To replay the frozen checkpoints and compare with the existing Phase 3 scores without replacing them, run `../.venv/bin/python -B -u phase3.py --verify-only` from this directory. This requires the local checkpoints and CIFAR-10 data.

### Running the two-step plateau study

From the repository root, the following launchers use the existing isolated environment. The full follow-up launcher includes Phase 3 inference. Use an individual case to limit execution to one training branch.

| Command | Scope |
|---|---|
| `bash 'Option C Ablation/screen.sh'` | Seed screen and winning C0 continuation |
| `bash 'Option C Ablation/overnight.sh'` | C1 → C2 → C3 → C4 → C5, in tmux session `option-c-overnight` |
| `bash 'Option C Ablation/C6.5 - Two-step plateau 0.40 to 0.30/run.sh'` | Current two-step control and saved fork states |
| `bash 'Option C Ablation/followup.sh' --case C9` | One foreground case, with choices C7, C8, C7.5, C9 and C9.5 |
| `bash 'Option C Ablation/followup.sh'` | C7 → C8 → C7.5 → C9 → C9.5 → Phase 3, in tmux session `option-c-followup` |
| `bash 'Option C Ablation/followup.sh' --case phase3` | Frozen-model inference alone |

C0 stores `C0 - Linear baseline/runs/seed-7/shared.pt` and its digest in `shared.json`. The state includes model and BatchNorm buffers, optimizer momentum, history, best snapshots, Python, NumPy, CPU, GPU and data-loader generator states. Continuations verify the shared state and maintain their own `last.pt`. The current queue needs the completed 0.40 → 0.30 control and its saved checkpoints. It reads C6 as a historical reference.

The queues check completed runs, skip verified training and retry failures once. Relaunch after an interruption to resume from a saved epoch. Local status and logs are in `logs/overnight.json`, `logs/overnight.log`, `logs/followup.json` and `logs/followup.log`. Each branch also has `logs/training.log` and `runs/seed-7/status.json`. Check the final status for `complete` or `finished_with_errors`. Use `--smoke` for the separate miniature check. WSL must remain running. Local checkpoints, logs and archives are outside the published results.

### Preserved earlier runs

The original Seed 1 baseline paused after epoch 405. Its historical resume command is `bash 'Option C Ablation/run.sh' C0 --resume`. The [seed-screen report](<C0 - Linear baseline/seed-screen/README.md>) compares it with Seed 7 at matched epochs.

The original single-step C7 stopped after epoch 328. Its launcher and files are under `.archive/immediate-plateau/`. The 0.50 → 0.40 version of C7 stopped after epoch 316. Its C7–C9 directories remain separate, with queue records under `.archive/two-step-050-040/` and a preserved C6.5 copy under `.archive/C6.5-050-040/`. The active queue excludes these attempts. The original C6.5 report remains linked in the results table for historical comparison.
