# Stochastic Depth: Reproduction and Survival-Schedule Extensions

**ECBM E4040 · Columbia University · Fall 2026 · Team SLAY**  
Jarvis Yang (jhy2128), Yuhui Liu / Ula (yl4662), Morgan Wei (jw5032)

We reproduce **Deep Networks with Stochastic Depth** and investigate how survival schedules, learning-rate changes, distillation, and inference adjustments affect classification accuracy, prediction confidence, and computation.

[Original paper](https://arxiv.org/abs/1603.09382) · [Setup and reproduction](REPRODUCTION.md) · [Complete ablation results](<Option C Ablation/README.md>) · [Follow-up experiments](<Option C Ablation/followup.md>) · [Inference study](<Option C Ablation/Phase 3 - Inference/README.md>)

Our implementation uses **Python/PyTorch with TA approval**, as confirmed by the team. The original TensorFlow/Keras discussion is preserved in the historical notes. This overview is based on the completed records in repository snapshot `e55dbec`.

## Project at a glance

- **Reproduction:** four completed ResNet-110 runs on CIFAR-10 and CIFAR-100. Original stochastic depth improves both local constant-depth baselines.
- **Training extensions:** stronger fixed skipping, two linear temporal schedules, validation-based seed screening, and controlled continuation experiments.
- **Completed ablation:** 14 training trajectories in the comparison table—13 current cases plus the preserved original C6.5 variant. These are not 14 independent runs trained from scratch.
- **Best primary ablation result:** C9's single student reaches **5.23% test error**, compared with C0's 5.29%, using the first maximum validation accuracy to select each checkpoint.
- **Best fixed-budget single-model result:** C1 reaches **5.19% test error at epoch 500**.
- **Inference study:** 98 fixed settings evaluated on validation and test, giving 196 archived measurements. The lowest observed test error is **5.17%** for a two-checkpoint ensemble; this is an exploratory test-table result, not a validation-selected replacement for the primary training comparison.

The paper's **5.25%** reference is its **ResNet-110 CIFAR-10** result. It also reports **4.91% with ResNet-1202**. Small numerical gains over the 110-layer reference do not establish statistical superiority or a new state of the art.

## Step 1 — Establish the reproduction protocol

We implement ResNet-110 with **54 residual blocks** and compare constant depth with original stochastic depth. The four reproduction runs use:

| Setting | Configuration |
|---|---|
| Datasets | CIFAR-10 and CIFAR-100, using 100 fine labels for CIFAR-100 |
| Split per dataset | 45,000 training / 5,000 validation / 10,000 test images |
| Training | 500 epochs, batch size 128, training seed 1, split seed 1 |
| Optimization | `paper` protocol; Nesterov SGD, momentum 0.9, weight decay 0.0001 |
| Learning rate | 0.1 through epoch 250; 0.01 at 251–375; 0.001 at 376–500 |
| Augmentation | Random crop with four-pixel padding and horizontal flip; training-derived normalization |
| Model selection | First minimum validation error, equivalent to first maximum validation accuracy |

For residual block `l = 1,…,54`, survival probability is:

```text
p_l(t) = 1 − (l / 54) × (1 − q(t))
```

Here `q(t)` is the final block's survival probability and `t` is the one-based training epoch. Each minibatch samples one independent gate per block, shared across its images. A closed gate skips the residual branch's convolutions and BatchNorm while retaining the shortcut. **Images and labels are not discarded.**

Evaluation executes every residual branch and scales its output using its checkpoint-specific survival probability. Resumption restores the model, optimizer, BatchNorm buffers, epoch, configuration, and relevant random/data-loader states. See [REPRODUCTION.md](REPRODUCTION.md) for installation, dataset access, training and evaluation commands.

## Step 2 — Reproduce the original CIFAR comparisons

| Dataset | Method | Selected epoch | Validation error | Test error | Paper test error | Difference (pp) |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-10 | Constant depth | 312 | 5.92% | 6.04% | 6.41% | −0.37 |
| CIFAR-10 | Original stochastic depth | 418 | 5.32% | 5.50% | 5.25% | +0.25 |
| CIFAR-100 | Constant depth | 330 | 26.88% | 26.97% | 27.76% | −0.79 |
| CIFAR-100 | Original stochastic depth | 458 | 24.94% | 24.97% | 24.98% | −0.01 |

Original stochastic depth uses `q(t) = 0.50`: fixed over training, but decreasing across block depth. It reduces our test error by **0.54 percentage points on CIFAR-10** and **2.00 points on CIFAR-100**. The CIFAR-100 paper reference follows Table 1; other locations in the paper give inconsistent constant-depth values.

| Dataset | Method | Training time | Training + evaluation |
|---|---|---:|---:|
| CIFAR-10 | Constant depth | 4h 51m 51s | 5h 10m 13s |
| CIFAR-10 | Stochastic depth | 3h 53m 34s | 4h 12m 15s |
| CIFAR-100 | Constant depth | 4h 39m 49s | 4h 57m 10s |
| CIFAR-100 | Stochastic depth | 3h 45m 31s | 4h 2m 50s |

Logged training time falls by approximately **20.0% and 19.4%**. Timers exclude setup, pauses and checkpoint serialization. Some early CIFAR-10 baseline epochs overlapped timing probes; the CIFAR-100 constant-depth run resumed after epoch 8. These are observational timing measurements.

![Original CIFAR reproduction curves](results/cifar110/figures/figure3-cifar.png)

[Metrics, configurations and provenance](results/cifar110/README.md)

## Step 3 — Compare stronger fixed skipping and temporal survival

We first test whether more skipping helps, then whether its timing matters. All schedules retain depth-dependent survival across the 54 blocks.

| Setting | Final-block survival q(t) | Accuracy-selected epoch | Test error at that epoch | Epoch-500 test error |
|---|---|---:|---:|---:|
| A: original stochastic depth | Fixed 0.50 | 418 | 5.50% | 5.30% |
| B: stronger fixed skipping | Fixed 0.45 | 465 | 5.77% | 5.83% |
| C: temporal survival | 0.90 − 0.60 × (t−1)/499 | 424 | 5.52% | 5.61% |
| Refined temporal survival | 0.90 − 0.50 × (t−1)/499 | 495 | 5.25% | 5.34% |

**What we learned:** fixed 0.45 saves work but worsens test error relative to fixed 0.50. The 0.90→0.30 schedule nearly matches the original result. Raising the endpoint to 0.40 retains more late residual computation and motivates the next stage of analysis.

**Selection caveat:** the historical 0.90→0.40 run originally selected by validation cross-entropy. That rule selects epoch 252 and gives **6.30% test error**. Its 5.25% accuracy-selected result above is a retrospective comparison. The run stopped at 415 and then continued to 500; these are two budgets of **one trajectory**, not independent trials.

The temporal schedules use more student branch executions than fixed 0.50 over 500 epochs. Later runs also used an RTX 5080 **Laptop** GPU and different evaluation workloads. Their shorter elapsed training times cannot be attributed solely to the survival schedule.

Guides: [fixed 0.45](<0.45 depth/README.md>) · [linear 0.90→0.30](<0.9-0.3 depth/README.md>) · [linear 0.90→0.40](<0.9-0.4 Optimizations/README.md>)

## Step 4 — Select a common baseline and preserve a shared training state

We screen training seeds **2–11 using validation only**. Each runs 30 epochs; the top three continue to 100; the winner, **Seed 7**, continues to 500. Promotion uses the last ten epochs' mean validation accuracy, followed by lower mean validation loss and smaller seed number. No test scores enter promotion.

The screen uses **910 total training epochs**, including 500 on the winner, and records **4h 35m 04s training / 4h 49m 33s including validation**. This is a selection budget, not ten completed 500-epoch replications.

The resulting **C0** baseline retains linear 0.90→0.40 survival. It gives **5.29% test error at its validation-selected epoch 496**, and **5.22% at epoch 500**. These scores must remain separate.

We preserve C0's complete **epoch-300 checkpoint** for the continuation study. Later branches restore this shared state, or a specified later checkpoint from C6.5. Reusing a prefix saves computation but does not create independent training replications.

[Seed-screen records](<Option C Ablation/C0 - Linear baseline/seed-screen/README.md>) · [C0 baseline and shared state](<Option C Ablation/C0 - Linear baseline/README.md>)

## Step 5 — Test survival plateaus, learning-rate changes and self-distillation

We investigate why validation accuracy can remain high while validation cross-entropy rises. The first ablations vary survival timing, smooth the second learning-rate reduction, or use a frozen earlier checkpoint as a teacher.

- **C1:** reach survival 0.40 at epoch 400, then hold it.
- **C2:** use one cosine learning-rate transition over epochs 350–400, without restarts.
- **C3:** combine C1 and C2.
- **C4:** retain C0's schedules and add a frozen epoch-283 teacher.
- **C5:** add the same teacher to C3.
- **C6:** drop directly to survival 0.40 at epoch 301 and hold it.
- **Original C6.5:** use 0.50 for epochs 301–400, then 0.40.
- **Current C6.5:** use 0.40 for epochs 301–400, then 0.30.

The two C6.5 folders preserve different completed experiments. **C6.5 below means the current 0.40→0.30 control unless explicitly labeled original.**

The stronger two-step plateau lowers late validation loss and calibration error relative to C6, but does not improve test classification. Its mean validation loss still rises from **0.22211 over epochs 401–410** to **0.24166 over 461–500**. We therefore report mitigation of the late-loss problem rather than elimination of overfitting.

## Step 6 — Complete the teacher and learning-rate follow-ups

All five follow-ups are **completed and verified in the archived records**:

| Case | Intervention | Restored state | Newly trained epochs |
|---|---|---|---:|
| C7 | Early single teacher with decaying influence | C0 at 300 | 200 |
| C8 | Move the second learning-rate reduction to epoch 351 | C6.5 at 350 | 150 |
| C7.5 | Delayed single-teacher distillation | C6.5 at 400 | 100 |
| C9 | Early pair of frozen teachers with the C7 weight schedule | C0 at 300 | 200 |
| C9.5 | Delayed weighted teacher pair | C6.5 at 400 | 100 |

C7 uses C0's epoch-283 teacher; C9 adds the epoch-252 teacher. C7.5 uses C6.5's epoch-403 teacher during epochs 411–474. C9.5 uses the same delayed schedule with 25% teacher probability mass from C0 at 283 and 75% from C6.5 at 403. Teacher-assisted training still produces **one student model for ordinary inference**.

The five branches add **750 training epochs**, taking **4h 48m 15s training / 5h 00m 19s including validation**. These totals exclude verification, test evaluation, queue overhead and Phase 3.

### All completed training comparisons

Primary selection is the **first maximum validation accuracy across 500 epochs**. Final means epoch 500. Late CE averages validation cross-entropy over epochs 461–500. Training minutes compare the same epochs 301–500, **including reused epochs** and teacher computation, but excluding validation; they are not always newly incurred training time.

| Case | Selected epoch | Selected test error | Final test error | Late validation CE | Training minutes |
|---|---:|---:|---:|---:|---:|
| C0: linear baseline | 496 | 5.29% | 5.22% | 0.25104 | 52.2 |
| C1: survival ramp/plateau | 464 | 5.48% | **5.19%** | 0.26508 | 52.3 |
| C2: cosine LR | 492 | 5.43% | 5.30% | 0.25765 | 53.9 |
| C3: ramp + cosine | 496 | 5.36% | 5.28% | 0.26753 | 52.2 |
| C4: fixed teacher | 484 | 5.28% | 5.20% | 0.24414 | 81.2 |
| C5: ramp + cosine + teacher | 486 | 5.38% | 5.31% | 0.25040 | 80.1 |
| C6: immediate 0.40 | 496 | 5.35% | 5.25% | 0.27094 | 50.2 |
| C6.5 original: 0.50→0.40 | 484 | 5.33% | 5.31% | 0.26263 | 52.0 |
| C6.5 current: 0.40→0.30 | 494 | 5.56% | 5.33% | 0.24166 | **49.8** |
| C7: early single teacher | 494 | 5.50% | 5.22% | 0.24483 | 78.1 |
| C7.5: delayed single teacher | 425 | 5.44% | 5.32% | 0.24231 | 59.2 |
| C8: earlier LR reduction | 494 | 5.50% | 5.32% | 0.24201 | 50.3 |
| C9: early teacher pair | 487 | **5.23%** | 5.21% | **0.21817** | 99.4 |
| C9.5: delayed teacher pair | 496 | 5.42% | 5.35% | 0.24281 | 65.4 |

**Main finding:** C9 gives the best primary test result in this ablation, six fewer errors than C0 on 10,000 images. Its validation CE is lower than C0's and C7's in every epoch from 301 to 500, but training those epochs costs approximately 99.4 minutes versus C0's 52.2. The confidence-related benefit is more consistent than the small classification margin. Independent matched seeds are needed to establish repeatability.

![Completed training comparisons](<Option C Ablation/analysis/training-overview.png>)

[Detailed training analysis](<Option C Ablation/README.md>) · [Follow-up comparisons and incremental costs](<Option C Ablation/followup.md>)

## Step 7 — Evaluate frozen models, temperature scaling and ensembles

Phase 3 is **completed**. It evaluates 98 fixed settings on each split, giving **196 archived measurements**. The repository records an exact GPU replay of those measurements. No model weights, BatchNorm statistics, temperatures or mixture weights were fitted during this phase.

| Inference procedure | Forward passes | Test error | Test CE | Test ECE |
|---|---:|---:|---:|---:|
| C9 at 487, raw | 1 | 5.23% | 0.21352 | 3.14% |
| C9 at 487, fixed T=1.5 | 1 | 5.23% | **0.16769** | **1.87%** |
| C1 at 500, fixed T=1.5 | 1 | 5.19% | 0.18436 | 2.50% |
| C9 at 487 + C0 at 283 | 2 | **5.17%** | 0.20939 | 2.75% |

**Temperature scaling improves confidence metrics without changing classification.** Dividing logits by positive temperature 1.5 preserves their ordering. All 26 selected/final single checkpoints retain their top-1 predictions while improving CE and ECE on both splits. It does not change training convergence or correct misclassified images.

**Ensembling has a cost and a selection caveat.** The best observed pair corrects 55 test mistakes and introduces 49 relative to C9 alone, but on validation corrects 17 and introduces 27. It therefore should not be promoted as a validation-selected winner based on its test score. It also requires two forward passes. None of the six cross-branch group ensembles exceeds its strongest member's test accuracy.

[Full inference report, scores and verification commands](<Option C Ablation/Phase 3 - Inference/README.md>)

## How to interpret our results

- Separate validation-selected, fixed-final-epoch and exploratory inference results. Do not choose whichever rule gives each model its best test score.
- Distinguish classification accuracy from probability quality. Cross-entropy and ECE can improve while classification error increases. ECE here uses 15 equal-width confidence bins.
- Count reused prefixes once when reporting newly incurred computation. Include teacher forward passes in training cost and ensemble passes in inference cost.
- Temporal schedules change both training gates and checkpoint-specific inference scaling, so they do not isolate training order alone.
- One validation-screened seed, repeated use of validation, visible test results during iterative development, and nondeterministic execution limit generalization claims. These are exploratory extensions, not proof of a universally superior method.

## Repository navigation and running the project

| Location | Purpose |
|---|---|
| `stochastic_depth/` | Shared data, model, configurations, training and reporting |
| `REPRODUCTION.md`, `requirements.txt`, `setup.ps1` | Environment, datasets and original reproduction commands |
| `results/cifar110/`, `results/cifar10-p045/` | Original reproduction and fixed-0.45 archives |
| `0.9-0.3 depth/` | Initial temporal extension and historical provenance |
| `0.9-0.4 Optimizations/` | Historical 0.40 refinement and continuation |
| `Option C Ablation/` | Screened baseline, completed ablations, follow-ups and inference study |
| `docs/HISTORICAL_README.md` | Earlier meeting notes and plans, preserved separately from current progress |

After following the environment instructions in [REPRODUCTION.md](REPRODUCTION.md), use the appropriate documented entry point from the repository root:

| Command | Scope |
|---|---|
| `bash 'Option C Ablation/screen.sh'` | Seed screen and winning C0 continuation |
| `bash 'Option C Ablation/overnight.sh'` | C1–C5 queue |
| `bash 'Option C Ablation/C6.5 - Two-step plateau 0.40 to 0.30/run.sh'` | Current C6.5 control and fork checkpoints |
| `bash 'Option C Ablation/followup.sh' --case C9` | One follow-up case |
| `bash 'Option C Ablation/followup.sh'` | C7, C8, C7.5, C9, C9.5, then Phase 3 |
| `bash 'Option C Ablation/followup.sh' --case phase3` | Frozen-model inference |

These launchers assume the documented local environment, data and checkpoints. Completed verified runs are skipped by the queues. The older `Option C Ablation/run.sh` belongs to the historical Seed 1 workflow. Preserved interrupted attempts and provenance source copies are historical evidence; they are not additional completed experiments or interchangeable current entry points.

## Report and submission

The final report should cover the complete workflow above, including all five follow-ups and Phase 3. An earlier report that labels these stages pending must be updated before submission.

- [ ] Commit the final report PDF, editable source and figures to GitHub, and link the PDF here once its repository path is established.
- [ ] Confirm each member's actual reading, coding, experimentation and writing contributions, including fractions in the report.
- [ ] Check the course-provided modified IEEE template and minimum four-page requirement.
- [ ] Restore the absent `0.9-0.3 depth/report.py` or correct its documented callers, then verify the submission from a fresh checkout.
- [ ] Upload large model weights to a student's personal LionDrive and add the accessible download link plus checkpoint/configuration mapping here. **Weight link: not yet supplied.**
- [ ] Submit the repository URL to Gradescope.
- [ ] Upload the report PDF to CourseWorks and GitHub, following the course's individual-upload instructions.

All project work belongs in the private GitHub Classroom repository except large model weights. Dataset download and access instructions belong in the reproduction guide; do not upload datasets to CourseWorks. The report must include the [repository URL](https://github.com/JARVIS843/e4040-2026fall-Project-SLAY-jhy2128-yl4662-jw5032).
