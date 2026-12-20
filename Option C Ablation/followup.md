# Two-step survival schedule · 0.40 then 0.30 · Seed 7

The final block uses 0.40 for epochs 301–400 and 0.30 for epochs 401–500. The [C6.5 rerun](<C6.5 - Two-step plateau 0.40 to 0.30/README.md>) is the control for C7 and C8. C9 uses the same decaying teacher weight as C7 and changes only the teacher predictions.

[C6](<C6 - Immediate plateau/README.md>) is the verified historical reference. It switched to 0.40 at epoch 301 and stayed there through epoch 500.

| Experiment | Question | Results |
|---|---|---|
| [C7 - 0.40 to 0.30 and decaying distillation](<C7 - 0.40 to 0.30 and decaying distillation/README.md>) | Can a frozen teacher improve convergence as survival drops to 0.30? | Pending verification |
| [C8 - 0.40 to 0.30 and earlier learning rate](<C8 - 0.40 to 0.30 and earlier learning rate/README.md>) | Does reducing the learning rate 25 epochs earlier improve late convergence? | Pending verification |
| [C9 - 0.40 to 0.30 and ensemble teacher](<C9 - 0.40 to 0.30 and ensemble teacher/README.md>) | Does adding the epoch-252 teacher to the epoch-283 teacher improve on C7? | Pending verification |

## Verified scores

| Case | Peak epoch | Selected test error | Final test error | Late validation accuracy | Late validation loss | Late calibration error | Training minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 · Linear | 496 | 5.29% | 5.22% | 94.8290% | 0.25104 | 3.481% | 52.2 |
| C6 · Immediate 0.40 | 496 | 5.35% | 5.25% | 94.7795% | 0.27094 | 3.717% | 50.2 |
| C6.5 · 0.40 → 0.30 | 494 | 5.56% | 5.33% | 94.8795% | 0.24166 | 3.362% | 49.8 |

Selection uses the first maximum validation accuracy over all 500 epochs. Final scores use epoch 500. Late metrics average epochs 461–500, with calibration error measured in 15 equal-width confidence bins. Training minutes cover epochs 301–500, including any teacher passes and excluding validation.

These comparisons share one screened seed and a validation split already used for selection. Small differences may reflect numerical variability or checkpoint choice. Confirm them across matched seeds. A lower cross-entropy can reflect less confident mistakes even when accuracy falls.

## Phase 3

After all three branches pass verification, Phase 3 compares the frozen models, temperature scaling and probability ensembles. These results are reported separately in `Phase 3 - Inference/README.md` so each training comparison retains its original scores.

Run `bash 'Option C Ablation/followup.sh'` from the repository root for the queue and subsequent inference study. The [original study](README.md) documents the shared Seed 7 checkpoint and CIFAR-10 split.
