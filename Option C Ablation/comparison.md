# C0–C5 · Seed 7 results

Each row uses the first peak in validation accuracy and the separate epoch-500 model. Only verified runs appear. Positive gains mean fewer test errors than C0 under the same rule.

| Case | Peak epoch | Validation accuracy | Selected test error | Gain (pp) | Final test error | Gain (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [C0 - Linear baseline](<C0 - Linear baseline/README.md>) | 496 | 95.10% | 5.29% | +0.00 | 5.22% | +0.00 |
| [C1 - Survival plateau](<C1 - Survival plateau/README.md>) | 464 | 95.00% | 5.48% | -0.19 | 5.19% | +0.03 |
| [C2 - Cosine learning rate](<C2 - Cosine learning rate/README.md>) | 492 | 94.96% | 5.43% | -0.14 | 5.30% | -0.08 |
| [C3 - Plateau and cosine](<C3 - Plateau and cosine/README.md>) | 496 | 94.98% | 5.36% | -0.07 | 5.28% | -0.06 |
| [C4 - Self-distillation](<C4 - Self-distillation/README.md>) | 484 | 94.90% | 5.28% | +0.01 | 5.20% | +0.02 |
| [C5 - Plateau cosine and distillation](<C5 - Plateau cosine and distillation/README.md>) | 486 | 94.88% | 5.38% | -0.09 | 5.31% | -0.09 |

All branches share the same selected seed and initial 300 epochs. Differences describe this trajectory. See the [study design](README.md) for limitations.
