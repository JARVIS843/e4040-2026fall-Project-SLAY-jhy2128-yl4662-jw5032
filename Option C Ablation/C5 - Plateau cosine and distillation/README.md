# C5 · Survival plateau, cosine learning rate and self-distillation

Does the complete intervention outperform the individual modifications? Compare C5 with C3 for the incremental effect of distillation, with C4 for the joint schedule change and with C0 for the overall difference. Compare with C1 and C2 before attributing a gain to the combination.

<!-- RESULTS:START -->
## Status

Planned. This case starts at epoch 301 using the verified [C0 checkpoint](<../C0 - Linear baseline/README.md>). C0 does not launch this case automatically.
<!-- RESULTS:END -->

## Intervention

Linearly reduce final-block survival from C0’s epoch-300 value of 0.6004 to 0.40 at epoch 400. Hold 0.40 through epoch 500. The 54 block probabilities continue to decline linearly with block depth.

Use learning rate 0.01 through epoch 350. Apply a single cosine decay with no restart from 0.01 at epoch 350 to 0.001 at epoch 400. At epoch t in that interval, the rate is 0.001 + 0.0045 × (1 + cos(π × (t − 350) / 50)). Keep 0.001 through epoch 500.

From epochs 301–500, freeze the first maximum-validation-accuracy model from C0’s first 300 epochs. The teacher uses its own checkpoint scaling in evaluation mode on exactly the student’s augmented images. Use temperature T = 2 and minimize 0.85 × hard-label cross-entropy + 0.15 × T² × KL(teacher ‖ student), with both distributions softened at T. The recorded training loss remains the hard-label cross-entropy. The separate objective column records the combined loss. Evaluation uses only the student.

## Reproduction

Follow the [shared protocol and evaluation rules](../README.md). The selected training seed comes from the [C0 screen](<../C0 - Linear baseline/seed-screen/README.md>). From the repository root, run `bash 'Option C Ablation/screen.sh' --case C5` once the winner has reached epoch 300 and both `shared.pt` and `shared.json` are available. The runner checks the source digest and restores the full training state. The same command recovers an interrupted case. Local outputs go to `runs/seed-N/` for selected seed N, with verified results published here after epoch 500.
