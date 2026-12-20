# C4 · Self-distillation

Can predictions from an earlier checkpoint preserve accuracy as stochastic skipping becomes more aggressive? Compare C4 with C0 at the same epochs. Inspect validation cross-entropy and calibration as well as accuracy, and report teacher computation separately from student branch counts.

<!-- RESULTS:START -->
## Status

Planned. This case starts at epoch 301 using the verified [C0 checkpoint](<../C0 - Linear baseline/README.md>). C0 does not launch this case automatically.
<!-- RESULTS:END -->

## Intervention

Continue C0’s linear final-block survival schedule through epoch 500. For epoch t, q(t) = 0.90 − 0.50 × (t − 1) / 499.

Keep the original learning rate of 0.01 through epoch 375 and 0.001 from epoch 376 through 500.

From epochs 301–500, freeze the first maximum-validation-accuracy model from C0’s first 300 epochs. The teacher uses its own checkpoint scaling in evaluation mode on exactly the student’s augmented images. Use temperature T = 2 and minimize 0.85 × hard-label cross-entropy + 0.15 × T² × KL(teacher ‖ student), with both distributions softened at T. The recorded training loss remains the hard-label cross-entropy. The separate objective column records the combined loss. Evaluation uses only the student.

## Reproduction

Follow the [shared protocol and evaluation rules](../README.md). The selected training seed comes from the [C0 screen](<../C0 - Linear baseline/seed-screen/README.md>). From the repository root, run `bash 'Option C Ablation/screen.sh' --case C4` once the winner has reached epoch 300 and both `shared.pt` and `shared.json` are available. The runner checks the source digest and restores the full training state. The same command recovers an interrupted case. Local outputs go to `runs/seed-N/` for selected seed N, with verified results published here after epoch 500.
