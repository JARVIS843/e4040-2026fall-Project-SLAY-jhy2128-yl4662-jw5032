# C2 · Cosine learning rate

Does smoothing the second learning-rate reduction improve validation accuracy or loss while the network continues to skip more branches? Compare C2 with C0. The first reduction at epoch 251 remains unchanged.

<!-- RESULTS:START -->
## Status

Planned. This case starts at epoch 301 using the verified [C0 checkpoint](<../C0 - Linear baseline/README.md>). C0 does not launch this case automatically.
<!-- RESULTS:END -->

## Intervention

Continue C0’s linear final-block survival schedule through epoch 500. For epoch t, q(t) = 0.90 − 0.50 × (t − 1) / 499.

Use learning rate 0.01 through epoch 350. Apply a single cosine decay with no restart from 0.01 at epoch 350 to 0.001 at epoch 400. At epoch t in that interval, the rate is 0.001 + 0.0045 × (1 + cos(π × (t − 350) / 50)). Keep 0.001 through epoch 500.

Optimize hard-label cross-entropy throughout. The student trains without a teacher.

## Reproduction

Follow the [shared protocol and evaluation rules](../README.md). The selected training seed comes from the [C0 screen](<../C0 - Linear baseline/seed-screen/README.md>). From the repository root, run `bash 'Option C Ablation/screen.sh' --case C2` once the winner has reached epoch 300 and both `shared.pt` and `shared.json` are available. The runner checks the source digest and restores the full training state. The same command recovers an interrupted case. Local outputs go to `runs/seed-N/` for selected seed N, with verified results published here after epoch 500.
