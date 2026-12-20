# C3 · Survival plateau and cosine learning rate

Does gradually reducing the learning rate as survival approaches its plateau improve convergence? Compare C3 with C1 to isolate the learning-rate change and with C2 to isolate the survival change. For accuracy, the interaction estimate is (C3 − C2) − (C1 − C0).

<!-- RESULTS:START -->
## Status

Planned. This case starts at epoch 301 using the verified [C0 checkpoint](<../C0 - Linear baseline/README.md>). C0 does not launch this case automatically.
<!-- RESULTS:END -->

## Intervention

Linearly reduce final-block survival from C0’s epoch-300 value of 0.6004 to 0.40 at epoch 400. Hold 0.40 through epoch 500. The 54 block probabilities continue to decline linearly with block depth.

Use learning rate 0.01 through epoch 350. Apply a single cosine decay with no restart from 0.01 at epoch 350 to 0.001 at epoch 400. At epoch t in that interval, the rate is 0.001 + 0.0045 × (1 + cos(π × (t − 350) / 50)). Keep 0.001 through epoch 500.

Optimize hard-label cross-entropy throughout. The student trains without a teacher.

## Reproduction

Follow the [shared protocol and evaluation rules](../README.md). The selected training seed comes from the [C0 screen](<../C0 - Linear baseline/seed-screen/README.md>). From the repository root, run `bash 'Option C Ablation/screen.sh' --case C3` once the winner has reached epoch 300 and both `shared.pt` and `shared.json` are available. The runner checks the source digest and restores the full training state. The same command recovers an interrupted case. Local outputs go to `runs/seed-N/` for selected seed N, with verified results published here after epoch 500.
