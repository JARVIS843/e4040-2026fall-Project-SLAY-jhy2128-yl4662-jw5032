# C1 · Survival probability plateau

Does holding survival constant for the final 100 epochs reduce late validation loss or improve final accuracy? Compare C1 with C0. The change also makes survival fall about twice as fast during epochs 301–400 and reduces the number of active residual branches.

<!-- RESULTS:START -->
## Status

Planned. This case starts at epoch 301 using the verified [C0 checkpoint](<../C0 - Linear baseline/README.md>). C0 does not launch this case automatically.
<!-- RESULTS:END -->

## Intervention

Linearly reduce final-block survival from C0’s epoch-300 value of 0.6004 to 0.40 at epoch 400. Hold 0.40 through epoch 500. The 54 block probabilities continue to decline linearly with block depth.

Keep the original learning rate of 0.01 through epoch 375 and 0.001 from epoch 376 through 500.

Optimize hard-label cross-entropy throughout. The student trains without a teacher.

## Reproduction

Follow the [shared protocol and evaluation rules](../README.md). The selected training seed comes from the [C0 screen](<../C0 - Linear baseline/seed-screen/README.md>). From the repository root, run `bash 'Option C Ablation/screen.sh' --case C1` once the winner has reached epoch 300 and both `shared.pt` and `shared.json` are available. The runner checks the source digest and restores the full training state. The same command recovers an interrupted case. Local outputs go to `runs/seed-N/` for selected seed N, with verified results published here after epoch 500.
