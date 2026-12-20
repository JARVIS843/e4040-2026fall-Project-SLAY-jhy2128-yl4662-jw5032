# C8 · 0.40 to 0.30 and earlier learning rate

Does reducing the learning rate 25 epochs earlier improve late convergence?

## Design

This run retains the first 300 epochs of the [Seed 7 baseline](<../C0 - Linear baseline/README.md>) and follows the [C6.5 rerun](<../C6.5 - Two-step plateau 0.40 to 0.30/README.md>). The deepest block’s survival probability changes from 0.6004 at epoch 300 to **0.40 for epochs 301–400** and **0.30 for epochs 401–500**. Survival declines linearly across the 54 blocks. The expected number of active blocks per training minibatch falls from 43.01 to 37.50 and then 34.75. Evaluation uses all blocks with checkpoint-specific residual scaling.

The learning rate is 0.01 at epoch 301 and falls to 0.001 at epoch 351. Reuse the complete C6.5 state through epoch 350, including optimizer momentum and random states. C8 changes only the learning rate in epochs 351–375 relative to C6.5. Both use hard-label cross-entropy. Differences after epoch 375 can persist even though the rates match again.

<!-- RESULTS:START -->
Results will appear here after checkpoint verification.
<!-- RESULTS:END -->

## Reproduction

From the repository root, run `bash 'Option C Ablation/followup.sh' --case C8`. See the [follow-up study](../followup.md) and [original ablation](../README.md).
