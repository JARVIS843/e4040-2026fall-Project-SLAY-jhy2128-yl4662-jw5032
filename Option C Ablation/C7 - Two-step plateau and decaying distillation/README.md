# C7 · Two-step plateau and decaying distillation

Can a teacher stabilize the two changes in survival probability as its influence fades?

## Design

All four runs retain the first 300 epochs of the [Seed 7 baseline](<../C0 - Linear baseline/README.md>). The deepest block’s survival probability changes from 0.6004 at epoch 300 to **0.50 for epochs 301–400** and **0.40 for epochs 401–500**. Survival declines linearly across the 54 blocks. The expected number of active blocks per training minibatch falls from 43.01 to 40.25 and then 37.50. Evaluation uses all blocks with checkpoint-specific residual scaling.

The learning rate is 0.01 at epoch 301 and falls to 0.001 at epoch 376. The frozen teacher is the first validation-accuracy peak through epoch 300, at epoch 283. Compare C7 with C6.5 to measure the effect of adding this teacher and its decaying weight.

Teacher and student receive the same augmented images. With temperature 2, the student minimizes (1 − w) × hard-label cross-entropy + w × 2² × KL(teacher ‖ student) on softened probabilities. The weight w is 0.15 through epoch 350 and decreases linearly to zero at 500. Only the student is needed at inference.

<!-- RESULTS:START -->
Results will appear here after checkpoint verification.
<!-- RESULTS:END -->

## Reproduction

From the repository root, run `bash 'Option C Ablation/followup.sh' --case C7`. See the [follow-up study](../followup.md) and [original ablation](../README.md).
