# e4040-2026fall-Project-SLAY-jhy2128-yl4662-jw5032
ECBM4040 Final Project
## Reproduction and Planned Extensions

- **Reproduce the original experiment in TensorFlow/Keras.** Reimplement the authors’ Torch 7 model, check the training pipeline with ResNet-20, and reproduce the ResNet-110 comparison on CIFAR-10. Report test error and training time with and without stochastic depth.

- **Test whether random skipping matters.** Compare the paper’s random “coin flip” with a fixed schedule that activates each residual block the same number of times. Test final-block survival probabilities of 0.5 and 0.9 to see how the amount of skipping affects validation accuracy.

- **Extend Table 1 with Mixup.** Compare four training settings on the same ResNet: baseline, stochastic depth only, Mixup only, and both together. Measure whether stochastic depth still improves test accuracy when Mixup is already enabled.

- **Evaluate a newer architecture.** Repeat the comparison on a CIFAR-10 version of ConvNeXt with DropPath enabled and disabled. Compare the change in test error and training time with the change observed for ResNet.
