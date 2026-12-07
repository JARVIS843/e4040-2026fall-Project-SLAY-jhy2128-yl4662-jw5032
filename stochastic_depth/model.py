"""Residual networks with the training and inference rules of Huang et al."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def survival_probabilities(
    block_count: int, survival_end: float, schedule: str
) -> tuple[float, ...]:
    """Use block indices 1..L, with p_0 = 1 for the linear rule."""
    if block_count < 1:
        raise ValueError("A residual network must have at least one residual block.")
    if not 0 <= survival_end <= 1:
        raise ValueError("The final survival probability must be between 0 and 1.")
    if schedule == "constant":
        return (1.0,) * block_count
    if schedule == "uniform":
        return (survival_end,) * block_count
    if schedule == "linear":
        return tuple(
            1.0 - (index / block_count) * (1.0 - survival_end)
            for index in range(1, block_count)
        ) + (survival_end,)
    raise ValueError(f"Unknown survival schedule: {schedule!r}.")


class _OptionAShortcut(nn.Module):
    def __init__(self, stride: int, extra_channels: int, average: bool):
        super().__init__()
        self.stride = stride
        self.extra_channels = extra_channels
        self.average = average

    def forward(self, x: Tensor) -> Tensor:
        if self.average:
            x = F.avg_pool2d(x, self.stride)
        else:
            x = x[:, :, ::self.stride, ::self.stride]
        return F.pad(x, (0, 0, 0, 0, 0, self.extra_channels))


class ResidualBlock(nn.Module):
    def __init__(self, residual: nn.Module, shortcut: nn.Module, probability: float):
        super().__init__()
        self.residual = residual
        self.shortcut = shortcut
        self.probability = probability

    def forward(self, x: Tensor, active: bool = True) -> Tensor:
        shortcut = self.shortcut(x)
        if self.training and not active:
            return F.relu(shortcut)

        residual = self.residual(x)
        if not self.training:
            residual = self.probability * residual
        return F.relu(shortcut + residual, inplace=True)


class StochasticResNet(nn.Module):
    def __init__(
        self, dataset: str, depth: int, survival_end: float, schedule: str
    ):
        super().__init__()
        small_image = dataset in {"cifar10", "cifar100", "svhn"}
        # The authors' Torch7 code and the cited fb.resnet.torch use different
        # shortcut and initialization conventions for their respective models.
        author_small_model = small_image and depth != 1202
        if small_image:
            if depth < 8 or (depth - 2) % 6:
                raise ValueError("CIFAR and SVHN use depth 6n + 2 for n >= 1.")
            stage_counts = ((depth - 2) // 6,) * 3
            widths = (16, 32, 64)
            self.stem = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1, bias=author_small_model),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
            )
            classes = 100 if dataset == "cifar100" else 10
        elif dataset == "imagenet":
            if depth != 152:
                raise ValueError("The ImageNet experiment uses a 152-layer ResNet.")
            stage_counts = (3, 8, 36, 3)
            widths = (64, 128, 256, 512)
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
            classes = 1000
        else:
            raise ValueError(f"Unknown dataset: {dataset!r}.")

        self.survival_probabilities = survival_probabilities(
            sum(stage_counts), survival_end, schedule
        )
        self._sampling_probabilities = torch.tensor(
            self.survival_probabilities, dtype=torch.float32, device="cpu"
        )
        self._all_active = (True,) * len(self.survival_probabilities)

        blocks = []
        inputs = widths[0]
        for stage, (width, count) in enumerate(zip(widths, stage_counts)):
            for index in range(count):
                stride = 2 if stage > 0 and index == 0 else 1
                if small_image:
                    outputs = width
                    residual = nn.Sequential(
                        nn.Conv2d(
                            inputs, width, 3, stride=stride, padding=1,
                            bias=author_small_model,
                        ),
                        nn.BatchNorm2d(width),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(width, outputs, 3, padding=1, bias=author_small_model),
                        nn.BatchNorm2d(outputs),
                    )
                else:
                    outputs = width * 4
                    residual = nn.Sequential(
                        nn.Conv2d(inputs, width, 1, bias=False),
                        nn.BatchNorm2d(width),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(width, width, 3, stride=stride, padding=1, bias=False),
                        nn.BatchNorm2d(width),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(width, outputs, 1, bias=False),
                        nn.BatchNorm2d(outputs),
                    )

                if inputs == outputs:
                    shortcut = nn.Identity()
                elif small_image:
                    shortcut = _OptionAShortcut(stride, outputs - inputs, author_small_model)
                else:
                    shortcut = nn.Sequential(
                        nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
                        nn.BatchNorm2d(outputs),
                    )

                probability = self.survival_probabilities[len(blocks)]
                blocks.append(ResidualBlock(residual, shortcut, probability))
                inputs = outputs

        self.blocks = nn.ModuleList(blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(inputs, classes)
        self._initialize_weights(author_small_model)

    def _initialize_weights(self, author_small_model: bool) -> None:
        conv_mode = "fan_in" if author_small_model else "fan_out"
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode=conv_mode, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d) and author_small_model:
                nn.init.uniform_(module.weight)
        if not author_small_model:
            nn.init.zeros_(self.classifier.bias)

    def sample_mask(self) -> tuple[bool, ...]:
        """Sample one independent Bernoulli per block on CPU for the whole batch."""
        if not self.training:
            return self._all_active
        # The original training loop draws even at p=1, keeping the CPU RNG
        # consumption aligned across schedules with the same seed and depth.
        draws = torch.rand(len(self.blocks), device="cpu")
        return tuple((draws < self._sampling_probabilities).tolist())

    def set_survival(self, survival_end: float, schedule: str) -> None:
        """Update both training gates and inference scales without drawing RNG."""
        probabilities = survival_probabilities(len(self.blocks), survival_end, schedule)
        self.survival_probabilities = probabilities
        self._sampling_probabilities = torch.tensor(probabilities, dtype=torch.float32, device="cpu")
        for block, probability in zip(self.blocks, probabilities, strict=True):
            block.probability = probability

    def forward(self, x: Tensor, mask: Sequence[bool] | None = None) -> Tensor:
        if not self.training:
            mask = self._all_active
        elif mask is None:
            mask = self.sample_mask()
        elif len(mask) != len(self.blocks):
            raise ValueError("A stochastic depth mask needs one gate per residual block.")

        x = self.stem(x)
        for block, active in zip(self.blocks, mask):
            x = block(x, active)
        return self.classifier(self.pool(x).flatten(1))


def build_model(
    dataset: str, depth: int, survival_end: float = 0.5, schedule: str = "linear"
) -> StochasticResNet:
    return StochasticResNet(dataset, depth, survival_end, schedule)


def build_checkpoint_model(checkpoint: dict) -> StochasticResNet:
    """Load a metadata-bearing checkpoint with its epoch's inference scaling.

    Accepts trainer last.pt and Experiment C best.pt dictionaries. Legacy bare
    weight dictionaries need their original configuration supplied separately.
    """
    from .experiments import survival_at_epoch

    config = checkpoint["run_config"]["config"]
    model = build_model(config["dataset"], config["depth"],
                        survival_at_epoch(config, checkpoint["epoch"]), config["schedule"])
    if "survival_time_schedule" in config:
        expected = dict(epoch=checkpoint["epoch"],
                        final_survival=survival_at_epoch(config, checkpoint["epoch"]),
                        probabilities=list(model.survival_probabilities))
        if checkpoint.get("survival_state") != expected:
            raise ValueError("Checkpoint survival metadata disagrees with its epoch/configuration.")
    model.load_state_dict(checkpoint["model"])
    return model.eval()
