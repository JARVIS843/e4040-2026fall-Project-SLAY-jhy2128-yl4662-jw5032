"""Experiment matrix for the final arXiv revision (1603.09382v3)."""

EXPERIMENTS = {}
GROUPS = {name: [] for name in ("main", "noaug", "deep", "imagenet", "sensitivity", "extensions")}


def add(group, dataset, depth, schedule, survival_end, *, augmentation=True,
        expected_error=None, expected_seconds=None, expected_error_90=None):
    name = f"{dataset}-d{depth}"
    if dataset.startswith("cifar") and not augmentation:
        name += "-noaug"
    name += f"-{schedule}"
    if schedule != "constant":
        name += f"-p{round(survival_end * 100):03d}"

    epochs, drops, warmup = 500, (250, 375), 0
    if depth == 1202:
        epochs, drops, warmup = 300, (150, 225), 10
    if dataset == "svhn":
        epochs, drops = 50, (30, 35)
    if dataset == "imagenet":
        epochs, drops = 120, (30, 60, 90)

    GROUPS[group].append(name)
    if name not in EXPERIMENTS:
        EXPERIMENTS[name] = dict(
            dataset=dataset, depth=depth, schedule=schedule, survival_end=survival_end,
            augmentation=augmentation, epochs=epochs, batch_size=128, base_lr=0.1,
            drops=drops, warmup=warmup, momentum=0.9, weight_decay=1e-4,
            validation_interval=200 if dataset == "svhn" else 0,
            expected_error=expected_error, expected_seconds=expected_seconds,
            expected_error_90=expected_error_90,
        )


for dataset, depth, aug, errors, times in (
    ("cifar10", 110, True, (6.41, 5.25), (74520, 54420)),
    ("cifar100", 110, True, (27.76, 24.98), (75060, 55200)),
    ("svhn", 152, False, (1.80, 1.75), (121380, 91980)),
):
    for schedule, p, error, seconds in zip(("constant", "linear"), (1.0, 0.5), errors, times):
        add("main", dataset, depth, schedule, p, augmentation=aug,
            expected_error=error, expected_seconds=seconds)

for dataset, errors in (("cifar10", (13.63, 11.66)), ("cifar100", (44.74, 37.80))):
    for schedule, p, error in zip(("constant", "linear"), (1.0, 0.5), errors):
        add("noaug", dataset, 110, schedule, p, augmentation=False, expected_error=error)

for schedule, p, error in (("constant", 1.0, 6.67), ("linear", 0.5, 4.91)):
    add("deep", "cifar10", 1202, schedule, p, expected_error=error)

for schedule, p, error90, error120 in (
    ("constant", 1.0, 23.06, 21.78),
    ("linear", 0.5, 23.38, 21.98),
):
    add("imagenet", "imagenet", 152, schedule, p,
        expected_error=error120, expected_error_90=error90)

# Figure 8 heatmap, rows p=1.0 down to 0.5 and columns depths 20 to 110.
for index, errors in enumerate((
    (8.31, 6.67, 6.27, 6.53, 6.25, 6.41),
    (7.60, 6.16, 5.84, 5.88, 5.72, 5.89),
    (7.72, 6.29, 5.66, 5.59, 5.56, 5.64),
    (8.23, 6.42, 5.98, 5.72, 5.43, 5.39),
    (8.63, 6.66, 6.10, 5.94, 5.69, 5.42),
    (9.39, 7.12, 6.40, 5.79, 5.61, 5.25),
)):
    for depth, error in zip((20, 38, 56, 74, 92, 110), errors):
        add("sensitivity", "cifar10", depth, "constant" if index == 0 else "linear",
            (10 - index) / 10, expected_error=error)

# The remaining points are plotted without exact numerical labels in the paper.
for schedule, count in (("linear", 4), ("uniform", 9)):
    for tenth in range(1, count + 1):
        add("sensitivity", "cifar10", 110, schedule, tenth / 10)

# Experiment B uses a fixed final-block survival probability of 0.45.
add("extensions", "cifar10", 110, "linear", 0.45)


EXPERIMENT_C = "cifar10-d110-linear-p090-to-p030"
EXPERIMENTS[EXPERIMENT_C] = dict(
    EXPERIMENTS["cifar10-d110-linear-p045"],
    survival_end=0.30,
    survival_time_schedule=dict(kind="linear", start=0.90, end=0.30, epochs=500),
    evaluation_scaling="checkpoint_epoch",
)
GROUPS["extensions"].append(EXPERIMENT_C)


def survival_at_epoch(config, epoch):
    """Final-block survival for a 1-indexed training/checkpoint epoch.

    Smoke runs retain the full configured schedule; a two-epoch smoke test
    exercises epochs 1 and 2 of the 500-epoch schedule, not its two endpoints.
    """
    temporal = config.get("survival_time_schedule")
    if temporal is None:
        return config["survival_end"]
    if temporal["kind"] != "linear" or temporal["epochs"] < 2:
        raise ValueError("Expected a linear survival schedule of at least two epochs.")
    if not 1 <= epoch <= temporal["epochs"]:
        raise ValueError("Epoch is outside the configured survival schedule.")
    start, end = temporal["start"], temporal["end"]
    if not 0 <= start <= 1 or not 0 <= end <= 1:
        raise ValueError("Survival endpoints must be between zero and one.")
    if epoch == temporal["epochs"]:
        return end
    return start + (end - start) * (epoch - 1) / (temporal["epochs"] - 1)


def learning_rate(config, epoch, protocol):
    """Return the learning rate for a 1-indexed epoch."""
    if epoch <= config["warmup"]:
        return 0.01
    code_boundary = protocol == "torch7" and config["dataset"] != "imagenet"
    reductions = sum(epoch >= drop + (0 if code_boundary else 1) for drop in config["drops"])
    return config["base_lr"] * 0.1 ** reductions
