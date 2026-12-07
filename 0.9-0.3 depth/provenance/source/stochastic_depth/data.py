"""Dataset splits and preprocessing used by the reproduction."""

import argparse
import math
import os
import re
import shutil
import tarfile
from collections.abc import Callable, Collection
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL.Image import Image
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.datasets.imagenet import ARCHIVE_META, load_meta_file, parse_devkit_archive
from torchvision.datasets.utils import check_integrity, download_url
from torchvision.transforms import functional as TF


_IMAGENET_IMAGES = {"train": 1_281_167, "val": 50_000}
_IMAGENET_CLASSES = 1_000
_IMAGENET_WNID = re.compile(r"n[0-9]{8}")
_IMAGENET_IMAGE_NAME = re.compile(r"[A-Za-z0-9_]+\.JPEG")
_TAR_BUFFER_SIZE = 1024 * 1024


class _SmallImageDataset(Dataset):
    def __init__(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        mean: Tensor,
        std: float,
        transform=None,
    ):
        self.data = data
        self.labels = labels
        self.indices = indices
        self.mean = mean
        self.std = std
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        image_index = self.indices[index]
        image = torch.from_numpy(self.data[image_index].transpose(2, 0, 1))
        image = image.to(dtype=torch.float32, memory_format=torch.contiguous_format)
        image.sub_(self.mean).div_(self.std)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[image_index])


def _normalization(
    parts: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[Tensor, float]:
    """Compute a training-set pixel mean and sample std over all scalar pixels."""
    pixel_sum = np.zeros((32, 32, 3), dtype=np.float64)
    sum_squares = 0.0
    image_count = 0
    for data, indices in parts:
        for start in range(0, len(indices), 1024):
            images = data[indices[start : start + 1024]]
            pixel_sum += images.sum(axis=0, dtype=np.float64)
            sum_squares += np.square(images, dtype=np.float64).sum()
        image_count += len(indices)

    scalar_count = image_count * pixel_sum.size
    centered_squares = sum_squares - pixel_sum.sum() ** 2 / scalar_count
    std = float(np.sqrt(centered_squares / (scalar_count - 1)))
    mean = torch.from_numpy((pixel_sum / image_count).transpose(2, 0, 1)).float()
    return mean, std


def _cifar(
    root: Path, name: str, download: bool, generator: torch.Generator, augmentation: bool
):
    dataset_type = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
    train = dataset_type(root, train=True, download=download)
    test = dataset_type(root, train=False, download=download)
    permutation = torch.randperm(len(train), generator=generator).numpy()
    train_indices = permutation[:45000]
    val_indices = permutation[45000:]
    mean, std = _normalization([(train.data, train_indices)])

    train_transform = None
    if augmentation:
        # Apply zero padding after normalization, as in the Torch7 loader.
        train_transform = transforms.Compose(
            [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        )
    labels = np.asarray(train.targets)
    return (
        _SmallImageDataset(train.data, labels, train_indices, mean, std, train_transform),
        _SmallImageDataset(train.data, labels, val_indices, mean, std),
        _SmallImageDataset(
            test.data, np.asarray(test.targets), np.arange(len(test)), mean, std
        ),
    )


def _svhn_split(
    labels: np.ndarray, validation_per_class: int, generator: torch.Generator
) -> tuple[np.ndarray, np.ndarray]:
    permutation = torch.randperm(len(labels), generator=generator).numpy()
    val_indices = np.concatenate(
        [permutation[labels[permutation] == label][:validation_per_class] for label in range(10)]
    )
    train_mask = np.ones(len(labels), dtype=bool)
    train_mask[val_indices] = False
    return permutation[train_mask[permutation]], val_indices


def _svhn(root: Path, download: bool, generator: torch.Generator):
    splits = ("train", "extra", "test")
    if download:
        for split in splits:
            url, filename, md5 = datasets.SVHN.split_list[split]
            download_url(url.replace("http://", "https://", 1), root, filename, md5)
    train, extra, test = (datasets.SVHN(root, split=split) for split in splits)
    train_data, extra_data, test_data = (
        split.data.transpose(0, 2, 3, 1) for split in (train, extra, test)
    )
    train_indices, train_val_indices = _svhn_split(train.labels, 400, generator)
    extra_indices, extra_val_indices = _svhn_split(extra.labels, 200, generator)
    mean, std = _normalization([(train_data, train_indices), (extra_data, extra_indices)])
    return (
        ConcatDataset(
            [
                _SmallImageDataset(train_data, train.labels, train_indices, mean, std),
                _SmallImageDataset(extra_data, extra.labels, extra_indices, mean, std),
            ]
        ),
        ConcatDataset(
            [
                _SmallImageDataset(train_data, train.labels, train_val_indices, mean, std),
                _SmallImageDataset(extra_data, extra.labels, extra_val_indices, mean, std),
            ]
        ),
        _SmallImageDataset(test_data, test.labels, np.arange(len(test)), mean, std),
    )


class _ImageNetColor:
    """Reproduce fb.resnet.torch color jitter and AlexNet-style PCA lighting."""

    def __init__(self):
        self.rgb_weights = torch.tensor([0.299, 0.587, 0.114])[:, None, None]
        eigenvalues = torch.tensor([0.2175, 0.0188, 0.0045])
        eigenvectors = torch.tensor(
            [
                [-0.5675, 0.7192, 0.4009],
                [-0.5808, -0.0045, -0.8140],
                [-0.5836, -0.6948, 0.4203],
            ]
        )
        self.lighting_basis = eigenvectors * eigenvalues

    def __call__(self, image: Tensor) -> Tensor:
        factors = torch.empty(3).uniform_(0.6, 1.4).tolist()
        for operation in torch.randperm(3).tolist():
            factor = factors[operation]
            if operation == 0:
                image = image * factor
            else:
                gray = (image * self.rgb_weights).sum(dim=0, keepdim=True)
                if operation == 1:
                    gray = gray.mean()
                image = image * factor + gray * (1.0 - factor)
        lighting = self.lighting_basis @ (torch.randn(3) * 0.1)
        return image + lighting[:, None, None]


class _ImageNetCrop:
    """Use fb.resnet.torch crop proposals and fall back to a centered crop."""

    def __init__(self, training: bool):
        self.training = training
        self.bicubic = transforms.InterpolationMode.BICUBIC

    def __call__(self, image: Image) -> Image:
        size = 224
        width, height = image.size
        if self.training:
            area = width * height
            for _ in range(10):
                target_area = torch.empty(()).uniform_(0.08, 1.0).item() * area
                ratio = torch.empty(()).uniform_(0.75, 4.0 / 3.0).item()
                crop_width = math.floor(math.sqrt(target_area * ratio) + 0.5)
                crop_height = math.floor(math.sqrt(target_area / ratio) + 0.5)
                if torch.rand(()).item() < 0.5:
                    crop_width, crop_height = crop_height, crop_width
                if 0 < crop_width <= width and 0 < crop_height <= height:
                    top = torch.randint(height - crop_height + 1, ()).item()
                    left = torch.randint(width - crop_width + 1, ()).item()
                    return TF.resized_crop(
                        image, top, left, crop_height, crop_width,
                        [size, size], self.bicubic,
                    )

        image = TF.resize(image, size if self.training else 256, self.bicubic)
        width, height = image.size
        top = (height - size + 1) // 2
        left = (width - size + 1) // 2
        return TF.crop(image, top, left, size, size)


def _imagenet(root: Path, augmentation: bool, subset: bool = False):
    normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    val_transform = transforms.Compose(
        [_ImageNetCrop(training=False), transforms.ToTensor(), normalize]
    )
    train_transform = val_transform
    if augmentation:
        train_transform = transforms.Compose(
            [
                _ImageNetCrop(training=True),
                transforms.ToTensor(),
                _ImageNetColor(),
                normalize,
                transforms.RandomHorizontalFlip(),
            ]
        )

    train_dir, val_dir = root / "train", root / "val"
    if not (train_dir.is_dir() and val_dir.is_dir()):
        raise FileNotFoundError(
            f'ImageNet needs prepared train/ and val/ directories under {root}. '
            f'For official archives, run python -m stochastic_depth.data '
            f'prepare-imagenet --data-dir "{root}".'
        )
    train = datasets.ImageFolder(train_dir, transform=train_transform)
    val = datasets.ImageFolder(val_dir, transform=val_transform)
    if train.class_to_idx != val.class_to_idx:
        raise ValueError("ImageNet train and val need the same class directory names.")
    if not subset:
        for split, dataset in (("train", train), ("val", val)):
            _validate_imagenet_split(dataset.classes, len(dataset), split)
    return train, val, None


def _validate_imagenet_split(classes: Collection[str], image_count: int, split: str) -> None:
    if len(classes) != _IMAGENET_CLASSES or not all(
        _IMAGENET_WNID.fullmatch(name) for name in classes
    ):
        raise ValueError(f"ImageNet {split}/ must contain {_IMAGENET_CLASSES} synset folders.")
    expected_count = _IMAGENET_IMAGES[split]
    if image_count != expected_count:
        raise ValueError(
            f"ImageNet {split}/ contains {image_count:,} images; expected {expected_count:,}."
        )


def _check_imagenet_folder(path: Path, split: str) -> set[str]:
    classes = set()
    image_count = 0
    with os.scandir(path) as entries:
        for entry in entries:
            if not entry.is_dir():
                continue
            classes.add(entry.name)
            with os.scandir(entry.path) as images:
                class_count = sum(
                    1 for image in images if image.is_file()
                    and image.name.lower().endswith((".jpeg", ".jpg"))
                )
            if class_count == 0:
                raise ValueError(f"ImageNet class directory contains no images: {entry.path}")
            image_count += class_count
    _validate_imagenet_split(classes, image_count, split)
    return classes


def _extract_imagenet_images(
    archive: tarfile.TarFile, target: Path, resolve_name: Callable[[str], Path]
) -> int:
    count = 0
    for member in archive:
        if not member.isfile() or not _IMAGENET_IMAGE_NAME.fullmatch(member.name):
            raise ValueError(f"Unexpected ImageNet archive member: {member.name!r}")
        path = target / resolve_name(member.name)
        with archive.extractfile(member) as source, path.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        count += 1
    return count


def _extract_imagenet_train(archive_path: Path, target: Path) -> tuple[set[str], int]:
    classes = set()
    image_count = 0
    with tarfile.open(archive_path, "r|", bufsize=_TAR_BUFFER_SIZE) as archive:
        for member in archive:
            synset = member.name.removesuffix(".tar")
            if (
                not member.isfile() or not member.name.endswith(".tar")
                or not _IMAGENET_WNID.fullmatch(synset)
            ):
                raise ValueError(f"Unexpected ImageNet train archive member: {member.name!r}")
            class_dir = target / synset
            class_dir.mkdir()
            classes.add(synset)
            with archive.extractfile(member) as source:
                with tarfile.open(fileobj=source, mode="r|", bufsize=_TAR_BUFFER_SIZE) as images:
                    count = _extract_imagenet_images(images, class_dir, Path)
            if not count:
                raise ValueError(f"ImageNet train archive contains an empty class: {synset}")
            image_count += count
    return classes, image_count


def _extract_imagenet_val(
    archive_path: Path, devkit: Path, stage: Path, target: Path
) -> tuple[set[str], int]:
    # Torchvision verifies and parses the official devkit into this staging directory.
    shutil.copyfile(devkit, stage / devkit.name)
    parse_devkit_archive(str(stage))
    _, labels = load_meta_file(stage)
    classes = set(labels)
    if not all(_IMAGENET_WNID.fullmatch(name) for name in classes):
        raise ValueError("ImageNet devkit contains unexpected synset names.")
    for synset in classes:
        (target / synset).mkdir()
    destinations = {
        f"ILSVRC2012_val_{index:08d}.JPEG": Path(synset) / f"ILSVRC2012_val_{index:08d}.JPEG"
        for index, synset in enumerate(labels, start=1)
    }
    with tarfile.open(archive_path, "r|", bufsize=_TAR_BUFFER_SIZE) as archive:
        image_count = _extract_imagenet_images(archive, target, destinations.__getitem__)
    return classes, image_count


def prepare_imagenet(data_dir: str | Path, split: str | None = None) -> None:
    """Verify official archives and promote only fully extracted ImageNet splits."""
    root = Path(data_dir).expanduser().resolve()
    requested = ("train", "val") if split is None else (split,)
    if any(name not in _IMAGENET_IMAGES for name in requested):
        raise ValueError(f"Unknown ImageNet split: {split!r}.")
    archive_paths = {}
    known_classes = None
    for split in ("train", "val"):
        target = root / split
        if target.exists():
            try:
                classes = _check_imagenet_folder(target, split)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Move the incomplete ImageNet directory {target}. {exc}") from exc
            if known_classes is not None and known_classes != classes:
                raise ValueError("ImageNet train and val need the same class directory names.")
            known_classes = classes
            print(f"Verified {target}", flush=True)
            continue
        if split not in requested:
            continue
        filename, md5 = ARCHIVE_META[split]
        archive_path = root / filename
        print(f"Verifying {archive_path}", flush=True)
        if not check_integrity(archive_path, md5):
            raise ValueError(f"ImageNet archive is missing or has an invalid MD5: {archive_path}")
        archive_paths[split] = archive_path

    devkit = root / ARCHIVE_META["devkit"][0]
    if "val" in archive_paths and not devkit.is_file():
        raise FileNotFoundError(f"Missing ImageNet devkit: {devkit}")

    # Verify the devkit mapping by preparing the smaller split first.
    for split in ("val", "train"):
        if split not in archive_paths:
            continue
        archive_path = archive_paths[split]
        with TemporaryDirectory(prefix=f".imagenet-{split}-", dir=root) as directory:
            stage = Path(directory)
            extracted = stage / split
            extracted.mkdir()
            print(f"Extracting {archive_path.name}", flush=True)
            if split == "train":
                classes, image_count = _extract_imagenet_train(archive_path, extracted)
            else:
                classes, image_count = _extract_imagenet_val(archive_path, devkit, stage, extracted)
            _validate_imagenet_split(classes, image_count, split)
            if known_classes is not None and known_classes != classes:
                raise ValueError("ImageNet train and val need the same class directory names.")
            known_classes = classes
            target = root / split
            extracted.rename(target)
            print(f"Prepared {target} ({image_count:,} images)", flush=True)


def build_loaders(
    dataset: str,
    data_dir: str | Path,
    batch_size: int,
    workers: int = 0,
    seed: int = 0,
    download: bool = False,
    pin_memory: bool = False,
    eval_batch_size: int | None = None,
    augmentation: bool | None = None,
    split_seed: int = 1,
    imagenet_subset: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader | None]:
    """Build train, validation and test loaders from a dataset-specific directory."""
    root = Path(data_dir).expanduser()
    split_generator = torch.Generator().manual_seed(split_seed)
    augment = dataset != "svhn" if augmentation is None else augmentation
    if dataset in {"cifar10", "cifar100"}:
        train, val, test = _cifar(root, dataset, download, split_generator, augment)
    elif dataset == "svhn":
        if augment:
            raise ValueError("The SVHN experiment has no data augmentation.")
        train, val, test = _svhn(root, download, split_generator)
    elif dataset == "imagenet":
        if download:
            raise ValueError("Supply local ImageNet files in the dataset directory.")
        train, val, test = _imagenet(root, augment, imagenet_subset)
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}.")

    if eval_batch_size is None:
        eval_batch_size = batch_size
    common = {"num_workers": workers, "pin_memory": pin_memory}
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), **common,
    )
    val_loader = DataLoader(
        val, batch_size=eval_batch_size,
        generator=torch.Generator().manual_seed(seed + 1), **common,
    )
    test_loader = None
    if test is not None:
        test_loader = DataLoader(
            test, batch_size=eval_batch_size,
            generator=torch.Generator().manual_seed(seed + 2), **common,
        )
    return train_loader, val_loader, test_loader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-imagenet", help="verify and extract official ILSVRC2012 archives")
    prepare.add_argument("--data-dir", type=Path, default=Path("data/imagenet"))
    prepare.add_argument("--split", choices=("train", "val"), help="prepare a single split")
    args = parser.parse_args()
    try:
        prepare_imagenet(args.data_dir, args.split)
    except (OSError, ValueError, RuntimeError, tarfile.TarError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
