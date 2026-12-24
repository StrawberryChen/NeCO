"""Dataset registration and reproducible train, validation, and test splits."""

import random
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode


IMAGENET1K_SPLIT_SIZES = (1_281_167, 50_000)


def _cifar(root, *, image_size, split_seed, dataset_name, normalization=None):
    dataset_type = getattr(datasets, dataset_name)
    train_ops = [
        transforms.RandomCrop(image_size, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(),
    ]
    eval_ops = [transforms.ToTensor()]
    if normalization is not None:
        normalize = transforms.Normalize(*normalization)
        train_ops.append(normalize)
        eval_ops.append(normalize)
    train_transform = transforms.Compose(train_ops)
    eval_transform = transforms.Compose(eval_ops)
    train_data = dataset_type(root, train=True, transform=train_transform, download=True)
    val_data = dataset_type(root, train=True, transform=eval_transform)
    test_data = dataset_type(root, train=False, transform=eval_transform, download=True)

    rng = np.random.default_rng(split_seed)
    targets = np.asarray(train_data.targets)
    train_indices, val_indices = [], []
    for class_id in np.unique(targets):
        indices = rng.permutation(np.flatnonzero(targets == class_id))
        n_val = len(indices) // 10
        val_indices.extend(indices[:n_val].tolist())
        train_indices.extend(indices[n_val:].tolist())
    return Subset(train_data, train_indices), Subset(val_data, val_indices), test_data


def _image_transforms(image_size):
    normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.08, 1.0), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224), interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize,
    ])
    return train_transform, eval_transform


def _official_image_splits(root, *, image_size, split_seed, dataset_name, **dataset_options):
    dataset_type = getattr(datasets, dataset_name)
    train_transform, eval_transform = _image_transforms(image_size)
    return tuple(
        dataset_type(root, split=split, download=True,
                     transform=train_transform if split == "train" else eval_transform, **dataset_options)
        for split in ("train", "val", "test")
    )


def _imagenet1k(root, *, image_size, split_seed):
    root = Path(root)
    train_transform, eval_transform = _image_transforms(image_size)
    splits = []
    for split, transform in (("train", train_transform), ("val", eval_transform)):
        folder = root / split
        if folder.is_dir():
            data = datasets.ImageFolder(folder, transform=transform)
            class_to_idx = data.class_to_idx
        else:
            archive = root / f"ILSVRC2012_img_{split}.tar"
            if not archive.is_file():
                raise FileNotFoundError(
                    f"ImageNet-1K split not found: {folder}. Prepare the official ImageNet 2012 "
                    f"class folders or place {archive.name} and the devkit in {root}."
                )
            data = datasets.ImageNet(root, split=split, transform=transform)
            class_to_idx = data.wnid_to_idx
        splits.append((data, class_to_idx))

    (train_data, train_classes), (val_data, val_classes) = splits
    if len(train_classes) != 1000 or train_classes != val_classes:
        raise ValueError("ImageNet-1K train and val must contain the same 1,000 class directories.")
    sizes = (len(train_data), len(val_data))
    if sizes != IMAGENET1K_SPLIT_SIZES:
        expected_train, expected_val = IMAGENET1K_SPLIT_SIZES
        raise ValueError(
            f"Incomplete or nonstandard ImageNet-1K at {root}: found {sizes[0]:,} train and "
            f"{sizes[1]:,} val images, expected {expected_train:,} train and {expected_val:,} val."
        )
    val_counts = np.bincount(val_data.targets, minlength=len(val_classes))
    if not np.all(val_counts == IMAGENET1K_SPLIT_SIZES[1] // len(val_classes)):
        raise ValueError("ImageNet-1K val must have the official balanced class distribution (50 images per class).")
    # The official validation set is the public labeled evaluation split.
    return train_data, val_data, val_data


def _food101(root, *, image_size, split_seed):
    train_transform, eval_transform = _image_transforms(image_size)
    train_data = datasets.Food101(root, split="train", download=True, transform=train_transform)
    val_data = datasets.Food101(root, split="train", transform=eval_transform)
    test_data = datasets.Food101(root, split="test", download=True, transform=eval_transform)

    # Retain the previous Food101 protocol, holding out 10% of the official training set.
    train_count = len(train_data) - len(train_data) // 10
    indices = torch.randperm(len(train_data), generator=torch.Generator().manual_seed(split_seed)).tolist()
    return Subset(train_data, indices[:train_count]), Subset(val_data, indices[train_count:]), test_data


class _HuggingFaceImages(Dataset):
    def __init__(self, data, transform):
        self.data = data
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        return self.transform(item["image"].convert("RGB")), int(item["label"])


def _stanford(root, *, image_size, split_seed, dataset_name, data_files, num_classes):
    from datasets import ClassLabel, Image, load_dataset

    # Load only the clean parquet files; the Cars repository metadata also describes corruption splits.
    parquet_files = {split: f"hf://datasets/{dataset_name}/{path}" for split, path in data_files.items()}
    data = load_dataset("parquet", data_files=parquet_files, cache_dir=str(Path(root) / "huggingface"))
    train_data = data["train"].cast_column("image", Image())
    test_data = data["test"].cast_column("image", Image())
    if not isinstance(train_data.features["label"], ClassLabel):
        train_data = train_data.cast_column("label", ClassLabel(num_classes=num_classes))
    split = train_data.train_test_split(test_size=0.1, seed=split_seed, stratify_by_column="label")
    train_transform, eval_transform = _image_transforms(image_size)
    return (
        _HuggingFaceImages(split["train"], train_transform),
        _HuggingFaceImages(split["test"], eval_transform),
        _HuggingFaceImages(test_data, eval_transform),
    )


@dataclass(frozen=True)
class DatasetSpec:
    splits: Callable
    num_classes: int
    image_size: int
    recipe: str
    small_image_stem: bool = False
    fixed_image_size: bool = False


DATASETS = {
    "cifar10": DatasetSpec(partial(_cifar, dataset_name="CIFAR10"), num_classes=10, image_size=32, recipe="cifar-sgd",
                           small_image_stem=True, fixed_image_size=True),
    "cifar100": DatasetSpec(
        partial(_cifar, dataset_name="CIFAR100", normalization=((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))),
        num_classes=100, image_size=32, recipe="cifar-adamw", small_image_stem=True, fixed_image_size=True,
    ),
    "imagenet1k": DatasetSpec(_imagenet1k, num_classes=1000, image_size=224, recipe="imagenet-adamw"),
    "flowers102": DatasetSpec(partial(_official_image_splits, dataset_name="Flowers102"),
                              num_classes=102, image_size=224, recipe="flowers-adamw"),
    "fgvc-aircraft": DatasetSpec(partial(_official_image_splits, dataset_name="FGVCAircraft", annotation_level="variant"),
                                 num_classes=100, image_size=224, recipe="flowers-adamw"),
    "dtd": DatasetSpec(partial(_official_image_splits, dataset_name="DTD", partition=1),
                       num_classes=47, image_size=224, recipe="flowers-adamw"),
    "food101": DatasetSpec(_food101, num_classes=101, image_size=224, recipe="flowers-adamw"),
    "stanford-cars": DatasetSpec(
        partial(_stanford, dataset_name="tanganke/stanford_cars",
                data_files={"train": "data/train-*.parquet", "test": "data/test-*.parquet"}, num_classes=196),
        num_classes=196, image_size=224, recipe="flowers-adamw",
    ),
    "stanford-dogs": DatasetSpec(
        partial(_stanford, dataset_name="RMASD/stanford-dogs",
                data_files={"train": "train.parquet", "test": "test.parquet"}, num_classes=120),
        num_classes=120, image_size=224, recipe="flowers-adamw",
    ),
}


def _seed_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def build_loaders(args):
    splits = DATASETS[args.dataset].splits(
        args.data_root, image_size=args.image_size, split_seed=args.split_seed,
    )
    return tuple(
        DataLoader(
            dataset, batch_size=args.batch_size, shuffle=index == 0,
            # Recreate worker RNGs at epoch boundaries in resumable runs.
            num_workers=args.workers, persistent_workers=args.workers > 0 and not getattr(args, "resume", False),
            pin_memory=args.device == "cuda", generator=torch.Generator().manual_seed(args.seed + index),
            worker_init_fn=_seed_worker,
        )
        for index, dataset in enumerate(splits)
    )
