"""CIFAR-10 and Flowers102 data preparation."""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode


def _cifar10(root, split_seed):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(),
    ])
    eval_transform = transforms.ToTensor()
    train_data = datasets.CIFAR10(root, train=True, transform=train_transform, download=True)
    val_data = datasets.CIFAR10(root, train=True, transform=eval_transform)
    test_data = datasets.CIFAR10(root, train=False, transform=eval_transform, download=True)

    rng = np.random.default_rng(split_seed)
    targets = np.asarray(train_data.targets)
    train_indices, val_indices = [], []
    for class_id in range(10):
        indices = rng.permutation(np.flatnonzero(targets == class_id))
        n_val = len(indices) // 10
        val_indices.extend(indices[:n_val].tolist())
        train_indices.extend(indices[n_val:].tolist())
    return Subset(train_data, train_indices), Subset(val_data, val_indices), test_data


def _flowers102(root, image_size):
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
    return tuple(
        datasets.Flowers102(root, split=split, download=True,
                           transform=train_transform if split == "train" else eval_transform)
        for split in ("train", "val", "test")
    )


def _seed_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def build_loaders(args):
    if args.dataset == "cifar10":
        splits = _cifar10(args.data_root, args.split_seed)
    else:
        splits = _flowers102(args.data_root, args.image_size)
    return tuple(
        DataLoader(
            dataset, batch_size=args.batch_size, shuffle=index == 0,
            num_workers=args.workers, persistent_workers=args.workers > 0,
            pin_memory=args.device == "cuda", generator=torch.Generator().manual_seed(args.seed + index),
            worker_init_fn=_seed_worker,
        )
        for index, dataset in enumerate(splits)
    )
