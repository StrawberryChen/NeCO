import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torchvision import datasets

from neco.data import DATASETS
from neco.train import build_model, parse_args


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cifar100_holdout_is_stratified_and_reproducible(self):
        class FakeCIFAR100:
            def __init__(self, root, *, train, transform, download=False):
                self.targets = np.repeat(np.arange(100), 500 if train else 100)
                self.transform = transform

            def __len__(self):
                return len(self.targets)

            def __getitem__(self, index):
                return self.transform(Image.new("RGB", (32, 32))), int(self.targets[index])

        spec = DATASETS["cifar100"]
        with patch.object(datasets, "CIFAR100", FakeCIFAR100):
            train, val, test = spec.splits("data", image_size=32, split_seed=42)
            repeat_train, repeat_val, _ = spec.splits("data", image_size=32, split_seed=42)
        self.assertEqual(tuple(map(len, (train, val, test))), (45000, 5000, 10000))
        self.assertEqual(train.indices, repeat_train.indices)
        self.assertEqual(val.indices, repeat_val.indices)
        self.assertFalse(set(train.indices) & set(val.indices))
        self.assertTrue(np.all(np.bincount(val.dataset.targets[val.indices]) == 50))
        image, label = val[0]
        self.assertEqual(image.shape, (3, 32, 32))
        self.assertTrue(0 <= label < 100)
        torch.testing.assert_close(image[:, 0, 0], -torch.tensor([0.5071, 0.4867, 0.4408]) /
                                   torch.tensor([0.2675, 0.2565, 0.2761]))

    def test_aircraft_and_dtd_load_the_official_split_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            aircraft = root / "fgvc-aircraft-2013b" / "data"
            images = aircraft / "images"
            images.mkdir(parents=True)
            (aircraft / "variants.txt").write_text("Aircraft A\nAircraft B\n")
            dtd = root / "dtd" / "dtd"
            (dtd / "labels").mkdir(parents=True)
            for label in ("banded", "braided"):
                (dtd / "images" / label).mkdir(parents=True)

            for split in ("train", "val", "test"):
                aircraft_lines, dtd_lines = [], []
                for index, label in enumerate(("banded", "braided")):
                    name = f"{split}_{index}"
                    Image.new("RGB", (256, 280)).save(images / f"{name}.jpg")
                    aircraft_lines.append(f"{name} Aircraft {chr(65 + index)}\n")
                    Image.new("RGB", (256, 280)).save(dtd / "images" / label / f"{name}.jpg")
                    dtd_lines.append(f"{label}/{name}.jpg\n")
                (aircraft / f"images_variant_{split}.txt").write_text("".join(aircraft_lines))
                (dtd / "labels" / f"{split}1.txt").write_text("".join(dtd_lines))

            for dataset_name in ("fgvc-aircraft", "dtd"):
                with self.subTest(dataset=dataset_name):
                    splits = DATASETS[dataset_name].splits(root, image_size=224, split_seed=42)
                    self.assertEqual(tuple(map(len, splits)), (2, 2, 2))
                    for split, dataset in zip(("train", "val", "test"), splits):
                        image, label = dataset[0]
                        self.assertEqual(image.shape, (3, 224, 224))
                        self.assertEqual(label, 0)
                        self.assertTrue(Path(dataset._image_files[0]).name.startswith(split))

    def test_food101_uses_the_seeded_training_holdout_and_official_test_set(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "food-101"
            (root / "meta").mkdir(parents=True)
            for split, size in (("train", 10), ("test", 2)):
                metadata = {}
                for label in ("apple_pie", "pizza"):
                    folder = root / "images" / label
                    folder.mkdir(parents=True, exist_ok=True)
                    metadata[label] = [f"{label}/{split}_{i}" for i in range(size)]
                    for name in metadata[label]:
                        Image.new("RGB", (256, 280)).save(root / "images" / f"{name}.jpg")
                (root / "meta" / f"{split}.json").write_text(json.dumps(metadata))

            train, val, test = DATASETS["food101"].splits(directory, image_size=224, split_seed=42)
            self.assertEqual(tuple(map(len, (train, val, test))), (18, 2, 4))
            self.assertFalse(set(train.indices) & set(val.indices))
            self.assertEqual(train.indices + val.indices,
                             torch.randperm(20, generator=torch.Generator().manual_seed(42)).tolist())
            for dataset in (train, val, test):
                self.assertEqual(dataset[0][0].shape, (3, 224, 224))
            self.assertEqual(test._split, "test")

    def test_new_datasets_select_correct_heads_stems_and_training_recipes(self):
        for name, classes, size, batch, recipe in (
            ("cifar100", 100, 32, 128, "cifar-adamw"),
            ("fgvc-aircraft", 100, 224, 32, "flowers-adamw"),
            ("dtd", 47, 224, 32, "flowers-adamw"),
            ("food101", 101, 224, 32, "flowers-adamw"),
        ):
            with self.subTest(dataset=name):
                args = parse_args(["--dataset", name, "--model", "neco-resnet18-original-init-linear-dendrites-fused"])
                self.assertEqual((args.image_size, args.batch_size, args.recipe), (size, batch, recipe))
                self.assertEqual((args.epochs, args.eval_every), (200, 5))
                model = build_model(args, args.model)
                self.assertEqual(model.fc.out_features, classes)
                self.assertEqual(model.conv1.kernel_size, (3, 3) if size == 32 else (7, 7))
                self.assertEqual(model.conv1.stride, (1, 1) if size == 32 else (2, 2))
                self.assertEqual(isinstance(model.maxpool, torch.nn.Identity), size == 32)

