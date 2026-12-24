import json
import os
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

    def test_imagenet1k_uses_aligned_official_class_folders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / "sample.jpg"
            Image.new("RGB", (256, 280)).save(sample)
            for split in ("train", "val"):
                for class_id in range(1000):
                    folder = root / split / f"n{class_id:08d}"
                    folder.mkdir(parents=True)
                    os.link(sample, folder / "sample.jpg")

            spec = DATASETS["imagenet1k"]
            with self.assertRaisesRegex(ValueError, "expected 1,281,167 train and 50,000 val"):
                spec.splits(root, image_size=224, split_seed=42)

            with patch("neco.data.IMAGENET1K_SPLIT_SIZES", (1000, 1000)):
                train, val, test = spec.splits(root, image_size=224, split_seed=42)
            self.assertEqual(tuple(map(len, (train, val, test))), (1000, 1000, 1000))
            self.assertEqual(train.class_to_idx, val.class_to_idx)
            self.assertIs(val, test)
            self.assertEqual(train[999][1], 999)
            self.assertEqual(val[999][0].shape, (3, 224, 224))

            (root / "val" / "n00000999").rename(root / "val" / "n00001000")
            with self.assertRaisesRegex(ValueError, "same 1,000 class directories"):
                spec.splits(root, image_size=224, split_seed=42)

    def test_imagenet1k_missing_data_reports_preparation_path(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "ILSVRC2012_img_train.tar"):
                DATASETS["imagenet1k"].splits(directory, image_size=224, split_seed=42)

    def test_stanford_datasets_hold_out_stratified_validation_and_keep_clean_test(self):
        from datasets import ClassLabel, Dataset, Features, Image as HFImage, Value, load_dataset

        features = Features({"image": HFImage(), "label": ClassLabel(num_classes=3), "id": Value("int32")})
        train_data = Dataset.from_dict({
            "image": [Image.new("L", (256, 280)) for _ in range(60)],
            "label": [label for label in range(3) for _ in range(20)],
            "id": list(range(60)),
        }, features=features)
        test_data = Dataset.from_dict({
            "image": [Image.new("RGB", (256, 280)) for _ in range(3)],
            "label": [0, 1, 2],
            "id": [60, 61, 62],
        }, features=features)

        for name, repository, file_paths in (
            ("stanford-cars", "tanganke/stanford_cars",
             {"train": "data/train-*.parquet", "test": "data/test-*.parquet"}),
            ("stanford-dogs", "RMASD/stanford-dogs", {"train": "train.parquet", "test": "test.parquet"}),
        ):
            with self.subTest(dataset=name), tempfile.TemporaryDirectory() as directory:
                if name == "stanford-dogs":
                    data = {
                        "train": train_data.cast_column("image", HFImage(decode=False)).cast_column("label", Value("int64")),
                        "test": test_data.cast_column("image", HFImage(decode=False)),
                    }
                else:
                    data = {"train": train_data, "test": test_data}
                local_files = {}
                for split, subset in data.items():
                    path = Path(directory) / f"{split}.parquet"
                    subset.to_parquet(path)
                    local_files[split] = str(path)

                def load_local_parquet(builder, *, data_files, cache_dir):
                    return load_dataset(builder, data_files=local_files, cache_dir=cache_dir)

                with patch("datasets.load_dataset", side_effect=load_local_parquet) as load:
                    train, val, test = DATASETS[name].splits(directory, image_size=224, split_seed=42)
                    repeat_train, repeat_val, _ = DATASETS[name].splits(directory, image_size=224, split_seed=42)
                remote_files = {split: f"hf://datasets/{repository}/{path}" for split, path in file_paths.items()}
                load.assert_called_with("parquet", data_files=remote_files,
                                        cache_dir=str(Path(directory) / "huggingface"))
                self.assertEqual(tuple(map(len, (train, val, test))), (54, 6, 3))
                self.assertEqual(list(train.data["id"]), list(repeat_train.data["id"]))
                self.assertEqual(list(val.data["id"]), list(repeat_val.data["id"]))
                self.assertFalse(set(train.data["id"]) & set(val.data["id"]))
                self.assertEqual(set(train.data["id"]) | set(val.data["id"]), set(range(60)))
                self.assertTrue(np.all(np.bincount(val.data["label"]) == 2))
                self.assertEqual(list(test.data["id"]), [60, 61, 62])
                for dataset in (train, val, test):
                    image, label = dataset[0]
                    self.assertEqual(image.shape, (3, 224, 224))
                    self.assertTrue(0 <= label < 3)

    def test_new_datasets_select_correct_heads_stems_and_training_recipes(self):
        for name, classes, size, batch, recipe in (
            ("cifar100", 100, 32, 128, "cifar-adamw"),
            ("imagenet1k", 1000, 224, 32, "imagenet-adamw"),
            ("fgvc-aircraft", 100, 224, 32, "flowers-adamw"),
            ("dtd", 47, 224, 32, "flowers-adamw"),
            ("food101", 101, 224, 32, "flowers-adamw"),
            ("stanford-cars", 196, 224, 32, "flowers-adamw"),
            ("stanford-dogs", 120, 224, 32, "flowers-adamw"),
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

