import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

from neco.data import DATASETS, DatasetSpec
from neco.layers import NeCOConv2d
from neco.models import MODELS, ModelSpec
from neco.recipes import RECIPES
from neco.train import build_model, main, parse_args


class TrainEntryPointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_defaults_use_flowers102_and_the_replacement_model(self):
        args = parse_args([])
        self.assertEqual((args.model, args.dataset, args.recipe), ("neco-resnet18", "flowers102", "flowers-adamw"))
        self.assertEqual((args.epochs, args.image_size, args.batch_size, args.eval_every), (200, 224, 32, 5))
        model = build_model(args, args.model)
        self.assertEqual(model.fc.out_features, 102)
        self.assertEqual(sum(isinstance(layer, NeCOConv2d) for layer in model.modules()), 16)
        self.assertIsInstance(model.layer1[0].relu, nn.ReLU)
        self.assertEqual(model.conv1.stride, (2, 2))

    def test_recipe_override_keeps_the_dataset_and_model(self):
        args = parse_args(["--model", "neco-resnet18", "--dataset", "flowers102", "--recipe", "cifar-sgd"])
        self.assertEqual((args.image_size, args.batch_size), (224, 128))
        self.assertEqual(build_model(args, args.model).fc.out_features, 102)
        self.assertAlmostEqual(RECIPES[args.recipe].learning_rate(101, 200), 0.01)
        self.assertAlmostEqual(RECIPES["flowers-adamw"].learning_rate(1, 200), 1e-4)

    def test_existing_comparison_selection(self):
        args = parse_args(["--experiment", "resnet18-replacement", "--variant", "resnet18", "--dataset", "cifar10"])
        self.assertIsNone(args.model)
        self.assertEqual((args.variant, args.recipe, args.image_size), ("resnet18", "cifar-sgd", 32))

    def test_new_dataset_and_model_can_use_the_shared_runner(self):
        def splits(root, *, image_size, split_seed):
            data = TensorDataset(torch.zeros(2, 3, image_size, image_size), torch.tensor([0, 1]))
            return data, data, data

        def factory(num_classes, *, cifar):
            return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, num_classes))

        fake_data = DatasetSpec(splits, num_classes=2, image_size=8, recipe="flowers-adamw")
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(DATASETS, {"sample-data": fake_data}), patch.dict(MODELS, {"sample-model": ModelSpec(factory)}):
            cli = ["--dataset", "sample-data", "--model", "sample-model", "--epochs", "1",
                   "--device", "cpu", "--workers", "0", "--output-dir", directory]
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(io.StringIO()):
                main(cli)
                main(cli)
            self.assertIn("Skip completed variant: sample-model", stream.getvalue())
            output = next(Path(directory).iterdir())
            result = json.loads((output / "sample-model" / "result.json").read_text())
            self.assertEqual(result["config"]["model"], "sample-model")
            self.assertEqual(result["config"]["recipe"], "flowers-adamw")
            self.assertEqual(result["test_epoch"], 1)
            self.assertTrue((output / "sample-model" / "best.pth").is_file())
            with (output / "summary.csv").open() as summary:
                self.assertEqual([row["variant"] for row in csv.DictReader(summary)], ["sample-model"])


if __name__ == "__main__":
    unittest.main()
