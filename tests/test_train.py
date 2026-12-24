import contextlib
import csv
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import numpy as np
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from neco.data import DATASETS, DatasetSpec
from neco.layers import NeCOConv2d
from neco.models import MODELS, ModelSpec
from neco.recipes import RECIPES
from neco.train import build_model, main, parse_args, run_epoch


class RandomizedImages(Dataset):
    def __len__(self):
        return 6

    def __getitem__(self, index):
        noise = random.random() + float(np.random.random()) + float(torch.rand(()))
        return torch.full((3, 8, 8), index + noise), index % 2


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

    def test_epoch_metrics_match_the_confusion_matrix(self):
        classes = 7
        logits = torch.randn(13, classes, generator=torch.Generator().manual_seed(4))
        labels = torch.tensor([0, 1, 1, 2, 1, 3, 4, 4, 6, 6, 3, 3, 0])
        batch = DataLoader(TensorDataset(logits, labels), batch_size=4)
        with contextlib.redirect_stderr(io.StringIO()):
            result = run_epoch(nn.Identity(), batch, torch.device("cpu"), "Validation", classes)
        top5 = logits.topk(5).indices
        confusion = torch.bincount(
            labels * classes + top5[:, 0], minlength=classes**2,
        ).reshape(classes, classes).float()
        correct = confusion.diag()
        precision = correct / confusion.sum(dim=0).clamp_min(1)
        recall = correct / confusion.sum(dim=1).clamp_min(1)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
        self.assertAlmostEqual(result["top1"], 100 * correct.sum().item() / len(labels))
        self.assertAlmostEqual(result["top5"], 100 * top5.eq(labels[:, None]).any(1).sum().item() / len(labels))
        self.assertAlmostEqual(result["precision_macro"], 100 * precision.mean().item())
        self.assertAlmostEqual(result["recall_macro"], 100 * recall.mean().item())
        self.assertAlmostEqual(result["f1_macro"], 100 * f1.mean().item())

    def test_preflight_checks_batches_without_creating_run_files(self):
        def splits(root, *, image_size, split_seed):
            sample = RandomizedImages()
            return sample, sample, sample

        def factory(num_classes, *, cifar):
            return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, num_classes))

        spec = DatasetSpec(splits, num_classes=2, image_size=8, recipe="imagenet-adamw")
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(DATASETS, {"preflight-data": spec}), \
                patch.dict(MODELS, {"preflight-model": ModelSpec(factory)}), \
                patch("neco.train.run_epoch", wraps=run_epoch) as checked_epoch:
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(io.StringIO()):
                main([
                    "--model", "preflight-model", "--dataset", "preflight-data", "--device", "cpu",
                    "--workers", "0", "--preflight-batches", "2", "--batch-size", "2", "--resume",
                    "--output-dir", directory,
                ])
            self.assertIn("Preflight passed", stream.getvalue())
            self.assertEqual([call.kwargs["max_batches"] for call in checked_epoch.call_args_list], [2, 2])
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_wandb_projects_default_to_dataset_and_allow_explicit_overrides(self):
        for dataset in DATASETS:
            with self.subTest(dataset=dataset):
                self.assertEqual(parse_args(["--dataset", dataset]).project, f"neco-vision-{dataset}")
        self.assertEqual(parse_args(["--dataset", "dtd", "--project", "custom-project"]).project, "custom-project")

    def test_training_defaults_to_mounted_drive_and_allows_explicit_output(self):
        with tempfile.TemporaryDirectory() as directory:
            drive = Path(directory) / "MyDrive"
            with patch("neco.train.COLAB_DRIVE", drive), patch.dict("os.environ", {"COLAB_RELEASE_TAG": "test"}):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        parse_args([])
                self.assertEqual(parse_args(["--output-dir", directory]).output_dir, Path(directory))
                drive.mkdir()
                self.assertEqual(parse_args([]).output_dir, drive / "NeCO" / "runs")

    def test_new_dataset_and_model_can_use_the_shared_runner(self):
        def splits(root, *, image_size, split_seed):
            data = TensorDataset(torch.zeros(2, 3, image_size, image_size), torch.tensor([0, 1]))
            return data, data, data

        def factory(num_classes, *, cifar):
            return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, num_classes))

        class Summary:
            def __init__(self):
                self.values = {}

            def update(self, values):
                self.values.update(values)

        run = Mock(summary=Summary())
        wandb = SimpleNamespace(init=Mock(return_value=run))
        fake_data = DatasetSpec(splits, num_classes=2, image_size=8, recipe="flowers-adamw")
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"wandb": wandb}), \
                patch.dict(DATASETS, {"sample-data": fake_data}), patch.dict(MODELS, {"sample-model": ModelSpec(factory)}):
            cli = ["--dataset", "sample-data", "--model", "sample-model", "--epochs", "1",
                   "--device", "cpu", "--workers", "0", "--output-dir", directory, "--wandb-mode", "offline"]
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(io.StringIO()):
                main(cli)
                main(cli)
            self.assertIn("Skip completed variant: sample-model", stream.getvalue())
            output = next(Path(directory).iterdir())
            result = json.loads((output / "sample-model" / "result.json").read_text())
            self.assertEqual(result["config"]["model"], "sample-model")
            self.assertEqual(result["config"]["recipe"], "flowers-adamw")
            self.assertEqual(result["config"]["project"], "neco-vision-sample-data")
            self.assertEqual(wandb.init.call_args.kwargs["project"], "neco-vision-sample-data")
            self.assertEqual(result["test_epoch"], 1)
            self.assertEqual(run.summary.values["test_top1"], result["test"]["top1"])
            self.assertEqual(run.summary.values["best_val_epoch"], 1)
            checkpoint = output / "sample-model" / "best.pth"
            self.assertTrue(checkpoint.is_file())

            result_path = output / "sample-model" / "result.json"
            legacy_result = json.loads(result_path.read_text())
            legacy_result["config"]["project"] = "neco-vision"
            result_path.write_text(json.dumps(legacy_result))
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(io.StringIO()):
                main(cli)
            wandb.init.assert_called_once()
            self.assertEqual(stream.getvalue().count("Skip completed variant: sample-model"), 2)
            result_path.unlink()
            (output / "summary.csv").unlink()
            with patch("neco.train.run_epoch", wraps=run_epoch) as checked_epoch:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    main(["--evaluate-checkpoint", str(checkpoint), "--device", "cpu"])
            checked_epoch.assert_called_once()
            self.assertEqual(checked_epoch.call_args.args[3], "Final test")
            self.assertEqual(json.loads(result_path.read_text()), result)
            wandb.init.assert_called_once()
            with (output / "summary.csv").open() as summary:
                self.assertEqual([row["variant"] for row in csv.DictReader(summary)], ["sample-model"])

    def test_resume_restores_training_state_and_wandb_history(self):
        def splits(root, *, image_size, split_seed):
            evaluation = TensorDataset(torch.ones(2, 3, 8, 8), torch.tensor([0, 1]))
            return RandomizedImages(), evaluation, evaluation

        def factory(num_classes, *, cifar):
            return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(3, num_classes))

        class FakeRun:
            def __init__(self, step=0, interrupt=False):
                self.step = step
                self.interrupt = interrupt
                self.logged_steps = []
                self.summary = {}

            def log(self, record, *, step, commit):
                if self.interrupt and step == 2:
                    raise RuntimeError("simulated interruption")
                self.logged_steps.append(step)
                self.step = step + 1

            def finish(self):
                pass

        for recipe in ("imagenet-adamw", "flowers-adamw"):
            with self.subTest(recipe=recipe), tempfile.TemporaryDirectory() as directory:
                continuous_run, interrupted_run, resumed_run = FakeRun(), FakeRun(interrupt=True), FakeRun(step=2)
                wandb = SimpleNamespace(init=Mock(side_effect=[continuous_run, interrupted_run, resumed_run]))
                spec = DatasetSpec(splits, num_classes=2, image_size=8, recipe=recipe)
                cli = ["--dataset", "sample-data", "--model", "sample-model", "--epochs", "3", "--eval-every", "1",
                       "--device", "cpu", "--workers", "0", "--batch-size", "2", "--resume", "--wandb-mode", "online"]
                with patch.dict(sys.modules, {"wandb": wandb}), patch.dict(DATASETS, {"sample-data": spec}), \
                        patch.dict(MODELS, {"sample-model": ModelSpec(factory)}), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    continuous = Path(directory) / "continuous"
                    restarted = Path(directory) / "restarted"
                    main(cli + ["--output-dir", str(continuous)])
                    with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                        main(cli + ["--output-dir", str(restarted)])

                    folders = [next(path.iterdir()) / "sample-model" for path in (continuous, restarted)]
                    saved = torch.load(folders[1] / "latest.pth", weights_only=True)
                    self.assertEqual(saved["epoch"], 2)
                    self.assertTrue(saved["optimizer_state"]["state"])
                    # The training state is authoritative even if interruption damages the history file.
                    (folders[1] / "history.jsonl").write_text("interrupted")
                    with patch("neco.train.run_epoch", wraps=run_epoch) as resumed_epoch:
                        main(cli + ["--output-dir", str(restarted)])
                    self.assertEqual([call.args[3] for call in resumed_epoch.call_args_list],
                                     ["Train 3/3", "Val 3/3", "Final test"])
                    self.assertEqual(wandb.init.call_args_list[1].kwargs["id"], wandb.init.call_args_list[2].kwargs["id"])
                    self.assertEqual(resumed_run.logged_steps, [2, 3, 4])

                    full, resumed = (torch.load(folder / "latest.pth", weights_only=True) for folder in folders)
                    for key in full["model_state"]:
                        torch.testing.assert_close(full["model_state"][key], resumed["model_state"][key], rtol=0, atol=0)
                    for path in folders:
                        records = [json.loads(line) for line in (path / "history.jsonl").read_text().splitlines()]
                        self.assertEqual([row["epoch"] for row in records], [1, 2, 3])
                    results = [json.loads((folder / "result.json").read_text()) for folder in folders]
                    self.assertEqual(results[0]["test"], results[1]["test"])
                    self.assertEqual(results[0]["test_epoch"], results[1]["test_epoch"])


if __name__ == "__main__":
    unittest.main()
