import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import TensorDataset

from neco.analyze import ChannelMoments, ResponseSamples, main
from neco.data import DATASETS, DatasetSpec
from neco.models import MODELS


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_channel_moments_and_response_samples_include_all_batches(self):
        values = torch.arange(36, dtype=torch.float32).reshape(3, 2, 2, 3) - 15
        moments = ChannelMoments(2)
        samples = ResponseSamples(3, 100, np.random.default_rng(42))
        for batch in (values[:2], values[2:]):
            moments.update(batch)
            samples.update(batch)
        expected = values.permute(0, 2, 3, 1).reshape(-1, 2).numpy()
        result = moments.summary()
        np.testing.assert_allclose(result["mean"], expected.mean(axis=0))
        np.testing.assert_allclose(result["std"], expected.std(axis=0), rtol=1e-6)
        np.testing.assert_allclose(result["negative_fraction"], (expected < 0).mean(axis=0))
        np.testing.assert_allclose(samples.quantiles(), np.quantile(expected, (0.05, 0.25, 0.5, 0.75, 0.95), axis=0))

    def test_checkpoint_analysis_generates_statistics_and_four_figures(self):
        name = "neco-resnet18-original-init-linear-dendrites-fused"
        torch.manual_seed(42)
        model = MODELS[name].build(2, cifar=True).eval()
        with torch.no_grad():
            for layer in model.modules():
                if hasattr(layer, "soma_theta"):
                    layer.soma_theta.copy_(torch.linspace(-0.5, 0.5, layer.soma_theta.numel()))
        images = torch.randn(4, 3, 32, 32)
        labels = torch.tensor([0, 1, 0, 1])
        dataset = TensorDataset(images, labels)
        captured = []
        handle = model.layer1[0].conv1.dendrite_spatial.register_forward_hook(
            lambda _module, _inputs, output: captured.append(output.detach())
        )
        with torch.inference_mode():
            baseline = 100 * model(images).argmax(dim=1).eq(labels).float().mean().item()
        handle.remove()
        response = captured[0][:, 0]
        theta = model.layer1[0].conv1.soma_theta[0].item()

        def splits(root, *, image_size, split_seed):
            return dataset, dataset, dataset

        spec = DatasetSpec(splits, 2, 32, "flowers-adamw", small_image_stem=True)
        with tempfile.TemporaryDirectory() as directory, patch.dict(DATASETS, {"sample-analysis": spec}):
            root = Path(directory)
            checkpoint = root / "best.pth"
            torch.save({"model_state": model.state_dict(), "epoch": 5, "config": {
                "dataset": "sample-analysis", "variant": name, "recipe": "flowers-adamw",
                "image_size": 32, "batch_size": 2, "workers": 0, "seed": 42, "split_seed": 42,
            }}, checkpoint)
            original_bytes = checkpoint.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                main(["--checkpoint", str(checkpoint), "--device", "cpu", "--samples-per-channel", "32"])
            output = root / "analysis" / "val"
            summary = json.loads((output / "analysis_summary.json").read_text())
            self.assertEqual((summary["operators"], summary["thresholds"], summary["images"]), (16, 3840, 4))
            self.assertEqual(summary["interventions"][0]["top1"], baseline)
            self.assertEqual(len(summary["interventions"]), 7)
            with (output / "channel_statistics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3840)
            first = rows[0]
            self.assertEqual(first["layer"], "layer1.0.conv1")
            self.assertAlmostEqual(float(first["theta"]), theta)
            self.assertAlmostEqual(float(first["V_mean"]), response.mean().item(), places=6)
            self.assertAlmostEqual(float(first["V_std"]), response.std(correction=0).item(), places=6)
            self.assertAlmostEqual(float(first["g_mean"]), torch.sigmoid(response - theta).mean().item(), places=6)
            with np.load(output / "class_gate_means.npz") as arrays:
                np.testing.assert_array_equal(arrays["class_counts"], [2, 2])
                self.assertEqual(arrays["layer1.0.conv1"].shape, (2, 64))
            for figure in ("A_thresholds", "B_responses", "C_class_gates", "D_threshold_interventions"):
                for extension in ("png", "pdf"):
                    self.assertGreater((output / f"{figure}.{extension}").stat().st_size, 1000)
            self.assertEqual(checkpoint.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
