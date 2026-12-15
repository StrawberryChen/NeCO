import unittest

import torch
from torch import nn
from torchvision.models import resnet18

from neco import NeCOConv2d, replace_conv2d
from neco.models import OriginalNeCONet18, mobilenet_v1, neco_resnet18


class ReplacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_preserves_geometry_dtype_and_mode(self):
        layer = nn.Conv2d(4, 6, (3, 5), stride=(2, 1), padding=(2, 2), dilation=(2, 1),
                          padding_mode="reflect", bias=True).double()
        layer.weight.requires_grad_(False)
        model = nn.Sequential(layer).eval()
        sample = torch.randn(2, 4, 19, 21, dtype=torch.float64)
        expected = model(sample).shape
        self.assertEqual(replace_conv2d(model, ["0"]), ("0",))
        replacement = model[0]
        self.assertIsInstance(replacement, NeCOConv2d)
        self.assertEqual(replacement(sample).shape, expected)
        self.assertEqual(replacement.synapse_proj.weight.dtype, torch.float64)
        self.assertFalse(replacement.training)
        self.assertFalse(replacement.synapse_proj.weight.requires_grad)
        self.assertTrue(replacement.neuron_synapse_weight.bias.requires_grad)
        self.assertEqual(replacement.dendrite_spatial.padding_mode, "reflect")

    def test_invalid_targets_leave_backbone_intact(self):
        model = nn.Sequential(nn.Conv2d(4, 4, 3), nn.Conv2d(4, 4, 3, groups=4))
        original = tuple(model)
        with self.assertRaises(ValueError):
            replace_conv2d(model, ["0", "1"])
        self.assertEqual(tuple(model), original)
        replace_conv2d(model, ["0"])
        with self.assertRaises(ValueError):
            replace_conv2d(model, ["0.synapse_proj"])

    def test_shared_layer_is_rejected(self):
        shared = nn.Conv2d(4, 4, 3)
        model = nn.Sequential(shared, shared)
        with self.assertRaisesRegex(ValueError, "shared"):
            replace_conv2d(model, ["0"])
        self.assertIs(model[0], model[1])

    def test_resnet_block_is_retained(self):
        model = resnet18(weights=None)
        block = model.layer2[0]
        untouched = [block.bn1, block.bn2, block.relu, block.downsample, model.conv1, model.fc]
        replace_conv2d(model, ["layer2.0.conv1", "layer2.0.conv2"])
        self.assertIs(model.layer2[0], block)
        self.assertEqual(untouched, [block.bn1, block.bn2, block.relu, block.downsample, model.conv1, model.fc])
        self.assertTrue(all(isinstance(layer, NeCOConv2d) for layer in (block.conv1, block.conv2)))

    def test_model_factories(self):
        with torch.inference_mode():
            sample = torch.randn(1, 3, 32, 32)
            matched = neco_resnet18(10, cifar=True).eval()
            self.assertEqual(sum(isinstance(layer, NeCOConv2d) for layer in matched.modules()), 16)
            self.assertEqual(matched(sample).shape, (1, 10))
            legacy = OriginalNeCONet18(10, cifar=True).eval()
            self.assertEqual(sum(p.numel() for p in legacy.parameters()), 4_944_074)
            self.assertEqual(legacy(sample).shape, (1, 10))
            for operator, params in (("conv", 3_217_232), ("bsconv-u", 3_216_240), ("neco", 3_050_080)):
                mobile = mobilenet_v1(10, cifar=True, operator=operator).eval()
                self.assertEqual(sum(p.numel() for p in mobile.parameters()), params)
                self.assertEqual(mobile(sample).shape, (1, 10))


if __name__ == "__main__":
    unittest.main()
