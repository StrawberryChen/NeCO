import math
import unittest

import torch
from torch import nn
from torchvision.models import resnet18
from torchvision.models.resnet import BasicBlock

from neco import NeCOConv2d, replace_conv2d
from neco.layers import (
    CompactNeCOConv2d, LearnableSoftsign, LocalBackgroundSpatialConv2d, LocalMembraneSpatialConv2d,
    OptimizedLocalMembraneSpatialConv2d,
    OptimizedSummedLocalMembraneSpatialConv2d, SummedLocalMembraneSpatialConv2d, TemporalIntegrationSpatialConv2d,
)
from neco.models import (
    MODELS, OriginalNeCONet18, mobilenet_v1, neco_resnet18, neco_resnet18_original_init_linear_dendrites,
)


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

    def test_disabling_block_relu_preserves_seeded_initialization(self):
        torch.manual_seed(42)
        baseline = MODELS["neco-resnet18"].build(102).eval()
        torch.manual_seed(42)
        ablation = MODELS["neco-resnet18-no-block-relu"].build(102).eval()

        baseline_state = baseline.state_dict()
        self.assertEqual(baseline_state.keys(), ablation.state_dict().keys())
        for name, value in ablation.state_dict().items():
            self.assertTrue(torch.equal(value, baseline_state[name]), name)

        blocks = [module for module in ablation.modules() if isinstance(module, BasicBlock)]
        self.assertEqual(len(blocks), 8)
        self.assertTrue(all(isinstance(block.relu, nn.Identity) for block in blocks))
        self.assertIsInstance(ablation.relu, nn.ReLU)
        self.assertTrue(all(isinstance(block.conv1.synapse_act, nn.ReLU) and
                            not block.conv1.disable_soma_gate for block in blocks))

        sample = torch.randn(1, 3, 32, 32)
        with torch.inference_mode():
            self.assertEqual(ablation(sample).shape, (1, 102))
            self.assertFalse(torch.equal(ablation(sample), baseline(sample)))

    def test_original_initialization_uses_the_same_forward_and_rng_as_the_ablation(self):
        torch.manual_seed(42)
        original = OriginalNeCONet18(102).eval()

        torch.manual_seed(42)
        baseline = MODELS["neco-resnet18-no-block-relu"].build(102).eval()
        baseline_rng = torch.random.get_rng_state()

        torch.manual_seed(42)
        ablation = MODELS["neco-resnet18-original-init"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))
        self.assertEqual(repr(baseline), repr(ablation))

        legacy_state = original.state_dict()
        self.assertEqual(legacy_state.keys(), ablation.state_dict().keys())
        for name, value in ablation.state_dict().items():
            self.assertTrue(torch.equal(value, legacy_state[name]), name)
        self.assertFalse(torch.equal(baseline.fc.weight, ablation.fc.weight))

        with torch.inference_mode():
            sample = torch.randn(1, 3, 32, 32)
            self.assertTrue(torch.equal(ablation(sample), original(sample)))

    def test_leaky_dendrite_ablation_only_changes_the_second_activation(self):
        torch.manual_seed(42)
        baseline = MODELS["neco-resnet18-original-init"].build(102).eval()
        baseline_rng = torch.random.get_rng_state()

        torch.manual_seed(42)
        variant = MODELS["neco-resnet18-original-init-dendrite-leaky-relu"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))
        baseline_state = baseline.state_dict()
        self.assertEqual(baseline_state.keys(), variant.state_dict().keys())
        for name, value in variant.state_dict().items():
            self.assertTrue(torch.equal(value, baseline_state[name]), name)

        operators = [module for module in variant.modules() if isinstance(module, NeCOConv2d)]
        self.assertEqual(len(operators), 16)
        for operator in operators:
            self.assertIsInstance(operator.synapse_act, nn.ReLU)
            self.assertIsInstance(operator.dendrite_act, nn.LeakyReLU)
            self.assertEqual(operator.dendrite_act.negative_slope, 0.1)
            self.assertFalse(operator.disable_soma_gate)

        operator = operators[0]
        sample = torch.randn(1, operator.synapse_proj.in_channels, 8, 8)
        spatial_inputs = []
        handle = operator.dendrite_spatial.register_forward_pre_hook(
            lambda _, args: spatial_inputs.append(args[0].clone())
        )
        with torch.inference_mode():
            candidate = operator.neuron_synapse_weight(operator.synapse_proj(sample).relu())
            self.assertTrue((candidate < 0).any().item())
            operator(sample)
        handle.remove()
        torch.testing.assert_close(spatial_inputs[0], torch.where(candidate < 0, 0.1 * candidate, candidate))

    def test_no_synapse_relu_ablation_only_changes_the_first_activation(self):
        torch.manual_seed(42)
        baseline = MODELS["neco-resnet18-original-init-dendrite-leaky-relu"].build(102).eval()
        baseline_rng = torch.random.get_rng_state()

        torch.manual_seed(42)
        variant = MODELS["neco-resnet18-original-init-no-synapse-relu"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))
        baseline_state = baseline.state_dict()
        self.assertEqual(baseline_state.keys(), variant.state_dict().keys())
        for name, value in variant.state_dict().items():
            self.assertTrue(torch.equal(value, baseline_state[name]), name)

        baseline_modules = dict(baseline.named_modules())
        variant_modules = dict(variant.named_modules())
        self.assertEqual(baseline_modules.keys(), variant_modules.keys())
        operators = {name: module for name, module in variant_modules.items() if isinstance(module, NeCOConv2d)}
        self.assertEqual(len(operators), 16)
        changed = {name for name, module in variant_modules.items() if type(module) is not type(baseline_modules[name])}
        self.assertEqual(changed, {f"{name}.synapse_act" for name in operators})
        for operator in operators.values():
            self.assertIsInstance(operator.synapse_act, nn.Identity)
            self.assertEqual(operator.dendrite_act.negative_slope, 0.1)
            self.assertFalse(operator.disable_soma_gate)

    def test_linear_dendrite_ablations_only_change_dendritic_activation_and_gate(self):
        torch.manual_seed(42)
        baseline = MODELS["neco-resnet18-original-init-no-synapse-relu"].build(102).eval()
        baseline_rng = torch.random.get_rng_state()
        baseline_state = baseline.state_dict()
        sample = torch.randn(1, 64, 8, 8)

        for suffix, gate_disabled in (("", False), ("-no-gate", True)):
            name = f"neco-resnet18-original-init-linear-dendrites{suffix}"
            with self.subTest(model=name):
                torch.manual_seed(42)
                model = MODELS[name].build(102).eval()
                self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))
                self.assertEqual(baseline_state.keys(), model.state_dict().keys())
                for parameter_name, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, baseline_state[parameter_name]), parameter_name)

                operators = [module for module in model.modules() if isinstance(module, NeCOConv2d)]
                self.assertEqual(len(operators), 16)
                for operator in operators:
                    self.assertIsInstance(operator.synapse_act, nn.Identity)
                    self.assertIsInstance(operator.dendrite_act, nn.Identity)
                    self.assertEqual(operator.disable_soma_gate, gate_disabled)

                operator = operators[0]
                with torch.inference_mode():
                    candidate = operator.neuron_synapse_weight(operator.synapse_proj(sample))
                    integrated = operator.dendrite_spatial(candidate)
                    expected = integrated if gate_disabled else integrated * integrated.sigmoid()
                    torch.testing.assert_close(operator(sample), expected, rtol=0, atol=0)

    def test_no_spatial_ablation_preserves_projections_gate_and_downsampling(self):
        name = "neco-resnet18-original-init-linear-dendrites"
        torch.manual_seed(42)
        baseline = MODELS[name].build(102).eval()
        baseline_rng = torch.random.get_rng_state()
        torch.manual_seed(42)
        ablation = MODELS[f"{name}-no-spatial"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))

        baseline_modules = dict(baseline.named_modules())
        operators = {path: layer for path, layer in ablation.named_modules() if isinstance(layer, NeCOConv2d)}
        self.assertEqual(len(operators), 16)
        baseline_state = baseline.state_dict()
        ablation_state = ablation.state_dict()
        self.assertEqual(baseline_state.keys() - ablation_state.keys(),
                         {f"{path}.dendrite_spatial.weight" for path in operators})
        for key, value in ablation_state.items():
            self.assertTrue(torch.equal(value, baseline_state[key]), key)

        with torch.no_grad():
            for path, operator in operators.items():
                reference = baseline_modules[path]
                self.assertIsInstance(operator.synapse_proj, nn.Conv2d)
                self.assertIsInstance(operator.neuron_synapse_weight, nn.Conv2d)
                self.assertIsInstance(operator.synapse_act, nn.Identity)
                self.assertIsInstance(operator.dendrite_act, nn.Identity)
                self.assertIsInstance(operator.dendrite_spatial, nn.Identity)
                self.assertFalse(operator.disable_soma_gate)
                self.assertTrue(operator.soma_theta.requires_grad)
                self.assertEqual(operator.neuron_synapse_weight.stride, reference.dendrite_spatial.stride)
                # A central unit coefficient gives sampling without mixing neighboring positions.
                reference.dendrite_spatial.weight.zero_()
                reference.dendrite_spatial.weight[:, :, 1, 1].fill_(1)

            images = torch.randn(1, 3, 224, 224)
            self.assertEqual(ablation(images).shape, (1, 102))
            torch.testing.assert_close(ablation(images), baseline(images))

    def test_early_depthwise_projection_preserves_shared_weights_and_stage_geometry(self):
        name = "neco-resnet18-original-init-linear-dendrites"
        torch.manual_seed(42)
        baseline = MODELS[f"{name}-no-spatial"].build(102).eval()
        baseline_rng = torch.random.get_rng_state()
        torch.manual_seed(42)
        model = MODELS[f"{name}-early-depthwise"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))

        baseline_modules = dict(baseline.named_modules())
        operators = {path: layer for path, layer in model.named_modules() if isinstance(layer, NeCOConv2d)}
        early = {path for path in operators if path.startswith(("layer1.", "layer2."))}
        self.assertEqual(len(operators), 16)
        self.assertEqual(len(early), 8)
        baseline_state = baseline.state_dict()
        self.assertEqual(model.state_dict().keys(), baseline_state.keys())
        replaced = {f"{path}.synapse_proj.weight" for path in early}
        for key, value in model.state_dict().items():
            if key not in replaced:
                self.assertTrue(torch.equal(value, baseline_state[key]), key)

        for path, operator in operators.items():
            reference = baseline_modules[path]
            first = operator.synapse_proj
            second = operator.neuron_synapse_weight
            self.assertIsInstance(operator.dendrite_spatial, nn.Identity)
            self.assertIsInstance(operator.synapse_act, nn.Identity)
            self.assertIsInstance(operator.dendrite_act, nn.Identity)
            self.assertFalse(operator.disable_soma_gate)
            self.assertTrue(operator.soma_theta.requires_grad)
            self.assertEqual(second.kernel_size, (1, 1))
            if path in early:
                self.assertEqual(first.kernel_size, (3, 3))
                self.assertEqual(first.groups, first.in_channels)
                self.assertEqual(first.out_channels, 2 * first.in_channels)
                self.assertEqual(first.stride, reference.neuron_synapse_weight.stride)
                self.assertEqual(second.stride, (1, 1))
            else:
                self.assertEqual(repr(operator), repr(reference))

        with torch.inference_mode():
            features = model.maxpool(model.relu(model.bn1(model.conv1(torch.randn(1, 3, 224, 224)))))
            for stage, channels, size in zip((model.layer1, model.layer2, model.layer3, model.layer4),
                                             (64, 128, 256, 512), (56, 28, 14, 7)):
                features = stage(features)
                self.assertEqual(features.shape, (1, channels, size, size))
            self.assertEqual(model.fc(model.avgpool(features).flatten(1)).shape, (1, 102))

    def test_compact_soma_preserves_initial_mapping_and_groups_four_dendrites(self):
        torch.manual_seed(42)
        baseline = MODELS["neco-resnet18-original-init-linear-dendrites-early-depthwise"].build(102).eval()
        baseline_rng = torch.random.get_rng_state()
        torch.manual_seed(42)
        model = MODELS["neco-resnet18-original-init-compact-soma"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))

        baseline_state = baseline.state_dict()
        model_state = model.state_dict()
        for key in baseline_state.keys() & model_state.keys():
            self.assertTrue(torch.equal(model_state[key], baseline_state[key]), key)

        baseline_modules = dict(baseline.named_modules())
        operators = {path: layer for path, layer in model.named_modules() if isinstance(layer, CompactNeCOConv2d)}
        self.assertEqual(len(operators), 16)
        self.assertEqual(baseline_state.keys() - model_state.keys(),
                         {f"{path}.neuron_synapse_weight.weight" for path in operators})
        self.assertEqual(sum(p.numel() for p in model.parameters()), 4_859_942)

        with torch.inference_mode():
            for path, operator in operators.items():
                reference = baseline_modules[path]
                synapses = operator.synapse_proj.out_channels
                somata = reference.neuron_synapse_weight.out_channels
                self.assertEqual(repr(operator.synapse_proj), repr(reference.synapse_proj))
                self.assertEqual(operator.dendrite_projection.groups, 4)
                self.assertEqual(operator.dendrite_projection.in_channels, synapses)
                self.assertEqual(operator.dendrite_projection.out_channels, 4 * somata)
                self.assertEqual(operator.soma_projection.groups, somata)
                self.assertEqual(operator.soma_projection.in_channels, 4 * somata)
                self.assertEqual(operator.soma_projection.out_channels, somata)
                self.assertTrue(operator.synapse_log_alpha.requires_grad)
                self.assertTrue(operator.soma_theta.requires_grad)
                self.assertTrue(torch.all(operator.soma_projection.weight == 1))

                sample = torch.randn(1, operator.synapse_proj.in_channels, 7, 9)
                synaptic = reference.synapse_proj(sample)
                synaptic = synaptic / (1 + synaptic.abs())
                integrated = reference.neuron_synapse_weight(synaptic)
                expected = integrated * torch.sigmoid(integrated - reference.soma_theta.view(1, -1, 1, 1))
                torch.testing.assert_close(operator(sample), expected)

            images = torch.randn(1, 3, 224, 224)
            self.assertEqual(model(images).shape, (1, 102))

    def test_silu_ablation_freezes_only_the_somatic_thresholds(self):
        self._assert_silu_freezes_only_somatic_thresholds("neco-resnet18-original-init-linear-dendrites")

    def test_fused_silu_ablation_freezes_only_the_somatic_thresholds(self):
        self._assert_silu_freezes_only_somatic_thresholds("neco-resnet18-original-init-linear-dendrites-fused")

    def _assert_silu_freezes_only_somatic_thresholds(self, baseline_name):
        torch.manual_seed(42)
        baseline = MODELS[baseline_name].build(102).eval()
        baseline_rng = torch.random.get_rng_state()

        torch.manual_seed(42)
        control = MODELS[f"{baseline_name}-silu"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))
        baseline_state = baseline.state_dict()
        self.assertEqual(control.state_dict().keys(), baseline_state.keys())
        for name, value in control.state_dict().items():
            self.assertTrue(torch.equal(value, baseline_state[name]), name)

        operators = [module for module in control.modules() if isinstance(module, NeCOConv2d)]
        self.assertEqual(len(operators), 16)
        self.assertTrue(all(not module.disable_soma_gate and module.soma_gate_scale == 1.0 for module in operators))
        thresholds = [module.soma_theta for module in operators]
        frozen = [parameter for parameter in control.parameters() if not parameter.requires_grad]
        self.assertEqual({id(parameter) for parameter in frozen}, {id(theta) for theta in thresholds})

        sample = torch.randn(2, 3, 32, 32)
        with torch.inference_mode():
            torch.testing.assert_close(control(sample), baseline(sample), rtol=0, atol=0)

        control.train()
        optimizer = torch.optim.AdamW(control.parameters())
        control(sample).square().mean().backward()
        optimizer.step()
        for theta in thresholds:
            self.assertIsNone(theta.grad)
            self.assertEqual(torch.count_nonzero(theta).item(), 0)
        self.assertGreater(torch.count_nonzero(control.fc.weight.grad).item(), 0)

    def test_softmax_ablation_only_changes_the_somatic_gate_function(self):
        torch.manual_seed(42)
        baseline = MODELS["neco-resnet18-original-init-linear-dendrites"].build(102).eval()
        baseline_rng = torch.random.get_rng_state()
        torch.manual_seed(42)
        model = MODELS["neco-resnet18-original-init-linear-dendrites-softmax"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))
        baseline_state = baseline.state_dict()
        self.assertEqual(baseline_state.keys(), model.state_dict().keys())
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, baseline_state[name]), name)

        baseline_modules = dict(baseline.named_modules())
        modules = dict(model.named_modules())
        self.assertEqual(modules.keys(), baseline_modules.keys())
        operators = {name: layer for name, layer in modules.items() if isinstance(layer, NeCOConv2d)}
        self.assertEqual(len(operators), 16)
        changed = {name for name, module in modules.items() if type(module) is not type(baseline_modules[name])}
        self.assertEqual(changed, {f"{name}.soma_gate" for name in operators})
        for operator in operators.values():
            self.assertIsInstance(operator.soma_gate, nn.Softmax)
            self.assertEqual(operator.soma_gate.dim, 1)
            self.assertFalse(operator.disable_soma_gate)
            self.assertTrue(operator.soma_theta.requires_grad)

        operator = operators["layer1.0.conv1"]
        with torch.inference_mode():
            operator.soma_theta.copy_(torch.linspace(-0.5, 0.5, 64))
            sample = torch.randn(2, 64, 8, 8)
            dendrites = operator.neuron_synapse_weight(operator.synapse_proj(sample))
            integrated = operator.dendrite_spatial(dendrites)
            weights = (integrated - operator.soma_theta.view(1, -1, 1, 1)).softmax(dim=1)
            torch.testing.assert_close(operator(sample), weights * integrated, rtol=0, atol=0)

    def test_softmax_block_relu_only_restores_resnet_block_activations(self):
        model_name = "neco-resnet18-original-init-linear-dendrites-softmax"
        torch.manual_seed(42)
        baseline = MODELS[model_name].build(102).eval()
        rng_state = torch.random.get_rng_state()
        torch.manual_seed(42)
        variant = MODELS[f"{model_name}-block-relu"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))
        baseline_state = baseline.state_dict()
        self.assertEqual(baseline_state.keys(), variant.state_dict().keys())
        for name, value in variant.state_dict().items():
            self.assertTrue(torch.equal(value, baseline_state[name]), name)

        baseline_modules = dict(baseline.named_modules())
        variant_modules = dict(variant.named_modules())
        self.assertEqual(baseline_modules.keys(), variant_modules.keys())
        blocks = {name: block for name, block in variant_modules.items() if isinstance(block, BasicBlock)}
        self.assertEqual(len(blocks), 8)
        changed = {name for name, module in variant_modules.items() if type(module) is not type(baseline_modules[name])}
        self.assertEqual(changed, {f"{name}.relu" for name in blocks})
        for block in blocks.values():
            self.assertIsInstance(block.relu, nn.ReLU)
            self.assertTrue(block.relu.inplace)

    def test_fused_dendrites_start_with_the_same_effective_mapping(self):
        torch.manual_seed(42)
        baseline = MODELS["neco-resnet18-original-init-linear-dendrites"].build(102).eval()
        baseline_rng = torch.random.get_rng_state()

        torch.manual_seed(42)
        fused = MODELS["neco-resnet18-original-init-linear-dendrites-fused"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))
        self.assertEqual(sum(p.numel() for p in fused.parameters()), 1_506_214)

        baseline_modules = dict(baseline.named_modules())
        operators = {name: layer for name, layer in fused.named_modules() if isinstance(layer, NeCOConv2d)}
        self.assertEqual(len(operators), 16)
        with torch.inference_mode():
            for path, operator in operators.items():
                reference = baseline_modules[path]
                inputs = torch.randn(1, reference.synapse_proj.in_channels, 8, 8)
                expected = reference.neuron_synapse_weight(reference.synapse_proj(inputs))
                self.assertIsInstance(operator.synapse_proj, nn.Identity)
                torch.testing.assert_close(operator.neuron_synapse_weight(inputs), expected)
                torch.testing.assert_close(operator.dendrite_spatial.weight, reference.dendrite_spatial.weight,
                                           rtol=0, atol=0)
                self.assertFalse(operator.disable_soma_gate)
                self.assertTrue(operator.soma_theta.requires_grad)
                self.assertTrue(torch.equal(operator.soma_theta, reference.soma_theta))

            images = torch.randn(2, 3, 224, 224)
            torch.testing.assert_close(fused(images), baseline(images))

    def test_resnet34_and_fused_neco_cover_all_residual_blocks(self):
        base = "neco-resnet34-original-init-linear-dendrites-fused"
        variants = (
            ("resnet34", 0, (64, 128, 256, 512)),
            (base, 32, (64, 128, 256, 512)),
            (base + "-width1.5", 32, (96, 192, 384, 768)),
            (base + "-width2", 32, (128, 256, 512, 1024)),
        )
        for name, expected_count, widths in variants:
            with self.subTest(model=name):
                model = MODELS[name].build(196).eval()
                stages = (model.layer1, model.layer2, model.layer3, model.layer4)
                self.assertEqual([len(stage) for stage in stages], [3, 4, 6, 3])
                self.assertEqual(model.conv1.out_channels, 64)
                self.assertEqual(tuple(stage[-1].bn2.num_features for stage in stages), widths)
                self.assertEqual(model.fc.in_features, widths[-1])
                operators = [layer for layer in model.modules() if isinstance(layer, NeCOConv2d)]
                self.assertEqual(len(operators), expected_count)
                for layer in operators:
                    self.assertIsInstance(layer.synapse_proj, nn.Identity)
                    self.assertIsInstance(layer.synapse_act, nn.Identity)
                    self.assertIsInstance(layer.dendrite_act, nn.Identity)
                    self.assertTrue(layer.soma_theta.requires_grad)
                    self.assertFalse(layer.disable_soma_gate)
                with torch.inference_mode():
                    self.assertEqual(model(torch.randn(1, 3, 224, 224)).shape, (1, 196))

    def test_cifar_resnet20_widths_and_fused_operators(self):
        torch.manual_seed(42)
        baseline = MODELS["cifar-resnet20"].build(100, cifar=True).eval()
        self.assertEqual(sum(p.numel() for p in baseline.parameters()), 278_330)
        sample = torch.randn(2, 3, 32, 32)
        variants = (
            ("", (16, 32, 64), 48_154),
            ("-width1.5", (24, 48, 96), 96_378),
            ("-width2", (32, 64, 128), 160_314),
            ("-width2.7", (43, 86, 172), 274_351),
        )
        for suffix, channels, params in variants:
            with self.subTest(suffix=suffix), torch.inference_mode():
                torch.manual_seed(42)
                model = MODELS[f"neco-cifar-resnet20-fused{suffix}"].build(100, cifar=True).eval()
                self.assertEqual(sum(p.numel() for p in model.parameters()), params)
                self.assertEqual((model.conv1.out_channels, model.conv1.stride), (16, (1, 1)))
                torch.testing.assert_close(model.conv1.weight, baseline.conv1.weight, rtol=0, atol=0)
                response = model.relu(model.bn1(model.conv1(model.data_bn(sample))))
                for stage, width, size in zip((model.layer1, model.layer2, model.layer3), channels, (32, 16, 8)):
                    self.assertEqual(len(stage), 3)
                    response = stage(response)
                    self.assertEqual(response.shape, (2, width, size, size))
                operators = [layer for layer in model.modules() if isinstance(layer, NeCOConv2d)]
                self.assertEqual(len(operators), 18)
                for operator in operators:
                    self.assertIsInstance(operator.synapse_proj, nn.Identity)
                    self.assertIsInstance(operator.synapse_act, nn.Identity)
                    self.assertIsInstance(operator.dendrite_act, nn.Identity)
                    self.assertFalse(operator.disable_soma_gate)
                    self.assertTrue(operator.soma_theta.requires_grad)
                    self.assertTrue(torch.all(operator.soma_theta == 0))
                self.assertEqual(model(sample).shape, (2, 100))
                if not suffix:
                    baseline_state = baseline.state_dict()
                    for name, value in model.state_dict().items():
                        if name in baseline_state:
                            torch.testing.assert_close(value, baseline_state[name], rtol=0, atol=0)

    def test_wide_fused_models_keep_the_stem_and_compose_the_initial_projections(self):
        base_name = "neco-resnet18-original-init-linear-dendrites-fused"
        torch.manual_seed(42)
        baseline = MODELS[base_name].build(100)
        for width, name, expected_params in (
            (1.5, f"{base_name}-width1.5", 3_300_708),
            (2.0, f"{base_name}-width2", 5_786_276),
        ):
            with self.subTest(width=width), torch.inference_mode():
                torch.manual_seed(42)
                unfused = neco_resnet18_original_init_linear_dendrites(100, width_multiplier=width).eval()
                torch.manual_seed(42)
                model = MODELS[name].build(100).eval()
                self.assertEqual(sum(p.numel() for p in model.parameters()), expected_params)
                torch.testing.assert_close(model.conv1.weight, baseline.conv1.weight, rtol=0, atol=0)
                self.assertEqual(model.conv1.out_channels, 64)
                self.assertEqual(model.conv1.kernel_size, (7, 7))
                self.assertEqual(model.fc.in_features, int(512 * width))
                self.assertEqual(model.fc.out_features, 100)
                for index, channels in enumerate((64, 128, 256, 512), start=1):
                    stage = getattr(model, f"layer{index}")
                    self.assertEqual(len(stage), 2)
                    self.assertEqual(stage[0].downsample[0].out_channels, int(channels * width))
                    self.assertEqual(stage[0].conv1.dendrite_spatial.out_channels, int(channels * width))
                    for block in stage:
                        self.assertIsInstance(block.relu, nn.Identity)
                        for operator in (block.conv1, block.conv2):
                            self.assertIsInstance(operator.synapse_proj, nn.Identity)
                            self.assertIsInstance(operator.synapse_act, nn.Identity)
                            self.assertIsInstance(operator.dendrite_act, nn.Identity)
                            self.assertTrue(operator.soma_theta.requires_grad)
                            self.assertTrue(torch.all(operator.soma_theta == 0))
                sample = torch.randn(2, 3, 224, 224)
                torch.testing.assert_close(model(sample), unfused(sample))

    def test_fused_softsign_only_adds_trainable_input_saturation(self):
        name = "neco-resnet18-original-init-linear-dendrites-fused"
        torch.manual_seed(42)
        baseline = MODELS[name].build(102).eval()
        baseline_rng = torch.random.get_rng_state()
        torch.manual_seed(42)
        model = MODELS[f"{name}-softsign"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))

        baseline_state = baseline.state_dict()
        model_state = model.state_dict()
        operators = {path: layer for path, layer in model.named_modules() if isinstance(layer, NeCOConv2d)}
        self.assertEqual(len(operators), 16)
        self.assertEqual(model_state.keys() - baseline_state.keys(),
                         {f"{path}.synapse_act.log_alpha" for path in operators})
        for key, value in baseline_state.items():
            self.assertTrue(torch.equal(value, model_state[key]), key)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_509_606)

        for operator in operators.values():
            self.assertIsInstance(operator.synapse_proj, nn.Identity)
            self.assertIsInstance(operator.synapse_act, LearnableSoftsign)
            self.assertIsInstance(operator.dendrite_act, nn.Identity)
            self.assertEqual(operator.synapse_act.log_alpha.shape, (operator.neuron_synapse_weight.in_channels,))
            self.assertTrue(operator.synapse_act.log_alpha.requires_grad)
            self.assertTrue(torch.all(operator.synapse_act.log_alpha == 0))

        operator = operators["layer1.0.conv1"]
        with torch.no_grad():
            operator.synapse_act.log_alpha.copy_(torch.linspace(-1, 1, 64))
            sample = torch.randn(2, 64, 8, 8)
            alpha = operator.synapse_act.log_alpha.exp().view(1, -1, 1, 1)
            synaptic = sample / (1 + alpha * sample.abs())
            integrated = operator.dendrite_spatial(operator.neuron_synapse_weight(synaptic))
            expected = integrated * torch.sigmoid(integrated - operator.soma_theta.view(1, -1, 1, 1))
            torch.testing.assert_close(operator(sample), expected)

        model.train()
        logits = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(logits.shape, (2, 102))
        logits.square().mean().backward()
        for operator in operators.values():
            grad = operator.synapse_act.log_alpha.grad
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(torch.count_nonzero(grad).item(), 0)

    def test_weak_softsign_initialization_only_changes_alpha(self):
        name = "neco-resnet18-original-init-linear-dendrites-fused-softsign"
        torch.manual_seed(42)
        reference = MODELS[name].build(102).eval()
        reference_rng = torch.random.get_rng_state()
        torch.manual_seed(42)
        model = MODELS[f"{name}-alpha001"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), reference_rng))
        reference_state = reference.state_dict()
        self.assertEqual(model.state_dict().keys(), reference_state.keys())
        saturation_keys = {f"{path}.synapse_act.log_alpha" for path, layer in model.named_modules()
                           if isinstance(layer, NeCOConv2d)}
        self.assertEqual(len(saturation_keys), 16)
        for key, value in model.state_dict().items():
            if key in saturation_keys:
                torch.testing.assert_close(value.exp(), torch.full_like(value, 0.01))
                self.assertTrue(torch.all(reference_state[key] == 0))
            else:
                self.assertTrue(torch.equal(value, reference_state[key]), key)

        activation = model.layer1[0].conv1.synapse_act
        sample = torch.randn(2, 64, 8, 8)
        torch.testing.assert_close(activation(sample), sample / (1 + 0.01 * sample.abs()))
        activation(sample).square().mean().backward()
        self.assertTrue(activation.log_alpha.requires_grad)
        self.assertGreater(torch.count_nonzero(activation.log_alpha.grad).item(), 0)

    def test_fused_local_membrane_starts_from_the_reference_and_learns(self):
        name = "neco-resnet18-original-init-linear-dendrites-fused"
        torch.manual_seed(42)
        reference = MODELS[name].build(102).eval()
        reference_rng = torch.random.get_rng_state()
        torch.manual_seed(42)
        model = MODELS[f"{name}-local-membrane"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), reference_rng))

        reference_state = reference.state_dict()
        model_state = model.state_dict()
        spatial_layers = {path: layer for path, layer in model.named_modules()
                          if isinstance(layer, LocalMembraneSpatialConv2d)}
        self.assertEqual(len(spatial_layers), 16)
        self.assertEqual(model_state.keys() - reference_state.keys(),
                         {f"{path}.{key}" for path in spatial_layers for key in ("membrane_weight", "membrane_theta")})
        for name, value in reference_state.items():
            self.assertTrue(torch.equal(value, model_state[name]), name)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_575_334)
        for layer in spatial_layers.values():
            self.assertTrue(torch.all(layer.membrane_weight == 0))
            self.assertTrue(torch.all(layer.membrane_theta == 0))

        with torch.inference_mode():
            images = torch.randn(2, 3, 224, 224)
            torch.testing.assert_close(model(images), reference(images), rtol=0, atol=0)

        model.train()
        model(torch.randn(2, 3, 32, 32)).square().mean().backward()
        for layer in spatial_layers.values():
            for parameter in (layer.membrane_weight, layer.membrane_theta):
                self.assertTrue(parameter.requires_grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0)

    def test_local_membrane_spatial_weights_match_patchwise_formula(self):
        reference = nn.Conv2d(2, 2, 3, stride=2, padding=1, groups=2, bias=False).double()
        layer = LocalMembraneSpatialConv2d(reference)
        with torch.no_grad():
            layer.membrane_weight.normal_(0, 0.2)
            layer.membrane_theta.normal_(0, 0.3)
        x = torch.randn(2, 2, 7, 9, dtype=torch.float64)
        padded = nn.functional.pad(x, (1, 1, 1, 1))
        expected = torch.empty(2, 2, 4, 5, dtype=torch.float64)
        for row in range(4):
            for col in range(5):
                patch = padded[:, :, 2 * row:2 * row + 3, 2 * col:2 * col + 3].flatten(2)
                membrane = (patch * layer.membrane_weight.flatten(1)).sum(dim=2, keepdim=True)
                gates = 2 * torch.sigmoid(membrane - layer.membrane_theta)
                expected[:, :, row, col] = (patch * gates * reference.weight.flatten(1)).sum(dim=2)
        torch.testing.assert_close(layer(x), expected)

    def test_optimized_local_membrane_preserves_outputs_and_gradients(self):
        reference = nn.Conv2d(3, 3, 3, stride=(2, 1), padding=(2, 1), dilation=(2, 1),
                              groups=3, bias=True).double()
        original = LocalMembraneSpatialConv2d(reference)
        optimized = OptimizedLocalMembraneSpatialConv2d(
            nn.Conv2d(3, 3, 3, stride=(2, 1), padding=(2, 1), dilation=(2, 1), groups=3, bias=True).double()
        )
        with torch.no_grad():
            original.membrane_weight.normal_(0, 0.2)
            original.membrane_theta.normal_(0, 0.3)
        optimized.load_state_dict(original.state_dict(), strict=True)
        x = torch.randn(2, 3, 9, 11, dtype=torch.float64).contiguous(memory_format=torch.channels_last)
        original_input = x.detach().clone().requires_grad_()
        optimized_input = x.detach().clone().requires_grad_()
        original_output = original(original_input)
        optimized_output = optimized(optimized_input)
        torch.testing.assert_close(optimized_output, original_output, rtol=1e-10, atol=1e-10)
        original_output.square().mean().backward()
        optimized_output.square().mean().backward()
        torch.testing.assert_close(optimized_input.grad, original_input.grad, rtol=1e-10, atol=1e-10)
        for name, parameter in original.named_parameters():
            torch.testing.assert_close(optimized.get_parameter(name).grad, parameter.grad, rtol=1e-10, atol=1e-10)

    def test_optimized_model_preserves_all_initial_parameters(self):
        name = "neco-resnet18-original-init-linear-dendrites-fused-local-membrane"
        torch.manual_seed(42)
        original = MODELS[name].build(102).eval()
        rng_state = torch.random.get_rng_state()
        torch.manual_seed(42)
        optimized = MODELS[f"{name}-optimized"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))
        original_state = original.state_dict()
        self.assertEqual(optimized.state_dict().keys(), original_state.keys())
        for key, value in optimized.state_dict().items():
            self.assertTrue(torch.equal(value, original_state[key]), key)
        self.assertEqual(sum(p.numel() for p in optimized.parameters()), 1_575_334)
        self.assertEqual(sum(isinstance(layer, OptimizedLocalMembraneSpatialConv2d)
                             for layer in optimized.modules()), 16)
        with torch.inference_mode():
            images = torch.randn(2, 3, 224, 224).contiguous(memory_format=torch.channels_last)
            torch.testing.assert_close(optimized(images), original(images), rtol=1e-5, atol=1e-6)

    def test_temporal_integration_preserves_fused_initial_state(self):
        name = "neco-resnet18-original-init-linear-dendrites-fused"
        torch.manual_seed(42)
        baseline = MODELS[name].build(102).eval()
        rng_state = torch.random.get_rng_state()
        torch.manual_seed(42)
        temporal = MODELS[f"{name}-temporal"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))
        baseline_state = baseline.state_dict()
        temporal_state = temporal.state_dict()
        layers = {name: layer for name, layer in temporal.named_modules()
                  if isinstance(layer, TemporalIntegrationSpatialConv2d)}
        self.assertEqual(len(layers), 16)
        self.assertEqual(temporal_state.keys() - baseline_state.keys(),
                         {f"{path}.{key}" for path in layers for key in ("decay_logit", "input_scale", "membrane_theta")})
        for name, value in baseline_state.items():
            self.assertTrue(torch.equal(value, temporal_state[name]), name)
        self.assertEqual(sum(p.numel() for p in temporal.parameters()), 1_517_734)
        for layer in layers.values():
            self.assertTrue(torch.all(layer.decay_logit.sigmoid() == 0.5))
            self.assertTrue(torch.all(layer.input_scale == 0))
            self.assertTrue(torch.all(layer.membrane_theta == 0))
        with torch.inference_mode():
            images = torch.randn(2, 3, 224, 224)
            torch.testing.assert_close(temporal(images), baseline(images), rtol=0, atol=0)

        temporal.train()
        temporal(torch.randn(2, 3, 32, 32)).square().mean().backward()
        for layer in layers.values():
            for parameter in (layer.input_scale, layer.membrane_theta):
                self.assertTrue(parameter.requires_grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0)

    def test_summed_membrane_preserves_fused_initial_state(self):
        name = "neco-resnet18-original-init-linear-dendrites-fused"
        torch.manual_seed(42)
        reference = MODELS[name].build(102).eval()
        rng_state = torch.random.get_rng_state()
        torch.manual_seed(42)
        model = MODELS[f"{name}-local-membrane-sum"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))
        reference_state = reference.state_dict()
        model_state = model.state_dict()
        layers = {path: layer for path, layer in model.named_modules()
                  if isinstance(layer, SummedLocalMembraneSpatialConv2d)}
        self.assertEqual(len(layers), 16)
        self.assertEqual(model_state.keys() - reference_state.keys(),
                         {f"{path}.{key}" for path in layers for key in ("membrane_scale", "membrane_theta")})
        for key, value in reference_state.items():
            self.assertTrue(torch.equal(value, model_state[key]), key)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_544_614)
        for layer in layers.values():
            self.assertTrue(torch.all(layer.membrane_scale == 0))
            self.assertTrue(torch.all(layer.membrane_theta == 0))
        with torch.inference_mode():
            images = torch.randn(2, 3, 224, 224)
            torch.testing.assert_close(model(images), reference(images), rtol=0, atol=0)

        model.train()
        model(torch.randn(2, 3, 32, 32)).square().mean().backward()
        for layer in layers.values():
            for parameter in (layer.membrane_scale, layer.membrane_theta):
                self.assertTrue(parameter.requires_grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0)

    def test_summed_membrane_matches_equal_neighbor_weights(self):
        args = dict(in_channels=2, out_channels=2, kernel_size=3, stride=(2, 1), padding=(2, 1),
                    dilation=(2, 1), groups=2, bias=False)
        original = LocalMembraneSpatialConv2d(nn.Conv2d(**args).double())
        summed = SummedLocalMembraneSpatialConv2d(nn.Conv2d(**args).double())
        with torch.no_grad():
            summed.weight.copy_(original.weight)
            summed.membrane_scale.copy_(torch.tensor([0.2, -0.3]))
            summed.membrane_theta.normal_(0, 0.3)
            original.membrane_weight.copy_(summed.membrane_scale.view(-1, 1, 1, 1).expand_as(original.membrane_weight))
            original.membrane_theta.copy_(summed.membrane_theta)
        x = torch.randn(2, 2, 9, 11, dtype=torch.float64)
        original_input = x.clone().requires_grad_()
        summed_input = x.clone().requires_grad_()
        expected = original(original_input)
        actual = summed(summed_input)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        expected.square().mean().backward()
        actual.square().mean().backward()
        torch.testing.assert_close(summed_input.grad, original_input.grad, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(summed.membrane_scale.grad, original.membrane_weight.grad.sum(dim=(1, 2, 3)),
                                   rtol=1e-10, atol=1e-10)
        for key in ("weight", "membrane_theta"):
            torch.testing.assert_close(summed.get_parameter(key).grad, original.get_parameter(key).grad,
                                       rtol=1e-10, atol=1e-10)

    def test_optimized_summed_membrane_matches_outputs_and_gradients(self):
        for dilation, padding in (((1, 1), (1, 1)), ((2, 1), (2, 1))):
            with self.subTest(dilation=dilation):
                options = dict(in_channels=2, out_channels=2, kernel_size=3, stride=(2, 1),
                               padding=padding, dilation=dilation, groups=2, bias=True)
                original = SummedLocalMembraneSpatialConv2d(nn.Conv2d(**options).double())
                optimized = OptimizedSummedLocalMembraneSpatialConv2d(nn.Conv2d(**options).double())
                with torch.no_grad():
                    original.membrane_scale.copy_(torch.tensor([0.2, -0.3]))
                    original.membrane_theta.normal_(0, 0.3)
                optimized.load_state_dict(original.state_dict(), strict=True)
                x = torch.randn(2, 2, 9, 11, dtype=torch.float64).contiguous(memory_format=torch.channels_last)
                original_input = x.clone().requires_grad_()
                optimized_input = x.clone().requires_grad_()
                expected = original(original_input)
                actual = optimized(optimized_input)
                torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
                expected.square().mean().backward()
                actual.square().mean().backward()
                torch.testing.assert_close(optimized_input.grad, original_input.grad, rtol=1e-10, atol=1e-10)
                for name, parameter in original.named_parameters():
                    torch.testing.assert_close(optimized.get_parameter(name).grad, parameter.grad, rtol=1e-10, atol=1e-10)

    def test_optimized_summed_model_preserves_initial_parameters(self):
        name = "neco-resnet18-original-init-linear-dendrites-fused-local-membrane-sum"
        torch.manual_seed(42)
        original = MODELS[name].build(102).eval()
        rng_state = torch.random.get_rng_state()
        torch.manual_seed(42)
        optimized = MODELS[f"{name}-optimized"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))
        self.assertEqual(optimized.state_dict().keys(), original.state_dict().keys())
        for key, value in original.state_dict().items():
            self.assertTrue(torch.equal(value, optimized.state_dict()[key]), key)
        self.assertEqual(sum(p.numel() for p in optimized.parameters()), 1_544_614)
        self.assertEqual(sum(isinstance(layer, OptimizedSummedLocalMembraneSpatialConv2d)
                             for layer in optimized.modules()), 16)
        with torch.inference_mode():
            images = torch.randn(2, 3, 224, 224).contiguous(memory_format=torch.channels_last)
            torch.testing.assert_close(optimized(images), original(images), rtol=1e-5, atol=1e-6)

    def test_local_background_starts_from_fused_initial_state(self):
        name = "neco-resnet18-original-init-linear-dendrites-fused"
        torch.manual_seed(42)
        reference = MODELS[name].build(102).eval()
        rng_state = torch.random.get_rng_state()
        torch.manual_seed(42)
        model = MODELS[f"{name}-local-background"].build(102).eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))
        reference_state = reference.state_dict()
        model_state = model.state_dict()
        layers = {path: layer for path, layer in model.named_modules()
                  if isinstance(layer, LocalBackgroundSpatialConv2d)}
        self.assertEqual(len(layers), 16)
        self.assertEqual(model_state.keys() - reference_state.keys(), {f"{path}.gamma" for path in layers})
        for key, value in reference_state.items():
            self.assertTrue(torch.equal(value, model_state[key]), key)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_510_054)
        for layer in layers.values():
            self.assertTrue(torch.all(layer.gamma == 0))
        with torch.inference_mode():
            images = torch.randn(2, 3, 224, 224)
            torch.testing.assert_close(model(images), reference(images), rtol=0, atol=0)

        model.train()
        model(torch.randn(2, 3, 32, 32)).square().mean().backward()
        for layer in layers.values():
            self.assertTrue(layer.gamma.requires_grad)
            self.assertTrue(torch.isfinite(layer.gamma.grad).all())
            self.assertGreater(torch.count_nonzero(layer.gamma.grad).item(), 0)

    def test_local_background_matches_eight_other_responses_in_each_window(self):
        reference = nn.Conv2d(2, 2, 3, stride=(2, 1), padding=1, groups=2, bias=True).double()
        layer = LocalBackgroundSpatialConv2d(reference)
        with torch.no_grad():
            layer.gamma.copy_(torch.tensor([0.5, -0.25]))
        x = torch.randn(2, 2, 7, 9, dtype=torch.float64)
        padded = nn.functional.pad(x, (1, 1, 1, 1))
        expected = torch.empty(2, 2, 4, 9, dtype=torch.float64)
        for row in range(4):
            for col in range(9):
                patch = padded[:, :, 2 * row:2 * row + 3, col:col + 3].flatten(2)
                background = (patch.sum(dim=2, keepdim=True) - patch) / 8
                response = math.log(2) - nn.functional.softplus(-(patch - background))
                adjusted = patch + layer.gamma.view(1, -1, 1) * response
                expected[:, :, row, col] = (adjusted * reference.weight.flatten(1)).sum(dim=2) + reference.bias
        torch.testing.assert_close(layer(x), expected, rtol=1e-10, atol=1e-10)

    def test_temporal_scan_matches_the_row_major_recurrence(self):
        reference = nn.Conv2d(2, 2, 3, stride=(2, 1), padding=1, groups=2, bias=False).double()
        layer = TemporalIntegrationSpatialConv2d(reference)
        with torch.no_grad():
            layer.decay_logit.copy_(torch.tensor([-0.4, 0.7]))
            layer.input_scale.copy_(torch.tensor([0.5, -0.2]))
            layer.membrane_theta.copy_(torch.tensor([0.1, -0.3]))
        x = torch.randn(2, 2, 7, 9, dtype=torch.float64)
        padded = nn.functional.pad(x, (1, 1, 1, 1))
        expected = torch.empty(2, 2, 4, 9, dtype=torch.float64)
        for row in range(4):
            for col in range(9):
                patch = padded[:, :, 2 * row:2 * row + 3, col:col + 3].flatten(2)
                state = torch.zeros_like(patch[:, :, 0])
                output = torch.zeros_like(state)
                for t in range(9):
                    response = patch[:, :, t]
                    state = layer.decay_logit.sigmoid() * state + layer.input_scale * response
                    output = output + reference.weight.flatten(1)[:, t] * response * 2 * torch.sigmoid(state - layer.membrane_theta)
                expected[:, :, row, col] = output
        actual = layer(x)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        actual.square().mean().backward()
        for parameter in (layer.decay_logit, layer.input_scale, layer.membrane_theta):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0)

    def test_resnet18_original_init_matches_neco_on_shared_layers(self):
        for classes, cifar in ((102, False), (10, True)):
            with self.subTest(cifar=cifar):
                torch.manual_seed(42)
                standard = MODELS["resnet18"].build(classes, cifar=cifar)
                standard_rng = torch.random.get_rng_state()

                torch.manual_seed(42)
                matched = MODELS["resnet18-original-init"].build(classes, cifar=cifar)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), standard_rng))
                self.assertEqual(repr(matched), repr(standard))

                torch.manual_seed(42)
                neco = MODELS["neco-resnet18-original-init"].build(classes, cifar=cifar)
                neco_state = neco.state_dict()
                standard_state = standard.state_dict()
                matched_state = matched.state_dict()
                residual_convs = matched_state.keys() - neco_state.keys()
                self.assertEqual(len(residual_convs), 16)
                for name, value in matched_state.items():
                    if name in residual_convs:
                        self.assertRegex(name, r"^layer[1-4]\.[01]\.conv[12]\.weight$")
                        self.assertTrue(torch.equal(value, standard_state[name]), name)
                    else:
                        self.assertTrue(torch.equal(value, neco_state[name]), name)
                self.assertFalse(torch.equal(matched.fc.weight, standard.fc.weight))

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
