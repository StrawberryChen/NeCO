"""Backbones used in the classification experiments."""

from dataclasses import dataclass
from functools import partial
from typing import Callable

import torch
from torch import nn
from torchvision.models import resnet18, resnet34
from torchvision.models.resnet import BasicBlock, ResNet

from .layers import (
    CompactNeCOConv2d, LearnableSoftsign, LocalBackgroundSpatialConv2d, LocalMembraneSpatialConv2d, NeCOConv2d,
    OptimizedLocalMembraneSpatialConv2d, OptimizedSummedLocalMembraneSpatialConv2d,
    SummedLocalMembraneSpatialConv2d, TemporalIntegrationSpatialConv2d,
)
from .replace import replace_conv2d


class _WideResNet18(ResNet):
    def __init__(self, num_classes, width_multiplier):
        self.width_multiplier = width_multiplier
        super().__init__(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
        self.fc = nn.Linear(int(512 * width_multiplier), num_classes)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        return super()._make_layer(block, int(planes * self.width_multiplier), blocks, stride, dilate)


def _adapt_resnet_stem(model, cifar):
    if cifar:
        model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    return model


def standard_resnet18(num_classes, *, cifar=False, width_multiplier=1.0):
    if width_multiplier == 1.0:
        model = resnet18(weights=None, num_classes=num_classes)
    else:
        model = _WideResNet18(num_classes, width_multiplier)
    return _adapt_resnet_stem(model, cifar)


def standard_resnet34(num_classes, *, cifar=False):
    return _adapt_resnet_stem(resnet34(weights=None, num_classes=num_classes), cifar)


def official_bsconv_u_resnet18(num_classes, *, cifar=False):
    """Load the official BSConv-U ResNet18 with its 7x7 stem for all input sizes."""
    try:
        from bsconv.pytorch import get_model
    except ModuleNotFoundError as exc:
        if exc.name != "bsconv":
            raise
        raise ModuleNotFoundError("Install the official baseline with `python -m pip install -e '.[bsconv]'`.") from exc
    return get_model("resnet18_bsconvu", num_classes=num_classes)


def neco_resnet18(
    num_classes, *, cifar=False, hidden_ratio=2.0, activation="relu", disable_soma_gate=False, block_relu=True,
    width_multiplier=1.0,
):
    """Replace the 16 residual-branch convolutions of standard ResNet18."""
    model = standard_resnet18(num_classes, cifar=cifar, width_multiplier=width_multiplier)
    paths = [
        f"layer{stage}.{block}.conv{conv}"
        for stage in range(1, 5)
        for block in range(2)
        for conv in (1, 2)
    ]
    replace_conv2d(model, paths, hidden_ratio=hidden_ratio, activation=activation,
                   disable_soma_gate=disable_soma_gate)
    if not block_relu:
        for module in model.modules():
            if isinstance(module, BasicBlock):
                # Torchvision's BasicBlock calls this module after bn1 and after the residual addition.
                module.relu = nn.Identity()
    return model


class _OriginalNeCOBlock(nn.Module):
    """Residual block used in the original DendriteNet10 experiments."""

    def __init__(self, inputs, outputs, stride, downsample, **options):
        super().__init__()
        self.conv1 = NeCOConv2d(inputs, outputs, 3, stride=stride, padding=1, **options)
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = NeCOConv2d(outputs, outputs, 3, padding=1, **options)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.downsample = downsample

    def forward(self, x):
        response = self.bn1(self.conv1(x))
        response = self.bn2(self.conv2(response))
        residual = x if self.downsample is None else self.downsample(x)
        return response + residual


class CifarResNet20(nn.Module):
    """Three-stage CIFAR ResNet with three basic blocks per stage."""

    def __init__(self, num_classes, *, block=BasicBlock, width_multiplier=1.0):
        super().__init__()
        self.data_bn = nn.BatchNorm2d(3)
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)

        inputs = 16
        for stage, channels in enumerate((16, 32, 64), start=1):
            outputs = int(channels * width_multiplier)
            stride = 1 if stage == 1 else 2
            downsample = None
            if stride != 1 or inputs != outputs:
                downsample = nn.Sequential(
                    nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
                    nn.BatchNorm2d(outputs),
                )
            setattr(self, f"layer{stage}", nn.Sequential(
                block(inputs, outputs, stride, downsample),
                block(outputs, outputs, 1, None),
                block(outputs, outputs, 1, None),
            ))
            inputs = outputs

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(inputs, num_classes)
        nn.init.trunc_normal_(self.fc.weight, std=0.02)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(self.data_bn(x))))
        for stage in (self.layer1, self.layer2, self.layer3):
            x = stage(x)
        return self.fc(self.avgpool(x).flatten(1))


def cifar_resnet20(num_classes, *, cifar=False):
    """Use the same initial shared layers as the width-1.0 NeCO model."""
    with torch.random.fork_rng(devices=[]):
        reference = CifarResNet20(num_classes, block=_OriginalNeCOBlock).state_dict()
    model = CifarResNet20(num_classes)
    state = model.state_dict()
    state.update({name: value for name, value in reference.items() if name in state})
    model.load_state_dict(state, strict=True)
    return model


class _OriginalNeCONet(nn.Module):
    """Residual backbone with the original NeCO parameter layout and initialization."""

    def __init__(
        self, num_classes, *, cifar=False, hidden_ratio=2.0, activation="relu", disable_soma_gate=False,
        width_multiplier=1.0,
    ):
        super().__init__()
        kernel, stride, padding = (3, 1, 1) if cifar else (7, 2, 3)
        self.conv1 = nn.Conv2d(3, 64, kernel, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity() if cifar else nn.MaxPool2d(3, stride=2, padding=1)

        options = dict(hidden_ratio=hidden_ratio, activation=activation, disable_soma_gate=disable_soma_gate)
        inputs = 64
        for stage, channels in enumerate((64, 128, 256, 512), start=1):
            outputs = int(channels * width_multiplier)
            stride = 1 if stage == 1 else 2
            downsample = None
            if stride != 1 or inputs != outputs:
                downsample = nn.Sequential(
                    nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
                    nn.BatchNorm2d(outputs),
                )
            blocks = [_OriginalNeCOBlock(inputs, outputs, stride, downsample, **options)]
            for _ in range(self.blocks_per_stage[stage - 1] - 1):
                blocks.append(_OriginalNeCOBlock(outputs, outputs, 1, None, **options))
            setattr(self, f"layer{stage}", nn.Sequential(*blocks))
            inputs = outputs

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(inputs, num_classes)
        nn.init.trunc_normal_(self.fc.weight, std=0.02)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = stage(x)
        return self.fc(self.avgpool(x).flatten(1))


class OriginalNeCONet18(_OriginalNeCONet):
    blocks_per_stage = (2, 2, 2, 2)


class OriginalNeCONet34(_OriginalNeCONet):
    blocks_per_stage = (3, 4, 6, 3)


def _original_neco_initial_state(num_classes, *, cifar, width_multiplier=1.0):
    # Sample the reference state without advancing the RNG for the comparison model.
    with torch.random.fork_rng(devices=[]):
        return OriginalNeCONet18(num_classes, cifar=cifar, width_multiplier=width_multiplier).state_dict()


def resnet18_original_init(num_classes, *, cifar=False):
    """Initialize the layers shared with DendriteNet10 from the same seeded state."""
    original_state = _original_neco_initial_state(num_classes, cifar=cifar)
    model = standard_resnet18(num_classes, cifar=cifar)
    state = model.state_dict()
    state.update({name: value for name, value in original_state.items() if name in state})
    model.load_state_dict(state, strict=True)
    return model


def neco_resnet18_original_init(
    num_classes, *, cifar=False, dendrite_leaky_relu=False, block_relu=False, width_multiplier=1.0,
):
    """Use DendriteNet10's initial weights in the replacement backbone."""
    initial_state = _original_neco_initial_state(num_classes, cifar=cifar, width_multiplier=width_multiplier)
    model = neco_resnet18(num_classes, cifar=cifar, block_relu=block_relu, width_multiplier=width_multiplier)
    model.load_state_dict(initial_state, strict=True)
    if dendrite_leaky_relu:
        for module in model.modules():
            if isinstance(module, NeCOConv2d):
                module.dendrite_act = nn.LeakyReLU(negative_slope=0.1, inplace=True)
    return model


def neco_resnet18_original_init_no_synapse_relu(num_classes, *, cifar=False, block_relu=False, width_multiplier=1.0):
    """Remove the synaptic ReLU from the dendritic Leaky ReLU variant."""
    model = neco_resnet18_original_init(
        num_classes, cifar=cifar, dendrite_leaky_relu=True, block_relu=block_relu, width_multiplier=width_multiplier
    )
    for module in model.modules():
        if isinstance(module, NeCOConv2d):
            module.synapse_act = nn.Identity()
    return model


def neco_resnet18_original_init_linear_dendrites(
    num_classes, *, cifar=False, disable_soma_gate=False, trainable_soma_theta=True,
    softmax_soma_gate=False, block_relu=False, width_multiplier=1.0,
):
    """Keep both projections and spatial integration linear, with optional somatic gating."""
    model = neco_resnet18_original_init_no_synapse_relu(
        num_classes, cifar=cifar, block_relu=block_relu, width_multiplier=width_multiplier
    )
    for module in model.modules():
        if isinstance(module, NeCOConv2d):
            module.dendrite_act = nn.Identity()
            module.disable_soma_gate = disable_soma_gate
            module.soma_theta.requires_grad_(trainable_soma_theta)
            if softmax_soma_gate:
                module.soma_gate = nn.Softmax(dim=1)
    return model


def neco_resnet18_original_init_linear_dendrites_no_spatial(num_classes, *, cifar=False):
    """Remove spatial integration while retaining both projections and somatic gating."""
    model = neco_resnet18_original_init_linear_dendrites(num_classes, cifar=cifar)
    for module in model.modules():
        if isinstance(module, NeCOConv2d):
            # Preserve downsampling by sampling the second projection at the original stride.
            module.neuron_synapse_weight.stride = module.dendrite_spatial.stride
            module.dendrite_spatial = nn.Identity()
    return model


def neco_resnet18_original_init_linear_dendrites_early_depthwise(num_classes, *, cifar=False):
    """Encode spatial inputs in stages 1 and 2, then use channel-only projections."""
    model = neco_resnet18_original_init_linear_dendrites_no_spatial(num_classes, cifar=cifar)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for stage in (model.layer1, model.layer2):
            for module in stage.modules():
                if isinstance(module, NeCOConv2d):
                    first = module.synapse_proj
                    second = module.neuron_synapse_weight
                    projection = nn.Conv2d(
                        first.in_channels, first.out_channels, 3, stride=second.stride, padding=1,
                        groups=first.in_channels, bias=first.bias is not None,
                        device=first.weight.device, dtype=first.weight.dtype,
                    )
                    if first.bias is not None:
                        projection.bias.copy_(first.bias)
                    module.synapse_proj = projection
                    # Downsampling now occurs during the spatial projection.
                    second.stride = (1, 1)
    return model


def neco_resnet18_original_init_compact_soma(num_classes, *, cifar=False):
    """Use four dendrites per soma with early spatial and late channel-only synaptic projections."""
    model = neco_resnet18_original_init_linear_dendrites_early_depthwise(num_classes, cifar=cifar)
    with torch.random.fork_rng(devices=[]):
        for block in model.modules():
            if isinstance(block, BasicBlock):
                block.conv1 = CompactNeCOConv2d(block.conv1)
                block.conv2 = CompactNeCOConv2d(block.conv2)
    return model


def neco_resnet18_original_init_linear_dendrites_fused(
    num_classes, *, cifar=False, trainable_soma_theta=True, synaptic_softsign=False, synaptic_alpha_init=1.0,
    width_multiplier=1.0,
):
    """Train one channel projection from the baseline's composed initial weights."""
    model = neco_resnet18_original_init_linear_dendrites(
        num_classes, cifar=cifar, trainable_soma_theta=trainable_soma_theta, width_multiplier=width_multiplier
    )
    return _fuse_neco_projections(model, synaptic_softsign=synaptic_softsign, synaptic_alpha_init=synaptic_alpha_init)


def _fuse_neco_projections(model, *, synaptic_softsign=False, synaptic_alpha_init=1.0):
    # Allocating the new convolutions should not change the RNG state after model construction.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for module in model.modules():
            if isinstance(module, NeCOConv2d):
                first = module.synapse_proj
                second = module.neuron_synapse_weight
                first_weights = first.weight[:, :, 0, 0]
                second_weights = second.weight[:, :, 0, 0]
                projection = nn.Conv2d(first.in_channels, second.out_channels, 1, bias=True,
                                       device=first.weight.device, dtype=first.weight.dtype)
                projection.weight[:, :, 0, 0].copy_(second_weights @ first_weights)
                projection.bias.copy_(second_weights @ first.bias)
                if second.bias is not None:
                    projection.bias.add_(second.bias)
                module.synapse_proj = nn.Identity()
                module.neuron_synapse_weight = projection
                if synaptic_softsign:
                    module.synapse_act = LearnableSoftsign(
                        projection.in_channels, alpha_init=synaptic_alpha_init,
                        device=projection.weight.device, dtype=projection.weight.dtype,
                    )
    return model


def _fuse_linear_dendrites(model):
    for module in model.modules():
        if isinstance(module, NeCOConv2d):
            module.synapse_act = nn.Identity()
            module.dendrite_act = nn.Identity()
    return _fuse_neco_projections(model)


def neco_resnet34_original_init_linear_dendrites_fused(num_classes, *, cifar=False, width_multiplier=1.0):
    """Apply the fused NeCO design to all 32 residual-branch convolutions."""
    model = OriginalNeCONet34(num_classes, cifar=cifar, width_multiplier=width_multiplier)
    return _fuse_linear_dendrites(model)


def neco_cifar_resnet20_fused(num_classes, *, cifar=False, width_multiplier=1.0):
    """Use fused NeCO operators throughout the nine CIFAR residual blocks."""
    model = CifarResNet20(num_classes, block=_OriginalNeCOBlock, width_multiplier=width_multiplier)
    return _fuse_linear_dendrites(model)


def neco_resnet18_original_init_linear_dendrites_fused_local_membrane(num_classes, *, cifar=False, optimized=False):
    """Add zero-initialized local membrane modulation to the fused reference."""
    model = neco_resnet18_original_init_linear_dendrites_fused(num_classes, cifar=cifar)
    spatial_layer = OptimizedLocalMembraneSpatialConv2d if optimized else LocalMembraneSpatialConv2d
    for module in model.modules():
        if isinstance(module, NeCOConv2d):
            module.dendrite_spatial = spatial_layer(module.dendrite_spatial)
    return model


def neco_resnet18_original_init_linear_dendrites_fused_local_membrane_sum(num_classes, *, cifar=False, optimized=False):
    """Use one membrane scale per channel instead of independent neighbor weights."""
    model = neco_resnet18_original_init_linear_dendrites_fused(num_classes, cifar=cifar)
    spatial_layer = OptimizedSummedLocalMembraneSpatialConv2d if optimized else SummedLocalMembraneSpatialConv2d
    for module in model.modules():
        if isinstance(module, NeCOConv2d):
            module.dendrite_spatial = spatial_layer(module.dendrite_spatial)
    return model


def neco_resnet18_original_init_linear_dendrites_fused_temporal(num_classes, *, cifar=False):
    """Add a row-major membrane scan to the fused reference's spatial integration."""
    model = neco_resnet18_original_init_linear_dendrites_fused(num_classes, cifar=cifar)
    for module in model.modules():
        if isinstance(module, NeCOConv2d):
            module.dendrite_spatial = TemporalIntegrationSpatialConv2d(module.dendrite_spatial)
    return model


def neco_resnet18_original_init_linear_dendrites_fused_local_background(num_classes, *, cifar=False):
    """Add zero-initialized relative background modulation within each existing spatial window."""
    model = neco_resnet18_original_init_linear_dendrites_fused(num_classes, cifar=cifar)
    for module in model.modules():
        if isinstance(module, NeCOConv2d):
            module.dendrite_spatial = LocalBackgroundSpatialConv2d(module.dendrite_spatial)
    return model


def _spatial_conv(channels, stride):
    return nn.Conv2d(channels, channels, 3, stride=stride, padding=1, groups=channels, bias=False)


def _mobile_unit(inputs, outputs, stride, operator, hidden_ratio):
    if operator == "conv":
        transform = (
            _spatial_conv(inputs, stride),
            nn.BatchNorm2d(inputs),
            nn.ReLU(inplace=True),
            nn.Conv2d(inputs, outputs, 1, bias=False),
        )
    elif operator == "bsconv-u":
        transform = (nn.Conv2d(inputs, outputs, 1, bias=False), _spatial_conv(outputs, stride))
    elif operator == "neco":
        transform = (NeCOConv2d(inputs, outputs, 3, stride=stride, padding=1, hidden_ratio=hidden_ratio),)
    else:
        raise ValueError(f"Unsupported MobileNetV1 operator: {operator}")
    return nn.Sequential(*transform, nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))


def mobilenet_v1(num_classes, *, cifar=False, operator="conv", hidden_ratio=0.5):
    """Build the width-1.0 MobileNetV1 unit comparison."""
    stem = nn.Sequential(
        nn.BatchNorm2d(3),
        nn.Conv2d(3, 32, 3, stride=1 if cifar else 2, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
    )
    stages = ((64,), (128, 128), (256, 256), (512,) * 6, (1024, 1024))
    strides = (1, 1, 2, 2, 2) if cifar else (1, 2, 2, 2, 2)
    units = []
    inputs = 32
    for stride, channels in zip(strides, stages):
        for index, outputs in enumerate(channels):
            units.append(_mobile_unit(inputs, outputs, stride if index == 0 else 1, operator, hidden_ratio))
            inputs = outputs
    return nn.Sequential(
        stem, nn.Sequential(*units), nn.AdaptiveAvgPool2d(1),
        nn.Conv2d(inputs, num_classes, 1), nn.Flatten(1),
    )


@dataclass(frozen=True)
class ModelSpec:
    build: Callable[..., nn.Module]
    benchmark: bool = False


# Factories accept the class count and the stem choice from the dataset spec.
MODELS = {
    "cifar-resnet20": ModelSpec(cifar_resnet20),
    "neco-cifar-resnet20-fused": ModelSpec(neco_cifar_resnet20_fused),
    "neco-cifar-resnet20-fused-width1.5": ModelSpec(partial(neco_cifar_resnet20_fused, width_multiplier=1.5)),
    "neco-cifar-resnet20-fused-width2": ModelSpec(partial(neco_cifar_resnet20_fused, width_multiplier=2.0)),
    "neco-cifar-resnet20-fused-width2.7": ModelSpec(partial(neco_cifar_resnet20_fused, width_multiplier=2.7)),
    "resnet18": ModelSpec(standard_resnet18),
    "resnet34": ModelSpec(standard_resnet34),
    "neco-resnet34-original-init-linear-dendrites-fused": ModelSpec(
        neco_resnet34_original_init_linear_dendrites_fused
    ),
    "neco-resnet34-original-init-linear-dendrites-fused-width1.5": ModelSpec(
        partial(neco_resnet34_original_init_linear_dendrites_fused, width_multiplier=1.5)
    ),
    "neco-resnet34-original-init-linear-dendrites-fused-width2": ModelSpec(
        partial(neco_resnet34_original_init_linear_dendrites_fused, width_multiplier=2.0)
    ),
    "resnet18-original-init": ModelSpec(resnet18_original_init),
    "bsconv-u-resnet18": ModelSpec(official_bsconv_u_resnet18),
    "neco-resnet18": ModelSpec(neco_resnet18),
    "neco-resnet18-no-block-relu": ModelSpec(partial(neco_resnet18, block_relu=False)),
    "neco-resnet18-original-init": ModelSpec(neco_resnet18_original_init),
    "neco-resnet18-original-init-dendrite-leaky-relu": ModelSpec(
        partial(neco_resnet18_original_init, dendrite_leaky_relu=True)
    ),
    "neco-resnet18-original-init-no-synapse-relu": ModelSpec(neco_resnet18_original_init_no_synapse_relu),
    "neco-resnet18-original-init-linear-dendrites": ModelSpec(neco_resnet18_original_init_linear_dendrites),
    "neco-resnet18-original-init-linear-dendrites-no-spatial": ModelSpec(
        neco_resnet18_original_init_linear_dendrites_no_spatial
    ),
    "neco-resnet18-original-init-linear-dendrites-early-depthwise": ModelSpec(
        neco_resnet18_original_init_linear_dendrites_early_depthwise
    ),
    "neco-resnet18-original-init-compact-soma": ModelSpec(neco_resnet18_original_init_compact_soma),
    "neco-resnet18-original-init-linear-dendrites-no-gate": ModelSpec(
        partial(neco_resnet18_original_init_linear_dendrites, disable_soma_gate=True)
    ),
    "neco-resnet18-original-init-linear-dendrites-silu": ModelSpec(
        partial(neco_resnet18_original_init_linear_dendrites, trainable_soma_theta=False)
    ),
    "neco-resnet18-original-init-linear-dendrites-softmax": ModelSpec(
        partial(neco_resnet18_original_init_linear_dendrites, softmax_soma_gate=True)
    ),
    "neco-resnet18-original-init-linear-dendrites-softmax-block-relu": ModelSpec(
        partial(neco_resnet18_original_init_linear_dendrites, softmax_soma_gate=True, block_relu=True)
    ),
    "neco-resnet18-original-init-linear-dendrites-fused": ModelSpec(
        neco_resnet18_original_init_linear_dendrites_fused
    ),
    "neco-resnet18-original-init-linear-dendrites-fused-width1.5": ModelSpec(
        partial(neco_resnet18_original_init_linear_dendrites_fused, width_multiplier=1.5)
    ),
    "neco-resnet18-original-init-linear-dendrites-fused-width2": ModelSpec(
        partial(neco_resnet18_original_init_linear_dendrites_fused, width_multiplier=2.0)
    ),
    "neco-resnet18-original-init-linear-dendrites-fused-silu": ModelSpec(
        partial(neco_resnet18_original_init_linear_dendrites_fused, trainable_soma_theta=False)
    ),
    "neco-resnet18-original-init-linear-dendrites-fused-softsign": ModelSpec(
        partial(neco_resnet18_original_init_linear_dendrites_fused, synaptic_softsign=True)
    ),
    "neco-resnet18-original-init-linear-dendrites-fused-softsign-alpha001": ModelSpec(
        partial(neco_resnet18_original_init_linear_dendrites_fused, synaptic_softsign=True, synaptic_alpha_init=0.01)
    ),
    "neco-resnet18-original-init-linear-dendrites-fused-local-membrane": ModelSpec(
        neco_resnet18_original_init_linear_dendrites_fused_local_membrane
    ),
    "neco-resnet18-original-init-linear-dendrites-fused-local-membrane-optimized": ModelSpec(
        partial(neco_resnet18_original_init_linear_dendrites_fused_local_membrane, optimized=True)
    ),
    "neco-resnet18-original-init-linear-dendrites-fused-local-membrane-sum": ModelSpec(
        neco_resnet18_original_init_linear_dendrites_fused_local_membrane_sum
    ),
    "neco-resnet18-original-init-linear-dendrites-fused-local-membrane-sum-optimized": ModelSpec(
        partial(neco_resnet18_original_init_linear_dendrites_fused_local_membrane_sum, optimized=True)
    ),
    "neco-resnet18-original-init-linear-dendrites-fused-temporal": ModelSpec(
        neco_resnet18_original_init_linear_dendrites_fused_temporal
    ),
    "neco-resnet18-original-init-linear-dendrites-fused-local-background": ModelSpec(
        neco_resnet18_original_init_linear_dendrites_fused_local_background
    ),
    "relu-gate": ModelSpec(partial(OriginalNeCONet18, activation="relu")),
    "relu-no-gate": ModelSpec(partial(OriginalNeCONet18, activation="relu", disable_soma_gate=True)),
    "sigmoid-gate": ModelSpec(partial(OriginalNeCONet18, activation="sigmoid")),
    "sigmoid-no-gate": ModelSpec(partial(OriginalNeCONet18, activation="sigmoid", disable_soma_gate=True)),
    "mobilenetv1": ModelSpec(mobilenet_v1, benchmark=True),
    "bsconv-u-mobilenetv1": ModelSpec(partial(mobilenet_v1, operator="bsconv-u"), benchmark=True),
    "neco-mobilenetv1": ModelSpec(partial(mobilenet_v1, operator="neco"), benchmark=True),
}
