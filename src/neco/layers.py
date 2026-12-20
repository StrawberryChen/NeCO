"""The NeCO operator from DendriteNet10."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LearnableSoftsign(nn.Module):
    """Apply signed saturation with an independent positive scale per channel."""

    def __init__(self, channels, *, alpha_init=1.0, device=None, dtype=None):
        super().__init__()
        if not math.isfinite(alpha_init) or alpha_init <= 0:
            raise ValueError("alpha_init must be finite and positive")
        self.log_alpha = nn.Parameter(torch.full((channels,), math.log(alpha_init), device=device, dtype=dtype))

    def forward(self, x):
        alpha = self.log_alpha.exp().view(1, -1, 1, 1)
        return x / (1 + alpha * x.abs())


class _DepthwiseSpatialIntegration(nn.Module):
    def __init__(self, reference):
        super().__init__()
        if reference.groups != reference.in_channels or reference.in_channels != reference.out_channels:
            raise ValueError("Spatial integration requires a depthwise convolution")
        if reference.padding_mode != "zeros":
            raise ValueError("Spatial integration requires zero padding")
        self.in_channels = reference.in_channels
        self.out_channels = reference.out_channels
        self.groups = reference.groups
        self.kernel_size = reference.kernel_size
        self.stride = reference.stride
        self.padding = reference.padding
        self.dilation = reference.dilation
        self.padding_mode = reference.padding_mode
        self.weight = reference.weight
        self.bias = reference.bias

    def neighborhood_views(self, x):
        kh, kw = self.kernel_size
        dh, dw = self.dilation
        ph, pw = self.padding
        sh, sw = self.stride
        # Tensor.unfold produces overlapping views instead of an im2col buffer.
        patches = F.pad(x, (pw, pw, ph, ph)).permute(0, 2, 3, 1)
        patches = patches.unfold(1, (kh - 1) * dh + 1, sh).unfold(2, (kw - 1) * dw + 1, sw)
        return patches[..., ::dh, ::dw]

    def neighborhood_sum(self, x, patches):
        if self.dilation == (1, 1) and all(pad <= size // 2 for pad, size in zip(self.padding, self.kernel_size)):
            # A divisor of one turns average pooling into a neighborhood sum.
            total = F.avg_pool2d(x, self.kernel_size, self.stride, self.padding, divisor_override=1)
            return total.permute(0, 2, 3, 1)[..., None, None]
        return patches.sum(dim=(-2, -1), keepdim=True)

    def integrate_patches(self, patches, bias):
        patches = patches.flatten(3).permute(0, 3, 1, 2)
        weight = self.weight.reshape(self.out_channels, math.prod(self.kernel_size), 1, 1)
        return F.conv2d(patches, weight, bias, groups=self.groups)

    def integrate_gated_patches(self, patches, gates, bias):
        return self.integrate_patches(gates * patches, bias)


class LocalMembraneSpatialConv2d(_DepthwiseSpatialIntegration):
    """Modulate each neighborhood response using its shared local membrane state."""

    def __init__(self, reference):
        super().__init__(reference)
        self.membrane_weight = nn.Parameter(torch.zeros_like(reference.weight))
        self.membrane_theta = nn.Parameter(reference.weight.new_zeros((self.out_channels, math.prod(self.kernel_size))))

    def forward(self, x):
        integrated = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        membrane = F.conv2d(x, self.membrane_weight, None, self.stride, self.padding, self.dilation, self.groups)
        patches = F.unfold(x, self.kernel_size, self.dilation, self.padding, self.stride)
        patches = patches.reshape(x.shape[0], self.out_channels, math.prod(self.kernel_size), -1)
        threshold = self.membrane_theta.to(dtype=membrane.dtype).view(1, self.out_channels, -1, 1)
        # tanh(z / 2) equals 2 * sigmoid(z) - 1. Adding only the change
        # to the original convolution makes zero initialization an exact identity.
        modulation = torch.tanh((membrane.flatten(2).unsqueeze(2) - threshold) / 2)
        correction = torch.einsum("bckl,ck->bcl", patches * modulation, self.weight.flatten(1))
        return integrated + correction.reshape_as(integrated)


class OptimizedLocalMembraneSpatialConv2d(LocalMembraneSpatialConv2d):
    """Integrate gated neighborhood views directly, without a separate correction convolution."""

    def forward(self, x):
        membrane = F.conv2d(x, self.membrane_weight, None, self.stride, self.padding, self.dilation, self.groups)
        kh, kw = self.kernel_size
        patches = self.neighborhood_views(x)
        threshold = self.membrane_theta.to(dtype=membrane.dtype).view(1, 1, 1, self.out_channels, kh, kw)
        local_state = membrane.permute(0, 2, 3, 1)[..., None, None]
        gates = 1 + torch.tanh((local_state - threshold) / 2)
        return self.integrate_gated_patches(patches, gates, self.bias)


class SummedLocalMembraneSpatialConv2d(_DepthwiseSpatialIntegration):
    """Calculate the local membrane state from an unweighted neighborhood sum."""

    def __init__(self, reference):
        super().__init__(reference)
        self.membrane_scale = nn.Parameter(reference.weight.new_zeros(self.out_channels))
        self.membrane_theta = nn.Parameter(reference.weight.new_zeros((self.out_channels, math.prod(self.kernel_size))))

    def membrane_modulation(self, neighborhood_sum):
        kh, kw = self.kernel_size
        scale = self.membrane_scale.to(dtype=neighborhood_sum.dtype).view(1, 1, 1, -1, 1, 1)
        membrane = neighborhood_sum * scale
        threshold = self.membrane_theta.to(dtype=membrane.dtype).view(1, 1, 1, self.out_channels, kh, kw)
        return torch.tanh((membrane - threshold) / 2)

    def forward(self, x):
        integrated = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        patches = self.neighborhood_views(x.to(dtype=integrated.dtype))
        modulation = self.membrane_modulation(patches.sum(dim=(-2, -1), keepdim=True))
        # The zero-initialized correction preserves the reference output exactly.
        return integrated + self.integrate_gated_patches(patches, modulation, None)


class OptimizedSummedLocalMembraneSpatialConv2d(SummedLocalMembraneSpatialConv2d):
    """Use sum pooling for membrane dynamics and one gated spatial reduction."""

    def forward(self, x):
        patches = self.neighborhood_views(x)
        gates = 1 + self.membrane_modulation(self.neighborhood_sum(x, patches))
        return self.integrate_gated_patches(patches, gates, self.bias)


class LocalBackgroundSpatialConv2d(_DepthwiseSpatialIntegration):
    """Adjust each response relative to the other positions in its own spatial window."""

    def __init__(self, reference):
        super().__init__(reference)
        self.positions = math.prod(self.kernel_size)
        if self.positions < 2:
            raise ValueError("Local background modulation requires at least two spatial positions")
        self.gamma = nn.Parameter(reference.weight.new_zeros(self.out_channels))

    def forward(self, x):
        integrated = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        x = x.to(dtype=integrated.dtype)
        patches = self.neighborhood_views(x)
        total = self.neighborhood_sum(x, patches)
        deviation = (self.positions * patches - total) / (self.positions - 1)
        # The signed asymmetric response is log(2) - softplus(-deviation), with beta fixed to one.
        adjustment = math.log(2) - F.softplus(-deviation)
        correction = self.integrate_patches(adjustment, None)
        # Gamma is common to the entire channel, so it can be applied after the linear reduction.
        gamma = self.gamma.to(dtype=correction.dtype).view(1, -1, 1, 1)
        return integrated + gamma * correction


class TemporalIntegrationSpatialConv2d(nn.Module):
    """Scan each spatial neighborhood with a leaky, channel-specific membrane state."""

    def __init__(self, reference):
        super().__init__()
        if reference.groups != reference.in_channels or reference.in_channels != reference.out_channels:
            raise ValueError("Temporal integration requires a depthwise convolution")
        if reference.padding_mode != "zeros":
            raise ValueError("Temporal integration requires zero padding")
        self.in_channels = reference.in_channels
        self.out_channels = reference.out_channels
        self.groups = reference.groups
        self.kernel_size = reference.kernel_size
        self.stride = reference.stride
        self.padding = reference.padding
        self.dilation = reference.dilation
        self.padding_mode = reference.padding_mode
        self.weight = reference.weight
        self.bias = reference.bias
        self.decay_logit = nn.Parameter(reference.weight.new_zeros(self.out_channels))
        self.input_scale = nn.Parameter(reference.weight.new_zeros(self.out_channels))
        self.membrane_theta = nn.Parameter(reference.weight.new_zeros(self.out_channels))

    def forward(self, x):
        integrated = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        kh, kw = self.kernel_size
        dh, dw = self.dilation
        ph, pw = self.padding
        sh, sw = self.stride
        patches = F.pad(x.to(dtype=integrated.dtype), (pw, pw, ph, ph))
        patches = patches.unfold(2, (kh - 1) * dh + 1, sh).unfold(3, (kw - 1) * dw + 1, sw)
        patches = patches[..., ::dh, ::dw]

        decay = self.decay_logit.sigmoid().to(dtype=integrated.dtype).view(1, -1, 1, 1)
        input_scale = self.input_scale.to(dtype=integrated.dtype).view(1, -1, 1, 1)
        threshold = self.membrane_theta.to(dtype=integrated.dtype).view(1, -1, 1, 1)
        weights = self.weight.to(dtype=integrated.dtype)
        membrane = torch.zeros_like(integrated)
        correction = torch.zeros_like(integrated)
        # Each output window starts at zero, scanning left to right, top to bottom.
        for row in range(kh):
            for col in range(kw):
                response = patches[..., row, col]
                membrane = decay * membrane + input_scale * response
                modulation = torch.tanh((membrane - threshold) / 2)
                weight = weights[:, 0, row, col].view(1, -1, 1, 1)
                correction = torch.addcmul(correction, response * weight, modulation)
        # The correction is exactly zero at initialization, preserving the reference output.
        return integrated + correction


class NeCOConv2d(nn.Module):
    """Map synaptic responses to dendrites, integrate, then apply somatic gating."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        bias=False,
        hidden_ratio=2.0,
        activation="relu",
        soma_gate_scale=1.0,
        disable_soma_gate=False,
        padding_mode="zeros",
    ):
        super().__init__()
        if not math.isfinite(hidden_ratio) or hidden_ratio <= 0 or in_channels * hidden_ratio < 1:
            raise ValueError("hidden_ratio must produce at least one synaptic channel")
        activations = {"relu": nn.ReLU(inplace=True), "gelu": nn.GELU(), "sigmoid": nn.Sigmoid()}
        if activation not in activations:
            raise ValueError(f"Unsupported activation: {activation}")

        hidden_channels = int(in_channels * hidden_ratio)
        self.synapse_proj = nn.Conv2d(in_channels, hidden_channels, 1, bias=True)
        self.synapse_act = activations[activation]
        self.dendrite_act = None
        self.neuron_synapse_weight = nn.Conv2d(hidden_channels, out_channels, 1, bias=bias)
        self.dendrite_spatial = nn.Conv2d(
            out_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation,
            groups=out_channels, bias=False, padding_mode=padding_mode,
        )
        self.soma_theta = nn.Parameter(torch.zeros(out_channels))
        self.soma_gate_scale = soma_gate_scale
        self.soma_gate = nn.Sigmoid()
        self.disable_soma_gate = disable_soma_gate

    def forward(self, x):
        synaptic = self.synapse_act(self.synapse_proj(x))
        dendrite_act = self.synapse_act if self.dendrite_act is None else self.dendrite_act
        dendrites = dendrite_act(self.neuron_synapse_weight(synaptic))
        integrated = self.dendrite_spatial(dendrites)
        if self.disable_soma_gate:
            return integrated
        threshold = self.soma_theta.view(1, -1, 1, 1)
        gate = self.soma_gate(self.soma_gate_scale * (integrated - threshold))
        return gate * integrated


class CompactNeCOConv2d(nn.Module):
    """Construct synaptic responses, integrate distinct dendrites, then integrate at each soma."""

    def __init__(self, reference, dendrites_per_soma=4):
        super().__init__()
        self.synapse_proj = reference.synapse_proj
        projection = reference.neuron_synapse_weight
        synapses = projection.in_channels
        somata = projection.out_channels
        factory_kwargs = dict(device=projection.weight.device, dtype=projection.weight.dtype)
        self.dendrites_per_soma = dendrites_per_soma
        self.synapse_log_alpha = nn.Parameter(torch.zeros(synapses, **factory_kwargs))
        self.dendrite_projection = nn.Conv2d(
            synapses, somata * dendrites_per_soma, 1, stride=projection.stride,
            groups=dendrites_per_soma, bias=False, **factory_kwargs,
        )
        self.soma_projection = nn.Conv2d(
            somata * dendrites_per_soma, somata, 1, groups=somata,
            bias=projection.bias is not None, **factory_kwargs,
        )
        self.soma_theta = reference.soma_theta
        self.soma_gate_scale = reference.soma_gate_scale
        self.soma_gate = reference.soma_gate

        # Split the original projection into four disjoint contributions per soma,
        # so the two new linear stages initially reproduce its effective weights.
        with torch.no_grad():
            weights = projection.weight.reshape(somata, dendrites_per_soma, synapses // dendrites_per_soma, 1, 1)
            weights = weights.transpose(0, 1).reshape_as(self.dendrite_projection.weight)
            self.dendrite_projection.weight.copy_(weights)
            self.soma_projection.weight.fill_(1)
            if projection.bias is not None:
                self.soma_projection.bias.copy_(projection.bias)

    def forward(self, x):
        synaptic = self.synapse_proj(x)
        alpha = self.synapse_log_alpha.exp().view(1, -1, 1, 1)
        synaptic = synaptic / (1 + alpha * synaptic.abs())
        dendrites = self.dendrite_projection(synaptic)
        # The dendritic convolution emits channels by synapse group; the somatic
        # convolution expects the branches of each soma to be adjacent instead.
        dendrites = dendrites.unflatten(1, (self.dendrites_per_soma, self.soma_projection.out_channels))
        dendrites = dendrites.transpose(1, 2).flatten(1, 2)
        integrated = self.soma_projection(dendrites)
        threshold = self.soma_theta.view(1, -1, 1, 1)
        gate = self.soma_gate(self.soma_gate_scale * (integrated - threshold))
        return gate * integrated
