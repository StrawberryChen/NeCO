"""The NeCO operator from DendriteNet10."""

import math

import torch
from torch import nn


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
