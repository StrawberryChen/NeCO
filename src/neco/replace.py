"""Replace selected dense convolutions while keeping the backbone's forward code."""

from collections import Counter

from torch import nn

from .layers import NeCOConv2d


def replace_conv2d(model, paths, *, hidden_ratio=2.0, activation="relu", disable_soma_gate=False):
    """Replace the named nn.Conv2d layers in place and return their module paths.

    The replacements use fresh NeCO weights. Call before constructing the optimizer.
    Paths are dotted names such as layer2.0.conv1 from model.named_modules().
    """
    paths = (paths,) if isinstance(paths, str) else tuple(paths)
    if not paths or any(not path for path in paths) or len(set(paths)) != len(paths):
        raise ValueError("Provide one or more unique, nonempty convolution paths")

    modules = dict(model.named_modules(remove_duplicate=False))
    references = Counter(id(module) for module in modules.values())
    targets = []
    for path in paths:
        conv = modules.get(path)
        if type(conv) is not nn.Conv2d or conv.groups != 1:
            raise ValueError(f"{path!r} must identify a dense nn.Conv2d (groups=1)")
        if references[id(conv)] > 1:
            raise ValueError(f"{path!r} is shared by multiple paths")
        parent_path, _, name = path.rpartition(".")
        while parent_path:
            if isinstance(modules[parent_path], NeCOConv2d):
                raise ValueError(f"{path!r} is already inside a NeCO operator")
            parent_path = parent_path.rpartition(".")[0]
        targets.append((modules[path.rpartition(".")[0]], name, conv))

    replacements = []
    for parent, name, conv in targets:
        replacement = NeCOConv2d(
            conv.in_channels, conv.out_channels, conv.kernel_size, stride=conv.stride, padding=conv.padding,
            dilation=conv.dilation, padding_mode=conv.padding_mode, bias=conv.bias is not None,
            hidden_ratio=hidden_ratio, activation=activation, disable_soma_gate=disable_soma_gate,
        ).to(device=conv.weight.device, dtype=conv.weight.dtype)
        replacement.train(conv.training)
        replacement.requires_grad_(conv.weight.requires_grad)
        if conv.bias is not None:
            replacement.neuron_synapse_weight.bias.requires_grad_(conv.bias.requires_grad)
        replacements.append((parent, name, replacement))

    for parent, name, replacement in replacements:
        setattr(parent, name, replacement)
    return paths
