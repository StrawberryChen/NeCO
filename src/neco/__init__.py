"""NeCO operators and explicit convolution replacement for PyTorch."""

from .layers import NeCOConv2d
from .replace import replace_conv2d

__all__ = ["NeCOConv2d", "replace_conv2d"]
