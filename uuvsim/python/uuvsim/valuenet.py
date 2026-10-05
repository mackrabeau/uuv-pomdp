"""PyTorch side of the learned leaf evaluator V_theta(pi).

Architecture (must match ValueNet::forward in core/src/evaluator.cpp):
    3x3 convs with dilations 1, 2, 4, 8 ("same" zero padding, ReLU)
    -> 1x1 conv, ReLU -> 1x1 conv to one channel
    -> SUM over all cells.
Fully convolutional + sum pooling: the same weights evaluate any grid size,
and the value grows with the amount of map left to explore. Receptive field
of the dilated stack is 31 cells.

Weights file ("UUVN" v1, little-endian):
    magic[4] | int32 version | int32 in_channels | int32 num_layers |
    float32 out_scale | float32 out_bias |
    per layer: int32 cin, cout, k, dil, relu | float32 w[cout*cin*k*k] | float32 b[cout]
"""

from __future__ import annotations

import struct

import torch
import torch.nn as nn

from . import FEATURE_CHANNELS


class ValueCNN(nn.Module):
    def __init__(self, channels: int = 16, dilations=(1, 2, 4, 8), out_scale: float = 1.0):
        super().__init__()
        layers = []
        cin = FEATURE_CHANNELS
        for d in dilations:
            layers.append(nn.Conv2d(cin, channels, 3, padding=d, dilation=d))
            cin = channels
        self.trunk = nn.ModuleList(layers)
        self.head1 = nn.Conv2d(channels, channels, 1)
        self.head2 = nn.Conv2d(channels, 1, 1)
        self.out_scale = out_scale
        self.channels = channels
        self.dilations = tuple(dilations)

    def forward(self, x):  # x: (B, C, n, n) -> (B,)
        for conv in self.trunk:
            x = torch.relu(conv(x))
        x = torch.relu(self.head1(x))
        x = self.head2(x)
        return self.out_scale * x.sum(dim=(1, 2, 3))

    def layer_specs(self):
        for conv in self.trunk:
            yield conv, conv.dilation[0], True
        yield self.head1, 1, True
        yield self.head2, 1, False


def export(model: ValueCNN, path: str):
    model = model.cpu()
    specs = list(model.layer_specs())
    with open(path, "wb") as f:
        f.write(b"UUVN")
        f.write(struct.pack("<iii", 1, FEATURE_CHANNELS, len(specs)))
        f.write(struct.pack("<ff", float(model.out_scale), 0.0))
        for conv, dil, relu in specs:
            w = conv.weight.detach().float().contiguous()
            cout, cin, k, _ = w.shape
            f.write(struct.pack("<iiiii", cin, cout, k, dil, int(relu)))
            f.write(w.numpy().astype("<f4").tobytes())
            f.write(conv.bias.detach().float().numpy().astype("<f4").tobytes())


def d4(x: torch.Tensor, k: int) -> torch.Tensor:
    """One of the 8 symmetries of the square on the last two dims (k in 0..7)."""
    if k >= 4:
        x = x.flip(-1)
    return torch.rot90(x, k % 4, dims=(-2, -1))
