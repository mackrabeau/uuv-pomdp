"""PyTorch side of the learned leaf evaluator V_theta(pi) (trained by
scripts/train_value_gpu.py; must match ValueNet::forward in
core/src/evaluator.cpp).

ValueCNN2 ("UUVN" v2 file): a shared trunk of dilated 3x3 convs ("same" zero
padding, ReLU) and two heads, both summed over cells:
    V_R  identity  expected discounted cost without the mine-strike term
    V_C  softplus  expected discounted mine strikes (>= 0 per cell)
The planner scalarises them as V_R + w V_C (w = strike_mine or the CC-POMCP
multiplier lambda). Fully convolutional + sum pooling: the same weights
evaluate any grid size. (The C++ side still loads the older single-head v1
files; their Python trainer was removed.)
"""

from __future__ import annotations

import struct

import torch
import torch.nn as nn

from . import FEATURE_CHANNELS


class ValueCNN2(nn.Module):
    """Shared dilated trunk + heads (V_R identity, V_C softplus), sum pooled.

    Receptive field of the trunk: 1 + 2 * sum(dilations) (63 for 1..16)."""

    def __init__(self, channels: int = 32, dilations=(1, 2, 4, 8, 16), head_channels: int = 32,
                 r_scale: float = 1.0, c_scale: float = 0.01, c_bias_init: float = -3.0):
        super().__init__()
        self.trunk = nn.ModuleList()
        cin = FEATURE_CHANNELS
        for d in dilations:
            self.trunk.append(nn.Conv2d(cin, channels, 3, padding=d, dilation=d))
            cin = channels
        self.hr = nn.ModuleList([nn.Conv2d(channels, head_channels, 1), nn.Conv2d(head_channels, 1, 1)])
        self.hc = nn.ModuleList([nn.Conv2d(channels, head_channels, 1), nn.Conv2d(head_channels, 1, 1)])
        # V_C is small (expected discounted strikes, ~1e-3 per cell): start the
        # softplus head near zero instead of at softplus(0) = 0.69 per cell
        with torch.no_grad():
            self.hc[1].bias.fill_(c_bias_init)
        self.r_scale, self.c_scale = r_scale, c_scale
        self.channels, self.dilations, self.head_channels = channels, tuple(dilations), head_channels

    def config(self):
        return {"channels": self.channels, "dilations": list(self.dilations), "head_channels": self.head_channels,
                "r_scale": self.r_scale, "c_scale": self.c_scale}

    def receptive_field(self):
        return 1 + 2 * sum(self.dilations)

    @staticmethod
    def _head(layers, x):
        x = torch.relu(layers[0](x))
        return layers[1](x)

    def forward(self, x):  # x: (B, C, n, n) -> (V_R (B,), V_C (B,))
        for conv in self.trunk:
            x = torch.relu(conv(x))
        vr = self.r_scale * self._head(self.hr, x).sum(dim=(1, 2, 3))
        vc = self.c_scale * torch.nn.functional.softplus(self._head(self.hc, x)).sum(dim=(1, 2, 3))
        return vr, vc


def _write_layer(f, conv, dil, relu):
    w = conv.weight.detach().float().cpu().contiguous()
    cout, cin, k, _ = w.shape
    f.write(struct.pack("<iiiii", cin, cout, k, dil, int(relu)))
    f.write(w.numpy().astype("<f4").tobytes())
    f.write(conv.bias.detach().float().cpu().numpy().astype("<f4").tobytes())


def export_v2(model: ValueCNN2, path: str):
    """Write the v2 ("UUVN", version 2) file read by ValueNet::load."""
    with open(path, "wb") as f:
        f.write(b"UUVN")
        f.write(struct.pack("<iii", 2, FEATURE_CHANNELS, len(model.trunk)))
        for conv in model.trunk:
            _write_layer(f, conv, conv.dilation[0], True)
        f.write(struct.pack("<i", 2))
        for layers, transform, scale in ((model.hr, 0, model.r_scale), (model.hc, 1, model.c_scale)):
            f.write(struct.pack("<iffi", transform, float(scale), 0.0, len(layers)))
            _write_layer(f, layers[0], 1, True)
            _write_layer(f, layers[1], 1, False)


def d4(x: torch.Tensor, k: int) -> torch.Tensor:
    """One of the 8 symmetries of the square on the last two dims (k in 0..7)."""
    if k >= 4:
        x = x.flip(-1)
    return torch.rot90(x, k % 4, dims=(-2, -1))
