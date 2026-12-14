"""Windowed sequence models for scalar Kraken return forecasts."""

import torch
from torch import nn
from torch.nn import functional as F

from ..bin import BiN
from ..model import MLP
from .data import FEATURES


class CausalConv(nn.Conv1d):
    def forward(self, x):
        padding = self.dilation[0] * (self.kernel_size[0] - 1)
        return super().forward(F.pad(x, (padding, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, width, kernel, dilation, dropout=0.0):
        super().__init__()
        self.dropout = dropout
        self.convolutions = nn.Sequential(
            CausalConv(width, width, kernel, dilation=dilation), nn.ReLU(),
            CausalConv(width, width, kernel, dilation=dilation),
        )

    def forward(self, x):
        out = self.convolutions(x)
        if self.dropout > 0:
            out = F.dropout(out, p=self.dropout, training=self.training)
        return F.relu(x + out)


class TemporalConvNet(nn.Module):
    def __init__(self, width, layers, kernel, input_dim=len(FEATURES), dropout=0.0):
        super().__init__()
        self.dropout = dropout
        self.project = nn.Conv1d(input_dim, width, 1)
        self.blocks = nn.Sequential(*(TemporalBlock(width, kernel, 2**i, dropout=dropout) for i in range(layers)))
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        x = self.blocks(self.project(x.transpose(1, 2)))
        feat = x[:, :, -1]
        if self.dropout > 0:
            feat = F.dropout(feat, p=self.dropout, training=self.training)
        return self.head(feat)


class WindowGRU(nn.Module):
    def __init__(self, width, layers, input_dim=len(FEATURES), dropout=0.0):
        super().__init__()
        self.dropout = dropout
        self.recurrent = nn.GRU(input_dim, width, num_layers=layers, batch_first=True,
                                dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        _, hidden = self.recurrent(x)
        feat = hidden[-1]
        if self.dropout > 0:
            feat = F.dropout(feat, p=self.dropout, training=self.training)
        return self.head(feat)


class AttentionBlock(nn.Module):
    def __init__(self, width, heads, output, dropout=0.0):
        super().__init__()
        self.dropout = dropout
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.feedforward = MLP(width, 4 * width, output)
        self.preserve_width = width == output

    def forward(self, x):
        attended, _ = self.attention(x, x, x, need_weights=False)
        mixed = self.feedforward(self.norm(x + attended))
        if self.dropout > 0:
            mixed = F.dropout(mixed, p=self.dropout, training=self.training)
        return x + mixed if self.preserve_width else mixed


class DualAxisTLOB(nn.Module):
    """Compact TLOB variant with standard multi-head attention on both axes."""

    def __init__(self, history, width, layers, heads, input_dim=len(FEATURES), dropout=0.0):
        super().__init__()
        self.dropout = dropout
        self.norm = BiN(input_dim, history, feature_std_floor=1e-4)
        self.project = nn.Linear(input_dim, width)
        self.positions = nn.Parameter(torch.empty(1, history, width))
        nn.init.normal_(self.positions, std=0.02)
        self.temporal = nn.ModuleList(
            AttentionBlock(width, heads, width if i < layers - 1 else width // 4, dropout=dropout)
            for i in range(layers)
        )
        self.feature = nn.ModuleList(
            AttentionBlock(history, heads, history if i < layers - 1 else history // 4, dropout=dropout)
            for i in range(layers)
        )
        self.head = nn.Linear((history // 4) * (width // 4), 1)

    def forward(self, x):
        x = self.project(self.norm(x.transpose(1, 2)).transpose(1, 2)) + self.positions
        for temporal, feature in zip(self.temporal, self.feature, strict=True):
            x = feature(temporal(x).transpose(1, 2)).transpose(1, 2)
        feat = x.flatten(1)
        if self.dropout > 0:
            feat = F.dropout(feat, p=self.dropout, training=self.training)
        return self.head(feat)
