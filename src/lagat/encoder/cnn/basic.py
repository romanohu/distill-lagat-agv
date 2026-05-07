"""
This file uses code from the following link: https://github.com/proroklab/lagat/blob/main/magat_plus/magat/agents.py
"""

from typing import Sequence

import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    convs: Sequence[nn.Conv2d]
    batch_norms: Sequence[nn.Module]
    compress_mlp: Sequence[nn.Linear]

    def __init__(
        self,
        *,
        num_channels: Sequence[int],
        num_strides: Sequence[int],
        convW: int,
        convH: int,
        nMaxPoolFilterTaps: int,
        numMaxPoolStride: int,
        embedding_sizes: Sequence[int],
        batch_norm: bool = True,
    ):
        super().__init__()

        convs = []
        batch_norms = []
        num_conv = len(num_channels) - 1
        nFilterTaps = [3] * num_conv
        nPaddingSzie = [1] * num_conv
        for layer_idx in range(num_conv):
            convs.append(
                nn.Conv2d(
                    in_channels=num_channels[layer_idx],
                    out_channels=num_channels[layer_idx + 1],
                    kernel_size=nFilterTaps[layer_idx],
                    stride=num_strides[layer_idx],
                    padding=nPaddingSzie[layer_idx],
                    bias=True,
                )
            )
            if batch_norm:
                batch_norms.append(
                    nn.BatchNorm2d(num_features=num_channels[layer_idx + 1])
                )
            else:
                batch_norms.append(nn.Identity())

            convW = (
                int(
                    (convW - nFilterTaps[layer_idx] + 2 * nPaddingSzie[layer_idx])
                    / num_strides[layer_idx]
                )
                + 1
            )
            convH = (
                int(
                    (convH - nFilterTaps[layer_idx] + 2 * nPaddingSzie[layer_idx])
                    / num_strides[layer_idx]
                )
                + 1
            )
            if layer_idx % 2 == 0:
                convW = int((convW - nMaxPoolFilterTaps) / numMaxPoolStride) + 1
                convH = int((convH - nMaxPoolFilterTaps) / numMaxPoolStride) + 1

        self.convs = nn.ModuleList(convs)
        self.batch_norms = nn.ModuleList(batch_norms)

        numFeatureMap = num_channels[-1] * convW * convH
        numCompressFeatures = [numFeatureMap] + list(embedding_sizes)

        self.nMaxPoolFilterTaps = nMaxPoolFilterTaps
        self.numMaxPoolStride = numMaxPoolStride

        compressmlp = []
        for layer_idx in range(len(embedding_sizes)):
            compressmlp.append(
                nn.Linear(
                    in_features=numCompressFeatures[layer_idx],
                    out_features=numCompressFeatures[layer_idx + 1],
                    bias=True,
                )
            )
        self.compress_mlp = nn.ModuleList(compressmlp)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for batch_norm in self.batch_norms:
            if hasattr(batch_norm, "reset_parameters"):
                batch_norm.reset_parameters()
        for lin in self.compress_mlp:
            lin.reset_parameters()

    def forward(self, x):
        for i, (conv, batch_norm) in enumerate(zip(self.convs, self.batch_norms)):
            x = conv(x)
            x = batch_norm(x)
            x = F.relu(x)

            if i % 2 == 0:
                x = F.max_pool2d(
                    x, kernel_size=self.nMaxPoolFilterTaps, stride=self.numMaxPoolStride
                )

        x = x.reshape((x.shape[0], -1))
        for lin in self.compress_mlp:
            x = lin(x)
            x = F.relu(x)
        return x
