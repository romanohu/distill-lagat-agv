from __future__ import annotations

import torch.nn as nn

from .cnn import get_cnn
from .transformer import get_transformer


def normalize_encoder_type(encoder_type: str) -> str:
    key = str(encoder_type).strip().lower()
    if key not in {"mlp", "cnn", "transformer"}:
        raise ValueError(f"Unsupported encoder_type: {encoder_type}")
    return key


def build_encoder(
    *,
    encoder_type: str,
    obs_radius: int,
    num_channels: int,
    dim_hidden: int,
    num_encoder_layers: int,
    num_classes: int,
    # cnn
    cnn_mode: str,
    cnn_hidden_channels: list[int],
    batch_norm: bool,
    nMaxPoolFilterTaps: int,
    numMaxPoolStride: int,
    cnn_num_strides: list[int] | None,
    # transformer
    transformer_mode: str,
    transformer_heads: int,
    dim_feedforward: int,
    patch_size: int,
    pooling: str,
    pos_embed_mode: str,
    max_relative_distance: int,
    torch_dropout: float,
) -> nn.Module:
    key = normalize_encoder_type(encoder_type)

    if key == "mlp":
        dim_first_layer = num_channels * (obs_radius * 2 + 1) ** 2
        layers: list[nn.Module] = [nn.Flatten(1)]
        for i in range(num_encoder_layers):
            layers.extend(
                [
                    nn.Linear(dim_hidden if i > 0 else dim_first_layer, dim_hidden),
                    nn.ReLU(),
                ]
            )
        return nn.Sequential(*layers)

    if key == "cnn":
        conv_width = obs_radius * 2 + 1
        conv_height = obs_radius * 2 + 1

        cnn_num_channels = [num_channels] + list(cnn_hidden_channels)
        num_conv = len(cnn_num_channels) - 1
        num_strides = cnn_num_strides if cnn_num_strides is not None else [1] * num_conv
        if len(num_strides) != num_conv:
            raise ValueError("cnn_num_strides must match the number of conv layers.")

        return get_cnn(
            cnn_mode=cnn_mode,
            cnn_num_input_channels=num_channels,
            cnn_num_channels=cnn_num_channels,
            cnn_output_size=dim_hidden,
            convW=conv_width,
            convH=conv_height,
            num_strides=num_strides,
            nMaxPoolFilterTaps=nMaxPoolFilterTaps,
            numMaxPoolStride=numMaxPoolStride,
            batch_norm=batch_norm,
        )

    if key == "transformer":
        if dim_hidden % transformer_heads != 0:
            raise ValueError("dim_hidden must be divisible by transformer_heads.")

        image_size = obs_radius * 2 + 1
        return get_transformer(
            transformer_mode=transformer_mode,
            num_channels=num_channels,
            dim_hidden=dim_hidden,
            dim_feedforward=dim_feedforward,
            num_encoder_layers=num_encoder_layers,
            heads=transformer_heads,
            image_size=image_size,
            num_classes=num_classes,
            pooling=pooling,
            pos_embed_mode=pos_embed_mode,
            max_relative_distance=max_relative_distance,
            patch_size=patch_size,
            torch_dropout=torch_dropout,
        )

    raise ValueError(f"Unsupported encoder_type: {encoder_type}")
