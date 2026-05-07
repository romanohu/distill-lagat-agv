from __future__ import annotations

import torch.nn as nn

from .residual_mlp import ResidualActionHead


def normalize_decoder_type(decoder_type: str) -> str:
    key = str(decoder_type).strip().lower()
    if key in {"basic", "default"}:
        return "mlp"
    elif key in {"residual", "residual_mlp"}:
        return "residual_mlp"
    if key != "mlp":
        raise ValueError(f"Unsupported decoder_type: {decoder_type}")
    return key


def build_decoder(
    *,
    decoder_type: str,
    dim_hidden: int,
    num_decoder_layers: int,
    num_classes: int,
) -> nn.Module:
    key = normalize_decoder_type(decoder_type)
    if key == "mlp":
        layers: list[nn.Module] = []
        for _ in range(num_decoder_layers):
            layers.extend(
                [
                    nn.Linear(dim_hidden, dim_hidden),
                    nn.ReLU(),
                ]
            )
        layers.append(nn.Linear(dim_hidden, num_classes))
        return nn.Sequential(*layers)
    elif key == "residual_mlp":
        return ResidualActionHead(
            in_dim=dim_hidden,
            hidden_dim=dim_hidden,
            num_classes=num_classes, 
            depth=3, 
            dropout=0.2
        )

    raise ValueError(f"Unsupported decoder_type: {decoder_type}")
