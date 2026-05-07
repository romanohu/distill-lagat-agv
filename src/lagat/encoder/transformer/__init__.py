from __future__ import annotations

from .basic import Transformer


def get_transformer(
    transformer_mode: str,
    *,
    num_channels: int,
    dim_hidden: int,
    dim_feedforward: int,
    num_encoder_layers: int,
    heads: int,
    image_size: int,
    num_classes: int,
    pooling: str,
    pos_embed_mode: str,
    max_relative_distance: int,
    patch_size: int,
    torch_dropout: float,
):
    key = str(transformer_mode).lower()
    if key in {"transformer", "basic-transformer", "basic"}:
        transformer = Transformer(
            pos_embed_mode=pos_embed_mode,
            input_channels=num_channels,
            dim_hidden=dim_hidden,
        dim_feedforward=dim_feedforward,
        head=heads,
        num_layers=num_encoder_layers,
        pooling=pooling,
        seq_len=image_size * image_size,
    )
    return transformer
    raise ValueError(f"Unsupported transformer_type: {transformer_mode}.")
