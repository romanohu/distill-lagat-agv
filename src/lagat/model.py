from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from .decoder import build_decoder, normalize_decoder_type
from .encoder import build_encoder, normalize_encoder_type
from .gnn import build_gnn, normalize_gnn_type


@dataclass(eq=False, repr=False)
class GNNPlanner(nn.Module):
    obs_radius: int = 5
    dim_hidden: int = 128
    num_encoder_layers: int = 2
    num_gnn_layers: int = 3
    num_decoder_layers: int = 2
    heads: int = 1
    comm_gnn_mode: str = "basic"
    activation: str = "relu"

    # should be aligned with observations
    num_channels: int = 2
    edge_dim: int = 3
    num_classes: int = 5

    # module type switches
    encoder_type: str = "mlp"
    gnn_type: str = "gat"
    decoder_type: str = "mlp"

    train_encoder: bool = True
    train_gnn: bool = True
    train_decoder: bool = True

    # cnn specific
    cnn_mode: str = "basic-CNN"
    cnn_hidden_channels: list[int] = field(default_factory=lambda: [32, 32, 64, 64, 128])
    batch_norm: bool = True
    nMaxPoolFilterTaps: int = 2
    numMaxPoolStride: int = 2
    cnn_num_strides: list[int] | None = None
    cnn_embedding_sizes: list[int] | None = None

    # transformer specific
    transformer_mode: str = "basic"
    transformer_heads: int = 4
    dim_feedforward: int = 256
    patch_size: int = 1
    pos_embed_mode: str = "relative"
    max_relative_distance: int = 2
    pooling: str = "cls"
    torch_dropout: float = 0.0

    def __post_init__(self) -> None:
        super().__init__()
        self.init_encoder_layers(self.encoder_type)
        self.init_gnn_layers(self.gnn_type)
        self.init_decoder_layers(self.decoder_type)
        self._set_trainable_modules()

    def init_encoder_layers(self, encoder_type: str) -> None:
        key = normalize_encoder_type(encoder_type)
        self.encoder = build_encoder(
            encoder_type=key,
            obs_radius=self.obs_radius,
            num_channels=self.num_channels,
            dim_hidden=self.dim_hidden,
            num_encoder_layers=self.num_encoder_layers,
            num_classes=self.num_classes,
            cnn_mode=self.cnn_mode,
            cnn_hidden_channels=list(self.cnn_hidden_channels),
            batch_norm=self.batch_norm,
            nMaxPoolFilterTaps=self.nMaxPoolFilterTaps,
            numMaxPoolStride=self.numMaxPoolStride,
            cnn_num_strides=self.cnn_num_strides,
            transformer_mode=self.transformer_mode,
            transformer_heads=self.transformer_heads,
            dim_feedforward=self.dim_feedforward,
            patch_size=self.patch_size,
            pooling=self.pooling,
            pos_embed_mode=self.pos_embed_mode,
            max_relative_distance=self.max_relative_distance,
            torch_dropout=self.torch_dropout,
        )
        self.encoder_type = key

    def init_gnn_layers(self, gnn_type: str) -> None:
        key = normalize_gnn_type(gnn_type)
        self.gnn = build_gnn(
            gnn_type=key,
            comm_gnn_mode=self.comm_gnn_mode,
            dim_hidden=self.dim_hidden,
            num_gnn_layers=self.num_gnn_layers,
            heads=self.heads,
            edge_dim=self.edge_dim,
        )
        self.gnn_type = key

    def init_decoder_layers(self, decoder_type: str) -> None:
        key = normalize_decoder_type(decoder_type)
        self.decoder = build_decoder(
            decoder_type=key,
            dim_hidden=self.dim_hidden,
            num_decoder_layers=self.num_decoder_layers,
            num_classes=self.num_classes,
        )
        self.decoder_type = key

    def _set_module_trainable(self, module: nn.Module | None, is_trainable: bool) -> None:
        if module is None:
            return
        for parameter in module.parameters():
            parameter.requires_grad = is_trainable

    def _set_trainable_modules(self) -> None:
        self._set_module_trainable(getattr(self, "encoder", None), self.train_encoder)
        self._set_module_trainable(getattr(self, "gnn", None), self.train_gnn)
        self._set_module_trainable(getattr(self, "decoder", None), self.train_decoder)

    def forward(self, data, **_) -> torch.Tensor:
        x_enc = self.encoder(data["x"])
        x_comm = self.gnn(
            x_enc,
            edge_index=data["edge_index"],
            edge_attr=data["edge_attr"],
        )
        return self.decoder(x_comm + x_enc)

    def save(self, filename: Path | str) -> None:
        torch.save(self.state_dict(), filename)
        data = asdict(self)
        try:
            from omegaconf import ListConfig
        except Exception:
            ListConfig = None
        if ListConfig is not None:
            for key, value in data.items():
                if isinstance(value, ListConfig):
                    data[key] = list(value)
        with open(f"{filename}_hypra.yaml", "w") as f:
            yaml.safe_dump(data, f)

    @classmethod
    def reconstruct(cls, fpath: Path | str, device: str = "cpu", **kwargs):
        with open(f"{fpath}_hypra.yaml", "r") as f:
            loaded_params = yaml.safe_load(f) or {}
        allowed = {meta.name for meta in fields(cls)}
        loaded_params = {
            key: value for key, value in loaded_params.items() if key in allowed
        }
        overrides = {key: value for key, value in kwargs.items() if key in allowed}
        model = cls(**{**loaded_params, **overrides})
        model.load_state_dict(torch.load(fpath, map_location=device))
        return model


@dataclass(eq=False, repr=False)
class AGVGNNPlanner(GNNPlanner):
    num_classes: int = 4


__all__ = ["GNNPlanner", "AGVGNNPlanner"]
