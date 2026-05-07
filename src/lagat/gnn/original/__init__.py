from __future__ import annotations

import torch.nn as nn

from .gnn import GNNFactory, GNNModule, GNNWrapper
from .gnn_magat_pyg import GATMultiplicativeConv, NoAttentionGATMultiplicativeConv


class _LAGATOriginalAdapter(nn.Module):
    def __init__(self, module: GNNModule):
        super().__init__()
        self.module = module

    def reset_parameters(self):
        self.module.reset_parameters()

    def forward(self, x, edge_index, edge_attr=None, edge_weight=None):
        kwargs = {"edge_index": edge_index}
        if edge_attr is not None:
            kwargs["edge_attr"] = edge_attr
        if edge_weight is not None:
            kwargs["edge_weight"] = edge_weight
        return self.module(x, data=None, **kwargs)


def get_gnn(
    gnn_mode: str = "original",
    *,
    dim_hidden: int,
    num_layers: int,
    heads: int,
    edge_dim: int,
):
    key = str(gnn_mode).strip().lower()
    if key in {"original", "lagat_original", "lagat-original"}:
        attention_mode = "MAGAT_multiplicative"
    elif key in {"original_gatv2", "original-gatv2", "lagat_original_gatv2", "lagat-original-gatv2"}:
        attention_mode = "GATv2"
    elif key in {"original_gat", "original-gat", "lagat_original_gat", "lagat-original-gat"}:
        attention_mode = "GAT"
    elif key in {
        "original_noattention",
        "original-noattention",
        "lagat_original_noattention",
        "lagat-original-noattention",
    }:
        attention_mode = "NoAttention"
    else:
        raise ValueError(f"Unsupported original gnn_mode for planner communication layer: {gnn_mode}")

    if dim_hidden % heads != 0:
        raise ValueError("dim_hidden must be divisible by heads.")

    module = GNNModule(
        in_channels=dim_hidden,
        embedding_sizes=[dim_hidden // heads] * num_layers,
        num_attention_heads=heads,
        num_gnn_layers=num_layers,
        model_type="MAGATPlus",
        use_edge_weights=False,
        use_edge_attr=True,
        edge_dim=edge_dim,
        attentionMode=attention_mode,
        model_residuals="none",
    )
    return _LAGATOriginalAdapter(module)


__all__ = [
    "get_gnn",
    "GNNFactory",
    "GNNModule",
    "GNNWrapper",
    "GATMultiplicativeConv",
    "NoAttentionGATMultiplicativeConv",
]
