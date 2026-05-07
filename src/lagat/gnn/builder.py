from __future__ import annotations

import torch.nn as nn

from .basic import get_gnn as get_basic_gnn
from .original import get_gnn as get_original_gnn


def normalize_gnn_type(gnn_type: str) -> str:
    key = str(gnn_type).strip().lower()
    if key in {"basic", "default"}:
        return "gat"
    if key != "gat":
        raise ValueError(f"Unsupported gnn_type: {gnn_type}")
    return key


def build_gnn(
    *,
    gnn_type: str,
    comm_gnn_mode: str,
    dim_hidden: int,
    num_gnn_layers: int,
    heads: int,
    edge_dim: int,
) -> nn.Module:
    key = normalize_gnn_type(gnn_type)
    if key == "gat":
        mode_key = str(comm_gnn_mode).strip().lower()
        if mode_key in {"default", "basic", "gat", "gatv2", "gatv2conv"}:
            return get_basic_gnn(
                gnn_mode=mode_key,
                dim_hidden=dim_hidden,
                num_layers=num_gnn_layers,
                heads=heads,
                edge_dim=edge_dim,
            )
        if mode_key in {
            "original",
            "original_gatv2",
            "original-gatv2",
            "original_gat",
            "original-gat",
            "original_noattention",
            "original-noattention",
            "lagat_original",
            "lagat-original",
            "lagat_original_gatv2",
            "lagat-original-gatv2",
            "lagat_original_gat",
            "lagat-original-gat",
            "lagat_original_noattention",
            "lagat-original-noattention",
        }:
            return get_original_gnn(
                gnn_mode=mode_key,
                dim_hidden=dim_hidden,
                num_layers=num_gnn_layers,
                heads=heads,
                edge_dim=edge_dim,
            )
        raise ValueError(f"Unsupported comm_gnn_mode: {comm_gnn_mode}")
    raise ValueError(f"Unsupported gnn_type: {gnn_type}")
