from __future__ import annotations

from torch_geometric.nn.models import GAT


def get_gnn(
    gnn_mode: str = "basic",
    *,
    dim_hidden: int,
    num_layers: int,
    heads: int,
    edge_dim: int,
):
    key = str(gnn_mode).lower()
    if key not in {"basic", "gat", "gatv2", "gatv2conv"}:
        raise ValueError(f"Unsupported gnn_mode for planner communication layer: {gnn_mode}")

    return GAT(
        in_channels=dim_hidden,
        hidden_channels=dim_hidden // heads,
        num_layers=num_layers,
        out_channels=dim_hidden,
        v2=True,
        edge_dim=edge_dim,
        add_self_loops=False,
        heads=heads,
        concat=True,
    )
