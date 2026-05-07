import torch.nn as nn

class ResidualActionHead(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes=5, depth=3, dropout=0.2):
        super().__init__()

        self.input_proj = nn.Linear(in_dim, hidden_dim)

        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim,2*hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2*hidden_dim, hidden_dim),
            )
            for _ in range(depth)
        ])

        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, num_classes)

    def reset_parameters(self):
        self.input_proj.reset_parameters()
        self.out.reset_parameters()
        for block in self.blocks:
            for m in block:
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()

    def forward(self, x):
        x = self.input_proj(x)
        for block in self.blocks:
            x = x + block(x)
        x = self.out_norm(x)
        return self.out(x)