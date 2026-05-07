import torch
import torch.nn as nn


class Transformer(nn.Module):
    def __init__(
        self,
        pos_embed_mode,
        input_channels=2,
        dim_hidden=256,
        dim_feedforward=256,
        head=4,
        num_layers=2,
        pooling="cls",
        seq_len=121,
    ):
        super().__init__()

        self.pooling = pooling
        self.pos_embed_mode = pos_embed_mode
        self.embedding = nn.Linear(input_channels, dim_hidden)

        self.pos_embed = nn.Parameter(
            torch.zeros(1, seq_len + (1 if pooling == "cls" else 0), dim_hidden)
        )

        if self.pooling == "cls":
            self.cls_token = nn.Parameter(torch.randn(1, 1, dim_hidden) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim_hidden,
            nhead=head,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            batch_first=True,
            activation="relu",
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        batch_size = x.size(0)

        x = x.flatten(2).transpose(1, 2)
        x = self.embedding(x)

        if self.pooling == "cls":
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)

        if self.pos_embed_mode != "none":
            x = x + self.pos_embed

        x = self.transformer_encoder(x)

        if self.pooling == "cls":
            return x[:, 0, :]
        if self.pooling == "center":
            return x[:, x.size(1) // 2, :]
        return x.mean(dim=1)
