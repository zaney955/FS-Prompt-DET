from __future__ import annotations

import torch
import torch.nn as nn

from fs_prompt_det.config import ModelConfig


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        for idx in range(len(dims) - 1):
            layers.append(nn.Linear(dims[idx], dims[idx + 1]))
            if idx < len(dims) - 2:
                layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.net(tensor)


class ClassAgnosticDetector(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.backbone_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=config.dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.decoder_layers)
        self.query_embed = nn.Parameter(torch.randn(config.num_queries, config.hidden_dim) * 0.02)
        self.level_embed = nn.Parameter(torch.randn(config.num_feature_levels, config.hidden_dim) * 0.02)
        self.objectness_head = nn.Linear(config.hidden_dim, 1)
        self.box_head = MLP(config.hidden_dim, config.hidden_dim, 4, num_layers=3)

    def forward(self, multiscale_features: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = multiscale_features[0].size(0)
        memories: list[torch.Tensor] = []
        for level, feature in enumerate(multiscale_features):
            flattened = feature.flatten(2).transpose(1, 2)
            memories.append(flattened + self.level_embed[level].view(1, 1, -1))
        memory = torch.cat(memories, dim=1)
        query_tokens = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)
        decoded = self.decoder(query_tokens, memory)
        objectness_logits = self.objectness_head(decoded).squeeze(-1)
        pred_boxes = self.box_head(decoded).sigmoid()
        return decoded, objectness_logits, pred_boxes

