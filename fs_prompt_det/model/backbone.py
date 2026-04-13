from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fs_prompt_det.config import ModelConfig


class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        attn_tokens, _ = self.attn(self.norm1(tokens), self.norm1(tokens), self.norm1(tokens), need_weights=False)
        tokens = tokens + attn_tokens
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens


class PatchTransformerBackbone(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.hidden_dim = config.hidden_dim
        self.patch_embed = nn.Conv2d(3, config.hidden_dim, kernel_size=config.patch_size, stride=config.patch_size)
        grid_size = config.image_size // config.patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, grid_size * grid_size, config.hidden_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(config.hidden_dim, config.backbone_heads, config.dropout) for _ in range(config.backbone_depth)]
        )
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.level_projs = nn.ModuleList(
            [nn.Conv2d(config.hidden_dim, config.hidden_dim, kernel_size=1) for _ in range(config.num_feature_levels)]
        )
        self.level_norms = nn.ModuleList(
            [nn.GroupNorm(32, config.hidden_dim) for _ in range(config.num_feature_levels)]
        )

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        feat = self.patch_embed(images)
        batch_size, _, height, width = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed[:, : tokens.size(1)]
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        base_map = tokens.transpose(1, 2).reshape(batch_size, self.hidden_dim, height, width)
        multiscale_features: list[torch.Tensor] = []
        current = base_map
        for idx, (proj, norm) in enumerate(zip(self.level_projs, self.level_norms)):
            if idx > 0:
                current = F.avg_pool2d(current, kernel_size=2, stride=2)
            multiscale_features.append(norm(proj(current)))
        return {"base": base_map, "multiscale": multiscale_features}

