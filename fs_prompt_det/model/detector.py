from __future__ import annotations

import torch
import torch.nn as nn

from fs_prompt_det.config import ModelConfig


class ConvHead(nn.Module):
    def __init__(self, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(32, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_dim, kernel_size=1),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.net(tensor)


class ClassAgnosticDetector(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.hidden_dim = config.hidden_dim
        self.level_embed = nn.Parameter(torch.randn(config.num_feature_levels, config.hidden_dim) * 0.02)
        self.objectness_head = ConvHead(config.hidden_dim, 1)
        self.box_head = ConvHead(config.hidden_dim, 4)
        self.embedding_head = ConvHead(config.hidden_dim, config.hidden_dim)

    def _decode_level_boxes(self, raw_boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, height, width = raw_boxes.shape
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, device=raw_boxes.device, dtype=raw_boxes.dtype),
            torch.arange(width, device=raw_boxes.device, dtype=raw_boxes.dtype),
            indexing="ij",
        )
        dxdy = raw_boxes[:, :2].sigmoid()
        wh = raw_boxes[:, 2:].sigmoid()
        centers_x = (grid_x.unsqueeze(0) + dxdy[:, 0]) / width
        centers_y = (grid_y.unsqueeze(0) + dxdy[:, 1]) / height
        boxes = torch.stack((centers_x, centers_y, wh[:, 0], wh[:, 1]), dim=-1)
        reference_centers = torch.stack(
            (
                (grid_x + 0.5) / width,
                (grid_y + 0.5) / height,
            ),
            dim=-1,
        ).reshape(height * width, 2)
        return boxes.reshape(batch_size, height * width, 4), reference_centers

    def forward(
        self, multiscale_features: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        proposal_embeddings: list[torch.Tensor] = []
        objectness_logits: list[torch.Tensor] = []
        pred_boxes: list[torch.Tensor] = []
        proposal_centers: list[torch.Tensor] = []
        proposal_level_ids: list[torch.Tensor] = []
        for level, feature in enumerate(multiscale_features):
            level_feature = feature + self.level_embed[level].view(1, -1, 1, 1)
            level_embeddings = self.embedding_head(level_feature).flatten(2).transpose(1, 2)
            level_objectness = self.objectness_head(level_feature).flatten(1)
            level_boxes, level_centers = self._decode_level_boxes(self.box_head(level_feature))
            proposal_embeddings.append(level_embeddings)
            objectness_logits.append(level_objectness)
            pred_boxes.append(level_boxes)
            proposal_centers.append(level_centers)
            proposal_level_ids.append(
                torch.full((level_centers.size(0),), level, device=level_feature.device, dtype=torch.long)
            )
        return (
            torch.cat(proposal_embeddings, dim=1),
            torch.cat(objectness_logits, dim=1),
            torch.cat(pred_boxes, dim=1),
            torch.cat(proposal_centers, dim=0),
            torch.cat(proposal_level_ids, dim=0),
        )
