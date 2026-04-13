from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.ops import roi_align

from fs_prompt_det.config import ModelConfig
from fs_prompt_det.structures import PromptMemory
from fs_prompt_det.utils import pad_tensor_list


class PromptEncoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.image_size = config.image_size
        self.hidden_dim = config.hidden_dim
        self.roi_size = config.roi_size
        self.max_prompt_tokens = config.max_prompt_tokens
        self.global_proj = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.token_proj = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.instance_score = nn.Linear(config.hidden_dim, 1)
        self.token_score = nn.Linear(config.hidden_dim, 1)

    def forward(
        self,
        base_map: torch.Tensor,
        prompt_boxes: list[torch.Tensor],
        prompt_episode_class_ids: list[torch.Tensor],
    ) -> PromptMemory:
        rois: list[torch.Tensor] = []
        roi_labels: list[torch.Tensor] = []
        for image_idx, (boxes, labels) in enumerate(zip(prompt_boxes, prompt_episode_class_ids)):
            if boxes.numel() == 0:
                continue
            abs_boxes = boxes * float(self.image_size)
            batch_idx = torch.full((boxes.size(0), 1), image_idx, dtype=boxes.dtype, device=boxes.device)
            rois.append(torch.cat([batch_idx, abs_boxes], dim=1))
            roi_labels.append(labels)
        if not rois:
            raise RuntimeError("PromptEncoder received no prompt boxes.")
        rois_tensor = torch.cat(rois, dim=0)
        roi_labels_tensor = torch.cat(roi_labels, dim=0)
        spatial_scale = base_map.shape[-1] / float(self.image_size)
        roi_feats = roi_align(
            base_map,
            rois_tensor,
            output_size=(self.roi_size, self.roi_size),
            spatial_scale=spatial_scale,
            aligned=True,
        )
        instance_globals = self.global_proj(roi_feats.mean(dim=(-1, -2)))
        instance_tokens = roi_feats.flatten(2).transpose(1, 2)
        instance_tokens = self.token_proj(instance_tokens)

        class_globals: list[torch.Tensor] = []
        class_tokens: list[torch.Tensor] = []
        class_ids: list[int] = []
        instance_counts: list[int] = []
        for class_id in torch.unique(roi_labels_tensor).tolist():
            class_mask = roi_labels_tensor == class_id
            globals_for_class = instance_globals[class_mask]
            tokens_for_class = instance_tokens[class_mask]
            weights = torch.softmax(self.instance_score(globals_for_class).squeeze(-1), dim=0)
            fused_global = (weights.unsqueeze(-1) * globals_for_class).sum(dim=0)
            flattened_tokens = (tokens_for_class * weights[:, None, None]).reshape(-1, self.hidden_dim)
            if flattened_tokens.size(0) > self.max_prompt_tokens:
                scores = self.token_score(flattened_tokens).squeeze(-1)
                top_idx = scores.topk(self.max_prompt_tokens).indices
                flattened_tokens = flattened_tokens[top_idx]
            class_globals.append(fused_global)
            class_tokens.append(flattened_tokens)
            class_ids.append(int(class_id))
            instance_counts.append(int(class_mask.sum().item()))

        local_tokens, local_token_mask = pad_tensor_list(class_tokens, pad_value=0.0)
        return PromptMemory(
            episode_class_ids=torch.tensor(class_ids, dtype=torch.long, device=base_map.device),
            global_vectors=torch.stack(class_globals, dim=0),
            local_tokens=local_tokens,
            local_token_mask=local_token_mask,
            instance_counts=torch.tensor(instance_counts, dtype=torch.long, device=base_map.device),
        )

