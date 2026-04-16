from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class EpisodeSample:
    prompt_images: torch.Tensor
    prompt_boxes: list[torch.Tensor]
    prompt_episode_class_ids: list[torch.Tensor]
    prompt_dataset_class_ids: list[torch.Tensor]
    query_image: torch.Tensor
    query_boxes: torch.Tensor
    query_episode_class_ids: torch.Tensor
    query_all_boxes: torch.Tensor
    query_all_dataset_class_ids: torch.Tensor
    episode_dataset_class_ids: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_episode_classes(self) -> int:
        return int(self.episode_dataset_class_ids.numel())


@dataclass
class PromptMemory:
    dataset_class_ids: torch.Tensor
    global_vectors: torch.Tensor
    local_tokens: torch.Tensor
    local_token_mask: torch.Tensor
    instance_counts: torch.Tensor


@dataclass
class EpisodePrediction:
    proposal_boxes_xyxy: torch.Tensor
    pred_boxes_xyxy: torch.Tensor
    class_logits: torch.Tensor
    match_logits: torch.Tensor
    quality_logits: torch.Tensor
    objectness_logits: torch.Tensor
    box_deltas: torch.Tensor
    scores: torch.Tensor
    prompt_memory: PromptMemory
    counterfactual_match_logits: torch.Tensor | None = None
    counterfactual_quality_logits: torch.Tensor | None = None
    aux_losses: dict[str, torch.Tensor] = field(default_factory=dict)
