from __future__ import annotations

import torch
import torch.nn as nn

from fs_prompt_det.config import ModelConfig
from fs_prompt_det.model.backbone import PatchTransformerBackbone
from fs_prompt_det.model.detector import ClassAgnosticDetector
from fs_prompt_det.model.matcher import PromptConditionedMatcher
from fs_prompt_det.model.prompt_encoder import PromptEncoder
from fs_prompt_det.structures import EpisodePrediction, EpisodeSample, PromptMemory
from fs_prompt_det.utils import box_cxcywh_to_xyxy


class PromptConditionedDetector(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = PatchTransformerBackbone(config)
        self.prompt_encoder = PromptEncoder(config)
        self.detector = ClassAgnosticDetector(config)
        self.matcher = PromptConditionedMatcher(config)

    def encode_prompt(self, episode: EpisodeSample) -> PromptMemory:
        prompt_features = self.backbone(episode.prompt_images)
        return self.prompt_encoder(
            prompt_features["base"],
            episode.prompt_boxes,
            episode.prompt_episode_class_ids,
        )

    def forward_episode(self, episode: EpisodeSample) -> EpisodePrediction:
        prompt_memory = self.encode_prompt(episode)
        query_features = self.backbone(episode.query_image.unsqueeze(0))
        proposal_embeddings, objectness_logits, pred_boxes = self.detector(query_features["multiscale"])
        class_logits, global_logits, local_logits, scores = self.matcher(
            proposal_embeddings[0],
            objectness_logits[0],
            prompt_memory,
        )
        pred_boxes_xyxy = box_cxcywh_to_xyxy(pred_boxes[0]).clamp(0.0, 1.0)
        return EpisodePrediction(
            pred_boxes=pred_boxes[0],
            pred_boxes_xyxy=pred_boxes_xyxy,
            objectness_logits=objectness_logits[0],
            class_logits=class_logits,
            global_logits=global_logits,
            local_logits=local_logits,
            scores=scores,
            prompt_memory=prompt_memory,
        )

    def forward(self, episodes: list[EpisodeSample]) -> list[EpisodePrediction]:
        return [self.forward_episode(episode) for episode in episodes]
