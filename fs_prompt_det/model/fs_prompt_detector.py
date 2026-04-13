from __future__ import annotations

import torch
import torch.nn as nn

from fs_prompt_det.config import ModelConfig
from fs_prompt_det.model.backbone import build_backbone
from fs_prompt_det.model.detector import ClassAgnosticDetector
from fs_prompt_det.model.matcher import PromptConditionedMatcher
from fs_prompt_det.model.prompt_encoder import PromptEncoder
from fs_prompt_det.structures import EpisodePrediction, EpisodeSample, PromptMemory
from fs_prompt_det.utils import box_cxcywh_to_xyxy


class PromptConditionedDetector(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = build_backbone(config)
        self.prompt_encoder = PromptEncoder(config)
        self.detector = ClassAgnosticDetector(config)
        self.matcher = PromptConditionedMatcher(config)

    def _encode_prompt_batch(self, episodes: list[EpisodeSample]) -> list[PromptMemory]:
        prompt_counts = [episode.prompt_images.size(0) for episode in episodes]
        all_prompt_images = torch.cat([episode.prompt_images for episode in episodes], dim=0)
        prompt_features = self.backbone(all_prompt_images)
        prompt_base_maps = prompt_features["base"].split(prompt_counts, dim=0)
        prompt_memories: list[PromptMemory] = []
        for episode, base_map in zip(episodes, prompt_base_maps):
            prompt_memories.append(
                self.prompt_encoder(
                    base_map,
                    episode.prompt_boxes,
                    episode.prompt_episode_class_ids,
                )
            )
        return prompt_memories

    def _forward_batched(self, episodes: list[EpisodeSample]) -> list[EpisodePrediction]:
        prompt_memories = self._encode_prompt_batch(episodes)
        query_images = torch.stack([episode.query_image for episode in episodes], dim=0)
        query_features = self.backbone(query_images)
        proposal_embeddings, objectness_logits, pred_boxes, proposal_centers, proposal_level_ids = self.detector(
            query_features["multiscale"]
        )
        predictions: list[EpisodePrediction] = []
        for episode_idx, (episode, prompt_memory) in enumerate(zip(episodes, prompt_memories)):
            episode_embeddings = proposal_embeddings[episode_idx]
            episode_objectness_logits = objectness_logits[episode_idx]
            episode_pred_boxes = pred_boxes[episode_idx]
            class_logits, score_logits, no_match_logit, global_logits, local_logits, scores = self.matcher(
                episode_embeddings,
                episode_objectness_logits,
                prompt_memory,
            )
            pred_boxes_xyxy = box_cxcywh_to_xyxy(episode_pred_boxes).clamp(0.0, 1.0)
            predictions.append(
                EpisodePrediction(
                    pred_boxes=episode_pred_boxes,
                    pred_boxes_xyxy=pred_boxes_xyxy,
                    proposal_centers=proposal_centers,
                    proposal_level_ids=proposal_level_ids,
                    objectness_logits=episode_objectness_logits,
                    class_logits=class_logits,
                    score_logits=score_logits,
                    no_match_logit=no_match_logit,
                    global_logits=global_logits,
                    local_logits=local_logits,
                    scores=scores,
                    prompt_memory=prompt_memory,
                )
            )
        return predictions

    def forward_episode(self, episode: EpisodeSample) -> EpisodePrediction:
        return self._forward_batched([episode])[0]

    def forward(self, episodes: list[EpisodeSample]) -> list[EpisodePrediction]:
        if not episodes:
            return []
        return self._forward_batched(episodes)
