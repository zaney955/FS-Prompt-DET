from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection._utils import BoxCoder
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead, RegionProposalNetwork
from torchvision.ops import MultiScaleRoIAlign, clip_boxes_to_image

from fs_prompt_det.config import ModelConfig
from fs_prompt_det.model.backbone import build_backbone
from fs_prompt_det.structures import EpisodePrediction, EpisodeSample, PromptMemory
from fs_prompt_det.utils import normalize_boxes_xyxy, pad_tensor_list


class TwoMLPHead(nn.Module):
    def __init__(self, in_channels: int, representation_size: int) -> None:
        super().__init__()
        self.fc6 = nn.Linear(in_channels, representation_size)
        self.fc7 = nn.Linear(representation_size, representation_size)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.flatten(start_dim=1)
        tensor = F.relu(self.fc6(tensor))
        tensor = F.relu(self.fc7(tensor))
        return tensor


class PromptSetEncoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.image_size = config.image_size
        self.hidden_dim = config.hidden_dim
        self.max_prompt_tokens = config.max_prompt_tokens
        dropout = 0.1
        self.token_proj = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.instance_score = nn.Linear(config.hidden_dim, 1)

    def _select_prompt_tokens(
        self,
        class_instance_tokens: torch.Tensor,
        fused_global: torch.Tensor,
        instance_weights: torch.Tensor,
    ) -> torch.Tensor:
        flattened_tokens = class_instance_tokens.reshape(-1, self.hidden_dim)
        if flattened_tokens.size(0) <= self.max_prompt_tokens:
            return flattened_tokens

        normalized_tokens = F.normalize(flattened_tokens, dim=-1)
        normalized_global = F.normalize(fused_global.unsqueeze(0), dim=-1).squeeze(0)
        token_scores = torch.matmul(normalized_tokens, normalized_global)
        instance_prior = instance_weights.repeat_interleave(class_instance_tokens.size(1))
        token_scores = token_scores + instance_prior
        top_idx = token_scores.topk(self.max_prompt_tokens).indices
        return flattened_tokens[top_idx]

    def forward(
        self,
        roi_embeddings: torch.Tensor,
        roi_features: torch.Tensor,
        prompt_episode_class_ids: list[torch.Tensor],
        episode_dataset_class_ids: torch.Tensor,
    ) -> PromptMemory:
        roi_labels = torch.cat(prompt_episode_class_ids, dim=0)
        roi_tokens = self.token_proj(roi_features.flatten(2).transpose(1, 2))

        class_globals: list[torch.Tensor] = []
        class_tokens: list[torch.Tensor] = []
        dataset_class_ids: list[int] = []
        instance_counts: list[int] = []
        for class_id in torch.unique(roi_labels).tolist():
            class_mask = roi_labels == class_id
            class_embeddings = roi_embeddings[class_mask]
            class_instance_tokens = roi_tokens[class_mask]
            weights = torch.softmax(self.instance_score(class_embeddings).squeeze(-1), dim=0)
            fused_global = (weights.unsqueeze(-1) * class_embeddings).sum(dim=0)
            flattened_tokens = self._select_prompt_tokens(class_instance_tokens, fused_global, weights)
            class_globals.append(fused_global)
            class_tokens.append(flattened_tokens)
            dataset_class_ids.append(int(episode_dataset_class_ids[class_id].item()))
            instance_counts.append(int(class_mask.sum().item()))

        local_tokens, local_token_mask = pad_tensor_list(class_tokens, pad_value=0.0)
        return PromptMemory(
            dataset_class_ids=torch.tensor(dataset_class_ids, dtype=torch.long, device=roi_embeddings.device),
            global_vectors=torch.stack(class_globals, dim=0),
            local_tokens=local_tokens,
            local_token_mask=local_token_mask,
            instance_counts=torch.tensor(instance_counts, dtype=torch.long, device=roi_embeddings.device),
        )


class PromptConditionalROIHead(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        dropout = 0.1
        self.query_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.prompt_global_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.prompt_token_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.cross_attn = nn.MultiheadAttention(
            config.hidden_dim,
            num_heads=config.matcher_num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.match_head = nn.Sequential(
            nn.Linear(config.hidden_dim * 5, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(config.hidden_dim, 1),
        )
        self.quality_head = nn.Sequential(
            nn.Linear(config.hidden_dim * 5, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(config.hidden_dim, 1),
        )
        self.aux_classifier = nn.Sequential(
            nn.Linear(config.hidden_dim * 5, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(config.hidden_dim, 1),
        )
        self.objectness_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 1),
        )
        self.aux_background_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 1),
        )
        self.box_regressor = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 4),
        )

    def _build_pairwise_fusion(
        self,
        query_embeddings: torch.Tensor,
        prompt_memory: PromptMemory,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query_features = self.query_proj(query_embeddings)
        query_batch = query_features.unsqueeze(0)
        prompt_globals = self.prompt_global_proj(prompt_memory.global_vectors)
        prompt_tokens = self.prompt_token_proj(prompt_memory.local_tokens)

        fused_features: list[torch.Tensor] = []
        for class_idx in range(prompt_memory.global_vectors.size(0)):
            class_mask = prompt_memory.local_token_mask[class_idx]
            class_tokens = prompt_tokens[class_idx, class_mask].unsqueeze(0)
            attended_tokens, _ = self.cross_attn(query_batch, class_tokens, class_tokens, need_weights=False)
            attended_tokens = attended_tokens.squeeze(0)
            class_global = prompt_globals[class_idx].unsqueeze(0).expand_as(attended_tokens)
            fused_features.append(
                torch.cat(
                    (
                        query_features,
                        attended_tokens,
                        class_global,
                        query_features * attended_tokens,
                        query_features * class_global,
                    ),
                    dim=-1,
                )
            )
        return query_features, torch.stack(fused_features, dim=1)

    def forward(
        self,
        query_embeddings: torch.Tensor,
        prompt_memory: PromptMemory,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        num_prompt_classes = prompt_memory.global_vectors.size(0)
        if query_embeddings.numel() == 0:
            empty_logits = query_embeddings.new_empty((0, num_prompt_classes + 1))
            empty_match_logits = query_embeddings.new_empty((0, num_prompt_classes))
            empty_quality_logits = query_embeddings.new_empty((0, num_prompt_classes))
            empty_objectness = query_embeddings.new_empty((0,))
            empty_scores = query_embeddings.new_empty((0, num_prompt_classes))
            empty_deltas = query_embeddings.new_empty((0, 4))
            return empty_logits, empty_match_logits, empty_quality_logits, empty_objectness, empty_deltas, empty_scores

        query_features, fused_features = self._build_pairwise_fusion(query_embeddings, prompt_memory)
        match_logits = self.match_head(fused_features).squeeze(-1)
        quality_logits = self.quality_head(fused_features).squeeze(-1)
        aux_prompt_logits = self.aux_classifier(fused_features).squeeze(-1)
        objectness_logits = self.objectness_head(query_features).squeeze(-1)
        background_logit = self.aux_background_head(query_features)
        classification_logits = torch.cat((background_logit, aux_prompt_logits), dim=-1)
        scores = quality_logits.sigmoid()
        box_deltas = self.box_regressor(query_features)
        return classification_logits, match_logits, quality_logits, objectness_logits, box_deltas, scores


class PromptConditionedDetector(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.image_size = config.image_size
        self.backbone = build_backbone(config)
        self.roi_pool = MultiScaleRoIAlign(
            featmap_names=["0", "1", "2"],
            output_size=config.roi_size,
            sampling_ratio=2,
        )
        self.roi_box_head = TwoMLPHead(config.hidden_dim * config.roi_size * config.roi_size, config.hidden_dim)
        self.prompt_encoder = PromptSetEncoder(config)
        self.roi_head = PromptConditionalROIHead(config)
        anchor_sizes = ((32,), (64,), (128,))
        aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)
        self.anchor_generator = AnchorGenerator(sizes=anchor_sizes, aspect_ratios=aspect_ratios)
        anchors_per_location = self.anchor_generator.num_anchors_per_location()[0]
        self.rpn_head = RPNHead(config.hidden_dim, anchors_per_location)
        self.rpn = RegionProposalNetwork(
            self.anchor_generator,
            self.rpn_head,
            fg_iou_thresh=0.7,
            bg_iou_thresh=0.3,
            batch_size_per_image=256,
            positive_fraction=0.5,
            pre_nms_top_n={"training": 1000, "testing": 1000},
            post_nms_top_n={
                "training": 300,
                "testing": 300,
            },
            nms_thresh=0.7,
        )
        self.box_coder = BoxCoder(weights=(10.0, 10.0, 5.0, 5.0))

    def _multiscale_dict(self, multiscale_features: list[torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
        return OrderedDict((str(level), feature) for level, feature in enumerate(multiscale_features))

    def _split_prompt_features(
        self,
        prompt_features: OrderedDict[str, torch.Tensor],
        prompt_counts: list[int],
    ) -> list[OrderedDict[str, torch.Tensor]]:
        split_features = {
            name: list(feature.split(prompt_counts, dim=0))
            for name, feature in prompt_features.items()
        }
        return [
            OrderedDict((name, split_features[name][episode_idx]) for name in prompt_features.keys())
            for episode_idx in range(len(prompt_counts))
        ]

    def _encode_prompt_memory(
        self,
        prompt_feature_dict: OrderedDict[str, torch.Tensor],
        episode: EpisodeSample,
    ) -> PromptMemory:
        image_shapes = [(self.image_size, self.image_size)] * episode.prompt_images.size(0)
        prompt_abs_boxes = [boxes * float(self.image_size) for boxes in episode.prompt_boxes]
        pooled_features = self.roi_pool(prompt_feature_dict, prompt_abs_boxes, image_shapes)
        roi_embeddings = self.roi_box_head(pooled_features)
        return self.prompt_encoder(
            roi_embeddings,
            pooled_features,
            episode.prompt_episode_class_ids,
            episode.episode_dataset_class_ids,
        )

    def _subset_prompt_memory(self, prompt_memory: PromptMemory, keep_idx: torch.Tensor) -> PromptMemory | None:
        if keep_idx.numel() == 0:
            return None
        return PromptMemory(
            dataset_class_ids=prompt_memory.dataset_class_ids[keep_idx],
            global_vectors=prompt_memory.global_vectors[keep_idx],
            local_tokens=prompt_memory.local_tokens[keep_idx],
            local_token_mask=prompt_memory.local_token_mask[keep_idx],
            instance_counts=prompt_memory.instance_counts[keep_idx],
        )

    def _select_counterfactual_prompt_memory(
        self,
        current_episode: EpisodeSample,
        prompt_memories: list[PromptMemory],
        current_index: int,
    ) -> PromptMemory | None:
        if len(prompt_memories) <= 1:
            return None
        current_dataset_class_ids = set(current_episode.episode_dataset_class_ids.tolist())
        for offset in range(1, len(prompt_memories)):
            candidate = prompt_memories[(current_index + offset) % len(prompt_memories)]
            keep_idx = torch.nonzero(
                ~torch.isin(
                    candidate.dataset_class_ids,
                    candidate.dataset_class_ids.new_tensor(list(current_dataset_class_ids)),
                ),
                as_tuple=False,
            ).squeeze(-1)
            subset = self._subset_prompt_memory(candidate, keep_idx)
            if subset is not None:
                return subset
        return None

    def _decode_boxes(self, proposal_boxes_abs: torch.Tensor, box_deltas: torch.Tensor) -> torch.Tensor:
        if proposal_boxes_abs.numel() == 0:
            return proposal_boxes_abs.new_empty((0, 4))
        decoded = self.box_coder.decode(box_deltas, [proposal_boxes_abs]).reshape(-1, 4)
        return clip_boxes_to_image(decoded, (self.image_size, self.image_size))

    def forward(self, episodes: list[EpisodeSample]) -> list[EpisodePrediction]:
        if not episodes:
            return []

        prompt_counts = [episode.prompt_images.size(0) for episode in episodes]
        all_prompt_images = torch.cat([episode.prompt_images for episode in episodes], dim=0)
        prompt_backbone_outputs = self.backbone(all_prompt_images)
        prompt_feature_dicts = self._split_prompt_features(
            self._multiscale_dict(prompt_backbone_outputs["multiscale"]),
            prompt_counts,
        )
        prompt_memories = [
            self._encode_prompt_memory(prompt_feature_dict, episode)
            for prompt_feature_dict, episode in zip(prompt_feature_dicts, episodes)
        ]

        query_images = torch.stack([episode.query_image for episode in episodes], dim=0)
        query_backbone_outputs = self.backbone(query_images)
        query_feature_dict = self._multiscale_dict(query_backbone_outputs["multiscale"])
        image_shapes = [(self.image_size, self.image_size)] * len(episodes)
        image_list = ImageList(query_images, image_shapes)
        rpn_targets = None
        if self.training:
            rpn_targets = [{"boxes": episode.query_all_boxes * float(self.image_size)} for episode in episodes]
        proposal_boxes_abs_list, rpn_loss_dict = self.rpn(image_list, query_feature_dict, rpn_targets)
        batch_size = max(len(episodes), 1)
        shared_aux_losses = {
            "loss_rpn_objectness": rpn_loss_dict.get("loss_objectness", query_images.new_tensor(0.0)) / batch_size,
            "loss_rpn_box_reg": rpn_loss_dict.get("loss_rpn_box_reg", query_images.new_tensor(0.0)) / batch_size,
        }

        predictions: list[EpisodePrediction] = []
        for episode_idx, (episode, prompt_memory, proposal_boxes_abs) in enumerate(
            zip(episodes, prompt_memories, proposal_boxes_abs_list)
        ):
            single_feature_dict = OrderedDict(
                (name, feature[episode_idx : episode_idx + 1]) for name, feature in query_feature_dict.items()
            )
            pooled_features = self.roi_pool(single_feature_dict, [proposal_boxes_abs], [(self.image_size, self.image_size)])
            roi_embeddings = self.roi_box_head(pooled_features)
            classification_logits, match_logits, quality_logits, objectness_logits, box_deltas, scores = self.roi_head(
                roi_embeddings,
                prompt_memory,
            )
            counterfactual_match_logits = None
            counterfactual_quality_logits = None
            counterfactual_prompt_memory = self._select_counterfactual_prompt_memory(
                episode,
                prompt_memories,
                episode_idx,
            )
            if counterfactual_prompt_memory is not None:
                _, counterfactual_match_logits, counterfactual_quality_logits, _, _, _ = self.roi_head(
                    roi_embeddings,
                    counterfactual_prompt_memory,
                )
            refined_boxes_abs = self._decode_boxes(proposal_boxes_abs, box_deltas)
            predictions.append(
                EpisodePrediction(
                    proposal_boxes_xyxy=normalize_boxes_xyxy(proposal_boxes_abs, self.image_size),
                    pred_boxes_xyxy=normalize_boxes_xyxy(refined_boxes_abs, self.image_size),
                    class_logits=classification_logits,
                    match_logits=match_logits,
                    quality_logits=quality_logits,
                    objectness_logits=objectness_logits,
                    box_deltas=box_deltas,
                    scores=scores,
                    prompt_memory=prompt_memory,
                    counterfactual_match_logits=counterfactual_match_logits,
                    counterfactual_quality_logits=counterfactual_quality_logits,
                    aux_losses=shared_aux_losses,
                )
            )
        return predictions
