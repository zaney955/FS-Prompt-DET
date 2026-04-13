from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fs_prompt_det.structures import EpisodePrediction, EpisodeSample
from fs_prompt_det.utils import giou_loss, greedy_match, sigmoid_focal_binary_loss


class PromptDetectionLoss(nn.Module):
    def __init__(
        self,
        objectness_weight: float = 1.0,
        classification_weight: float = 1.0,
        box_l1_weight: float = 5.0,
        box_giou_weight: float = 2.0,
        background_class_weight: float = 1.0,
        non_prompt_class_weight: float = 0.25,
        supervise_non_prompt_as_negative: bool = True,
    ) -> None:
        super().__init__()
        self.objectness_weight = objectness_weight
        self.classification_weight = classification_weight
        self.box_l1_weight = box_l1_weight
        self.box_giou_weight = box_giou_weight
        self.background_class_weight = background_class_weight
        self.non_prompt_class_weight = non_prompt_class_weight
        self.supervise_non_prompt_as_negative = supervise_non_prompt_as_negative

    def forward(
        self,
        predictions: list[EpisodePrediction],
        episodes: list[EpisodeSample],
    ) -> dict[str, torch.Tensor]:
        total_objectness = torch.tensor(0.0, device=predictions[0].pred_boxes.device)
        total_classification = torch.tensor(0.0, device=predictions[0].pred_boxes.device)
        total_box_l1 = torch.tensor(0.0, device=predictions[0].pred_boxes.device)
        total_box_giou = torch.tensor(0.0, device=predictions[0].pred_boxes.device)

        for prediction, episode in zip(predictions, episodes):
            num_queries, num_classes = prediction.class_logits.shape
            matched_pred_idx, matched_gt_idx = greedy_match(prediction.pred_boxes_xyxy, episode.query_all_boxes)

            objectness_targets = torch.zeros(num_queries, device=prediction.objectness_logits.device)
            if matched_pred_idx.numel() > 0:
                objectness_targets[matched_pred_idx] = 1.0
            objectness_weights = torch.ones_like(objectness_targets)
            total_objectness = total_objectness + sigmoid_focal_binary_loss(
                prediction.objectness_logits,
                objectness_targets,
                weights=objectness_weights,
            )

            class_targets = torch.zeros_like(prediction.class_logits)
            class_weights = torch.full_like(prediction.class_logits, self.background_class_weight)
            dataset_to_episode = {
                int(dataset_class_id.item()): int(episode_class_id)
                for episode_class_id, dataset_class_id in enumerate(episode.episode_dataset_class_ids)
            }
            if matched_pred_idx.numel() > 0:
                matched_gt_dataset_ids = episode.query_all_dataset_class_ids[matched_gt_idx]
                for pred_idx, gt_dataset_id in zip(matched_pred_idx.tolist(), matched_gt_dataset_ids.tolist()):
                    if gt_dataset_id in dataset_to_episode:
                        episode_class_id = dataset_to_episode[gt_dataset_id]
                        class_targets[pred_idx, episode_class_id] = 1.0
                        class_weights[pred_idx, :] = 1.0
                    elif self.supervise_non_prompt_as_negative:
                        class_weights[pred_idx, :] = self.non_prompt_class_weight
                    else:
                        class_weights[pred_idx, :] = 0.0
            total_classification = total_classification + sigmoid_focal_binary_loss(
                prediction.class_logits,
                class_targets,
                weights=class_weights,
            )

            if matched_pred_idx.numel() > 0:
                matched_pred_boxes = prediction.pred_boxes_xyxy[matched_pred_idx]
                matched_gt_boxes = episode.query_all_boxes[matched_gt_idx]
                total_box_l1 = total_box_l1 + F.l1_loss(matched_pred_boxes, matched_gt_boxes)
                total_box_giou = total_box_giou + giou_loss(matched_pred_boxes, matched_gt_boxes)

        batch_size = max(len(predictions), 1)
        total_loss = (
            self.objectness_weight * total_objectness
            + self.classification_weight * total_classification
            + self.box_l1_weight * total_box_l1
            + self.box_giou_weight * total_box_giou
        ) / batch_size
        return {
            "loss": total_loss,
            "loss_objectness": total_objectness / batch_size,
            "loss_classification": total_classification / batch_size,
            "loss_box_l1": total_box_l1 / batch_size,
            "loss_box_giou": total_box_giou / batch_size,
        }

