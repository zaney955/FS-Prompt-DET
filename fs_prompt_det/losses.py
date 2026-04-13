from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fs_prompt_det.structures import EpisodePrediction, EpisodeSample
from fs_prompt_det.utils import dense_center_assign, giou_loss, sigmoid_focal_binary_loss


class PromptDetectionLoss(nn.Module):
    def __init__(
        self,
        objectness_weight: float = 1.0,
        classification_weight: float = 2.0,
        score_weight: float = 0.1,
        no_match_weight: float = 2.0,
        box_l1_weight: float = 3.0,
        box_giou_weight: float = 1.5,
        background_class_weight: float = 1.0,
        non_prompt_class_weight: float = 1.0,
        supervise_non_prompt_as_negative: bool = True,
        dense_topk: int = 9,
        center_sampling_radius: float = 0.5,
    ) -> None:
        super().__init__()
        self.objectness_weight = objectness_weight
        self.classification_weight = classification_weight
        self.score_weight = score_weight
        self.no_match_weight = no_match_weight
        self.box_l1_weight = box_l1_weight
        self.box_giou_weight = box_giou_weight
        self.background_class_weight = background_class_weight
        self.non_prompt_class_weight = non_prompt_class_weight
        self.supervise_non_prompt_as_negative = supervise_non_prompt_as_negative
        self.dense_topk = dense_topk
        self.center_sampling_radius = center_sampling_radius

    def forward(
        self,
        predictions: list[EpisodePrediction],
        episodes: list[EpisodeSample],
    ) -> dict[str, torch.Tensor]:
        total_objectness = torch.tensor(0.0, device=predictions[0].pred_boxes.device)
        total_classification = torch.tensor(0.0, device=predictions[0].pred_boxes.device)
        total_score = torch.tensor(0.0, device=predictions[0].pred_boxes.device)
        total_no_match = torch.tensor(0.0, device=predictions[0].pred_boxes.device)
        total_box_l1 = torch.tensor(0.0, device=predictions[0].pred_boxes.device)
        total_box_giou = torch.tensor(0.0, device=predictions[0].pred_boxes.device)

        for prediction, episode in zip(predictions, episodes):
            num_queries, num_classes = prediction.class_logits.shape
            assigned_gt = dense_center_assign(
                prediction.proposal_centers,
                episode.query_boxes,
                topk=self.dense_topk,
                center_radius=self.center_sampling_radius,
            )
            assigned_all_gt = dense_center_assign(
                prediction.proposal_centers,
                episode.query_all_boxes,
                topk=self.dense_topk,
                center_radius=self.center_sampling_radius,
            )
            positive_mask = assigned_gt >= 0
            matched_pred_idx = torch.nonzero(positive_mask, as_tuple=False).squeeze(-1)
            matched_gt_idx = assigned_gt[matched_pred_idx] if matched_pred_idx.numel() > 0 else assigned_gt.new_empty(0)

            objectness_targets = torch.zeros(num_queries, device=prediction.objectness_logits.device)
            objectness_weights = torch.ones_like(objectness_targets)
            if matched_pred_idx.numel() > 0:
                objectness_targets[matched_pred_idx] = 1.0
            non_prompt_mask = assigned_all_gt >= 0
            if episode.query_all_dataset_class_ids.numel() > 0 and non_prompt_mask.any():
                prompt_dataset_ids = set(episode.episode_dataset_class_ids.tolist())
                matched_all_dataset_ids = episode.query_all_dataset_class_ids[assigned_all_gt[non_prompt_mask]]
                non_prompt_indices = torch.nonzero(non_prompt_mask, as_tuple=False).squeeze(-1)
                ignore_indices = [
                    pred_idx
                    for pred_idx, dataset_id in zip(non_prompt_indices.tolist(), matched_all_dataset_ids.tolist())
                    if dataset_id not in prompt_dataset_ids
                ]
                if ignore_indices:
                    objectness_weights[ignore_indices] = 0.0
            total_objectness = total_objectness + sigmoid_focal_binary_loss(
                prediction.objectness_logits,
                objectness_targets,
                weights=objectness_weights,
            )

            class_targets = torch.zeros_like(prediction.class_logits)
            class_weights = torch.full_like(prediction.class_logits, self.background_class_weight)
            no_match_targets = torch.ones(num_queries, device=prediction.no_match_logit.device)
            if matched_pred_idx.numel() > 0:
                matched_gt_episode_ids = episode.query_episode_class_ids[matched_gt_idx]
                for pred_idx, episode_class_id in zip(matched_pred_idx.tolist(), matched_gt_episode_ids.tolist()):
                    class_targets[pred_idx, episode_class_id] = 1.0
                    class_weights[pred_idx, :] = 1.0
                    no_match_targets[pred_idx] = 0.0
            total_classification = total_classification + sigmoid_focal_binary_loss(
                prediction.class_logits,
                class_targets,
                weights=class_weights,
            )
            total_score = total_score + sigmoid_focal_binary_loss(
                prediction.score_logits,
                class_targets,
                weights=class_weights * 0.25,
            )
            total_no_match = total_no_match + sigmoid_focal_binary_loss(
                prediction.no_match_logit,
                no_match_targets,
            )

            if matched_pred_idx.numel() > 0:
                matched_pred_boxes = prediction.pred_boxes_xyxy[matched_pred_idx]
                matched_gt_boxes = episode.query_boxes[matched_gt_idx]
                total_box_l1 = total_box_l1 + F.l1_loss(matched_pred_boxes, matched_gt_boxes)
                total_box_giou = total_box_giou + giou_loss(matched_pred_boxes, matched_gt_boxes)

        batch_size = max(len(predictions), 1)
        total_loss = (
            self.objectness_weight * total_objectness
            + self.classification_weight * total_classification
            + self.score_weight * total_score
            + self.no_match_weight * total_no_match
            + self.box_l1_weight * total_box_l1
            + self.box_giou_weight * total_box_giou
        ) / batch_size
        return {
            "loss": total_loss,
            "loss_objectness": total_objectness / batch_size,
            "loss_classification": total_classification / batch_size,
            "loss_score": total_score / batch_size,
            "loss_no_match": total_no_match / batch_size,
            "loss_box_l1": total_box_l1 / batch_size,
            "loss_box_giou": total_box_giou / batch_size,
        }
