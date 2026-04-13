from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou

from fs_prompt_det.structures import EpisodePrediction, EpisodeSample
from fs_prompt_det.utils import giou_loss


def _sample_indices(
    labels: torch.Tensor,
    batch_size_per_image: int,
    positive_fraction: float,
) -> torch.Tensor:
    positive = torch.nonzero(labels > 0, as_tuple=False).squeeze(-1)
    negative = torch.nonzero(labels == 0, as_tuple=False).squeeze(-1)
    num_pos = min(int(batch_size_per_image * positive_fraction), int(positive.numel()))
    num_neg = min(batch_size_per_image - num_pos, int(negative.numel()))
    if positive.numel() > 0 and num_pos > 0:
        perm = torch.randperm(positive.numel(), device=labels.device)[:num_pos]
        positive = positive[perm]
    else:
        positive = positive[:0]
    if negative.numel() > 0 and num_neg > 0:
        perm = torch.randperm(negative.numel(), device=labels.device)[:num_neg]
        negative = negative[perm]
    else:
        negative = negative[:0]
    return torch.cat((positive, negative), dim=0)


def _assign_roi_targets(
    proposal_boxes: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_episode_class_ids: torch.Tensor,
    fg_iou_thresh: float,
    bg_iou_thresh: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_proposals = proposal_boxes.size(0)
    labels = torch.zeros(num_proposals, dtype=torch.long, device=proposal_boxes.device)
    matched_gt = torch.full((num_proposals,), -1, dtype=torch.long, device=proposal_boxes.device)
    if gt_boxes.numel() == 0 or num_proposals == 0:
        return labels, matched_gt

    ious = box_iou(proposal_boxes, gt_boxes)
    max_iou, gt_idx = ious.max(dim=1)
    positive_mask = max_iou >= fg_iou_thresh
    ignore_mask = (max_iou >= bg_iou_thresh) & ~positive_mask
    labels[ignore_mask] = -1
    if positive_mask.any():
        matched_gt[positive_mask] = gt_idx[positive_mask]
        labels[positive_mask] = gt_episode_class_ids[gt_idx[positive_mask]] + 1
    return labels, matched_gt


class PromptDetectionLoss(nn.Module):
    def __init__(
        self,
        rpn_objectness_weight: float = 1.0,
        rpn_box_weight: float = 1.0,
        classification_weight: float = 2.0,
        box_l1_weight: float = 3.0,
        box_giou_weight: float = 1.5,
        roi_fg_iou_thresh: float = 0.5,
        roi_bg_iou_thresh: float = 0.4,
        roi_batch_size_per_image: int = 256,
        roi_positive_fraction: float = 0.25,
    ) -> None:
        super().__init__()
        self.rpn_objectness_weight = rpn_objectness_weight
        self.rpn_box_weight = rpn_box_weight
        self.classification_weight = classification_weight
        self.box_l1_weight = box_l1_weight
        self.box_giou_weight = box_giou_weight
        self.roi_fg_iou_thresh = roi_fg_iou_thresh
        self.roi_bg_iou_thresh = roi_bg_iou_thresh
        self.roi_batch_size_per_image = roi_batch_size_per_image
        self.roi_positive_fraction = roi_positive_fraction

    def forward(
        self,
        predictions: list[EpisodePrediction],
        episodes: list[EpisodeSample],
    ) -> dict[str, torch.Tensor]:
        device = predictions[0].pred_boxes_xyxy.device
        total_rpn_objectness = torch.tensor(0.0, device=device)
        total_rpn_box = torch.tensor(0.0, device=device)
        total_classification = torch.tensor(0.0, device=device)
        total_box_l1 = torch.tensor(0.0, device=device)
        total_box_giou = torch.tensor(0.0, device=device)

        for prediction, episode in zip(predictions, episodes):
            total_rpn_objectness = total_rpn_objectness + prediction.aux_losses.get(
                "loss_rpn_objectness",
                torch.tensor(0.0, device=device),
            )
            total_rpn_box = total_rpn_box + prediction.aux_losses.get(
                "loss_rpn_box_reg",
                torch.tensor(0.0, device=device),
            )
            labels, matched_gt = _assign_roi_targets(
                prediction.proposal_boxes_xyxy,
                episode.query_boxes,
                episode.query_episode_class_ids,
                fg_iou_thresh=self.roi_fg_iou_thresh,
                bg_iou_thresh=self.roi_bg_iou_thresh,
            )
            sampled_idx = _sample_indices(
                labels,
                batch_size_per_image=self.roi_batch_size_per_image,
                positive_fraction=self.roi_positive_fraction,
            )
            if sampled_idx.numel() == 0:
                total_classification = total_classification + prediction.class_logits.sum() * 0.0
                total_box_l1 = total_box_l1 + prediction.box_deltas.sum() * 0.0
                total_box_giou = total_box_giou + prediction.pred_boxes_xyxy.sum() * 0.0
                continue

            sampled_labels = labels[sampled_idx]
            total_classification = total_classification + F.cross_entropy(
                prediction.class_logits[sampled_idx],
                sampled_labels,
            )

            positive_idx = sampled_idx[sampled_labels > 0]
            if positive_idx.numel() == 0:
                total_box_l1 = total_box_l1 + prediction.box_deltas.sum() * 0.0
                total_box_giou = total_box_giou + prediction.pred_boxes_xyxy.sum() * 0.0
                continue
            gt_idx = matched_gt[positive_idx]
            pred_boxes = prediction.pred_boxes_xyxy[positive_idx]
            gt_boxes = episode.query_boxes[gt_idx]
            total_box_l1 = total_box_l1 + F.l1_loss(pred_boxes, gt_boxes)
            total_box_giou = total_box_giou + giou_loss(pred_boxes, gt_boxes)

        batch_size = max(len(predictions), 1)
        total_loss = (
            self.rpn_objectness_weight * total_rpn_objectness
            + self.rpn_box_weight * total_rpn_box
            + self.classification_weight * total_classification
            + self.box_l1_weight * total_box_l1
            + self.box_giou_weight * total_box_giou
        ) / batch_size
        return {
            "loss": total_loss,
            "loss_rpn_objectness": total_rpn_objectness / batch_size,
            "loss_rpn_box_reg": total_rpn_box / batch_size,
            "loss_classification": total_classification / batch_size,
            "loss_box_l1": total_box_l1 / batch_size,
            "loss_box_giou": total_box_giou / batch_size,
        }
