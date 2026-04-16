from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou

from fs_prompt_det.structures import EpisodePrediction, EpisodeSample
from fs_prompt_det.utils import giou_loss, sigmoid_focal_binary_loss, varifocal_loss


def _sample_indices(
    labels: torch.Tensor,
    batch_size_per_image: int,
    positive_fraction: float,
    hard_negative_mask: torch.Tensor | None = None,
    hard_negative_ratio: float = 0.75,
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
        hard_negative = negative[:0]
        easy_negative = negative
        if hard_negative_mask is not None:
            hard_negative = negative[hard_negative_mask[negative]]
            easy_negative = negative[~hard_negative_mask[negative]]
        num_hard = min(int(round(num_neg * hard_negative_ratio)), int(hard_negative.numel()))
        num_easy = min(num_neg - num_hard, int(easy_negative.numel()))
        if num_hard > 0:
            perm = torch.randperm(hard_negative.numel(), device=labels.device)[:num_hard]
            hard_negative = hard_negative[perm]
        else:
            hard_negative = hard_negative[:0]
        remaining = num_neg - num_hard
        if remaining > 0 and easy_negative.numel() > 0:
            perm = torch.randperm(easy_negative.numel(), device=labels.device)[: min(remaining, easy_negative.numel())]
            easy_negative = easy_negative[perm]
        else:
            easy_negative = easy_negative[:0]
        if hard_negative.numel() + easy_negative.numel() < num_neg and hard_negative_mask is not None:
            leftover = negative[~torch.isin(negative, torch.cat((hard_negative, easy_negative), dim=0))]
            if leftover.numel() > 0:
                perm = torch.randperm(leftover.numel(), device=labels.device)[
                    : min(num_neg - hard_negative.numel() - easy_negative.numel(), leftover.numel())
                ]
                leftover = leftover[perm]
                negative = torch.cat((hard_negative, easy_negative, leftover), dim=0)
            else:
                negative = torch.cat((hard_negative, easy_negative), dim=0)
        else:
            negative = torch.cat((hard_negative, easy_negative), dim=0)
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


def _non_prompt_hard_negative_mask(
    proposal_boxes: torch.Tensor,
    all_gt_boxes: torch.Tensor,
    all_gt_dataset_ids: torch.Tensor,
    prompt_dataset_ids: torch.Tensor,
    iou_thresh: float,
) -> torch.Tensor:
    if proposal_boxes.numel() == 0 or all_gt_boxes.numel() == 0:
        return torch.zeros(proposal_boxes.size(0), dtype=torch.bool, device=proposal_boxes.device)
    ious = box_iou(proposal_boxes, all_gt_boxes)
    max_iou, gt_idx = ious.max(dim=1)
    overlaps = max_iou >= iou_thresh
    if not overlaps.any():
        return overlaps
    prompt_id_set = set(prompt_dataset_ids.tolist())
    matched_dataset_ids = all_gt_dataset_ids[gt_idx[overlaps]]
    non_prompt = torch.tensor(
        [int(dataset_id.item()) not in prompt_id_set for dataset_id in matched_dataset_ids],
        device=proposal_boxes.device,
        dtype=torch.bool,
    )
    result = torch.zeros_like(overlaps)
    result[torch.nonzero(overlaps, as_tuple=False).squeeze(-1)] = non_prompt
    return result


def _assign_binary_targets(
    proposal_boxes: torch.Tensor,
    gt_boxes: torch.Tensor,
    fg_iou_thresh: float,
    bg_iou_thresh: float,
) -> torch.Tensor:
    num_proposals = proposal_boxes.size(0)
    labels = torch.full((num_proposals,), -1, dtype=torch.long, device=proposal_boxes.device)
    if num_proposals == 0:
        return labels
    if gt_boxes.numel() == 0:
        return labels.fill_(0)

    ious = box_iou(proposal_boxes, gt_boxes)
    max_iou = ious.max(dim=1).values
    labels[max_iou < bg_iou_thresh] = 0
    labels[max_iou >= fg_iou_thresh] = 1
    return labels


def _diag_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    if boxes_a.numel() == 0 or boxes_b.numel() == 0:
        return boxes_a.new_empty((0,))
    return box_iou(boxes_a, boxes_b).diag()


class PromptDetectionLoss(nn.Module):
    def __init__(
        self,
        rpn_objectness_weight: float = 1.0,
        rpn_box_weight: float = 1.0,
        classification_weight: float = 2.0,
        quality_weight: float = 2.0,
        objectness_weight: float = 1.0,
        aux_classification_weight: float = 0.5,
        box_l1_weight: float = 3.0,
        box_giou_weight: float = 1.5,
        roi_fg_iou_thresh: float = 0.5,
        roi_bg_iou_thresh: float = 0.4,
        roi_batch_size_per_image: int = 256,
        roi_positive_fraction: float = 0.25,
        hard_negative_iou_thresh: float = 0.5,
        hard_negative_ratio: float = 0.75,
        bg_margin: float = 0.5,
        class_margin: float = 0.25,
        bg_margin_weight: float = 0.5,
        class_margin_weight: float = 0.5,
        non_prompt_suppression_weight: float = 0.5,
        counterfactual_prompt_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.rpn_objectness_weight = rpn_objectness_weight
        self.rpn_box_weight = rpn_box_weight
        self.classification_weight = classification_weight
        self.quality_weight = quality_weight
        self.objectness_weight = objectness_weight
        self.aux_classification_weight = aux_classification_weight
        self.box_l1_weight = box_l1_weight
        self.box_giou_weight = box_giou_weight
        self.roi_fg_iou_thresh = roi_fg_iou_thresh
        self.roi_bg_iou_thresh = roi_bg_iou_thresh
        self.roi_batch_size_per_image = roi_batch_size_per_image
        self.roi_positive_fraction = roi_positive_fraction
        self.hard_negative_iou_thresh = hard_negative_iou_thresh
        self.hard_negative_ratio = hard_negative_ratio
        self.bg_margin = bg_margin
        self.class_margin = class_margin
        self.bg_margin_weight = bg_margin_weight
        self.class_margin_weight = class_margin_weight
        self.non_prompt_suppression_weight = non_prompt_suppression_weight
        self.counterfactual_prompt_weight = counterfactual_prompt_weight

    def forward(
        self,
        predictions: list[EpisodePrediction],
        episodes: list[EpisodeSample],
    ) -> dict[str, torch.Tensor]:
        device = predictions[0].pred_boxes_xyxy.device
        total_rpn_objectness = torch.tensor(0.0, device=device)
        total_rpn_box = torch.tensor(0.0, device=device)
        total_classification = torch.tensor(0.0, device=device)
        total_quality = torch.tensor(0.0, device=device)
        total_objectness = torch.tensor(0.0, device=device)
        total_aux_classification = torch.tensor(0.0, device=device)
        total_box_l1 = torch.tensor(0.0, device=device)
        total_box_giou = torch.tensor(0.0, device=device)
        total_bg_margin = torch.tensor(0.0, device=device)
        total_class_margin = torch.tensor(0.0, device=device)
        total_non_prompt_suppression = torch.tensor(0.0, device=device)
        total_counterfactual_prompt = torch.tensor(0.0, device=device)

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
            objectness_labels = _assign_binary_targets(
                prediction.proposal_boxes_xyxy,
                episode.query_all_boxes,
                fg_iou_thresh=self.roi_fg_iou_thresh,
                bg_iou_thresh=self.roi_bg_iou_thresh,
            )
            hard_negative_mask = _non_prompt_hard_negative_mask(
                prediction.proposal_boxes_xyxy,
                episode.query_all_boxes,
                episode.query_all_dataset_class_ids,
                episode.episode_dataset_class_ids,
                iou_thresh=self.hard_negative_iou_thresh,
            )
            sampled_idx = _sample_indices(
                labels,
                batch_size_per_image=self.roi_batch_size_per_image,
                positive_fraction=self.roi_positive_fraction,
                hard_negative_mask=hard_negative_mask,
                hard_negative_ratio=self.hard_negative_ratio,
            )
            objectness_valid_mask = objectness_labels >= 0
            if objectness_valid_mask.any():
                total_objectness = total_objectness + sigmoid_focal_binary_loss(
                    prediction.objectness_logits[objectness_valid_mask],
                    objectness_labels[objectness_valid_mask].float(),
                )
            else:
                total_objectness = total_objectness + prediction.objectness_logits.sum() * 0.0

            if prediction.counterfactual_match_logits is not None and prediction.counterfactual_match_logits.numel() > 0:
                total_counterfactual_prompt = total_counterfactual_prompt + sigmoid_focal_binary_loss(
                    prediction.counterfactual_match_logits,
                    torch.zeros_like(prediction.counterfactual_match_logits),
                )
                if prediction.counterfactual_quality_logits is not None and prediction.counterfactual_quality_logits.numel() > 0:
                    total_counterfactual_prompt = total_counterfactual_prompt + varifocal_loss(
                        prediction.counterfactual_quality_logits,
                        torch.zeros_like(prediction.counterfactual_quality_logits),
                    )
            else:
                total_counterfactual_prompt = total_counterfactual_prompt + prediction.match_logits.sum() * 0.0

            if sampled_idx.numel() == 0:
                total_classification = total_classification + prediction.match_logits.sum() * 0.0
                total_quality = total_quality + prediction.quality_logits.sum() * 0.0
                total_aux_classification = total_aux_classification + prediction.class_logits.sum() * 0.0
                total_box_l1 = total_box_l1 + prediction.box_deltas.sum() * 0.0
                total_box_giou = total_box_giou + prediction.pred_boxes_xyxy.sum() * 0.0
                total_bg_margin = total_bg_margin + prediction.match_logits.sum() * 0.0
                total_class_margin = total_class_margin + prediction.match_logits.sum() * 0.0
                total_non_prompt_suppression = total_non_prompt_suppression + prediction.match_logits.sum() * 0.0
                continue

            sampled_labels = labels[sampled_idx]
            sampled_match_logits = prediction.match_logits[sampled_idx]
            sampled_quality_logits = prediction.quality_logits[sampled_idx]
            sampled_objectness_labels = objectness_labels[sampled_idx]
            sampled_hard_negative_mask = hard_negative_mask[sampled_idx]
            match_targets = torch.zeros_like(sampled_match_logits)
            quality_targets = torch.zeros_like(sampled_quality_logits)
            positive_mask = sampled_labels > 0
            if positive_mask.any():
                positive_labels = sampled_labels[positive_mask] - 1
                match_targets[positive_mask, positive_labels] = 1.0
            total_classification = total_classification + sigmoid_focal_binary_loss(
                sampled_match_logits,
                match_targets,
            )
            total_aux_classification = total_aux_classification + F.cross_entropy(
                prediction.class_logits[sampled_idx],
                sampled_labels,
            )

            if positive_mask.any():
                positive_logits = sampled_match_logits[positive_mask]
                positive_labels = sampled_labels[positive_mask] - 1
                positive_target_logits = positive_logits.gather(1, positive_labels.unsqueeze(1)).squeeze(1)
                if positive_logits.size(1) > 1:
                    other_prompt = positive_logits.masked_fill(
                        F.one_hot(positive_labels, num_classes=positive_logits.size(1)).bool(),
                        float("-inf"),
                    )
                    hardest_other = other_prompt.max(dim=1).values
                else:
                    hardest_other = positive_target_logits.new_zeros(positive_target_logits.shape)
                total_class_margin = total_class_margin + F.relu(
                    self.class_margin - (positive_target_logits - hardest_other)
                ).mean()
            else:
                total_class_margin = total_class_margin + sampled_match_logits.sum() * 0.0

            background_mask = (sampled_labels == 0) & (sampled_objectness_labels == 0)
            if background_mask.any():
                background_logits = sampled_match_logits[background_mask].max(dim=1).values
                total_bg_margin = total_bg_margin + F.relu(
                    self.bg_margin + background_logits
                ).mean()
            else:
                total_bg_margin = total_bg_margin + sampled_match_logits.sum() * 0.0

            non_prompt_mask = (sampled_labels == 0) & sampled_hard_negative_mask
            if non_prompt_mask.any():
                non_prompt_logits = sampled_match_logits[non_prompt_mask].max(dim=1).values
                total_non_prompt_suppression = total_non_prompt_suppression + F.relu(
                    self.bg_margin + non_prompt_logits
                ).mean()
            else:
                total_non_prompt_suppression = total_non_prompt_suppression + sampled_match_logits.sum() * 0.0

            positive_idx = sampled_idx[positive_mask]
            if positive_idx.numel() == 0:
                total_quality = total_quality + varifocal_loss(sampled_quality_logits, quality_targets)
                total_box_l1 = total_box_l1 + prediction.box_deltas.sum() * 0.0
                total_box_giou = total_box_giou + prediction.pred_boxes_xyxy.sum() * 0.0
                continue
            gt_idx = matched_gt[positive_idx]
            pred_boxes = prediction.pred_boxes_xyxy[positive_idx]
            proposal_boxes = prediction.proposal_boxes_xyxy[positive_idx]
            gt_boxes = episode.query_boxes[gt_idx]
            positive_quality = torch.maximum(
                _diag_iou(pred_boxes, gt_boxes),
                _diag_iou(proposal_boxes, gt_boxes),
            ).to(dtype=quality_targets.dtype).detach()
            quality_targets[positive_mask, positive_labels] = positive_quality
            total_quality = total_quality + varifocal_loss(sampled_quality_logits, quality_targets)
            total_box_l1 = total_box_l1 + F.l1_loss(pred_boxes, gt_boxes)
            total_box_giou = total_box_giou + giou_loss(pred_boxes, gt_boxes)

        batch_size = max(len(predictions), 1)
        total_loss = (
            self.rpn_objectness_weight * total_rpn_objectness
            + self.rpn_box_weight * total_rpn_box
            + self.classification_weight * total_classification
            + self.quality_weight * total_quality
            + self.objectness_weight * total_objectness
            + self.aux_classification_weight * total_aux_classification
            + self.box_l1_weight * total_box_l1
            + self.box_giou_weight * total_box_giou
            + self.bg_margin_weight * total_bg_margin
            + self.class_margin_weight * total_class_margin
            + self.non_prompt_suppression_weight * total_non_prompt_suppression
            + self.counterfactual_prompt_weight * total_counterfactual_prompt
        ) / batch_size
        return {
            "loss": total_loss,
            "loss_rpn_objectness": total_rpn_objectness / batch_size,
            "loss_rpn_box_reg": total_rpn_box / batch_size,
            "loss_classification": total_classification / batch_size,
            "loss_quality": total_quality / batch_size,
            "loss_objectness": total_objectness / batch_size,
            "loss_aux_classification": total_aux_classification / batch_size,
            "loss_box_l1": total_box_l1 / batch_size,
            "loss_box_giou": total_box_giou / batch_size,
            "loss_bg_margin": total_bg_margin / batch_size,
            "loss_class_margin": total_class_margin / batch_size,
            "loss_non_prompt_suppression": total_non_prompt_suppression / batch_size,
            "loss_counterfactual_prompt": total_counterfactual_prompt / batch_size,
        }
