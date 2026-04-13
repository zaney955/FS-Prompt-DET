from __future__ import annotations

import random
from dataclasses import fields, is_dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F
from torchvision.ops import box_iou, generalized_box_iou


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resize_boxes_xyxy(boxes: torch.Tensor, old_size: tuple[int, int], new_size: int) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)
    old_w, old_h = old_size
    scale = torch.tensor(
        [new_size / old_w, new_size / old_h, new_size / old_w, new_size / old_h],
        dtype=boxes.dtype,
        device=boxes.device,
    )
    boxes = boxes * scale
    return boxes.clamp(0, float(new_size))


def normalize_boxes_xyxy(boxes: torch.Tensor, image_size: int) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)
    return (boxes / float(image_size)).clamp(0.0, 1.0)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(((x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1), dim=-1)


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack((cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), dim=-1)


def move_to_device(value: Any, device: torch.device | str) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if is_dataclass(value):
        kwargs = {field.name: move_to_device(getattr(value, field.name), device) for field in fields(value)}
        return replace(value, **kwargs)
    return value


def pad_tensor_list(tensors: list[torch.Tensor], pad_value: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    if not tensors:
        empty = torch.empty(0, 0, 0)
        return empty, torch.empty(0, 0, dtype=torch.bool)
    max_len = max(tensor.size(0) for tensor in tensors)
    trailing_shape = tensors[0].shape[1:]
    padded = tensors[0].new_full((len(tensors), max_len, *trailing_shape), pad_value)
    mask = torch.zeros((len(tensors), max_len), dtype=torch.bool, device=tensors[0].device)
    for idx, tensor in enumerate(tensors):
        padded[idx, : tensor.size(0)] = tensor
        mask[idx, : tensor.size(0)] = True
    return padded, mask


def greedy_match(
    pred_boxes_xyxy: torch.Tensor,
    gt_boxes_xyxy: torch.Tensor,
    cost_iou_weight: float = 2.0,
    cost_l1_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if pred_boxes_xyxy.numel() == 0 or gt_boxes_xyxy.numel() == 0:
        return (
            torch.empty(0, dtype=torch.long, device=pred_boxes_xyxy.device),
            torch.empty(0, dtype=torch.long, device=pred_boxes_xyxy.device),
        )
    ious = box_iou(pred_boxes_xyxy, gt_boxes_xyxy)
    l1 = torch.cdist(pred_boxes_xyxy, gt_boxes_xyxy, p=1)
    cost = cost_l1_weight * l1 + cost_iou_weight * (1.0 - ious)
    matched_preds: list[int] = []
    matched_gts: list[int] = []
    used_preds: set[int] = set()
    used_gts: set[int] = set()
    flat_cost = cost.flatten()
    order = torch.argsort(flat_cost)
    num_gts = gt_boxes_xyxy.size(0)
    for flat_idx in order.tolist():
        pred_idx = flat_idx // num_gts
        gt_idx = flat_idx % num_gts
        if pred_idx in used_preds or gt_idx in used_gts:
            continue
        used_preds.add(pred_idx)
        used_gts.add(gt_idx)
        matched_preds.append(pred_idx)
        matched_gts.append(gt_idx)
        if len(used_gts) == num_gts:
            break
    return (
        torch.tensor(matched_preds, dtype=torch.long, device=pred_boxes_xyxy.device),
        torch.tensor(matched_gts, dtype=torch.long, device=pred_boxes_xyxy.device),
    )


def dense_center_assign(
    proposal_centers: torch.Tensor,
    gt_boxes_xyxy: torch.Tensor,
    topk: int = 9,
    center_radius: float = 0.5,
) -> torch.Tensor:
    if proposal_centers.numel() == 0 or gt_boxes_xyxy.numel() == 0:
        return torch.full((proposal_centers.size(0),), -1, dtype=torch.long, device=proposal_centers.device)

    gt_centers = torch.stack(
        (
            (gt_boxes_xyxy[:, 0] + gt_boxes_xyxy[:, 2]) * 0.5,
            (gt_boxes_xyxy[:, 1] + gt_boxes_xyxy[:, 3]) * 0.5,
        ),
        dim=-1,
    )
    gt_sizes = (gt_boxes_xyxy[:, 2:] - gt_boxes_xyxy[:, :2]).clamp_min(1e-4)

    proposal_x = proposal_centers[:, 0:1]
    proposal_y = proposal_centers[:, 1:2]
    inside_box = (
        (proposal_x >= gt_boxes_xyxy[:, 0])
        & (proposal_y >= gt_boxes_xyxy[:, 1])
        & (proposal_x <= gt_boxes_xyxy[:, 2])
        & (proposal_y <= gt_boxes_xyxy[:, 3])
    )

    center_half = 0.5 * gt_sizes * center_radius
    center_box_min = gt_centers - center_half
    center_box_max = gt_centers + center_half
    inside_center = (
        (proposal_x >= center_box_min[:, 0])
        & (proposal_y >= center_box_min[:, 1])
        & (proposal_x <= center_box_max[:, 0])
        & (proposal_y <= center_box_max[:, 1])
    )
    candidate_mask = inside_box & inside_center

    normalized_distance = ((proposal_centers[:, None, :] - gt_centers[None, :, :]) / gt_sizes[None, :, :]).pow(2).sum(dim=-1)
    selected_mask = torch.zeros_like(candidate_mask)
    max_candidates = min(topk, proposal_centers.size(0))
    for gt_idx in range(gt_boxes_xyxy.size(0)):
        gt_candidates = candidate_mask[:, gt_idx]
        if not gt_candidates.any():
            gt_candidates = inside_box[:, gt_idx]
        candidate_indices = torch.nonzero(gt_candidates, as_tuple=False).squeeze(-1)
        if candidate_indices.numel() == 0:
            nearest_idx = normalized_distance[:, gt_idx].argmin()
            selected_mask[nearest_idx, gt_idx] = True
            continue
        candidate_distances = normalized_distance[candidate_indices, gt_idx]
        select_k = min(max_candidates, candidate_indices.numel())
        top_indices = candidate_distances.topk(select_k, largest=False).indices
        selected_mask[candidate_indices[top_indices], gt_idx] = True

    assigned_gt = torch.full((proposal_centers.size(0),), -1, dtype=torch.long, device=proposal_centers.device)
    if selected_mask.any():
        selection_cost = normalized_distance.masked_fill(~selected_mask, float("inf"))
        best_cost, best_gt = selection_cost.min(dim=1)
        assigned_gt[torch.isfinite(best_cost)] = best_gt[torch.isfinite(best_cost)]
    return assigned_gt


def sigmoid_focal_binary_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None = None,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    prob = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    loss = ce * ((1.0 - p_t) ** gamma)
    alpha_factor = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_factor * loss
    if weights is not None:
        loss = loss * weights
    denom = weights.sum() if weights is not None else torch.tensor(loss.numel(), device=loss.device)
    return loss.sum() / denom.clamp_min(1.0)


def giou_loss(pred_boxes_xyxy: torch.Tensor, gt_boxes_xyxy: torch.Tensor) -> torch.Tensor:
    if pred_boxes_xyxy.numel() == 0:
        return pred_boxes_xyxy.new_tensor(0.0)
    giou = generalized_box_iou(pred_boxes_xyxy, gt_boxes_xyxy).diag()
    return (1.0 - giou).mean()
