from __future__ import annotations

import random
from dataclasses import fields, is_dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF
from torchvision.ops import generalized_box_iou

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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


def imagenet_normalize(image_tensor: torch.Tensor) -> torch.Tensor:
    return TF.normalize(image_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)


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


def varifocal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    pred_prob = logits.sigmoid()
    targets = targets.clamp(0.0, 1.0)
    focal_weight = targets + alpha * (pred_prob - targets).abs().pow(gamma) * (targets <= 0.0).float()
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * focal_weight
    return loss.sum() / torch.tensor(loss.numel(), device=loss.device).clamp_min(1.0)


def giou_loss(pred_boxes_xyxy: torch.Tensor, gt_boxes_xyxy: torch.Tensor) -> torch.Tensor:
    if pred_boxes_xyxy.numel() == 0:
        return pred_boxes_xyxy.new_tensor(0.0)
    giou = generalized_box_iou(pred_boxes_xyxy, gt_boxes_xyxy).diag()
    return (1.0 - giou).mean()
