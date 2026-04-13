from __future__ import annotations

import torch
from torchvision.ops import box_iou

from fs_prompt_det.structures import EpisodePrediction, EpisodeSample


def _compute_ap(recalls: torch.Tensor, precisions: torch.Tensor) -> float:
    if recalls.numel() == 0:
        return 0.0
    recalls = torch.cat([torch.tensor([0.0], device=recalls.device), recalls, torch.tensor([1.0], device=recalls.device)])
    precisions = torch.cat(
        [torch.tensor([0.0], device=precisions.device), precisions, torch.tensor([0.0], device=precisions.device)]
    )
    for idx in range(precisions.numel() - 2, -1, -1):
        precisions[idx] = torch.maximum(precisions[idx], precisions[idx + 1])
    delta = recalls[1:] - recalls[:-1]
    return float((delta * precisions[1:]).sum().item())


class EpisodeEvaluator:
    def __init__(self, iou_threshold: float = 0.5, score_threshold: float = 0.3) -> None:
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.absent_class_fp = 0
        self.absent_class_count = 0
        self.ap_values: list[float] = []

    def update(self, predictions: list[EpisodePrediction], episodes: list[EpisodeSample]) -> None:
        for prediction, episode in zip(predictions, episodes):
            for class_id in range(episode.num_episode_classes):
                gt_mask = episode.query_episode_class_ids == class_id
                gt_boxes = episode.query_boxes[gt_mask]
                pred_scores = prediction.scores[:, class_id]
                keep = pred_scores >= self.score_threshold
                pred_boxes = prediction.pred_boxes_xyxy[keep]
                pred_scores = pred_scores[keep]
                if gt_boxes.numel() == 0:
                    self.absent_class_count += 1
                    self.absent_class_fp += int(pred_boxes.size(0))
                    continue
                if pred_scores.numel() == 0:
                    self.fn += int(gt_boxes.size(0))
                    self.ap_values.append(0.0)
                    continue

                order = torch.argsort(pred_scores, descending=True)
                pred_boxes = pred_boxes[order]
                pred_scores = pred_scores[order]
                ious = box_iou(pred_boxes, gt_boxes)
                matched_gts: set[int] = set()
                tp_flags = []
                fp_flags = []
                for pred_idx in range(pred_boxes.size(0)):
                    iou_values = ious[pred_idx]
                    max_iou, gt_idx = iou_values.max(dim=0)
                    gt_idx_int = int(gt_idx.item())
                    if max_iou.item() >= self.iou_threshold and gt_idx_int not in matched_gts:
                        matched_gts.add(gt_idx_int)
                        tp_flags.append(1.0)
                        fp_flags.append(0.0)
                    else:
                        tp_flags.append(0.0)
                        fp_flags.append(1.0)
                tp_tensor = torch.tensor(tp_flags, device=pred_scores.device).cumsum(0)
                fp_tensor = torch.tensor(fp_flags, device=pred_scores.device).cumsum(0)
                recalls = tp_tensor / max(gt_boxes.size(0), 1)
                precisions = tp_tensor / (tp_tensor + fp_tensor).clamp_min(1.0)
                self.ap_values.append(_compute_ap(recalls, precisions))
                self.tp += int(tp_tensor[-1].item())
                self.fp += int(fp_tensor[-1].item())
                self.fn += int(gt_boxes.size(0) - tp_tensor[-1].item())

    def summarize(self) -> dict[str, float]:
        precision = self.tp / max(self.tp + self.fp, 1)
        recall = self.tp / max(self.tp + self.fn, 1)
        f1 = (2 * precision * recall) / max(precision + recall, 1e-8)
        return {
            "ap50": sum(self.ap_values) / max(len(self.ap_values), 1),
            "precision50": precision,
            "recall50": recall,
            "f1_50": f1,
            "absent_class_fp_rate": self.absent_class_fp / max(self.absent_class_count, 1),
        }


def compute_interference_drop(clean_metrics: dict[str, float], distracted_metrics: dict[str, float], key: str = "ap50") -> float:
    return clean_metrics[key] - distracted_metrics[key]


def compute_same_class_multi_prompt_gain(single_metrics: dict[str, float], multi_metrics: dict[str, float], key: str = "ap50") -> float:
    return multi_metrics[key] - single_metrics[key]

