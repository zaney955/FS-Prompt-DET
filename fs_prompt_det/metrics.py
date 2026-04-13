from __future__ import annotations

import torch
from torchvision.ops import box_iou, nms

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
    def __init__(
        self,
        iou_thresholds: tuple[float, ...] | None = None,
        score_threshold: float = 0.3,
        nms_iou_threshold: float = 0.5,
        topk_per_class: int = 300,
    ) -> None:
        self.iou_thresholds = iou_thresholds or tuple(round(0.5 + 0.05 * idx, 2) for idx in range(10))
        self.score_threshold = score_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.topk_per_class = topk_per_class
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.absent_class_fp = 0
        self.absent_class_count = 0
        self.ap_values: dict[float, list[float]] = {threshold: [] for threshold in self.iou_thresholds}
        self.max_score_sum = 0.0
        self.scored_class_count = 0
        self.best_iou_top20_sum = 0.0
        self.positive_class_count = 0

    def _postprocess_class_predictions(
        self,
        pred_boxes: torch.Tensor,
        pred_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pred_scores.numel() == 0:
            return pred_boxes, pred_scores
        pre_topk = min(max(self.topk_per_class * 4, self.topk_per_class), pred_scores.numel())
        topk_idx = torch.argsort(pred_scores, descending=True)[:pre_topk]
        pred_boxes = pred_boxes[topk_idx]
        pred_scores = pred_scores[topk_idx]
        keep = nms(pred_boxes, pred_scores, self.nms_iou_threshold)
        if self.topk_per_class > 0:
            keep = keep[: self.topk_per_class]
        return pred_boxes[keep], pred_scores[keep]

    def update(self, predictions: list[EpisodePrediction], episodes: list[EpisodeSample]) -> None:
        for prediction, episode in zip(predictions, episodes):
            for class_id in range(episode.num_episode_classes):
                gt_mask = episode.query_episode_class_ids == class_id
                gt_boxes = episode.query_boxes[gt_mask]
                all_pred_scores = prediction.scores[:, class_id]
                all_pred_boxes = prediction.pred_boxes_xyxy
                pred_boxes, pred_scores = self._postprocess_class_predictions(all_pred_boxes, all_pred_scores)
                if all_pred_scores.numel() > 0:
                    self.max_score_sum += float(all_pred_scores.max().item())
                    self.scored_class_count += 1
                op_keep = pred_scores >= self.score_threshold
                op_pred_boxes = pred_boxes[op_keep]
                if gt_boxes.numel() == 0:
                    self.absent_class_count += 1
                    self.absent_class_fp += int(op_pred_boxes.size(0))
                    continue
                if pred_scores.numel() == 0:
                    self.fn += int(gt_boxes.size(0))
                    self.positive_class_count += 1
                    for threshold in self.iou_thresholds:
                        self.ap_values[threshold].append(0.0)
                    continue

                order = torch.argsort(pred_scores, descending=True)
                pred_boxes = pred_boxes[order]
                pred_scores = pred_scores[order]
                ious = box_iou(pred_boxes, gt_boxes)
                self.best_iou_top20_sum += float(ious[:20].max().item())
                self.positive_class_count += 1
                tp_at_50 = None
                fp_at_50 = None
                for threshold in self.iou_thresholds:
                    matched_gts: set[int] = set()
                    tp_flags = []
                    fp_flags = []
                    for pred_idx in range(pred_boxes.size(0)):
                        iou_values = ious[pred_idx]
                        max_iou, gt_idx = iou_values.max(dim=0)
                        gt_idx_int = int(gt_idx.item())
                        if max_iou.item() >= threshold and gt_idx_int not in matched_gts:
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
                    self.ap_values[threshold].append(_compute_ap(recalls, precisions))
                    if abs(threshold - 0.5) < 1e-6:
                        tp_at_50 = tp_tensor
                        fp_at_50 = fp_tensor
                if tp_at_50 is not None and fp_at_50 is not None:
                    if op_keep.any():
                        op_order = torch.argsort(pred_scores[op_keep], descending=True)
                        op_boxes_sorted = op_pred_boxes[op_order]
                        op_ious = box_iou(op_boxes_sorted, gt_boxes)
                        matched_gts: set[int] = set()
                        tp_flags = []
                        fp_flags = []
                        for pred_idx in range(op_boxes_sorted.size(0)):
                            iou_values = op_ious[pred_idx]
                            max_iou, gt_idx = iou_values.max(dim=0)
                            gt_idx_int = int(gt_idx.item())
                            if max_iou.item() >= 0.5 and gt_idx_int not in matched_gts:
                                matched_gts.add(gt_idx_int)
                                tp_flags.append(1.0)
                                fp_flags.append(0.0)
                            else:
                                tp_flags.append(0.0)
                                fp_flags.append(1.0)
                        tp_tensor = torch.tensor(tp_flags, device=pred_scores.device).sum()
                        fp_tensor = torch.tensor(fp_flags, device=pred_scores.device).sum()
                        self.tp += int(tp_tensor.item())
                        self.fp += int(fp_tensor.item())
                        self.fn += int(gt_boxes.size(0) - tp_tensor.item())
                    else:
                        self.fn += int(gt_boxes.size(0))

    def summarize(self) -> dict[str, float]:
        precision = self.tp / max(self.tp + self.fp, 1)
        recall = self.tp / max(self.tp + self.fn, 1)
        f1 = (2 * precision * recall) / max(precision + recall, 1e-8)
        ap50 = sum(self.ap_values[0.5]) / max(len(self.ap_values[0.5]), 1)
        map50_95 = sum(
            sum(values) / max(len(values), 1) for values in self.ap_values.values()
        ) / max(len(self.ap_values), 1)
        return {
            "ap50": ap50,
            "map50_95": map50_95,
            "precision50": precision,
            "recall50": recall,
            "f1_50": f1,
            "absent_class_fp_rate": self.absent_class_fp / max(self.absent_class_count, 1),
            "avg_max_score": self.max_score_sum / max(self.scored_class_count, 1),
            "avg_best_iou_top20": self.best_iou_top20_sum / max(self.positive_class_count, 1),
        }


def compute_interference_drop(clean_metrics: dict[str, float], distracted_metrics: dict[str, float], key: str = "ap50") -> float:
    return clean_metrics[key] - distracted_metrics[key]


def compute_same_class_multi_prompt_gain(single_metrics: dict[str, float], multi_metrics: dict[str, float], key: str = "ap50") -> float:
    return multi_metrics[key] - single_metrics[key]
