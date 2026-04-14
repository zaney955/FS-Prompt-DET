from __future__ import annotations

import math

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


def _box_area(boxes: torch.Tensor) -> torch.Tensor:
    wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0.0)
    return wh[:, 0] * wh[:, 1]


def _pairwise_containment(candidate_box: torch.Tensor, kept_boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if kept_boxes.numel() == 0:
        zero = candidate_box.new_zeros((0,))
        return zero, zero
    x1 = torch.maximum(candidate_box[0], kept_boxes[:, 0])
    y1 = torch.maximum(candidate_box[1], kept_boxes[:, 1])
    x2 = torch.minimum(candidate_box[2], kept_boxes[:, 2])
    y2 = torch.minimum(candidate_box[3], kept_boxes[:, 3])
    inter = (x2 - x1).clamp_min(0.0) * (y2 - y1).clamp_min(0.0)
    candidate_area = ((candidate_box[2] - candidate_box[0]).clamp_min(0.0) * (candidate_box[3] - candidate_box[1]).clamp_min(0.0)).clamp_min(1e-6)
    kept_area = _box_area(kept_boxes).clamp_min(1e-6)
    return inter / candidate_area, candidate_area / kept_area


def _match_at_threshold(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor, iou_threshold: float) -> tuple[int, int]:
    if pred_boxes.numel() == 0:
        return 0, 0
    ious = box_iou(pred_boxes, gt_boxes)
    matched_gts: set[int] = set()
    tp = 0
    fp = 0
    for pred_idx in range(pred_boxes.size(0)):
        iou_values = ious[pred_idx]
        max_iou, gt_idx = iou_values.max(dim=0)
        gt_idx_int = int(gt_idx.item())
        if max_iou.item() >= iou_threshold and gt_idx_int not in matched_gts:
            matched_gts.add(gt_idx_int)
            tp += 1
        else:
            fp += 1
    return tp, fp


class EpisodeEvaluator:
    def __init__(
        self,
        iou_thresholds: tuple[float, ...] | None = None,
        score_threshold: float = 0.3,
        threshold_sweep: list[float] | None = None,
        nms_iou_threshold: float = 0.5,
        topk_per_class: int = 300,
        rerank_iou_threshold: float = 0.6,
        rerank_iou_weight: float = 0.15,
        containment_threshold: float = 0.85,
        containment_area_ratio: float = 0.6,
    ) -> None:
        self.iou_thresholds = iou_thresholds or tuple(round(0.5 + 0.05 * idx, 2) for idx in range(10))
        self.score_threshold = score_threshold
        self.threshold_sweep = sorted(set(threshold_sweep or [score_threshold]))
        self.nms_iou_threshold = nms_iou_threshold
        self.topk_per_class = topk_per_class
        self.rerank_iou_threshold = rerank_iou_threshold
        self.rerank_iou_weight = rerank_iou_weight
        self.containment_threshold = containment_threshold
        self.containment_area_ratio = containment_area_ratio
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.absent_class_fp = 0
        self.absent_class_count = 0
        self.sweep_tp = {threshold: 0 for threshold in self.threshold_sweep}
        self.sweep_fp = {threshold: 0 for threshold in self.threshold_sweep}
        self.sweep_fn = {threshold: 0 for threshold in self.threshold_sweep}
        self.ap_values: dict[float, list[float]] = {threshold: [] for threshold in self.iou_thresholds}
        self.max_score_sum = 0.0
        self.scored_class_count = 0
        self.best_iou_top20_sum = 0.0
        self.positive_class_count = 0

    def _rerank_scores(self, pred_boxes: torch.Tensor, pred_scores: torch.Tensor) -> torch.Tensor:
        if pred_scores.numel() <= 1 or self.rerank_iou_weight <= 0.0:
            return pred_scores
        reranked = pred_scores.clone()
        sorted_idx = torch.argsort(pred_scores, descending=True)
        sorted_boxes = pred_boxes[sorted_idx]
        sorted_scores = pred_scores[sorted_idx]
        max_overlap = pred_scores.new_zeros(pred_scores.size(0))
        for idx in range(1, sorted_boxes.size(0)):
            higher_boxes = sorted_boxes[:idx]
            overlaps = box_iou(sorted_boxes[idx : idx + 1], higher_boxes).squeeze(0)
            if overlaps.numel() == 0:
                continue
            strong_overlap = overlaps[overlaps >= self.rerank_iou_threshold]
            if strong_overlap.numel() > 0:
                max_overlap[idx] = strong_overlap.max()
        penalized = sorted_scores * torch.exp(-self.rerank_iou_weight * max_overlap)
        reranked[sorted_idx] = penalized
        return reranked

    def _apply_containment_suppression(
        self,
        pred_boxes: torch.Tensor,
        pred_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pred_scores.numel() <= 1:
            return pred_boxes, pred_scores
        order = torch.argsort(pred_scores, descending=True)
        pred_boxes = pred_boxes[order]
        pred_scores = pred_scores[order]
        kept_boxes: list[torch.Tensor] = []
        kept_scores: list[torch.Tensor] = []
        for box, score in zip(pred_boxes, pred_scores):
            if kept_boxes:
                kept_stack = torch.stack(kept_boxes, dim=0)
                containments, area_ratios = _pairwise_containment(box, kept_stack)
                suppress = bool(
                    ((containments >= self.containment_threshold) & (area_ratios <= self.containment_area_ratio)).any().item()
                )
                if suppress:
                    continue
            kept_boxes.append(box)
            kept_scores.append(score)
        if not kept_boxes:
            return pred_boxes[:0], pred_scores[:0]
        return torch.stack(kept_boxes, dim=0), torch.stack(kept_scores, dim=0)

    def _postprocess_class_predictions(
        self,
        pred_boxes: torch.Tensor,
        pred_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pred_scores.numel() == 0:
            return pred_boxes, pred_scores
        pred_scores = self._rerank_scores(pred_boxes, pred_scores)
        pre_topk = min(max(self.topk_per_class * 4, self.topk_per_class), pred_scores.numel())
        topk_idx = torch.argsort(pred_scores, descending=True)[:pre_topk]
        pred_boxes = pred_boxes[topk_idx]
        pred_scores = pred_scores[topk_idx]
        keep = nms(pred_boxes, pred_scores, self.nms_iou_threshold)
        if self.topk_per_class > 0:
            keep = keep[: self.topk_per_class]
        pred_boxes = pred_boxes[keep]
        pred_scores = pred_scores[keep]
        pred_boxes, pred_scores = self._apply_containment_suppression(pred_boxes, pred_scores)
        if self.topk_per_class > 0 and pred_scores.numel() > self.topk_per_class:
            pred_boxes = pred_boxes[: self.topk_per_class]
            pred_scores = pred_scores[: self.topk_per_class]
        return pred_boxes, pred_scores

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
                if gt_boxes.numel() == 0:
                    self.absent_class_count += 1
                    for threshold in self.threshold_sweep:
                        op_keep = pred_scores >= threshold
                        self.absent_class_fp += int(op_keep.sum().item()) if math.isclose(threshold, self.score_threshold) else 0
                        self.sweep_fp[threshold] += int(op_keep.sum().item())
                    continue
                if pred_scores.numel() == 0:
                    self.fn += int(gt_boxes.size(0))
                    self.positive_class_count += 1
                    for threshold in self.iou_thresholds:
                        self.ap_values[threshold].append(0.0)
                    for threshold in self.threshold_sweep:
                        self.sweep_fn[threshold] += int(gt_boxes.size(0))
                    continue

                order = torch.argsort(pred_scores, descending=True)
                pred_boxes = pred_boxes[order]
                pred_scores = pred_scores[order]
                ious = box_iou(pred_boxes, gt_boxes)
                self.best_iou_top20_sum += float(ious[:20].max().item())
                self.positive_class_count += 1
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

                for threshold in self.threshold_sweep:
                    op_keep = pred_scores >= threshold
                    threshold_boxes = pred_boxes[op_keep]
                    tp, fp = _match_at_threshold(threshold_boxes, gt_boxes, iou_threshold=0.5)
                    fn = int(gt_boxes.size(0) - tp)
                    self.sweep_tp[threshold] += tp
                    self.sweep_fp[threshold] += fp
                    self.sweep_fn[threshold] += fn
                    if math.isclose(threshold, self.score_threshold):
                        self.tp += tp
                        self.fp += fp
                        self.fn += fn

    def summarize(self) -> dict[str, float]:
        precision = self.tp / max(self.tp + self.fp, 1)
        recall = self.tp / max(self.tp + self.fn, 1)
        f1 = (2 * precision * recall) / max(precision + recall, 1e-8)
        ap50 = sum(self.ap_values[0.5]) / max(len(self.ap_values[0.5]), 1)
        map50_95 = sum(
            sum(values) / max(len(values), 1) for values in self.ap_values.values()
        ) / max(len(self.ap_values), 1)

        best_precision = 0.0
        best_precision_threshold = self.score_threshold
        best_f1 = 0.0
        best_f1_threshold = self.score_threshold
        threshold_metrics: dict[str, dict[str, float]] = {}
        for threshold in self.threshold_sweep:
            sweep_precision = self.sweep_tp[threshold] / max(self.sweep_tp[threshold] + self.sweep_fp[threshold], 1)
            sweep_recall = self.sweep_tp[threshold] / max(self.sweep_tp[threshold] + self.sweep_fn[threshold], 1)
            sweep_f1 = (2 * sweep_precision * sweep_recall) / max(sweep_precision + sweep_recall, 1e-8)
            threshold_metrics[f"{threshold:.3f}"] = {
                "precision": sweep_precision,
                "recall": sweep_recall,
                "f1": sweep_f1,
            }
            if sweep_precision > best_precision:
                best_precision = sweep_precision
                best_precision_threshold = threshold
            if sweep_f1 > best_f1:
                best_f1 = sweep_f1
                best_f1_threshold = threshold

        return {
            "ap50": ap50,
            "map50_95": map50_95,
            "precision50": precision,
            "recall50": recall,
            "f1_50": f1,
            "best_precision_sweep": best_precision,
            "best_precision_threshold": best_precision_threshold,
            "best_f1_sweep": best_f1,
            "best_f1_threshold": best_f1_threshold,
            "threshold_sweep": threshold_metrics,
            "absent_class_fp_rate": self.absent_class_fp / max(self.absent_class_count, 1),
            "avg_max_score": self.max_score_sum / max(self.scored_class_count, 1),
            "avg_best_iou_top20": self.best_iou_top20_sum / max(self.positive_class_count, 1),
        }


def compute_interference_drop(clean_metrics: dict[str, float], distracted_metrics: dict[str, float], key: str = "ap50") -> float:
    return clean_metrics[key] - distracted_metrics[key]


def compute_same_class_multi_prompt_gain(single_metrics: dict[str, float], multi_metrics: dict[str, float], key: str = "ap50") -> float:
    return multi_metrics[key] - single_metrics[key]
