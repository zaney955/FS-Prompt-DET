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


def _binary_auc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    positive_scores = scores[labels]
    negative_scores = scores[~labels]
    if positive_scores.numel() == 0 or negative_scores.numel() == 0:
        return None
    comparisons = (positive_scores[:, None] > negative_scores[None, :]).float()
    ties = (positive_scores[:, None] == negative_scores[None, :]).float() * 0.5
    return float((comparisons + ties).mean().item())


def _proposal_hits_at_k(
    proposal_boxes: torch.Tensor,
    gt_boxes: torch.Tensor,
    ks: tuple[int, ...],
    iou_threshold: float,
) -> dict[int, int]:
    if proposal_boxes.numel() == 0 or gt_boxes.numel() == 0:
        return {k: 0 for k in ks}
    hits: dict[int, int] = {}
    max_k = min(max(ks), proposal_boxes.size(0))
    ious = box_iou(proposal_boxes[:max_k], gt_boxes)
    for k in ks:
        limited = ious[: min(k, ious.size(0))]
        if limited.numel() == 0:
            hits[k] = 0
            continue
        matched = limited.max(dim=0).values >= iou_threshold
        hits[k] = int(matched.sum().item())
    return hits


def postprocess_class_predictions(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    nms_iou_threshold: float,
    topk_per_class: int,
    rerank_iou_threshold: float = 0.6,
    rerank_iou_weight: float = 0.15,
    containment_threshold: float = 0.85,
    containment_area_ratio: float = 0.6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if pred_scores.numel() == 0:
        return pred_boxes, pred_scores
    if pred_scores.numel() > 1 and rerank_iou_weight > 0.0:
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
            strong_overlap = overlaps[overlaps >= rerank_iou_threshold]
            if strong_overlap.numel() > 0:
                max_overlap[idx] = strong_overlap.max()
        decay = torch.exp(max_overlap.float() * (-rerank_iou_weight)).to(sorted_scores.dtype)
        reranked[sorted_idx] = sorted_scores * decay
        pred_scores = reranked
    pre_topk = min(max(topk_per_class * 4, topk_per_class), pred_scores.numel())
    topk_idx = torch.argsort(pred_scores, descending=True)[:pre_topk]
    pred_boxes = pred_boxes[topk_idx]
    pred_scores = pred_scores[topk_idx]
    keep = nms(pred_boxes, pred_scores.to(dtype=pred_boxes.dtype), nms_iou_threshold)
    if topk_per_class > 0:
        keep = keep[: topk_per_class]
    pred_boxes = pred_boxes[keep]
    pred_scores = pred_scores[keep]
    if pred_scores.numel() <= 1:
        return pred_boxes, pred_scores

    kept_boxes: list[torch.Tensor] = []
    kept_scores: list[torch.Tensor] = []
    for box, score in zip(pred_boxes, pred_scores):
        if kept_boxes:
            kept_stack = torch.stack(kept_boxes, dim=0)
            containments, area_ratios = _pairwise_containment(box, kept_stack)
            suppress = bool(
                ((containments >= containment_threshold) & (area_ratios <= containment_area_ratio)).any().item()
            )
            if suppress:
                continue
        kept_boxes.append(box)
        kept_scores.append(score)
    if not kept_boxes:
        return pred_boxes[:0], pred_scores[:0]
    pred_boxes = torch.stack(kept_boxes, dim=0)
    pred_scores = torch.stack(kept_scores, dim=0)
    if topk_per_class > 0 and pred_scores.numel() > topk_per_class:
        pred_boxes = pred_boxes[: topk_per_class]
        pred_scores = pred_scores[: topk_per_class]
    return pred_boxes, pred_scores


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
        proposal_recall_ks: tuple[int, ...] | None = None,
        proposal_iou_threshold: float = 0.5,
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
        self.proposal_recall_ks = proposal_recall_ks or (10, 50, 100, 300)
        self.proposal_iou_threshold = proposal_iou_threshold
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.absent_class_fp = 0
        self.absent_class_count = 0
        self.sweep_tp = {threshold: 0 for threshold in self.threshold_sweep}
        self.sweep_fp = {threshold: 0 for threshold in self.threshold_sweep}
        self.sweep_fn = {threshold: 0 for threshold in self.threshold_sweep}
        self.sweep_absent_class_fp = {threshold: 0 for threshold in self.threshold_sweep}
        self.negative_query_episode_count = 0
        self.sweep_negative_query_any_fp = {threshold: 0 for threshold in self.threshold_sweep}
        self.ap_values: dict[float, list[float]] = {threshold: [] for threshold in self.iou_thresholds}
        self.max_score_sum = 0.0
        self.scored_class_count = 0
        self.raw_max_score_sum = 0.0
        self.raw_scored_class_count = 0
        self.best_iou_top20_sum = 0.0
        self.positive_class_count = 0
        self.raw_positive_candidates = 0
        self.scored_positive_candidates = 0
        self.roi_match_auc_sum = 0.0
        self.roi_match_auc_count = 0
        self.roi_quality_auc_sum = 0.0
        self.roi_quality_auc_count = 0
        self.prompt_swap_sensitivity_sum = 0.0
        self.prompt_swap_sensitivity_count = 0
        self.proposal_hits = {k: 0 for k in self.proposal_recall_ks}
        self.proposal_gt_count = 0

    def update(self, predictions: list[EpisodePrediction], episodes: list[EpisodeSample]) -> None:
        for prediction, episode in zip(predictions, episodes):
            negative_query = bool(episode.metadata.get("negative_query", False))
            negative_query_any_fp = {threshold: False for threshold in self.threshold_sweep}
            if episode.query_boxes.numel() > 0:
                proposal_hits = _proposal_hits_at_k(
                    prediction.proposal_boxes_xyxy,
                    episode.query_boxes,
                    ks=self.proposal_recall_ks,
                    iou_threshold=self.proposal_iou_threshold,
                )
                self.proposal_gt_count += int(episode.query_boxes.size(0))
                for k, hits in proposal_hits.items():
                    self.proposal_hits[k] += hits
            raw_prompt_probabilities = prediction.match_logits.sigmoid() * prediction.objectness_logits.sigmoid().unsqueeze(-1)
            counterfactual_scores = None
            if prediction.counterfactual_quality_logits is not None and prediction.counterfactual_quality_logits.numel() > 0:
                counterfactual_scores = prediction.counterfactual_quality_logits.sigmoid().amax(dim=1)
            elif prediction.counterfactual_match_logits is not None and prediction.counterfactual_match_logits.numel() > 0:
                counterfactual_scores = prediction.counterfactual_match_logits.sigmoid().amax(dim=1)
            for class_id in range(episode.num_episode_classes):
                gt_mask = episode.query_episode_class_ids == class_id
                gt_boxes = episode.query_boxes[gt_mask]
                all_pred_scores = prediction.scores[:, class_id]
                raw_pred_scores = raw_prompt_probabilities[:, class_id]
                all_pred_boxes = prediction.pred_boxes_xyxy
                if gt_boxes.numel() > 0 and prediction.proposal_boxes_xyxy.numel() > 0:
                    proposal_ious = box_iou(prediction.proposal_boxes_xyxy, gt_boxes).max(dim=1).values
                    proposal_positive = proposal_ious >= self.proposal_iou_threshold
                    proposal_negative = proposal_ious < max(self.proposal_iou_threshold - 0.1, 0.0)
                    valid_match_mask = proposal_positive | proposal_negative
                    if valid_match_mask.any() and proposal_positive.any() and proposal_negative.any():
                        match_auc = _binary_auc(raw_pred_scores[valid_match_mask], proposal_positive[valid_match_mask])
                        if match_auc is not None:
                            self.roi_match_auc_sum += match_auc
                            self.roi_match_auc_count += 1
                        quality_auc = _binary_auc(all_pred_scores[valid_match_mask], proposal_positive[valid_match_mask])
                        if quality_auc is not None:
                            self.roi_quality_auc_sum += quality_auc
                            self.roi_quality_auc_count += 1
                    if counterfactual_scores is not None and proposal_positive.any():
                        sensitivity = (all_pred_scores[proposal_positive] - counterfactual_scores[proposal_positive]).mean()
                        self.prompt_swap_sensitivity_sum += float(sensitivity.item())
                        self.prompt_swap_sensitivity_count += 1
                pred_boxes, pred_scores = postprocess_class_predictions(
                    all_pred_boxes,
                    all_pred_scores,
                    nms_iou_threshold=self.nms_iou_threshold,
                    topk_per_class=self.topk_per_class,
                    rerank_iou_threshold=self.rerank_iou_threshold,
                    rerank_iou_weight=self.rerank_iou_weight,
                    containment_threshold=self.containment_threshold,
                    containment_area_ratio=self.containment_area_ratio,
                )
                if all_pred_scores.numel() > 0:
                    self.max_score_sum += float(all_pred_scores.max().item())
                    self.scored_class_count += 1
                if raw_pred_scores.numel() > 0:
                    self.raw_max_score_sum += float(raw_pred_scores.max().item())
                    self.raw_scored_class_count += 1
                    self.raw_positive_candidates += int((raw_pred_scores >= self.score_threshold).sum().item())
                    self.scored_positive_candidates += int((all_pred_scores >= self.score_threshold).sum().item())
                if gt_boxes.numel() == 0:
                    self.absent_class_count += 1
                    for threshold in self.threshold_sweep:
                        op_keep = pred_scores >= threshold
                        fp_count = int(op_keep.sum().item())
                        self.sweep_absent_class_fp[threshold] += fp_count
                        self.absent_class_fp += fp_count if math.isclose(threshold, self.score_threshold) else 0
                        self.sweep_fp[threshold] += int(op_keep.sum().item())
                        if negative_query and fp_count > 0:
                            negative_query_any_fp[threshold] = True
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
                    if negative_query and fp > 0:
                        negative_query_any_fp[threshold] = True
                    if math.isclose(threshold, self.score_threshold):
                        self.tp += tp
                        self.fp += fp
                        self.fn += fn
            if negative_query:
                self.negative_query_episode_count += 1
                for threshold, has_fp in negative_query_any_fp.items():
                    self.sweep_negative_query_any_fp[threshold] += int(has_fp)

    def summarize(self) -> dict[str, float]:
        precision = self.tp / max(self.tp + self.fp, 1)
        recall = self.tp / max(self.tp + self.fn, 1)
        f1 = (2 * precision * recall) / max(precision + recall, 1e-8)
        ap50 = sum(self.ap_values[0.5]) / max(len(self.ap_values[0.5]), 1)
        map50_95 = sum(
            sum(values) / max(len(values), 1) for values in self.ap_values.values()
        ) / max(len(self.ap_values), 1)

        best_f1 = 0.0
        best_f1_threshold = self.score_threshold
        threshold_metrics: dict[str, dict[str, float]] = {}
        for threshold in self.threshold_sweep:
            sweep_precision = self.sweep_tp[threshold] / max(self.sweep_tp[threshold] + self.sweep_fp[threshold], 1)
            sweep_recall = self.sweep_tp[threshold] / max(self.sweep_tp[threshold] + self.sweep_fn[threshold], 1)
            sweep_f1 = (2 * sweep_precision * sweep_recall) / max(sweep_precision + sweep_recall, 1e-8)
            absent_class_fp_rate = self.sweep_absent_class_fp[threshold] / max(self.absent_class_count, 1)
            b_abs = 1.0 / (1.0 + absent_class_fp_rate)
            negative_query_any_fp_rate = self.sweep_negative_query_any_fp[threshold] / max(self.negative_query_episode_count, 1)
            b_neg = 1.0 - negative_query_any_fp_rate
            threshold_metrics[f"{threshold:.3f}"] = {
                "precision": sweep_precision,
                "recall": sweep_recall,
                "f1": sweep_f1,
                "negative_query_any_fp_rate": negative_query_any_fp_rate,
                "b_neg": b_neg,
                "absent_class_fp_rate": absent_class_fp_rate,
                "b_abs": b_abs,
            }
            if sweep_f1 > best_f1:
                best_f1 = sweep_f1
                best_f1_threshold = threshold

        return {
            "ap50": ap50,
            "map50_95": map50_95,
            "precision50": precision,
            "recall50": recall,
            "f1_50": f1,
            "best_f1_sweep": best_f1,
            "best_f1_threshold": best_f1_threshold,
            "threshold_sweep": threshold_metrics,
            "negative_query_any_fp_rate": self.sweep_negative_query_any_fp[self.score_threshold] / max(self.negative_query_episode_count, 1)
            if self.score_threshold in self.sweep_negative_query_any_fp
            else 0.0,
            "b_neg": 1.0
            - (
                self.sweep_negative_query_any_fp[self.score_threshold] / max(self.negative_query_episode_count, 1)
                if self.score_threshold in self.sweep_negative_query_any_fp
                else 0.0
            ),
            "absent_class_fp_rate": self.absent_class_fp / max(self.absent_class_count, 1),
            "b_abs": 1.0 / (1.0 + (self.absent_class_fp / max(self.absent_class_count, 1))),
            "avg_max_score": self.max_score_sum / max(self.scored_class_count, 1),
            "avg_raw_max_score": self.raw_max_score_sum / max(self.raw_scored_class_count, 1),
            "score_survival_rate": self.scored_positive_candidates / max(self.raw_positive_candidates, 1),
            "roi_match_auc": self.roi_match_auc_sum / max(self.roi_match_auc_count, 1),
            "roi_quality_auc": self.roi_quality_auc_sum / max(self.roi_quality_auc_count, 1),
            "prompt_swap_sensitivity": self.prompt_swap_sensitivity_sum / max(self.prompt_swap_sensitivity_count, 1),
            "avg_best_iou_top20": self.best_iou_top20_sum / max(self.positive_class_count, 1),
            **{
                f"proposal_recall@{k}": self.proposal_hits[k] / max(self.proposal_gt_count, 1)
                for k in self.proposal_recall_ks
            },
        }
