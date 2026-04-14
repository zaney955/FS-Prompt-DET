from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms import functional as TF

from fs_prompt_det.config import AppConfig
from fs_prompt_det.resize_cache import (
    get_cache_paths,
    letterbox_image,
    load_cache_meta,
    transform_boxes_for_letterbox,
)
from fs_prompt_det.metrics import postprocess_class_predictions
from fs_prompt_det.structures import EpisodePrediction, EpisodeSample

Image.MAX_IMAGE_PIXELS = None

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def resolve_image_paths(path_or_txt: str | Path) -> list[Path]:
    path = Path(path_or_txt)
    if path.is_file() and path.suffix.lower() == ".txt":
        with path.open("r", encoding="utf-8") as handle:
            image_paths = [Path(line.strip()).resolve() for line in handle if line.strip()]
        return image_paths
    if path.is_dir():
        return sorted(
            image_path.resolve()
            for image_path in path.rglob("*")
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
        )
    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path.resolve()]
    raise FileNotFoundError(f"Unsupported image input: {path_or_txt}")


def load_yolo_labels(label_path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    label_path = Path(label_path)
    if not label_path.exists():
        return torch.empty(0, 4), torch.empty(0, dtype=torch.long)
    boxes: list[list[float]] = []
    labels: list[int] = []
    with label_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id = int(float(parts[0]))
            cx, cy, w, h = (float(value) for value in parts[1:])
            x1 = max(0.0, cx - 0.5 * w)
            y1 = max(0.0, cy - 0.5 * h)
            x2 = min(1.0, cx + 0.5 * w)
            y2 = min(1.0, cy + 0.5 * h)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(class_id)
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), torch.tensor(labels, dtype=torch.long)


def find_label_path(labels_dir: str | Path, image_path: str | Path) -> Path:
    return Path(labels_dir) / f"{Path(image_path).stem}.txt"


def _load_letterboxed_image(image_path: Path, config: AppConfig) -> tuple[torch.Tensor, dict[str, float | int]]:
    cache_meta = None
    cached_image_path = None
    if config.dataset.resize_cache_enabled:
        image_cache_path, _ = get_cache_paths(config.dataset.resize_cache_dir, config.episode.image_size, image_path)
        cache_meta = load_cache_meta(config.dataset.resize_cache_dir, config.episode.image_size, image_path)
        if image_cache_path.exists() and cache_meta is not None:
            cached_image_path = image_cache_path
    if cached_image_path is not None and cache_meta is not None:
        image = Image.open(cached_image_path).convert("RGB")
        return TF.to_tensor(image), cache_meta
    image = Image.open(image_path).convert("RGB")
    image, meta = letterbox_image(image, image_size=config.episode.image_size)
    return TF.to_tensor(image), meta


def inverse_transform_boxes_from_letterbox(boxes_xyxy_norm: torch.Tensor, meta: dict[str, float | int]) -> torch.Tensor:
    if boxes_xyxy_norm.numel() == 0:
        return boxes_xyxy_norm.reshape(0, 4)
    image_size = float(meta["image_size"])
    old_w = float(meta["old_w"])
    old_h = float(meta["old_h"])
    scale = float(meta["scale"])
    pad_left = float(meta["pad_left"])
    pad_top = float(meta["pad_top"])
    boxes = boxes_xyxy_norm.clone() * image_size
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_left) / max(scale, 1e-8)
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_top) / max(scale, 1e-8)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0.0, old_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0.0, old_h)
    boxes[:, [0, 2]] = boxes[:, [0, 2]] / max(old_w, 1.0)
    boxes[:, [1, 3]] = boxes[:, [1, 3]] / max(old_h, 1.0)
    return boxes


def build_prompt_set_payload(
    prompt_name: str,
    selected_class_ids: list[int],
    prompt_entries: list[dict],
    class_names: list[str],
) -> dict:
    return {
        "prompt_name": prompt_name,
        "selected_dataset_class_ids": selected_class_ids,
        "selected_class_names": [
            class_names[class_id] if 0 <= class_id < len(class_names) else str(class_id) for class_id in selected_class_ids
        ],
        "prompts": prompt_entries,
    }


def save_prompt_set(prompt_set: dict, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(prompt_set, handle, ensure_ascii=False, indent=2)


def load_prompt_set(prompt_set_path: str | Path) -> dict:
    with Path(prompt_set_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def prepare_prompt_tensors(prompt_set: dict, config: AppConfig) -> dict[str, object]:
    selected_class_ids = [int(class_id) for class_id in prompt_set["selected_dataset_class_ids"]]
    dataset_to_episode = {dataset_id: episode_id for episode_id, dataset_id in enumerate(selected_class_ids)}

    prompt_images: list[torch.Tensor] = []
    prompt_boxes: list[torch.Tensor] = []
    prompt_dataset_class_ids: list[torch.Tensor] = []
    prompt_episode_class_ids: list[torch.Tensor] = []
    for prompt in prompt_set["prompts"]:
        image_path = Path(prompt["image_path"]).resolve()
        image_tensor, _ = _load_letterboxed_image(image_path, config)
        annotations = prompt.get("annotations", [])
        boxes = torch.tensor(
            [annotation["bbox_xyxy_norm"] for annotation in annotations],
            dtype=torch.float32,
        ).reshape(-1, 4)
        labels = torch.tensor([int(annotation["class_id"]) for annotation in annotations], dtype=torch.long)
        boxes = transform_boxes_for_letterbox(boxes, prompt["letterbox_meta"]) if annotations else boxes
        prompt_images.append(image_tensor)
        prompt_boxes.append(boxes)
        prompt_dataset_class_ids.append(labels)
        prompt_episode_class_ids.append(
            torch.tensor([dataset_to_episode[int(label)] for label in labels.tolist()], dtype=torch.long)
        )

    return {
        "prompt_images": torch.stack(prompt_images, dim=0),
        "prompt_boxes": prompt_boxes,
        "prompt_dataset_class_ids": prompt_dataset_class_ids,
        "prompt_episode_class_ids": prompt_episode_class_ids,
        "episode_dataset_class_ids": torch.tensor(selected_class_ids, dtype=torch.long),
    }


def build_inference_episode(
    query_image_path: str | Path,
    prompt_state: dict[str, object],
    config: AppConfig,
) -> tuple[EpisodeSample, dict[str, float | int]]:
    query_image_path = Path(query_image_path).resolve()
    query_image, query_meta = _load_letterboxed_image(query_image_path, config)
    episode = EpisodeSample(
        prompt_images=prompt_state["prompt_images"],
        prompt_boxes=prompt_state["prompt_boxes"],
        prompt_episode_class_ids=prompt_state["prompt_episode_class_ids"],
        prompt_dataset_class_ids=prompt_state["prompt_dataset_class_ids"],
        query_image=query_image,
        query_boxes=torch.empty(0, 4, dtype=torch.float32),
        query_episode_class_ids=torch.empty(0, dtype=torch.long),
        query_all_boxes=torch.empty(0, 4, dtype=torch.float32),
        query_all_dataset_class_ids=torch.empty(0, dtype=torch.long),
        episode_dataset_class_ids=prompt_state["episode_dataset_class_ids"],
        metadata={"query_image_path": str(query_image_path)},
    )
    return episode, query_meta


def postprocess_episode_prediction(
    prediction: EpisodePrediction,
    episode: EpisodeSample,
    query_meta: dict[str, float | int],
    class_names: list[str],
    score_threshold: float,
    nms_iou_threshold: float,
    topk_per_class: int,
    rerank_iou_threshold: float,
    rerank_iou_weight: float,
    containment_threshold: float,
    containment_area_ratio: float,
) -> list[dict]:
    detections: list[dict] = []
    for episode_class_id in range(episode.num_episode_classes):
        class_scores = prediction.scores[:, episode_class_id]
        if class_scores.numel() == 0:
            continue
        class_boxes = prediction.pred_boxes_xyxy
        class_boxes, class_scores = postprocess_class_predictions(
            class_boxes,
            class_scores,
            nms_iou_threshold=nms_iou_threshold,
            topk_per_class=topk_per_class,
            rerank_iou_threshold=rerank_iou_threshold,
            rerank_iou_weight=rerank_iou_weight,
            containment_threshold=containment_threshold,
            containment_area_ratio=containment_area_ratio,
        )
        keep = class_scores >= score_threshold
        class_boxes = class_boxes[keep]
        class_scores = class_scores[keep]
        if class_scores.numel() == 0:
            continue
        original_norm_boxes = inverse_transform_boxes_from_letterbox(class_boxes, query_meta)
        old_w = float(query_meta["old_w"])
        old_h = float(query_meta["old_h"])
        dataset_class_id = int(episode.episode_dataset_class_ids[episode_class_id].item())
        class_name = class_names[dataset_class_id] if 0 <= dataset_class_id < len(class_names) else str(dataset_class_id)
        for box_norm, score in zip(original_norm_boxes.tolist(), class_scores.tolist()):
            x1, y1, x2, y2 = box_norm
            detections.append(
                {
                    "class_id": dataset_class_id,
                    "class_name": class_name,
                    "score": float(score),
                    "bbox_xyxy_norm": [float(x1), float(y1), float(x2), float(y2)],
                    "bbox_xyxy_abs": [
                        float(x1 * old_w),
                        float(y1 * old_h),
                        float(x2 * old_w),
                        float(y2 * old_h),
                    ],
                }
            )
    detections.sort(key=lambda item: item["score"], reverse=True)
    return detections


def _color_for_class(class_id: int) -> tuple[int, int, int]:
    # Deterministic, reasonably separated colors.
    base = (37 * (class_id + 3)) % 255
    return (
        int((base * 3 + 67) % 255),
        int((base * 5 + 127) % 255),
        int((base * 7 + 191) % 255),
    )


def render_detection_visualization(
    image_path: str | Path,
    detections: list[dict],
    output_path: str | Path,
    title: str = "",
    line_width: int = 3,
) -> None:
    image_path = Path(image_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    image_w, image_h = image.size

    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_xyxy_abs"]
        color = _color_for_class(int(detection["class_id"]))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        label = f'{detection["class_name"]} {detection["score"]:.3f}'
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        text_w = right - left
        text_h = bottom - top
        text_x = max(0.0, min(float(x1), image_w - text_w - 4))
        text_y = max(0.0, float(y1) - text_h - 6)
        draw.rectangle((text_x, text_y, text_x + text_w + 4, text_y + text_h + 4), fill=color)
        draw.text((text_x + 2, text_y + 2), label, fill=(255, 255, 255), font=font)

    if title:
        left, top, right, bottom = draw.textbbox((0, 0), title, font=font)
        text_w = right - left
        text_h = bottom - top
        draw.rectangle((0, 0, min(image_w, text_w + 10), text_h + 8), fill=(0, 0, 0))
        draw.text((5, 4), title, fill=(255, 255, 255), font=font)

    image.save(output_path)
