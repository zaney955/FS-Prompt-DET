from __future__ import annotations

import json
import xml.etree.ElementTree as ET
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


def find_supported_label_path(labels_dir: str | Path, image_path: str | Path) -> Path:
    labels_dir = Path(labels_dir)
    image_stem = Path(image_path).stem
    txt_path = labels_dir / f"{image_stem}.txt"
    xml_path = labels_dir / f"{image_stem}.xml"
    if txt_path.exists():
        return txt_path
    if xml_path.exists():
        return xml_path
    raise FileNotFoundError(f"No label file found for {image_path} under {labels_dir} (.txt or .xml)")


def load_voc_xml_labels(
    label_path: str | Path,
    class_names: list[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    label_path = Path(label_path)
    if not label_path.exists():
        return torch.empty(0, 4), torch.empty(0, dtype=torch.long)

    class_name_to_id = {name: idx for idx, name in enumerate(class_names)}
    root = ET.parse(label_path).getroot()
    size_node = root.find("size")
    if size_node is None:
        raise ValueError(f"VOC xml missing <size>: {label_path}")
    width_text = size_node.findtext("width")
    height_text = size_node.findtext("height")
    width = float(width_text) if width_text else 0.0
    height = float(height_text) if height_text else 0.0
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"VOC xml has invalid size: {label_path}")

    boxes: list[list[float]] = []
    labels: list[int] = []
    for obj in root.findall("object"):
        class_name = (obj.findtext("name") or "").strip()
        if not class_name:
            continue
        if class_name not in class_name_to_id:
            raise KeyError(f"Unknown VOC class name '{class_name}' in {label_path}")
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = float(bndbox.findtext("xmin") or 0.0)
        ymin = float(bndbox.findtext("ymin") or 0.0)
        xmax = float(bndbox.findtext("xmax") or 0.0)
        ymax = float(bndbox.findtext("ymax") or 0.0)
        x1 = max(0.0, min(1.0, xmin / width))
        y1 = max(0.0, min(1.0, ymin / height))
        x2 = max(0.0, min(1.0, xmax / width))
        y2 = max(0.0, min(1.0, ymax / height))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2])
        labels.append(class_name_to_id[class_name])
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), torch.tensor(labels, dtype=torch.long)


def load_voc_xml_annotations(label_path: str | Path) -> tuple[torch.Tensor, list[str]]:
    label_path = Path(label_path)
    if not label_path.exists():
        return torch.empty(0, 4), []

    root = ET.parse(label_path).getroot()
    size_node = root.find("size")
    if size_node is None:
        raise ValueError(f"VOC xml missing <size>: {label_path}")
    width_text = size_node.findtext("width")
    height_text = size_node.findtext("height")
    width = float(width_text) if width_text else 0.0
    height = float(height_text) if height_text else 0.0
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"VOC xml has invalid size: {label_path}")

    boxes: list[list[float]] = []
    names: list[str] = []
    for obj in root.findall("object"):
        class_name = (obj.findtext("name") or "").strip()
        if not class_name:
            continue
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = float(bndbox.findtext("xmin") or 0.0)
        ymin = float(bndbox.findtext("ymin") or 0.0)
        xmax = float(bndbox.findtext("xmax") or 0.0)
        ymax = float(bndbox.findtext("ymax") or 0.0)
        x1 = max(0.0, min(1.0, xmin / width))
        y1 = max(0.0, min(1.0, ymin / height))
        x2 = max(0.0, min(1.0, xmax / width))
        y2 = max(0.0, min(1.0, ymax / height))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2])
        names.append(class_name)
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), names


def load_image_annotations(
    labels_dir: str | Path,
    image_path: str | Path,
    class_names: list[str],
) -> tuple[torch.Tensor, torch.Tensor, Path]:
    label_path = find_supported_label_path(labels_dir, image_path)
    if label_path.suffix.lower() == ".xml":
        boxes, labels = load_voc_xml_labels(label_path, class_names)
    else:
        boxes, labels = load_yolo_labels(label_path)
    return boxes, labels, label_path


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


def build_prompt_tensors_from_sources(
    prompt_input: str | Path,
    labels_dir: str | Path,
    config: AppConfig,
) -> dict[str, object]:
    prompt_image_paths = resolve_image_paths(prompt_input)
    prompt_records: list[dict[str, object]] = []
    prompt_class_keys: set[str] = set()

    for image_path in prompt_image_paths:
        label_path = find_supported_label_path(labels_dir, image_path)
        if label_path.suffix.lower() == ".xml":
            boxes, raw_names = load_voc_xml_annotations(label_path)
            raw_ids: list[int | str] = raw_names
            class_keys = [f"xml:{name}" for name in raw_names]
            class_names = raw_names
        else:
            boxes, labels = load_yolo_labels(label_path)
            raw_id_values = [int(label) for label in labels.tolist()]
            raw_ids = raw_id_values
            class_keys = [f"yolo:{class_id}" for class_id in raw_id_values]
            class_names = [str(class_id) for class_id in raw_id_values]
        if len(class_keys) == 0:
            continue
        prompt_records.append(
            {
                "image_path": Path(image_path).resolve(),
                "boxes": boxes,
                "raw_ids": raw_ids,
                "class_keys": class_keys,
                "class_names": class_names,
                "label_path": label_path.resolve(),
            }
        )
        prompt_class_keys.update(class_keys)

    if not prompt_records:
        raise RuntimeError("No labeled prompt images found in the provided prompt input.")
    if not prompt_class_keys:
        raise RuntimeError("No prompt classes found in the provided prompt input.")

    sorted_class_keys = sorted(prompt_class_keys)
    key_to_episode = {class_key: episode_id for episode_id, class_key in enumerate(sorted_class_keys)}
    key_to_name: dict[str, str] = {}
    key_to_output_id: dict[str, int | str] = {}
    for record in prompt_records:
        for class_key, class_name, raw_id in zip(
            record["class_keys"],
            record["class_names"],
            record["raw_ids"],
        ):
            key_to_name.setdefault(class_key, str(class_name))
            key_to_output_id.setdefault(class_key, raw_id)

    prompt_images: list[torch.Tensor] = []
    prompt_boxes: list[torch.Tensor] = []
    prompt_dataset_class_ids: list[torch.Tensor] = []
    prompt_episode_class_ids: list[torch.Tensor] = []
    prompt_label_paths: list[str] = []

    for record in prompt_records:
        image_path = record["image_path"]
        boxes = record["boxes"]
        class_keys = record["class_keys"]
        image_tensor, image_meta = _load_letterboxed_image(image_path, config)
        prompt_images.append(image_tensor)
        prompt_boxes.append(transform_boxes_for_letterbox(boxes, image_meta))
        local_class_ids = torch.tensor(
            [key_to_episode[class_key] for class_key in class_keys],
            dtype=torch.long,
        )
        prompt_dataset_class_ids.append(local_class_ids)
        prompt_episode_class_ids.append(
            torch.tensor([key_to_episode[class_key] for class_key in class_keys], dtype=torch.long)
        )
        prompt_label_paths.append(str(record["label_path"]))

    return {
        "prompt_images": torch.stack(prompt_images, dim=0),
        "prompt_boxes": prompt_boxes,
        "prompt_dataset_class_ids": prompt_dataset_class_ids,
        "prompt_episode_class_ids": prompt_episode_class_ids,
        "episode_dataset_class_ids": torch.arange(len(sorted_class_keys), dtype=torch.long),
        "episode_class_output_ids": [key_to_output_id[class_key] for class_key in sorted_class_keys],
        "episode_class_names": [key_to_name[class_key] for class_key in sorted_class_keys],
        "prompt_image_paths": [str(record["image_path"]) for record in prompt_records],
        "prompt_label_paths": prompt_label_paths,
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
        metadata={
            "query_image_path": str(query_image_path),
            "episode_class_names": prompt_state.get("episode_class_names", []),
            "episode_class_output_ids": prompt_state.get("episode_class_output_ids", []),
        },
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
    metadata_class_names = episode.metadata.get("episode_class_names", [])
    metadata_output_ids = episode.metadata.get("episode_class_output_ids", [])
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
        dataset_class_id: int | str = int(episode.episode_dataset_class_ids[episode_class_id].item())
        if episode_class_id < len(metadata_output_ids):
            dataset_class_id = metadata_output_ids[episode_class_id]
        if episode_class_id < len(metadata_class_names):
            class_name = str(metadata_class_names[episode_class_id])
        else:
            dataset_class_id_int = int(episode.episode_dataset_class_ids[episode_class_id].item())
            class_name = (
                class_names[dataset_class_id_int]
                if 0 <= dataset_class_id_int < len(class_names)
                else str(dataset_class_id)
            )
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


def _color_for_class(class_id: int | str) -> tuple[int, int, int]:
    # Deterministic, reasonably separated colors.
    class_key = str(class_id)
    base = sum((index + 1) * ord(char) for index, char in enumerate(class_key)) % 255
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
        color = _color_for_class(detection["class_id"])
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
