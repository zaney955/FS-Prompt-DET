from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from fs_prompt_det.config import DatasetConfig, EpisodeSamplingConfig
from fs_prompt_det.data.episode_dataset import BaseEpisodeDataset
from fs_prompt_det.resize_cache import (
    get_cache_paths,
    letterbox_image,
    load_cache_meta,
    transform_boxes_for_letterbox,
)
from fs_prompt_det.utils import imagenet_normalize

Image.MAX_IMAGE_PIXELS = None


class YoloTxtEpisodeDataset(BaseEpisodeDataset):
    def __init__(
        self,
        image_list_file: str | Path,
        labels_dir: str | Path,
        config: EpisodeSamplingConfig,
        dataset_config: DatasetConfig,
        length: int = 1000,
        class_names: list[str] | None = None,
        *,
        allowed_class_ids: list[int] | None = None,
        protocol: str = "base_only",
        base_class_ids: list[int] | None = None,
        novel_class_ids: list[int] | None = None,
    ) -> None:
        super().__init__(
            config=config,
            length=length,
            allowed_class_ids=allowed_class_ids,
            protocol=protocol,
            base_class_ids=base_class_ids,
            novel_class_ids=novel_class_ids,
        )
        self.image_list_file = Path(image_list_file)
        self.labels_dir = Path(labels_dir)
        self.dataset_config = dataset_config
        self.resize_cache_enabled = dataset_config.resize_cache_enabled
        self.resize_cache_dir = dataset_config.resize_cache_dir
        self.class_names = class_names or []
        self.records: dict[int, dict[str, object]] = {}
        self._load_index()

    def _load_index(self) -> None:
        with self.image_list_file.open("r", encoding="utf-8") as handle:
            image_paths = [Path(line.strip()) for line in handle if line.strip()]
        for image_id, image_path in enumerate(image_paths):
            label_path = self.labels_dir / f"{image_path.stem}.txt"
            boxes, labels = self._load_yolo_labels(label_path)
            cached_image_path = None
            cache_meta = None
            if self.resize_cache_enabled:
                image_cache_path, _ = get_cache_paths(self.resize_cache_dir, self.config.image_size, image_path)
                cache_meta = load_cache_meta(self.resize_cache_dir, self.config.image_size, image_path)
                if image_cache_path.exists() and cache_meta is not None:
                    cached_image_path = image_cache_path
            self.records[image_id] = {
                "image_path": image_path,
                "cached_image_path": cached_image_path,
                "cache_meta": cache_meta,
                "boxes": boxes,
                "labels": labels,
            }
            self.image_ids.append(image_id)
            self.image_id_to_class_ids[image_id].update(int(class_id) for class_id in labels.tolist())
            for ann_idx, class_id in enumerate(labels.tolist()):
                self.class_to_image_ids[class_id].add(image_id)
                self.class_to_ann_refs[class_id].append((image_id, ann_idx))

    def _load_yolo_labels(self, label_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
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

    def _load_image_and_annotations(self, image_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        record = self.records[image_id]
        boxes = record["boxes"]
        cache_meta = record["cache_meta"]
        cached_image_path = record["cached_image_path"]
        if cached_image_path is not None and cache_meta is not None:
            image = Image.open(cached_image_path).convert("RGB")
            tensor = imagenet_normalize(TF.to_tensor(image))
            transformed_boxes = transform_boxes_for_letterbox(boxes, cache_meta)
            return tensor, transformed_boxes, record["labels"]

        image = Image.open(record["image_path"]).convert("RGB")
        image, meta = letterbox_image(image, image_size=self.config.image_size)
        tensor = imagenet_normalize(TF.to_tensor(image))
        transformed_boxes = transform_boxes_for_letterbox(boxes, meta)
        return tensor, transformed_boxes, record["labels"]
