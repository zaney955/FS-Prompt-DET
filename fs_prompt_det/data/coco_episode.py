from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from fs_prompt_det.config import EpisodeSamplingConfig
from fs_prompt_det.data.episode_dataset import BaseEpisodeDataset
from fs_prompt_det.utils import normalize_boxes_xyxy, resize_boxes_xyxy

Image.MAX_IMAGE_PIXELS = None


class CocoEpisodeDataset(BaseEpisodeDataset):
    def __init__(
        self,
        image_root: str | Path,
        annotation_file: str | Path,
        config: EpisodeSamplingConfig,
        length: int = 1000,
    ) -> None:
        super().__init__(config=config, length=length)
        self.image_root = Path(image_root)
        with open(annotation_file, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        self.images = {image["id"]: image for image in data["images"]}
        self.annotations_by_image: dict[int, list[dict]] = defaultdict(list)
        for ann_idx, ann in enumerate(data["annotations"]):
            if ann.get("iscrowd", 0):
                continue
            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:
                continue
            image_id = ann["image_id"]
            dataset_class_id = int(ann["category_id"])
            self.annotations_by_image[image_id].append(
                {
                    "ann_idx": ann_idx,
                    "dataset_class_id": dataset_class_id,
                    "bbox_xyxy": [x, y, x + w, y + h],
                }
            )
            self.class_to_image_ids[dataset_class_id].add(image_id)
            self.class_to_ann_refs[dataset_class_id].append((image_id, ann_idx))
        self.image_ids = sorted(self.images.keys())

    def _load_image_and_annotations(self, image_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_info = self.images[image_id]
        image_path = self.image_root / image_info["file_name"]
        image = Image.open(image_path).convert("RGB")
        old_size = image.size
        tensor = TF.to_tensor(TF.resize(image, [self.config.image_size, self.config.image_size]))
        annotations = self.annotations_by_image.get(image_id, [])
        if not annotations:
            return tensor, torch.empty(0, 4), torch.empty(0, dtype=torch.long)
        boxes = torch.tensor([ann["bbox_xyxy"] for ann in annotations], dtype=torch.float32)
        boxes = resize_boxes_xyxy(boxes, old_size=old_size, new_size=self.config.image_size)
        boxes = normalize_boxes_xyxy(boxes, image_size=self.config.image_size)
        dataset_labels = torch.tensor([ann["dataset_class_id"] for ann in annotations], dtype=torch.long)
        return tensor, boxes, dataset_labels
