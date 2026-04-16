from __future__ import annotations

import random
from collections import defaultdict

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

from fs_prompt_det.config import EpisodeSamplingConfig
from fs_prompt_det.data.episode_dataset import BaseEpisodeDataset
from fs_prompt_det.utils import imagenet_normalize


class SyntheticEpisodeDataset(BaseEpisodeDataset):
    def __init__(
        self,
        config: EpisodeSamplingConfig,
        num_images: int = 256,
        num_classes: int = 8,
        length: int = 1000,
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
        self.num_classes = num_classes
        self.records: dict[int, dict[str, torch.Tensor | list[int]]] = {}
        self._build_corpus(num_images=num_images)

    def _build_corpus(self, num_images: int) -> None:
        rng = random.Random(self.config.seed)
        colors = [
            (220, 20, 60),
            (65, 105, 225),
            (34, 139, 34),
            (255, 140, 0),
            (148, 0, 211),
            (47, 79, 79),
            (255, 99, 71),
            (70, 130, 180),
        ]
        next_image_id = 0
        images_by_class: dict[int, int] = defaultdict(int)
        target_min_images_per_class = max(8, self.config.min_class_instances)

        while next_image_id < num_images or min(images_by_class.values() or [0]) < target_min_images_per_class:
            image = Image.new("RGB", (self.config.image_size, self.config.image_size), color=(245, 245, 245))
            draw = ImageDraw.Draw(image)
            num_objects = rng.randint(0, self.config.max_objects_per_image)
            if next_image_id < self.num_classes:
                force_class = next_image_id
                num_objects = max(1, num_objects)
            else:
                force_class = None
            boxes: list[list[float]] = []
            labels: list[int] = []
            for obj_idx in range(num_objects):
                cls = force_class if obj_idx == 0 and force_class is not None else rng.randrange(self.num_classes)
                w = rng.randint(self.config.image_size // 10, self.config.image_size // 3)
                h = rng.randint(self.config.image_size // 10, self.config.image_size // 3)
                x1 = rng.randint(0, self.config.image_size - w - 1)
                y1 = rng.randint(0, self.config.image_size - h - 1)
                x2 = x1 + w
                y2 = y1 + h
                draw.rectangle([x1, y1, x2, y2], fill=colors[cls % len(colors)], outline=(0, 0, 0), width=2)
                boxes.append(
                    [
                        x1 / self.config.image_size,
                        y1 / self.config.image_size,
                        x2 / self.config.image_size,
                        y2 / self.config.image_size,
                    ]
                )
                labels.append(cls)
                images_by_class[cls] += 1
            self.records[next_image_id] = {
                "image": imagenet_normalize(TF.to_tensor(image)),
                "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor(labels, dtype=torch.long),
            }
            for cls in set(labels):
                self.image_id_to_class_ids[next_image_id].add(cls)
                self.class_to_image_ids[cls].add(next_image_id)
                class_indices = (self.records[next_image_id]["labels"] == cls).nonzero(as_tuple=False).flatten().tolist()
                for ann_idx in class_indices:
                    self.class_to_ann_refs[cls].append((next_image_id, ann_idx))
            self.image_ids.append(next_image_id)
            next_image_id += 1

    def _load_image_and_annotations(self, image_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        record = self.records[image_id]
        return record["image"], record["boxes"], record["labels"]
