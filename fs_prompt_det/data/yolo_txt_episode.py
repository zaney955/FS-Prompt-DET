from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from fs_prompt_det.config import EpisodeSamplingConfig
from fs_prompt_det.data.episode_dataset import BaseEpisodeDataset

Image.MAX_IMAGE_PIXELS = None


class YoloTxtEpisodeDataset(BaseEpisodeDataset):
    def __init__(
        self,
        image_list_file: str | Path,
        labels_dir: str | Path,
        config: EpisodeSamplingConfig,
        length: int = 1000,
        class_names: list[str] | None = None,
    ) -> None:
        super().__init__(config=config, length=length)
        self.image_list_file = Path(image_list_file)
        self.labels_dir = Path(labels_dir)
        self.class_names = class_names or []
        self.records: dict[int, dict[str, object]] = {}
        self._load_index()

    def _load_index(self) -> None:
        with self.image_list_file.open("r", encoding="utf-8") as handle:
            image_paths = [Path(line.strip()) for line in handle if line.strip()]
        for image_id, image_path in enumerate(image_paths):
            label_path = self.labels_dir / f"{image_path.stem}.txt"
            boxes, labels = self._load_yolo_labels(label_path)
            self.records[image_id] = {
                "image_path": image_path,
                "boxes": boxes,
                "labels": labels,
            }
            self.image_ids.append(image_id)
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
        image = Image.open(record["image_path"]).convert("RGB")
        image = TF.resize(image, [self.config.image_size, self.config.image_size])
        tensor = TF.to_tensor(image)
        return tensor, record["boxes"], record["labels"]
