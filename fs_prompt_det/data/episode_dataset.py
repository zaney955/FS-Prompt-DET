from __future__ import annotations

import abc
import random
from collections import defaultdict

import torch
from torch.utils.data import Dataset

from fs_prompt_det.config import EpisodeSamplingConfig
from fs_prompt_det.structures import EpisodeSample


class BaseEpisodeDataset(Dataset[EpisodeSample], abc.ABC):
    def __init__(
        self,
        config: EpisodeSamplingConfig,
        length: int = 1000,
        *,
        allowed_class_ids: list[int] | None = None,
        protocol: str = "base_only",
        base_class_ids: list[int] | None = None,
        novel_class_ids: list[int] | None = None,
    ) -> None:
        self.config = config
        self.length = length
        self.epoch = 0
        self.class_to_image_ids: dict[int, set[int]] = defaultdict(set)
        self.class_to_ann_refs: dict[int, list[tuple[int, int]]] = defaultdict(list)
        self.image_id_to_class_ids: dict[int, set[int]] = defaultdict(set)
        self.image_ids: list[int] = []
        self.allowed_class_ids = set(int(class_id) for class_id in allowed_class_ids) if allowed_class_ids else None
        self.protocol = protocol
        self.base_class_ids = set(int(class_id) for class_id in (base_class_ids or []))
        self.novel_class_ids = set(int(class_id) for class_id in (novel_class_ids or []))

    def __len__(self) -> int:
        return self.length

    def _rng(self, index: int) -> random.Random:
        epoch_offset = self.epoch * 1_000_003
        return random.Random(self.config.seed + epoch_offset + index)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    @property
    def eligible_classes(self) -> list[int]:
        return sorted(
            class_id
            for class_id, ann_refs in self.class_to_ann_refs.items()
            if len(ann_refs) >= self.config.min_class_instances
            and (self.allowed_class_ids is None or class_id in self.allowed_class_ids)
        )

    def _sample_episode_classes(self, rng: random.Random) -> list[int]:
        eligible = self.eligible_classes
        if not eligible:
            raise RuntimeError("No eligible classes available for episodic sampling.")
        if self.protocol == "mixed" and self.base_class_ids and self.novel_class_ids:
            base_eligible = [class_id for class_id in eligible if class_id in self.base_class_ids]
            novel_eligible = [class_id for class_id in eligible if class_id in self.novel_class_ids]
            if base_eligible and novel_eligible:
                max_classes = min(self.config.max_prompt_classes, len(eligible))
                min_classes = min(max(self.config.min_prompt_classes, 2), max_classes)
                k = rng.randint(min_classes, max_classes)
                selected = [rng.choice(base_eligible), rng.choice(novel_eligible)]
                remaining = [class_id for class_id in eligible if class_id not in set(selected)]
                extra_count = min(max(k - len(selected), 0), len(remaining))
                if extra_count > 0:
                    selected.extend(rng.sample(remaining, k=extra_count))
                rng.shuffle(selected)
                return selected
        max_classes = min(self.config.max_prompt_classes, len(eligible))
        min_classes = min(self.config.min_prompt_classes, max_classes)
        k = rng.randint(min_classes, max_classes)
        selected = rng.sample(eligible, k=k)
        rng.shuffle(selected)
        return selected

    def _image_contains_any(self, image_id: int, class_ids: set[int]) -> bool:
        if not class_ids:
            return False
        image_class_ids = self.image_id_to_class_ids.get(image_id, set())
        return bool(image_class_ids & class_ids)

    @abc.abstractmethod
    def _load_image_and_annotations(self, image_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def __getitem__(self, index: int) -> EpisodeSample:
        rng = self._rng(index)
        episode_dataset_class_ids = self._sample_episode_classes(rng)
        dataset_to_episode = {dataset_id: episode_id for episode_id, dataset_id in enumerate(episode_dataset_class_ids)}

        prompt_image_ids: set[int] = set()
        for dataset_class_id in episode_dataset_class_ids:
            ann_refs = self.class_to_ann_refs[dataset_class_id]
            sample_count = min(self.config.prompt_instances_per_class, len(ann_refs))
            for image_id, _ in rng.sample(ann_refs, k=sample_count):
                prompt_image_ids.add(image_id)

        prompt_images: list[torch.Tensor] = []
        prompt_boxes: list[torch.Tensor] = []
        prompt_episode_class_ids: list[torch.Tensor] = []
        prompt_dataset_class_ids: list[torch.Tensor] = []
        for image_id in sorted(prompt_image_ids):
            image, boxes, dataset_labels = self._load_image_and_annotations(image_id)
            if dataset_labels.numel() == 0:
                continue
            selected_mask = torch.tensor(
                [int(label.item()) in dataset_to_episode for label in dataset_labels],
                dtype=torch.bool,
            )
            if not selected_mask.any():
                continue
            selected_boxes = boxes[selected_mask]
            selected_dataset_labels = dataset_labels[selected_mask]
            selected_episode_labels = torch.tensor(
                [dataset_to_episode[int(label.item())] for label in selected_dataset_labels],
                dtype=torch.long,
            )
            prompt_images.append(image)
            prompt_boxes.append(selected_boxes)
            prompt_dataset_class_ids.append(selected_dataset_labels)
            prompt_episode_class_ids.append(selected_episode_labels)

        if not prompt_images:
            return self.__getitem__(index + 1)

        positive_query_ids = set()
        for dataset_class_id in episode_dataset_class_ids:
            positive_query_ids.update(self.class_to_image_ids[dataset_class_id])
        negative_query_ids = set(self.image_ids) - positive_query_ids
        positive_candidates = list(positive_query_ids - prompt_image_ids) or list(positive_query_ids)
        negative_candidates = list(negative_query_ids - prompt_image_ids) or list(negative_query_ids)

        selected_base_class_ids = set(episode_dataset_class_ids) & self.base_class_ids
        selected_novel_class_ids = set(episode_dataset_class_ids) & self.novel_class_ids
        if self.protocol == "mixed" and selected_base_class_ids and selected_novel_class_ids:
            mixed_positive_candidates = [
                image_id
                for image_id in positive_candidates
                if self._image_contains_any(image_id, selected_base_class_ids)
                and self._image_contains_any(image_id, selected_novel_class_ids)
            ]
            if mixed_positive_candidates:
                positive_candidates = mixed_positive_candidates

        sample_negative = bool(negative_candidates) and rng.random() < self.config.query_negative_prob
        query_image_id = rng.choice(negative_candidates if sample_negative else positive_candidates)
        query_image, query_all_boxes, query_all_dataset_class_ids = self._load_image_and_annotations(query_image_id)

        query_positive_mask = torch.tensor(
            [int(label.item()) in dataset_to_episode for label in query_all_dataset_class_ids],
            dtype=torch.bool,
        )
        query_boxes = query_all_boxes[query_positive_mask]
        query_dataset_labels = query_all_dataset_class_ids[query_positive_mask]
        query_episode_class_ids = torch.tensor(
            [dataset_to_episode[int(label.item())] for label in query_dataset_labels],
            dtype=torch.long,
        )

        return EpisodeSample(
            prompt_images=torch.stack(prompt_images, dim=0),
            prompt_boxes=prompt_boxes,
            prompt_episode_class_ids=prompt_episode_class_ids,
            prompt_dataset_class_ids=prompt_dataset_class_ids,
            query_image=query_image,
            query_boxes=query_boxes,
            query_episode_class_ids=query_episode_class_ids,
            query_all_boxes=query_all_boxes,
            query_all_dataset_class_ids=query_all_dataset_class_ids,
            episode_dataset_class_ids=torch.tensor(episode_dataset_class_ids, dtype=torch.long),
            metadata={
                "query_image_id": query_image_id,
                "prompt_image_ids": sorted(prompt_image_ids),
                "negative_query": sample_negative,
                "protocol": self.protocol,
            },
        )


def collate_episodes(batch: list[EpisodeSample]) -> list[EpisodeSample]:
    return batch
