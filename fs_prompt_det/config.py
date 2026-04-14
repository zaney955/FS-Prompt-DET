from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class EpisodeSamplingConfig:
    image_size: int = 224
    min_prompt_classes: int = 1
    max_prompt_classes: int = 3
    prompt_instances_per_class: int = 2
    query_negative_prob: float = 0.25
    min_class_instances: int = 4
    max_objects_per_image: int = 6
    seed: int = 13


@dataclass(slots=True)
class ModelConfig:
    image_size: int = 224
    hidden_dim: int = 256
    backbone_name: str = "resnet50"
    backbone_trainable_stages: int = 2
    roi_size: int = 7
    max_prompt_tokens: int = 64
    matcher_num_heads: int = 8
    inference_bg_margin: float = 0.1
    inference_class_margin: float = 0.05


@dataclass(slots=True)
class TrainConfig:
    epochs: int = 2
    batch_size: int = 2
    steps_per_epoch: int = 50
    eval_steps: int = 10
    lr: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    device: str = "cuda"
    gpu_ids: str = ""
    amp_enabled: bool = True
    output_dir: str = "./outputs/default"
    resume: str = ""
    auto_resume: bool = True
    log_interval: int = 10
    num_workers: int = 0


@dataclass(slots=True)
class PostprocessConfig:
    score_threshold: float = 0.05
    threshold_sweep: list[float] = field(default_factory=lambda: [0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    nms_iou_threshold: float = 0.5
    topk_per_class: int = 100
    rerank_iou_threshold: float = 0.6
    rerank_iou_weight: float = 0.15
    containment_threshold: float = 0.85
    containment_area_ratio: float = 0.6


@dataclass(slots=True)
class FitnessConfig:
    recall_gate: float = 0.15
    b_abs_gate: float = 0.75
    deploy_f1_weight: float = 0.40
    deploy_b_abs_weight: float = 0.35
    deploy_precision_weight: float = 0.15
    deploy_b_neg_weight: float = 0.10
    best_deploy_weight: float = 0.85
    best_map_weight: float = 0.15


@dataclass(slots=True)
class LossConfig:
    rpn_objectness_weight: float = 1.0
    rpn_box_weight: float = 1.0
    classification_weight: float = 2.0
    box_l1_weight: float = 3.0
    box_giou_weight: float = 1.5
    roi_fg_iou_thresh: float = 0.5
    roi_bg_iou_thresh: float = 0.4
    roi_batch_size_per_image: int = 256
    roi_positive_fraction: float = 0.25
    hard_negative_iou_thresh: float = 0.5
    hard_negative_ratio: float = 0.75
    bg_margin: float = 0.5
    class_margin: float = 0.25
    bg_margin_weight: float = 0.5
    class_margin_weight: float = 0.5


@dataclass(slots=True)
class DatasetConfig:
    train_list: str = ""
    val_list: str = ""
    labels_dir: str = ""
    resize_cache_enabled: bool = False
    resize_cache_dir: str = "./cache"
    resize_cache_num_workers: int = 4
    class_names: list[str] = field(default_factory=list)


@dataclass(slots=True)
class AppConfig:
    dataset: DatasetConfig
    episode: EpisodeSamplingConfig
    model: ModelConfig
    train: TrainConfig
    postprocess: PostprocessConfig
    fitness: FitnessConfig
    loss: LossConfig


def _build_dataclass(cls, values: dict[str, Any]):
    return cls(**{key: value for key, value in values.items() if key in cls.__dataclass_fields__})


def load_app_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    dataset = _build_dataclass(DatasetConfig, raw.get("dataset", {}))
    episode = _build_dataclass(EpisodeSamplingConfig, raw.get("episode", {}))
    model = _build_dataclass(ModelConfig, raw.get("model", {}))
    train = _build_dataclass(TrainConfig, raw.get("train", {}))
    postprocess = _build_dataclass(PostprocessConfig, raw.get("postprocess", {}))
    fitness = _build_dataclass(FitnessConfig, raw.get("fitness", {}))
    loss = _build_dataclass(LossConfig, raw.get("loss", {}))
    if model.image_size != episode.image_size:
        model.image_size = episode.image_size
    return AppConfig(
        dataset=dataset,
        episode=episode,
        model=model,
        train=train,
        postprocess=postprocess,
        fitness=fitness,
        loss=loss,
    )
