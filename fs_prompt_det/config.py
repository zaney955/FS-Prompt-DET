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
    patch_size: int = 16
    hidden_dim: int = 256
    backbone_name: str = "patch_transformer"
    backbone_pretrained: bool = False
    backbone_trainable_stages: int = 4
    backbone_depth: int = 4
    backbone_heads: int = 8
    num_feature_levels: int = 3
    num_queries: int = 100
    decoder_layers: int = 4
    roi_size: int = 7
    max_prompt_tokens: int = 64
    dropout: float = 0.1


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
    amp_dtype: str = "float16"
    ddp_find_unused_parameters: bool = True
    eval_score_threshold: float = 0.01
    eval_nms_iou_threshold: float = 0.5
    eval_topk_per_class: int = 300
    output_dir: str = "./outputs/default"
    resume: str = ""
    auto_resume: bool = True
    log_interval: int = 10
    num_workers: int = 0


@dataclass(slots=True)
class LossConfig:
    objectness_weight: float = 1.0
    classification_weight: float = 2.0
    score_weight: float = 0.1
    no_match_weight: float = 2.0
    box_l1_weight: float = 3.0
    box_giou_weight: float = 1.5
    background_class_weight: float = 1.0
    non_prompt_class_weight: float = 1.0
    supervise_non_prompt_as_negative: bool = True
    dense_topk: int = 9
    center_sampling_radius: float = 0.5


@dataclass(slots=True)
class DatasetConfig:
    train_list: str = ""
    val_list: str = ""
    labels_dir: str = ""
    resize_cache_enabled: bool = False
    resize_cache_dir: str = "./cache"
    resize_cache_num_workers: int = 4
    class_names: list[str] = field(default_factory=list)
    train_length: int = 0
    val_length: int = 0


@dataclass(slots=True)
class AppConfig:
    dataset: DatasetConfig
    episode: EpisodeSamplingConfig
    model: ModelConfig
    train: TrainConfig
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
    loss = _build_dataclass(LossConfig, raw.get("loss", {}))
    if model.image_size != episode.image_size:
        model.image_size = episode.image_size
    return AppConfig(dataset=dataset, episode=episode, model=model, train=train, loss=loss)
