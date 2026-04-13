from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from fs_prompt_det.config import AppConfig, load_app_config
from fs_prompt_det.data import SyntheticEpisodeDataset, YoloTxtEpisodeDataset, collate_episodes
from fs_prompt_det.engine import evaluate, train_one_epoch
from fs_prompt_det.losses import PromptDetectionLoss
from fs_prompt_det.model import PromptConditionedDetector
from fs_prompt_det.utils import seed_everything


def build_datasets(config: AppConfig):
    if config.dataset.type == "synthetic":
        train_dataset = SyntheticEpisodeDataset(
            config=config.episode,
            num_images=256,
            num_classes=max(len(config.dataset.class_names), 8),
            length=config.dataset.train_length or max(config.train.steps_per_epoch * config.train.batch_size, 64),
        )
        eval_dataset = SyntheticEpisodeDataset(
            config=config.episode,
            num_images=128,
            num_classes=max(len(config.dataset.class_names), 8),
            length=config.dataset.val_length or max(config.train.eval_steps * config.train.batch_size, 32),
        )
        return train_dataset, eval_dataset
    if config.dataset.type != "yolo_txt":
        raise ValueError(f"Unsupported dataset.type: {config.dataset.type}")
    train_dataset = YoloTxtEpisodeDataset(
        image_list_file=config.dataset.train_list,
        labels_dir=config.dataset.labels_dir,
        config=config.episode,
        length=config.dataset.train_length or max(config.train.steps_per_epoch * config.train.batch_size, 128),
        class_names=config.dataset.class_names,
    )
    eval_dataset = YoloTxtEpisodeDataset(
        image_list_file=config.dataset.val_list,
        labels_dir=config.dataset.labels_dir,
        config=config.episode,
        length=config.dataset.val_length or max(config.train.eval_steps * config.train.batch_size, 64),
        class_names=config.dataset.class_names,
    )
    return train_dataset, eval_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the FS Prompt DET prototype from a single config file.")
    parser.add_argument("--config", type=str, required=True, help="Path to a TOML config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_app_config(args.config)
    seed_everything(config.episode.seed)

    device = torch.device(
        config.train.device if torch.cuda.is_available() or config.train.device == "cpu" else "cpu"
    )
    train_dataset, eval_dataset = build_datasets(config)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        collate_fn=collate_episodes,
        num_workers=config.train.num_workers,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        collate_fn=collate_episodes,
        num_workers=config.train.num_workers,
    )

    model = PromptConditionedDetector(config.model).to(device)
    criterion = PromptDetectionLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
    )

    print(
        f"train_dataset={config.dataset.type} eligible_classes={len(train_dataset.eligible_classes)} "
        f"train_images={len(train_dataset.image_ids)} val_images={len(eval_dataset.image_ids)}"
    )
    for epoch in range(config.train.epochs):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device=device,
            grad_clip_norm=config.train.grad_clip_norm,
            steps_per_epoch=config.train.steps_per_epoch,
        )
        eval_metrics = evaluate(
            model,
            eval_loader,
            criterion,
            device=device,
            steps=config.train.eval_steps,
        )
        print(f"epoch={epoch} train={train_metrics} eval={eval_metrics}")


if __name__ == "__main__":
    main()
