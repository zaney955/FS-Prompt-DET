from __future__ import annotations

import argparse

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from fs_prompt_det.config import AppConfig, load_app_config
from fs_prompt_det.data import YoloTxtEpisodeDataset, collate_episodes
from fs_prompt_det.distributed import (
    barrier,
    cleanup_distributed,
    distributed_enabled,
    get_rank,
    get_world_size,
    is_main_process,
    reduce_metrics_dict,
    setup_distributed,
)
from fs_prompt_det.engine import evaluate, train_one_epoch
from fs_prompt_det.losses import PromptDetectionLoss
from fs_prompt_det.model import PromptConditionedDetector
from fs_prompt_det.resize_cache import collect_unique_image_paths, prewarm_resize_cache
from fs_prompt_det.utils import seed_everything


def build_datasets(config: AppConfig):
    train_dataset = YoloTxtEpisodeDataset(
        image_list_file=config.dataset.train_list,
        labels_dir=config.dataset.labels_dir,
        config=config.episode,
        dataset_config=config.dataset,
        length=config.dataset.train_length or max(config.train.steps_per_epoch * config.train.batch_size, 128),
        class_names=config.dataset.class_names,
    )
    eval_dataset = YoloTxtEpisodeDataset(
        image_list_file=config.dataset.val_list,
        labels_dir=config.dataset.labels_dir,
        config=config.episode,
        dataset_config=config.dataset,
        length=config.dataset.val_length or max(config.train.eval_steps * config.train.batch_size, 64),
        class_names=config.dataset.class_names,
    )
    return train_dataset, eval_dataset


def maybe_prewarm_resize_cache(config: AppConfig) -> None:
    if not config.dataset.resize_cache_enabled:
        return
    if is_main_process():
        image_paths = collect_unique_image_paths([config.dataset.train_list, config.dataset.val_list])
        stats = prewarm_resize_cache(
            image_paths=image_paths,
            cache_root=config.dataset.resize_cache_dir,
            image_size=config.episode.image_size,
            num_workers=config.dataset.resize_cache_num_workers,
        )
        print(
            f"resize_cache dir={config.dataset.resize_cache_dir} imgsz={config.episode.image_size} "
            f"total={stats['total']} hits={stats['hits']} misses={stats['misses']} errors={stats['errors']}"
        )
    if distributed_enabled():
        barrier()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the FS Prompt DET prototype from a single config file.")
    parser.add_argument("--config", type=str, required=True, help="Path to a TOML config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_app_config(args.config)
    device, local_rank = setup_distributed(config.train.device)
    seed_everything(config.episode.seed + get_rank())
    maybe_prewarm_resize_cache(config)
    train_dataset, eval_dataset = build_datasets(config)
    train_sampler = None
    if distributed_enabled():
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=True,
            drop_last=False,
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        collate_fn=collate_episodes,
        num_workers=config.train.num_workers,
        pin_memory=device.type == "cuda",
    )
    eval_loader = None
    if is_main_process():
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=config.train.batch_size,
            shuffle=False,
            collate_fn=collate_episodes,
            num_workers=config.train.num_workers,
            pin_memory=device.type == "cuda",
        )

    model = PromptConditionedDetector(config.model).to(device)
    if distributed_enabled():
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        model = DistributedDataParallel(model, **ddp_kwargs)
    criterion = PromptDetectionLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
    )

    try:
        if is_main_process():
            print(
                f"train_dataset=yolo_txt eligible_classes={len(train_dataset.eligible_classes)} "
                f"train_images={len(train_dataset.image_ids)} val_images={len(eval_dataset.image_ids)} "
                f"world_size={get_world_size()}"
            )
        for epoch in range(config.train.epochs):
            train_dataset.set_epoch(epoch)
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            train_metrics = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device=device,
                grad_clip_norm=config.train.grad_clip_norm,
                steps_per_epoch=config.train.steps_per_epoch,
            )
            train_metrics = reduce_metrics_dict(train_metrics, device)
            barrier()
            if is_main_process() and eval_loader is not None:
                eval_model = model.module if isinstance(model, DistributedDataParallel) else model
                eval_dataset.set_epoch(epoch)
                eval_metrics = evaluate(
                    eval_model,
                    eval_loader,
                    criterion,
                    device=device,
                    steps=config.train.eval_steps,
                )
                print(f"epoch={epoch} train={train_metrics} eval={eval_metrics}")
            barrier()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
