from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from fs_prompt_det.checkpointing import (
    append_history,
    load_checkpoint,
    resolve_resume_path,
    save_checkpoint,
    snapshot_config,
)
from fs_prompt_det.config import AppConfig, load_app_config
from fs_prompt_det.data import YoloTxtEpisodeDataset, collate_episodes
from fs_prompt_det.distributed import (
    barrier,
    cleanup_distributed,
    configure_visible_gpus,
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


def maybe_prewarm_resize_cache(config: AppConfig, device: torch.device) -> None:
    if not config.dataset.resize_cache_enabled:
        return
    if is_main_process():
        print(
            f"[startup] collecting cache image list from {config.dataset.train_list} and {config.dataset.val_list}",
            flush=True,
        )
        image_paths = collect_unique_image_paths([config.dataset.train_list, config.dataset.val_list])
        print(
            f"[startup] prewarming resize cache for {len(image_paths)} images into {config.dataset.resize_cache_dir}",
            flush=True,
        )
        stats = prewarm_resize_cache(
            image_paths=image_paths,
            cache_root=config.dataset.resize_cache_dir,
            image_size=config.episode.image_size,
            num_workers=config.dataset.resize_cache_num_workers,
            show_progress=True,
        )
        print(
            f"resize_cache dir={config.dataset.resize_cache_dir} imgsz={config.episode.image_size} "
            f"total={stats['total']} hits={stats['hits']} misses={stats['misses']} errors={stats['errors']}",
            flush=True,
        )
    if distributed_enabled():
        barrier(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the FS Prompt DET prototype from a single config file.")
    parser.add_argument("--config", type=str, required=True, help="Path to a TOML config file.")
    return parser.parse_args()


def _compute_best_score(metrics: dict[str, float]) -> float:
    return 0.9 * metrics.get("map50_95", 0.0) + 0.1 * metrics.get("ap50", 0.0)


def main() -> None:
    args = parse_args()
    config = load_app_config(args.config)
    visible_gpu_ids = configure_visible_gpus(config.train.gpu_ids)
    print(f"[startup] parsed config={args.config} visible_gpu_ids={visible_gpu_ids}", flush=True)
    device, local_rank = setup_distributed(config.train.device)
    if is_main_process():
        print(
            f"[startup] distributed initialized world_size={get_world_size()} device={device} local_rank={local_rank}",
            flush=True,
        )
    seed_everything(config.episode.seed + get_rank())
    output_dir = Path(config.train.output_dir)
    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
        snapshot_config(args.config, output_dir)
        print(f"[startup] output_dir={output_dir}", flush=True)
    maybe_prewarm_resize_cache(config, device)
    if is_main_process():
        print("[startup] building episodic datasets", flush=True)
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

    if is_main_process():
        print(
            f"[startup] building model backbone={config.model.backbone_name} pretrained={config.model.backbone_pretrained}",
            flush=True,
        )
    model = PromptConditionedDetector(config.model).to(device)
    if distributed_enabled():
        ddp_kwargs = {"find_unused_parameters": config.train.ddp_find_unused_parameters}
        if device.type == "cuda":
            ddp_kwargs.update({"device_ids": [local_rank], "output_device": local_rank})
        model = DistributedDataParallel(model, **ddp_kwargs)
    criterion = PromptDetectionLoss(**dataclasses.asdict(config.loss))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
    )
    amp_enabled = config.train.amp_enabled and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch = 0
    best_score = float("-inf")
    best_metrics: dict[str, float] = {}
    checkpoint_model = model.module if isinstance(model, DistributedDataParallel) else model
    resume_path = resolve_resume_path(output_dir, config.train.resume, config.train.auto_resume)
    if resume_path is not None:
        checkpoint = load_checkpoint(
            resume_path,
            checkpoint_model,
            optimizer=optimizer,
            scaler=scaler,
            map_location=device,
        )
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_score = float(checkpoint.get("best_score", float("-inf")))
        best_metrics = checkpoint.get("best_metrics", {})

    try:
        if is_main_process():
            print(
                f"train_dataset=yolo_txt eligible_classes={len(train_dataset.eligible_classes)} "
                f"train_images={len(train_dataset.image_ids)} val_images={len(eval_dataset.image_ids)} "
                f"world_size={get_world_size()} visible_gpu_ids={visible_gpu_ids} amp_enabled={amp_enabled} "
                f"resume={str(resume_path) if resume_path is not None else 'none'}",
                flush=True,
            )
        for epoch in range(start_epoch, config.train.epochs):
            train_dataset.set_epoch(epoch)
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            train_metrics = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device=device,
                scaler=scaler,
                grad_clip_norm=config.train.grad_clip_norm,
                steps_per_epoch=config.train.steps_per_epoch,
                amp_enabled=amp_enabled,
                amp_dtype=config.train.amp_dtype,
                epoch=epoch,
                log_interval=config.train.log_interval,
            )
            train_metrics = reduce_metrics_dict(train_metrics, device)
            barrier(device)
            if is_main_process() and eval_loader is not None:
                eval_model = model.module if isinstance(model, DistributedDataParallel) else model
                eval_dataset.set_epoch(epoch)
                eval_metrics = evaluate(
                    eval_model,
                    eval_loader,
                    criterion,
                    device=device,
                    steps=config.train.eval_steps,
                    amp_enabled=amp_enabled,
                    amp_dtype=config.train.amp_dtype,
                    score_threshold=config.train.eval_score_threshold,
                    nms_iou_threshold=config.train.eval_nms_iou_threshold,
                    topk_per_class=config.train.eval_topk_per_class,
                    epoch=epoch,
                    log_interval=config.train.log_interval,
                )
                score = _compute_best_score(eval_metrics)
                improved = score >= best_score
                if improved:
                    best_score = score
                    best_metrics = dict(eval_metrics)
                config_dict = dataclasses.asdict(config)
                save_checkpoint(
                    output_dir / "last.pt",
                    eval_model,
                    optimizer,
                    scaler,
                    epoch=epoch,
                    best_score=best_score,
                    best_metrics=best_metrics,
                    config_dict=config_dict,
                )
                if improved:
                    save_checkpoint(
                        output_dir / "best.pt",
                        eval_model,
                        optimizer,
                        scaler,
                        epoch=epoch,
                        best_score=best_score,
                        best_metrics=best_metrics,
                        config_dict=config_dict,
                    )
                record = {
                    "epoch": epoch,
                    "best_score": best_score,
                    "current_score": score,
                    "train": train_metrics,
                    "eval": eval_metrics,
                }
                append_history(output_dir, record)
                print(
                    f"epoch={epoch} train={train_metrics} eval={eval_metrics} score={score:.6f} best={best_score:.6f}",
                    flush=True,
                )
            barrier(device)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
