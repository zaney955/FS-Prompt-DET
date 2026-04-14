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
        length=max(config.train.steps_per_epoch * config.train.batch_size, 128),
        class_names=config.dataset.class_names,
    )
    eval_dataset = YoloTxtEpisodeDataset(
        image_list_file=config.dataset.val_list,
        labels_dir=config.dataset.labels_dir,
        config=config.episode,
        dataset_config=config.dataset,
        length=max(config.train.eval_steps * config.train.batch_size, 64),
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


def _compute_best_map_score(metrics: dict[str, float]) -> float:
    return float(metrics.get("map50_95", 0.0))


def _compute_best_f1_score(metrics: dict[str, float]) -> float:
    return float(metrics.get("best_f1_sweep", metrics.get("f1_50", 0.0)))


def _compute_deploy_selection(metrics: dict[str, object], config: AppConfig) -> dict[str, float | bool]:
    threshold_metrics = metrics.get("threshold_sweep", {})
    if not isinstance(threshold_metrics, dict) or not threshold_metrics:
        return {
            "deploy_threshold": float(config.postprocess.score_threshold),
            "deploy_score": 0.0,
            "precision@deploy": 0.0,
            "recall@deploy": 0.0,
            "f1@deploy": 0.0,
            "b_neg@deploy": 0.0,
            "b_abs@deploy": 0.0,
            "negative_query_any_fp_rate@deploy": 1.0,
            "absent_class_fp_rate@deploy": float(metrics.get("absent_class_fp_rate", 0.0)),
            "deploy_candidate_passed": False,
        }

    def deploy_score_for(values: dict[str, float]) -> float:
        return (
            config.fitness.deploy_f1_weight * float(values.get("f1", 0.0))
            + config.fitness.deploy_b_abs_weight * float(values.get("b_abs", 0.0))
            + config.fitness.deploy_precision_weight * float(values.get("precision", 0.0))
            + config.fitness.deploy_b_neg_weight * float(values.get("b_neg", 0.0))
        )

    parsed_thresholds: list[tuple[float, dict[str, float], bool]] = []
    for threshold_key, values in threshold_metrics.items():
        if not isinstance(values, dict):
            continue
        threshold = float(threshold_key)
        recall = float(values.get("recall", 0.0))
        b_abs = float(values.get("b_abs", 0.0))
        passed = recall >= config.fitness.recall_gate and b_abs >= config.fitness.b_abs_gate
        parsed_thresholds.append((threshold, values, passed))

    if not parsed_thresholds:
        return {
            "deploy_threshold": float(config.postprocess.score_threshold),
            "deploy_score": 0.0,
            "precision@deploy": 0.0,
            "recall@deploy": 0.0,
            "f1@deploy": 0.0,
            "b_neg@deploy": 0.0,
            "b_abs@deploy": 0.0,
            "negative_query_any_fp_rate@deploy": 1.0,
            "absent_class_fp_rate@deploy": float(metrics.get("absent_class_fp_rate", 0.0)),
            "deploy_candidate_passed": False,
        }

    passed_candidates = [(thr, vals) for thr, vals, passed in parsed_thresholds if passed]
    fallback_candidates = [(thr, vals) for thr, vals, _ in parsed_thresholds]
    deploy_candidates = passed_candidates if passed_candidates else fallback_candidates
    deploy_threshold, deploy_values = max(deploy_candidates, key=lambda item: deploy_score_for(item[1]))
    return {
        "deploy_threshold": float(deploy_threshold),
        "deploy_score": float(deploy_score_for(deploy_values)),
        "precision@deploy": float(deploy_values.get("precision", 0.0)),
        "recall@deploy": float(deploy_values.get("recall", 0.0)),
        "f1@deploy": float(deploy_values.get("f1", 0.0)),
        "b_neg@deploy": float(deploy_values.get("b_neg", 0.0)),
        "b_abs@deploy": float(deploy_values.get("b_abs", 0.0)),
        "negative_query_any_fp_rate@deploy": float(deploy_values.get("negative_query_any_fp_rate", 1.0)),
        "absent_class_fp_rate@deploy": float(deploy_values.get("absent_class_fp_rate", 0.0)),
        "deploy_candidate_passed": bool(passed_candidates),
    }


def _compute_best_fitness(metrics: dict[str, object], config: AppConfig) -> tuple[float, dict[str, float | bool]]:
    deploy = _compute_deploy_selection(metrics, config)
    best_fitness = (
        config.fitness.best_deploy_weight * float(deploy["deploy_score"])
        + config.fitness.best_map_weight * float(metrics.get("map50_95", 0.0))
    )
    return best_fitness, deploy


def _summarize_history_record(
    epoch: int,
    train_metrics: dict[str, float],
    eval_metrics: dict[str, float],
    best_fitness: float,
    best_map_score: float,
    best_f1_score: float,
    deploy_metrics: dict[str, float | bool],
) -> dict[str, object]:
    return {
        "epoch": epoch,
        "train_loss": float(train_metrics.get("loss", 0.0)),
        "best_fitness": best_fitness,
        "best_map_score": best_map_score,
        "best_f1_score": best_f1_score,
        "eval": {
            "ap50": float(eval_metrics.get("ap50", 0.0)),
            "map50_95": float(eval_metrics.get("map50_95", 0.0)),
            "precision50": float(eval_metrics.get("precision50", 0.0)),
            "recall50": float(eval_metrics.get("recall50", 0.0)),
            "f1_50": float(eval_metrics.get("f1_50", 0.0)),
            "best_f1_sweep": float(eval_metrics.get("best_f1_sweep", 0.0)),
            "best_f1_threshold": float(eval_metrics.get("best_f1_threshold", 0.0)),
            "deploy_threshold": float(deploy_metrics.get("deploy_threshold", 0.0)),
            "deploy_score": float(deploy_metrics.get("deploy_score", 0.0)),
            "precision@deploy": float(deploy_metrics.get("precision@deploy", 0.0)),
            "recall@deploy": float(deploy_metrics.get("recall@deploy", 0.0)),
            "f1@deploy": float(deploy_metrics.get("f1@deploy", 0.0)),
            "b_neg@deploy": float(deploy_metrics.get("b_neg@deploy", 0.0)),
            "b_abs@deploy": float(deploy_metrics.get("b_abs@deploy", 0.0)),
            "negative_query_any_fp_rate": float(eval_metrics.get("negative_query_any_fp_rate", 0.0)),
            "absent_class_fp_rate": float(eval_metrics.get("absent_class_fp_rate", 0.0)),
            "avg_best_iou_top20": float(eval_metrics.get("avg_best_iou_top20", 0.0)),
        },
    }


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
    eval_dataset.set_epoch(0)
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
            f"[startup] building model backbone={config.model.backbone_name}",
            flush=True,
        )
    model = PromptConditionedDetector(config.model).to(device)
    if distributed_enabled():
        ddp_kwargs = {"find_unused_parameters": False}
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
    best_fitness = float("-inf")
    best_map_score = float("-inf")
    best_metrics: dict[str, float | dict[str, float] | bool] = {}
    best_f1_score = float("-inf")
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
        best_fitness = float(checkpoint.get("best_fitness", checkpoint.get("best_score", float("-inf"))))
        best_map_score = float(checkpoint.get("best_map_score", float("-inf")))
        best_metrics = checkpoint.get("best_metrics", {})
        best_f1_score = float(checkpoint.get("best_f1_score", float("-inf")))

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
                amp_dtype="float16",
                epoch=epoch,
                log_interval=config.train.log_interval,
            )
            train_metrics = reduce_metrics_dict(train_metrics, device)
            barrier(device)
            if is_main_process() and eval_loader is not None:
                eval_model = model.module if isinstance(model, DistributedDataParallel) else model
                eval_metrics = evaluate(
                    eval_model,
                    eval_loader,
                    criterion,
                    device=device,
                    steps=config.train.eval_steps,
                    amp_enabled=amp_enabled,
                    amp_dtype="float16",
                    score_threshold=config.postprocess.score_threshold,
                    threshold_sweep=config.postprocess.threshold_sweep,
                    nms_iou_threshold=config.postprocess.nms_iou_threshold,
                    topk_per_class=config.postprocess.topk_per_class,
                    rerank_iou_threshold=config.postprocess.rerank_iou_threshold,
                    rerank_iou_weight=config.postprocess.rerank_iou_weight,
                    containment_threshold=config.postprocess.containment_threshold,
                    containment_area_ratio=config.postprocess.containment_area_ratio,
                    epoch=epoch,
                    log_interval=config.train.log_interval,
                )
                current_best_fitness, deploy_metrics = _compute_best_fitness(eval_metrics, config)
                map_score = _compute_best_map_score(eval_metrics)
                f1_score = _compute_best_f1_score(eval_metrics)
                improved = bool(deploy_metrics["deploy_candidate_passed"]) and current_best_fitness >= best_fitness
                improved_map = map_score >= best_map_score
                improved_f1 = f1_score >= best_f1_score
                if improved:
                    best_fitness = current_best_fitness
                    best_metrics = dict(eval_metrics)
                    best_metrics.update(deploy_metrics)
                if improved_map:
                    best_map_score = map_score
                if improved_f1:
                    best_f1_score = f1_score
                config_dict = dataclasses.asdict(config)
                save_checkpoint(
                    output_dir / "last.pt",
                    eval_model,
                    optimizer,
                    scaler,
                    epoch=epoch,
                    best_score=best_fitness,
                    best_metrics=best_metrics,
                    config_dict=config_dict,
                    extra_state={
                        "best_fitness": best_fitness,
                        "best_map_score": best_map_score,
                        "best_f1_score": best_f1_score,
                        "deploy_metrics": deploy_metrics,
                        "best_deploy_threshold": deploy_metrics["deploy_threshold"],
                    },
                )
                if improved:
                    save_checkpoint(
                        output_dir / "best.pt",
                        eval_model,
                        optimizer,
                        scaler,
                        epoch=epoch,
                        best_score=best_fitness,
                        best_metrics=best_metrics,
                        config_dict=config_dict,
                        extra_state={
                            "best_fitness": best_fitness,
                            "best_map_score": best_map_score,
                            "best_f1_score": best_f1_score,
                            "deploy_metrics": deploy_metrics,
                            "best_deploy_threshold": deploy_metrics["deploy_threshold"],
                        },
                    )
                if improved_map:
                    save_checkpoint(
                        output_dir / "best_map.pt",
                        eval_model,
                        optimizer,
                        scaler,
                        epoch=epoch,
                        best_score=best_map_score,
                        best_metrics=eval_metrics,
                        config_dict=config_dict,
                        extra_state={
                            "best_map_score": best_map_score,
                            "best_fitness": best_fitness,
                            "best_f1_score": best_f1_score,
                            "deploy_metrics": deploy_metrics,
                        },
                    )
                if improved_f1:
                    save_checkpoint(
                        output_dir / "best_f1.pt",
                        eval_model,
                        optimizer,
                        scaler,
                        epoch=epoch,
                        best_score=best_f1_score,
                        best_metrics=eval_metrics,
                        config_dict=config_dict,
                        extra_state={
                            "best_map_score": best_map_score,
                            "best_fitness": best_fitness,
                            "best_f1_score": best_f1_score,
                            "deploy_metrics": deploy_metrics,
                            "best_f1_threshold": eval_metrics.get("best_f1_threshold", 0.0),
                        },
                    )
                record = _summarize_history_record(
                    epoch=epoch,
                    train_metrics=train_metrics,
                    eval_metrics=eval_metrics,
                    best_fitness=best_fitness,
                    best_map_score=best_map_score,
                    best_f1_score=best_f1_score,
                    deploy_metrics=deploy_metrics,
                )
                append_history(output_dir, record)
                print(
                    f"epoch={epoch} train={train_metrics} eval={eval_metrics} "
                    f"fitness={current_best_fitness:.6f} deploy={deploy_metrics['deploy_threshold']:.3f} "
                    f"best={best_fitness:.6f}",
                    flush=True,
                )
            barrier(device)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
