from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
from typing import Sequence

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

PROTOCOL_CHECKPOINT_STEMS = {
    "base_only": "base",
    "novel_only": "novel",
    "mixed": "mixed",
}


def _allowed_class_ids_for_protocol(config: AppConfig, protocol: str) -> list[int]:
    if protocol == "novel_only":
        return list(config.split.val_novel_class_ids)
    if protocol == "mixed":
        return sorted(set(config.split.val_base_class_ids) | set(config.split.val_novel_class_ids))
    return list(config.split.val_base_class_ids)


def build_datasets(config: AppConfig):
    train_dataset = YoloTxtEpisodeDataset(
        image_list_file=config.dataset.train_list,
        labels_dir=config.dataset.labels_dir,
        config=config.episode,
        dataset_config=config.dataset,
        length=max(config.train.steps_per_epoch * config.train.batch_size, 128),
        class_names=config.dataset.class_names,
        allowed_class_ids=config.split.train_base_class_ids,
        protocol="base_only",
        base_class_ids=config.split.train_base_class_ids,
        novel_class_ids=config.split.val_novel_class_ids,
    )
    eval_datasets: dict[str, YoloTxtEpisodeDataset] = {}
    eval_length = max(config.train.eval_steps * config.train.batch_size, 64)
    for protocol in config.split.eval_protocols:
        allowed_class_ids = _allowed_class_ids_for_protocol(config, protocol)
        if not allowed_class_ids:
            continue
        eval_datasets[protocol] = YoloTxtEpisodeDataset(
            image_list_file=config.dataset.val_list,
            labels_dir=config.dataset.labels_dir,
            config=config.episode,
            dataset_config=config.dataset,
            length=eval_length,
            class_names=config.dataset.class_names,
            allowed_class_ids=allowed_class_ids,
            protocol=protocol,
            base_class_ids=config.split.val_base_class_ids,
            novel_class_ids=config.split.val_novel_class_ids,
        )
    return train_dataset, eval_datasets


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


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the FS Prompt DET prototype from a single config file.")
    parser.add_argument("--config", type=str, required=True, help="Path to a TOML config file.")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="__AUTO_RESUME__",
        default=None,
        help="Resume training. Use without a value to load <output_dir>/last.pt, or pass an explicit checkpoint path.",
    )
    return parser


def parse_args() -> argparse.Namespace:
    return _build_arg_parser().parse_args()


def parse_args_from(argv: Sequence[str]) -> argparse.Namespace:
    return _build_arg_parser().parse_args(list(argv))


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


def _compute_protocol_score(protocol: str, metrics: dict[str, object], deploy: dict[str, float | bool], config: AppConfig) -> float:
    map_score = float(metrics.get("map50_95", 0.0))
    if protocol == "novel_only":
        roi_quality_auc = float(metrics.get("roi_quality_auc", metrics.get("roi_match_auc", 0.0)))
        prompt_swap_sensitivity = max(float(metrics.get("prompt_swap_sensitivity", 0.0)), 0.0)
        return (
            0.30 * map_score
            + 0.25 * float(deploy.get("f1@deploy", 0.0))
            + 0.15 * float(deploy.get("recall@deploy", 0.0))
            + 0.10 * float(deploy.get("b_abs@deploy", 0.0))
            + 0.15 * roi_quality_auc
            + 0.05 * prompt_swap_sensitivity
        )
    if protocol == "mixed":
        return (
            0.50 * float(deploy.get("deploy_score", 0.0))
            + 0.20 * map_score
            + 0.20 * float(deploy.get("b_abs@deploy", 0.0))
            + 0.10 * float(deploy.get("b_neg@deploy", 0.0))
        )
    return (
        config.fitness.best_deploy_weight * float(deploy.get("deploy_score", 0.0))
        + config.fitness.best_map_weight * map_score
    )


def _summarize_protocol_record(
    metrics: dict[str, float],
    deploy_metrics: dict[str, float | bool],
    protocol_score: float,
) -> dict[str, object]:
    record = {
        "score": float(protocol_score),
        "ap50": float(metrics.get("ap50", 0.0)),
        "map50_95": float(metrics.get("map50_95", 0.0)),
        "precision50": float(metrics.get("precision50", 0.0)),
        "recall50": float(metrics.get("recall50", 0.0)),
        "f1_50": float(metrics.get("f1_50", 0.0)),
        "best_f1_sweep": float(metrics.get("best_f1_sweep", 0.0)),
        "best_f1_threshold": float(metrics.get("best_f1_threshold", 0.0)),
        "deploy_threshold": float(deploy_metrics.get("deploy_threshold", 0.0)),
        "deploy_score": float(deploy_metrics.get("deploy_score", 0.0)),
        "precision@deploy": float(deploy_metrics.get("precision@deploy", 0.0)),
        "recall@deploy": float(deploy_metrics.get("recall@deploy", 0.0)),
        "f1@deploy": float(deploy_metrics.get("f1@deploy", 0.0)),
        "b_neg@deploy": float(deploy_metrics.get("b_neg@deploy", 0.0)),
        "b_abs@deploy": float(deploy_metrics.get("b_abs@deploy", 0.0)),
        "negative_query_any_fp_rate": float(metrics.get("negative_query_any_fp_rate", 0.0)),
        "absent_class_fp_rate": float(metrics.get("absent_class_fp_rate", 0.0)),
        "avg_best_iou_top20": float(metrics.get("avg_best_iou_top20", 0.0)),
        "avg_max_score": float(metrics.get("avg_max_score", 0.0)),
        "avg_raw_max_score": float(metrics.get("avg_raw_max_score", 0.0)),
        "score_survival_rate": float(metrics.get("score_survival_rate", 0.0)),
        "roi_match_auc": float(metrics.get("roi_match_auc", 0.0)),
        "roi_quality_auc": float(metrics.get("roi_quality_auc", 0.0)),
        "prompt_swap_sensitivity": float(metrics.get("prompt_swap_sensitivity", 0.0)),
    }
    for key, value in metrics.items():
        if key.startswith("proposal_recall@"):
            record[key] = float(value)
    return record


def _summarize_history_record(
    epoch: int,
    train_metrics: dict[str, float],
    eval_results: dict[str, dict[str, object]],
    primary_protocol: str,
    best_fitness: float,
    best_map_score: float,
    best_f1_score: float,
    best_protocol_scores: dict[str, float],
) -> dict[str, object]:
    primary_result = eval_results[primary_protocol]
    primary_metrics = primary_result["metrics"]
    primary_deploy = primary_result["deploy"]
    return {
        "epoch": epoch,
        "primary_eval_protocol": primary_protocol,
        "train_loss": float(train_metrics.get("loss", 0.0)),
        "best_fitness": best_fitness,
        "best_map_score": best_map_score,
        "best_f1_score": best_f1_score,
        "best_protocol_scores": {protocol: float(score) for protocol, score in best_protocol_scores.items()},
        "eval": _summarize_protocol_record(primary_metrics, primary_deploy, float(primary_result["score"])),
        "eval_by_protocol": {
            protocol: _summarize_protocol_record(result["metrics"], result["deploy"], float(result["score"]))
            for protocol, result in eval_results.items()
        },
    }


def main() -> None:
    args = parse_args()
    config = load_app_config(args.config)
    cli_resume_requested = args.resume is not None
    if args.resume == "__AUTO_RESUME__":
        config.train.resume = ""
        config.train.auto_resume = True
    elif isinstance(args.resume, str):
        config.train.resume = args.resume
        config.train.auto_resume = False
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
    train_dataset, eval_datasets = build_datasets(config)
    for eval_dataset in eval_datasets.values():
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
    eval_loaders: dict[str, DataLoader] = {}
    if is_main_process():
        for protocol, eval_dataset in eval_datasets.items():
            eval_loaders[protocol] = DataLoader(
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
    config_dict = dataclasses.asdict(config)
    start_epoch = 0
    best_fitness = float("-inf")
    best_map_score = float("-inf")
    best_metrics: dict[str, object] = {}
    best_f1_score = float("-inf")
    best_protocol_scores = {protocol: float("-inf") for protocol in eval_datasets}
    best_protocol_metrics: dict[str, dict[str, object]] = {}
    checkpoint_model = model.module if isinstance(model, DistributedDataParallel) else model
    resume_path = resolve_resume_path(output_dir, config.train.resume, config.train.auto_resume)
    if cli_resume_requested and resume_path is None:
        expected_path = Path(config.train.resume) if config.train.resume else output_dir / "last.pt"
        raise FileNotFoundError(f"Requested resume checkpoint not found: {expected_path}")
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
        loaded_protocol_scores = checkpoint.get("best_protocol_scores", {})
        if isinstance(loaded_protocol_scores, dict):
            for protocol in best_protocol_scores:
                if protocol in loaded_protocol_scores:
                    best_protocol_scores[protocol] = float(loaded_protocol_scores[protocol])
        loaded_protocol_metrics = checkpoint.get("best_protocol_metrics", {})
        if isinstance(loaded_protocol_metrics, dict):
            best_protocol_metrics = loaded_protocol_metrics

    try:
        if is_main_process():
            eval_summary = ", ".join(
                f"{protocol}:{len(dataset.eligible_classes)}"
                for protocol, dataset in eval_datasets.items()
            ) or "none"
            print(
                f"train_dataset=yolo_txt eligible_classes={len(train_dataset.eligible_classes)} "
                f"train_images={len(train_dataset.image_ids)} "
                f"eval_protocols={config.split.eval_protocols} primary_eval_protocol={config.split.primary_eval_protocol} "
                f"eval_eligible_classes={eval_summary} "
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
            if is_main_process() and eval_loaders:
                eval_model = model.module if isinstance(model, DistributedDataParallel) else model
                eval_results: dict[str, dict[str, object]] = {}
                for protocol, eval_loader in eval_loaders.items():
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
                    deploy_metrics = _compute_deploy_selection(eval_metrics, config)
                    protocol_score = _compute_protocol_score(protocol, eval_metrics, deploy_metrics, config)
                    eval_results[protocol] = {
                        "metrics": eval_metrics,
                        "deploy": deploy_metrics,
                        "score": protocol_score,
                    }
                    if protocol_score >= best_protocol_scores.get(protocol, float("-inf")):
                        best_protocol_scores[protocol] = protocol_score
                        best_protocol_metrics[protocol] = {
                            "metrics": dict(eval_metrics),
                            "deploy": dict(deploy_metrics),
                            "score": float(protocol_score),
                        }
                        save_checkpoint(
                            output_dir / f"best_{PROTOCOL_CHECKPOINT_STEMS.get(protocol, protocol)}.pt",
                            eval_model,
                            optimizer,
                            scaler,
                            epoch=epoch,
                            best_score=protocol_score,
                            best_metrics=best_protocol_metrics[protocol],
                            config_dict=config_dict,
                            extra_state={
                                "protocol": protocol,
                                "protocol_score": protocol_score,
                                "best_protocol_scores": best_protocol_scores,
                                "best_protocol_metrics": best_protocol_metrics,
                                "best_fitness": best_fitness,
                                "best_map_score": best_map_score,
                                "best_f1_score": best_f1_score,
                            },
                        )

                primary_protocol = (
                    config.split.primary_eval_protocol
                    if config.split.primary_eval_protocol in eval_results
                    else next(iter(eval_results))
                )
                primary_result = eval_results[primary_protocol]
                eval_metrics = primary_result["metrics"]
                deploy_metrics = primary_result["deploy"]
                current_best_fitness = float(primary_result["score"])
                map_score = _compute_best_map_score(eval_metrics)
                f1_score = _compute_best_f1_score(eval_metrics)
                improved = current_best_fitness >= best_fitness
                improved_map = map_score >= best_map_score
                improved_f1 = f1_score >= best_f1_score
                if improved:
                    best_fitness = current_best_fitness
                    best_metrics = {
                        "protocol": primary_protocol,
                        "metrics": dict(eval_metrics),
                        "deploy": dict(deploy_metrics),
                        "score": current_best_fitness,
                    }
                if improved_map:
                    best_map_score = map_score
                if improved_f1:
                    best_f1_score = f1_score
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
                        "primary_eval_protocol": primary_protocol,
                        "deploy_metrics": deploy_metrics,
                        "best_deploy_threshold": deploy_metrics["deploy_threshold"],
                        "best_protocol_scores": best_protocol_scores,
                        "best_protocol_metrics": best_protocol_metrics,
                        "latest_eval_results": eval_results,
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
                            "primary_eval_protocol": primary_protocol,
                            "deploy_metrics": deploy_metrics,
                            "best_deploy_threshold": deploy_metrics["deploy_threshold"],
                            "best_protocol_scores": best_protocol_scores,
                            "best_protocol_metrics": best_protocol_metrics,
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
                            "primary_eval_protocol": primary_protocol,
                            "deploy_metrics": deploy_metrics,
                            "best_protocol_scores": best_protocol_scores,
                            "best_protocol_metrics": best_protocol_metrics,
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
                            "primary_eval_protocol": primary_protocol,
                            "deploy_metrics": deploy_metrics,
                            "best_f1_threshold": eval_metrics.get("best_f1_threshold", 0.0),
                            "best_protocol_scores": best_protocol_scores,
                            "best_protocol_metrics": best_protocol_metrics,
                        },
                    )
                record = _summarize_history_record(
                    epoch=epoch,
                    train_metrics=train_metrics,
                    eval_results=eval_results,
                    primary_protocol=primary_protocol,
                    best_fitness=best_fitness,
                    best_map_score=best_map_score,
                    best_f1_score=best_f1_score,
                    best_protocol_scores=best_protocol_scores,
                )
                append_history(output_dir, record)
                protocol_scores_text = " ".join(
                    f"{protocol}={float(result['score']):.4f}" for protocol, result in eval_results.items()
                )
                print(
                    f"epoch={epoch} train={train_metrics} primary_eval={primary_protocol} "
                    f"scores=({protocol_scores_text}) deploy={deploy_metrics['deploy_threshold']:.3f} "
                    f"best={best_fitness:.6f}",
                    flush=True,
                )
            barrier(device)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
