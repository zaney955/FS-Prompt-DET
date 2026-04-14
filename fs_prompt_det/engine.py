from __future__ import annotations

import sys
from collections import defaultdict
from contextlib import nullcontext

import torch
from torch.nn.utils import clip_grad_norm_
from tqdm.auto import tqdm

from fs_prompt_det.distributed import is_main_process
from fs_prompt_det.metrics import EpisodeEvaluator
from fs_prompt_det.utils import move_to_device


def _get_amp_dtype(amp_dtype: str) -> torch.dtype:
    if amp_dtype == "bfloat16":
        return torch.bfloat16
    return torch.float16


def _should_use_tqdm() -> bool:
    return is_main_process() and sys.stderr.isatty()


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    criterion,
    optimizer,
    device: torch.device,
    scaler,
    grad_clip_norm: float = 1.0,
    steps_per_epoch: int | None = None,
    amp_enabled: bool = False,
    amp_dtype: str = "float16",
    epoch: int | None = None,
    log_interval: int = 10,
) -> dict[str, float]:
    model.train()
    running = defaultdict(float)
    num_steps = 0
    autocast_context = (
        lambda: torch.autocast(device_type=device.type, dtype=_get_amp_dtype(amp_dtype))
        if amp_enabled and device.type == "cuda"
        else nullcontext()
    )
    total_steps = steps_per_epoch if steps_per_epoch is not None else len(loader)
    use_tqdm = _should_use_tqdm()
    progress = tqdm(
        loader,
        total=total_steps,
        disable=not use_tqdm,
        desc=f"Train {epoch}" if epoch is not None else "Train",
        leave=True,
        dynamic_ncols=True,
    )
    iterable = progress if use_tqdm else loader
    for step, episodes in enumerate(iterable):
        if steps_per_epoch is not None and step >= steps_per_epoch:
            break
        episodes = [move_to_device(episode, device) for episode in episodes]
        optimizer.zero_grad(set_to_none=True)
        with autocast_context():
            predictions = model(episodes)
            loss_dict = criterion(predictions, episodes)
        scaler.scale(loss_dict["loss"]).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        for key, value in loss_dict.items():
            running[key] += float(value.detach().item())
        num_steps += 1
        avg_loss = running["loss"] / max(num_steps, 1)
        if use_tqdm:
            progress.set_postfix(loss=f"{avg_loss:.4f}")
        elif is_main_process() and (
            num_steps == 1 or num_steps % max(log_interval, 1) == 0 or num_steps == total_steps
        ):
            print(
                f"train epoch={epoch} step={num_steps}/{total_steps} loss={avg_loss:.4f}",
                flush=True,
            )
    if use_tqdm:
        progress.close()
    return {key: value / max(num_steps, 1) for key, value in running.items()}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader,
    criterion,
    device: torch.device,
    steps: int | None = None,
    amp_enabled: bool = False,
    amp_dtype: str = "float16",
    score_threshold: float = 0.01,
    threshold_sweep: list[float] | None = None,
    nms_iou_threshold: float = 0.5,
    topk_per_class: int = 300,
    rerank_iou_threshold: float = 0.6,
    rerank_iou_weight: float = 0.15,
    containment_threshold: float = 0.85,
    containment_area_ratio: float = 0.6,
    epoch: int | None = None,
    log_interval: int = 10,
) -> dict[str, float]:
    model.eval()
    evaluator = EpisodeEvaluator(
        score_threshold=score_threshold,
        threshold_sweep=threshold_sweep,
        nms_iou_threshold=nms_iou_threshold,
        topk_per_class=topk_per_class,
        rerank_iou_threshold=rerank_iou_threshold,
        rerank_iou_weight=rerank_iou_weight,
        containment_threshold=containment_threshold,
        containment_area_ratio=containment_area_ratio,
    )
    running = defaultdict(float)
    num_steps = 0
    autocast_context = (
        lambda: torch.autocast(device_type=device.type, dtype=_get_amp_dtype(amp_dtype))
        if amp_enabled and device.type == "cuda"
        else nullcontext()
    )
    total_steps = steps if steps is not None else len(loader)
    use_tqdm = _should_use_tqdm()
    progress = tqdm(
        loader,
        total=total_steps,
        disable=not use_tqdm,
        desc=f"Eval  {epoch}" if epoch is not None else "Eval",
        leave=True,
        dynamic_ncols=True,
    )
    iterable = progress if use_tqdm else loader
    for step, episodes in enumerate(iterable):
        if steps is not None and step >= steps:
            break
        episodes = [move_to_device(episode, device) for episode in episodes]
        with autocast_context():
            predictions = model(episodes)
            evaluator.update(predictions, episodes)
            loss_dict = criterion(predictions, episodes)
        for key, value in loss_dict.items():
            running[key] += float(value.detach().item())
        num_steps += 1
        avg_loss = running["loss"] / max(num_steps, 1)
        if use_tqdm:
            progress.set_postfix(loss=f"{avg_loss:.4f}")
        elif is_main_process() and (
            num_steps == 1 or num_steps % max(log_interval, 1) == 0 or num_steps == total_steps
        ):
            print(
                f"eval epoch={epoch} step={num_steps}/{total_steps} loss={avg_loss:.4f}",
                flush=True,
            )
    if use_tqdm:
        progress.close()
    metrics = evaluator.summarize()
    metrics.update({f"eval_{key}": value / max(num_steps, 1) for key, value in running.items()})
    return metrics
