from __future__ import annotations

from collections import defaultdict

import torch
from torch.nn.utils import clip_grad_norm_

from fs_prompt_det.metrics import EpisodeEvaluator
from fs_prompt_det.utils import move_to_device


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    criterion,
    optimizer,
    device: torch.device,
    grad_clip_norm: float = 1.0,
    steps_per_epoch: int | None = None,
) -> dict[str, float]:
    model.train()
    running = defaultdict(float)
    num_steps = 0
    for step, episodes in enumerate(loader):
        if steps_per_epoch is not None and step >= steps_per_epoch:
            break
        episodes = [move_to_device(episode, device) for episode in episodes]
        optimizer.zero_grad(set_to_none=True)
        predictions = model(episodes)
        loss_dict = criterion(predictions, episodes)
        loss_dict["loss"].backward()
        clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        for key, value in loss_dict.items():
            running[key] += float(value.detach().item())
        num_steps += 1
    return {key: value / max(num_steps, 1) for key, value in running.items()}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader,
    criterion,
    device: torch.device,
    steps: int | None = None,
) -> dict[str, float]:
    model.eval()
    evaluator = EpisodeEvaluator()
    running = defaultdict(float)
    num_steps = 0
    for step, episodes in enumerate(loader):
        if steps is not None and step >= steps:
            break
        episodes = [move_to_device(episode, device) for episode in episodes]
        predictions = model(episodes)
        evaluator.update(predictions, episodes)
        loss_dict = criterion(predictions, episodes)
        for key, value in loss_dict.items():
            running[key] += float(value.detach().item())
        num_steps += 1
    metrics = evaluator.summarize()
    metrics.update({f"eval_{key}": value / max(num_steps, 1) for key, value in running.items()})
    return metrics

