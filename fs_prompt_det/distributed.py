from __future__ import annotations

import os

import torch
import torch.distributed as dist


def distributed_enabled() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def get_rank() -> int:
    if not dist.is_available() or not dist.is_initialized():
        return 0
    return dist.get_rank()


def get_world_size() -> int:
    if not dist.is_available() or not dist.is_initialized():
        return 1
    return dist.get_world_size()


def is_main_process() -> bool:
    return get_rank() == 0


def setup_distributed(requested_device: str) -> tuple[torch.device, int]:
    if not distributed_enabled():
        if requested_device == "cuda" and torch.cuda.is_available():
            return torch.device("cuda"), 0
        return torch.device("cpu"), 0

    local_rank = int(os.environ["LOCAL_RANK"])
    backend = "nccl" if requested_device == "cuda" and torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    if backend == "nccl":
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}"), local_rank
    return torch.device("cpu"), local_rank


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def reduce_metrics_dict(metrics: dict[str, float], device: torch.device) -> dict[str, float]:
    if not dist.is_available() or not dist.is_initialized():
        return metrics
    keys = sorted(metrics.keys())
    values = torch.tensor([metrics[key] for key in keys], dtype=torch.float32, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values = values / get_world_size()
    return {key: float(values[idx].item()) for idx, key in enumerate(keys)}

