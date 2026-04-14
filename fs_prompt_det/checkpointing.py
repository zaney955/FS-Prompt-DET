from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch


def resolve_resume_path(output_dir: str | Path, resume: str, auto_resume: bool) -> Path | None:
    if resume:
        path = Path(resume)
        return path if path.exists() else None
    if auto_resume:
        path = Path(output_dir) / "last.pt"
        return path if path.exists() else None
    return None


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,
    epoch: int,
    best_score: float,
    best_metrics: dict[str, float],
    config_dict: dict[str, Any],
    extra_state: dict[str, Any] | None = None,
) -> None:
    checkpoint = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "best_score": best_score,
        "best_metrics": best_metrics,
        "config": config_dict,
    }
    if extra_state:
        checkpoint.update(extra_state)
    torch.save(checkpoint, Path(path))


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler=None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    return checkpoint


def append_history(output_dir: str | Path, record: dict[str, Any]) -> None:
    history_path = Path(output_dir) / "history.jsonl"
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def snapshot_config(config_path: str | Path, output_dir: str | Path) -> None:
    destination = Path(output_dir) / "config.toml"
    shutil.copyfile(config_path, destination)
