from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch
from PIL import Image
from tqdm.auto import tqdm

Image.MAX_IMAGE_PIXELS = None


def collect_unique_image_paths(list_files: list[str | Path]) -> list[Path]:
    unique: dict[str, Path] = {}
    for list_file in list_files:
        with Path(list_file).open("r", encoding="utf-8") as handle:
            for line in handle:
                raw = line.strip()
                if not raw:
                    continue
                path = Path(raw)
                unique[str(path.resolve())] = path
    return [unique[key] for key in sorted(unique.keys())]


def letterbox_image(image: Image.Image, image_size: int, fill_color: tuple[int, int, int] = (114, 114, 114)):
    old_w, old_h = image.size
    scale = min(image_size / max(old_w, 1), image_size / max(old_h, 1))
    resized_w = max(1, int(round(old_w * scale)))
    resized_h = max(1, int(round(old_h * scale)))
    pad_left = (image_size - resized_w) // 2
    pad_top = (image_size - resized_h) // 2
    resized = image.resize((resized_w, resized_h), Image.BILINEAR)
    canvas = Image.new("RGB", (image_size, image_size), color=fill_color)
    canvas.paste(resized, (pad_left, pad_top))
    meta = {
        "old_w": old_w,
        "old_h": old_h,
        "resized_w": resized_w,
        "resized_h": resized_h,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "scale": scale,
        "image_size": image_size,
    }
    return canvas, meta


def transform_boxes_for_letterbox(boxes_xyxy_norm: torch.Tensor, meta: dict[str, float | int]) -> torch.Tensor:
    if boxes_xyxy_norm.numel() == 0:
        return boxes_xyxy_norm.reshape(0, 4)
    old_w = float(meta["old_w"])
    old_h = float(meta["old_h"])
    scale = float(meta["scale"])
    pad_left = float(meta["pad_left"])
    pad_top = float(meta["pad_top"])
    image_size = float(meta["image_size"])
    boxes = boxes_xyxy_norm.clone()
    boxes[:, [0, 2]] = boxes[:, [0, 2]] * old_w
    boxes[:, [1, 3]] = boxes[:, [1, 3]] * old_h
    boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + pad_left
    boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + pad_top
    boxes = (boxes / image_size).clamp(0.0, 1.0)
    return boxes


def get_cache_paths(cache_root: str | Path, image_size: int, image_path: str | Path) -> tuple[Path, Path]:
    path = Path(image_path).resolve()
    key = hashlib.sha1(str(path).encode("utf-8")).hexdigest()
    base_dir = Path(cache_root) / f"imgsz_{image_size}" / key[:2]
    image_cache_path = base_dir / f"{key}.jpg"
    meta_cache_path = base_dir / f"{key}.json"
    return image_cache_path, meta_cache_path


def load_cache_meta(cache_root: str | Path, image_size: int, image_path: str | Path) -> dict[str, float | int] | None:
    _, meta_cache_path = get_cache_paths(cache_root, image_size, image_path)
    if not meta_cache_path.exists():
        return None
    with meta_cache_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _cache_single_image(image_path: Path, cache_root: str | Path, image_size: int) -> str:
    image_cache_path, meta_cache_path = get_cache_paths(cache_root, image_size, image_path)
    if image_cache_path.exists() and meta_cache_path.exists():
        return "hit"
    image_cache_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.open(image_path).convert("RGB")
    cached_image, meta = letterbox_image(image, image_size=image_size)
    cached_image.save(image_cache_path, format="JPEG", quality=95)
    with meta_cache_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle)
    return "miss"


def prewarm_resize_cache(
    image_paths: list[Path],
    cache_root: str | Path,
    image_size: int,
    num_workers: int = 4,
    show_progress: bool = False,
) -> dict[str, int]:
    stats = {"total": len(image_paths), "hits": 0, "misses": 0, "errors": 0}
    if not image_paths:
        return stats
    max_workers = max(1, num_workers)
    if max_workers == 1:
        iterator = image_paths
        progress = None
        if show_progress:
            progress = tqdm(image_paths, total=len(image_paths), desc="Resize Cache", dynamic_ncols=True, leave=False)
            iterator = progress
        for image_path in iterator:
            try:
                outcome = _cache_single_image(image_path, cache_root, image_size)
                stats["hits" if outcome == "hit" else "misses"] += 1
            except Exception:
                stats["errors"] += 1
            if progress is not None:
                progress.set_postfix(hits=stats["hits"], misses=stats["misses"], errors=stats["errors"])
        if progress is not None:
            progress.close()
        return stats
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_cache_single_image, image_path, cache_root, image_size) for image_path in image_paths]
        iterator = as_completed(futures)
        progress = None
        if show_progress:
            progress = tqdm(iterator, total=len(futures), desc="Resize Cache", dynamic_ncols=True, leave=False)
            iterator = progress
        for future in iterator:
            try:
                outcome = future.result()
                stats["hits" if outcome == "hit" else "misses"] += 1
            except Exception:
                stats["errors"] += 1
            if progress is not None:
                progress.set_postfix(hits=stats["hits"], misses=stats["misses"], errors=stats["errors"])
        if progress is not None:
            progress.close()
    return stats
