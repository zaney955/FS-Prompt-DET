from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch

from fs_prompt_det.checkpointing import load_checkpoint
from fs_prompt_det.config import load_app_config
from fs_prompt_det.inference import (
    build_inference_episode,
    load_prompt_set,
    postprocess_episode_prediction,
    prepare_prompt_tensors,
    render_detection_visualization,
    resolve_image_paths,
)
from fs_prompt_det.model import PromptConditionedDetector
from fs_prompt_det.utils import move_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch prompt detection for images using a prompt set JSON file.")
    parser.add_argument("--input", type=str, required=True, help="Image txt file or image directory.")
    parser.add_argument("--prompt-set", type=str, required=True, help="Prompt set JSON file.")
    parser.add_argument("--config", type=str, required=True, help="Training config TOML used to build the model.")
    parser.add_argument("--weights", type=str, required=True, help="Checkpoint path, e.g. best.pt.")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file.")
    parser.add_argument("--device", type=str, default="", help="Override device, e.g. cuda:0 or cpu.")
    parser.add_argument("--batch-size", type=int, default=1, help="Query batch size.")
    parser.add_argument("--score-threshold", type=float, default=-1.0, help="Override score threshold.")
    parser.add_argument("--nms-iou-threshold", type=float, default=-1.0, help="Override NMS IoU threshold.")
    parser.add_argument("--topk-per-class", type=int, default=-1, help="Override post-NMS top-k per class.")
    parser.add_argument("--rerank-iou-threshold", type=float, default=-1.0, help="Override rerank IoU threshold.")
    parser.add_argument("--rerank-iou-weight", type=float, default=-1.0, help="Override rerank penalty weight.")
    parser.add_argument("--containment-threshold", type=float, default=-1.0, help="Override containment suppression threshold.")
    parser.add_argument("--containment-area-ratio", type=float, default=-1.0, help="Override containment area ratio.")
    parser.add_argument("--vis-dir", type=str, default="", help="Optional directory to save visualization images.")
    parser.add_argument("--vis-line-width", type=int, default=3, help="Bounding box line width for visualization.")
    parser.add_argument("--amp", action="store_true", help="Enable autocast during inference on CUDA.")
    return parser.parse_args()


def _get_device(device_arg: str, config_device: str) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    if config_device.startswith("cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _iter_batches(items: list, batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def main() -> None:
    args = parse_args()
    config = load_app_config(args.config)
    device = _get_device(args.device, config.train.device)
    image_paths = resolve_image_paths(args.input)
    prompt_set = load_prompt_set(args.prompt_set)
    prompt_state = prepare_prompt_tensors(prompt_set, config)

    model = PromptConditionedDetector(config.model).to(device)
    load_checkpoint(args.weights, model, map_location=device)
    model.eval()

    score_threshold = args.score_threshold if args.score_threshold >= 0.0 else config.train.eval_score_threshold
    nms_iou_threshold = (
        args.nms_iou_threshold if args.nms_iou_threshold >= 0.0 else config.train.eval_nms_iou_threshold
    )
    topk_per_class = args.topk_per_class if args.topk_per_class >= 0 else config.train.eval_topk_per_class
    rerank_iou_threshold = (
        args.rerank_iou_threshold if args.rerank_iou_threshold >= 0.0 else config.train.eval_rerank_iou_threshold
    )
    rerank_iou_weight = (
        args.rerank_iou_weight if args.rerank_iou_weight >= 0.0 else config.train.eval_rerank_iou_weight
    )
    containment_threshold = (
        args.containment_threshold if args.containment_threshold >= 0.0 else config.train.eval_containment_threshold
    )
    containment_area_ratio = (
        args.containment_area_ratio
        if args.containment_area_ratio >= 0.0
        else config.train.eval_containment_area_ratio
    )
    vis_dir = Path(args.vis_dir) if args.vis_dir else None
    if vis_dir is not None:
        vis_dir.mkdir(parents=True, exist_ok=True)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    autocast_context = (
        lambda: torch.autocast(device_type="cuda", dtype=torch.float16)
        if args.amp and device.type == "cuda"
        else nullcontext()
    )

    with output_path.open("w", encoding="utf-8") as handle, torch.no_grad():
        for batch_paths in _iter_batches(image_paths, max(args.batch_size, 1)):
            batch_episodes = []
            batch_metas = []
            for image_path in batch_paths:
                episode, query_meta = build_inference_episode(image_path, prompt_state, config)
                batch_episodes.append(move_to_device(episode, device))
                batch_metas.append(query_meta)
            with autocast_context():
                predictions = model(batch_episodes)
            for image_path, episode, prediction, query_meta in zip(batch_paths, batch_episodes, predictions, batch_metas):
                detections = postprocess_episode_prediction(
                    prediction=prediction,
                    episode=episode,
                    query_meta=query_meta,
                    class_names=config.dataset.class_names,
                    score_threshold=score_threshold,
                    nms_iou_threshold=nms_iou_threshold,
                    topk_per_class=topk_per_class,
                    rerank_iou_threshold=rerank_iou_threshold,
                    rerank_iou_weight=rerank_iou_weight,
                    containment_threshold=containment_threshold,
                    containment_area_ratio=containment_area_ratio,
                )
                record = {
                    "image_path": str(Path(image_path).resolve()),
                    "prompt_set": str(Path(args.prompt_set).resolve()),
                    "num_detections": len(detections),
                    "detections": detections,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                if vis_dir is not None:
                    suffix = Path(image_path).suffix or ".jpg"
                    vis_path = vis_dir / f"{Path(image_path).stem}{suffix}"
                    render_detection_visualization(
                        image_path=image_path,
                        detections=detections,
                        output_path=vis_path,
                        title=f"{Path(args.prompt_set).stem} | det={len(detections)}",
                        line_width=max(args.vis_line_width, 1),
                    )

    print(
        f"saved detections for {len(image_paths)} images to {output_path} using prompt set {args.prompt_set}",
        flush=True,
    )


if __name__ == "__main__":
    main()
