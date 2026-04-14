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
    build_prompt_tensors_from_sources,
    postprocess_episode_prediction,
    render_detection_visualization,
    resolve_image_paths,
)
from fs_prompt_det.model import PromptConditionedDetector
from fs_prompt_det.utils import move_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch prompt detection for images using prompt images and labels.")
    parser.add_argument("--input", type=str, required=True, help="Image txt file or image directory.")
    parser.add_argument(
        "--prompt-input",
        type=str,
        required=True,
        help="Prompt image directory, single image path, or txt file with one image path per line.",
    )
    parser.add_argument(
        "--prompt-labels-dir",
        type=str,
        required=True,
        help="Prompt label directory. Supports YOLO txt and VOC xml labels matched by image stem.",
    )
    parser.add_argument("--config", type=str, required=True, help="Training config TOML used to build the model.")
    parser.add_argument("--weights", type=str, required=True, help="Checkpoint path, e.g. best.pt.")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file.")
    parser.add_argument("--device", type=str, default="", help="Override device, e.g. cuda:0 or cpu.")
    parser.add_argument("--batch-size", type=int, default=1, help="Query batch size.")
    parser.add_argument("--vis-dir", type=str, default="", help="Optional directory to save visualization images.")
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
    prompt_state = build_prompt_tensors_from_sources(args.prompt_input, args.prompt_labels_dir, config)

    model = PromptConditionedDetector(config.model).to(device)
    load_checkpoint(args.weights, model, map_location=device)
    model.eval()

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
                    score_threshold=config.postprocess.score_threshold,
                    nms_iou_threshold=config.postprocess.nms_iou_threshold,
                    topk_per_class=config.postprocess.topk_per_class,
                    rerank_iou_threshold=config.postprocess.rerank_iou_threshold,
                    rerank_iou_weight=config.postprocess.rerank_iou_weight,
                    containment_threshold=config.postprocess.containment_threshold,
                    containment_area_ratio=config.postprocess.containment_area_ratio,
                )
                record = {
                    "image_path": str(Path(image_path).resolve()),
                    "prompt_input": str(Path(args.prompt_input).resolve()),
                    "prompt_labels_dir": str(Path(args.prompt_labels_dir).resolve()),
                    "prompt_image_paths": prompt_state.get("prompt_image_paths", []),
                    "prompt_label_paths": prompt_state.get("prompt_label_paths", []),
                    "prompt_class_ids": prompt_state.get("episode_class_output_ids", []),
                    "prompt_class_names": prompt_state.get("episode_class_names", []),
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
                        title=f"{Path(args.prompt_input).stem} | cls={len(prompt_state['episode_dataset_class_ids'])} | det={len(detections)}",
                        line_width=3,
                    )

    print(
        f"saved detections for {len(image_paths)} images to {output_path} "
        f"using {len(prompt_state['prompt_image_paths'])} prompt images from {args.prompt_input}",
        flush=True,
    )


if __name__ == "__main__":
    main()
