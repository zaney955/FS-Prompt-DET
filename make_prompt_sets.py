from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from fs_prompt_det.config import load_app_config
from fs_prompt_det.inference import (
    build_prompt_set_payload,
    load_image_annotations,
    resolve_image_paths,
    save_prompt_set,
)
from fs_prompt_det.resize_cache import letterbox_image
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate random prompt-set JSON files from images and supported label files."
    )
    parser.add_argument("--input", type=str, required=True, help="Image txt file or image directory.")
    parser.add_argument(
        "--labels-dir",
        type=str,
        required=True,
        help="Label directory. Supports YOLO txt and VOC xml files matched by image stem.",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save prompt set JSON files.")
    parser.add_argument("--num-sets", type=int, required=True, help="Number of prompt set files to generate.")
    parser.add_argument("--config", type=str, default="configs/Shanghai4C.toml", help="Config file for class names and image size.")
    parser.add_argument("--min-classes", type=int, default=1)
    parser.add_argument("--max-classes", type=int, default=4)
    parser.add_argument("--prompt-instances-per-class", type=int, default=2)
    parser.add_argument("--min-class-instances", type=int, default=2)
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_app_config(args.config)
    rng = random.Random(args.seed)
    image_paths = resolve_image_paths(args.input)
    labels_dir = Path(args.labels_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    class_to_records: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for image_path in image_paths:
        boxes, labels, _ = load_image_annotations(labels_dir, image_path, config.dataset.class_names)
        if labels.numel() == 0:
            continue
        records.append({"image_path": image_path, "boxes": boxes, "labels": labels})
        record_idx = len(records) - 1
        for ann_idx, class_id in enumerate(labels.tolist()):
            class_to_records[class_id].append((record_idx, ann_idx))

    eligible_classes = sorted(
        class_id for class_id, ann_refs in class_to_records.items() if len(ann_refs) >= args.min_class_instances
    )
    if not eligible_classes:
        raise RuntimeError("No eligible classes found for prompt set generation.")

    max_classes = min(args.max_classes, len(eligible_classes))
    min_classes = min(args.min_classes, max_classes)
    for set_idx in range(args.num_sets):
        num_classes = rng.randint(min_classes, max_classes)
        selected_class_ids = sorted(rng.sample(eligible_classes, k=num_classes))
        selected_record_indices: set[int] = set()
        for class_id in selected_class_ids:
            ann_refs = class_to_records[class_id]
            sample_count = min(args.prompt_instances_per_class, len(ann_refs))
            for record_idx, _ in rng.sample(ann_refs, k=sample_count):
                selected_record_indices.add(record_idx)
        selected_record_list = sorted(selected_record_indices)
        if len(selected_record_list) > args.max_images:
            covered_classes: set[int] = set()
            kept_records: list[int] = []
            shuffled_records = selected_record_list[:]
            rng.shuffle(shuffled_records)
            for record_idx in shuffled_records:
                record_labels = set(records[record_idx]["labels"].tolist())
                if len(kept_records) < args.max_images and not set(selected_class_ids).issubset(covered_classes):
                    if record_labels & (set(selected_class_ids) - covered_classes):
                        kept_records.append(record_idx)
                        covered_classes.update(record_labels)
            for record_idx in shuffled_records:
                if len(kept_records) >= args.max_images:
                    break
                if record_idx not in kept_records:
                    kept_records.append(record_idx)
            selected_record_list = sorted(kept_records)

        prompt_entries: list[dict] = []
        for record_idx in selected_record_list:
            record = records[record_idx]
            image_path = record["image_path"]
            boxes = record["boxes"]
            labels = record["labels"]
            keep_indices = [idx for idx, class_id in enumerate(labels.tolist()) if class_id in selected_class_ids]
            if not keep_indices:
                continue
            image = Image.open(image_path).convert("RGB")
            _, meta = letterbox_image(image, image_size=config.episode.image_size)
            annotations = []
            for ann_idx in keep_indices:
                class_id = int(labels[ann_idx].item())
                annotations.append(
                    {
                        "class_id": class_id,
                        "class_name": config.dataset.class_names[class_id]
                        if 0 <= class_id < len(config.dataset.class_names)
                        else str(class_id),
                        "bbox_xyxy_norm": [float(value) for value in boxes[ann_idx].tolist()],
                    }
                )
            prompt_entries.append(
                {
                    "image_path": str(Path(image_path).resolve()),
                    "image_width": int(meta["old_w"]),
                    "image_height": int(meta["old_h"]),
                    "letterbox_meta": meta,
                    "annotations": annotations,
                }
            )

        prompt_set = build_prompt_set_payload(
            prompt_name=f"prompt_set_{set_idx:04d}",
            selected_class_ids=selected_class_ids,
            prompt_entries=prompt_entries,
            class_names=config.dataset.class_names,
        )
        save_prompt_set(prompt_set, output_dir / f"prompt_set_{set_idx:04d}.json")

    print(
        f"generated {args.num_sets} prompt sets into {output_dir} from {len(records)} labeled images; "
        f"eligible_classes={len(eligible_classes)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
