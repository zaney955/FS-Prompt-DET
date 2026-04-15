# FS-Prompt-DET

Research prototype for pure-visual prompt-conditioned object detection with episodic training.

## What is implemented

- Episodic data interface matching the planned fields.
- YOLO image-list dataset loader and a synthetic smoke-test dataset.
- Letterbox resize cache with one-time prewarm before dataset construction.
- Pretrained ResNet multi-scale backbone.
- `torchvision` RPN for class-agnostic proposal generation.
- Prompt-conditioned ROI head with cross-attention over prompt memory.
- Precision-oriented reranking, fragment suppression, threshold sweep, and multiple best checkpoints.
- Multi-GPU DDP, AMP, checkpointing, and episodic evaluation.

## Quick start

Run the smoke test in the `yolov11` environment:

```bash
conda run -n yolov11 python -m pytest tests/test_smoke.py
```

Train with a single config file:

```bash
conda run -n yolov11 python train.py --config configs/Shanghai4C.toml
```

Multi-GPU training with `torchrun`:

```bash
conda run -n yolov11 torchrun --nproc_per_node=4 train.py --config configs/Shanghai4C.toml
```

Run batch prompt detection with prompt images and labels:

```bash
conda run -n yolov11 python prompt_detect.py \
  --input /path/to/val.txt \
  --prompt-input /path/to/prompt_images.txt \
  --prompt-labels-dir /path/to/prompt_labels \
  --config configs/Shanghai4C.toml \
  --weights ./outputs/Shanghai4C/exp14/best.pt \
  --output ./outputs/prompt_detect/results.jsonl \
  --vis-dir ./outputs/prompt_detect/vis \
  --batch-size 1 \
  --amp
```

## Notes

- The current baseline is a two-stage prompt-conditioned detector, not the earlier dense one-stage prototype.
- Region proposals are class-agnostic; prompt classes are injected only at the ROI classification stage.
- Prompt detection no longer depends on JSON prompt-set files; prompts are built directly from prompt images and their labels.
- For prompt detection, VOC XML prompt labels use `<name>` as the class name; YOLO txt prompt labels use the numeric class id as the class name.
- Training saves `last.pt`, `best.pt`, `best_map.pt`, `best_f1.pt`, and protocol-specific checkpoints such as `best_base.pt`, `best_novel.pt`, and `best_mixed.pt`.
- `configs/Shanghai4C.toml` now includes a `split` section so train/eval can distinguish base and novel prompt classes.
- In multi-GPU mode, `batch_size` is per process / per GPU.
- When `dataset.resize_cache_enabled = true`, the main process prewarms letterboxed image cache under `resize_cache_dir/imgsz_<image_size>/...` before dataset construction.
