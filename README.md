# FS-Prompt-DET

Research prototype for pure-visual prompt-conditioned object detection with episodic training.

## What is implemented

- Episodic data interface matching the planned fields.
- YOLO image-list dataset loader and a synthetic smoke-test dataset.
- Letterbox resize cache with one-time prewarm before dataset construction.
- Pretrained ResNet multi-scale backbone.
- `torchvision` RPN for class-agnostic proposal generation.
- Prompt-conditioned ROI head with cross-attention over prompt memory.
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

## Notes

- The current baseline is a two-stage prompt-conditioned detector, not the earlier dense one-stage prototype.
- Region proposals are class-agnostic; prompt classes are injected only at the ROI classification stage.
- In multi-GPU mode, `batch_size` is per process / per GPU.
- When `dataset.resize_cache_enabled = true`, the main process prewarms letterboxed image cache under `resize_cache_dir/imgsz_<image_size>/...` before dataset construction.
