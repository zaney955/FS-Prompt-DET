# FS-Prompt-DET

Research prototype for pure-visual prompt-conditioned object detection with episodic training.

## What is implemented

- Episodic data interface matching the planned fields.
- Synthetic and COCO-style episodic datasets.
- ViT-style patch backbone with a lightweight multi-scale neck.
- Prompt encoder with global prototype fusion and local token memory.
- Class-agnostic DETR-style proposal head.
- Prompt-conditioned matching head with independent per-class sigmoid scoring.
- Training losses and evaluation metrics for absent-class false positives and prompt interference.

## Quick start

Run the smoke test in the `yolov11` environment:

```bash
conda run -n yolov11 python -m pytest tests/test_smoke.py
```

Train with a single config file:

```bash
conda run -n yolov11 python train.py --config configs/shanghai4c.toml
```

The repo also supports a synthetic dataset by switching `dataset.type = "synthetic"` in the TOML file.

## Notes

- The detector is intentionally class-agnostic; prompt classes are injected only through the prompt encoder and matching head.
- The first version focuses on a runnable research baseline, not a reproduction of Meta-DETR or DE-ViT.
