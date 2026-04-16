import torch
from torch.utils.data import DataLoader

from fs_prompt_det.config import EpisodeSamplingConfig, ModelConfig
from fs_prompt_det.data import SyntheticEpisodeDataset, collate_episodes
from fs_prompt_det.losses import PromptDetectionLoss
from fs_prompt_det.metrics import EpisodeEvaluator, postprocess_class_predictions
from fs_prompt_det.model import PromptConditionedDetector
from train import parse_args_from


def test_smoke_forward_and_loss():
    episode_config = EpisodeSamplingConfig(
        image_size=128,
        min_prompt_classes=1,
        max_prompt_classes=2,
        prompt_instances_per_class=2,
        min_class_instances=2,
    )
    dataset = SyntheticEpisodeDataset(config=episode_config, num_images=64, num_classes=4, length=4)
    loader = DataLoader(dataset, batch_size=2, collate_fn=collate_episodes, shuffle=False)
    episodes = next(iter(loader))

    model_config = ModelConfig(
        image_size=128,
        backbone_name="resnet18",
        hidden_dim=64,
        backbone_trainable_stages=4,
        roi_size=5,
        max_prompt_tokens=32,
        matcher_num_heads=4,
    )
    model = PromptConditionedDetector(model_config)
    criterion = PromptDetectionLoss()

    predictions = model(episodes)
    loss_dict = criterion(predictions, episodes)
    evaluator = EpisodeEvaluator()
    evaluator.update(predictions, episodes)
    metrics = evaluator.summarize()

    assert len(predictions) == 2
    assert torch.isfinite(loss_dict["loss"])
    assert predictions[0].scores.ndim == 2
    assert predictions[0].match_logits.shape == predictions[0].scores.shape
    assert predictions[0].quality_logits.shape == predictions[0].scores.shape
    assert predictions[0].objectness_logits.ndim == 1
    assert predictions[0].counterfactual_match_logits is not None
    assert predictions[0].counterfactual_quality_logits is not None
    assert "ap50" in metrics
    assert "proposal_recall@10" in metrics
    assert "score_survival_rate" in metrics
    assert "roi_match_auc" in metrics
    assert "roi_quality_auc" in metrics
    assert "prompt_swap_sensitivity" in metrics


def test_mixed_protocol_samples_base_and_novel_classes():
    episode_config = EpisodeSamplingConfig(
        image_size=96,
        min_prompt_classes=2,
        max_prompt_classes=3,
        prompt_instances_per_class=1,
        min_class_instances=2,
    )
    dataset = SyntheticEpisodeDataset(
        config=episode_config,
        num_images=96,
        num_classes=6,
        length=8,
        allowed_class_ids=[0, 1, 2, 3],
        protocol="mixed",
        base_class_ids=[0, 1],
        novel_class_ids=[2, 3],
    )

    for sample_idx in range(4):
        sample = dataset[sample_idx]
        episode_class_ids = set(sample.episode_dataset_class_ids.tolist())
        assert episode_class_ids & {0, 1}
        assert episode_class_ids & {2, 3}
        assert sample.metadata["protocol"] == "mixed"


def test_postprocess_supports_half_precision_scores():
    pred_boxes = torch.tensor(
        [
            [0.10, 0.10, 0.40, 0.40],
            [0.12, 0.12, 0.42, 0.42],
            [0.60, 0.60, 0.90, 0.90],
        ],
        dtype=torch.float32,
    )
    pred_scores = torch.tensor([0.9, 0.8, 0.3], dtype=torch.float16)

    boxes, scores = postprocess_class_predictions(
        pred_boxes,
        pred_scores,
        nms_iou_threshold=0.5,
        topk_per_class=10,
        rerank_iou_threshold=0.3,
        rerank_iou_weight=0.15,
    )

    assert boxes.ndim == 2
    assert scores.ndim == 1
    assert scores.dtype == pred_scores.dtype


def test_train_cli_resume_flag_supports_auto_and_explicit_path():
    auto_args = parse_args_from(["--config", "configs/Shanghai4C.toml", "--resume"])
    explicit_args = parse_args_from(
        ["--config", "configs/Shanghai4C.toml", "--resume", "outputs/Shanghai4C/exp20/last.pt"]
    )

    assert auto_args.resume == "__AUTO_RESUME__"
    assert explicit_args.resume == "outputs/Shanghai4C/exp20/last.pt"
