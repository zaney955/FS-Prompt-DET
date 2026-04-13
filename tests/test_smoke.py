import torch
from torch.utils.data import DataLoader

from fs_prompt_det.config import EpisodeSamplingConfig, ModelConfig
from fs_prompt_det.data import SyntheticEpisodeDataset, collate_episodes
from fs_prompt_det.losses import PromptDetectionLoss
from fs_prompt_det.metrics import EpisodeEvaluator
from fs_prompt_det.model import PromptConditionedDetector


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
        backbone_pretrained=False,
        hidden_dim=64,
        backbone_trainable_stages=4,
        num_feature_levels=3,
        roi_size=5,
        max_prompt_tokens=32,
        matcher_num_heads=4,
        rpn_pre_nms_top_n_train=128,
        rpn_pre_nms_top_n_test=128,
        rpn_post_nms_top_n_train=64,
        rpn_post_nms_top_n_test=64,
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
    assert "ap50" in metrics
