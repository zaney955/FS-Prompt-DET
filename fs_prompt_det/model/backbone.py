from __future__ import annotations

import warnings
from collections import OrderedDict

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, ResNet34_Weights, ResNet50_Weights, resnet18, resnet34, resnet50

from fs_prompt_det.config import ModelConfig


def _load_resnet(backbone_name: str, pretrained: bool):
    weights = None
    model_fn = None
    if backbone_name == "resnet18":
        model_fn = resnet18
        weights = ResNet18_Weights.DEFAULT if pretrained else None
    elif backbone_name == "resnet34":
        model_fn = resnet34
        weights = ResNet34_Weights.DEFAULT if pretrained else None
    elif backbone_name == "resnet50":
        model_fn = resnet50
        weights = ResNet50_Weights.DEFAULT if pretrained else None
    else:
        raise ValueError(f"Unsupported backbone_name: {backbone_name}")
    try:
        return model_fn(weights=weights)
    except Exception as exc:
        if pretrained:
            warnings.warn(
                f"Failed to load pretrained weights for {backbone_name}: {exc}. Falling back to random initialization."
            )
        return model_fn(weights=None)


class ResNetBackbone(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.hidden_dim = config.hidden_dim
        backbone = _load_resnet(config.backbone_name, config.backbone_pretrained)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.out_layers = ["layer2", "layer3", "layer4"][: config.num_feature_levels]
        is_small = config.backbone_name in {"resnet18", "resnet34"}
        in_channels = {
            "layer2": self.layer2[-1].conv2.out_channels if is_small else self.layer2[-1].conv3.out_channels,
            "layer3": self.layer3[-1].conv2.out_channels if is_small else self.layer3[-1].conv3.out_channels,
            "layer4": self.layer4[-1].conv2.out_channels if is_small else self.layer4[-1].conv3.out_channels,
        }
        self.projections = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Conv2d(in_channels[name], config.hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, config.hidden_dim),
                )
                for name in self.out_layers
            }
        )
        self._freeze_stages(config.backbone_trainable_stages)

    def _freeze_stages(self, trainable_stages: int) -> None:
        stages = [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]
        keep = max(0, min(trainable_stages, len(stages) - 1))
        freeze_until = len(stages) - keep - 1
        for idx, stage in enumerate(stages):
            requires_grad = idx > freeze_until
            for param in stage.parameters():
                param.requires_grad = requires_grad

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        x = self.stem(images)
        features: OrderedDict[str, torch.Tensor] = OrderedDict()
        x = self.layer1(x)
        x = self.layer2(x)
        features["layer2"] = self.projections["layer2"](x)
        if "layer3" in self.out_layers:
            x = self.layer3(x)
            features["layer3"] = self.projections["layer3"](x)
        if "layer4" in self.out_layers:
            x = self.layer4(x)
            features["layer4"] = self.projections["layer4"](x)
        base_map = features[self.out_layers[0]]
        multiscale_features = [features[name] for name in self.out_layers]
        return {"base": base_map, "multiscale": multiscale_features}


def build_backbone(config: ModelConfig) -> nn.Module:
    if config.backbone_name not in {"resnet18", "resnet34", "resnet50"}:
        raise ValueError(f"Unsupported backbone_name: {config.backbone_name}")
    return ResNetBackbone(config)
