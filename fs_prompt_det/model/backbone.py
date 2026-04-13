from __future__ import annotations

import warnings
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, ResNet34_Weights, ResNet50_Weights, resnet18, resnet34, resnet50

from fs_prompt_det.config import ModelConfig


class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        attn_tokens, _ = self.attn(self.norm1(tokens), self.norm1(tokens), self.norm1(tokens), need_weights=False)
        tokens = tokens + attn_tokens
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens


class PatchTransformerBackbone(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.hidden_dim = config.hidden_dim
        self.patch_embed = nn.Conv2d(3, config.hidden_dim, kernel_size=config.patch_size, stride=config.patch_size)
        grid_size = config.image_size // config.patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, grid_size * grid_size, config.hidden_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(config.hidden_dim, config.backbone_heads, config.dropout) for _ in range(config.backbone_depth)]
        )
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.level_projs = nn.ModuleList(
            [nn.Conv2d(config.hidden_dim, config.hidden_dim, kernel_size=1) for _ in range(config.num_feature_levels)]
        )
        self.level_norms = nn.ModuleList([nn.GroupNorm(32, config.hidden_dim) for _ in range(config.num_feature_levels)])

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        feat = self.patch_embed(images)
        batch_size, _, height, width = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed[:, : tokens.size(1)]
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        base_map = tokens.transpose(1, 2).reshape(batch_size, self.hidden_dim, height, width)
        multiscale_features: list[torch.Tensor] = []
        current = base_map
        for idx, (proj, norm) in enumerate(zip(self.level_projs, self.level_norms)):
            if idx > 0:
                current = F.avg_pool2d(current, kernel_size=2, stride=2)
            multiscale_features.append(norm(proj(current)))
        return {"base": base_map, "multiscale": multiscale_features}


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
        in_channels = {
            "layer2": self.layer2[-1].conv2.out_channels if config.backbone_name in {"resnet18", "resnet34"} else self.layer2[-1].conv3.out_channels,
            "layer3": self.layer3[-1].conv2.out_channels if config.backbone_name in {"resnet18", "resnet34"} else self.layer3[-1].conv3.out_channels,
            "layer4": self.layer4[-1].conv2.out_channels if config.backbone_name in {"resnet18", "resnet34"} else self.layer4[-1].conv3.out_channels,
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
        self.base_layer_name = self.out_layers[0]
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
        base_map = features[self.base_layer_name]
        multiscale_features = [features[name] for name in self.out_layers]
        return {"base": base_map, "multiscale": multiscale_features}


def build_backbone(config: ModelConfig) -> nn.Module:
    if config.backbone_name == "patch_transformer":
        return PatchTransformerBackbone(config)
    if config.backbone_name in {"resnet18", "resnet34", "resnet50"}:
        return ResNetBackbone(config)
    raise ValueError(f"Unsupported backbone_name: {config.backbone_name}")
