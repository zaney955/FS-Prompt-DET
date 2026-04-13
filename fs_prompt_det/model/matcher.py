from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fs_prompt_det.config import ModelConfig
from fs_prompt_det.structures import PromptMemory


class PromptConditionedMatcher(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.proposal_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.global_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.local_key_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.local_value_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.global_value_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.local_fusion = nn.Sequential(
            nn.Linear(config.hidden_dim * 4, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 1),
        )
        self.no_match_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.global_weight = nn.Parameter(torch.tensor(1.0))
        self.local_weight = nn.Parameter(torch.tensor(1.0))
        self.score_objectness_weight = nn.Parameter(torch.tensor(1.0))
        self.score_class_weight = nn.Parameter(torch.tensor(1.0))
        self.score_no_match_weight = nn.Parameter(torch.tensor(1.0))
        self.score_bias = nn.Parameter(torch.tensor(-1.0))
        self.attn_scale = 1.0 / math.sqrt(config.hidden_dim)

    def forward(
        self,
        proposal_embeddings: torch.Tensor,
        objectness_logits: torch.Tensor,
        prompt_memory: PromptMemory,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        proposal_features = self.proposal_proj(proposal_embeddings)
        proposal_norm = F.normalize(proposal_features, dim=-1)
        class_globals = F.normalize(self.global_proj(prompt_memory.global_vectors), dim=-1)
        global_logits = proposal_norm @ class_globals.t()
        scale = self.logit_scale.exp().clamp(max=100.0)
        global_logits = global_logits * scale

        token_keys = F.normalize(self.local_key_proj(prompt_memory.local_tokens), dim=-1)
        token_values = self.local_value_proj(prompt_memory.local_tokens)
        class_value_globals = self.global_value_proj(prompt_memory.global_vectors)

        local_logits_per_class: list[torch.Tensor] = []
        for class_idx in range(prompt_memory.local_tokens.size(0)):
            class_token_mask = prompt_memory.local_token_mask[class_idx]
            class_keys = token_keys[class_idx, class_token_mask]
            class_values = token_values[class_idx, class_token_mask]
            if class_keys.numel() == 0:
                local_logits_per_class.append(proposal_features.new_full((proposal_features.size(0),), -1e4))
                continue
            attn_logits = (proposal_norm @ class_keys.t()) * self.attn_scale
            attn_weights = attn_logits.softmax(dim=-1)
            attended_tokens = attn_weights @ class_values
            class_global = class_value_globals[class_idx].unsqueeze(0).expand_as(attended_tokens)
            fusion_input = torch.cat(
                (
                    proposal_features,
                    attended_tokens,
                    class_global,
                    proposal_features * attended_tokens,
                ),
                dim=-1,
            )
            local_logits_per_class.append(self.local_fusion(fusion_input).squeeze(-1))
        local_logits = torch.stack(local_logits_per_class, dim=-1)

        class_logits = self.global_weight * global_logits + self.local_weight * local_logits
        no_match_logit = self.no_match_head(proposal_embeddings).squeeze(-1)
        score_logits = (
            self.score_objectness_weight * objectness_logits.unsqueeze(-1)
            + self.score_class_weight * class_logits
            - self.score_no_match_weight * no_match_logit.unsqueeze(-1)
            + self.score_bias
        )
        scores = score_logits.sigmoid()
        return class_logits, score_logits, no_match_logit, global_logits, local_logits, scores
