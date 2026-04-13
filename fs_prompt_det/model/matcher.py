from __future__ import annotations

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
        self.local_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.no_match_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.global_weight = nn.Parameter(torch.tensor(1.0))
        self.local_weight = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        proposal_embeddings: torch.Tensor,
        objectness_logits: torch.Tensor,
        prompt_memory: PromptMemory,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        proposal_features = F.normalize(self.proposal_proj(proposal_embeddings), dim=-1)
        class_globals = F.normalize(self.global_proj(prompt_memory.global_vectors), dim=-1)
        global_logits = proposal_features @ class_globals.t()
        scale = self.logit_scale.exp().clamp(max=100.0)
        global_logits = global_logits * scale

        local_tokens = F.normalize(self.local_proj(prompt_memory.local_tokens), dim=-1)
        local_logits = torch.einsum("qd,ctd->qct", proposal_features, local_tokens)
        invalid_mask = ~prompt_memory.local_token_mask.unsqueeze(0)
        local_logits = local_logits.masked_fill(invalid_mask, -1e4).amax(dim=-1)

        class_logits = self.global_weight * global_logits + self.local_weight * local_logits
        no_match_logit = self.no_match_head(proposal_embeddings).squeeze(-1)
        no_match_prob = no_match_logit.sigmoid().unsqueeze(-1)
        scores = objectness_logits.sigmoid().unsqueeze(-1) * class_logits.sigmoid() * (1.0 - no_match_prob)
        return class_logits, no_match_logit, global_logits, local_logits, scores
