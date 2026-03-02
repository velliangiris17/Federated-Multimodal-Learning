"""
Attention-Weighted Multimodal Fusion Module
Implements Algorithm 1 Step 3: X_Fusion = Σ(W_m * Z_m)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionWeightedFusion(nn.Module):
    """
    Dynamically learns fusion weights W_m for each modality.
    Implements cross-modal attention for feature fusion.

    Algorithm 1, Step 3:
        X_Fusion = Σ (W_m * Z_m)  for m = 1 to M
    """

    def __init__(self, num_modalities: int, d_model: int, temperature: float = 1.0):
        super().__init__()
        self.num_modalities = num_modalities
        self.d_model = d_model
        self.temperature = temperature

        # Learnable attention scorer per modality
        self.attention_scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # Cross-modal interaction (cross-attention between modalities)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=4, batch_first=True, dropout=0.1
        )

        self.norm = nn.LayerNorm(d_model)
        self._fusion_weights = None

    def forward(self, modality_features: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            modality_features: list of M tensors, each (batch, d_model)
        Returns:
            X_fusion:      (batch, d_model) — fused representation
            fusion_weights: (batch, M) — softmax attention weights per modality
        """
        # Stack modalities: (batch, M, d_model)
        stacked = torch.stack(modality_features, dim=1)

        # Compute attention scores for each modality
        scores = self.attention_scorer(stacked).squeeze(-1)         # (batch, M)
        W_m = F.softmax(scores / self.temperature, dim=-1)          # (batch, M)
        self._fusion_weights = W_m.detach()

        # Cross-modal attention refinement
        refined, _ = self.cross_attn(stacked, stacked, stacked)     # (batch, M, d_model)
        refined = self.norm(stacked + refined)

        # Weighted sum: X_Fusion = Σ W_m * Z_m
        W_m_expanded = W_m.unsqueeze(-1)                            # (batch, M, 1)
        X_fusion = (W_m_expanded * refined).sum(dim=1)              # (batch, d_model)

        return X_fusion, W_m

    @property
    def fusion_weights(self):
        """Returns the last computed fusion weights (for explainability)."""
        return self._fusion_weights


class GatedMultimodalUnit(nn.Module):
    """
    Gated fusion unit for pairwise modality interactions.
    Complements the attention-weighted fusion.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.Sigmoid(),
        )
        self.transform = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.Tanh(),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z1, z2: (batch, d_model) feature tensors from two modalities
        Returns:
            fused: (batch, d_model)
        """
        combined = torch.cat([z1, z2], dim=-1)
        gate = self.gate(combined)
        transform = self.transform(combined)
        return self.norm(gate * transform + (1 - gate) * z1)
