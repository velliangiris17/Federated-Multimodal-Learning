"""
Federated Multimodal Transformer (FMT) — Full Model
Implements Algorithm 1: Multimodal Transformer Model Construction

Steps:
    1. Preprocessing (normalize + positional encoding)
    2. Modality-specific transformer encoders
    3. Attention-weighted feature fusion
    4. Shared transformer layers
    5. Prediction head
    6. Loss computation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from models.transformer_encoder import ModalityTransformerEncoder, TransformerEncoderLayer
from models.attention_fusion import AttentionWeightedFusion


# ──────────────────────────────────────────────────────────────────────────────
# Normalization & Preprocessing
# ──────────────────────────────────────────────────────────────────────────────

class ModalityNormalizer(nn.Module):
    """Per-modality learnable normalization (z-score style)."""

    def __init__(self, modality: str):
        super().__init__()
        self.modality = modality

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Instance normalization per sample
        mean = x.mean(dim=list(range(1, x.dim())), keepdim=True)
        std  = x.std(dim=list(range(1, x.dim())), keepdim=True) + 1e-8
        return (x - mean) / std


# ──────────────────────────────────────────────────────────────────────────────
# Shared Transformer
# ──────────────────────────────────────────────────────────────────────────────

class SharedTransformer(nn.Module):
    """
    Shared transformer layers for cross-modal learning (Algorithm 1 Step 4).
        Z_shared = Transformer(X_Fusion)
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, d_model) — fused representation
        Returns:
            Z_shared: (batch, d_model)
        """
        x = x.unsqueeze(1)  # treat as single-token sequence
        for layer in self.layers:
            x, _ = layer(x)
        x = self.norm(x)
        return x.squeeze(1)


# ──────────────────────────────────────────────────────────────────────────────
# Prediction Head
# ──────────────────────────────────────────────────────────────────────────────

class PredictionHead(nn.Module):
    """
    Fully connected prediction head (Algorithm 1 Step 5).
        ŷ = Softmax(FC(Z_shared))
    """

    def __init__(self, d_model: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        logits = self.fc(z)
        return logits  # return raw logits; apply softmax in loss


# ──────────────────────────────────────────────────────────────────────────────
# Reconstruction Head
# ──────────────────────────────────────────────────────────────────────────────

class ReconstructionHead(nn.Module):
    """Reconstructs modality features for L_recon loss."""

    def __init__(self, d_model: int, output_dim: int):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


# ──────────────────────────────────────────────────────────────────────────────
# FMT Loss
# ──────────────────────────────────────────────────────────────────────────────

class FMTLoss(nn.Module):
    """
    Combined loss (Algorithm 1 Step 6):
        L_C     = cross-entropy classification loss
        L_recon = Σ ||X_m - X̂_m||²
        L_reg   = λ_reg * Σ ||W_m||²
        L_total = Σ(λ_m * L_{m,k}) + L_C + L_recon + L_reg
    """

    def __init__(
        self,
        lambda_recon: float = 0.1,
        lambda_reg: float = 0.001,
        lambda_modality: Optional[list] = None,
    ):
        super().__init__()
        self.lambda_recon = lambda_recon
        self.lambda_reg = lambda_reg
        self.lambda_modality = lambda_modality or []
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        modality_recons: list,     # [(X_m, X̂_m), ...]
        model_weights: list,       # list of parameter tensors
        modality_losses: Optional[list] = None,
    ) -> dict:
        # L_C — classification loss
        L_C = self.ce_loss(logits, targets)

        # L_recon — reconstruction loss
        L_recon = torch.tensor(0.0, device=logits.device)
        for X_m, X_hat_m in modality_recons:
            L_recon = L_recon + F.mse_loss(X_hat_m, X_m)

        # L_reg — weight regularization
        L_reg = torch.tensor(0.0, device=logits.device)
        for w in model_weights:
            L_reg = L_reg + torch.norm(w, p=2) ** 2
        L_reg = self.lambda_reg * L_reg

        # Modality-specific losses (optional)
        L_modality = torch.tensor(0.0, device=logits.device)
        if modality_losses and self.lambda_modality:
            for lam, L_mk in zip(self.lambda_modality, modality_losses):
                L_modality = L_modality + lam * L_mk

        # Total loss
        L_total = L_C + self.lambda_recon * L_recon + L_reg + L_modality

        return {
            "total": L_total,
            "classification": L_C,
            "reconstruction": L_recon,
            "regularization": L_reg,
            "modality": L_modality,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Full FMT Model
# ──────────────────────────────────────────────────────────────────────────────

class FederatedMultimodalTransformer(nn.Module):
    """
    Federated Multimodal Transformer (FMT)

    Implements the complete pipeline of Algorithm 1:
      - Modality normalization
      - Modality-specific transformer encoders
      - Attention-weighted fusion
      - Shared transformer layers
      - Prediction head + reconstruction heads

    Args:
        modality_configs: dict mapping modality name → spatial_shape tuple
        d_model:          transformer embedding dimension
        nhead:            number of attention heads
        num_encoder_layers: layers per modality encoder
        num_shared_layers:  shared transformer layers
        dim_feedforward:  FFN hidden dimension
        num_classes:      number of output classes
        dropout:          dropout rate
    """

    def __init__(
        self,
        modality_configs: dict,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_shared_layers: int = 2,
        dim_feedforward: int = 512,
        num_classes: int = 4,
        dropout: float = 0.1,
        patch_size: int = 8,
    ):
        super().__init__()
        self.modality_names = list(modality_configs.keys())
        self.num_modalities = len(self.modality_names)
        self.d_model = d_model

        # ── Step 1: Normalizers
        self.normalizers = nn.ModuleDict({
            m: ModalityNormalizer(m) for m in self.modality_names
        })

        # ── Step 2: Modality-specific encoders
        self.encoders = nn.ModuleDict({
            m: ModalityTransformerEncoder(
                modality=m,
                spatial_shape=modality_configs[m],
                d_model=d_model,
                nhead=nhead,
                num_layers=num_encoder_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                patch_size=patch_size,
            )
            for m in self.modality_names
        })

        # ── Step 3: Attention-weighted fusion
        self.fusion = AttentionWeightedFusion(
            num_modalities=self.num_modalities,
            d_model=d_model,
        )

        # ── Step 4: Shared transformer
        self.shared_transformer = SharedTransformer(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_shared_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        # ── Step 5: Prediction head
        self.prediction_head = PredictionHead(d_model, num_classes, dropout)

        # Reconstruction heads (for L_recon)
        self.recon_heads = nn.ModuleDict({
            m: ReconstructionHead(d_model, d_model) for m in self.modality_names
        })

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, inputs: dict) -> dict:
        """
        Args:
            inputs: dict mapping modality name → tensor
        Returns:
            dict with keys: logits, fusion_weights, attention_maps,
                            modality_features, reconstructions
        """
        modality_features = []
        all_tokens = {}
        attention_maps = {}

        # ── Steps 1–2: Normalize + encode each modality
        for m_name in self.modality_names:
            x = inputs[m_name]
            x_norm = self.normalizers[m_name](x)
            Z_m, tokens, attn_maps = self.encoders[m_name](x_norm)
            modality_features.append(Z_m)
            all_tokens[m_name] = tokens
            attention_maps[m_name] = attn_maps

        # ── Step 3: Attention-weighted fusion
        X_fusion, fusion_weights = self.fusion(modality_features)

        # ── Step 4: Shared transformer
        Z_shared = self.shared_transformer(X_fusion)

        # ── Step 5: Prediction
        logits = self.prediction_head(Z_shared)

        # Reconstructions for L_recon
        reconstructions = {
            m: self.recon_heads[m](modality_features[i])
            for i, m in enumerate(self.modality_names)
        }

        return {
            "logits": logits,
            "fusion_weights": fusion_weights,
            "attention_maps": attention_maps,
            "modality_features": {
                m: modality_features[i] for i, m in enumerate(self.modality_names)
            },
            "reconstructions": reconstructions,
            "Z_shared": Z_shared,
        }

    def get_regularization_weights(self) -> list:
        """Returns fusion weight matrices for regularization loss."""
        return [p for name, p in self.named_parameters() if "fusion" in name]


# ──────────────────────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────────────────────

def build_fmt_from_config(config: dict) -> FederatedMultimodalTransformer:
    """Build FMT model from YAML config dict."""
    modality_configs = {
        "sMRI":    tuple(config["data"]["smri_shape"]),
        "rs-fMRI": tuple(config["data"]["fmri_shape"]),
        "dMRI":    tuple(config["data"]["dmri_shape"]),
    }
    return FederatedMultimodalTransformer(
        modality_configs=modality_configs,
        d_model=config["model"]["d_model"],
        nhead=config["model"]["nhead"],
        num_encoder_layers=config["model"]["num_encoder_layers"],
        num_shared_layers=config["model"]["num_shared_layers"],
        dim_feedforward=config["model"]["dim_feedforward"],
        num_classes=config["model"]["num_classes"],
        dropout=config["model"]["dropout"],
    )
