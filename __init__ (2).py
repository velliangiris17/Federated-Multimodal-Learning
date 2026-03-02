"""
Modality-Specific Transformer Encoder
Implements the per-modality self-attention encoder from Algorithm 1 (Steps 1-2).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence inputs."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch, seq_len, d_model)
        Returns:
            Positionally encoded tensor
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class ModalityPatchEmbedding(nn.Module):
    """
    Projects 3D/4D neuroimaging volume into patch tokens.
    Supports sMRI (3D), rs-fMRI (4D), dMRI (4D) inputs.
    """

    def __init__(
        self,
        modality: str,
        spatial_shape: tuple,
        d_model: int,
        patch_size: int = 8,
    ):
        super().__init__()
        self.modality = modality
        self.patch_size = patch_size
        self.d_model = d_model

        # Compute input channels based on modality
        if modality == "sMRI":
            in_channels = 1
        elif modality == "rs-fMRI":
            in_channels = spatial_shape[-1]  # temporal dimension
        elif modality == "dMRI":
            in_channels = spatial_shape[-1]  # diffusion directions
        else:
            in_channels = 1

        self.proj = nn.Conv3d(
            in_channels=in_channels,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size,
        )

        # Compute number of patches
        h, w, d = spatial_shape[:3]
        self.num_patches = (h // patch_size) * (w // patch_size) * (d // patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, C, H, W, D) or (batch, H, W, D) for sMRI
        Returns:
            tokens: (batch, num_patches, d_model)
        """
        if x.dim() == 4:
            x = x.unsqueeze(1)  # add channel dim for sMRI
        # x: (batch, C, H, W, D)
        x = self.proj(x)         # (batch, d_model, ph, pw, pd)
        x = x.flatten(2)         # (batch, d_model, num_patches)
        x = x.transpose(1, 2)    # (batch, num_patches, d_model)
        return x


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention implementing Algorithm 1 Step 2:
        A_m = softmax(Q_m * K_m^T / sqrt(d_m))
        Z_m = A_m * V_m
    """

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.d_k = d_model // nhead

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        self._attention_weights = None  # stored for explainability

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        """
        Args:
            x:    (batch, seq_len, d_model)
            mask: optional attention mask
        Returns:
            Z_m:  (batch, seq_len, d_model)
            A_m:  (batch, nhead, seq_len, seq_len) — attention weights
        """
        B, L, _ = x.shape

        # Project to Q, K, V
        Q = self.W_q(x).view(B, L, self.nhead, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, L, self.nhead, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, L, self.nhead, self.d_k).transpose(1, 2)

        # Scaled dot-product attention — Algorithm 1 eq.
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        A_m = F.softmax(scores, dim=-1)
        A_m = self.dropout(A_m)
        self._attention_weights = A_m.detach()

        # Weighted sum of values
        Z = torch.matmul(A_m, V)                   # (B, nhead, L, d_k)
        Z = Z.transpose(1, 2).contiguous().view(B, L, self.d_model)
        Z = self.W_o(Z)

        return Z, A_m

    @property
    def attention_weights(self):
        return self._attention_weights


class TransformerEncoderLayer(nn.Module):
    """Single transformer encoder layer with pre-norm residual connections."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, nhead, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        # Pre-norm self-attention
        residual = x
        x = self.norm1(x)
        attn_out, attn_weights = self.self_attn(x, mask)
        x = residual + attn_out

        # Pre-norm FFN
        residual = x
        x = self.norm2(x)
        x = residual + self.feed_forward(x)

        return x, attn_weights


class ModalityTransformerEncoder(nn.Module):
    """
    Full modality-specific transformer encoder (Algorithm 1, Step 2).
    Processes one neuroimaging modality (sMRI / rs-fMRI / dMRI).
    """

    def __init__(
        self,
        modality: str,
        spatial_shape: tuple,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        patch_size: int = 8,
    ):
        super().__init__()
        self.modality = modality
        self.d_model = d_model

        # Patch embedding
        self.patch_embed = ModalityPatchEmbedding(
            modality, spatial_shape, d_model, patch_size
        )

        # Positional encoding
        self.pos_encoding = PositionalEncoding(
            d_model, max_len=self.patch_embed.num_patches + 1, dropout=dropout
        )

        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        # Reconstruction head for L_recon
        self.recon_head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
        )

        self._attention_maps = []

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: raw modality input tensor
        Returns:
            Z_m:     (batch, d_model) — CLS token representation
            all_tokens: (batch, seq_len, d_model) — for reconstruction
            attn_maps: list of attention weight tensors per layer
        """
        B = x.size(0)

        # Patch embedding
        tokens = self.patch_embed(x)  # (B, num_patches, d_model)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)  # (B, seq+1, d_model)

        # Positional encoding
        tokens = self.pos_encoding(tokens)

        # Pass through transformer layers
        self._attention_maps = []
        for layer in self.layers:
            tokens, attn_w = layer(tokens)
            self._attention_maps.append(attn_w)

        tokens = self.norm(tokens)

        # CLS token as modality representation
        Z_m = tokens[:, 0]  # (B, d_model)

        return Z_m, tokens, self._attention_maps

    @property
    def attention_maps(self):
        return self._attention_maps
