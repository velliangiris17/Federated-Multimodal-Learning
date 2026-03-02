"""
SHAP Global Feature Importance Explainer
Implements Algorithm 4 Step 5: Global Interpretation using SHAP

Computes SHAP values for each modality and feature to explain
the FMT model's global feature importance.
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not installed. Install with: pip install shap")


class FMTSHAPExplainer:
    """
    SHAP-based global explainability for the Federated Multimodal Transformer.

    Algorithm 4, Step 5:
        a. Define background dataset from training samples
        b. Compute SHAP values for each modality feature
        c. Aggregate and rank features by |SHAP| values
        d. Visualize (bar plot, beeswarm)
    """

    def __init__(
        self,
        model: nn.Module,
        modality_names: list,
        background_data: Optional[dict] = None,
        num_background: int = 100,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.modality_names = modality_names
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()

        self.background_data = background_data
        self.num_background = num_background
        self._shap_values = None

    def _model_predict(self, X_flat: np.ndarray) -> np.ndarray:
        """
        Wrapper for SHAP: takes flattened input, returns class probabilities.
        Splits flat array back into modalities for the model.
        """
        with torch.no_grad():
            inputs = self._flat_to_inputs(X_flat)
            outputs = self.model(inputs)
            probs = torch.softmax(outputs["logits"], dim=1)
        return probs.cpu().numpy()

    def _flat_to_inputs(self, X_flat: np.ndarray) -> dict:
        """Split flattened array back into per-modality tensors."""
        inputs = {}
        idx = 0
        for m in self.modality_names:
            size = self.modality_sizes[m]
            inputs[m] = torch.tensor(
                X_flat[:, idx: idx + size], dtype=torch.float32, device=self.device
            ).reshape(-1, *self.modality_shapes[m])
            idx += size
        return inputs

    def setup_modality_info(self, sample_inputs: dict):
        """Cache modality shapes from a sample input."""
        self.modality_shapes = {}
        self.modality_sizes = {}
        for m, x in sample_inputs.items():
            shape = tuple(x.shape[1:])  # exclude batch dim
            self.modality_shapes[m] = shape
            self.modality_sizes[m] = int(np.prod(shape))

    def compute_shap_values(self, test_inputs: dict, background_inputs: dict) -> dict:
        """
        Compute SHAP values for test inputs.

        Args:
            test_inputs:       dict of modality tensors (test samples)
            background_inputs: dict of background modality tensors
        Returns:
            dict mapping modality → SHAP values array
        """
        if not SHAP_AVAILABLE:
            logger.warning("SHAP not available. Returning gradient-based approximation.")
            return self._gradient_based_importance(test_inputs)

        self.setup_modality_info(test_inputs)

        # Flatten inputs into 2D arrays for SHAP
        def flatten_inputs(inp_dict):
            parts = [
                inp_dict[m].cpu().numpy().reshape(inp_dict[m].shape[0], -1)
                for m in self.modality_names
            ]
            return np.concatenate(parts, axis=1)

        X_background = flatten_inputs(background_inputs)[: self.num_background]
        X_test = flatten_inputs(test_inputs)

        # Algorithm 4 Step 5a-b: SHAP KernelExplainer
        explainer = shap.KernelExplainer(self._model_predict, X_background)
        shap_vals = explainer.shap_values(X_test, nsamples=200)

        # Split SHAP values back per modality
        shap_per_modality = {}
        idx = 0
        for m in self.modality_names:
            size = self.modality_sizes[m]
            # shap_vals is list[num_classes] of arrays (n_samples, n_features)
            shap_per_modality[m] = [sv[:, idx: idx + size] for sv in shap_vals]
            idx += size

        self._shap_values = shap_per_modality
        return shap_per_modality

    def _gradient_based_importance(self, inputs: dict) -> dict:
        """
        Fallback: gradient × input as feature importance proxy.
        """
        self.model.zero_grad()
        importance = {}

        for m in self.modality_names:
            x = inputs[m].to(self.device).float().requires_grad_(True)
            all_inputs = {mm: (x if mm == m else inputs[mm].to(self.device).float().detach())
                          for mm in self.modality_names}
            outputs = self.model(all_inputs)
            logits = outputs["logits"]
            score = logits.max(dim=1).values.sum()
            score.backward()
            importance[m] = (x.grad * x).abs().detach().cpu().numpy()

        return importance

    def compute_modality_importance(self, shap_values: dict) -> dict:
        """
        Algorithm 4 Step 5c: Aggregate features by |SHAP| per modality.
        Returns mean absolute SHAP value per modality.
        """
        modality_importance = {}
        for m, sv_list in shap_values.items():
            # Average over classes and samples
            if isinstance(sv_list, list):
                abs_mean = np.mean([np.abs(sv).mean() for sv in sv_list])
            else:
                abs_mean = np.abs(sv_list).mean()
            modality_importance[m] = float(abs_mean)
        return modality_importance

    # ──────────────────────────────────────────────────────────────────────
    # Visualization (Algorithm 4 Step 5d)
    # ──────────────────────────────────────────────────────────────────────

    def plot_modality_importance(
        self,
        modality_importance: dict,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Bar chart of mean absolute SHAP value per modality."""
        fig, ax = plt.subplots(figsize=(7, 4))
        modalities = list(modality_importance.keys())
        values = list(modality_importance.values())
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"][: len(modalities)]

        bars = ax.bar(modalities, values, color=colors, edgecolor="black", linewidth=0.8)
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=10)
        ax.set_xlabel("Neuroimaging Modality", fontsize=12)
        ax.set_ylabel("Mean |SHAP Value|", fontsize=12)
        ax.set_title("Global Feature Importance by Modality (SHAP)", fontsize=13, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.3)

        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"SHAP importance plot saved to: {save_path}")

        return fig

    def plot_shap_brain_heatmap(
        self,
        shap_values_3d: np.ndarray,
        brain_slice: np.ndarray,
        modality: str,
        slice_idx: int = 32,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Overlay SHAP heatmap on brain MRI slice (as shown in Figure 3 / Image 3).
        Mirrors the blue-white-pink colormap from the paper.
        """
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        # Original brain slice
        axes[0].imshow(brain_slice, cmap="gray")
        axes[0].set_title(f"{modality} — Original Slice {slice_idx}", fontsize=11)
        axes[0].axis("off")

        # SHAP heatmap overlay
        shap_2d = shap_values_3d[:, :, slice_idx] if shap_values_3d.ndim == 3 else shap_values_3d
        vmax = np.abs(shap_2d).max() or 1e-9
        im = axes[1].imshow(shap_2d, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[1].set_title(f"{modality} — SHAP Heatmap", fontsize=11)
        axes[1].axis("off")

        cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        cbar.set_label("SHAP value", fontsize=9)

        fig.suptitle(f"SHAP Neuroimaging Explanation — {modality}", fontsize=12, fontweight="bold")
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Brain SHAP heatmap saved to: {save_path}")

        return fig
