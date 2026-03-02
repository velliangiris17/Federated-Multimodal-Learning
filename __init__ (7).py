"""
LIME Local Explainability for FMT
Implements Algorithm 4 Step 4: Local Interpretation using LIME

Generates local explanations for individual predictions by fitting
linear surrogate models around perturbed inputs.
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from lime import lime_tabular, lime_image
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    logger.warning("LIME not installed. Install with: pip install lime")

from sklearn.linear_model import Ridge


class FMTLIMEExplainer:
    """
    LIME-based local explainability for the Federated Multimodal Transformer.

    Algorithm 4, Step 4:
        a. Select target prediction ŷ
        b. Generate perturbed samples around X
        c. Use model to predict perturbed samples
        d. Fit linear surrogate model
        e. Extract feature weights for local explanation
    """

    def __init__(
        self,
        model: nn.Module,
        modality_names: list,
        num_samples: int = 1000,
        num_features: int = 20,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.modality_names = modality_names
        self.num_samples = num_samples
        self.num_features = num_features
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()

        self.modality_shapes = {}
        self.modality_sizes = {}

    def setup_modality_info(self, sample_inputs: dict):
        for m, x in sample_inputs.items():
            shape = tuple(x.shape[1:])
            self.modality_shapes[m] = shape
            self.modality_sizes[m] = int(np.prod(shape))

    def _flat_predict(self, X_flat: np.ndarray) -> np.ndarray:
        """Model wrapper: flat array → class probabilities."""
        with torch.no_grad():
            B = X_flat.shape[0]
            inputs = {}
            idx = 0
            for m in self.modality_names:
                size = self.modality_sizes[m]
                chunk = X_flat[:, idx: idx + size]
                inputs[m] = torch.tensor(
                    chunk.reshape(B, *self.modality_shapes[m]),
                    dtype=torch.float32,
                    device=self.device,
                )
                idx += size
            outputs = self.model(inputs)
            return torch.softmax(outputs["logits"], dim=1).cpu().numpy()

    def explain_instance(
        self,
        instance_inputs: dict,
        target_class: Optional[int] = None,
        training_data: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Generate LIME explanation for a single instance.

        Algorithm 4 Steps 4a-4e.

        Args:
            instance_inputs: dict of modality tensors for one sample
            target_class:    class index to explain (defaults to predicted class)
            training_data:   background data for LIME (optional)
        Returns:
            dict with keys: feature_weights, predicted_class, explanation_text
        """
        self.setup_modality_info(instance_inputs)

        # Flatten instance to 1D
        instance_flat = np.concatenate([
            instance_inputs[m].cpu().numpy().flatten()
            for m in self.modality_names
        ])

        # Predicted class (Step 4a)
        probs = self._flat_predict(instance_flat.reshape(1, -1))[0]
        predicted_class = int(np.argmax(probs))
        if target_class is None:
            target_class = predicted_class

        if LIME_AVAILABLE and training_data is not None:
            return self._lime_explain(instance_flat, target_class, training_data, probs)
        else:
            return self._manual_lime(instance_flat, target_class, probs)

    def _lime_explain(
        self,
        instance_flat: np.ndarray,
        target_class: int,
        training_data: np.ndarray,
        probs: np.ndarray,
    ) -> dict:
        """Use LIME library for explanation."""
        feature_names = self._get_feature_names()
        explainer = lime_tabular.LimeTabularExplainer(
            training_data=training_data,
            feature_names=feature_names,
            mode="classification",
            discretize_continuous=False,
        )
        exp = explainer.explain_instance(
            instance_flat,
            self._flat_predict,
            num_features=self.num_features,
            num_samples=self.num_samples,
            labels=[target_class],
        )

        weights = dict(exp.as_list(label=target_class))
        return {
            "feature_weights": weights,
            "predicted_class": int(np.argmax(probs)),
            "target_class": target_class,
            "probabilities": probs.tolist(),
            "lime_explanation": exp,
        }

    def _manual_lime(
        self,
        instance_flat: np.ndarray,
        target_class: int,
        probs: np.ndarray,
    ) -> dict:
        """
        Manual LIME implementation (fallback).
        
        Algorithm 4 Steps 4b-4e:
            b. Generate perturbed samples
            c. Model predictions on perturbed samples
            d. Fit linear surrogate (Ridge regression)
            e. Extract feature weights
        """
        n = len(instance_flat)

        # Step 4b: Perturb input with Gaussian noise
        noise = np.random.normal(0, 0.1, size=(self.num_samples, n))
        perturbed = instance_flat[np.newaxis, :] + noise

        # Step 4c: Model predictions on perturbed samples
        batch_size = 64
        all_preds = []
        for i in range(0, self.num_samples, batch_size):
            batch = perturbed[i: i + batch_size]
            preds = self._flat_predict(batch)
            all_preds.append(preds)
        all_preds = np.vstack(all_preds)

        # Weights: proximity kernel (exponential based on L2 distance)
        distances = np.linalg.norm(noise, axis=1)
        kernel_width = np.sqrt(n) * 0.75
        sample_weights = np.exp(-(distances ** 2) / (2 * kernel_width ** 2))

        # Step 4d: Fit linear surrogate on target class predictions
        surrogate = Ridge(alpha=1.0)
        surrogate.fit(perturbed, all_preds[:, target_class], sample_weight=sample_weights)

        # Step 4e: Extract feature weights
        coefs = surrogate.coef_
        top_idx = np.argsort(np.abs(coefs))[::-1][: self.num_features]
        feature_names = self._get_feature_names()

        feature_weights = {
            feature_names[i]: float(coefs[i]) for i in top_idx
        }

        return {
            "feature_weights": feature_weights,
            "predicted_class": int(np.argmax(probs)),
            "target_class": target_class,
            "probabilities": probs.tolist(),
        }

    def _get_feature_names(self) -> list:
        """Generate descriptive feature names per modality."""
        names = []
        for m in self.modality_names:
            size = self.modality_sizes[m]
            names.extend([f"{m}_feat_{i}" for i in range(size)])
        return names

    def aggregate_modality_weights(self, feature_weights: dict) -> dict:
        """Sum |weight| per modality for a high-level view."""
        modality_weights = {m: 0.0 for m in self.modality_names}
        for fname, w in feature_weights.items():
            for m in self.modality_names:
                if fname.startswith(m):
                    modality_weights[m] += abs(w)
                    break
        return modality_weights

    # ──────────────────────────────────────────────────────────────────────
    # Visualization
    # ──────────────────────────────────────────────────────────────────────

    def plot_explanation(
        self,
        feature_weights: dict,
        title: str = "LIME Local Explanation",
        top_k: int = 15,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Bar chart of top-k LIME feature weights."""
        items = sorted(feature_weights.items(), key=lambda x: abs(x[1]), reverse=True)[:top_k]
        features, weights = zip(*items) if items else ([], [])

        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ["#d62728" if w > 0 else "#1f77b4" for w in weights]
        ax.barh(range(len(weights)), weights, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features, fontsize=9)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("LIME Feature Weight", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.invert_yaxis()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"LIME explanation plot saved to: {save_path}")

        return fig
