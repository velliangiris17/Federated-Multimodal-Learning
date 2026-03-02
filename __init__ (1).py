"""
Federated Learning Server — Global Model Aggregation
Implements Algorithm 3: Global Model Aggregation with Homomorphic Encryption

Steps:
    1. Initialize global model
    2. For each client k: receive w_k^HE = Encrypt(w_k^(t+1))
    3. Aggregate: w^HE = Σ (N_k/N) * w_k^HE
    4. Decrypt: w^(t+1) = Decrypt(w^HE)
    5. Distribute w^(t+1) to all clients
"""

import copy
import logging
import os
from typing import Optional

import torch
import numpy as np

from models.multimodal_transformer import FederatedMultimodalTransformer
from encryption.homomorphic import (
    HEContext,
    HomomorphicEncryptor,
    flatten_model_weights,
    reconstruct_model_weights,
)

logger = logging.getLogger(__name__)


class FederatedServer:
    """
    Central server for federated learning.
    
    Handles:
    - Global model maintenance
    - Encrypted model aggregation (FedAvg + HE)
    - Client coordination
    - Checkpoint saving
    """

    def __init__(
        self,
        model: FederatedMultimodalTransformer,
        config: dict,
        device: Optional[torch.device] = None,
    ):
        self.global_model = model
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.global_model.to(self.device)

        # HE setup
        self.he_enabled = config["federated"].get("he_enabled", True)
        if self.he_enabled:
            logger.info("Initializing Homomorphic Encryption context...")
            self.he_context = HEContext(
                poly_modulus_degree=config["federated"].get("he_poly_modulus_degree", 8192),
                coeff_mod_bit_sizes=config["federated"].get(
                    "he_coeff_mod_bit_sizes", [60, 40, 40, 60]
                ),
                scale=2 ** config["federated"].get("he_scale", 40),
            )
            self.encryptor = HomomorphicEncryptor(self.he_context)
        else:
            self.he_context = None
            self.encryptor = None

        self.round_metrics = []
        os.makedirs(config["paths"]["checkpoint_dir"], exist_ok=True)

    # ──────────────────────────────────────────────────────────────────────
    # Algorithm 3: Aggregate encrypted updates
    # ──────────────────────────────────────────────────────────────────────

    def aggregate(self, client_results: list) -> dict:
        """
        Aggregate local model updates into a new global model.

        Algorithm 3:
            w^HE = Σ (N_k / N) * w_k^HE
            w^(t+1) = Decrypt(w^HE)

        Args:
            client_results: list of dicts from FederatedClient.train_local()
        Returns:
            new global state_dict
        """
        total_samples = sum(r["num_samples"] for r in client_results)
        sample_weights = [r["num_samples"] / total_samples for r in client_results]

        logger.info(
            f"Aggregating {len(client_results)} clients "
            f"(total samples: {total_samples})"
        )

        if self.he_enabled and all(r["encrypted_weights"] is not None for r in client_results):
            return self._aggregate_encrypted(client_results, sample_weights)
        else:
            return self._aggregate_plain(client_results, sample_weights)

    def _aggregate_encrypted(self, client_results: list, sample_weights: list) -> dict:
        """HE-secured FedAvg (Algorithm 3 Steps 2-4)."""
        # Collect encrypted models
        encrypted_models = [r["encrypted_weights"] for r in client_results]
        shape_info = client_results[0]["shape_info"]

        # Step 3: Weighted sum in encrypted domain
        agg_encrypted = self.encryptor.aggregate_encrypted(
            encrypted_models, sample_weights
        )

        # Step 4: Decrypt aggregated model
        flat_global = self.encryptor.decrypt_weights(agg_encrypted)
        new_state_dict = reconstruct_model_weights(flat_global, shape_info)

        logger.info("HE aggregation complete — global model decrypted.")
        return new_state_dict

    def _aggregate_plain(self, client_results: list, sample_weights: list) -> dict:
        """Standard FedAvg without encryption (fallback)."""
        global_state = copy.deepcopy(client_results[0]["plain_weights"])

        for key in global_state:
            global_state[key] = sum(
                client_results[k]["plain_weights"][key] * sample_weights[k]
                for k in range(len(client_results))
            )

        logger.info("Plain FedAvg aggregation complete.")
        return global_state

    # ──────────────────────────────────────────────────────────────────────
    # FL Round orchestration
    # ──────────────────────────────────────────────────────────────────────

    def run_round(self, round_num: int, client_results: list) -> dict:
        """
        Execute one full federated round (aggregate + distribute).

        Args:
            round_num:      current round index
            client_results: list of results from all participating clients
        Returns:
            updated global state_dict
        """
        # Aggregate
        new_global_weights = self.aggregate(client_results)

        # Update global model (Step 5: distribute)
        self.global_model.load_state_dict(new_global_weights)

        # Compute aggregate round metrics
        avg_loss = np.mean([r["metrics"]["avg_loss"] for r in client_results])
        avg_val_acc = np.mean([
            r["metrics"].get("val_acc", 0.0) for r in client_results
        ])

        round_info = {
            "round": round_num,
            "avg_loss": float(avg_loss),
            "avg_val_acc": float(avg_val_acc),
            "num_clients": len(client_results),
        }
        self.round_metrics.append(round_info)

        logger.info(
            f"[Round {round_num}] Avg Loss: {avg_loss:.4f} | "
            f"Avg Val Acc: {avg_val_acc:.4f}"
        )

        # Auto-save best model
        if avg_val_acc == max(m["avg_val_acc"] for m in self.round_metrics):
            self.save_checkpoint(round_num, tag="best")

        return new_global_weights

    def get_global_weights(self) -> dict:
        """Return current global model state_dict."""
        return copy.deepcopy(self.global_model.state_dict())

    def save_checkpoint(self, round_num: int, tag: str = ""):
        """Save global model checkpoint."""
        ckpt_dir = self.config["paths"]["checkpoint_dir"]
        fname = f"fmt_{tag}_round{round_num}.pt" if tag else f"fmt_round{round_num}.pt"
        path = os.path.join(ckpt_dir, fname)
        torch.save({
            "round": round_num,
            "model_state_dict": self.global_model.state_dict(),
            "round_metrics": self.round_metrics,
        }, path)
        logger.info(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path: str):
        """Load global model from checkpoint."""
        ckpt = torch.load(path, map_location=self.device)
        self.global_model.load_state_dict(ckpt["model_state_dict"])
        self.round_metrics = ckpt.get("round_metrics", [])
        logger.info(f"Checkpoint loaded from: {path}")
        return ckpt.get("round", 0)
