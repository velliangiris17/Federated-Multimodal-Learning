"""
Federated Learning Client — Local Training
Implements Algorithm 2: Local Multimodal Transformer Training at Client k

Each client (hospital) trains on its private local data and returns
encrypted model updates to the server.
"""

import copy
import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from models.multimodal_transformer import FederatedMultimodalTransformer, FMTLoss
from encryption.homomorphic import (
    HEContext,
    HomomorphicEncryptor,
    flatten_model_weights,
    reconstruct_model_weights,
)

logger = logging.getLogger(__name__)


class FederatedClient:
    """
    Federated learning client representing a single hospital/institution.

    Implements Algorithm 2:
        1. Initialize local model with global weights w_k^t
        2. For each epoch e:
            a. For each modality m: compute attention, encode, predict, compute loss
            b. Aggregate local loss: L_k = Σ (λ_m * L_{m,k})
            c. Update: w_k^(t+1) = w_k^t - η * ∇L_k
        3. Return encrypted w_k^(t+1)
    """

    def __init__(
        self,
        client_id: int,
        model: FederatedMultimodalTransformer,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        config: dict,
        he_context: Optional[HEContext] = None,
        device: Optional[torch.device] = None,
    ):
        self.client_id = client_id
        self.model = copy.deepcopy(model)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # HE encryptor
        self.he_enabled = config["federated"].get("he_enabled", True)
        if self.he_enabled and he_context is not None:
            self.encryptor = HomomorphicEncryptor(he_context)
        else:
            self.encryptor = None

        # Loss & optimizer
        self.criterion = FMTLoss(
            lambda_recon=config["training"]["lambda_recon"],
            lambda_reg=config["training"]["lambda_reg"],
            lambda_modality=config["training"]["lambda_modality"],
        )

        self.num_samples = len(train_loader.dataset)
        self._local_history = []

    # ──────────────────────────────────────────────────────────────────────
    # Core local training (Algorithm 2)
    # ──────────────────────────────────────────────────────────────────────

    def train_local(self, global_weights: dict, round_num: int) -> dict:
        """
        Performs local training for one FL round.

        Args:
            global_weights: state_dict from the global model (w_k^t)
            round_num:       current federated round number
        Returns:
            dict with keys: encrypted_weights, num_samples, metrics
        """
        # Step 1: Load global weights into local model
        self.model.load_state_dict(global_weights)
        self.model.train()

        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config["training"]["learning_rate"],
            weight_decay=self.config["training"]["weight_decay"],
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config["federated"]["local_epochs"],
        )

        local_epochs = self.config["federated"]["local_epochs"]
        epoch_losses = []

        # Step 2: Local epoch loop
        for epoch in range(local_epochs):
            epoch_loss = self._train_one_epoch(optimizer)
            scheduler.step()
            epoch_losses.append(epoch_loss)
            logger.debug(
                f"Client {self.client_id} | Round {round_num} | "
                f"Epoch {epoch+1}/{local_epochs} | Loss: {epoch_loss:.4f}"
            )

        # Validation
        val_metrics = {}
        if self.val_loader is not None:
            val_metrics = self._validate()

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        logger.info(
            f"Client {self.client_id} | Round {round_num} | "
            f"Avg Loss: {avg_loss:.4f} | Val: {val_metrics}"
        )

        # Step 3: Encrypt updated weights
        updated_weights = self.model.state_dict()
        if self.encryptor is not None:
            flat_w, shape_info = flatten_model_weights(updated_weights)
            encrypted_w = self.encryptor.encrypt_weights(flat_w)
        else:
            encrypted_w = None

        self._local_history.append({
            "round": round_num,
            "avg_loss": avg_loss,
            **val_metrics,
        })

        return {
            "encrypted_weights": encrypted_w,
            "plain_weights": updated_weights if not self.he_enabled else None,
            "shape_info": flatten_model_weights(updated_weights)[1],
            "num_samples": self.num_samples,
            "metrics": {"avg_loss": avg_loss, **val_metrics},
        }

    def _train_one_epoch(self, optimizer: optim.Optimizer) -> float:
        """One pass through the local training data."""
        total_loss = 0.0
        num_batches = 0

        for batch in self.train_loader:
            inputs, labels = self._unpack_batch(batch)
            optimizer.zero_grad()

            # Forward pass (Algorithm 2 Steps a–b)
            outputs = self.model(inputs)
            logits = outputs["logits"]
            reconstructions = outputs["reconstructions"]

            # Build reconstruction pairs: (X_m, X̂_m)
            modality_recons = []
            for m in self.model.modality_names:
                Z_m = outputs["modality_features"][m]
                X_hat_m = reconstructions[m]
                modality_recons.append((Z_m, X_hat_m))

            # Regularization weights
            reg_weights = self.model.get_regularization_weights()

            # Compute total loss
            loss_dict = self.criterion(
                logits=logits,
                targets=labels,
                modality_recons=modality_recons,
                model_weights=reg_weights,
            )
            L_k = loss_dict["total"]

            # Backprop (Algorithm 2 Step c: w_k^(t+1) = w_k^t - η * ∇L_k)
            L_k.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += L_k.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def _validate(self) -> dict:
        """Evaluate on local validation set."""
        self.model.eval()
        correct = total = 0
        val_loss = 0.0

        with torch.no_grad():
            for batch in self.val_loader:
                inputs, labels = self._unpack_batch(batch)
                outputs = self.model(inputs)
                logits = outputs["logits"]

                loss = nn.CrossEntropyLoss()(logits, labels)
                val_loss += loss.item()

                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        self.model.train()
        return {
            "val_loss": val_loss / max(len(self.val_loader), 1),
            "val_acc": correct / max(total, 1),
        }

    def _unpack_batch(self, batch):
        """Move batch tensors to device."""
        inputs_raw, labels = batch
        inputs = {}
        for m in self.model.modality_names:
            inputs[m] = inputs_raw[m].to(self.device).float()
        labels = labels.to(self.device).long()
        return inputs, labels

    @property
    def training_history(self):
        return self._local_history
