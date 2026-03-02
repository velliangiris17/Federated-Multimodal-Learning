"""
Federated Learning Orchestration
Coordinates the full FL training loop across server and clients.
"""

import logging
import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

import torch
import numpy as np

from federated.client import FederatedClient
from federated.server import FederatedServer
from models.multimodal_transformer import FederatedMultimodalTransformer
from encryption.homomorphic import HEContext

logger = logging.getLogger(__name__)


class FederatedLearning:
    """
    End-to-end federated learning coordinator.

    Usage:
        fl = FederatedLearning(model, clients, server, config)
        fl.train(num_rounds=50)
    """

    def __init__(
        self,
        model: FederatedMultimodalTransformer,
        clients: List[FederatedClient],
        server: FederatedServer,
        config: dict,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.clients = clients
        self.server = server
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        os.makedirs(config["paths"]["log_dir"], exist_ok=True)
        os.makedirs(config["paths"]["results_dir"], exist_ok=True)

    def train(self, num_rounds: int, fraction_fit: float = 1.0) -> dict:
        """
        Run the full federated training loop.

        Args:
            num_rounds:   number of FL communication rounds
            fraction_fit: fraction of clients to select per round
        Returns:
            training history dict
        """
        logger.info(
            f"Starting Federated Learning: {num_rounds} rounds, "
            f"{len(self.clients)} clients, fraction_fit={fraction_fit}"
        )

        history = {"rounds": [], "best_val_acc": 0.0, "best_round": 0}
        global_weights = self.server.get_global_weights()

        for round_num in range(1, num_rounds + 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"Federated Round {round_num}/{num_rounds}")
            logger.info(f"{'='*60}")

            # Select clients for this round
            selected_clients = self._select_clients(fraction_fit)

            # ── Local training (parallel across clients)
            client_results = self._run_clients_parallel(selected_clients, global_weights, round_num)

            # ── Server aggregation
            global_weights = self.server.run_round(round_num, client_results)

            # Log round results
            round_metrics = self.server.round_metrics[-1]
            history["rounds"].append(round_metrics)

            if round_metrics["avg_val_acc"] > history["best_val_acc"]:
                history["best_val_acc"] = round_metrics["avg_val_acc"]
                history["best_round"] = round_num

            logger.info(
                f"Round {round_num} complete | "
                f"Best acc so far: {history['best_val_acc']:.4f} "
                f"(Round {history['best_round']})"
            )

        # Save training history
        self._save_history(history)
        logger.info(
            f"\nFederated training complete. "
            f"Best validation accuracy: {history['best_val_acc']:.4f} "
            f"at round {history['best_round']}"
        )

        return history

    def _select_clients(self, fraction_fit: float) -> List[FederatedClient]:
        """Randomly select a subset of clients for each round."""
        k = max(
            self.config["federated"].get("min_fit_clients", 1),
            int(len(self.clients) * fraction_fit),
        )
        k = min(k, len(self.clients))
        indices = np.random.choice(len(self.clients), k, replace=False)
        return [self.clients[i] for i in indices]

    def _run_clients_parallel(
        self,
        clients: List[FederatedClient],
        global_weights: dict,
        round_num: int,
    ) -> list:
        """Run local training on all selected clients in parallel."""
        results = []
        max_workers = min(len(clients), 4)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(client.train_local, global_weights, round_num): client
                for client in clients
            }
            for future in as_completed(futures):
                client = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    logger.debug(f"Client {client.client_id} completed training.")
                except Exception as e:
                    logger.error(f"Client {client.client_id} failed: {e}")

        return results

    def _save_history(self, history: dict):
        """Save training history as JSON."""
        path = os.path.join(self.config["paths"]["results_dir"], "fl_history.json")

        # Convert tensors/numpy to native types for JSON serialization
        def convert(obj):
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        serializable = json.loads(json.dumps(history, default=convert))
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)
        logger.info(f"Training history saved to: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Factory helpers
# ──────────────────────────────────────────────────────────────────────────────

def build_federated_system(
    model: FederatedMultimodalTransformer,
    client_loaders: list,   # list of (train_loader, val_loader) per client
    config: dict,
    device: Optional[torch.device] = None,
) -> FederatedLearning:
    """
    Construct the full federated learning system.

    Args:
        model:          initialized FMT model
        client_loaders: list of (train_loader, val_loader) tuples
        config:         config dict from YAML
        device:         compute device
    Returns:
        FederatedLearning instance ready for .train()
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # HE context (shared)
    he_context = None
    if config["federated"].get("he_enabled", True):
        he_context = HEContext(
            poly_modulus_degree=config["federated"].get("he_poly_modulus_degree", 8192),
            coeff_mod_bit_sizes=config["federated"].get("he_coeff_mod_bit_sizes", [60, 40, 40, 60]),
            scale=2 ** config["federated"].get("he_scale", 40),
        )

    # Build clients
    clients = [
        FederatedClient(
            client_id=k,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            he_context=he_context,
            device=device,
        )
        for k, (train_loader, val_loader) in enumerate(client_loaders)
    ]

    # Build server
    server = FederatedServer(model=model, config=config, device=device)

    return FederatedLearning(
        model=model,
        clients=clients,
        server=server,
        config=config,
        device=device,
    )
