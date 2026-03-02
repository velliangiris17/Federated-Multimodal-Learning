"""
Synthetic Neuroimaging Data Generator
Generates synthetic sMRI, rs-fMRI, and dMRI data for testing/development
when real ADNI/OASIS data is unavailable.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# AD Diagnostic Labels
CLASS_NAMES = ["CN", "MCI", "LMCI", "AD"]
NUM_CLASSES = len(CLASS_NAMES)


class SyntheticNeuroimagingDataset(Dataset):
    """
    Generates synthetic multimodal neuroimaging data for testing.

    Modalities:
        - sMRI:    (1, 64, 64, 64)  structural MRI
        - rs-fMRI: (C, 32, 32, 32)  resting-state fMRI (reduced spatial for memory)
        - dMRI:    (C, 32, 32, 32)  diffusion MRI

    Labels: 0=CN, 1=MCI, 2=LMCI, 3=AD (simulated class-specific patterns)
    """

    def __init__(
        self,
        num_subjects: int = 200,
        smri_shape: Tuple = (64, 64, 64),
        fmri_shape: Tuple = (32, 32, 32, 20),   # reduced for testing
        dmri_shape: Tuple = (32, 32, 32, 12),   # reduced for testing
        seed: int = 42,
    ):
        super().__init__()
        self.num_subjects = num_subjects
        self.smri_shape = smri_shape
        self.fmri_shape = fmri_shape
        self.dmri_shape = dmri_shape
        np.random.seed(seed)

        self.data, self.labels = self._generate()
        logger.info(
            f"Generated {num_subjects} synthetic subjects | "
            f"Class distribution: {np.bincount(self.labels)}"
        )

    def _generate(self):
        """Generate class-conditioned synthetic neuroimaging data."""
        data = []
        labels = []

        subjects_per_class = self.num_subjects // NUM_CLASSES

        for class_idx in range(NUM_CLASSES):
            for _ in range(subjects_per_class):
                # Class-dependent signal strength (AD has more atrophy)
                signal_scale = 1.0 - class_idx * 0.1

                # sMRI: simulate cortical thickness / gray matter density
                smri = np.random.randn(*self.smri_shape) * signal_scale
                smri += self._simulate_atrophy_pattern(class_idx, self.smri_shape)

                # rs-fMRI: simulate functional connectivity patterns
                fmri = np.random.randn(*self.fmri_shape) * 0.5
                fmri[:, :, :, :] += self._simulate_fmri_pattern(class_idx, self.fmri_shape)

                # dMRI: simulate white matter integrity (FA maps)
                dmri = np.abs(np.random.randn(*self.dmri_shape)) * signal_scale
                dmri[:, :, :, :] *= self._simulate_dmri_pattern(class_idx, self.dmri_shape)

                subject = {
                    "sMRI":    smri.astype(np.float32),
                    "rs-fMRI": fmri.astype(np.float32),
                    "dMRI":    dmri.astype(np.float32),
                }
                data.append(subject)
                labels.append(class_idx)

        return data, np.array(labels)

    def _simulate_atrophy_pattern(self, class_idx: int, shape: tuple) -> np.ndarray:
        """Simulate hippocampal atrophy pattern — increases with AD severity."""
        pattern = np.zeros(shape)
        cx, cy, cz = shape[0] // 2, shape[1] // 2, shape[2] // 2
        r = max(shape) // 4

        # Hippocampal region (center-bottom)
        y_start = cy - r // 2
        y_end = cy + r // 2
        x_start = cx - r
        x_end = cx + r
        z_start = cz - r // 4
        z_end = cz + r // 4

        # Atrophy reduces signal in hippocampus
        atrophy_strength = class_idx * 0.3
        pattern[x_start:x_end, y_start:y_end, z_start:z_end] = -atrophy_strength
        return pattern

    def _simulate_fmri_pattern(self, class_idx: int, shape: tuple) -> np.ndarray:
        """Simulate reduced default-mode network activity."""
        pattern = np.zeros(shape)
        # Reduced temporal coherence with AD severity
        for t in range(shape[-1]):
            freq = (class_idx + 1) * 0.1
            pattern[:, :, :, t] = np.sin(freq * t) * (1.0 - class_idx * 0.15)
        return pattern

    def _simulate_dmri_pattern(self, class_idx: int, shape: tuple) -> np.ndarray:
        """Simulate reduced fractional anisotropy in white matter."""
        fa_baseline = 0.8 - class_idx * 0.1
        pattern = np.ones(shape) * fa_baseline
        return pattern

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        subject = self.data[idx]
        # Add channel/temporal dimension as needed
        smri = torch.from_numpy(subject["sMRI"]).unsqueeze(0)      # (1, H, W, D)
        fmri = torch.from_numpy(subject["rs-fMRI"]).permute(3, 0, 1, 2)  # (T, H, W, D)
        dmri = torch.from_numpy(subject["dMRI"]).permute(3, 0, 1, 2)     # (G, H, W, D)

        inputs = {
            "sMRI":    smri,
            "rs-fMRI": fmri,
            "dMRI":    dmri,
        }
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return inputs, label


def get_dataloaders(
    num_subjects: int = 200,
    batch_size: int = 4,
    train_split: float = 0.7,
    val_split: float = 0.15,
    num_workers: int = 0,
    seed: int = 42,
):
    """
    Create train/val/test DataLoaders from synthetic data.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    dataset = SyntheticNeuroimagingDataset(num_subjects=num_subjects, seed=seed)

    n_total = len(dataset)
    n_train = int(n_total * train_split)
    n_val = int(n_total * val_split)
    n_test = n_total - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test], generator=generator
    )

    def make_loader(ds, shuffle):
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=_collate_fn,
        )

    return make_loader(train_ds, True), make_loader(val_ds, False), make_loader(test_ds, False)


def _collate_fn(batch):
    """Custom collate: stack dict inputs + labels."""
    inputs_list, labels_list = zip(*batch)
    modalities = list(inputs_list[0].keys())
    inputs = {m: torch.stack([inp[m] for inp in inputs_list]) for m in modalities}
    labels = torch.stack(labels_list)
    return inputs, labels


def split_for_federated(
    num_subjects: int = 400,
    num_clients: int = 4,
    batch_size: int = 4,
    iid: bool = True,
    seed: int = 42,
):
    """
    Split dataset across N federated clients.

    Args:
        num_subjects: total subjects
        num_clients:  number of hospital clients
        batch_size:   batch size per client
        iid:          if True, uniform split; if False, non-IID by class
    Returns:
        list of (train_loader, val_loader) per client
    """
    dataset = SyntheticNeuroimagingDataset(num_subjects=num_subjects, seed=seed)
    n = len(dataset)

    if iid:
        # Equal random splits
        sizes = [n // num_clients] * num_clients
        sizes[-1] += n - sum(sizes)
        splits = random_split(dataset, sizes, generator=torch.Generator().manual_seed(seed))
    else:
        # Non-IID: each client gets predominantly one class
        class_indices = [[] for _ in range(NUM_CLASSES)]
        for idx in range(n):
            label = dataset.labels[idx]
            class_indices[label].append(idx)

        client_indices = [[] for _ in range(num_clients)]
        for c, indices in enumerate(class_indices):
            primary_client = c % num_clients
            secondary_client = (c + 1) % num_clients
            split = int(len(indices) * 0.8)
            client_indices[primary_client].extend(indices[:split])
            client_indices[secondary_client].extend(indices[split:])

        from torch.utils.data import Subset
        splits = [Subset(dataset, idxs) for idxs in client_indices]

    client_loaders = []
    for split in splits:
        n_split = len(split)
        n_val = max(1, int(n_split * 0.15))
        n_train = n_split - n_val
        train_ds, val_ds = random_split(
            split, [n_train, n_val], generator=torch.Generator().manual_seed(seed)
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate_fn)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_fn)
        client_loaders.append((train_loader, val_loader))

    logger.info(f"Split {n} subjects across {num_clients} clients (IID={iid})")
    return client_loaders


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic neuroimaging data")
    parser.add_argument("--num_subjects", type=int, default=200)
    parser.add_argument("--output_dir", type=str, default="data/synthetic/")
    args = parser.parse_args()

    train_loader, val_loader, test_loader = get_dataloaders(
        num_subjects=args.num_subjects, batch_size=4
    )
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    print(f"Test batches:  {len(test_loader)}")

    # Peek at one batch
    batch_inputs, batch_labels = next(iter(train_loader))
    for m, t in batch_inputs.items():
        print(f"  {m}: {t.shape}")
    print(f"  Labels: {batch_labels}")
