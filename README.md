# Secure Federated Multimodal Learning with Attention-Weighted Transformers and Homomorphic Encryption

> **Privacy-Preserving Neuroimaging Analysis for Alzheimer's Disease Detection**

## Abstract

This repository implements the **Federated Multimodal Transformer (FMT)** architecture for privacy-preserving Alzheimer's Disease (AD) prediction using multimodal neuroimaging data (sMRI, rs-fMRI, dMRI). The framework integrates:

- **Attention-Weighted Multimodal Fusion** across sMRI, rs-fMRI, and dMRI modalities
- **Homomorphic Encryption (HE)** for secure federated model aggregation
- **LIME & SHAP** explainability for clinical interpretability
- **Federated Learning** across distributed hospital nodes

**Key Results:** 92.80% accuracy, AUC 0.964 — surpassing FedHealthNet, MMFL, and MedFuseFL by up to 7.4% in accuracy.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    FMT Architecture                       │
│                                                           │
│  sMRI ──► Transformer Encoder ──┐                        │
│  rs-fMRI ► Transformer Encoder ──► Attention Fusion      │
│  dMRI ──► Transformer Encoder ──┘       │                │
│                                         ▼                │
│                              Shared Transformer Layers   │
│                                         │                │
│                                         ▼                │
│                              Prediction Head (Softmax)   │
└─────────────────────────────────────────────────────────┘

Federated Setup:
Hospital 1 ──┐
Hospital 2 ──┼──► Global Model (HE-encrypted aggregation)
Hospital N ──┘
```

---

## Repository Structure

```
fmt_project/
├── models/
│   ├── transformer_encoder.py      # Modality-specific transformer encoder
│   ├── multimodal_transformer.py   # Full FMT model (Algorithm 1)
│   └── attention_fusion.py         # Attention-weighted fusion module
├── federated/
│   ├── client.py                   # Local training (Algorithm 2)
│   ├── server.py                   # Global aggregation (Algorithm 3)
│   └── federated_learning.py       # FL orchestration
├── encryption/
│   ├── homomorphic.py              # HE encryption/decryption utilities
│   └── secure_aggregation.py       # Secure model aggregation
├── explainability/
│   ├── lime_explainer.py           # LIME local explanations
│   ├── shap_explainer.py           # SHAP global feature importance
│   └── visualizer.py               # Visualization utilities (Algorithm 4)
├── data/
│   ├── dataset.py                  # Dataset loaders for ADNI/OASIS
│   ├── preprocessing.py            # Normalization and encoding
│   └── synthetic_data.py           # Synthetic data generator for testing
├── utils/
│   ├── metrics.py                  # Evaluation metrics (ACC, AUC, F1)
│   ├── losses.py                   # Classification + reconstruction + reg loss
│   └── logger.py                   # Training logger
├── configs/
│   └── config.yaml                 # Hyperparameters and settings
├── scripts/
│   ├── train_centralized.py        # Centralized training baseline
│   ├── train_federated.py          # Federated training script
│   └── evaluate.py                 # Model evaluation + XAI
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/your-username/fmt-neuroimaging.git
cd fmt-neuroimaging
pip install -r requirements.txt
```

---

## Quick Start

### 1. Centralized Training (Baseline)
```bash
python scripts/train_centralized.py --config configs/config.yaml
```

### 2. Federated Training with HE
```bash
python scripts/train_federated.py \
    --config configs/config.yaml \
    --num_clients 4 \
    --rounds 50 \
    --he_enabled True
```

### 3. Evaluate + Explainability
```bash
python scripts/evaluate.py \
    --model_path checkpoints/fmt_best.pt \
    --xai lime shap \
    --visualize True
```

---

## Datasets

The framework supports:
- **ADNI** (Alzheimer's Disease Neuroimaging Initiative): [adni.loni.usc.edu](http://adni.loni.usc.edu)
- **OASIS-3**: [oasis-brains.org](https://www.oasis-brains.org/)

For testing without access to real data, use the synthetic data generator:
```bash
python data/synthetic_data.py --num_subjects 200 --output_dir data/synthetic/
```

---

## Results

| Model        | Accuracy | AUC   | F1    | Sensitivity | Specificity |
|-------------|----------|-------|-------|-------------|-------------|
| FedHealthNet | 85.4%   | 0.910 | 0.842 | 0.831       | 0.876       |
| MMFL         | 86.7%   | 0.918 | 0.858 | 0.849       | 0.885       |
| MedFuseFL    | 87.2%   | 0.921 | 0.863 | 0.855       | 0.889       |
| **FMT (Ours)**| **92.80%**| **0.964**| **0.921**| **0.918**| **0.938**|

---

## Citation

```bibtex
@article{fmt2024,
  title={Secure Federated Multimodal Learning with Attention-Weighted Transformers 
         and Homomorphic Encryption for Privacy-Preserving Neuroimaging Analysis},
  journal={...},
  year={2024}
}
```

---

## License
MIT License — see [LICENSE](LICENSE) for details.
