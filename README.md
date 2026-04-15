# Skin Disease Detection & Classification

A two-stage explainable deep learning pipeline for skin lesion analysis, trained on the **ISIC 2019** dataset and validated on real dermoscopic images collected from hospital settings.

---

## Overview

The pipeline operates in two sequential stages:

**Stage 1 — Binary Classification (Malignant vs. Benign)**
An ensemble of EfficientNet-B0 and DenseNet-121 classifies a lesion as malignant or benign. A CNN+XGBoost hybrid variant is also benchmarked alongside the deep ensemble.

**Stage 2 — Malignant Sub-type Classification (MEL / BCC / SCC / AK)**
Triggered only for images predicted as malignant. A ViT-B/16 + EfficientNet-B0 hybrid fuses global transformer features with local CNN features for fine-grained sub-type identification.

**Stage 3 — Explainability (XAI)**
Grad-CAM heatmaps and ViT attention maps highlight discriminative regions, making model decisions interpretable for clinical use.

---

## Results

### Binary Classification (Best Config: Full Image, 70/30 Split)

| Model         | AUC        | Accuracy   | F1         |
| ------------- | ---------- | ---------- | ---------- |
| **Ensemble**  | **0.8907** | **80.07%** | **0.7992** |
| CNN + XGBoost | **0.8891** | **80.57%** | **0.7974** |

### Malignant Sub-type Classification (ViT-B/16 + EfficientNet-B0 Hybrid)

| Split | Accuracy | Macro AUC | Macro F1 |
| ----- | -------- | --------- | -------- |
| Train | 94.85%   | 0.9973    | 0.9203   |
| Val   | 83.73%   | 0.9539    | 0.7477   |
| Test  | 76.35%   | 0.9026    | 0.6543   |

---

## Model Architectures

### Binary Ensemble

- **EfficientNet-B0** — pretrained ImageNet → linear head → BCEWithLogitsLoss
- **DenseNet-121** — same setup
- **Ensemble** — soft probability average: `P = (P_eff + P_dense) / 2`
- **Threshold** — Youden Index optimized on validation set

### ViT + CNN Hybrid (Multiclass)

- **ViT-B/16** (via `timm`) — 768-d CLS token features
- **EfficientNet-B0** — 1280-d backbone features (no head)
- **Fusion** — `concat(768, 1280) → Dropout(0.4) → Linear(2048→512) → ReLU → Dropout(0.3) → Linear(512→4)`
- CNN branch initialized from the best binary EfficientNet checkpoint

---

## Preprocessing Pipelines

Two pipelines are benchmarked across all configurations:

| Pipeline    | Steps                                                             |
| ----------- | ----------------------------------------------------------------- |
| Full Image  | Hair removal → CLAHE (clip=2.0) → Resize+Pad (224×224)            |
| Lesion Only | Hair removal → Otsu threshold mask → CLAHE → Resize+Pad (224×224) |

Hair removal uses morphological black-hat filtering with randomized kernel sizes (13/15/17 px).

---

## Experimental Configurations

All binary models are trained and evaluated across:

- **2 preprocessing pipelines** × **3 train/val splits** (70/30, 80/20, 90/10) = **6 configurations**

---

## Evaluation Metrics

Accuracy, AUROC, Precision, Recall (Sensitivity), F1-score, Specificity, Confusion Matrix — reported across train, validation, and test splits for all models.

---

## Explainability

| Method             | Applied To                                              |
| ------------------ | ------------------------------------------------------- |
| Grad-CAM           | Binary (EfficientNet, DenseNet) + Multiclass CNN branch |
| ViT Attention Maps | Multiclass ViT branch (per class: MEL, BCC, SCC, AK)    |

---

## Project Structure

```
skin_cancer_project/
├── config.py                        ← Paths and hyperparameters
├── requirements.txt
├── src/
│   ├── preprocessing.py             ← Hair removal, CLAHE, masking, resize
│   ├── dataset.py                   ← PyTorch Dataset and DataLoader
│   ├── models.py                    ← EfficientNet, DenseNet, ViT+CNN Hybrid
│   ├── train_utils.py               ← Training loops, early stopping
│   ├── eval_utils.py                ← Metrics, ROC, confusion matrix
│   ├── xgboost_utils.py             ← CNN feature extraction + XGBoost
│   └── xai_utils.py                 ← Grad-CAM and ViT attention maps
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_binary_training.ipynb
│   ├── 04_binary_evaluation.ipynb
│   ├── 05_xgboost_hybrid.ipynb
│   ├── 06_results_analysis.ipynb
│   ├── 07_multiclass_training.ipynb
│   └── 08_xai.ipynb
├── results/
│   ├── binary/
│   ├── xgboost/
│   └── multiclass/
└── xai/
    ├── binary/
    └── multiclass/
        ├── gradcam/
        └── attention_maps/
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/skin-disease-classification.git
cd skin-disease-classification
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install timm   # required for ViT (notebook 07)
```

### 3. Place the dataset

Download [ISIC 2019](https://challenge.isic-archive.com/data/) and place it under `data/raw/`:

```
data/raw/
├── ISIC_2019_Training_Input/
├── ISIC_2019_Test_Input/
├── ISIC_2019_Training_GroundTruth.csv
└── ISIC_2019_Test_GroundTruth.csv
```

### 4. Verify paths

Open `config.py` and confirm `PROJECT_ROOT` and `RAW_DATA_ROOT` are correct.

### 5. Run notebooks in order

```
01 → 02 → 03 → 04 → 05 → 06 → 07 → 08
```

> **Note:** Notebook 02 (preprocessing) takes ~30–60 min on CPU but is resume-safe — already processed images are skipped. Notebook 03 is also resume-safe unless `FORCE_RETRAIN = True`.

---

## Dataset

[ISIC 2019 Challenge](https://challenge.isic-archive.com/data/) — 25,331 dermoscopic images across 8 diagnostic categories. This project uses the 4 malignant classes (MEL, BCC, SCC, AK) for sub-type classification and groups remaining classes as benign for binary detection.

---

## Tech Stack

`Python` · `PyTorch` · `timm` · `OpenCV` · `scikit-learn` · `XGBoost` · `Grad-CAM` · `Matplotlib`
