"""
config.py — Global configuration for ISIC 2019 Skin Cancer Classification Project
All paths, hyperparameters, and constants are defined here.
Edit ONLY the paths in the USER CONFIGURATION section below.
"""

import os

# ============================================================
#  USER CONFIGURATION — Edit these paths before running
# ============================================================

# Absolute path to the project root (where this file lives)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Path to the folder containing:
#   ISIC_2019_Training_Input/    ← folder of raw .jpg training images
#   ISIC_2019_Test_Input/        ← folder of raw .jpg test images
#   ISIC_2019_Training_GroundTruth.csv
#   ISIC_2019_Test_GroundTruth.csv
RAW_DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "raw")

# ============================================================
#  DERIVED PATHS — Do NOT edit below this line
# ============================================================

DATA_DIR         = os.path.join(PROJECT_ROOT, "data")
PREPROCESSED_DIR = os.path.join(DATA_DIR, "preprocessed")
SPLITS_DIR       = os.path.join(DATA_DIR, "splits")
MODELS_DIR       = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR      = os.path.join(PROJECT_ROOT, "results")
XAI_DIR          = os.path.join(PROJECT_ROOT, "xai")

# Raw input paths
TRAIN_IMG_DIR = os.path.join(RAW_DATA_ROOT, "ISIC_2019_Training_Input")
TEST_IMG_DIR  = os.path.join(RAW_DATA_ROOT, "ISIC_2019_Test_Input")
TRAIN_LABELS  = os.path.join(RAW_DATA_ROOT, "ISIC_2019_Training_GroundTruth.csv")
TEST_LABELS   = os.path.join(RAW_DATA_ROOT, "ISIC_2019_Test_GroundTruth.csv")

# Preprocessed image directories
PREPROC = {
    "full_image": {
        "train": os.path.join(PREPROCESSED_DIR, "full_image", "train"),
        "test":  os.path.join(PREPROCESSED_DIR, "full_image", "test"),
        "test_csv": os.path.join(PREPROCESSED_DIR, "full_image", "test_labels.csv"),
    },
    "lesion_only": {
        "train": os.path.join(PREPROCESSED_DIR, "lesion_only", "train"),
        "test":  os.path.join(PREPROCESSED_DIR, "lesion_only", "test"),
        "test_csv": os.path.join(PREPROCESSED_DIR, "lesion_only", "test_labels.csv"),
    },
}

# Multiclass-specific paths
MULTICLASS_DIR = os.path.join(DATA_DIR, "multiclass")
MULTICLASS_TRAIN_CSV = os.path.join(MULTICLASS_DIR, "train.csv")
MULTICLASS_VAL_CSV   = os.path.join(MULTICLASS_DIR, "val.csv")
MULTICLASS_TEST_CSV  = os.path.join(MULTICLASS_DIR, "test.csv")

# ============================================================
#  DATASET CONSTANTS
# ============================================================

SEED = 42

# Binary classification
MALIGNANT_COLS = ["MEL", "BCC", "SCC", "AK"]
BENIGN_COLS    = ["NV", "BKL", "DF", "VASC"]
BINARY_CLASS_NAMES = {0: "Benign", 1: "Malignant"}

# Multi-class (malignant subtypes only)
MULTICLASS_COLS  = ["MEL", "BCC", "SCC", "AK"]
MULTICLASS_NAMES = {0: "MEL", 1: "BCC", 2: "SCC", 3: "AK"}
NUM_CLASSES_MULTI = 4

# ============================================================
#  SPLITS
# ============================================================

SPLITS = ["split_70_30", "split_80_20", "split_90_10"]
SPLIT_RATIOS = {
    "split_70_30": 0.70,
    "split_80_20": 0.80,
    "split_90_10": 0.90,
}
PREPROC_TYPES = ["full_image", "lesion_only"]

# ============================================================
#  PREPROCESSING
# ============================================================

IMAGE_SIZE = 224

# ============================================================
#  TRAINING HYPERPARAMETERS
# ============================================================

BATCH_SIZE   = 32
LR_HEAD      = 1e-3   # Phase 1: train classifier head only
LR_FINETUNE  = 1e-4   # Phase 2: full model fine-tune
EPOCHS_HEAD  = 5      # Phase 1 epochs (frozen backbone)
EPOCHS_TOTAL = 30     # Total epochs per phase-2 run
PATIENCE     = 7      # Early stopping patience (based on val AUC)
NUM_WORKERS  = 4      # DataLoader workers — set to 0 if on Windows

# XGBoost
XGB_PARAMS = {
    "n_estimators":    400,
    "max_depth":       6,
    "learning_rate":   0.05,
    "subsample":       0.8,
    "colsample_bytree":0.8,
    "random_state":    SEED,
    "eval_metric":     "logloss",
    "use_label_encoder": False,
}

# ViT Hybrid (multiclass)
VIT_MODEL_NAME   = "vit_base_patch16_224"   # from timm
LR_VIT_HEAD      = 1e-3
LR_VIT_FINETUNE  = 5e-5
EPOCHS_VIT_HEAD  = 5
EPOCHS_VIT_TOTAL = 25
PATIENCE_VIT     = 7

# ImageNet normalisation (used by all CNN/ViT models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ============================================================
#  HELPER — create all output directories on import
# ============================================================

def _makedirs():
    dirs = [
        SPLITS_DIR, MULTICLASS_DIR,
        os.path.join(XAI_DIR, "binary"),
        os.path.join(XAI_DIR, "multiclass", "gradcam"),
        os.path.join(XAI_DIR, "multiclass", "attention_maps"),
    ]
    for preproc in PREPROC_TYPES:
        for split in SPLITS:
            dirs.append(os.path.join(SPLITS_DIR, split))
            dirs.append(os.path.join(MODELS_DIR, "binary", preproc, split))
            dirs.append(os.path.join(RESULTS_DIR, "binary", preproc, split))
            dirs.append(os.path.join(RESULTS_DIR, "xgboost", preproc, split))
        dirs.append(PREPROC["full_image"]["train"])
        dirs.append(PREPROC["full_image"]["test"])
        dirs.append(PREPROC["lesion_only"]["train"])
        dirs.append(PREPROC["lesion_only"]["test"])
    dirs.append(os.path.join(MODELS_DIR, "multiclass"))
    dirs.append(os.path.join(RESULTS_DIR, "multiclass"))
    for d in dirs:
        os.makedirs(d, exist_ok=True)

_makedirs()
