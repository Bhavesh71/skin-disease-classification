"""
src/xgboost_utils.py
--------------------
CNN feature extraction and XGBoost hybrid pipeline.

Process:
  1. Extract features from EfficientNet and DenseNet (feature-extractor mode)
  2. Concatenate: [eff_features | dense_features]
  3. Train XGBoost classifier
  4. Evaluate: train / val / test with full metrics
  5. Save model, metrics, plots
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import torch
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve,
)

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ─────────────────────────────────────────────────────────────
#  FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────

def extract_features(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """
    Pass images through model and collect feature vectors.
    The model's classifier should be replaced with nn.Identity() before calling.
    Returns: (features np.array shape(N,D), labels np.array shape(N,))
    """
    model.eval()
    features_list = []
    labels_list   = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="  extract", leave=False):
            imgs  = imgs.to(device)
            feats = model(imgs)
            features_list.append(feats.cpu().numpy())
            labels_list.extend(labels.numpy())

    return np.vstack(features_list), np.array(labels_list)


def extract_concat_features(eff_model, dense_model,
                             train_loader, val_loader, test_loader,
                             device):
    """
    Extract and concatenate EfficientNet + DenseNet features
    for train / val / test splits.

    Returns:
      X_train, y_train, X_val, y_val, X_test, y_test
      Feature dim = 1280 (eff) + 1024 (dense) = 2304
    """
    print("  Extracting EfficientNet features …")
    X_tr_e, y_tr  = extract_features(eff_model, train_loader, device)
    X_vl_e, y_vl  = extract_features(eff_model, val_loader,   device)
    X_te_e, y_te  = extract_features(eff_model, test_loader,  device)

    print("  Extracting DenseNet features …")
    X_tr_d, _     = extract_features(dense_model, train_loader, device)
    X_vl_d, _     = extract_features(dense_model, val_loader,   device)
    X_te_d, _     = extract_features(dense_model, test_loader,  device)

    X_train = np.hstack([X_tr_e, X_tr_d])
    X_val   = np.hstack([X_vl_e, X_vl_d])
    X_test  = np.hstack([X_te_e, X_te_d])

    print(f"  Feature shapes — Train:{X_train.shape}  Val:{X_val.shape}  Test:{X_test.shape}")
    return X_train, y_tr, X_val, y_vl, X_test, y_te


# ─────────────────────────────────────────────────────────────
#  XGBOOST TRAINING + EVALUATION
# ─────────────────────────────────────────────────────────────

def train_xgboost(X_train, y_train, X_val, y_val, params: dict = None):
    """
    Train XGBoost classifier with early stopping on validation set.
    Returns fitted model.
    """
    if params is None:
        params = config.XGB_PARAMS.copy()

    # Pop eval_metric for separate handling
    eval_metric = params.pop("eval_metric", "logloss")
    use_label_encoder = params.pop("use_label_encoder", False)

    model = xgb.XGBClassifier(
        **params,
        eval_metric=eval_metric,
        use_label_encoder=use_label_encoder,
        early_stopping_rounds=20,
        verbosity=1,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )
    return model


def evaluate_xgboost(model, X, y, threshold: float, split_tag: str = ""):
    """
    Evaluate XGBoost on a split.
    Returns (metrics dict, confusion matrix np.array)
    """
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    cm    = confusion_matrix(y, preds)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "split":       split_tag,
        "threshold":   round(threshold, 4),
        "accuracy":    round(accuracy_score(y, preds), 4),
        "auc":         round(roc_auc_score(y, probs), 4),
        "precision":   round(precision_score(y, preds, zero_division=0), 4),
        "recall":      round(recall_score(y, preds, zero_division=0), 4),
        "f1":          round(f1_score(y, preds, zero_division=0), 4),
        "sensitivity": round(tp / (tp + fn + 1e-9), 4),
        "specificity": round(tn / (tn + fp + 1e-9), 4),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }
    return metrics, cm, probs


def run_xgboost_pipeline(
    eff_ckpt:   str,
    dense_ckpt: str,
    train_loader,
    val_loader,
    test_loader,
    save_dir:   str,
    tag:        str,
    device,
):
    """
    Full XGBoost pipeline for one (preproc, split) combination.

    Steps:
      1. Load feature extractors
      2. Extract concatenated features
      3. Train XGBoost
      4. Threshold via Youden on validation
      5. Evaluate train / val / test
      6. Save model, metrics, plots

    Returns dict of all_metrics.
    """
    import joblib
    from sklearn.metrics import roc_curve
    from src.models import EfficientNetFeatureExtractor, DenseNetFeatureExtractor

    os.makedirs(save_dir, exist_ok=True)

    # ── Load feature extractors ──────────────────────────────
    print(f"\n  Loading feature extractors: {tag}")
    eff_feat   = EfficientNetFeatureExtractor(eff_ckpt, device).to(device)
    dense_feat = DenseNetFeatureExtractor(dense_ckpt, device).to(device)

    # ── Extract features ─────────────────────────────────────
    X_tr, y_tr, X_vl, y_vl, X_te, y_te = extract_concat_features(
        eff_feat, dense_feat, train_loader, val_loader, test_loader, device
    )

    # ── Train XGBoost ────────────────────────────────────────
    print("  Training XGBoost …")
    xgb_model = train_xgboost(X_tr, y_tr, X_vl, y_vl)

    # ── Find threshold ───────────────────────────────────────
    val_probs = xgb_model.predict_proba(X_vl)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_vl, val_probs)
    youden    = tpr - fpr
    threshold = float(thresholds[np.argmax(youden)])
    print(f"  Optimal threshold: {threshold:.4f}")

    # ── Evaluate ─────────────────────────────────────────────
    m_tr, cm_tr, pr_tr = evaluate_xgboost(xgb_model, X_tr, y_tr, threshold, "train")
    m_vl, cm_vl, pr_vl = evaluate_xgboost(xgb_model, X_vl, y_vl, threshold, "val")
    m_te, cm_te, pr_te = evaluate_xgboost(xgb_model, X_te, y_te, threshold, "test")

    all_metrics = {
        "tag":       tag,
        "threshold": threshold,
        "train":     m_tr,
        "val":       m_vl,
        "test":      m_te,
    }

    # ── Save ─────────────────────────────────────────────────
    # Metrics JSON
    with open(os.path.join(save_dir, "xgboost_metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)

    # XGBoost model
    joblib.dump(xgb_model, os.path.join(save_dir, "xgboost_model.pkl"))

    # Confusion matrices
    for cm, split in [(cm_tr, "train"), (cm_vl, "val"), (cm_te, "test")]:
        _plot_cm(cm, save_dir, f"xgb_cm_{split}.png",
                 f"XGBoost CM — {split} ({tag})")

    # ROC curves
    for lbl, prob, split in [
        (y_tr, pr_tr, "train"), (y_vl, pr_vl, "val"), (y_te, pr_te, "test")
    ]:
        _plot_roc(lbl, prob, save_dir, f"xgb_roc_{split}.png",
                  f"XGBoost ROC — {split} ({tag})")

    print(f"\n  XGBoost Results ({tag}):")
    print(f"    Train  Acc={m_tr['accuracy']:.4f} AUC={m_tr['auc']:.4f} F1={m_tr['f1']:.4f}")
    print(f"    Val    Acc={m_vl['accuracy']:.4f} AUC={m_vl['auc']:.4f} F1={m_vl['f1']:.4f}")
    print(f"    Test   Acc={m_te['accuracy']:.4f} AUC={m_te['auc']:.4f} F1={m_te['f1']:.4f}")

    return all_metrics


# ─────────────────────────────────────────────────────────────
#  PLOT HELPERS
# ─────────────────────────────────────────────────────────────

def _plot_cm(cm, save_dir, fname, title):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Benign", "Malignant"],
                yticklabels=["Benign", "Malignant"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, fname), dpi=150)
    plt.close()


def _plot_roc(labels, probs, save_dir, fname, title):
    fpr, tpr, _ = roc_curve(labels, probs)
    auc_val     = roc_auc_score(labels, probs)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc_val:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, fname), dpi=150)
    plt.close()
