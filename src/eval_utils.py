"""
src/eval_utils.py
-----------------
Full evaluation utilities for binary and multiclass models.

Computes and saves:
  - Training / validation / test metrics  (JSON)
  - Confusion matrix                       (PNG)
  - ROC curve                              (PNG)
  - Training curves (loss / acc / AUC)    (PNG)
  - Ensemble probability combination
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import torch
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report,
)
from sklearn.preprocessing import label_binarize

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ─────────────────────────────────────────────────────────────
#  INFERENCE  (collect raw probabilities)
# ─────────────────────────────────────────────────────────────

def get_binary_probs(model, loader, device):
    """
    Run binary model inference.
    Returns: (labels np.array, probs np.array)
    """
    model.eval()
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="  infer", leave=False):
            imgs   = imgs.to(device)
            logits = model(imgs).squeeze(1)
            probs  = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_probs)


def get_multiclass_probs(model, loader, device):
    """
    Run multiclass model inference.
    Returns: (labels np.array shape(N,), probs np.array shape(N,C))
    """
    model.eval()
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="  infer", leave=False):
            imgs   = imgs.to(device)
            logits = model(imgs)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    return np.array(all_labels, dtype=int), np.array(all_probs)


# ─────────────────────────────────────────────────────────────
#  THRESHOLD SELECTION  (Youden Index on validation set)
# ─────────────────────────────────────────────────────────────

def find_optimal_threshold(val_labels, val_probs):
    """
    Select classification threshold using the Youden Index on the validation set.
    Youden J = Sensitivity + Specificity - 1 = TPR - FPR
    The threshold that maximises J is chosen.
    """
    fpr, tpr, thresholds = roc_curve(val_labels, val_probs)
    youden = tpr - fpr
    best_idx = np.argmax(youden)
    return float(thresholds[best_idx])


# ─────────────────────────────────────────────────────────────
#  BINARY METRICS
# ─────────────────────────────────────────────────────────────

def compute_binary_metrics(labels, probs, threshold: float, split_tag: str = ""):
    """
    Compute full binary classification metrics.
    split_tag: 'train' / 'val' / 'test' — only used for print output.
    """
    preds = (probs >= threshold).astype(int)
    cm    = confusion_matrix(labels, preds)

    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn + 1e-9)
    specificity = tn / (tn + fp + 1e-9)

    metrics = {
        "split":       split_tag,
        "threshold":   round(threshold, 4),
        "accuracy":    round(accuracy_score(labels, preds), 4),
        "auc":         round(roc_auc_score(labels, probs), 4),
        "precision":   round(precision_score(labels, preds, zero_division=0), 4),
        "recall":      round(recall_score(labels, preds, zero_division=0), 4),
        "f1":          round(f1_score(labels, preds, zero_division=0), 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }
    return metrics, cm


def compute_multiclass_metrics(labels, probs, split_tag: str = ""):
    """
    Compute full multiclass metrics.
    probs: shape (N, C)
    """
    preds      = np.argmax(probs, axis=1)
    num_classes = probs.shape[1]
    y_bin      = label_binarize(labels, classes=list(range(num_classes)))

    try:
        auc = roc_auc_score(y_bin, probs, multi_class="ovr", average="macro")
    except Exception:
        auc = 0.0

    metrics = {
        "split":      split_tag,
        "accuracy":   round(accuracy_score(labels, preds), 4),
        "macro_auc":  round(auc, 4),
        "macro_precision": round(precision_score(labels, preds, average="macro",
                                                  zero_division=0), 4),
        "macro_recall":    round(recall_score(labels, preds, average="macro",
                                              zero_division=0), 4),
        "macro_f1":        round(f1_score(labels, preds, average="macro",
                                          zero_division=0), 4),
        "per_class_report": classification_report(
            labels, preds,
            target_names=[config.MULTICLASS_NAMES[i] for i in range(num_classes)],
            output_dict=True, zero_division=0
        ),
    }
    cm = confusion_matrix(labels, preds)
    return metrics, cm


# ─────────────────────────────────────────────────────────────
#  ENSEMBLE
# ─────────────────────────────────────────────────────────────

def soft_ensemble(probs_list: list) -> np.ndarray:
    """
    Average probability ensemble over N models.
    probs_list: list of np.array (N,) for binary or (N, C) for multiclass.
    """
    return np.mean(np.stack(probs_list, axis=0), axis=0)


# ─────────────────────────────────────────────────────────────
#  PLOTTING
# ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual",    fontsize=12)
    ax.set_title(title,        fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc_curve(labels, probs, auc_val, save_path, title="ROC Curve"):
    fpr, tpr, _ = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc_val:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_multiclass_roc(labels, probs, class_names, save_path,
                        title="Multiclass ROC (OvR)"):
    from sklearn.preprocessing import label_binarize
    num_classes = len(class_names)
    y_bin = label_binarize(labels, classes=list(range(num_classes)))

    fig, ax = plt.subplots(figsize=(7, 6))
    colours = plt.cm.tab10.colors

    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        try:
            auc = roc_auc_score(y_bin[:, i], probs[:, i])
        except Exception:
            auc = 0.0
        ax.plot(fpr, tpr, lw=2, color=colours[i], label=f"{name} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10, loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_training_curves(history: list, save_dir: str, model_name: str):
    """
    Plot loss / accuracy / AUC curves from per-epoch training history.
    Phases are visually separated.
    """
    epochs    = [r["epoch"]      for r in history]
    tr_loss   = [r["train_loss"] for r in history]
    vl_loss   = [r["val_loss"]   for r in history]
    tr_acc    = [r["train_acc"]  for r in history]
    vl_acc    = [r["val_acc"]    for r in history]
    tr_auc    = [r["train_auc"]  for r in history]
    vl_auc    = [r["val_auc"]    for r in history]
    phases    = [r["phase"]      for r in history]

    # Epoch axis (global sequence)
    x = list(range(1, len(history) + 1))
    phase_change = next((i for i, p in enumerate(phases) if p == 2), None)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"{model_name} — Training Curves", fontsize=14)

    for ax, (tr, vl, ylabel, title) in zip(axes, [
        (tr_loss, vl_loss, "Loss",     "Loss"),
        (tr_acc,  vl_acc,  "Accuracy", "Accuracy"),
        (tr_auc,  vl_auc,  "AUC",      "AUC (ROC)"),
    ]):
        ax.plot(x, tr, label="Train")
        ax.plot(x, vl, label="Val")
        if phase_change:
            ax.axvline(phase_change + 0.5, color="gray",
                       linestyle="--", label="Phase 2 start")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{model_name}_training_curves.png"), dpi=150)
    plt.close()


# ─────────────────────────────────────────────────────────────
#  FULL BINARY EVALUATION  (one call to save everything)
# ─────────────────────────────────────────────────────────────

def full_binary_evaluation(
    eff_model,
    dense_model,
    train_loader,
    val_loader,
    test_loader,
    save_dir:     str,
    tag:          str,          # e.g. "full_image_split_80_20"
    device,
):
    """
    Run complete evaluation for a (preproc, split) combination:
      1. Collect probs for EfficientNet, DenseNet, and Ensemble
      2. Find optimal threshold on validation set
      3. Compute train / val / test metrics for all 3 models
      4. Save metrics JSON, confusion matrices, ROC curves
    """
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n  Collecting probabilities: {tag}")

    tr_lbl,   tr_eff   = get_binary_probs(eff_model,   train_loader, device)
    _,        tr_den   = get_binary_probs(dense_model, train_loader, device)
    val_lbl,  val_eff  = get_binary_probs(eff_model,   val_loader,   device)
    _,        val_den  = get_binary_probs(dense_model, val_loader,   device)
    test_lbl, test_eff = get_binary_probs(eff_model,   test_loader,  device)
    _,        test_den = get_binary_probs(dense_model, test_loader,  device)

    tr_ens   = soft_ensemble([tr_eff,   tr_den])
    val_ens  = soft_ensemble([val_eff,  val_den])
    test_ens = soft_ensemble([test_eff, test_den])

    # Threshold on validation ensemble
    threshold = find_optimal_threshold(val_lbl, val_ens)
    print(f"  Optimal threshold (Youden): {threshold:.4f}")

    all_metrics = {}

    for model_key, (tr_p, val_p, test_p) in {
        "efficientnet": (tr_eff,  val_eff,  test_eff),
        "densenet":     (tr_den,  val_den,  test_den),
        "ensemble":     (tr_ens,  val_ens,  test_ens),
    }.items():
        m_train, cm_train = compute_binary_metrics(tr_lbl,   tr_p,   threshold, "train")
        m_val,   cm_val   = compute_binary_metrics(val_lbl,  val_p,  threshold, "val")
        m_test,  cm_test  = compute_binary_metrics(test_lbl, test_p, threshold, "test")

        all_metrics[model_key] = {
            "threshold": threshold,
            "train": m_train,
            "val":   m_val,
            "test":  m_test,
        }

        # Save plots for ensemble only (the final model)
        if model_key == "ensemble":
            plot_confusion_matrix(
                cm_test,
                class_names=["Benign", "Malignant"],
                save_path=os.path.join(save_dir, "ensemble_confusion_matrix_test.png"),
                title=f"Ensemble — Test CM ({tag})"
            )
            plot_confusion_matrix(
                cm_val,
                class_names=["Benign", "Malignant"],
                save_path=os.path.join(save_dir, "ensemble_confusion_matrix_val.png"),
                title=f"Ensemble — Val CM ({tag})"
            )
            plot_roc_curve(
                test_lbl, test_p, m_test["auc"],
                save_path=os.path.join(save_dir, "ensemble_roc_test.png"),
                title=f"Ensemble ROC — Test ({tag})"
            )
            plot_roc_curve(
                val_lbl, val_p, m_val["auc"],
                save_path=os.path.join(save_dir, "ensemble_roc_val.png"),
                title=f"Ensemble ROC — Val ({tag})"
            )

    # Save full metrics JSON
    metrics_path = os.path.join(save_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"  Metrics saved → {metrics_path}")
    print(f"  Ensemble Test  Acc={all_metrics['ensemble']['test']['accuracy']:.4f}  "
          f"AUC={all_metrics['ensemble']['test']['auc']:.4f}  "
          f"F1={all_metrics['ensemble']['test']['f1']:.4f}")

    return all_metrics, threshold
