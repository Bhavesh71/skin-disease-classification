"""
src/train_utils.py
------------------
Training loop, validation, early stopping, per-epoch metric logging.

Supports:
  - Binary classification (BCEWithLogitsLoss)
  - Multiclass classification (CrossEntropyLoss)
  - 2-phase training (freeze backbone → unfreeze)
"""

import os
import json
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, accuracy_score

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ─────────────────────────────────────────────────────────────
#  LOSS FUNCTIONS
# ─────────────────────────────────────────────────────────────

def get_binary_loss(train_df=None):
    """
    BCEWithLogitsLoss with optional pos_weight to handle class imbalance.
    pos_weight = (#negatives / #positives) ensures the model doesn't ignore
    the minority malignant class.
    """
    if train_df is not None:
        n_pos = (train_df["binary_label"] == 1).sum()
        n_neg = (train_df["binary_label"] == 0).sum()
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    return nn.BCEWithLogitsLoss()


def get_multiclass_loss(train_df=None, num_classes: int = 4):
    """
    CrossEntropyLoss with optional class-frequency weighting.
    """
    if train_df is not None and "multi_label" in train_df.columns:
        counts = np.bincount(train_df["multi_label"], minlength=num_classes)
        weights = 1.0 / (counts + 1e-6)
        weights = weights / weights.sum()
        weight_tensor = torch.tensor(weights, dtype=torch.float32)
        return nn.CrossEntropyLoss(weight=weight_tensor)
    return nn.CrossEntropyLoss()


# ─────────────────────────────────────────────────────────────
#  ONE-EPOCH TRAIN
# ─────────────────────────────────────────────────────────────

def train_one_epoch_binary(model, loader, criterion, optimizer, device):
    """
    Single training epoch for binary classification.
    Returns: (avg_loss, accuracy, auc)
    """
    model.train()
    running_loss = 0.0
    all_labels   = []
    all_probs    = []

    for imgs, labels in tqdm(loader, desc="  train", leave=False):
        imgs   = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(imgs).squeeze(1)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = running_loss / len(loader)
    preds    = (np.array(all_probs) >= 0.5).astype(int)
    acc      = accuracy_score(all_labels, preds)
    auc      = roc_auc_score(all_labels, all_probs)
    return avg_loss, acc, auc


def train_one_epoch_multiclass(model, loader, criterion, optimizer, device,
                               scaler=None):
    """
    Single training epoch for multiclass classification.
    Returns: (avg_loss, accuracy, macro_auc)
    Uses AMP (automatic mixed precision) when scaler is provided.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import label_binarize

    use_amp = (scaler is not None) and (device.type == "cuda")

    model.train()
    running_loss = 0.0
    all_labels   = []
    all_probs    = []   # softmax probs, shape (N, C)

    num_classes = config.NUM_CLASSES_MULTI

    for imgs, labels in tqdm(loader, desc="  train", leave=False):
        imgs   = imgs.to(device)
        labels = labels.to(device).long()

        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(imgs)
            loss   = criterion(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        probs = torch.softmax(logits.float(), dim=1).detach().cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = running_loss / len(loader)
    preds    = np.argmax(all_probs, axis=1)
    acc      = accuracy_score(all_labels, preds)
    y_bin    = label_binarize(all_labels, classes=list(range(num_classes)))
    try:
        auc = roc_auc_score(y_bin, np.array(all_probs), multi_class="ovr",
                            average="macro")
    except Exception:
        auc = 0.0
    return avg_loss, acc, auc


# ─────────────────────────────────────────────────────────────
#  VALIDATION
# ─────────────────────────────────────────────────────────────

def validate_binary(model, loader, criterion, device):
    """
    Validate binary model.
    Returns: (avg_loss, accuracy, auc)
    """
    model.eval()
    running_loss = 0.0
    all_labels   = []
    all_probs    = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="  val  ", leave=False):
            imgs   = imgs.to(device)
            labels = labels.to(device)

            logits = model(imgs).squeeze(1)
            loss   = criterion(logits, labels)

            running_loss += loss.item()
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / len(loader)
    preds    = (np.array(all_probs) >= 0.5).astype(int)
    acc      = accuracy_score(all_labels, preds)
    auc      = roc_auc_score(all_labels, all_probs)
    return avg_loss, acc, auc


def validate_multiclass(model, loader, criterion, device):
    """
    Validate multiclass model.
    Returns: (avg_loss, accuracy, macro_auc)
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import label_binarize

    use_amp = device.type == "cuda"

    model.eval()
    running_loss = 0.0
    all_labels   = []
    all_probs    = []
    num_classes  = config.NUM_CLASSES_MULTI

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="  val  ", leave=False):
            imgs   = imgs.to(device)
            labels = labels.to(device).long()

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(imgs)
                loss   = criterion(logits, labels)

            running_loss += loss.item()
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / len(loader)
    preds    = np.argmax(all_probs, axis=1)
    acc      = accuracy_score(all_labels, preds)
    y_bin    = label_binarize(all_labels, classes=list(range(num_classes)))
    try:
        auc = roc_auc_score(y_bin, np.array(all_probs), multi_class="ovr",
                            average="macro")
    except Exception:
        auc = 0.0
    return avg_loss, acc, auc


# ─────────────────────────────────────────────────────────────
#  FULL TRAINING PIPELINE (2-phase)
# ─────────────────────────────────────────────────────────────

def train_binary_model(
    model,
    train_loader,
    val_loader,
    save_dir:     str,
    model_name:   str,
    train_df      = None,
    device        = None,
    lr_head:      float = None,
    lr_finetune:  float = None,
    epochs_head:  int   = None,
    epochs_total: int   = None,
    patience:     int   = None,
):
    """
    Full 2-phase binary training with early stopping.

    Phase 1: backbone frozen, head trained with lr_head (fast start)
    Phase 2: full model fine-tuned with lr_finetune (lower LR)

    Saves:
      {save_dir}/{model_name}_best.pth       ← best val-AUC checkpoint
      {save_dir}/{model_name}_final.pth      ← last epoch weights
      {save_dir}/{model_name}_history.json   ← per-epoch metrics
    """
    from src.models import freeze_backbone, unfreeze_all, get_trainable_params

    if device       is None: device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if lr_head      is None: lr_head      = config.LR_HEAD
    if lr_finetune  is None: lr_finetune  = config.LR_FINETUNE
    if epochs_head  is None: epochs_head  = config.EPOCHS_HEAD
    if epochs_total is None: epochs_total = config.EPOCHS_TOTAL
    if patience     is None: patience     = config.PATIENCE

    model.to(device)
    criterion = get_binary_loss(train_df)
    if hasattr(criterion, "pos_weight") and criterion.pos_weight is not None:
        criterion.pos_weight = criterion.pos_weight.to(device)

    os.makedirs(save_dir, exist_ok=True)
    best_path  = os.path.join(save_dir, f"{model_name}_best.pth")
    final_path = os.path.join(save_dir, f"{model_name}_final.pth")
    hist_path  = os.path.join(save_dir, f"{model_name}_history.json")

    history = []
    best_auc = 0.0
    counter  = 0

    # ── Phase 1: train head only ──────────────────────────────
    print(f"\n{'='*50}")
    print(f"  {model_name.upper()} — Phase 1: Head Training ({epochs_head} epochs)")
    print(f"{'='*50}")
    freeze_backbone(model)
    optimizer = optim.Adam(get_trainable_params(model), lr=lr_head)

    for epoch in range(1, epochs_head + 1):
        tr_loss, tr_acc, tr_auc = train_one_epoch_binary(model, train_loader,
                                                          criterion, optimizer, device)
        vl_loss, vl_acc, vl_auc = validate_binary(model, val_loader,
                                                   criterion, device)
        rec = {
            "phase": 1, "epoch": epoch,
            "train_loss": tr_loss, "train_acc": tr_acc, "train_auc": tr_auc,
            "val_loss":   vl_loss, "val_acc":   vl_acc, "val_auc":   vl_auc,
        }
        history.append(rec)
        print(f"  [P1 E{epoch:02d}] "
              f"TrLoss={tr_loss:.4f} TrAcc={tr_acc:.4f} TrAUC={tr_auc:.4f} | "
              f"VlLoss={vl_loss:.4f} VlAcc={vl_acc:.4f} VlAUC={vl_auc:.4f}")

        if vl_auc > best_auc:
            best_auc = vl_auc
            torch.save(model.state_dict(), best_path)
            print(f"    ✓ Best model saved (AUC={best_auc:.4f})")

    # ── Phase 2: fine-tune full model ─────────────────────────
    print(f"\n  {model_name.upper()} — Phase 2: Full Fine-tune (max {epochs_total} epochs)")
    unfreeze_all(model)
    optimizer = optim.Adam(model.parameters(), lr=lr_finetune)
    counter   = 0

    for epoch in range(1, epochs_total + 1):
        tr_loss, tr_acc, tr_auc = train_one_epoch_binary(model, train_loader,
                                                          criterion, optimizer, device)
        vl_loss, vl_acc, vl_auc = validate_binary(model, val_loader,
                                                   criterion, device)
        rec = {
            "phase": 2, "epoch": epoch,
            "train_loss": tr_loss, "train_acc": tr_acc, "train_auc": tr_auc,
            "val_loss":   vl_loss, "val_acc":   vl_acc, "val_auc":   vl_auc,
        }
        history.append(rec)
        print(f"  [P2 E{epoch:02d}] "
              f"TrLoss={tr_loss:.4f} TrAcc={tr_acc:.4f} TrAUC={tr_auc:.4f} | "
              f"VlLoss={vl_loss:.4f} VlAcc={vl_acc:.4f} VlAUC={vl_auc:.4f}")

        if vl_auc > best_auc:
            best_auc = vl_auc
            counter  = 0
            torch.save(model.state_dict(), best_path)
            print(f"    ✓ Best model saved (AUC={best_auc:.4f})")
        else:
            counter += 1
            if counter >= patience:
                print(f"  ⛔ Early stopping at epoch {epoch} (patience={patience})")
                break

    torch.save(model.state_dict(), final_path)
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n  Best Val AUC: {best_auc:.4f}")
    print(f"  Saved: {best_path}")
    print(f"  History: {hist_path}")
    return history, best_auc


def train_multiclass_model(
    model,
    train_loader,
    val_loader,
    save_dir:     str,
    model_name:   str = "vit_cnn_hybrid",
    train_df      = None,
    device        = None,
    lr_head:      float = None,
    lr_finetune:  float = None,
    epochs_head:  int   = None,
    epochs_total: int   = None,
    patience:     int   = None,
):
    """
    Full 2-phase multiclass training with early stopping.
    Mirrors train_binary_model but uses CrossEntropyLoss + softmax.
    """
    if device       is None: device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if lr_head      is None: lr_head      = config.LR_VIT_HEAD
    if lr_finetune  is None: lr_finetune  = config.LR_VIT_FINETUNE
    if epochs_head  is None: epochs_head  = config.EPOCHS_VIT_HEAD
    if epochs_total is None: epochs_total = config.EPOCHS_VIT_TOTAL
    if patience     is None: patience     = config.PATIENCE_VIT

    model.to(device)
    criterion = get_multiclass_loss(train_df)
    criterion = criterion.to(device) if hasattr(criterion, 'weight') and criterion.weight is not None else criterion

    # AMP scaler — halves VRAM usage on CUDA; no-op on CPU
    scaler = torch.amp.GradScaler() if device.type == "cuda" else None

    os.makedirs(save_dir, exist_ok=True)
    best_path  = os.path.join(save_dir, f"{model_name}_best.pth")
    final_path = os.path.join(save_dir, f"{model_name}_final.pth")
    hist_path  = os.path.join(save_dir, f"{model_name}_history.json")

    history = []
    best_auc = 0.0
    counter  = 0

    # Phase 1
    print(f"\n{'='*50}")
    print(f"  {model_name.upper()} — Phase 1: Head Training ({epochs_head} epochs)")
    print(f"{'='*50}")
    if hasattr(model, "freeze_backbones"):
        model.freeze_backbones()
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr_head
    )

    for epoch in range(1, epochs_head + 1):
        tr_loss, tr_acc, tr_auc = train_one_epoch_multiclass(model, train_loader,
                                                              criterion, optimizer, device,
                                                              scaler=scaler)
        vl_loss, vl_acc, vl_auc = validate_multiclass(model, val_loader,
                                                       criterion, device)
        rec = {"phase": 1, "epoch": epoch,
               "train_loss": tr_loss, "train_acc": tr_acc, "train_auc": tr_auc,
               "val_loss":   vl_loss, "val_acc":   vl_acc, "val_auc":   vl_auc}
        history.append(rec)
        print(f"  [P1 E{epoch:02d}] TrAcc={tr_acc:.4f} TrAUC={tr_auc:.4f} | "
              f"VlAcc={vl_acc:.4f} VlAUC={vl_auc:.4f}")
        if vl_auc > best_auc:
            best_auc = vl_auc
            torch.save(model.state_dict(), best_path)
            print(f"    ✓ Best model saved (macro-AUC={best_auc:.4f})")

    # Phase 2
    print(f"\n  {model_name.upper()} — Phase 2: Full Fine-tune (max {epochs_total} epochs)")
    if hasattr(model, "unfreeze_all"):
        model.unfreeze_all()
    optimizer = optim.Adam(model.parameters(), lr=lr_finetune)
    counter   = 0

    for epoch in range(1, epochs_total + 1):
        tr_loss, tr_acc, tr_auc = train_one_epoch_multiclass(model, train_loader,
                                                              criterion, optimizer, device,
                                                              scaler=scaler)
        vl_loss, vl_acc, vl_auc = validate_multiclass(model, val_loader,
                                                       criterion, device)
        rec = {"phase": 2, "epoch": epoch,
               "train_loss": tr_loss, "train_acc": tr_acc, "train_auc": tr_auc,
               "val_loss":   vl_loss, "val_acc":   vl_acc, "val_auc":   vl_auc}
        history.append(rec)
        print(f"  [P2 E{epoch:02d}] TrAcc={tr_acc:.4f} TrAUC={tr_auc:.4f} | "
              f"VlAcc={vl_acc:.4f} VlAUC={vl_auc:.4f}")
        if vl_auc > best_auc:
            best_auc = vl_auc
            counter  = 0
            torch.save(model.state_dict(), best_path)
            print(f"    ✓ Best model saved (macro-AUC={best_auc:.4f})")
        else:
            counter += 1
            if counter >= patience:
                print(f"  ⛔ Early stopping at epoch {epoch}")
                break

    torch.save(model.state_dict(), final_path)
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n  Best Val macro-AUC: {best_auc:.4f}")
    return history, best_auc