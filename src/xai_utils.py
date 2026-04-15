"""
src/xai_utils.py
----------------
Explainability utilities:
  - Grad-CAM for EfficientNet and DenseNet (binary + multiclass)
  - ViT Attention Map visualisation (multiclass ViT branch)
  - Grid visualisation helpers
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
import torchvision.transforms as T

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ─────────────────────────────────────────────────────────────
#  GRAD-CAM
# ─────────────────────────────────────────────────────────────

class GradCAM:
    """
    Generic Grad-CAM implementation for any CNN model.

    Usage:
        cam = GradCAM(model, target_layer)
        heatmap = cam(image_tensor, class_idx)

    For binary models, class_idx=None → gradient w.r.t. positive class logit.
    For multiclass, class_idx=0/1/2/3 → gradient w.r.t. that class.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self._gradients   = None
        self._activations = None
        self._handles     = []

        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        self._handles.append(
            self.target_layer.register_forward_hook(forward_hook)
        )
        self._handles.append(
            self.target_layer.register_full_backward_hook(backward_hook)
        )

    def remove_hooks(self):
        for h in self._handles:
            h.remove()

    def __call__(self, img_tensor: torch.Tensor,
                 class_idx: int = None) -> np.ndarray:
        """
        img_tensor: (1, 3, H, W) on the same device as the model.
        Returns: heatmap np.array shape (H, W), values in [0, 1].
        """
        self.model.eval()
        img_tensor = img_tensor.requires_grad_(True)

        output = self.model(img_tensor)   # (1, num_classes) or (1, 1)

        self.model.zero_grad()

        if class_idx is None:
            # Binary: gradient w.r.t. the single output
            score = output.squeeze()
        else:
            score = output[0, class_idx]

        score.backward()

        # Pool gradients over spatial dimensions
        grads = self._gradients                 # (1, C, h, w)
        acts  = self._activations               # (1, C, h, w)
        weights = grads.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)

        cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = torch.relu(cam).squeeze().cpu().numpy()    # (h, w)

        # Normalise to [0, 1]
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam


def get_gradcam_target_layer(model, model_type: str) -> nn.Module:
    """
    Return the last convolutional layer suitable for Grad-CAM.
    """
    if model_type == "efficientnet":
        # Last conv block before adaptive pooling
        return model.features[-1]
    elif model_type == "densenet":
        return model.features.denseblock4
    elif model_type == "vit_cnn_hybrid":
        # Target CNN branch of the hybrid
        return model.cnn_backbone.features[-1]
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def overlay_heatmap(img_bgr: np.ndarray, heatmap: np.ndarray,
                    alpha: float = 0.5) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on the original BGR image.
    Returns BGR overlay.
    """
    h, w = img_bgr.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8   = (heatmap_resized * 255).astype(np.uint8)
    heatmap_color   = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img_bgr, 1 - alpha, heatmap_color, alpha, 0)
    return overlay


# ─────────────────────────────────────────────────────────────
#  VIT ATTENTION MAPS
# ─────────────────────────────────────────────────────────────

def get_vit_attention_map(vit_model, img_tensor: torch.Tensor,
                          head_idx: int = 0) -> np.ndarray:
    """
    Extract self-attention map from the last ViT block for the CLS token.

    vit_model : the ViT sub-module (model.vit from ViTCNNHybrid)
    img_tensor: (1, 3, 224, 224)
    head_idx  : which attention head to visualise (0 = first head)

    Returns: attention_map np.array shape (14, 14) for patch16 ViT,
             normalised to [0, 1].

    Root-cause of "Attention unavailable":
      - Newer timm builds ViT with fused_attn=True, which calls
        F.scaled_dot_product_attention — the softmax weights are fused
        inside a CUDA kernel and never surface as a Python tensor.
      - Even when fused_attn=False the hook must target attn_drop
        (whose *input* is the (B, heads, N, N) weight matrix) rather
        than the top-level Attention module (whose output is the projected
        token features, not the weight matrix).
    Fix: temporarily disable fused_attn and hook attn_drop's forward input.
    """
    attention_weights = {}
    last_block = vit_model.blocks[-1]

    # ── 1. Disable fused attention so weights are materialised ──────────
    original_fused = getattr(last_block.attn, "fused_attn", False)
    if hasattr(last_block.attn, "fused_attn"):
        last_block.attn.fused_attn = False

    # ── 2. Hook attn_drop — its input IS the (B, H, N, N) weight matrix ─
    def _hook(module, input, output):
        # input is a tuple; input[0] = softmax attention weights
        if input and isinstance(input[0], torch.Tensor) and input[0].ndim == 4:
            attention_weights["attn"] = input[0].detach()

    handle = last_block.attn.attn_drop.register_forward_hook(_hook)

    vit_model.eval()
    with torch.no_grad():
        vit_model(img_tensor)

    handle.remove()
    # Restore original fused_attn setting
    if hasattr(last_block.attn, "fused_attn"):
        last_block.attn.fused_attn = original_fused

    attn = attention_weights.get("attn", None)
    if attn is None:
        return None

    # attn: (B, num_heads, N, N)  — N = num_patches + 1 (CLS token is index 0)
    # Average over all heads for a cleaner map; use head_idx for a single head
    if head_idx == "mean":
        cls_attn = attn[0, :, 0, 1:].mean(dim=0)   # (num_patches,)
    else:
        head_idx = min(head_idx, attn.shape[1] - 1)
        cls_attn = attn[0, head_idx, 0, 1:]         # (num_patches,)

    num_patches = cls_attn.shape[0]
    grid_size   = int(num_patches ** 0.5)            # 14 for patch16/224

    cls_attn_np = cls_attn.cpu().float().numpy()
    cls_attn_np = cls_attn_np.reshape(grid_size, grid_size)

    cls_attn_np -= cls_attn_np.min()
    if cls_attn_np.max() > 0:
        cls_attn_np /= cls_attn_np.max()

    return cls_attn_np


# ─────────────────────────────────────────────────────────────
#  BATCH VISUALISATION  (save grids of sample images)
# ─────────────────────────────────────────────────────────────

def save_gradcam_grid(
    model,
    model_type: str,
    sample_paths: list,
    true_labels:  list,
    pred_labels:  list,
    pred_probs:   list,
    save_path:    str,
    class_names:  dict,
    device,
    class_idx:    int = None,
    n_cols:       int = 4,
):
    """
    Save a grid of original image + Grad-CAM overlay.

    sample_paths : list of preprocessed image paths (already 224×224)
    true_labels  : list of int ground-truth labels
    pred_labels  : list of int predicted labels
    pred_probs   : list of float predicted probabilities
    class_names  : dict {int: str}
    class_idx    : for multiclass, which class to backprop; None for binary
    """
    from src.models import freeze_backbone

    target_layer = get_gradcam_target_layer(model, model_type)
    grad_cam     = GradCAM(model, target_layer)

    tfm = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
    ])

    n       = len(sample_paths)
    n_cols  = min(n_cols, n)
    n_rows  = (n + n_cols - 1) // n_cols

    fig = plt.figure(figsize=(n_cols * 4, n_rows * 4.5))
    gs  = gridspec.GridSpec(n_rows, n_cols * 2, figure=fig,
                            hspace=0.4, wspace=0.1)

    for i, (path, true_lbl, pred_lbl, prob) in enumerate(
        zip(sample_paths, true_labels, pred_labels, pred_probs)
    ):
        row  = i // n_cols
        col  = (i % n_cols) * 2

        # Load preprocessed image (BGR)
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Grad-CAM
        from PIL import Image as PILImage
        pil_img    = PILImage.fromarray(img_rgb)
        img_tensor = tfm(pil_img).unsqueeze(0).to(device)
        heatmap    = grad_cam(img_tensor, class_idx=class_idx)
        overlay    = overlay_heatmap(img_bgr, heatmap)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        t_name = class_names.get(true_lbl, str(true_lbl))
        p_name = class_names.get(pred_lbl, str(pred_lbl))
        color  = "green" if true_lbl == pred_lbl else "red"

        # Original
        ax1 = fig.add_subplot(gs[row, col])
        ax1.imshow(img_rgb)
        ax1.set_title(f"True: {t_name}", fontsize=8)
        ax1.axis("off")

        # Overlay
        ax2 = fig.add_subplot(gs[row, col + 1])
        ax2.imshow(overlay_rgb)
        ax2.set_title(f"Pred: {p_name} ({prob:.2f})", fontsize=8, color=color)
        ax2.axis("off")

    grad_cam.remove_hooks()
    plt.suptitle(f"Grad-CAM — {model_type}", fontsize=13)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Grad-CAM grid saved → {save_path}")


def save_vit_attention_grid(
    vit_model,
    sample_paths: list,
    true_labels:  list,
    pred_labels:  list,
    pred_probs:   list,
    save_path:    str,
    class_names:  dict,
    device,
    n_cols:       int = 4,
):
    """
    Save a grid of original + ViT attention map for sampled images.
    """
    tfm = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
    ])

    n      = len(sample_paths)
    n_cols = min(n_cols, n)
    n_rows = (n + n_cols - 1) // n_cols

    fig = plt.figure(figsize=(n_cols * 4, n_rows * 4.5))
    gs  = gridspec.GridSpec(n_rows, n_cols * 2, figure=fig,
                            hspace=0.4, wspace=0.1)

    for i, (path, true_lbl, pred_lbl, prob) in enumerate(
        zip(sample_paths, true_labels, pred_labels, pred_probs)
    ):
        row = i // n_cols
        col = (i % n_cols) * 2

        img_bgr = cv2.imread(path)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        from PIL import Image as PILImage
        pil_img    = PILImage.fromarray(img_rgb)
        img_tensor = tfm(pil_img).unsqueeze(0).to(device)

        attn_map = get_vit_attention_map(vit_model, img_tensor, head_idx=0)

        t_name = class_names.get(true_lbl, str(true_lbl))
        p_name = class_names.get(pred_lbl, str(pred_lbl))
        color  = "green" if true_lbl == pred_lbl else "red"

        ax1 = fig.add_subplot(gs[row, col])
        ax1.imshow(img_rgb)
        ax1.set_title(f"True: {t_name}", fontsize=8)
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[row, col + 1])
        if attn_map is not None:
            h, w = img_rgb.shape[:2]
            attn_resized = cv2.resize(attn_map, (w, h))
            ax2.imshow(img_rgb)
            ax2.imshow(attn_resized, cmap="hot", alpha=0.5)
            ax2.set_title(f"Pred: {p_name} ({prob:.2f})", fontsize=8, color=color)
        else:
            ax2.imshow(img_rgb)
            ax2.set_title("Attention unavailable", fontsize=8)
        ax2.axis("off")

    plt.suptitle("ViT Attention Maps", fontsize=13)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ViT attention grid saved → {save_path}")