"""
src/models.py
-------------
Model builders for:
  - EfficientNet-B0  (binary classification)
  - DenseNet-121     (binary classification)
  - ViT + CNN Hybrid (malignant multiclassification)

All models use a 2-phase training strategy:
  Phase 1 → freeze backbone, train head only  (fast convergence)
  Phase 2 → unfreeze all, fine-tune with low LR  (refinement)
"""

import torch
import torch.nn as nn
import torchvision.models as tv_models

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ─────────────────────────────────────────────────────────────
#  BINARY MODELS
# ─────────────────────────────────────────────────────────────

def build_efficientnet(pretrained: bool = True, num_classes: int = 1) -> nn.Module:
    """
    EfficientNet-B0 for binary (num_classes=1) or multiclass output.
    Uses BCEWithLogitsLoss → single sigmoid output for binary.
    """
    weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model   = tv_models.efficientnet_b0(weights=weights)
    in_feat = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_feat, num_classes)
    return model


def build_densenet(pretrained: bool = True, num_classes: int = 1) -> nn.Module:
    """
    DenseNet-121 for binary or multiclass output.
    """
    weights = tv_models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model   = tv_models.densenet121(weights=weights)
    in_feat = model.classifier.in_features
    model.classifier = nn.Linear(in_feat, num_classes)
    return model


# ─────────────────────────────────────────────────────────────
#  PHASE CONTROL HELPERS
# ─────────────────────────────────────────────────────────────

def freeze_backbone(model: nn.Module) -> None:
    """
    Freeze all parameters except the final classifier layer(s).
    Used in Phase 1 training.
    """
    for name, param in model.named_parameters():
        if "classifier" not in name:
            param.requires_grad = False


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze all parameters for Phase 2 fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True


def get_trainable_params(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]


# ─────────────────────────────────────────────────────────────
#  FEATURE EXTRACTOR WRAPPERS  (for XGBoost pipeline)
# ─────────────────────────────────────────────────────────────

class EfficientNetFeatureExtractor(nn.Module):
    """
    EfficientNet-B0 with the classifier replaced by Identity.
    Returns 1280-d feature vectors.
    """
    def __init__(self, checkpoint_path: str, device):
        super().__init__()
        # Load the full model (classifier[1] = Linear(1280,1))
        model = build_efficientnet(pretrained=False, num_classes=1)
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state)

        # Replace head with Identity to get features
        model.classifier[1] = nn.Identity()
        self.backbone = model

    def forward(self, x):
        return self.backbone(x)


class DenseNetFeatureExtractor(nn.Module):
    """
    DenseNet-121 with the classifier replaced by Identity.
    Returns 1024-d feature vectors.
    """
    def __init__(self, checkpoint_path: str, device):
        super().__init__()
        model = build_densenet(pretrained=False, num_classes=1)
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.classifier = nn.Identity()
        self.backbone = model

    def forward(self, x):
        return self.backbone(x)


# ─────────────────────────────────────────────────────────────
#  VIT + CNN HYBRID  (malignant multiclassification)
# ─────────────────────────────────────────────────────────────

class ViTCNNHybrid(nn.Module):
    """
    Fusion of Vision Transformer (ViT-B/16) and EfficientNet-B0.

    Architecture:
      - ViT branch:  extracts 768-d CLS token features
      - CNN branch:  extracts 1280-d features from EfficientNet backbone
      - Fusion:      concatenate → Dropout → Linear(2048→512) → ReLU
                     → Dropout → Linear(512→num_classes)

    Why this hybrid?
      ViT captures global long-range dependencies (lesion shape, texture patterns)
      while EfficientNet captures fine-grained local features.  Combining both
      gives complementary representations that improve discriminability among
      visually similar malignant sub-types.
    """

    def __init__(self, num_classes: int = 4, pretrained_cnn_path: str = None,
                 device=None):
        super().__init__()

        # ── ViT branch ───────────────────────────────────────
        try:
            import timm
        except ImportError:
            raise ImportError("Install timm: pip install timm")

        self.vit = timm.create_model(
            config.VIT_MODEL_NAME,
            pretrained=True,
            num_classes=0,       # remove classification head → CLS token out
        )
        # Gradient checkpointing trades compute for memory — essential on ≤8 GB GPUs
        if hasattr(self.vit, "set_grad_checkpointing"):
            self.vit.set_grad_checkpointing(enable=True)
        vit_out = self.vit.num_features   # 768 for vit_base_patch16_224

        # ── CNN branch ───────────────────────────────────────
        self.cnn_backbone = tv_models.efficientnet_b0(
            weights=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1
        )
        cnn_out = self.cnn_backbone.classifier[1].in_features   # 1280
        self.cnn_backbone.classifier = nn.Identity()

        # Optionally initialise CNN from a binary checkpoint
        if pretrained_cnn_path is not None and os.path.exists(pretrained_cnn_path):
            _d = device if device else torch.device("cpu")
            state = torch.load(pretrained_cnn_path, map_location=_d, weights_only=True)
            # Remove the final linear layer weights (shape mismatch)
            state = {k: v for k, v in state.items() if "classifier.1" not in k}
            self.cnn_backbone.load_state_dict(state, strict=False)
            print(f"  [ViTCNNHybrid] CNN weights loaded from {pretrained_cnn_path}")

        # ── Fusion head ──────────────────────────────────────
        fusion_in = vit_out + cnn_out   # 768 + 1280 = 2048
        self.fusion = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(fusion_in, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        vit_feat = self.vit(x)              # (B, 768)
        cnn_feat = self.cnn_backbone(x)     # (B, 1280)
        fused    = torch.cat([vit_feat, cnn_feat], dim=1)   # (B, 2048)
        return self.fusion(fused)

    def freeze_backbones(self):
        """Phase 1: train only the fusion head."""
        for p in self.vit.parameters():
            p.requires_grad = False
        for p in self.cnn_backbone.parameters():
            p.requires_grad = False

    def unfreeze_all(self):
        """Phase 2: fine-tune everything."""
        for p in self.parameters():
            p.requires_grad = True


# ─────────────────────────────────────────────────────────────
#  LOAD HELPERS
# ─────────────────────────────────────────────────────────────

def load_efficientnet_inference(checkpoint_path: str, device,
                                num_classes: int = 1) -> nn.Module:
    """Load EfficientNet for inference (eval mode)."""
    model = build_efficientnet(pretrained=False, num_classes=num_classes)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()
    return model


def load_densenet_inference(checkpoint_path: str, device,
                            num_classes: int = 1) -> nn.Module:
    """Load DenseNet for inference (eval mode)."""
    model = build_densenet(pretrained=False, num_classes=num_classes)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()
    return model