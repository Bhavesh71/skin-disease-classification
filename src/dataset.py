"""
src/dataset.py
--------------
PyTorch Dataset classes and DataLoader factory for binary and multiclass tasks.
"""

import os
import cv2
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ─────────────────────────────────────────────────────────────
#  BASE DATASET
# ─────────────────────────────────────────────────────────────

class SkinDataset(Dataset):
    """
    Generic dataset for both binary and multiclass tasks.

    csv_file    : path to CSV with columns ['image', label_col]
    img_dir     : directory where preprocessed .jpg images are stored
    label_col   : name of the label column in the CSV
    transform   : torchvision transforms (normalisation etc.)
    augment     : whether to apply training augmentation
    """

    # Augmentation transform (only applied during training)
    _AUG = T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(degrees=20),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    ])

    def __init__(
        self,
        csv_file: str,
        img_dir:  str,
        label_col: str = "binary_label",
        transform=None,
        augment:  bool = False,
    ):
        self.df        = pd.read_csv(csv_file)
        self.img_dir   = img_dir
        self.label_col = label_col
        self.transform = transform
        self.augment   = augment

    # ── helpers ──────────────────────────────────────────────

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        img_id = row["image"]
        label  = row[self.label_col]

        img_path = os.path.join(self.img_dir, img_id + ".jpg")
        img = cv2.imread(img_path)

        if img is None:
            # Fallback: return a black image so training doesn't crash
            img = np.zeros((config.IMAGE_SIZE, config.IMAGE_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Convert to PIL for augmentation
        from PIL import Image as PILImage
        pil_img = PILImage.fromarray(img)

        if self.augment:
            pil_img = self._AUG(pil_img)

        if self.transform:
            tensor = self.transform(pil_img)
        else:
            tensor = T.ToTensor()(pil_img)

        return tensor, torch.tensor(label, dtype=torch.float32)


# ─────────────────────────────────────────────────────────────
#  STANDARD TRANSFORMS
# ─────────────────────────────────────────────────────────────

def get_transforms():
    """
    Returns the standard ImageNet normalisation transform.
    Applied to ALL splits (train/val/test).
    """
    return T.Compose([
        T.ToTensor(),
        T.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


# ─────────────────────────────────────────────────────────────
#  DATALOADER FACTORY
# ─────────────────────────────────────────────────────────────

def get_dataloaders(
    preproc_type: str,
    split_name:   str,
    batch_size:   int  = None,
    num_workers:  int  = None,
    label_col:    str  = "binary_label",
    test_label_col: str = None,
    pin_memory:   bool = True,
):
    """
    Build train / val / test DataLoaders for a given
    (preproc_type, split_name) combination.

    preproc_type : "full_image" or "lesion_only"
    split_name   : "split_70_30", "split_80_20", or "split_90_10"
    label_col    : column name in the CSV that holds the label

    Returns: (train_loader, val_loader, test_loader)
    """
    if test_label_col is None:
        test_label_col = label_col
    if batch_size  is None: batch_size  = config.BATCH_SIZE
    if num_workers is None: num_workers = config.NUM_WORKERS

    tfm = get_transforms()

    train_csv = os.path.join(config.SPLITS_DIR, split_name, "train.csv")
    val_csv   = os.path.join(config.SPLITS_DIR, split_name, "val.csv")
    test_csv  = config.PREPROC[preproc_type]["test_csv"]

    img_train = config.PREPROC[preproc_type]["train"]
    img_test  = config.PREPROC[preproc_type]["test"]

    train_ds = SkinDataset(train_csv, img_train, label_col=label_col,
                           transform=tfm, augment=True)
    val_ds   = SkinDataset(val_csv,   img_train, label_col=label_col,
                           transform=tfm, augment=False)
    test_ds  = SkinDataset(test_csv,  img_test,  label_col=test_label_col,
                           transform=tfm, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=pin_memory)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=pin_memory)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=pin_memory)

    return train_loader, val_loader, test_loader


def get_feature_dataloaders(
    preproc_type: str,
    split_name:   str,
    batch_size:   int = 64,
    num_workers:  int = None,
):
    """
    DataLoaders for CNN feature extraction (XGBoost pipeline).
    No augmentation. No shuffle. Larger batch for speed.
    """
    if num_workers is None: num_workers = config.NUM_WORKERS

    # No normalisation for feature extraction — raw pixel statistics
    # are captured by the CNN backbone which was trained with normalisation
    tfm = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])

    train_csv = os.path.join(config.SPLITS_DIR, split_name, "train.csv")
    val_csv   = os.path.join(config.SPLITS_DIR, split_name, "val.csv")
    test_csv  = config.PREPROC[preproc_type]["test_csv"]

    img_train = config.PREPROC[preproc_type]["train"]
    img_test  = config.PREPROC[preproc_type]["test"]

    train_ds = SkinDataset(train_csv, img_train, label_col="binary_label",
                           transform=tfm, augment=False)
    val_ds   = SkinDataset(val_csv,   img_train, label_col="binary_label",
                           transform=tfm, augment=False)
    test_ds  = SkinDataset(test_csv,  img_test,  label_col="binary_label",
                           transform=tfm, augment=False)

    kw = dict(num_workers=num_workers, pin_memory=True, shuffle=False)
    return (
        DataLoader(train_ds, batch_size=batch_size, **kw),
        DataLoader(val_ds,   batch_size=batch_size, **kw),
        DataLoader(test_ds,  batch_size=batch_size, **kw),
    )


def get_multiclass_dataloaders(
    batch_size:  int  = None,
    num_workers: int  = None,
    pin_memory:  bool = True,
):
    """
    DataLoaders for the malignant multiclassification stage.
    Images come from the best preproc pipeline (full_image by default).
    CSVs are prepared in notebook 07.
    """
    if batch_size  is None: batch_size  = config.BATCH_SIZE
    if num_workers is None: num_workers = config.NUM_WORKERS

    tfm = get_transforms()
    img_train = config.PREPROC["full_image"]["train"]
    img_test  = config.PREPROC["full_image"]["test"]

    train_ds = SkinDataset(config.MULTICLASS_TRAIN_CSV, img_train,
                           label_col="multi_label", transform=tfm, augment=True)
    val_ds   = SkinDataset(config.MULTICLASS_VAL_CSV,   img_train,
                           label_col="multi_label", transform=tfm, augment=False)
    test_ds  = SkinDataset(config.MULTICLASS_TEST_CSV,  img_test,
                           label_col="multi_label", transform=tfm, augment=False)

    kw = dict(num_workers=num_workers, pin_memory=pin_memory)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **kw),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **kw),
        DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **kw),
    )
