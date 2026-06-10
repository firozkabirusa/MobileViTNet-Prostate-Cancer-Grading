"""
Prostate H&E patch dataset loader.

Author: Md Firoz Kabir
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

CLASS_NAMES = ["benign", "isup_1", "isup_2", "isup_3", "isup_4", "isup_5"]
IMG_SIZE = 224


def _train_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def _eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def build_loaders(data_dir: str, batch_size: int = 32):
    full = datasets.ImageFolder(data_dir, transform=_train_transform())
    n = len(full)
    n_tr = int(0.70 * n)
    n_va = int(0.15 * n)
    n_te = n - n_tr - n_va

    g = torch.Generator().manual_seed(42)
    tr, va, te = random_split(full, [n_tr, n_va, n_te], generator=g)

    va.dataset.transform = _eval_transform()
    te.dataset.transform = _eval_transform()

    return (
        DataLoader(tr, batch_size=batch_size, shuffle=True, num_workers=4),
        DataLoader(va, batch_size=batch_size, shuffle=False, num_workers=4),
        DataLoader(te, batch_size=batch_size, shuffle=False, num_workers=4),
        full.classes,
    )
