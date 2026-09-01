"""
src/dataset.py
──────────────
PlantVillage dataset loader with 80/10/10 stratified split.
Loads only the classes specified in config, applies ImageNet transforms.
"""

import os
import random
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


# ── Transforms ────────────────────────────────────────────────────────────────

def get_transforms(image_size: int = 224, resize: int = 256,
                   mean: List[float] = None, std: List[float] = None):
    """Return train and val/test transform pipelines."""
    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize(resize),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return train_tf, eval_tf


# ── Dataset builder ───────────────────────────────────────────────────────────

def build_dataloaders(
    root: str,
    classes: List[str],
    image_size: int = 224,
    resize: int = 256,
    mean: List[float] = None,
    std: List[float] = None,
    train_split: float = 0.80,
    val_split: float = 0.10,
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """
    Build stratified train/val/test DataLoaders for a subset of PlantVillage.

    Args:
        root:        Path to PlantVillage folder (contains one subdir per class)
        classes:     List of class subdirectory names to include
        image_size:  Final crop size (224 for ResNet18)
        resize:      Initial resize before crop (256)
        mean/std:    ImageNet normalization stats
        train_split: Fraction for training (0.80)
        val_split:   Fraction for validation (0.10), remainder goes to test
        batch_size:  Mini-batch size
        num_workers: DataLoader workers
        pin_memory:  Pin memory for GPU transfer
        seed:        Reproducibility seed

    Returns:
        (train_loader, val_loader, test_loader, class_names)
    """
    root = Path(root)
    _validate_classes(root, classes)

    train_tf, eval_tf = get_transforms(image_size, resize, mean, std)

    # Load full dataset with eval transforms first (for splitting by index)
    full_dataset = datasets.ImageFolder(root=str(root), transform=eval_tf)

    # Filter to only requested classes
    class_to_idx = {c: i for i, c in enumerate(sorted(classes))}
    allowed_class_names = set(classes)

    # Remap indices to 0..N-1 for the subset
    filtered_indices = [
        i for i, (_, label) in enumerate(full_dataset.samples)
        if full_dataset.classes[label] in allowed_class_names
    ]

    # Rebuild a filtered dataset with correct class mapping
    full_dataset.class_to_idx = class_to_idx
    full_dataset.classes = sorted(classes)
    full_dataset.samples = [
        (path, class_to_idx[full_dataset.classes[label]])
        for path, label in full_dataset.samples
        if full_dataset.classes[label] in allowed_class_names
    ]
    full_dataset.targets = [s[1] for s in full_dataset.samples]

    # Stratified split
    all_indices = list(range(len(full_dataset)))
    labels = [full_dataset.targets[i] for i in all_indices]

    train_idx, temp_idx, _, temp_labels = train_test_split(
        all_indices, labels,
        test_size=(1.0 - train_split),
        stratify=labels,
        random_state=seed,
    )

    val_ratio_of_temp = val_split / (1.0 - train_split)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(1.0 - val_ratio_of_temp),
        stratify=temp_labels,
        random_state=seed,
    )

    # Build train dataset with augmentation transforms
    train_dataset = datasets.ImageFolder(root=str(root), transform=train_tf)
    train_dataset.class_to_idx = class_to_idx
    train_dataset.classes = sorted(classes)
    train_dataset.samples = full_dataset.samples
    train_dataset.targets = full_dataset.targets

    train_subset = Subset(train_dataset, train_idx)
    val_subset   = Subset(full_dataset,  val_idx)
    test_subset  = Subset(full_dataset,  test_idx)

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    train_loader = DataLoader(train_subset, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_subset,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_subset,  shuffle=False, **loader_kwargs)

    print(f"[Dataset] Classes : {sorted(classes)}")
    print(f"[Dataset] Train   : {len(train_subset)} images")
    print(f"[Dataset] Val     : {len(val_subset)} images")
    print(f"[Dataset] Test    : {len(test_subset)} images")

    return train_loader, val_loader, test_loader, sorted(classes)


def _validate_classes(root: Path, classes: List[str]):
    """Raise a helpful error if expected class folders don't exist."""
    missing = [c for c in classes if not (root / c).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"The following class folders were not found in {root}:\n"
            f"  {missing}\n"
            f"Available folders: {[d.name for d in root.iterdir() if d.is_dir()]}"
        )
