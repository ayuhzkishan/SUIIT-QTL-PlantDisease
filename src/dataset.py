"""
src/dataset.py
──────────────
PlantVillage dataset loader with stratified train/val/test split, optional
few-shot subsampling, deterministic seeding, and balanced class weights.
"""

import random
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_transforms(
    image_size: int = 224,
    resize: int = 256,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
):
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


def _seed_worker(worker_id: int) -> None:
    """Seed each DataLoader worker deterministically."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _resolve_root(root: Path, classes: List[str]) -> Path:
    """Resolve dataset root, handling nested PlantVillage/PlantVillage archives."""
    if all((root / c).is_dir() for c in classes):
        return root
    nested = root / "PlantVillage"
    if nested.is_dir() and all((nested / c).is_dir() for c in classes):
        return nested
    _validate_classes(root, classes)
    return root


def _filter_imagefolder(dataset: datasets.ImageFolder, classes: List[str]) -> datasets.ImageFolder:
    """Filter an ImageFolder in-place to the requested classes with remapped 0..N-1 labels."""
    orig_classes = list(dataset.classes)
    sorted_classes = sorted(classes)
    class_to_idx = {c: i for i, c in enumerate(sorted_classes)}
    allowed_class_names = set(sorted_classes)

    filtered_samples = [
        (path, class_to_idx[orig_classes[label]])
        for path, label in dataset.samples
        if orig_classes[label] in allowed_class_names
    ]

    dataset.classes = sorted_classes
    dataset.class_to_idx = class_to_idx
    dataset.samples = filtered_samples
    dataset.imgs = filtered_samples
    dataset.targets = [s[1] for s in filtered_samples]
    return dataset


def compute_class_weights(train_subset: Subset, n_classes: int) -> torch.Tensor:
    """
    Compute balanced inverse-frequency class weights matching scikit-learn's
    `class_weight='balanced'` formula: w_c = N / (K * n_c), so sum_c n_c * w_c = N.
    """
    targets = [train_subset.dataset.targets[i] for i in train_subset.indices]
    counts = Counter(targets)
    total = len(targets)
    return torch.tensor(
        [total / (n_classes * max(counts.get(c, 0), 1)) for c in range(n_classes)],
        dtype=torch.float32,
    )


def build_dataloaders(
    root: str,
    classes: List[str],
    image_size: int = 224,
    resize: int = 256,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
    train_split: float = 0.80,
    val_split: float = 0.10,
    test_split: float = 0.10,
    train_fraction: float = 1.0,
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: bool = True,
    seed: int = 42,
    shuffle_seed: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """
    Build stratified train/val/test DataLoaders for a subset of PlantVillage.

    `seed` fixes the stratified dataset partition (keeping the test set constant
    across training seeds), while `shuffle_seed` controls DataLoader shuffling.
    """
    if abs((train_split + val_split + test_split) - 1.0) > 1e-6:
        raise ValueError(
            f"train_split + val_split + test_split must sum to 1.0, "
            f"got {train_split} + {val_split} + {test_split}"
        )
    if not (0.0 < train_fraction <= 1.0):
        raise ValueError(f"train_fraction must be in (0, 1], got {train_fraction}")

    dl_seed = seed if shuffle_seed is None else shuffle_seed
    root_path = _resolve_root(Path(root), classes)
    train_tf, eval_tf = get_transforms(image_size, resize, mean, std)

    eval_dataset = _filter_imagefolder(
        datasets.ImageFolder(root=str(root_path), transform=eval_tf),
        classes,
    )
    train_dataset = _filter_imagefolder(
        datasets.ImageFolder(root=str(root_path), transform=train_tf),
        classes,
    )

    all_indices = list(range(len(eval_dataset)))
    labels = eval_dataset.targets

    train_idx, temp_idx, train_labels, temp_labels = train_test_split(
        all_indices,
        labels,
        test_size=(1.0 - train_split),
        stratify=labels,
        random_state=seed,
    )

    if train_fraction < 1.0:
        train_idx, _, _, _ = train_test_split(
            train_idx,
            train_labels,
            train_size=train_fraction,
            stratify=train_labels,
            random_state=seed,
        )

    val_ratio_of_temp = val_split / (val_split + test_split)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(1.0 - val_ratio_of_temp),
        stratify=temp_labels,
        random_state=seed,
    )

    train_subset = Subset(train_dataset, train_idx)
    val_subset = Subset(eval_dataset, val_idx)
    test_subset = Subset(eval_dataset, test_idx)

    generator = torch.Generator()
    generator.manual_seed(dl_seed)

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
    )

    train_loader = DataLoader(train_subset, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(val_subset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_subset, shuffle=False, **loader_kwargs)

    class_counts = Counter(labels)
    sorted_classes = eval_dataset.classes
    print(f"[Dataset] Classes : {sorted_classes}")
    print(f"[Dataset] Counts  : { {c: class_counts[i] for i, c in enumerate(sorted_classes)} }")
    print(f"[Dataset] Split   : split_seed={seed}, shuffle_seed={dl_seed}, train_fraction={train_fraction}")
    print(f"[Dataset] Train   : {len(train_subset)} images")
    print(f"[Dataset] Val     : {len(val_subset)} images")
    print(f"[Dataset] Test    : {len(test_subset)} images")

    return train_loader, val_loader, test_loader, sorted_classes


def _validate_classes(root: Path, classes: List[str]) -> None:
    """Raise a helpful error if expected class folders don't exist."""
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    missing = [c for c in classes if not (root / c).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"The following class folders were not found in {root}:\n"
            f"  {missing}\n"
            f"Available folders: {[d.name for d in root.iterdir() if d.is_dir()]}"
        )
