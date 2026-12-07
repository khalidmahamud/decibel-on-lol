"""Paired and unpaired low-light datasets.

Pairs are matched by filename (ignoring a low/normal/high prefix), never by sort order, so a missing or extra
file raises an error instead of silently misaligning every later pair.
All tensors are returned in [0, 1] at the image's native resolution.
"""

import json
import os
import random
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IMG_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def list_images(folder: str) -> List[str]:
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTENSIONS))


_PAIR_PREFIX = re.compile(r'^(low|normal|high|gt|input|target)[_-]?', re.IGNORECASE)


def pair_key(filename: str) -> str:
    """Filename without extension and without a low/normal/high-style prefix,
    so LOLv2's ``low00001.png`` and ``normal00001.png`` form a pair."""
    return _PAIR_PREFIX.sub('', os.path.splitext(filename)[0]).lower()


def _keyed(folder: str) -> dict:
    keyed = {}
    for f in list_images(folder):
        key = pair_key(f)
        if key in keyed:
            raise ValueError(f"Ambiguous pairing in {folder}: {keyed[key]} and {f}")
        keyed[key] = f
    return keyed


def find_pairs(root: str, low_folder: str, high_folder: str) -> List[Tuple[str, str]]:
    """Return (low_path, high_path) pairs matched by filename (see ``pair_key``)."""
    low_dir = os.path.join(root, low_folder)
    high_dir = os.path.join(root, high_folder)
    low, high = _keyed(low_dir), _keyed(high_dir)
    missing = sorted(low[k] for k in low.keys() - high.keys())
    extra = sorted(high[k] for k in high.keys() - low.keys())
    if missing or extra:
        raise ValueError(
            f"Unpaired files under {root}: {len(missing)} low images without a target "
            f"(e.g. {missing[:3]}), {len(extra)} targets without a low image (e.g. {extra[:3]})"
        )
    return [(os.path.join(low_dir, low[k]), os.path.join(high_dir, high[k])) for k in sorted(low)]


def load_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert('RGB'), dtype=np.uint8)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0


class PairedPatchDataset(Dataset):
    """Random aligned patches from full-resolution image pairs, for training.

    Images are cached in memory once (LOL-sized datasets fit easily). Each epoch
    yields ``patches_per_image`` random crops per image with identical flips and
    90-degree rotations applied to both images of a pair.
    """

    def __init__(
        self,
        pairs: Sequence[Tuple[str, str]],
        patch_size: int = 128,
        patches_per_image: int = 6,
        augment: bool = True,
    ):
        self.pairs = list(pairs)
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.augment = augment
        self.images = [(load_rgb(lo), load_rgb(hi)) for lo, hi in self.pairs]
        for (lo, hi), (lp, _) in zip(self.images, self.pairs):
            if lo.shape != hi.shape:
                raise ValueError(f"Size mismatch for {os.path.basename(lp)}: {lo.shape} vs {hi.shape}")
            if min(lo.shape[:2]) < patch_size:
                raise ValueError(f"{os.path.basename(lp)} is smaller than patch_size={patch_size}")

    def __len__(self) -> int:
        return len(self.images) * self.patches_per_image

    def __getitem__(self, index: int) -> dict:
        low, high = self.images[index // self.patches_per_image]
        h, w = low.shape[:2]
        p = self.patch_size
        y = random.randint(0, h - p)
        x = random.randint(0, w - p)
        low = low[y:y + p, x:x + p]
        high = high[y:y + p, x:x + p]

        if self.augment:
            if random.random() < 0.5:
                low, high = low[:, ::-1], high[:, ::-1]
            if random.random() < 0.5:
                low, high = low[::-1], high[::-1]
            k = random.randint(0, 3)
            low, high = np.rot90(low, k), np.rot90(high, k)

        return {'low': to_tensor(low), 'high': to_tensor(high)}


class PairedImageDataset(Dataset):
    """Full-resolution image pairs, for validation and testing (use batch_size=1)."""

    def __init__(self, pairs: Sequence[Tuple[str, str]]):
        self.pairs = list(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict:
        low_path, high_path = self.pairs[index]
        return {
            'low': to_tensor(load_rgb(low_path)),
            'high': to_tensor(load_rgb(high_path)),
            'name': os.path.basename(low_path),
        }


class UnpairedImageDataset(Dataset):
    """Low-light images without targets (DICM, LIME, MEF, NPE, VV)."""

    def __init__(self, folder: str):
        self.paths = [os.path.join(folder, f) for f in list_images(folder)]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        path = self.paths[index]
        return {'low': to_tensor(load_rgb(path)), 'name': os.path.basename(path)}


def split_train_val(
    pairs: Sequence[Tuple[str, str]], val_fraction: float, seed: int
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Hold out a fixed, seed-independent-of-training subset of the training pairs."""
    pairs = list(pairs)
    if val_fraction <= 0:
        return pairs, []
    order = list(range(len(pairs)))
    random.Random(seed).shuffle(order)
    n_val = max(1, round(len(pairs) * val_fraction))
    val_idx = set(order[:n_val])
    return ([p for i, p in enumerate(pairs) if i not in val_idx],
            [p for i, p in enumerate(pairs) if i in val_idx])


def read_list(spec: str) -> List[str]:
    """file names from ``path.json:key``; a relative path is taken from the repository root"""
    path, key = spec.rsplit(':', 1)
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), path)
    with open(path) as fh:
        return list(json.load(fh)[key])


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def create_dataloaders(
    data_root: str,
    train_dir: str,
    test_dir: str,
    low_folder: str,
    high_folder: str,
    batch_size: int = 32,
    patch_size: int = 128,
    patches_per_image: int = 6,
    augment: bool = True,
    val_fraction: float = 0.05,
    split_seed: int = 0,
    num_workers: int = 4,
    seed: Optional[int] = None,
    val_list: Optional[str] = None,
    train_list: Optional[str] = None,
) -> Tuple[DataLoader, Optional[DataLoader], DataLoader]:
    """Build train (patches), validation (held out from train) and test loaders.

    The validation split uses ``split_seed`` so every training seed selects
    checkpoints on the same images. The test set is never used during training.
    ``val_list`` (and optionally ``train_list``), given as ``file.json:key``, replace the random split by lists of
    low-light file names, e.g. the scene-disjoint splits of audit/scene_clusters.py; without ``train_list`` every
    training pair not in the validation list is used for training.
    """
    train_pairs = find_pairs(os.path.join(data_root, train_dir), low_folder, high_folder)
    test_pairs = find_pairs(os.path.join(data_root, test_dir), low_folder, high_folder)
    if val_list:
        val_names = set(read_list(val_list))
        keep = set(read_list(train_list)) if train_list else None
        val_pairs = [p for p in train_pairs if os.path.basename(p[0]) in val_names]
        train_pairs = [p for p in train_pairs if os.path.basename(p[0]) not in val_names
                       and (keep is None or os.path.basename(p[0]) in keep)]
        if len(val_pairs) != len(val_names):
            raise ValueError(f'{len(val_names) - len(val_pairs)} validation files of {val_list} not found')
    else:
        train_pairs, val_pairs = split_train_val(train_pairs, val_fraction, split_seed)

    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)

    train_loader = DataLoader(
        PairedPatchDataset(train_pairs, patch_size, patches_per_image, augment),
        batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=True,
        worker_init_fn=_seed_worker, generator=generator,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        PairedImageDataset(val_pairs), batch_size=1, num_workers=num_workers
    ) if val_pairs else None
    test_loader = DataLoader(PairedImageDataset(test_pairs), batch_size=1, num_workers=num_workers)

    print(f"Data: {len(train_pairs)} train / {len(val_pairs)} val / {len(test_pairs)} test pairs")
    return train_loader, val_loader, test_loader
