"""EMNIST IDX loading and image normalization for training and validation."""

from __future__ import annotations

import gzip
from pathlib import Path
import struct

import numpy as np
import torch
from torch.utils.data import Dataset

from braille.handwriting.preprocessing import preprocess_letter


def load_idx(data_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Read strict EMNIST Letters gzip/IDX data and map labels to 0..25."""
    expected = {"train": 124800, "test": 20800}[split]
    image_path = data_dir / f"emnist-letters-{split}-images-idx3-ubyte.gz"
    label_path = data_dir / f"emnist-letters-{split}-labels-idx1-ubyte.gz"
    with gzip.open(image_path, "rb") as file:
        image_bytes = file.read()
    with gzip.open(label_path, "rb") as file:
        label_bytes = file.read()
    if len(image_bytes) < 16 or len(label_bytes) < 8:
        raise ValueError(f"Truncated IDX file in {split}.")
    image_magic, count, rows, columns = struct.unpack(">IIII", image_bytes[:16])
    label_magic, label_count = struct.unpack(">II", label_bytes[:8])
    if (image_magic, count, rows, columns) != (2051, expected, 28, 28):
        raise ValueError(f"Unexpected image header in {split}: {(image_magic, count, rows, columns)}")
    if (label_magic, label_count) != (2049, expected):
        raise ValueError(f"Unexpected label header in {split}: {(label_magic, label_count)}")
    if len(image_bytes) != 16 + expected * 28 * 28 or len(label_bytes) != 8 + expected:
        raise ValueError(f"IDX data length does not match the header for {split}.")
    images = np.frombuffer(image_bytes, dtype=np.uint8, offset=16).reshape(expected, 28, 28)
    labels = np.frombuffer(label_bytes, dtype=np.uint8, offset=8).astype(np.int64) - 1
    if set(np.unique(labels)) != set(range(26)):
        raise ValueError(f"Expected all labels 1..26 in {split}.")
    counts = np.bincount(labels, minlength=26)
    if not np.all(counts == expected // 26):
        raise ValueError(f"EMNIST Letters {split} is not class balanced as expected.")
    return images, labels


def normalize_images(raw: np.ndarray, description: str) -> np.ndarray:
    """Correct IDX orientation and apply exactly the inference preprocessing."""
    normalized = np.empty_like(raw)
    for index, image in enumerate(raw):
        # EMNIST's stored orientation is transposed relative to normal reading.
        # Raw IDX has white ink/black paper; the public preprocessing accepts dark ink.
        normalized[index] = preprocess_letter(255 - image.T)
        if (index + 1) % 25000 == 0:
            print(f"Normalized {description}: {index + 1:,}/{len(raw):,}", flush=True)
    return normalized


class LetterDataset(Dataset):
    """Keep normalized images as uint8 to avoid a large permanent float copy."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, indices: np.ndarray):
        self.images = images
        self.labels = labels
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        source_index = self.indices[index]
        return torch.from_numpy(self.images[source_index][None]), int(self.labels[source_index])


