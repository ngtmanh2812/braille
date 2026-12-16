"""Training augmentation, evaluation, and checkpoint publication."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader


def augment_training_batch(images: torch.Tensor) -> torch.Tensor:
    """Apply mild rotation and translation only to training images, never labels."""
    count = len(images)
    angles = (torch.rand(count) * 2 - 1) * (10 * np.pi / 180)
    theta = torch.zeros(count, 2, 3)
    theta[:, 0, 0] = torch.cos(angles)
    theta[:, 0, 1] = -torch.sin(angles)
    theta[:, 1, 0] = torch.sin(angles)
    theta[:, 1, 1] = torch.cos(angles)
    theta[:, :, 2] = (torch.rand(count, 2) * 2 - 1) * 0.10
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def evaluate(model: nn.Module, loader: DataLoader) -> dict:
    """Measure loss, top-1/top-3 accuracy, and confusion without augmentation."""
    model.eval()
    total_loss = 0.0
    correct = top3 = total = 0
    confusion = np.zeros((26, 26), dtype=np.int64)
    with torch.inference_mode():
        for images, labels in loader:
            images = images.float().div_(255.0)
            logits = model(images)
            total_loss += float(F.cross_entropy(logits, labels, reduction="sum"))
            prediction = logits.argmax(1)
            correct += int((prediction == labels).sum())
            top3 += int((logits.topk(3, dim=1).indices == labels[:, None]).any(1).sum())
            total += len(labels)
            np.add.at(confusion, (labels.numpy(), prediction.numpy()), 1)
    if total == 0:
        raise ValueError("Evaluation split is empty.")
    tp = np.diag(confusion).astype(float)
    precision = np.divide(tp, confusion.sum(0), out=np.zeros(26), where=confusion.sum(0) != 0)
    recall = np.divide(tp, confusion.sum(1), out=np.zeros(26), where=confusion.sum(1) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(26), where=precision + recall != 0)
    return {"images": total, "loss": total_loss / total, "accuracy": correct / total,
            "top3_accuracy": top3 / total, "macro_f1": float(f1.mean()),
            "confusion": confusion, "precision": precision, "recall": recall, "f1": f1}


def _public_metrics(metrics: dict) -> dict:
    return {key: value for key, value in metrics.items() if key not in ("confusion", "precision", "recall", "f1")}


def publish_checkpoint(source: Path, target: Path, metadata: dict) -> None:
    """Publish a completed checkpoint and merge its entry into the model catalog."""
    target.parent.mkdir(parents=True, exist_ok=True)
    catalog = target.with_name("metadata.json")
    lock = catalog.with_suffix(".lock")
    try:
        with lock.open("x") as handle:
            handle.write(f"pid={os.getpid()}\n")
    except FileExistsError as exc:
        raise RuntimeError(
            f"Metadata lock already exists at {lock}. Wait for any active training run to finish "
            "or remove the stale lock file before retrying."
        ) from exc
    try:
        previous = json.loads(catalog.read_text(encoding="utf-8")) if catalog.exists() else {}
        if (target.name == "model.pt" and any(name in previous for name in ("baseline", "personalized"))
                or target.name != "model.pt" and "architecture" in previous):
            raise ValueError(f"Use a checkpoint path compatible with the metadata in {catalog}.")
        records = metadata if target.name == "model.pt" else {**previous, target.stem: metadata}
        with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            pending_model = Path(handle.name)
            handle.write(source.read_bytes())
        try:
            with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                pending_catalog = Path(handle.name)
                handle.write((json.dumps(records, indent=2) + "\n").encode("utf-8"))
            try:
                os.replace(pending_model, target)
                os.replace(pending_catalog, catalog)
                source.unlink()
            finally:
                pending_catalog.unlink(missing_ok=True)
        finally:
            pending_model.unlink(missing_ok=True)
    finally:
        lock.unlink()


