"""Train a small CPU CNN on EMNIST Letters with a held-out official test split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import string
import time

import numpy as np

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from braille.config import BASELINE_MODEL, EMNIST_DIR, EXPERIMENTS_DIR, load_settings
from braille.handwriting.model import create_letter_model
from braille.handwriting.inference import letter_weights_path
from training.dataset import LetterDataset, load_idx, normalize_images
from training.trainer import _public_metrics, augment_training_batch, evaluate, publish_checkpoint


DEFAULT_DATA = EMNIST_DIR
DEFAULT_OUTPUT = BASELINE_MODEL
DEFAULT_REPORT = EXPERIMENTS_DIR / "handwriting_letters_training"
ALPHABET = string.ascii_lowercase


def main() -> int:
    settings = load_settings("training").get("baseline", {})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--epochs", type=int, default=settings.get("epochs", 8))
    parser.add_argument("--batch-size", type=int, default=settings.get("batch_size", 128))
    parser.add_argument("--max-train-per-class", type=int, default=0,
                        help="0 uses all available training samples after the validation split")
    parser.add_argument("--seed", type=int, default=settings.get("seed", 42))
    parser.add_argument("--threads", type=int, default=settings.get("threads", 4))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_train_per_class < 0 or args.threads < 1:
        parser.error("Epochs, batch size, and threads must be positive; sample limit must be nonnegative.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    target_weights = letter_weights_path(args.output)
    learning_rate = float(settings.get("learning_rate", 0.001))
    args.report.mkdir(parents=True, exist_ok=True)
    started_run = time.perf_counter()

    print("Loading official EMNIST train split (124,800 images)...", flush=True)
    raw_train, train_labels = load_idx(args.data, "train")
    rng = np.random.default_rng(args.seed)
    training_indices, validation_indices = [], []
    for class_index in range(26):
        indices = rng.permutation(np.flatnonzero(train_labels == class_index))
        validation_count = max(1, round(len(indices) * 0.10))
        validation_indices.extend(indices[:validation_count])
        candidates = indices[validation_count:]
        if args.max_train_per_class:
            candidates = candidates[:args.max_train_per_class]
        training_indices.extend(candidates)
    training_indices = np.asarray(training_indices, dtype=np.int64)
    validation_indices = np.asarray(validation_indices, dtype=np.int64)
    if np.intersect1d(training_indices, validation_indices).size:
        raise RuntimeError("Training/validation leakage detected.")
    np.savez_compressed(args.report / "split_indices.npz", train=training_indices,
                        validation=validation_indices)
    normalized_train = normalize_images(raw_train, "train/validation")
    del raw_train
    generator = torch.Generator().manual_seed(args.seed)
    training_loader = DataLoader(LetterDataset(normalized_train, train_labels, training_indices),
                                 batch_size=args.batch_size, shuffle=True, generator=generator, num_workers=0)
    validation_loader = DataLoader(LetterDataset(normalized_train, train_labels, validation_indices),
                                   batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = create_letter_model().cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    best_accuracy, best_loss, best_epoch = -1.0, float("inf"), 0
    model_path = args.report / "checkpoint.pt.tmp"
    started_training = time.perf_counter()
    print(f"Train={len(training_indices):,}, validation={len(validation_indices):,}; CPU threads={args.threads}", flush=True)
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        loss_sum = 0.0
        correct = total = 0
        for batch_index, (images, labels) in enumerate(training_loader, start=1):
            images = augment_training_batch(images.float().div_(255.0))
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            correct += int((logits.detach().argmax(1) == labels).sum())
            total += len(labels)
            if batch_index % 250 == 0:
                print(f"Epoch {epoch}: {total:,}/{len(training_indices):,} training images", flush=True)
        validation = evaluate(model, validation_loader)
        elapsed = time.perf_counter() - started
        row = {"epoch": epoch, "train_loss": loss_sum / total, "train_accuracy": correct / total,
               "validation_loss": validation["loss"], "validation_accuracy": validation["accuracy"],
               "seconds": elapsed}
        history.append(row)
        print(f"Epoch {epoch}/{args.epochs}: train acc={row['train_accuracy']:.4f}, "
              f"val acc={row['validation_accuracy']:.4f}, val loss={row['validation_loss']:.4f}, "
              f"time={elapsed:.1f}s", flush=True)
        better = (validation["accuracy"] > best_accuracy or
                  (validation["accuracy"] == best_accuracy and validation["loss"] < best_loss))
        if better:
            best_accuracy, best_loss, best_epoch = validation["accuracy"], validation["loss"], epoch
            temporary = args.report / "checkpoint-write.pt.tmp"
            torch.save(model.state_dict(), temporary)
            temporary.replace(model_path)
        with (args.report / "history.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

    training_seconds = time.perf_counter() - started_training
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    validation = evaluate(model, validation_loader)
    print("Model selected using validation only. Evaluating official test once...", flush=True)
    started_test = time.perf_counter()
    raw_test, test_labels = load_idx(args.data, "test")
    normalized_test = normalize_images(raw_test, "official test")
    del raw_test
    test_loader = DataLoader(LetterDataset(normalized_test, test_labels, np.arange(len(test_labels))),
                             batch_size=args.batch_size, shuffle=False, num_workers=0)
    test = evaluate(model, test_loader)
    provenance_file = args.data / "provenance.json"
    provenance = json.loads(provenance_file.read_text(encoding="utf-8")) if provenance_file.exists() else None
    metadata = {
        "architecture": "LetterCNN-v1", "alphabet": ALPHABET, "input_size": 28,
        "foreground": "white", "normalize": "crop-longest20-center28",
        "trained_locally": True, "training_dataset": "EMNIST Letters", "dataset_provenance": provenance,
        "label_mapping": {letter: index for index, letter in enumerate(ALPHABET)},
        "orientation": "IDX image transposed once before preprocessing",
        "train_count": len(training_indices), "validation_count": len(validation_indices),
        "test_count": len(test_labels), "seed": args.seed, "epochs_run": args.epochs,
        "best_epoch": best_epoch, "selection": "highest validation accuracy, then lowest validation loss",
        "validation_accuracy": validation["accuracy"], "test_accuracy": test["accuracy"],
        "macro_f1": test["macro_f1"], "top3_accuracy": test["top3_accuracy"],
        "learning_rate": learning_rate, "optimizer": "Adam", "batch_size": args.batch_size,
        "augmentation_training_only": {"rotation_degrees": [-10, 10], "translation_normalized": [-0.10, 0.10]},
        "training_seconds_including_epoch_validation": training_seconds,
        "test_seconds_including_preprocessing": time.perf_counter() - started_test,
        "total_run_seconds": time.perf_counter() - started_run,
        "max_train_per_class": args.max_train_per_class,
        "torch_version": torch.__version__, "numpy_version": np.__version__,
        "weights_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "limitation": "Single EMNIST character classification; not word/line OCR or guaranteed accuracy on mouse drawings.",
    }
    publish_checkpoint(model_path, target_weights, metadata)
    (args.report / "metrics.json").write_text(json.dumps({"model": metadata,
        "validation": _public_metrics(validation), "official_test": _public_metrics(test)}, indent=2), encoding="utf-8")
    with (args.report / "confusion.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["reference/prediction", *ALPHABET])
        for index, letter in enumerate(ALPHABET):
            writer.writerow([letter, *test["confusion"][index].tolist()])
    with (args.report / "per_class.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["letter", "support", "precision", "recall", "f1"])
        for index, letter in enumerate(ALPHABET):
            writer.writerow([letter, int(test["confusion"][index].sum()),
                             test["precision"][index], test["recall"][index], test["f1"][index]])
    print(f"Official test: accuracy={test['accuracy']:.4f}, macro-F1={test['macro_f1']:.4f}, "
          f"top3={test['top3_accuracy']:.4f}; n={len(test_labels):,}", flush=True)
    print(f"Saved weights: {target_weights}\nMetrics: {args.report / 'metrics.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
