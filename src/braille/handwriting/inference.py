"""Trainable isolated-letter recognizer; independent of the TrOCR line reader."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
import os
import string
import time

import numpy as np

from braille.config import BASELINE_MODEL, PERSONALIZED_MODEL
from braille.handwriting.model import create_letter_model
from braille.handwriting.preprocessing import preprocess_letter


ALPHABET = string.ascii_lowercase
DEFAULT_LETTER_MODEL_DIR = BASELINE_MODEL
PERSONAL_LETTER_MODEL_DIR = PERSONALIZED_MODEL


class LetterSetupError(RuntimeError):
    """The locally trained letter model is not ready."""


@dataclass(frozen=True)
class LetterPrediction:
    text: str
    alternatives: tuple[str, ...]
    processing_time_ms: float


def letter_weights_path(location: Path) -> Path:
    """Support the new named checkpoints and old custom model directories."""
    return location if location.suffix == ".pt" else location / "model.pt"


def read_letter_metadata(location: Path) -> dict:
    weights = letter_weights_path(location)
    records = json.loads(weights.with_name("metadata.json").read_text(encoding="utf-8"))
    metadata = records if weights.name == "model.pt" else records.get(weights.stem)
    if not isinstance(metadata, dict):
        raise ValueError(f"Thiếu metadata cho {weights.name}.")
    return metadata


def letter_model_ready(model_dir: str | Path = DEFAULT_LETTER_MODEL_DIR) -> bool:
    weights = letter_weights_path(Path(model_dir))
    return all(path.is_file() and path.stat().st_size > 0
               for path in (weights, weights.with_name("metadata.json")))


def active_letter_model_dir() -> Path:
    """Prefer a completed personalized checkpoint while preserving the baseline."""
    if letter_model_ready(PERSONAL_LETTER_MODEL_DIR):
        try:
            meta = read_letter_metadata(PERSONAL_LETTER_MODEL_DIR)
            if meta.get("personalized") is True:
                return PERSONAL_LETTER_MODEL_DIR
        except (OSError, ValueError):
            pass
    return DEFAULT_LETTER_MODEL_DIR


class LetterRecognizer:
    """CPU reader for a trained EMNIST Letters CNN; no language-model decoding."""

    def __init__(self, model_dir: str | Path = DEFAULT_LETTER_MODEL_DIR):
        if not letter_model_ready(model_dir):
            raise LetterSetupError("Chưa có mô hình một ký tự. Chạy lệnh python -m training.train_cnn trước.")
        try:
            import torch
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            meta = read_letter_metadata(Path(model_dir))
            if (meta.get("architecture") != "LetterCNN-v1" or meta.get("alphabet") != ALPHABET
                    or meta.get("input_size") != 28 or meta.get("foreground") != "white"
                    or meta.get("normalize") != "crop-longest20-center28"):
                raise ValueError("Thông tin mô hình không khớp bảng chữ cái hoặc kiến trúc.")
            self.model = create_letter_model()
            self.model.load_state_dict(torch.load(letter_weights_path(Path(model_dir)), map_location="cpu", weights_only=True))
            self.model.eval()
            self.torch = torch
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            raise LetterSetupError(f"Không nạp được mô hình một ký tự: {exc}") from exc

    def predict(self, normalized: np.ndarray) -> LetterPrediction:
        started = time.perf_counter()
        pixels = self.torch.from_numpy(normalized.astype(np.float32) / 255.0)[None, None]
        with self.torch.inference_mode():
            logits = self.model(pixels)
            indices = logits[0].topk(3).indices.tolist()
        letters = tuple(ALPHABET[index] for index in indices)
        return LetterPrediction(letters[0], letters, (time.perf_counter() - started) * 1000.0)


@lru_cache(maxsize=1)
def _cached_letter_recognizer(resolved_path: str, mtime_ns: int) -> LetterRecognizer:
    del mtime_ns
    return LetterRecognizer(resolved_path)


def get_letter_recognizer(model_dir: str | Path = DEFAULT_LETTER_MODEL_DIR) -> LetterRecognizer:
    location = Path(model_dir)
    weights = letter_weights_path(location)
    mtime_ns = weights.stat().st_mtime_ns if weights.is_file() else -1
    return _cached_letter_recognizer(str(location.resolve()), mtime_ns)


def recognize_letter(image: str | Path | np.ndarray,
                      model_dir: str | Path | None = None) -> LetterPrediction:
    """Recognize one glyph, returning three candidate letters for user review."""
    normalized = preprocess_letter(image)
    return get_letter_recognizer(model_dir if model_dir is not None else active_letter_model_dir()).predict(normalized)
