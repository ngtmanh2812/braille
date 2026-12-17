"""Tests for CLI entry point, sample coverage, and training split verification."""

from __future__ import annotations

import string
import sys

import cv2
import numpy as np
import pytest

from braille.cli import main as cli_main
from braille.translation.renderer import render_braille
from scripts.generate_samples import DEFAULT_TEXTS


def test_default_texts_cover_all_26_letters_in_both_splits():
    test_letters = set("".join(text for i, text in enumerate(DEFAULT_TEXTS) if i % 5 == 0))
    dev_letters = set("".join(text for i, text in enumerate(DEFAULT_TEXTS) if i % 5 != 0))
    assert test_letters == set(string.ascii_lowercase)
    assert dev_letters == set(string.ascii_lowercase)


def test_cli_recognizes_image_and_saves_debug(tmp_path, monkeypatch, capsys):
    image, _ = render_braille("abc")
    image_path = tmp_path / "abc.png"
    debug_path = tmp_path / "debug.png"
    assert cv2.imwrite(str(image_path), image)
    monkeypatch.setattr(sys, "argv", ["braille", str(image_path), "--save-debug", str(debug_path)])
    assert cli_main() == 0
    captured = capsys.readouterr().out
    assert "Text: abc" in captured
    assert debug_path.is_file()


def test_load_original_splits_supports_max_train_per_class(tmp_path):
    pytest.importorskip("torch")
    from training.adapt_cnn import load_original_splits

    labels = np.repeat(np.arange(26, dtype=np.int64), 20)
    rng = np.random.default_rng(42)
    train_idx, val_idx = [], []
    for c in range(26):
        indices = rng.permutation(np.flatnonzero(labels == c))
        val_count = max(1, round(len(indices) * 0.10))
        val_idx.extend(indices[:val_count])
        train_idx.extend(indices[val_count:][:5])
    splits_path = tmp_path / "splits.npz"
    np.savez_compressed(splits_path, train=np.asarray(train_idx, dtype=np.int64),
                        validation=np.asarray(val_idx, dtype=np.int64))
    baseline = {
        "seed": 42,
        "train_count": len(train_idx),
        "validation_count": len(val_idx),
        "max_train_per_class": 5,
    }
    loaded_train, loaded_val = load_original_splits(splits_path, labels, baseline)
    np.testing.assert_array_equal(loaded_train, train_idx)
    np.testing.assert_array_equal(loaded_val, val_idx)
