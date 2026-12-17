"""Generate labeled synthetic black-dot-on-white Braille images.

Generated images are useful for software development and controlled experiments;
they do not represent the appearance of real embossed Braille paper.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from braille.config import DATA_DIR
from braille.translation.renderer import render_braille


DEFAULT_TEXTS = [
    "quartz", "abc", "hello", "world", "braille",
    "sphinx", "python", "vision", "sample", "dots",
    "jackdaws", "matrix", "recognize", "pattern", "computer",
    "fable", "student", "project", "quickly", "fox",
    "movingly", "jumps", "lazy", "wizard", "bright",
]


def render_text(text: str, *, dot_spacing: int = 18, radius: int = 6,
                margin: int = 24, angle: float = 0, brightness: int = 0,
                contrast: float = 1.0, noise_std: float = 0, gradient: float = 0,
                seed: int = 0) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Render lowercase letters as filled black dots, with optional image variation."""
    text = text.lower()
    image, centers = render_braille(text, dot_spacing=dot_spacing, radius=radius, margin=margin)
    height, width = image.shape
    if angle:
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        mapped = cv2.transform(np.asarray(centers, dtype=np.float32).reshape(1, -1, 2), matrix)[0]
        centers = [(float(x), float(y)) for x, y in mapped]
    working = image.astype(np.float32)
    if contrast != 1.0:
        working = 255.0 - (255.0 - working) * float(contrast)
    if gradient:
        ramp = np.linspace(-abs(gradient), abs(gradient), width, dtype=np.float32)[None, :]
        if gradient < 0:
            ramp = ramp[:, ::-1]
        working = working + ramp
    if brightness:
        working = working + float(brightness)
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        working = working + rng.normal(0, noise_std, image.shape)
    image = np.clip(working, 0, 255).astype(np.uint8)
    return image, centers


def generate_dataset(output_dir: Path, texts: list[str] | None = None,
                     seed: int = 42, variations_per_text: int = 6) -> Path:
    """Create grouped development/test data and a CSV manifest without group leakage."""
    texts = texts or DEFAULT_TEXTS
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(seed)
    # Split is made at source text/group level. All augmented versions of a source
    # sequence therefore stay together in development or test.
    test_ids = {text for index, text in enumerate(texts) if index % 5 == 0}
    for group_index, text in enumerate(texts):
        split = "test" if text in test_ids else "development"
        for variant in range(variations_per_text):
            dot_spacing, radius, margin = 18, 6, 24
            angle = 0.0
            brightness = 0
            contrast = 1.0
            noise_std = 0.0
            gradient = 0.0
            if variant == 1:
                # Dark / under-exposed scan: breaks fixed global=127.
                angle = float(rng.uniform(-1.5, 1.5))
                brightness = int(rng.integers(-125, -100))
                noise_std = 3.0
            elif variant == 2:
                # Strong uneven shadow gradient: breaks global and Otsu, tests adaptive.
                angle = float(rng.uniform(-1.5, 1.5))
                brightness = -45
                gradient = float(rng.choice([-95.0, 95.0]))
                noise_std = 2.0
            elif variant == 3:
                # Faint / low-contrast print: dots stay above global=127.
                angle = float(rng.uniform(-1.5, 1.5))
                contrast = float(rng.uniform(0.32, 0.42))
                noise_std = 2.0
            elif variant == 4:
                # Heavy sensor noise + skew: tests Gaussian denoising.
                angle = float(rng.uniform(-2.5, 2.5))
                brightness = int(rng.integers(-15, 16))
                noise_std = float(rng.choice([26.0, 32.0]))
            elif variant >= 5:
                # Multi-scale geometry + mild shadow.
                dot_spacing, radius, margin = (12, 4, 18) if group_index % 2 == 0 else (26, 8, 32)
                angle = float(rng.uniform(-2.0, 2.0))
                gradient = float(rng.choice([-35.0, 35.0]))
                noise_std = 5.0
            image, centers = render_text(
                text, dot_spacing=dot_spacing, radius=radius, margin=margin,
                angle=angle, brightness=brightness, contrast=contrast,
                noise_std=noise_std, gradient=gradient,
                seed=seed + group_index * 100 + variant,
            )
            filename = f"{group_index:03d}_{text}_{variant:02d}.png"
            folder = output_dir / split
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / filename), image)
            rows.append({
                "path": str(Path(split) / filename), "text": text, "source_id": text,
                "split": split, "variant": variant, "angle_degrees": angle,
                "brightness_offset": brightness, "noise_std": noise_std,
                "dot_centers_json": json.dumps(centers),
            })
    manifest = output_dir / "labels.csv"
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "synthetic" / "generated")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variations", type=int, default=6)
    parser.add_argument("--texts", nargs="*", default=None)
    args = parser.parse_args()
    manifest = generate_dataset(args.output, args.texts, args.seed, args.variations)
    print(f"Generated labeled synthetic data: {manifest}")


if __name__ == "__main__":
    main()
