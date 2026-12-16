"""Small command-line entry point for a Braille image."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import cv2

from braille.recognition.pipeline import PipelineConfig, run_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Recognize one line of Grade 1 Latin Braille.")
    parser.add_argument("image", type=Path, help="Path to JPG or PNG input")
    parser.add_argument("--config", type=Path, help="Use a custom recognition YAML file")
    parser.add_argument("--threshold", choices=("global", "otsu", "adaptive"))
    parser.add_argument("--threshold-value", type=int)
    parser.add_argument("--no-denoise", action="store_true")
    parser.add_argument("--save-debug", type=Path, help="Optional path to save the annotated image")
    args = parser.parse_args()
    try:
        config = PipelineConfig.from_settings(args.config)
        defaults = config.preprocessing
        config = replace(config, preprocessing=replace(
            defaults,
            threshold_method=args.threshold or defaults.threshold_method,
            threshold_value=(args.threshold_value if args.threshold_value is not None
                             else defaults.threshold_value),
            denoise=defaults.denoise and not args.no_denoise,
        ))
        result = run_pipeline(args.image, config)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    print(f"Text: {result.text}")
    print(f"Braille: {result.braille}")
    print(f"Dots: {len(result.dots)} | Cells: {len(result.cells)} | Time: {result.processing_time_ms:.2f} ms")
    if args.save_debug:
        args.save_debug.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.save_debug), result.debug_images["annotated"])
        print(f"Annotated image: {args.save_debug}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
