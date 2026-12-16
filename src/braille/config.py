"""Workspace paths and YAML configuration shared by the project entry points."""

from pathlib import Path


_source_root = Path(__file__).resolve().parents[2]
PROJECT_ROOT = _source_root if (_source_root / "src" / "braille").is_dir() else Path.cwd()
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EMNIST_DIR = DATA_DIR / "raw" / "emnist_letters"
PERSONAL_DIR = DATA_DIR / "personal"
EXPERIMENTS_DIR = OUTPUTS_DIR / "experiments"
BASELINE_MODEL = MODELS_DIR / "cnn" / "baseline.pt"
PERSONALIZED_MODEL = MODELS_DIR / "cnn" / "personalized.pt"
TROCR_MODEL_DIR = MODELS_DIR / "trocr"


def load_settings(name: str, path: Path | None = None) -> dict:
    """Read a workspace settings file; installed packages can use code defaults."""
    if path is None:
        path = PROJECT_ROOT / "configs" / f"{name}.yaml"
        if not path.is_file():
            return {}

    import yaml

    with path.open(encoding="utf-8") as file:
        values = yaml.safe_load(file)
    if not isinstance(values, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return values
