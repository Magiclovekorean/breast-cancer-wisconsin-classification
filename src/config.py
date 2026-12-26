"""Hyperparameters and configuration for data downloading, preprocessing and training."""

from pathlib import Path


def get_project_root() -> Path:
    """Finds the project root by searching upward from this file for pyproject.toml.

    Returns:
        The project root directory path.
    """
    path = Path(__file__).resolve().parent
    while path.name != "" and not (path / "pyproject.toml").exists():
        path = path.parent
    return path


PROJECT_ROOT = get_project_root()
DATASET_OUTPUT_DIR = PROJECT_ROOT / "data"
DATASET_OUTPUT_FILE = DATASET_OUTPUT_DIR / "data.csv"
RANDOM_STATE_SHUFFLE = 42
