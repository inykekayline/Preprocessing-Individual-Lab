"""Shared settings: paths and the global random seed."""

from pathlib import Path

import numpy as np

# Root of the repository, resolved from this file so notebooks can run from any folder.
ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# One seed for every random step (MCAR injection, sampling, splits, resampling).
SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Seed numpy's legacy global RNG and return a new Generator with the same seed."""
    np.random.seed(seed)
    return np.random.default_rng(seed)


def ensure_dirs() -> None:
    """Create the data folders if they do not exist yet."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
