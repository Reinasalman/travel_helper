"""Shared helpers.

Deterministic seeding is centralised here so every entry point (runner, tests,
demo) reproduces the same numbers across the three RNGs we rely on: Python's
``random``, NumPy and PyTorch. See the PyTorch reproducibility note:
https://pytorch.org/docs/stable/notes/randomness.html
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, *, deterministic: bool = True) -> None:
    """Seed the Python, NumPy and (when installed) PyTorch random generators.

    Parameters
    ----------
    seed:
        Non-negative integer applied to every generator.
    deterministic:
        When ``True`` also request deterministic cuDNN behaviour. This is a
        no-op on CPU-only machines and keeps CPU runs bit-reproducible.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")

    os.environ["PYTHONHASHSEED"] = str(int(seed))
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # torch is optional for the histogram-only pipeline
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
