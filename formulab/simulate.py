"""Synthetic epoxy-coating 'lab' used by the examples and tests in place of a real bench."""
from __future__ import annotations

import numpy as np

COMPONENTS = ["resin", "hardener", "filler", "plasticizer", "solvent"]
PROPERTIES = ["hardness", "viscosity", "cure_time"]
BOUNDS = {
    "resin": (0.30, 0.70),
    "hardener": (0.05, 0.30),
    "filler": (0.00, 0.35),
    "plasticizer": (0.00, 0.15),
    "solvent": (0.00, 0.25),
}
COSTS = {"resin": 4.2, "hardener": 6.5, "filler": 0.8, "plasticizer": 3.1, "solvent": 1.4}


def measure(recipe: np.ndarray, rng: np.random.Generator | None = None, noise: float = 0.01) -> np.ndarray:
    """Ground-truth response surface with interactions and measurement noise."""
    r = np.atleast_2d(recipe)
    resin, hard, fill, plast, solv = r.T
    ratio = hard / np.maximum(resin, 1e-9)
    stoich = np.exp(-(((ratio - 0.35) / 0.18) ** 2))
    hardness = 35 + 45 * stoich + 60 * fill - 110 * plast - 40 * solv
    viscosity = 300 * np.exp(4.5 * fill + 1.2 * resin - 6.0 * solv - 2.0 * plast)
    cure_time = 8 + 30 * np.exp(-8 * hard) + 25 * solv + 10 * fill
    y = np.column_stack([hardness, viscosity, cure_time])
    if rng is not None and noise > 0:
        y = y * (1.0 + noise * rng.standard_normal(y.shape))
    return y
