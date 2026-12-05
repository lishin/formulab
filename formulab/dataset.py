"""Experiment table: one row per trial, columns are components and measured properties."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Dataset:
    components: list[str]
    properties: list[str]
    x: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    y: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float).reshape(-1, len(self.components))
        self.y = np.asarray(self.y, dtype=float).reshape(-1, len(self.properties))
        if len(self.x) != len(self.y):
            raise ValueError("x and y must have the same number of rows")

    def __len__(self) -> int:
        return len(self.x)

    @classmethod
    def from_csv(cls, path: str | Path, properties: list[str]) -> "Dataset":
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            raise ValueError(f"{path} has no data rows")
        missing = [p for p in properties if p not in rows[0]]
        if missing:
            raise ValueError(f"property columns not in {path}: {missing}")
        components = [c for c in rows[0] if c not in properties]
        x = [[float(r[c]) for c in components] for r in rows]
        y = [[float(r[p]) for p in properties] for r in rows]
        return cls(components, list(properties), np.array(x), np.array(y))

    def to_csv(self, path: str | Path) -> None:
        with open(path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(self.components + self.properties)
            for xr, yr in zip(self.x, self.y):
                writer.writerow([f"{v:.6g}" for v in (*xr, *yr)])

    def add(self, recipe: dict[str, float], measured: dict[str, float]) -> None:
        self.x = np.vstack([self.x, [recipe[c] for c in self.components]])
        self.y = np.vstack([self.y, [measured[p] for p in self.properties]])
