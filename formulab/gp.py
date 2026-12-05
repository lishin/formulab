"""Gaussian process regression with an ARD RBF kernel, numpy only."""
from __future__ import annotations

import numpy as np


def _rbf(a: np.ndarray, b: np.ndarray, lengthscale: np.ndarray) -> np.ndarray:
    a = a / lengthscale
    b = b / lengthscale
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    return np.exp(-0.5 * np.maximum(d2, 0.0))


class GaussianProcess:
    """Zero-mean GP on standardised targets.

    Hyperparameters (one shared lengthscale multiplier and the noise level) are
    chosen by maximising the log marginal likelihood over a small grid, which is
    robust for the tens-to-hundreds of experiments a lab typically has.
    """

    LENGTHSCALES = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0)
    NOISES = (1e-4, 1e-3, 1e-2, 5e-2, 0.15)

    def __init__(self) -> None:
        self.lengthscale: np.ndarray | None = None
        self.noise: float | None = None
        self.log_marginal_likelihood: float | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "GaussianProcess":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if x.ndim != 2 or len(x) != len(y):
            raise ValueError("x must be (n, d) and y must have n entries")
        if len(y) < 2:
            raise ValueError("need at least 2 observations")

        self._x_lo = x.min(0)
        span = x.max(0) - self._x_lo
        self._x_span = np.where(span > 0, span, 1.0)
        self._y_mean = y.mean()
        self._y_std = y.std() or 1.0
        xs = (x - self._x_lo) / self._x_span
        ys = (y - self._y_mean) / self._y_std

        best = None
        n, d = xs.shape
        for ls in self.LENGTHSCALES:
            scale = np.full(d, ls * np.sqrt(d))
            k = _rbf(xs, xs, scale)
            for noise in self.NOISES:
                try:
                    chol = np.linalg.cholesky(k + noise * np.eye(n))
                except np.linalg.LinAlgError:
                    continue
                alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, ys))
                lml = (
                    -0.5 * ys @ alpha
                    - np.log(np.diag(chol)).sum()
                    - 0.5 * n * np.log(2 * np.pi)
                )
                if best is None or lml > best[0]:
                    best = (lml, scale, noise, chol, alpha)
        if best is None:
            raise np.linalg.LinAlgError("kernel matrix is not positive definite")

        self.log_marginal_likelihood, self.lengthscale, self.noise, self._chol, self._alpha = best
        self._xs = xs
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return predictive mean and standard deviation in original units."""
        if self.lengthscale is None:
            raise RuntimeError("fit() must be called before predict()")
        x = np.atleast_2d(np.asarray(x, dtype=float))
        xs = (x - self._x_lo) / self._x_span
        k_star = _rbf(xs, self._xs, self.lengthscale)
        mean = k_star @ self._alpha
        v = np.linalg.solve(self._chol, k_star.T)
        var = np.maximum(1.0 + self.noise - (v * v).sum(0), 1e-12)
        return mean * self._y_std + self._y_mean, np.sqrt(var) * self._y_std
