"""Inverse design: propose recipes whose predicted properties hit a target window."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .dataset import Dataset
from .gp import GaussianProcess


@dataclass(frozen=True)
class Component:
    name: str
    low: float = 0.0
    high: float = 1.0
    cost: float = 0.0  # per unit fraction

    def __post_init__(self) -> None:
        if not 0.0 <= self.low <= self.high:
            raise ValueError(f"{self.name}: need 0 <= low <= high")


@dataclass(frozen=True)
class Target:
    """Acceptable window for one property. Use -inf / inf for one-sided specs."""

    name: str
    low: float = -math.inf
    high: float = math.inf

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError(f"{self.name}: low > high")


@dataclass
class DesignSpace:
    """Bounded component fractions that must sum to ``total`` (a mixture)."""

    components: list[Component]
    total: float = 1.0

    def __post_init__(self) -> None:
        lo = sum(c.low for c in self.components)
        hi = sum(c.high for c in self.components)
        if not lo - 1e-9 <= self.total <= hi + 1e-9:
            raise ValueError(
                f"bounds are infeasible: fractions can sum to [{lo:g}, {hi:g}], need {self.total:g}"
            )

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.components]

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw n feasible recipes (hit-and-run from Dirichlet starts)."""
        low = np.array([c.low for c in self.components])
        high = np.array([c.high for c in self.components])
        free = self.total - low.sum()
        room = high - low
        out = np.empty((n, len(low)))
        filled = 0
        while filled < n:
            w = rng.dirichlet(np.full(len(low), rng.choice([0.3, 1.0, 3.0])), size=2 * n) * free
            # Redistribute overflow above each upper bound onto components with headroom.
            for _ in range(len(low)):
                over = np.maximum(w - room, 0.0)
                if not over.any():
                    break
                w = np.minimum(w, room)
                head = room - w
                share = head / np.maximum(head.sum(1, keepdims=True), 1e-12)
                w = w + share * over.sum(1, keepdims=True)
            ok = (w <= room + 1e-9).all(1)
            take = w[ok][: n - filled]
            out[filled : filled + len(take)] = take + low
            filled += len(take)
        return out

    def contains(self, recipe: np.ndarray, tol: float = 1e-6) -> bool:
        low = np.array([c.low for c in self.components])
        high = np.array([c.high for c in self.components])
        return bool(
            (recipe >= low - tol).all()
            and (recipe <= high + tol).all()
            and abs(recipe.sum() - self.total) <= tol
        )


@dataclass
class Suggestion:
    recipe: dict[str, float]
    predicted: dict[str, tuple[float, float]]  # property -> (mean, std)
    probability_in_spec: float
    cost: float
    score: float


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


class InverseDesigner:
    """Fits one GP per property and ranks candidate recipes.

    The acquisition is the joint probability that every property lands inside
    its target window (properties treated as independent), optionally traded
    off against raw material cost.
    """

    LOG_RANGE = 5.0  # model log(y) for positive properties spanning more than this ratio

    def __init__(self, space: DesignSpace, dataset: Dataset, seed: int | None = 0) -> None:
        if dataset.components != space.names:
            raise ValueError(
                f"dataset components {dataset.components} do not match design space {space.names}"
            )
        self.space = space
        self.dataset = dataset
        self.rng = np.random.default_rng(seed)
        self.models: dict[str, GaussianProcess] = {}
        self.log_scaled: set[str] = set()

    def fit(self) -> "InverseDesigner":
        self.models, self.log_scaled = {}, set()
        for i, name in enumerate(self.dataset.properties):
            y = self.dataset.y[:, i]
            if y.min() > 0 and y.max() / y.min() >= self.LOG_RANGE:
                self.log_scaled.add(name)
                y = np.log(y)
            self.models[name] = GaussianProcess().fit(self.dataset.x, y)
        return self

    def _predict_model_space(self, recipes: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        if not self.models:
            self.fit()
        return {name: gp.predict(recipes) for name, gp in self.models.items()}

    def predict(self, recipes: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Mean and standard deviation per property, in the property's own units."""
        out = {}
        for name, (mean, std) in self._predict_model_space(recipes).items():
            if name in self.log_scaled:
                median = np.exp(mean)
                mean, std = median, median * std  # delta-method approximation
            out[name] = (mean, std)
        return out

    def probability_in_spec(self, recipes: np.ndarray, targets: list[Target]) -> np.ndarray:
        preds = self._predict_model_space(recipes)
        prob = np.ones(len(recipes))
        for t in targets:
            if t.name not in preds:
                raise KeyError(f"no model for property {t.name!r}")
            mean, std = preds[t.name]
            low, high = t.low, t.high
            if t.name in self.log_scaled:
                low = math.log(low) if low > 0 else -math.inf
                high = math.log(high) if high > 0 else -math.inf
            upper = _norm_cdf((high - mean) / std) if math.isfinite(high) else float(high > 0)
            lower = _norm_cdf((low - mean) / std) if math.isfinite(low) else 0.0
            prob = prob * np.clip(upper - lower, 0.0, 1.0)
        return prob

    def suggest(
        self,
        targets: list[Target],
        n: int = 5,
        candidates: int = 20000,
        cost_weight: float = 0.0,
        min_distance: float = 0.02,
    ) -> list[Suggestion]:
        """Return up to n diverse recipes ranked by probability of meeting every target."""
        if not targets:
            raise ValueError("at least one target is required")
        pool = self.space.sample(candidates, self.rng)
        prob = self.probability_in_spec(pool, targets)
        cost = pool @ np.array([c.cost for c in self.space.components])
        span = cost.max() - cost.min()
        cost_penalty = (cost - cost.min()) / span if span > 0 else np.zeros_like(cost)
        score = prob * (1.0 - cost_weight * cost_penalty)

        preds = self.predict(pool)
        picked: list[int] = []
        for idx in np.argsort(-score):
            if all(np.abs(pool[idx] - pool[j]).max() >= min_distance for j in picked):
                picked.append(int(idx))
            if len(picked) == n:
                break
        return [
            Suggestion(
                recipe={c: float(v) for c, v in zip(self.space.names, pool[i])},
                predicted={p: (float(m[i]), float(s[i])) for p, (m, s) in preds.items()},
                probability_in_spec=float(prob[i]),
                cost=float(cost[i]),
                score=float(score[i]),
            )
            for i in picked
        ]

    def loo_report(self) -> dict[str, dict[str, float]]:
        """Leave-one-out error per property, to judge whether the model can be trusted."""
        out: dict[str, dict[str, float]] = {}
        n = len(self.dataset)
        for i, name in enumerate(self.dataset.properties):
            y = self.dataset.y[:, i]
            use_log = y.min() > 0 and y.max() / y.min() >= self.LOG_RANGE
            errs = []
            for k in range(n):
                keep = np.arange(n) != k
                gp = GaussianProcess().fit(self.dataset.x[keep], np.log(y[keep]) if use_log else y[keep])
                pred = gp.predict(self.dataset.x[k : k + 1])[0][0]
                errs.append((np.exp(pred) if use_log else pred) - y[k])
            errs_a = np.array(errs)
            ss_tot = ((y - y.mean()) ** 2).sum()
            out[name] = {
                "rmse": float(np.sqrt((errs_a**2).mean())),
                "mae": float(np.abs(errs_a).mean()),
                "r2": float(1.0 - (errs_a**2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
            }
        return out
