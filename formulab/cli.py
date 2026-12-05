"""Command line: `formulab demo | evaluate | suggest`."""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

from . import simulate
from .dataset import Dataset
from .design import Component, DesignSpace, InverseDesigner, Target


def _parse_target(text: str) -> Target:
    """`hardness=70:80`, `viscosity=:1500`, `cure_time=10:`."""
    name, _, window = text.partition("=")
    low, sep, high = window.partition(":")
    if not name or not sep:
        raise argparse.ArgumentTypeError(f"target must look like name=low:high, got {text!r}")
    return Target(name, float(low) if low else -math.inf, float(high) if high else math.inf)


def _load_space(path: str | None, dataset: Dataset) -> DesignSpace:
    if path is None:
        comps = [
            Component(c, float(dataset.x[:, i].min()), float(dataset.x[:, i].max()))
            for i, c in enumerate(dataset.components)
        ]
        return DesignSpace(comps, total=float(np.median(dataset.x.sum(1))))
    with open(path) as fh:
        spec = json.load(fh)
    by_name = {c["name"]: c for c in spec["components"]}
    comps = [
        Component(n, by_name[n].get("low", 0.0), by_name[n].get("high", 1.0), by_name[n].get("cost", 0.0))
        for n in dataset.components
    ]
    return DesignSpace(comps, total=spec.get("total", 1.0))


def _print_suggestions(suggestions, properties) -> None:
    for rank, s in enumerate(suggestions, 1):
        recipe = "  ".join(f"{k}={v:.3f}" for k, v in s.recipe.items())
        pred = "  ".join(f"{p}={s.predicted[p][0]:.4g}±{s.predicted[p][1]:.2g}" for p in properties)
        print(f"#{rank}  P(in spec)={s.probability_in_spec:.2f}  cost={s.cost:.2f}")
        print(f"    recipe:    {recipe}")
        print(f"    predicted: {pred}")


def cmd_suggest(args) -> int:
    ds = Dataset.from_csv(args.data, args.properties.split(","))
    designer = InverseDesigner(_load_space(args.space, ds), ds, seed=args.seed).fit()
    suggestions = designer.suggest(args.target, n=args.n, cost_weight=args.cost_weight)
    if args.json:
        json.dump([s.__dict__ for s in suggestions], sys.stdout, indent=2)
        print()
    else:
        _print_suggestions(suggestions, ds.properties)
    return 0


def cmd_evaluate(args) -> int:
    ds = Dataset.from_csv(args.data, args.properties.split(","))
    report = InverseDesigner(_load_space(None, ds), ds).loo_report()
    print(f"leave-one-out over {len(ds)} experiments")
    for name, m in report.items():
        print(f"  {name:<14} rmse={m['rmse']:.4g}  mae={m['mae']:.4g}  r2={m['r2']:.3f}")
    return 0


def run_closed_loop(targets, rounds=6, batch=4, initial=12, seed=0, verbose=False):
    """Simulated campaign: suggest -> 'measure' -> refit. Returns (dataset, in-spec flag per trial)."""
    rng = np.random.default_rng(seed)
    space = DesignSpace(
        [Component(c, *simulate.BOUNDS[c], cost=simulate.COSTS[c]) for c in simulate.COMPONENTS]
    )
    x0 = space.sample(initial, rng)
    ds = Dataset(simulate.COMPONENTS, simulate.PROPERTIES, x0, simulate.measure(x0, rng))

    def in_spec(y):
        return all(t.low <= y[simulate.PROPERTIES.index(t.name)] <= t.high for t in targets)

    hits = [in_spec(y) for y in ds.y]
    for rnd in range(1, rounds + 1):
        designer = InverseDesigner(space, ds, seed=seed + rnd).fit()
        for s in designer.suggest(targets, n=batch):
            recipe = np.array([s.recipe[c] for c in simulate.COMPONENTS])
            y = simulate.measure(recipe, rng)[0]
            ds.add(s.recipe, dict(zip(simulate.PROPERTIES, y)))
            hits.append(in_spec(y))
        if verbose:
            done = sum(hits[-batch:])
            print(f"round {rnd}: {done}/{batch} suggested recipes measured in spec")
    return ds, hits


def cmd_demo(args) -> int:
    targets = [Target("hardness", 78, 86), Target("viscosity", 900, 1400), Target("cure_time", high=16)]
    print("target: hardness 78-86, viscosity 900-1400 cP, cure_time <= 16 min")
    ds, hits = run_closed_loop(targets, seed=args.seed, verbose=True)
    initial = 12
    print(f"random initial design: {sum(hits[:initial])}/{initial} in spec")
    print(f"model-guided trials:   {sum(hits[initial:])}/{len(hits) - initial} in spec")
    if args.out:
        ds.to_csv(args.out)
        print(f"wrote {len(ds)} experiments to {args.out}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="formulab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("suggest", help="propose recipes that meet property targets")
    p.add_argument("data", help="CSV of past experiments")
    p.add_argument("--properties", required=True, help="comma-separated measured columns")
    p.add_argument("--target", type=_parse_target, action="append", required=True, metavar="NAME=LOW:HIGH")
    p.add_argument("--space", help="JSON with component bounds and costs (default: observed range)")
    p.add_argument("-n", type=int, default=5)
    p.add_argument("--cost-weight", type=float, default=0.0, help="0..1, trade probability for cheaper recipes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_suggest)

    p = sub.add_parser("evaluate", help="leave-one-out accuracy of the property models")
    p.add_argument("data")
    p.add_argument("--properties", required=True)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("demo", help="closed-loop campaign against a simulated coating lab")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the resulting experiment table to CSV")
    p.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
