# formulab

Inverse formulation design for materials and chemicals labs. Give it the table of
experiments you have already run and the property window you need; it fits a
Gaussian process per property and returns the recipes most likely to land in spec.

Numpy is the only dependency. No GPU, no model training service.

## Why

A coatings, adhesives, battery-slurry or polymer lab runs tens of trials per week and
most of them miss spec. The data that predicts the next trial is the lab's own notebook,
which no general model has seen. `formulab` turns that table into ranked next experiments.

## Install

```bash
pip install -e ".[dev]"
```

## Use

```bash
# Rank next recipes for a target window (low:high, either side optional)
formulab suggest examples/coating_trials.csv \
  --properties hardness,viscosity,cure_time \
  --space examples/space.json \
  --target hardness=78:86 --target viscosity=900:1400 --target cure_time=:16

# Check whether the models can be trusted (leave-one-out error per property)
formulab evaluate examples/coating_trials.csv --properties hardness,viscosity,cure_time

# Closed-loop campaign against the built-in simulated coating lab
formulab demo
```

The CSV has one row per experiment. Every column not named in `--properties` is a
component fraction. `--space` sets bounds and cost per component; without it the
observed range is used.

```python
from formulab import Component, Dataset, DesignSpace, InverseDesigner, Target

ds = Dataset.from_csv("trials.csv", ["hardness", "viscosity"])
space = DesignSpace([Component("resin", 0.3, 0.7, cost=4.2), ...])
designer = InverseDesigner(space, ds).fit()
for s in designer.suggest([Target("hardness", 78, 86)], n=5, cost_weight=0.3):
    print(s.recipe, s.probability_in_spec)
```

## How it works

| Step | What happens |
| --- | --- |
| Model | One GP per property, ARD-free RBF kernel, hyperparameters by marginal likelihood. Positive properties spanning more than 5x are modelled in log space. |
| Candidates | Feasible recipes sampled inside the bounds with fractions summing to the mixture total. |
| Ranking | Joint probability that every property falls in its window, optionally discounted by raw material cost. |
| Diversity | Suggestions in one batch differ by at least 2 points in some component. |

## Result on the simulated lab

The demo target (hardness 78-86, viscosity 900-1400, cure time <= 16) is met by about
0.006% of the design space. Starting from 12 random trials, 6 rounds of 4 suggestions
put 6 to 10 of 24 guided trials in spec across seeds 0-3. The simulator is synthetic;
it shows the loop works, not how it performs on your chemistry.

## Limits

- Mixture variables only. Process parameters (temperature, time) work if you add them
  as columns and widen `total`, but there is no dedicated support yet.
- Properties are treated as independent when computing the joint probability.
- GP cost grows as n^3; fine up to a few thousand experiments.

## Test

```bash
pytest -q
```

MIT licence.
