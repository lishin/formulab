import math

import numpy as np
import pytest

from formulab import Component, Dataset, DesignSpace, GaussianProcess, InverseDesigner, Target
from formulab import simulate
from formulab.cli import main, run_closed_loop


def test_gp_interpolates_smooth_function():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, (40, 2))
    f = lambda a: np.sin(3 * a[:, 0]) + a[:, 1] ** 2
    gp = GaussianProcess().fit(x, f(x))
    xt = rng.uniform(0.1, 0.9, (200, 2))
    mean, std = gp.predict(xt)
    assert np.sqrt(((mean - f(xt)) ** 2).mean()) < 0.05
    assert (std > 0).all()


def test_gp_uncertainty_grows_away_from_data():
    x = np.linspace(0, 1, 10)[:, None]
    gp = GaussianProcess().fit(x, np.sin(4 * x[:, 0]))
    _, near = gp.predict([[0.5]])
    _, far = gp.predict([[5.0]])
    assert far[0] > 3 * near[0]


def test_gp_rejects_bad_input():
    with pytest.raises(ValueError):
        GaussianProcess().fit(np.zeros((3, 2)), np.zeros(4))
    with pytest.raises(RuntimeError):
        GaussianProcess().predict([[0.0]])


def test_design_space_samples_are_feasible():
    space = DesignSpace([Component(c, *simulate.BOUNDS[c]) for c in simulate.COMPONENTS])
    samples = space.sample(2000, np.random.default_rng(0))
    assert all(space.contains(s) for s in samples)
    # tight bounds are still explored up to their limits
    assert samples[:, 3].max() > 0.12


def test_infeasible_space_is_rejected():
    with pytest.raises(ValueError):
        DesignSpace([Component("a", 0, 0.3), Component("b", 0, 0.3)])


def test_dataset_csv_roundtrip(tmp_path):
    ds = Dataset(["a", "b"], ["y"], [[0.25, 0.75], [0.5, 0.5]], [[1.5], [2.5]])
    path = tmp_path / "d.csv"
    ds.to_csv(path)
    back = Dataset.from_csv(path, ["y"])
    assert back.components == ["a", "b"]
    np.testing.assert_allclose(back.x, ds.x)
    np.testing.assert_allclose(back.y, ds.y)


def test_probability_in_spec_matches_window():
    rng = np.random.default_rng(0)
    space = DesignSpace([Component("a"), Component("b")])
    x = space.sample(30, rng)
    ds = Dataset(["a", "b"], ["y"], x, 10 * x[:, :1])
    designer = InverseDesigner(space, ds).fit()
    probe = np.array([[0.8, 0.2], [0.2, 0.8]])
    prob = designer.probability_in_spec(probe, [Target("y", 7, 9)])
    assert prob[0] > 0.95 and prob[1] < 0.05
    assert designer.probability_in_spec(probe, [Target("y")]) == pytest.approx([1.0, 1.0])


def test_suggestions_are_feasible_diverse_and_cost_aware():
    rng = np.random.default_rng(0)
    space = DesignSpace(
        [Component(c, *simulate.BOUNDS[c], cost=simulate.COSTS[c]) for c in simulate.COMPONENTS]
    )
    x = space.sample(60, rng)
    ds = Dataset(simulate.COMPONENTS, simulate.PROPERTIES, x, simulate.measure(x))
    designer = InverseDesigner(space, ds).fit()
    targets = [Target("hardness", 70, 90)]
    plain = designer.suggest(targets, n=4)
    assert len(plain) == 4
    for s in plain:
        assert space.contains(np.array(list(s.recipe.values())))
    for i, a in enumerate(plain):
        for b in plain[i + 1 :]:
            assert max(abs(a.recipe[c] - b.recipe[c]) for c in a.recipe) >= 0.02
    cheap = designer.suggest(targets, n=4, cost_weight=0.8)
    assert np.mean([s.cost for s in cheap]) < np.mean([s.cost for s in plain])


def test_closed_loop_beats_random_design():
    targets = [Target("hardness", 78, 86), Target("viscosity", 900, 1400), Target("cure_time", high=16)]
    # Only ~0.006% of the design space meets this spec, so random search essentially never hits it.
    _, hits = run_closed_loop(targets, rounds=6, batch=4, initial=12, seed=0)
    random_rate = sum(hits[:12]) / 12
    guided_rate = sum(hits[12:]) / len(hits[12:])
    assert guided_rate >= 0.2
    assert guided_rate > random_rate


def test_loo_report_is_accurate_on_simulated_lab():
    rng = np.random.default_rng(3)
    space = DesignSpace([Component(c, *simulate.BOUNDS[c]) for c in simulate.COMPONENTS])
    x = space.sample(40, rng)
    ds = Dataset(simulate.COMPONENTS, simulate.PROPERTIES, x, simulate.measure(x))
    report = InverseDesigner(space, ds).loo_report()
    assert report["hardness"]["r2"] > 0.8
    assert all(math.isfinite(m["rmse"]) for m in report.values())


def test_cli_suggest_and_evaluate(tmp_path, capsys):
    out = tmp_path / "trials.csv"
    assert main(["demo", "--out", str(out)]) == 0
    assert main(["evaluate", str(out), "--properties", "hardness,viscosity,cure_time"]) == 0
    assert main(
        ["suggest", str(out), "--properties", "hardness,viscosity,cure_time",
         "--target", "hardness=78:86", "--target", "cure_time=:16", "-n", "2"]
    ) == 0
    text = capsys.readouterr().out
    assert "P(in spec)" in text and "rmse" in text
