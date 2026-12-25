import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.tsa.statespace.kalman_filter import KalmanFilter

from yieldcurve import evaluate, models
from yieldcurve.data import DATA, MATURITIES, load, table

needs_data = pytest.mark.skipif(not (DATA / "curve.csv").exists(), reason="run python -m yieldcurve.data")


def simulate(model, days, rng, key=None):
    """A path of curves from a state space model, started at the target of its factors."""
    key = np.zeros(days) if key is None else key
    x = np.linalg.solve(np.eye(3) - model.A, model.c)
    curve = np.empty((days, len(model.Z)))
    for t in range(days):
        curve[t] = model.Z @ x + model.noise * rng.standard_normal(len(model.Z))
        x = model.c + model.A @ x + model.g * key[t] + rng.multivariate_normal(np.zeros(3), model.Q)
    return curve


def example(decay=0.5, a=(0.98, 0.95, 0.9), b=(0.0, 0.0, 0.0)):
    a, m, b = np.array(a), np.array([8.0, -1.0, 0.5]), np.array(b)
    Q = np.array([[0.010, -0.004, 0.0], [-0.004, 0.020, 0.0], [0.0, 0.0, 0.040]])
    return models.StateSpace(models.loadings(decay), (1 - a) * m, np.diag(a), (1 - a) * b, Q, 0.05, decay)


def test_table_reads_dates_and_decimal_commas():
    html = "<table><tr><th>Дата</th><th>0,25</th><th>0,5</th></tr><tr><td>10.01.2014</td><td>5,84</td>" \
           "<td>6,02</td></tr><tr><td>09.01.2014</td><td class='right'>5,51</td><td>5,87</td></tr></table>"
    frame = table(html, ["date", "0.25", "0.5"])
    assert frame["0.25"].tolist() == [5.51, 5.84]
    assert frame["date"].iloc[0] == pd.Timestamp("2014-01-09")


def test_loadings_at_the_ends_and_at_a_known_point():
    short, known, long = models.loadings(0.5, [1e-9, 2.0, 1e9])
    assert short == pytest.approx([1, 1, 0], abs=1e-6)
    assert long == pytest.approx([1, 0, 0], abs=1e-6)
    assert known == pytest.approx([1, 1 - np.exp(-1), 1 - 2 * np.exp(-1)])
    grid = np.linspace(0.1, 30, 3000)
    assert grid[np.argmax(models.loadings(0.5, grid)[:, 2])] == pytest.approx(1.79 / 0.5, abs=0.02)


def test_factors_of_an_exact_nelson_siegel_curve():
    beta = np.array([[9.0, -2.0, 1.0], [7.0, 3.0, -1.5]])
    curve = beta @ models.loadings(0.4).T
    assert models.factors(curve, 0.4) == pytest.approx(beta)
    # the slope factor is the short end minus the long end, so it is positive for an inverted curve
    assert np.sign(curve[:, 0] - curve[:, -1]) == pytest.approx(np.sign(beta[:, 1]))
    assert models.factors(curve + 1, 0.4) == pytest.approx(beta + [1, 0, 0])


def test_var1_recovers_parameters():
    rng = np.random.default_rng(0)
    c, A = np.array([0.1, -0.2]), np.array([[0.9, 0.05], [0.0, 0.8]])
    x = np.zeros((20_000, 2))
    for t in range(len(x) - 1):
        x[t + 1] = c + A @ x[t] + 0.1 * rng.standard_normal(2)
    for estimate, truth in zip(models.var1(x), [c, A, 0.01 * np.eye(2)], strict=True):
        assert estimate == pytest.approx(truth, abs=0.02)
    assert models.var1(x, diagonal=True)[1][0, 1] == 0


@pytest.mark.parametrize("days", [3, 400])
def test_kalman_filter_matches_statsmodels(days):
    # 3 days end before the covariance of the state settles, 400 days go through the fast part as well
    rng = np.random.default_rng(1)
    model = example(b=(0.5, -0.3, 0.1))
    key = 8 + np.cumsum(rng.standard_normal(days)) * 0.1
    curve = simulate(model, days, rng, key)
    drift = model.c + np.outer(key, model.g)
    H, mean, cov = 0.05**2 * np.eye(12), np.array([8.0, -1.0, 0.5]), np.diag([1.0, 2.0, 3.0])
    loglik, state = models.kalman(curve, model.Z, H, model.A, model.Q, drift, mean, cov)

    reference = KalmanFilter(k_endog=12, k_states=3, k_posdef=3)
    reference.bind(curve)
    reference["design"], reference["obs_cov"] = model.Z, H
    reference["transition"], reference["selection"], reference["state_cov"] = model.A, np.eye(3), model.Q
    reference["state_intercept"] = drift.T
    reference.initialize_known(mean, cov)
    result = reference.filter()
    assert loglik == pytest.approx(result.llf, rel=1e-9)
    assert state == pytest.approx(result.filtered_state[:, -1], abs=1e-8)


def test_maximum_likelihood_recovers_decay_persistence_and_noise():
    truth = example()
    curve = simulate(truth, 1500, np.random.default_rng(2))
    found = models.StateSpace.fit(curve, np.zeros(len(curve)), decay=0.25)
    assert found.decay == pytest.approx(truth.decay, rel=0.03)
    assert np.diag(found.A) == pytest.approx(np.diag(truth.A), abs=0.03)
    assert found.noise == pytest.approx(truth.noise, rel=0.03)
    assert found.Q == pytest.approx(truth.Q, abs=0.004)
    key = np.zeros(len(curve))
    assert found.filter(curve, key)[0] >= truth.filter(curve, key)[0]
    other_start = models.StateSpace.fit(curve, key, decay=0.9)
    assert other_start.filter(curve, key)[0] == pytest.approx(found.filter(curve, key)[0], abs=0.01)
    assert other_start.path(curve, key, 63) == pytest.approx(found.path(curve, key, 63), abs=0.005)


def test_key_rate_can_only_raise_the_likelihood():
    rng = np.random.default_rng(3)
    key = 8 + np.cumsum(rng.standard_normal(500)) * 0.1
    curve = simulate(example(a=(0.9, 0.9, 0.9), b=(1.0, -0.5, 0.0)), 500, rng, key)
    without = models.StateSpace.fit(curve, key, decay=0.5)
    with_key = models.StateSpace.fit(curve, key, decay=0.5, use_key=True)
    assert with_key.filter(curve, key)[0] > without.filter(curve, key)[0] + 10
    assert with_key.g == pytest.approx([0.1, -0.05, 0.0], abs=0.03)
    assert without.g == pytest.approx(0)


def test_paths_of_the_simple_models():
    rng = np.random.default_rng(4)
    curve, key = 8 + np.cumsum(rng.standard_normal((300, 12)), axis=0) * 0.05, np.full(300, 7.5)
    assert models.random_walk(curve, key).path(curve, key, 63) == pytest.approx(np.tile(curve[-1], (63, 1)))
    model = models.ar1(curve, key)
    slope, mean = np.diag(model.A), model.c / (1 - np.diag(model.A))
    assert model.path(curve, key, 21)[-1] == pytest.approx(mean + slope**21 * (curve[-1] - mean))
    # a model on three factors starts from the fitted curve, not from the observed one
    exact = np.array([[9.0, -2.0, 1.0]]) @ models.loadings(0.4).T
    still = models.Linear(models.loadings(0.4), np.zeros(3), np.eye(3), np.zeros(3))
    assert still.path(exact, key, 5)[-1] == pytest.approx(exact[0])


def test_diebold_mariano_matches_a_regression_with_hac_errors():
    rng = np.random.default_rng(5)
    difference = 0.1 + np.convolve(rng.standard_normal(505), np.ones(6) / 6, mode="valid")
    statistic, p = evaluate.diebold_mariano(difference, 5)
    reference = sm.OLS(difference, np.ones(len(difference))).fit(
        cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": False})
    assert statistic == pytest.approx(reference.tvalues[0])
    assert p == pytest.approx(reference.pvalues[0])


def synthetic(days=400, seed=6):
    """Curves from a state space model on business days around the start of the test period."""
    rng = np.random.default_rng(seed)
    key = 8 + np.cumsum(rng.standard_normal(days)) * 0.05
    curve = simulate(example(), days, rng, key)
    frame = pd.DataFrame(curve, columns=evaluate.COLUMNS)
    frame.insert(0, "date", pd.bdate_range("2017-01-02", periods=days))
    return frame.assign(key=key)


def test_a_forecast_does_not_change_when_the_future_changes(monkeypatch):
    monkeypatch.setattr(evaluate, "WINDOW", 120)
    monkeypatch.setattr(evaluate, "REFIT", 8)
    frame = synthetic()
    forecasts = evaluate.backtest(frame)
    assert set(forecasts["model"]) == set(evaluate.MODELS)

    # after the second estimation of the parameters and before the third
    cut = forecasts["date"].unique()[12]
    future = frame["date"] > cut
    changed = frame.copy()
    changed.loc[future, evaluate.COLUMNS] += np.random.default_rng(7).standard_normal((future.sum(), 12))
    changed.loc[future, "key"] += 3
    again = evaluate.backtest(changed)
    before = forecasts["date"] <= cut
    pd.testing.assert_frame_equal(forecasts[before], again[before])
    assert not np.allclose(forecasts.loc[~before, evaluate.COLUMNS], again.loc[~before, evaluate.COLUMNS])


def test_errors_of_the_random_walk_are_the_changes_of_the_curve():
    frame = synthetic()
    forecasts = evaluate.backtest(frame, [evaluate.BENCHMARK])
    errors = evaluate.errors(forecasts, frame)
    curve = frame[evaluate.COLUMNS].values
    for horizon in evaluate.HORIZONS:
        rows = errors[errors["horizon"] == horizon]
        origin = np.searchsorted(frame["date"].values, rows["date"].values)
        assert rows[evaluate.COLUMNS].values == pytest.approx(curve[origin] - curve[origin + horizon])
    table = evaluate.scores(errors)
    assert (table["ratio"] == 1).all() and len(table) == 3 * 13


@needs_data
def test_downloaded_curve_is_complete():
    frame = load()
    assert frame["date"].is_monotonic_increasing and frame["date"].is_unique
    assert frame.notna().all().all() and len(frame) > 3000
    assert list(frame.columns[1:13]) == [str(maturity) for maturity in MATURITIES]
    # the exchange did not trade bonds from 28 February to 18 March 2022
    assert not frame["date"].between("2022-02-26", "2022-03-20").any()
    assert frame[evaluate.COLUMNS].values.min() > 3 and frame[evaluate.COLUMNS].values.max() < 25
