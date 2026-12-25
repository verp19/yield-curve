"""Forecasts of the curve from many dates in the past, their errors and the Diebold-Mariano test."""

from functools import partial

import numpy as np
import pandas as pd
from scipy import stats

from yieldcurve import models
from yieldcurve.data import MATURITIES

HORIZONS = [5, 21, 63]  # trading days: a week, a month, a quarter
WINDOW = 750            # days of history a model sees, about three years
STEP = 5                # days between two forecast dates
REFIT = 13              # parameters are estimated again on every 13th forecast date, once a quarter
FIRST = "2018-01-01"
DECAYS = np.arange(0.05, 2.0, 0.01)
COLUMNS = [str(maturity) for maturity in MATURITIES]
MODELS = ["random walk", "AR(1) by maturity", "two-step, AR(1)", "two-step, VAR(1)", "state space",
          "state space + key rate"]
BENCHMARK = MODELS[0]


def fit_error(curve, decay):
    """Root mean squared error of the Nelson-Siegel curve fitted day by day, in the units of the yields."""
    return np.sqrt(np.mean((curve - models.factors(curve, decay) @ models.loadings(decay).T) ** 2))


def choose_decay(curve):
    """The decay on the grid with which three factors fit the given curves best."""
    return DECAYS[np.argmin([fit_error(curve, decay) for decay in DECAYS])]


def lineup(decay):
    """Name of a model -> a function that fits it on a window of the curve and the key rate."""
    fits = [models.random_walk, models.ar1, partial(models.two_step, decay=decay, diagonal=True),
            partial(models.two_step, decay=decay), partial(models.StateSpace.fit, decay=decay),
            partial(models.StateSpace.fit, decay=decay, use_key=True)]
    return dict(zip(MODELS, fits, strict=True))


def backtest(frame, names=None):
    """One row per forecast date, horizon and model: the forecast of the 12 yields and the row it is for.

    A forecast made on a day uses the last WINDOW days up to and including that day. The decay of the
    two-step models is chosen on the days before FIRST.
    """
    curve, key, dates = frame[COLUMNS].values, frame["key"].values, frame["date"].values
    start = int(np.searchsorted(dates, np.datetime64(FIRST)))
    fits = lineup(choose_decay(curve[:start]))
    fits = {name: fits[name] for name in names or fits}
    rows = []
    for count, origin in enumerate(range(start, len(curve) - max(HORIZONS), STEP)):
        window = slice(origin - WINDOW + 1, origin + 1)
        if count % REFIT == 0:
            fitted = {name: fit(curve[window], key[window]) for name, fit in fits.items()}
        for name, model in fitted.items():
            path = model.path(curve[window], key[window], max(HORIZONS))
            rows += [[dates[origin], h, name, origin + h, *path[h - 1]] for h in HORIZONS]
    return pd.DataFrame(rows, columns=["date", "horizon", "model", "target", *COLUMNS])


def errors(forecasts, frame):
    """Forecast minus outcome, in percentage points."""
    out = forecasts.drop(columns="target")
    out[COLUMNS] -= frame[COLUMNS].values[forecasts["target"]]
    return out


def diebold_mariano(difference, lags):
    """Statistic and two-sided p-value of the test that two forecasts have the same expected loss.

    difference is the loss of one forecast minus the loss of the other, date by date. Forecasts for h days
    ahead made every STEP days overlap and their errors are correlated, so the variance of the mean is the
    Newey-West one with a Bartlett kernel and the given number of lags.
    """
    n, u = len(difference), difference - difference.mean()
    variance = u @ u / n
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (u[lag:] @ u[:-lag]) / n
    statistic = difference.mean() / np.sqrt(variance / n)
    return statistic, 2 * stats.norm.sf(abs(statistic))


def scores(errors):
    """RMSE by horizon, model and maturity, its ratio to the random walk and the test of the difference.

    The loss is the squared error. The column 'curve' is the mean over the 12 maturities.
    """
    squared = errors[COLUMNS] ** 2
    squared["curve"] = squared.mean(axis=1)
    squared = pd.concat([errors[["date", "horizon", "model"]], squared], axis=1)
    rows = []
    for horizon, group in squared.groupby("horizon"):
        for column in [*COLUMNS, "curve"]:
            loss = group.pivot(index="date", columns="model", values=column)
            for model in loss.columns.drop(BENCHMARK):
                # a forecast overlaps with those of the next horizon // STEP dates
                dm, p = diebold_mariano((loss[model] - loss[BENCHMARK]).values, horizon // STEP)
                rows.append({"horizon": horizon, "model": model, "maturity": column,
                             "rmse": np.sqrt(loss[model].mean()), "dm": dm, "p": p,
                             "ratio": np.sqrt(loss[model].mean() / loss[BENCHMARK].mean())})
            rows.append({"horizon": horizon, "model": BENCHMARK, "maturity": column,
                         "rmse": np.sqrt(loss[BENCHMARK].mean()), "ratio": 1.0})
    return pd.DataFrame(rows)
