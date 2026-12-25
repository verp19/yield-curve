"""The numbers and the figure of the README.

    python -m yieldcurve.report
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from yieldcurve import data, evaluate, models
from yieldcurve.evaluate import BENCHMARK, COLUMNS, FIRST, HORIZONS, WINDOW

DOCS = Path(__file__).resolve().parent.parent / "docs"
SHOWN = ["0.25", "1", "3", "10", "curve"]
FACTORS = ["level", "slope", "curvature"]
LONG = 63   # an inversion shorter than a quarter is not listed
YEAR = 250  # trading days


def describe(frame):
    dates, curve, key = frame["date"], frame[COLUMNS].values, frame["key"]
    print(f"{len(frame)} trading days, {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}, "
          f"{len(COLUMNS)} maturities from {COLUMNS[0]} to {COLUMNS[-1]} years")
    gap = dates.diff().dt.days.idxmax()
    print(f"the longest break: no curve between {dates[gap - 1]:%Y-%m-%d} and {dates[gap]:%Y-%m-%d}")
    print(f"yields from {curve.min():.2f} to {curve.max():.2f}, "
          f"key rate from {key.min():.2f} to {key.max():.2f}\n")


def nelson_siegel(frame, start):
    """The decay chosen before the test period, the factors of every day with it, and how well they fit."""
    curve = frame[COLUMNS].values
    decay = evaluate.choose_decay(curve[:start])
    beta = pd.DataFrame(models.factors(curve, decay), columns=FACTORS)
    print(f"decay chosen on the {start} days before {FIRST}: {decay:.2f}, "
          f"the curvature loading peaks at {1.79 / decay:.1f} years")
    before, after = evaluate.fit_error(curve[:start], decay), evaluate.fit_error(curve[start:], decay)
    print(f"error of the three-factor curve, basis points: {100 * before:.1f} before {FIRST}, "
          f"{100 * after:.1f} after")
    missed = np.sqrt(np.mean((curve - beta.values @ models.loadings(decay).T) ** 2, axis=0))
    print("  by maturity:", ", ".join(f"{m} y {100 * e:.0f}" for m, e in zip(COLUMNS, missed, strict=True)))
    proxies = {"level": frame["30"], "slope": frame["0.25"] - frame["10"],
               "curvature": 2 * frame["2"] - frame["0.25"] - frame["10"]}
    print("correlation of a factor with plain yields (30 y; 0.25 y - 10 y; 2 * 2 y - 0.25 y - 10 y):",
          ", ".join(f"{name} {beta[name].corr(proxy):.2f}" for name, proxy in proxies.items()))
    print()
    return decay, beta


def inversions(frame, beta):
    """Days on which the slope factor is positive: the short end of the fitted curve is above the long end."""
    slope, key, dates = beta["slope"], frame["key"], frame["date"]
    inverted = slope > 0
    print(f"the slope factor is positive on {inverted.mean():.0%} of days")
    print(f"correlation of the slope factor with the key rate minus the level factor: "
          f"{slope.corr(key - beta['level']):.2f}")
    print(f"inversions of at least {LONG} days in a row")
    for _, days in slope[inverted].groupby((inverted != inverted.shift()).cumsum()):
        if len(days) >= LONG:
            first, last = days.index[0], days.index[-1]
            print(f"  {dates[first]:%Y-%m-%d} to {dates[last]:%Y-%m-%d}, {len(days)} days, "
                  f"peak {days.max():.1f} on {dates[days.idxmax()]:%Y-%m-%d}, key rate {key[first]:.2f} at "
                  f"the start, {key.loc[first:last].max():.2f} at the highest, {key[last]:.2f} at the end")
    change = (key.shift(-YEAR) - key).dropna()
    now = inverted[change.index]
    for label, days in [("inverted", change[now]), ("other", change[~now])]:
        print(f"key rate {YEAR} days after {label} days: lower on {(days < 0).mean():.0%}, "
              f"higher on {(days > 0).mean():.0%}, mean change {days.mean():+.2f}")
    print(f"correlation of the slope factor with the change of the key rate: {change.corr(slope):.2f}\n")


def last_window(frame, decay):
    """What maximum likelihood finds in the last window, and whether the key rate adds to the likelihood."""
    curve, key = frame[COLUMNS].values[-WINDOW:], frame["key"].values[-WINDOW:]
    plain = models.StateSpace.fit(curve, key, decay)
    with_key = models.StateSpace.fit(curve, key, decay, use_key=True)
    a = np.diag(plain.A)
    print(f"state space model on the last {WINDOW} days: decay {plain.decay:.2f}, "
          f"noise {100 * plain.noise:.1f} basis points")
    for name, value in zip(FACTORS, a, strict=True):
        print(f"  {name}: persistence {value:.4f} a day, half of a deviation is gone in "
              f"{np.log(0.5) / np.log(value):.0f} days")
    ratio = 2 * (with_key.filter(curve, key)[0] - plain.filter(curve, key)[0])
    print(f"  likelihood ratio for the key rate: {ratio:.1f} with 3 parameters, "
          f"p = {stats.chi2.sf(ratio, 3):.2f}\n")


def by_horizon(table, value, maturity="curve"):
    wide = table[table["maturity"] == maturity].pivot(index="model", columns="horizon", values=value)
    return wide.loc[evaluate.MODELS]


def by_year(errors, horizon):
    """RMSE of the whole curve over that of the random walk, by year of the forecast date."""
    errors = errors[errors["horizon"] == horizon]
    years = {year: by_horizon(evaluate.scores(group), "ratio")[horizon]
             for year, group in errors.groupby(errors["date"].dt.year)}
    return pd.DataFrame(years).T.drop(columns=BENCHMARK)


def figure(frame, beta, table):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    dates = frame["date"]

    ax = axes[0]
    ax.plot(dates, frame["1"], color="tab:blue", lw=0.8, label="1 year")
    ax.plot(dates, frame["10"], color="tab:red", lw=0.8, label="10 years")
    ax.plot(dates, frame["key"], color="black", lw=1.2, drawstyle="steps-post", label="key rate")
    ax.fill_between(dates, 0, 1, where=beta["slope"] > 0, transform=ax.get_xaxis_transform(), color="0.9")
    ax.set_ylabel("% a year")
    ax.set_title("Yields and the key rate, inversions in grey")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1]
    for name, color in zip(FACTORS, ["black", "tab:blue", "tab:orange"], strict=True):
        ax.plot(dates, beta[name], color=color, lw=0.8, label=name)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("percentage points")
    ax.set_title("The three Nelson-Siegel factors")
    ax.legend(frameon=False, loc="lower left")

    ax = axes[2]
    ratio = by_horizon(table, "ratio").drop(index=BENCHMARK)
    colors = ["tab:gray", "tab:orange", "tab:orange", "tab:blue", "tab:blue"]
    ticks = range(len(HORIZONS))
    for model, color, line in zip(ratio.index, colors, ["--", "-", ":", "-", ":"], strict=True):
        ax.plot(ticks, ratio.loc[model], line, marker="o", color=color, label=model)
    ax.axhline(1, color="black", lw=1)
    ax.set_xticks(ticks, ["1 week", "1 month", "1 quarter"])
    ax.set_ylabel("RMSE relative to a random walk")
    ax.set_title(f"Forecasts of the whole curve, {FIRST[:4]}-{dates.max():%Y}")
    ax.legend(frameon=False)

    fig.tight_layout()
    DOCS.mkdir(exist_ok=True)
    fig.savefig(DOCS / "results.png", dpi=150)


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.3f}".format)
    frame = data.load()
    start = int(np.searchsorted(frame["date"].values, np.datetime64(FIRST)))
    describe(frame)
    decay, beta = nelson_siegel(frame, start)
    inversions(frame, beta)
    last_window(frame, decay)

    forecasts = evaluate.backtest(frame)
    errors = evaluate.errors(forecasts, frame)
    table = evaluate.scores(errors)
    made = forecasts["date"]
    count = made.nunique()
    print(f"{count} forecast dates from {made.min():%Y-%m-%d} to {made.max():%Y-%m-%d}, every "
          f"{evaluate.STEP} trading days, parameters estimated {-(-count // evaluate.REFIT)} times\n")

    walk = table[table["model"] == BENCHMARK].pivot(index="horizon", columns="maturity", values="rmse")
    print("RMSE of the random walk, basis points, by horizon in days and maturity in years")
    print((100 * walk[SHOWN]).round(0).astype(int).to_string())
    missed = evaluate.fit_error(frame[COLUMNS].values[start:], decay)
    print("the whole curve with the error of the three-factor curve added, over the random walk:",
          ", ".join(f"{np.hypot(walk['curve'][h], missed) / walk['curve'][h]:.3f}" for h in HORIZONS))
    loss = errors[(errors["model"] == BENCHMARK) & (errors["horizon"] == 21)].set_index("date")[COLUMNS] ** 2
    loss = loss.mean(axis=1).sort_values(ascending=False)
    worst = loss.iloc[:len(loss) // 20]
    print(f"the {len(worst)} worst forecast dates of the random walk a month ahead give "
          f"{worst.sum() / loss.sum():.0%} of its squared error, by year:",
          worst.index.year.value_counts().sort_index().to_dict(), "\n")
    for maturity in SHOWN:
        print(f"RMSE over RMSE of the random walk, {maturity}")
        print(by_horizon(table, "ratio", maturity).to_string(), "\n")
        print(f"Diebold-Mariano test against the random walk, p-value, {maturity}")
        print(by_horizon(table, "p", maturity).drop(index=BENCHMARK).to_string(), "\n")
    better = table[(table["maturity"] != "curve") & (table["ratio"] < 1)]
    cases = len(COLUMNS) * len(HORIZONS) * (len(evaluate.MODELS) - 1)
    print(f"Lower RMSE than the random walk in {len(better)} of {cases} cases (model, maturity, horizon)")
    print(better[["model", "maturity", "horizon", "ratio", "p"]].to_string(index=False), "\n")
    for horizon in HORIZONS:
        print(f"RMSE of the whole curve over that of the random walk by year, {horizon} days ahead")
        print(by_year(errors, horizon).to_string(), "\n")
    figure(frame, beta, table)


if __name__ == "__main__":
    main()
