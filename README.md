# Can the OFZ yield curve be forecast better than "tomorrow equals today"?

The yield curve of Russian government bonds (OFZ) is twelve numbers a day, from three months to thirty
years. A standard way to forecast it is the dynamic Nelson-Siegel model: squeeze the curve into three
factors (level, slope, curvature), forecast the factors, unfold the curve back.

This project fits that model in two ways, by the two-step method of Diebold and Li and as a state space
model with a Kalman filter written here in numpy, and compares both with the forecast "the curve stays where
it is" on 440 forecast dates in 2018-2026, a week, a month and a quarter ahead.

**The answer is no.** For the curve as a whole the random walk has the lowest error at all three horizons.
The closest of the five other models is 2% worse a week ahead (an AR(1) for each maturity) and 4% and 7%
worse a month and a quarter ahead (the state space model), and these gaps are statistically significant.
What the three factors are good at is describing the curve, not predicting it.

![Yields and the key rate, the three factors, and the forecast error of five models](docs/results.png)

## Data

From cbr.ru: the zero-coupon yield curve at 12 maturities (0.25, 0.5, 0.75, 1, 2, 3, 5, 7, 10, 15, 20 and
30 years) on 3,265 trading days from 2014-01-06 to 2026-12-24, and the key rate of the Bank of Russia. The
curve is computed by Moscow Exchange from the OFZ market and published by the bank.

There is no curve between 2022-02-25 and 2022-03-21: the exchange did not trade bonds. Days are counted in
trading days, so a forecast made before the break lands after it.

The data is not stored here, `python -m yieldcurve.data` downloads it, one request per year.

## Three factors

In the Nelson-Siegel form a yield at maturity τ is

    y(τ) = level + slope * (1 - exp(-λτ)) / (λτ) + curvature * ((1 - exp(-λτ)) / (λτ) - exp(-λτ))

The level moves all maturities alike, the slope is the short end minus the long end, the curvature lifts
the middle. The decay λ is the only non-linear parameter. It was chosen on the 1,004 days before 2018 as the
value with the best fit, 0.35, which puts the peak of the curvature at 5.1 years.

Three numbers reproduce twelve yields with an error of 14.4 basis points before 2018 and 15.9 after. The fit
is worst at three months, 30 basis points, and between 5 and 19 elsewhere. The factors are close to what
one would compute by hand: the level has a correlation of 0.98 with the 30-year yield, the slope 0.90 with
the 3-month yield minus the 10-year one, the curvature 0.72 with twice the 2-year yield minus those two.

**The slope is the stance of the central bank.** Its correlation with the key rate minus the level is 0.93.
It is positive, that is the curve is inverted, on 36% of days. The inversions that lasted at least a quarter:

| from | to | trading days | peak of the slope | key rate: start, highest, end |
|---|---|---|---|---|
| 2014-12-08 | 2015-07-06 | 141 | 6.6 on 2014-12-23 | 9.5, 17, 11.5 |
| 2016-02-25 | 2016-11-24 | 190 | 2.0 on 2016-06-07 | 11, 11, 10 |
| 2022-01-11 | 2022-06-09 | 88 | 7.2 on 2022-02-24 | 8.5, 20, 11 |
| 2023-10-23 | 2024-02-09 | 78 | 2.1 on 2024-01-10 | 13, 16, 16 |
| 2024-04-17 | 2025-07-16 | 318 | 11.6 on 2024-12-05 | 16, 21, 20 |

An inverted curve says the market expects the key rate to fall, and over a year it mostly does: 250 trading
days after an inverted day the key rate was lower in 74% of cases, by 1.39 points on average. After the other
days it was lower in 44% of cases and rose by 1.72 points on average. The correlation of the slope with the
change of the key rate over the next year is -0.62. This is a description of 13 years with five episodes,
not a tested forecast.

## Models

All of them are linear in a state x: `curve = Z x` and `x[t+1] = c + A x[t]`.

- **random walk**: the state is the curve and it does not move
- **AR(1) by maturity**: each yield returns to its own mean
- **two-step, AR(1)**: Diebold and Li. Factors by least squares day by day with the fixed decay, then an
  AR(1) for each factor
- **two-step, VAR(1)**: the same with a full 3 x 3 matrix, so that factors can drive each other
- **state space**: the factors are unobserved, the yields carry noise, each factor is an AR(1) with a
  persistence between 0 and 1, the shocks of the factors are correlated. The decay and 13 other parameters
  are found together by maximum likelihood, the state on the forecast date comes from the Kalman filter
- **state space + key rate**: the key rate of the day enters the equation of each factor. Over the forecast
  horizon it is held at its last value

## Forecasts

Every five trading days from January 2018 each model sees the last 750 days, about three years, and
forecasts the curve 5, 21 and 63 trading days ahead. Parameters are estimated again on every 13th forecast
date, about once a quarter, 34 times in all. Between two estimations only the state is updated.

RMSE over all 12 maturities relative to the random walk. In brackets the p-value of the Diebold-Mariano
test of equal squared error, with Newey-West errors because forecasts for overlapping periods are correlated.

| model | 1 week | 1 month | 1 quarter |
|---|---|---|---|
| random walk, RMSE in basis points | 39 | 83 | 148 |
| AR(1) by maturity | 1.021 (0.006) | 1.087 (<0.001) | 1.201 (0.001) |
| two-step, AR(1) | 1.096 (<0.001) | 1.081 (0.021) | 1.095 (0.182) |
| two-step, VAR(1) | 1.126 (<0.001) | 1.186 (<0.001) | 1.307 (0.005) |
| state space | 1.069 (<0.001) | 1.041 (<0.001) | 1.072 (0.007) |
| state space + key rate | 1.111 (<0.001) | 1.168 (<0.001) | 1.293 (<0.001) |

One month ahead by maturity:

| model | 3 months | 1 year | 3 years | 10 years |
|---|---|---|---|---|
| random walk, RMSE in basis points | 121 | 98 | 79 | 60 |
| AR(1) by maturity | 1.086 | 1.097 | 1.104 | 1.055 |
| two-step, AR(1) | 0.977 | 1.119 | 1.147 | 1.107 |
| two-step, VAR(1) | 1.115 | 1.215 | 1.217 | 1.186 |
| state space | 0.976 | 1.085 | 1.048 | 1.020 |
| state space + key rate | 1.084 | 1.241 | 1.204 | 1.102 |

- **A pull to the mean of the window is what hurts.** The AR(1) by maturity starts from the observed curve
  and differs from the random walk only by that pull: 2% worse at a week, 9% at a month, 20% at a quarter.
- **Maximum likelihood is better than two steps**, 1.04-1.07 against 1.08-1.10 with the same AR(1) form
  of the dynamics, and steadier: by year its ratio a quarter ahead stays between 0.925 and 1.142, that of
  the two-step model between 0.920 and 1.478.
- **A full matrix makes it worse.** Six more coefficients estimated on three years of data cost 3 to 21
  points of the ratio.
- **A week ahead the factor models lose because of the fit, not the dynamics.** They start from the
  three-factor curve, which is 16 basis points away from the real one, when the curve moves by 39 in a week.
  Adding that error to a random walk gives a ratio of 1.080 at a week, 1.018 at a month and 1.006 at a
  quarter. So at a week the state space model (1.069) loses nothing beyond the fit, and at a quarter almost
  all of its 7% comes from the dynamics.
- **The estimated return to the mean is slow and still too fast.** In the last window half of a deviation
  of the level is gone in 265 days, of the slope in 204, of the curvature in 135. A quarter ahead that is
  a small move away from the random walk, and on average it does not pay.

## What does not hold

- **Nothing beats the random walk.** Out of 180 comparisons (5 models, 12 maturities, 3 horizons) a model
  has a lower RMSE in 4, all at the 3-month maturity and none significant (p from 0.35 to 0.84). The state
  space model is ahead on the whole curve in two years of nine a month and a quarter ahead (2020 and 2023)
  and in none a week ahead.
- **The key rate helps in the sample and hurts out of it.** In the last window it raises the likelihood
  (likelihood ratio 9.4 with 3 parameters, p = 0.02), yet the forecasts with it are 11% to 29% behind the
  random walk. Holding the key rate still for a quarter is a crude assumption.
- **The curve is not raw data.** It is itself a smooth curve that the exchange fits to the bond market, so
  a forecast of it is not yet a forecast of the price of a bond.
- Three factors are not enough for the short end: 30 basis points of error at three months. A fourth factor
  was not tried.
- The state space model is a simple one: the same noise variance at all maturities, no cross effects
  between factors, Gaussian shocks. The filter is tested against statsmodels, the estimates are not compared
  with another package.
- Squared error is decided by a few dates: the 22 worst of 440 give 50% of the squared error of the random
  walk a month ahead, and 9 of them are in 2022. The test relies on a normal approximation and on forecasts
  that overlap, so its p-values are rough.
- The window of 750 days, the step of 5 and the quarterly re-estimation were fixed before the comparison and
  not tuned. Only the decay of the two-step models was chosen, on 2014-2017.
- Only point forecasts are scored. Forecast intervals, forward rates as a competitor and the money made or
  lost on a forecast are outside this project.

## Where this is useful

Anyone who brings a forecast of OFZ yields, for a budget, a stress test or a trading idea, can be asked the
question of this page first: is it better than no change? The first row of the table is the bar and also
the size of the uncertainty, 83 basis points a month ahead for the curve and 60 for the 10-year yield.
The three factors remain a compact language for scenarios: a shift, a twist and a bend of the curve
instead of twelve numbers.

## Structure

```
yieldcurve/data.py       download and parse the curve and the key rate from cbr.ru
yieldcurve/models.py     Nelson-Siegel loadings, the Kalman filter, the six models
yieldcurve/evaluate.py   forecasts from past dates, RMSE, the Diebold-Mariano test
yieldcurve/report.py     the numbers and the figure of this page
```

Tests check the loadings at their limits, the Kalman filter and the test statistic against statsmodels,
maximum likelihood on simulated data, and that a forecast does not change when the future changes.

```
pip install -r requirements.txt -r requirements-dev.txt
python -m yieldcurve.data
python -m yieldcurve.report
pytest
```

The report takes about a minute and a half, most of it in maximum likelihood.

## References

- Nelson C., Siegel A. (1987). Parsimonious modeling of yield curves. Journal of Business 60.
- Diebold F., Li C. (2006). Forecasting the term structure of government bond yields. Journal of
  Econometrics 130.
- Diebold F., Rudebusch G., Aruoba S. (2006). The macroeconomy and the yield curve: a dynamic latent factor
  approach. Journal of Econometrics 131.
- Diebold F., Mariano R. (1995). Comparing predictive accuracy. Journal of Business and Economic
  Statistics 13.
- Newey W., West K. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation
  consistent covariance matrix. Econometrica 55.
- Durbin J., Koopman S. (2012). Time series analysis by state space methods. Oxford University Press.
