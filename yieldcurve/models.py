"""Forecasting models of the yield curve.

A model is fitted on a window of history: an array of yields, days by maturities, and the key rate on the
same days. Every model is linear in a state x,

    curve[t] = Z x[t],    x[t+1] = c + A x[t] + g * key[t],

and they differ in what the state is and how the parameters are found. Only the last model uses the key
rate, in the others g is zero. The time step is one trading day.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from yieldcurve.data import MATURITIES

TRIL = np.tril_indices(3)


def loadings(decay, maturities=MATURITIES):
    """Nelson-Siegel loadings of a yield on the level, the slope and the curvature (Diebold and Li, 2006).

    The level moves all maturities alike. The slope loading is 1 at maturity zero and dies out at the rate
    decay, so the slope factor is the short end minus the long end. The curvature loading is zero at both
    ends and is the largest at a maturity of 1.79 / decay years.
    """
    x = decay * np.asarray(maturities, dtype=float)
    slope = (1 - np.exp(-x)) / x
    return np.column_stack([np.ones_like(x), slope, slope - np.exp(-x)])


def factors(curve, decay):
    """Least squares of the curve of each day on the loadings: a row of level, slope, curvature per day."""
    return np.linalg.lstsq(loadings(decay), curve.T, rcond=None)[0].T


def var1(x, diagonal=False):
    """Least squares for x[t+1] = c + A x[t] + u. Returns c, A and the covariance of u.

    With diagonal=True every series depends on its own past only.
    """
    n, k = x.shape
    c, A = np.zeros(k), np.zeros((k, k))
    for i in range(k):
        own = [i] if diagonal else list(range(k))
        coef = np.linalg.lstsq(np.column_stack([np.ones(n - 1), x[:-1, own]]), x[1:, i], rcond=None)[0]
        c[i], A[i, own] = coef[0], coef[1:]
    u = x[1:] - c - x[:-1] @ A.T
    return c, A, u.T @ u / len(u)


def kalman(Y, Z, H, A, Q, c, mean, cov):
    """Log-likelihood of Y, and the state on the last day given all of Y, for the Gaussian model

        Y[t] = Z x[t] + e[t],  e ~ N(0, H);    x[t+1] = c[t] + A x[t] + u[t],  u ~ N(0, Q).

    mean and cov describe x[0] before Y[0] is seen. The matrices do not change in time, so the covariance of
    the state settles after a few days. From that day the gain is fixed, the forecast of the state is a
    linear recursion and all the errors are found at once, which makes the likelihood several times cheaper.
    """
    n, k = Y.shape
    x, P, t, settled = mean, cov, 0, False
    loglik = -0.5 * n * k * np.log(2 * np.pi)
    while t < n and not settled:
        F = Z @ P @ Z.T + H
        F_inverse = np.linalg.inv(F)
        gain = P @ Z.T @ F_inverse
        log_det = np.linalg.slogdet(F)[1]
        P_next = A @ (P - gain @ Z @ P) @ A.T + Q
        settled = np.abs(P_next - P).max() < 1e-12
        P = P_next
        error = Y[t] - Z @ x
        loglik -= 0.5 * (log_det + error @ F_inverse @ error)
        filtered = x + gain @ error
        x = c[t] + A @ filtered
        t += 1
    if t < n:
        step, push = A - A @ gain @ Z, c[t:] + Y[t:] @ (A @ gain).T
        states = np.empty((n - t, len(x)))
        for i in range(n - t):
            states[i] = x
            x = push[i] + step @ x
        errors = Y[t:] - states @ Z.T
        loglik -= 0.5 * ((n - t) * log_det + np.einsum("ti,ij,tj", errors, F_inverse, errors))
        filtered = states[-1] + gain @ errors[-1]
    return loglik, filtered


@dataclass
class Linear:
    """The model of the module docstring. The state of today is the least squares fit of the last curve."""
    Z: np.ndarray
    c: np.ndarray
    A: np.ndarray
    g: np.ndarray

    def state(self, curve, key):
        return np.linalg.lstsq(self.Z, curve[-1], rcond=None)[0]

    def path(self, curve, key, horizon):
        """The curve on days 1 ... horizon after the window. The key rate is held at its last value."""
        x, out = self.state(curve, key), np.empty((horizon, len(self.Z)))
        for day in range(horizon):
            x = self.c + self.A @ x + self.g * key[-1]
            out[day] = self.Z @ x
        return out


def random_walk(curve, key):
    """Tomorrow equals today: the state is the curve itself and it does not move."""
    n = curve.shape[1]
    return Linear(np.eye(n), np.zeros(n), np.eye(n), np.zeros(n))


def ar1(curve, key):
    """Every maturity is pulled to its own mean of the window."""
    c, A, _ = var1(curve, diagonal=True)
    return Linear(np.eye(len(c)), c, A, np.zeros(len(c)))


def two_step(curve, key, decay, diagonal=False):
    """Diebold and Li (2006): the three factors by least squares day by day, then a regression on them.

    With diagonal=True it is an AR(1) for each factor, the version they forecast with. Otherwise a VAR(1).
    """
    c, A, _ = var1(factors(curve, decay), diagonal=diagonal)
    return Linear(loadings(decay), c, A, np.zeros(3))


@dataclass
class StateSpace(Linear):
    """The factors as an unobserved state with noise in both equations:

        curve[t] = Z x[t] + e[t],                   e ~ N(0, noise**2 I)
        x[t+1] = c + a x[t] + g key[t] + u[t],      u ~ N(0, Q)

    Each factor is an AR(1) with its own persistence a between 0 and 1, and a = 1 is a random walk. The
    decay inside Z and all the other parameters are found together by maximum likelihood, the state on the
    forecast date comes from the Kalman filter (Diebold, Rudebusch and Aruoba, 2006).
    """
    Q: np.ndarray
    noise: float
    decay: float

    def filter(self, curve, key):
        # The prior for the first day of a window: where the least squares factors of the window are
        prior = factors(curve, self.decay)
        H, drift = self.noise**2 * np.eye(len(self.Z)), self.c + np.outer(key, self.g)
        return kalman(curve, self.Z, H, self.A, self.Q, drift, prior.mean(axis=0), np.cov(prior.T))

    def state(self, curve, key):
        return self.filter(curve, key)[1]

    @classmethod
    def fit(cls, curve, key, decay, use_key=False):
        """Maximum likelihood, started from the two-step estimates with the given decay.

        The search is over log decay, d, a, g, the Cholesky root of Q and log noise, where the equation of
        the state is written around the means of the window: x[t+1] - m = d + a (x[t] - m) + g (key[t] - k).
        In this form d and a do not move together and the search is several times shorter. With the key rate
        the search goes on from the estimates without it, so the likelihood can only rise.
        """
        beta = factors(curve, decay)
        centre = beta.mean(axis=0)
        d, A, Q = var1(beta - centre, diagonal=True)
        noise = (curve - beta @ loadings(decay).T).std()
        theta = np.concatenate([[np.log(decay)], d, np.clip(np.diag(A), 0, 1), np.zeros(3),
                                np.linalg.cholesky(Q)[TRIL], [np.log(noise)]])
        bounds = [(None, None)] * 4 + [(0, 1)] * 3 + [(0, 0)] * 3 + [(None, None)] * 7

        def build(theta):
            decay, d, a, g = np.exp(theta[0]), theta[1:4], theta[4:7], theta[7:10]
            root = np.zeros((3, 3))
            root[TRIL] = theta[10:16]
            c = d + (1 - a) * centre - g * key.mean()
            return cls(loadings(decay), c, np.diag(a), g, root @ root.T, np.exp(theta[16]), decay)

        def loss(theta):
            return -build(theta).filter(curve, key)[0]

        theta = minimize(loss, theta, method="L-BFGS-B", bounds=bounds).x
        if use_key:
            bounds[7:10] = [(None, None)] * 3
            theta = minimize(loss, theta, method="L-BFGS-B", bounds=bounds).x
        return build(theta)
