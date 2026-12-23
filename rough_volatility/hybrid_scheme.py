"""Hybrid scheme with a finite memory window for Gaussian Volterra processes.

The process is

    X_t = int g(t - s) dW_s,    g(u) = sqrt(2H) u^(H - 1/2) exp(-rate u),

where W is a standard Brownian motion and the integral runs over the last
`horizon` units of time. Two cases matter here:

* rate = 0, horizon = t: the Riemann-Liouville process started at 0,
  with variance t^(2H). Its increments are not stationary, so it is not fBm.
* rate > 0, horizon = inf: a stationary process with a tempered (gamma) kernel.

The scheme is that of Bennedsen, Lunde and Pakkanen (2017), Finance and
Stochastics 21(4), 931-965, for constant volatility and kappa in {0, 1}. With
step D and a window of N cells it replaces X_t by

    near * eta + sum_{k=1}^{N} far_k * xi_k,

    xi_k = W_{t-(k-1)D} - W_{t-kD}            (Brownian increments)
    eta  = int_{t-D}^{t} (t - s)^(H-1/2) dW_s  (exact integral on the newest cell).

kappa = 1 uses eta on the newest cell, where the kernel is singular; kappa = 0
uses only Brownian increments.
"""

from typing import NamedTuple

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import gamma, gammainc, gammaincc, hyp2f1


class MeanSquareError(NamedTuple):
    """The two parts of E|X_t - scheme|^2. They add up exactly: no cross term."""

    discretisation: float  # lags inside the window
    truncation: float  # lags beyond the window

    @property
    def total(self):
        return self.discretisation + self.truncation


def kernel(lag, hurst, rate=0.0):
    return np.sqrt(2 * hurst) * lag ** (hurst - 0.5) * np.exp(-rate * lag)


def kernel_energy(start, stop, hurst, rate=0.0):
    """Integral of g(u)^2 over (start, stop): the variance carried by those lags."""
    return 2 * hurst * _integrate(start, stop, 2 * hurst - 1, 2 * rate)


def evaluation_points(n_cells, hurst):
    """Points b_k in [k-1, k] that minimise the error (Bennedsen et al., Prop. 2.8).

    b_k^(H-1/2) is the average of y^(H-1/2) over [k-1, k].
    """
    alpha = hurst - 0.5
    cells = np.arange(1, n_cells + 1)
    averages = (cells ** (alpha + 1) - (cells - 1) ** (alpha + 1)) / (alpha + 1)
    return averages ** (1 / alpha)


def scheme_weights(step, window, hurst, rate=0.0, kappa=1, points="optimal"):
    """Return (near, far), the weights of eta and of xi_1, ..., xi_N."""
    if points == "optimal":
        lags = step * evaluation_points(window, hurst)
    else:
        lags = step * np.arange(1, window + 1)
    far = kernel(lags, hurst, rate)
    if kappa == 0:
        return 0.0, far
    far[0] = 0.0
    return np.sqrt(2 * hurst) * np.exp(-rate * step), far


def mean_square_error(step, window, horizon, hurst, rate=0.0, kappa=1, points="optimal"):
    """Exact E|X_t - scheme|^2, split into discretisation and truncation.

    Both X_t and the scheme are integrals of deterministic functions against the
    same Brownian motion, so by the Ito isometry the error is the integral of
    (g - g_scheme)^2 over all lags.
    """
    _check(step, window, horizon, hurst, rate, kappa, points)
    alpha = hurst - 0.5
    near, far = scheme_weights(step, window, hurst, rate, kappa, points)

    # Newest cell, in closed form because g is singular at lag 0.
    # Exactly one of near and far[0] is non-zero.
    scale = np.sqrt(2 * hurst)
    first = (
        kernel_energy(0, step, hurst, rate)
        - 2 * near * scale * _integrate(0, step, 2 * alpha, rate)
        + near**2 * _integrate(0, step, 2 * alpha, 0)
        - 2 * far[0] * scale * _integrate(0, step, alpha, rate)
        + far[0] ** 2 * step
    )

    # Older cells, where g is smooth: Gauss-Legendre quadrature on each cell.
    nodes, node_weights = np.polynomial.legendre.leggauss(16)
    lags = step * (np.arange(2, window + 1)[:, None] - 0.5 + 0.5 * nodes)
    others = 0.5 * step * np.sum(node_weights * (kernel(lags, hurst, rate) - far[1:, None]) ** 2)

    return MeanSquareError(max(first, 0.0) + others, kernel_energy(window * step, horizon, hurst, rate))


def riemann_liouville_covariance(times, hurst):
    """Covariance matrix of the rate = 0 process started at 0."""
    times = np.asarray(times, dtype=float)
    alpha = hurst - 0.5
    early = np.minimum(times[:, None], times[None, :])
    late = np.maximum(times[:, None], times[None, :])
    return (
        2 * hurst / (alpha + 1) * early ** (alpha + 1) * late**alpha
        * hyp2f1(-alpha, 1, alpha + 2, early / late)
    )


def simulate_hybrid(n_steps, step, window, hurst, rate=0.0, kappa=1, points="optimal", n_paths=1, rng=None):
    """Simulate the scheme at 0, step, ..., n_steps * step; one path per row.

    The process starts at 0. For a stationary start (rate > 0), simulate
    `window` extra steps and drop them.
    """
    horizon = n_steps * step
    _check(step, min(window, n_steps), horizon, hurst, rate, kappa, points)
    rng = np.random.default_rng() if rng is None else rng
    near, far = scheme_weights(step, window, hurst, rate, kappa, points)

    # (xi, eta) on each cell: a bivariate normal vector, independent across cells.
    covariance = step ** (hurst + 0.5) / (hurst + 0.5)
    slope = covariance / step
    residual = np.sqrt(step ** (2 * hurst) / (2 * hurst) - slope * covariance)
    xi = np.sqrt(step) * rng.standard_normal((n_paths, n_steps))
    eta = slope * xi + residual * rng.standard_normal((n_paths, n_steps))

    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 1:] = near * eta + fftconvolve(xi, far[None, :], axes=1)[:, :n_steps]
    return paths


def sample_errors(step, window, horizon, hurst, rate=0.0, kappa=1, points="optimal", n_samples=1, rng=None):
    """Draw samples of X_t - scheme, with X_t exact.

    (X_t, eta, xi_1, ..., xi_N) is a Gaussian vector with known covariance, so
    X_t and the scheme are sampled jointly by Cholesky factorisation. This checks
    `mean_square_error` by Monte Carlo.
    """
    _check(step, window, horizon, hurst, rate, kappa, points)
    rng = np.random.default_rng() if rng is None else rng
    alpha, scale = hurst - 0.5, np.sqrt(2 * hurst)
    edges = step * np.arange(window + 1)

    cov = np.diag([kernel_energy(0, horizon, hurst, rate), step ** (2 * hurst) / (2 * hurst)] + [step] * window)
    cov[0, 1] = scale * _integrate(0, step, 2 * alpha, rate)
    cov[0, 2:] = scale * _integrate(edges[:-1], edges[1:], alpha, rate)
    cov[1, 2] = step ** (alpha + 1) / (alpha + 1)
    cov += np.triu(cov, 1).T

    near, far = scheme_weights(step, window, hurst, rate, kappa, points)
    sample = rng.standard_normal((n_samples, window + 2)) @ np.linalg.cholesky(cov).T
    return sample[:, 0] - near * sample[:, 1] - sample[:, 2:] @ far


def _integrate(start, stop, power, rate):
    """Integral of u^power exp(-rate u) over (start, stop), for power > -1."""
    p = power + 1
    if rate == 0:
        return (stop**p - start**p) / p
    lower = gammainc(p, rate * stop) - gammainc(p, rate * start)
    upper = gammaincc(p, rate * start) - gammaincc(p, rate * stop)
    # Same number twice; `upper` keeps its accuracy when start is large.
    return gamma(p) * rate**-p * np.where(rate * np.asarray(start) > 1, upper, lower)


def _check(step, window, horizon, hurst, rate, kappa, points):
    if not (0 < hurst < 1) or hurst == 0.5:
        raise ValueError("hurst must lie in (0, 1) and differ from 1/2 (no power kernel at 1/2)")
    if step <= 0 or window < 1 or rate < 0:
        raise ValueError("step must be positive, window at least 1 and rate non-negative")
    if window * step > horizon * (1 + 1e-12):
        raise ValueError("the window is longer than the horizon")
    if rate == 0 and np.isinf(horizon):
        raise ValueError("the power kernel has infinite variance over an infinite horizon; use rate > 0")
    if kappa not in (0, 1) or points not in ("optimal", "endpoint"):
        raise ValueError("kappa must be 0 or 1, and points 'optimal' or 'endpoint'")
