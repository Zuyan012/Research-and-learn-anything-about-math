import numpy as np
import pytest
from scipy.integrate import quad

from hybrid_scheme import (
    evaluation_points,
    mean_square_error,
    riemann_liouville_covariance,
    sample_errors,
    simulate_hybrid,
)


@pytest.mark.parametrize(
    "kappa, points, expected",
    [
        (1, "optimal", 0.0),  # the power kernel is integrated exactly on the first cell
        (0, "optimal", 0.444444),  # 0.2 * (5 - (1/0.6)^2)
        (0, "endpoint", 0.533333),  # 0.2 * (5 - 2/0.6 + 1)
    ],
)
def test_one_cell_error_matches_hand_computation(kappa, points, expected):
    error = mean_square_error(step=1, window=1, horizon=1, hurst=0.1, kappa=kappa, points=points)
    assert error.total == pytest.approx(expected, abs=1e-6)


def test_dropping_half_of_the_memory_leaves_the_tail_variance():
    # Power kernel: t^(2H) - M^(2H) = 1 - 0.5^0.2 = 0.129449.
    error = mean_square_error(step=0.5, window=1, horizon=1, hurst=0.1)
    assert error.truncation == pytest.approx(0.129449, abs=1e-6)
    assert error.total == pytest.approx(0.129449, abs=1e-6)


def test_second_evaluation_point_matches_hand_computation():
    # b_2 = ((2^0.6 - 1) / 0.6)^(-2.5) = 1.459992 at H = 0.1.
    assert evaluation_points(2, 0.1)[1] == pytest.approx(1.459992, abs=1e-6)


@pytest.mark.parametrize("hurst, rate, kappa", [(0.1, 0.0, 1), (0.1, 3.0, 1), (0.3, 3.0, 0), (0.7, 0.5, 1)])
def test_error_equals_the_integral_that_defines_it(hurst, rate, kappa):
    step, window, horizon = 0.25, 3, 2.0
    alpha, scale = hurst - 0.5, np.sqrt(2 * hurst)

    def g(u):
        return scale * u**alpha * np.exp(-rate * u)

    def squared_difference(u, k):
        if k <= kappa:
            return (g(u) - scale * np.exp(-rate * k * step) * u**alpha) ** 2
        average = (k ** (alpha + 1) - (k - 1) ** (alpha + 1)) / (alpha + 1)
        return (g(u) - g(step * average ** (1 / alpha))) ** 2

    cells = sum(
        quad(squared_difference, (k - 1) * step, k * step, args=(k,), limit=400, epsabs=1e-12)[0]
        for k in range(1, window + 1)
    )
    tail = quad(lambda u: g(u) ** 2, window * step, horizon)[0]
    error = mean_square_error(step, window, horizon, hurst, rate=rate, kappa=kappa)
    assert error.total == pytest.approx(cells + tail, rel=1e-6)


def test_error_with_full_memory_decays_like_step_to_the_power_2h():
    coarse = mean_square_error(step=1 / 1024, window=1024, horizon=1, hurst=0.1).total
    fine = mean_square_error(step=1 / 2048, window=2048, horizon=1, hurst=0.1).total
    assert np.log2(coarse / fine) == pytest.approx(0.2, abs=1e-3)


def test_riemann_liouville_covariance_matches_its_definition():
    hurst, s, t = 0.1, 0.5, 2.0
    integral = quad(lambda u: (t - u) ** (hurst - 0.5), 0, s, weight="alg", wvar=(0, hurst - 0.5))[0]
    cov = riemann_liouville_covariance([s, t], hurst)
    assert cov[0, 1] == pytest.approx(2 * hurst * integral, rel=1e-8)
    assert cov[1, 0] == cov[0, 1]
    assert cov[1, 1] == pytest.approx(t ** (2 * hurst))


def test_simulated_variance_is_the_exact_variance_minus_the_error():
    # With optimal points the scheme is an L2 projection of the power-kernel process.
    n_paths, n_steps = 100_000, 32
    paths = simulate_hybrid(n_steps, 1 / n_steps, n_steps, 0.1, n_paths=n_paths, rng=np.random.default_rng(3))
    assert paths.shape == (n_paths, n_steps + 1)
    assert not paths[:, 0].any()
    expected = 1 - mean_square_error(1 / n_steps, n_steps, 1, 0.1).total
    assert np.mean(paths[:, -1] ** 2) == pytest.approx(expected, abs=4.5 * expected * np.sqrt(2 / n_paths))


def test_simulated_paths_reproduce_the_covariance_between_two_times():
    # Riemann-Liouville covariance at (1/2, 1), H = 0.1: 0.2 * int_0^0.5 ((1-u)(0.5-u))^-0.4 du.
    n_paths, n_steps = 200_000, 64
    paths = simulate_hybrid(n_steps, 1 / n_steps, n_steps, 0.1, n_paths=n_paths, rng=np.random.default_rng(6))
    assert np.mean(paths[:, 32] * paths[:, 64]) == pytest.approx(0.258802, abs=0.01)


def test_values_further_apart_than_the_window_are_uncorrelated():
    n_paths = 100_000
    paths = simulate_hybrid(10, 0.1, 3, 0.1, n_paths=n_paths, rng=np.random.default_rng(4))
    correlation = np.corrcoef(paths[:, [7, 9, 10]], rowvar=False)
    assert abs(correlation[0, 2]) < 4.5 / np.sqrt(n_paths)  # three steps apart
    assert correlation[0, 1] > 0.05  # two steps apart


@pytest.mark.parametrize("rate, horizon", [(0.0, 4.0), (1.0, np.inf)])
def test_sampled_errors_agree_with_the_formula(rate, horizon):
    n_samples = 100_000
    settings = dict(step=0.1, window=20, horizon=horizon, hurst=0.1, rate=rate)
    errors = sample_errors(**settings, n_samples=n_samples, rng=np.random.default_rng(5))
    expected = mean_square_error(**settings).total
    assert np.mean(errors**2) == pytest.approx(expected, abs=4.5 * expected * np.sqrt(2 / n_samples))


@pytest.mark.parametrize(
    "change", [{"kappa": 2}, {"points": "middle"}, {"horizon": 0.5}, {"rate": -1.0}, {"hurst": 0.0}, {"horizon": np.inf}]
)
def test_invalid_settings_are_rejected(change):
    settings = dict(step=0.1, window=10, horizon=1.0, hurst=0.1) | change
    with pytest.raises(ValueError):
        mean_square_error(**settings)
