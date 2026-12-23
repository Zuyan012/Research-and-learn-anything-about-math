import numpy as np
import pytest

from fbm_cholesky import estimate_hurst, fbm_covariance, main, simulate_fbm


def test_covariance_matches_hand_computed_values():
    # R(1, 1/4) at H = 0.1 is (1 + 0.25^0.2 - 0.75^0.2) / 2 = 0.406885.
    cov = fbm_covariance([0.25, 1.0], 0.1)
    assert cov[1, 1] == pytest.approx(1.0)
    assert cov[0, 1] == pytest.approx(0.406885, abs=1e-6)
    assert cov[1, 0] == cov[0, 1]


def test_covariance_is_min_of_times_for_brownian_motion():
    cov = fbm_covariance([0.5, 1.5, 4.0], 0.5)
    assert cov == pytest.approx(np.array([[0.5, 0.5, 0.5], [0.5, 1.5, 1.5], [0.5, 1.5, 4.0]]))


def test_consecutive_increments_are_negatively_correlated_below_one_half():
    # Cov(B_1, B_2 - B_1) = 2^(2H) / 2 - 1 = -0.425651 at H = 0.1.
    cov = fbm_covariance([1.0, 2.0], 0.1)
    assert cov[0, 1] - cov[0, 0] == pytest.approx(-0.425651, abs=1e-6)


def test_simulated_paths_have_the_fbm_covariance():
    times = np.array([0.1, 0.4, 0.5, 2.0])  # deliberately non-uniform
    n_paths = 200_000
    paths = simulate_fbm(times, 0.1, n_paths, np.random.default_rng(1))
    assert paths.shape == (n_paths, 4)

    expected = np.array(
        [[0.5 * (t**0.2 + s**0.2 - abs(t - s) ** 0.2) for s in times] for t in times]
    )
    observed = paths.T @ paths / n_paths
    standard_error = np.sqrt((np.outer(np.diag(expected), np.diag(expected)) + expected**2) / n_paths)
    assert np.max(np.abs(observed - expected) / standard_error) < 4.5


@pytest.mark.parametrize("hurst", [0.1, 0.5, 0.8])
def test_hurst_estimate_recovers_the_input(hurst):
    times = np.arange(1, 257) / 256
    paths = simulate_fbm(times, hurst, 2_000, np.random.default_rng(2))
    assert estimate_hurst(paths) == pytest.approx(hurst, abs=0.01)


@pytest.mark.parametrize(
    "times, hurst",
    [
        ([0.0, 1.0], 0.1),  # B_0 = 0 makes the covariance matrix singular
        ([1.0, 0.5], 0.1),
        ([1.0, 1.0], 0.1),
        ([0.5, 1.0], 0.0),
        ([0.5, 1.0], 1.0),
    ],
)
def test_invalid_input_is_rejected(times, hurst):
    with pytest.raises(ValueError):
        fbm_covariance(times, hurst)


def test_command_line_run_writes_paths_that_start_at_zero(tmp_path, capsys):
    out = tmp_path / "paths.csv"
    main(["--hurst", "0.2", "--steps", "50", "--paths", "300", "--horizon", "2", "--seed", "7", "--csv", str(out)])
    table = np.loadtxt(out, delimiter=",", skiprows=1)
    assert table.shape == (51, 301)  # time column plus one column per path
    assert table[0] == pytest.approx(np.zeros(301))
    assert table[-1, 0] == pytest.approx(2.0)
    assert "estimated H" in capsys.readouterr().out
