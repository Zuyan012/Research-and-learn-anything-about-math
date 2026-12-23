#!/usr/bin/env python3
"""Exact simulation of fractional Brownian motion by Cholesky factorisation.

Fractional Brownian motion with Hurst parameter 0 < H < 1 is the centred
Gaussian process with covariance

    R_H(t, s) = (t^(2H) + s^(2H) - |t - s|^(2H)) / 2.

On a grid 0 < t_1 < ... < t_n the vector (B_{t_1}, ..., B_{t_n}) is N(0, S) with
S_ij = R_H(t_i, t_j). If S = L L^T and Z ~ N(0, I_n), then L Z ~ N(0, S). The
simulated values therefore have exactly the law of fBm on the grid: there is no
time-discretisation error, only floating-point error.

The factorisation costs O(n^3) once, each path O(n^2), and the memory is O(n^2),
so this is a benchmark method for n up to a few thousand.

References
----------
Cholesky sampling of a multivariate normal vector: Glasserman (2003), Monte Carlo
Methods in Financial Engineering, Sec. 2.3.3; Gaussian paths on a grid: Sec. 3.1.
The covariance R_H: Mandelbrot and Van Ness (1968), SIAM Review 10(4), 422-437.

Example
-------
    python fbm_cholesky.py --hurst 0.1 --steps 500 --paths 2000 --plot paths.png
"""

import argparse

import numpy as np


def fbm_covariance(times, hurst):
    """Return the matrix R_H(t_i, t_j) for a strictly increasing, positive grid.

    Leave out t = 0: B_0 = 0 is not random, and its zero row would make the
    matrix singular.
    """
    times = np.asarray(times, dtype=float)
    if not 0 < hurst < 1:
        raise ValueError(f"the Hurst parameter must lie in (0, 1), got {hurst}")
    if times.ndim != 1 or times.size == 0 or times[0] <= 0 or np.any(np.diff(times) <= 0):
        raise ValueError("times must be a strictly increasing sequence of positive numbers")
    powers = times ** (2 * hurst)
    distances = np.abs(times[:, None] - times[None, :])
    return 0.5 * (powers[:, None] + powers[None, :] - distances ** (2 * hurst))


def simulate_fbm(times, hurst, n_paths, rng):
    """Draw independent fBm paths at the given times; one path per row."""
    factor = np.linalg.cholesky(fbm_covariance(times, hurst))
    normals = rng.standard_normal((n_paths, len(factor)))
    return normals @ factor.T


def estimate_hurst(paths):
    """Estimate H from paths on a uniform grid (one path per row).

    For fBm, E|B_{t+h} - B_t|^2 = h^(2H), so the slope of the log mean squared
    increment against log h is 2H. The lags are 1, 2, 4, ... steps, up to a
    quarter of the grid.
    """
    n_times = paths.shape[1]
    lags = 2 ** np.arange(int(np.log2(n_times / 4)) + 1)
    mean_squares = [np.mean((paths[:, lag:] - paths[:, :-lag]) ** 2) for lag in lags]
    slope, _ = np.polyfit(np.log(lags), np.log(mean_squares), 1)
    return slope / 2


def print_checks(times, paths, hurst):
    """Compare the simulated paths with the theory."""
    cov = fbm_covariance(times, hurst)
    factor = np.linalg.cholesky(cov)
    n_paths = len(paths)
    print(f"grid: {len(times)} times on (0, {times[-1]:g}], {n_paths} paths, H = {hurst}")
    print(f"max |L L^T - S| = {np.max(np.abs(factor @ factor.T - cov)):.1e}")

    middle, last = len(times) // 2 - 1, len(times) - 1
    print(f"{'moment':<24}{'theory':>10}{'sample':>10}{'std. error':>12}")
    for name, i, j in [
        (f"Var B({times[last]:g})", last, last),
        (f"Cov(B({times[middle]:g}), B({times[last]:g}))", middle, last),
    ]:
        error = np.sqrt((cov[i, i] * cov[j, j] + cov[i, j] ** 2) / n_paths)
        print(f"{name:<24}{cov[i, j]:>10.4f}{np.mean(paths[:, i] * paths[:, j]):>10.4f}{error:>12.4f}")
    print(f"estimated H = {estimate_hurst(paths):.4f} (input {hurst})")


def plot_paths(times, paths, hurst, filename):
    """Save a figure with one highlighted path and up to four more in grey."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    grid = np.concatenate([[0.0], times])
    for path in paths[1:5]:
        ax.plot(grid, np.concatenate([[0.0], path]), color="#c8c8c8", linewidth=0.8)
    ax.plot(grid, np.concatenate([[0.0], paths[0]]), color="#257de0", linewidth=1.2)
    ax.set(xlabel="t", ylabel="B(t)", title=f"Fractional Brownian motion, H = {hurst} (exact, Cholesky)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Simulate fractional Brownian motion exactly by Cholesky.")
    parser.add_argument("--hurst", type=float, default=0.1, help="Hurst parameter in (0, 1)")
    parser.add_argument("--horizon", type=float, default=1.0, help="final time T")
    parser.add_argument("--steps", type=int, default=500, help="number of grid steps on (0, T]")
    parser.add_argument("--paths", type=int, default=2000, help="number of independent paths")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--csv", help="write the paths to this file, one column per path")
    parser.add_argument("--plot", help="save a figure of the first paths to this file")
    args = parser.parse_args(argv)

    times = args.horizon * np.arange(1, args.steps + 1) / args.steps
    paths = simulate_fbm(times, args.hurst, args.paths, np.random.default_rng(args.seed))
    print_checks(times, paths, args.hurst)

    if args.csv:
        table = np.vstack([np.zeros(args.paths + 1), np.column_stack([times, paths.T])])
        header = ",".join(["t"] + [f"path_{i}" for i in range(1, args.paths + 1)])
        np.savetxt(args.csv, table, delimiter=",", header=header, comments="")
        print(f"paths written to {args.csv}")
    if args.plot:
        plot_paths(times, paths, args.hurst, args.plot)
        print(f"figure written to {args.plot}")


if __name__ == "__main__":
    main()
