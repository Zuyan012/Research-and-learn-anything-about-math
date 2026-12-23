#!/usr/bin/env python3
"""Reproduce every table and figure of the manuscript.

    python experiments.py --out results

Exact values come from closed formulas; the Monte Carlo columns check them.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from fbm_cholesky import estimate_hurst, fbm_covariance, simulate_fbm
from hybrid_scheme import (
    kernel_energy,
    mean_square_error,
    riemann_liouville_covariance,
    sample_errors,
    simulate_hybrid,
)

HURST = 0.1
STEPS = 200  # steps per unit of time in Table 3 and Figure 2
BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"


def monte_carlo_rmse(n_samples, rng, **settings):
    """Root mean square of sampled errors, with its standard error."""
    batches = [sample_errors(**settings, n_samples=size, rng=rng) for size in _batches(n_samples)]
    rmse = np.sqrt(np.mean(np.concatenate(batches) ** 2))
    return rmse, rmse / np.sqrt(2 * n_samples)


def _batches(total, size=2000):
    return [size] * (total // size) + ([total % size] if total % size else [])


def table_1(n_paths, rng):
    print("\nTable 1. Cholesky sampler for fBm, 500 grid times on (0, 1]")
    print(f"{n_paths} paths; the theoretical values are Var B(1) = 1 and Cov(B(1/2), B(1)) = 0.5")
    print(f"{'H':>5}{'max|LL^T-S|':>14}{'Var B(1)':>20}{'Cov':>20}{'estimated H':>14}")
    times = np.arange(1, 501) / 500
    for hurst in (0.1, 0.3, 0.5):
        cov = fbm_covariance(times, hurst)
        factor = np.linalg.cholesky(cov)
        paths = simulate_fbm(times, hurst, n_paths, rng)
        variance = np.mean(paths[:, 499] ** 2)
        covariance = np.mean(paths[:, 249] * paths[:, 499])
        variance_error = np.sqrt(2 / n_paths)
        covariance_error = np.sqrt((cov[249, 249] + 0.25) / n_paths)
        print(
            f"{hurst:>5}{np.max(np.abs(factor @ factor.T - cov)):>14.1e}"
            f"{variance:>12.4f} ({variance_error:.4f}){covariance:>11.4f} ({covariance_error:.4f})"
            f"{estimate_hurst(paths):>14.4f}"
        )


def process_comparison(n_paths, rng):
    print("\nCovariance between times 1/2 and 1 at H = 0.1")
    paths = simulate_hybrid(STEPS, 1 / STEPS, STEPS, HURST, n_paths=n_paths, rng=rng)
    products = paths[:, STEPS // 2] * paths[:, STEPS]
    print(f"  fBm, exact                 {fbm_covariance([0.5, 1.0], HURST)[0, 1]:.4f}")
    print(f"  Riemann-Liouville, exact   {riemann_liouville_covariance([0.5, 1.0], HURST)[0, 1]:.4f}")
    print(f"  hybrid scheme, sampled     {np.mean(products):.4f} ({np.std(products) / np.sqrt(n_paths):.4f})")


def table_2(n_samples, rng):
    print("\nTable 2. RMSE at t = 1 for the power kernel with full memory, H = 0.1")
    print(f"{'1/step':>7}{'Riemann sum':>14}{'kappa=0':>10}{'kappa=1':>10}{'kappa=1, Monte Carlo':>24}")
    for n in (50, 100, 200, 400, 800):
        settings = dict(step=1 / n, window=n, horizon=1.0, hurst=HURST)
        riemann = mean_square_error(**settings, kappa=0, points="endpoint").total
        optimal = mean_square_error(**settings, kappa=0).total
        hybrid = mean_square_error(**settings).total
        sampled, error = monte_carlo_rmse(n_samples, rng, **settings)
        print(
            f"{n:>7}{np.sqrt(riemann):>14.4f}{np.sqrt(optimal):>10.4f}{np.sqrt(hybrid):>10.5f}"
            f"{sampled:>15.5f} ({error:.5f})"
        )


def relative_rmse(cells, horizon, rate):
    variance = kernel_energy(0, horizon, HURST, rate)
    return np.sqrt(mean_square_error(1 / STEPS, cells, horizon, HURST, rate=rate).total / variance)


def table_3(n_samples, rng):
    print("\nTable 3. RMSE relative to the standard deviation of X, kappa = 1, H = 0.1, step 1/200")
    print(f"{'kernel':<22}{'window M':>9}{'cells':>7}{'exact':>9}{'Monte Carlo':>20}")
    cases = [("power, t = 1", 1.0, 0.0, M) for M in (0.5, 0.9, 0.99, 1.0)]
    cases += [("tempered, rate 1", np.inf, 1.0, M) for M in (0.5, 1, 2, 3, 4, 6)]
    for name, horizon, rate, length in cases:
        cells = round(length * STEPS)
        deviation = np.sqrt(kernel_energy(0, horizon, HURST, rate))
        sampled, error = monte_carlo_rmse(
            n_samples, rng, step=1 / STEPS, window=cells, horizon=horizon, hurst=HURST, rate=rate
        )
        print(
            f"{name:<22}{length:>9}{cells:>7}{relative_rmse(cells, horizon, rate):>9.4f}"
            f"{sampled / deviation:>11.4f} ({error / deviation:.5f})"
        )

    step_error = mean_square_error(1 / STEPS, 40 * STEPS, np.inf, HURST, rate=1.0).discretisation
    balance = brentq(lambda M: kernel_energy(M, np.inf, HURST, 1.0) - step_error, 0.1, 40)
    print(f"tempered kernel: truncation equals the step error at M = {balance:.2f}, about {balance * STEPS:.0f} cells")


def short_window():
    print("\nShort window. 500 cells of 10 microseconds against a 6.5-hour session, H = 0.1")
    window, session = 500 * 10e-6, 6.5 * 3600
    power = kernel_energy(0, window, HURST) / kernel_energy(0, session, HURST)
    rate = 1 / session
    tempered = kernel_energy(0, window, HURST, rate) / kernel_energy(0, np.inf, HURST, rate)
    needed = 0.99 ** (1 / (2 * HURST))
    print(f"  window / session                                    {window / session:.2e}")
    print(f"  share of the variance kept, power kernel            {power:.3f}")
    print(f"  share kept, tempered kernel decaying over a session {tempered:.3f}")
    print(f"  share of the session needed to keep 99%             {needed:.3f}, {needed * session / 10e-6:.2e} cells")


def figure_paths(out):
    """Sample paths for three values of H, driven by the same normal draws."""
    times = np.arange(1, 1001) / 1000
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.1), sharey=True, layout="constrained")
    for ax, hurst in zip(axes, (0.1, 0.3, 0.5)):
        path = simulate_fbm(times, hurst, 1, np.random.default_rng(12))[0]
        ax.plot(np.concatenate([[0], times]), np.concatenate([[0], path]), color=BLUE, linewidth=0.6)
        ax.set_title(f"$H = {hurst}$", fontsize=10)
        ax.set_xlabel("$t$")
        ax.set_xticks([0, 0.5, 1])
    axes[0].set_ylabel("$B^H_t$")
    save(fig, out, "fig_paths")


def figure_window(out):
    """Relative RMSE of the scheme against the length of the memory window."""
    fig, ax = plt.subplots(figsize=(6.5, 3.1), layout="constrained")
    curves = [
        ("power kernel, $t = 1$", 1.0, 0.0, BLUE),
        ("power kernel, $t = 10$", 10.0, 0.0, ORANGE),
        (r"tempered kernel, $\lambda = 1$", np.inf, 1.0, AQUA),
    ]
    for _, horizon, rate, color in curves:
        longest = round(min(horizon, 20) * STEPS)
        cells = np.unique(np.geomspace(1, longest, 160).round().astype(int))
        cells = np.union1d(cells, longest - np.unique(np.geomspace(1, longest / 4, 40).round().astype(int)))
        errors = [relative_rmse(n, horizon, rate) for n in cells]
        ax.plot(cells / STEPS, errors, color=color, linewidth=1.6, solid_capstyle="round")
    ax.set(xscale="log", yscale="log", xlim=(1 / STEPS, 20), ylim=(0.01, 1.05))
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.set_yticks([0.01, 0.1, 1], ["1%", "10%", "100%"])
    ax.set_xlabel("window length $M$")
    ax.set_ylabel("RMSE / standard deviation")
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.6)
    ax.set_axisbelow(True)
    for (text, *_), position in zip(curves, [(0.92, 0.045), (8.4, 0.12), (9.0, 0.0197)]):
        ax.text(*position, text, ha="right", va="center", fontsize=9.5, color=INK)
    save(fig, out, "fig_window")


def save(fig, out, name):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GREY)
        ax.tick_params(colors=GREY, labelsize=9, which="both")
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=220)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reproduce the tables and figures of the manuscript.")
    parser.add_argument("--out", type=Path, default=Path("results"), help="folder for the figures")
    parser.add_argument("--samples", type=int, default=100_000, help="Monte Carlo samples per error estimate")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    plt.rcParams.update(
        {"font.size": 10, "font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True}
    )

    n_paths = min(args.samples, 20_000)  # whole paths are kept in memory
    table_1(n_paths, rng)
    process_comparison(n_paths, rng)
    table_2(args.samples, rng)
    table_3(args.samples, rng)
    short_window()
    figure_paths(args.out)
    figure_window(args.out)
    print(f"\nFigures written to {args.out}/")


if __name__ == "__main__":
    main()
