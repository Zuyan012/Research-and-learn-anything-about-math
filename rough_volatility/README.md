# Rough volatility: simulation code

Exact simulation of fractional Brownian motion (fBm), and the hybrid scheme of
Bennedsen, Lunde and Pakkanen (2017) with a finite memory window.

| File | What it does |
|---|---|
| `fbm_cholesky.py` | Samples fBm exactly on any time grid, from its covariance matrix `R_H(t, s)`, by Cholesky factorisation |
| `hybrid_scheme.py` | Discretises `X_t = ∫ g(t - s) dW_s` with a singular kernel and gives the exact mean-square error, split into a step part and a window part |
| `experiments.py` | Reproduces every table and figure of the manuscript (under a minute on two cores) |
| `test_*.py` | Tests against hand-computed values and numerical quadrature |

## Run

```bash
pip install numpy scipy matplotlib pytest
cd rough_volatility
python fbm_cholesky.py --hurst 0.1 --steps 500 --paths 2000 --plot paths.png
python experiments.py --out results
pytest
```

## Two things to know

- **fBm and the Riemann–Liouville process are different processes.** They have the same variance `t^(2H)` but
  different covariances: at `H = 0.1`, the covariance between times 1/2 and 1 is 0.500 for fBm and 0.259 for
  Riemann–Liouville. Do not use paths from `fbm_cholesky.py` as a benchmark for `hybrid_scheme.py`; use
  `riemann_liouville_covariance`.
- **Cholesky is exact on the grid but costs O(n³).** Use it as a benchmark for up to a few thousand grid times.

## References

- M. Bennedsen, A. Lunde, M. S. Pakkanen (2017). Hybrid scheme for Brownian semistationary processes.
  *Finance and Stochastics* 21(4), 931–965. [arXiv:1507.03004](https://arxiv.org/abs/1507.03004)
- P. Glasserman (2003). *Monte Carlo Methods in Financial Engineering*. Springer. Sections 2.3.3 and 3.1.
- B. B. Mandelbrot, J. W. Van Ness (1968). Fractional Brownian motions, fractional noises and applications.
  *SIAM Review* 10(4), 422–437.
