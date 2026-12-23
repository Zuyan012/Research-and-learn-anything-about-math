# Research and learn anything about math

A personal repository for mathematics research and for learning undergraduate pure mathematics.

## Research

**[Rough volatility](rough_volatility/)** contains Python code that simulates

- fractional Brownian motion, exactly, by Cholesky factorisation of its covariance matrix;
- a Volterra process with a finite memory window, using the hybrid scheme of Bennedsen, Lunde and Pakkanen (2017).

It reproduces every table and figure of the manuscript *Simulating Fractional Brownian Motion and
Truncated-Memory Volterra Processes for Rough Volatility*.

```bash
git clone https://github.com/Zuyan012/Research-and-learn-anything-about-math.git
cd Research-and-learn-anything-about-math/rough_volatility
pip install numpy scipy matplotlib
python fbm_cholesky.py --hurst 0.1 --plot paths.png
```

## Learning material

`libs/` holds Git submodules that point to open-source projects by other authors:
[mathlib4](https://github.com/leanprover-community/mathlib4),
[Mathematics in Lean](https://github.com/leanprover-community/mathematics_in_lean),
[Python Mathematics Handbook](https://github.com/drvinceknight/Python-Mathematics-Handbook),
[d2l-en-colab](https://github.com/d2l-ai/d2l-en-colab),
[nanochat](https://github.com/karpathy/nanochat) and
[NanoDB](https://github.com/dusty-nv/NanoDB).

A plain `git clone` does not download them. Fetch only the one you need, for example:

```bash
git submodule update --init libs/mathematics_in_lean
```
