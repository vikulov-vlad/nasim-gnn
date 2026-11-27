"""Interval estimates for the fixed-network comparison, using NumPy only.

Success rates use the Wilson score interval. Return and action means across
training seeds use the interquartile mean (IQM) with a percentile bootstrap
over seeds, following Agarwal et al. (2021). The IQM trims ``int(n / 4)``
values from each end of the sorted sample, so it equals the plain mean for
fewer than four seeds.
"""

import numpy as np


def wilson_interval(successes, trials, z=1.96):
    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError("Wilson interval needs 0 <= successes <= trials and trials >= 1")
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    radius = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2)) / denominator
    return [float(center - radius), float(center + radius)]


def iqm(values):
    values = np.sort(np.asarray(values, dtype=float))
    if values.ndim != 1 or not len(values):
        raise ValueError("IQM needs a nonempty one-dimensional sample")
    cut = int(0.25 * len(values))
    return float(values[cut:len(values) - cut].mean())


def bootstrap_iqm(values, iterations=10_000, seed=0):
    """Point estimate and percentile 95% interval of the IQM over resampled seeds."""
    values = np.asarray(values, dtype=float)
    if iterations < 1:
        raise ValueError("iterations must be positive")
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(len(values), size=(iterations, len(values)))]
    draws.sort(axis=1)
    cut = int(0.25 * len(values))
    estimates = draws[:, cut:len(values) - cut].mean(axis=1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {"iqm": iqm(values), "ci95": [float(low), float(high)], "iterations": iterations,
            "bootstrap_seed": seed, "n": int(len(values))}
