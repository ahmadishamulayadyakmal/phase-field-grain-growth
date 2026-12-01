"""Grain-growth kinetics: fit R^n - R0^n = K t to simulated radii.

The verification target is the parabolic (n = 2) law for 2D normal grain
growth:  R^2 - R0^2 = K t.  ``fit_growth`` estimates K, R0, the exponent n and
the linearity (coefficient of determination) of the R^2-vs-t fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GrowthFit:
    """Result of fitting ``R^2 = R0^2 + K t`` over a chosen time window."""

    K: float
    R0: float
    exponent_n: float
    r_squared: float
    t_start: float
    t_end: float
    n_points: int


def fit_growth(
    t: np.ndarray,
    radius: np.ndarray,
    t_start: float = 0.0,
    t_end: float | None = None,
) -> GrowthFit:
    """Fit the grain-growth law to ``(t, R)`` data.

    The linear fit is on ``R^2 = intercept + K t``; the exponent is obtained
    from ``log R`` vs ``log(t + intercept/K)`` so that the offset R0 is handled
    consistently (for R^2 = R0^2 + K t this gives n = 2 exactly).
    """
    t = np.asarray(t, dtype=float)
    radius = np.asarray(radius, dtype=float)
    if t.shape != radius.shape or t.ndim != 1:
        raise ValueError("t and radius must be 1D arrays of equal length")
    if t.size < 4:
        raise ValueError("need at least 4 samples to fit growth kinetics")
    if np.any(radius <= 0):
        raise ValueError("radius must be strictly positive")

    upper = np.inf if t_end is None else float(t_end)
    mask = (t >= float(t_start)) & (t <= upper)
    if mask.sum() < 4:
        raise ValueError("fewer than 4 samples in the requested time window")

    x, y = t[mask], radius[mask] ** 2
    K, intercept = np.polyfit(x, y, 1)
    if K <= 0:
        raise ValueError("fitted growth rate K is not positive; check the time window")

    y_hat = intercept + K * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # Time origin that makes R -> R0 as t -> 0; avoids log(0) and recovers n=2
    # exactly for data generated from R^2 = R0^2 + K t.
    t_offset = max(intercept, 0.0) / K
    slope = np.polyfit(np.log(x + t_offset), np.log(radius[mask]), 1)[0]
    exponent_n = 1.0 / slope

    return GrowthFit(
        K=float(K),
        R0=float(np.sqrt(max(intercept, 0.0))),
        exponent_n=float(exponent_n),
        r_squared=float(r_squared),
        t_start=float(x.min()),
        t_end=float(x.max()),
        n_points=int(mask.sum()),
    )


def synthetic_parabolic(t: np.ndarray, R0: float, K: float) -> np.ndarray:
    """Exact analytical solution R(t) = sqrt(R0^2 + K t) used for metric tests."""
    t = np.asarray(t, dtype=float)
    if np.any(t < 0):
        raise ValueError("synthetic time must be non-negative")
    return np.sqrt(R0**2 + K * t)
