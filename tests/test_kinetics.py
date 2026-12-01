"""Tests for the grain-growth kinetics metric (independent of the solver)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kinetics import fit_growth, synthetic_parabolic  # noqa: E402


def test_synthetic_parabolic_law_is_recovered() -> None:
    """Given exact R^2 = R0^2 + K t data, the fitter must recover R0, K and n=2."""
    t = np.linspace(0.0, 100.0, 51)
    R0, K = 12.0, 1.5
    radius = synthetic_parabolic(t, R0, K)

    fit = fit_growth(t, radius)

    assert fit.K == pytest.approx(K, rel=1e-3)
    assert fit.R0 == pytest.approx(R0, rel=1e-3)
    assert fit.exponent_n == pytest.approx(2.0, rel=1e-3)
    assert fit.r_squared > 0.999
    assert fit.n_points == 51


def test_fit_uses_only_requested_time_window() -> None:
    """A late-time-only fit must ignore an early non-parabolic transient."""
    t = np.linspace(0.0, 100.0, 101)
    radius = synthetic_parabolic(t, 10.0, 0.2)
    radius[:20] = 10.0  # artificial flat transient

    full = fit_growth(t, radius)
    late = fit_growth(t, radius, t_start=20.0)

    assert late.n_points == 81
    assert late.K == pytest.approx(0.2, rel=1e-3)
    assert abs(full.K - 0.2) > abs(late.K - 0.2)


def test_fit_rejects_invalid_input() -> None:
    """Data-integrity guards: shape, positivity, sample count and fit validity."""
    t = np.linspace(0.0, 10.0, 10)
    radius = synthetic_parabolic(t, 5.0, 0.1)

    with pytest.raises(ValueError, match="equal length"):
        fit_growth(t, radius[:-1])
    with pytest.raises(ValueError, match="strictly positive"):
        fit_growth(t, np.zeros_like(radius))
    with pytest.raises(ValueError, match="at least 4 samples"):
        fit_growth(t[:3], radius[:3])
    with pytest.raises(ValueError, match="time window"):
        fit_growth(t, radius, t_start=20.0)
