"""Physics tests for the 2D multi-order-parameter grain-growth solver."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kinetics import fit_growth  # noqa: E402
from phase_field import (  # noqa: E402
    SimulationConfig,
    initial_eta,
    interface_proxy_radius,
    run,
    step,
    total_energy,
)


def test_initial_condition_is_partitioned_and_seeded() -> None:
    """Every lattice site belongs to exactly one seeded grain, reproducibly."""
    cfg = SimulationConfig(grid_size=32, n_grains=9, seed=7)
    eta = initial_eta(cfg)

    assert eta.shape == (9, 32, 32)
    assert np.all((eta == 0.0) | (eta == 1.0))
    assert np.allclose(eta.sum(axis=0), 1.0)
    assert np.array_equal(eta, initial_eta(SimulationConfig(grid_size=32, n_grains=9, seed=7)))
    assert not np.array_equal(eta, initial_eta(SimulationConfig(grid_size=32, n_grains=9, seed=8)))


def test_pair_energy_counts_each_grain_pair_once() -> None:
    """The gamma term is sum_{i<j}, matching the functional derivative in step()."""
    cfg = SimulationConfig(grid_size=8, n_grains=2, gamma=1.0)
    eta = np.ones((2, 8, 8))
    # per site: bulk = 2*(-1/2 + 1/4) = -0.5; pair = 0.5*((2)^2 - 2) = +1.0
    assert total_energy(eta, cfg) == pytest.approx(0.5 * 8 * 8)


def test_total_energy_decreases_under_allen_cahn() -> None:
    """Allen-Cahn is gradient descent: F must not increase during relaxation."""
    cfg = SimulationConfig(grid_size=32, n_grains=8, dt=0.1, seed=11)
    eta = initial_eta(cfg)
    e0 = total_energy(eta, cfg)
    energies = [e0]
    for _ in range(250):
        eta = step(eta, cfg)
        energies.append(total_energy(eta, cfg))

    energies = np.asarray(energies)
    assert np.all(np.diff(energies) <= 1e-8), "free energy increased during gradient descent"
    assert energies[-1] < energies[0]


def test_grain_growth_is_parabolic_in_two_dimensions() -> None:
    """Simulated radii obey R^2 - R0^2 = K t with an exponent near 2."""
    cfg = SimulationConfig(grid_size=48, n_grains=12, dt=0.1, mobility=2.0, seed=42)
    out = run(cfg, n_steps=1200, sample_every=10)
    radius = interface_proxy_radius(out["interface"], out["radius"][0])

    fit = fit_growth(out["t"], radius)

    assert fit.exponent_n == pytest.approx(2.0, abs=0.4)
    assert fit.r_squared > 0.9
    assert fit.K > 0
    assert out["n_alive"][-1] < out["n_alive"][0], "grains must coarsen"


def test_invalid_config_is_rejected() -> None:
    """The explicit-Euler stability guard must reject an unstable dt."""
    with pytest.raises(ValueError, match="stability"):
        SimulationConfig(grid_size=48, n_grains=12, dt=0.3, mobility=2.0)
    with pytest.raises(ValueError, match="n_grains"):
        SimulationConfig(grid_size=8, n_grains=100)
