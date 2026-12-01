"""Multi-order-parameter (Fan-Chen) phase-field model for 2D grain growth.

The free-energy functional is

    F = integral [ (kappa/2) sum_i |grad eta_i|^2
                   + sum_i (-alpha/2 eta_i^2 + beta/4 eta_i^4)
                   + gamma * sum_{i != j} eta_i^2 eta_j^2 ] dA

with one order parameter eta_i per grain orientation.  The double well makes
eta_i ~ 1 inside grain i and ~ 0 elsewhere; the gamma term penalises overlap
of two orientations and therefore creates a diffuse grain boundary.  Allen-Cahn
(gradient descent) dynamics,

    d eta_i / dt = -L delta F / delta eta_i
                 = L [ kappa lap eta_i + alpha eta_i - beta eta_i^3
                       - 2 gamma eta_i sum_{j != i} eta_j^2 ],

coarsens the structure: large grains consume small ones.  In 2D normal grain
growth the mean grain area grows linearly with time, so the equivalent circle
radius obeys R^2 - R0^2 = K t (the n = 2 case of d^n - d0^n = K t).

All quantities are in lattice units: lengths in cells, time in steps.  No
plant data are used; initial conditions are synthetic, seeded Voronoi grains.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class SimulationConfig:
    """Numerical and model parameters.  Lattice units throughout."""

    grid_size: int = 96
    n_grains: int = 24
    dx: float = 1.0
    dt: float = 0.1
    kappa: float = 1.0
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0
    mobility: float = 1.0
    seed: int = 20240117

    def __post_init__(self) -> None:
        if self.grid_size < 8:
            raise ValueError("grid_size must be >= 8")
        if self.n_grains < 1 or self.n_grains > self.grid_size**2:
            raise ValueError("n_grains must be in [1, grid_size**2]")
        if self.dt <= 0 or self.dx <= 0:
            raise ValueError("dt and dx must be positive")
        # Explicit Euler stability for the Laplacian term in 2D.
        if self.dt > 0.25 * self.dx**2 / (self.kappa * self.mobility):
            raise ValueError("dt violates explicit-Euler stability limit")

    def with_mobility(self, mobility: float) -> "SimulationConfig":
        """Return a copy with a different mobility (keeps dt stable)."""
        return replace(self, mobility=mobility)


def initial_eta(config: SimulationConfig) -> np.ndarray:
    """Seed ``n_grains`` random Voronoi grains; eta_i = 1 in grain i, 0 elsewhere.

    Randomness is fully determined by ``config.seed`` so every result is
    reproducible from a clean checkout.
    """
    rng = np.random.default_rng(config.seed)
    seeds = rng.uniform(0.0, config.grid_size, size=(config.n_grains, 2))
    idx = np.arange(config.grid_size)
    yy, xx = np.meshgrid(idx, idx, indexing="ij")
    d2 = (
        (xx[None, :, :] - seeds[:, 0][:, None, None]) ** 2
        + (yy[None, :, :] - seeds[:, 1][:, None, None]) ** 2
    )
    nearest = np.argmin(d2, axis=0)
    eta = np.zeros((config.n_grains, config.grid_size, config.grid_size), dtype=np.float64)
    eta[nearest, yy, xx] = 1.0
    return eta


def _laplacian(field: np.ndarray, dx: float) -> np.ndarray:
    """5-point Laplacian with periodic boundaries, applied to leading axis."""
    return (
        np.roll(field, 1, axis=1)
        + np.roll(field, -1, axis=1)
        + np.roll(field, 1, axis=2)
        + np.roll(field, -1, axis=2)
        - 4.0 * field
    ) / (dx * dx)


def step(eta: np.ndarray, config: SimulationConfig) -> np.ndarray:
    """Advance all order parameters by one explicit Allen-Cahn step."""
    eta2 = eta * eta
    overlap = eta2.sum(axis=0)  # sum_j eta_j^2, including self
    lap_eta = _laplacian(eta, config.dx)
    rhs = config.mobility * (
        config.kappa * lap_eta
        + config.alpha * eta
        - config.beta * eta * eta2
        - 2.0 * config.gamma * eta * (overlap - eta2)
    )
    return eta + config.dt * rhs


def total_energy(eta: np.ndarray, config: SimulationConfig) -> float:
    """Total free energy F (lattice-energy units).  Decreases under Allen-Cahn."""
    eta2 = eta * eta
    overlap = eta2.sum(axis=0)
    # sum_{i<j} eta_i^2 eta_j^2 = 0.5 * [(sum_i eta_i^2)^2 - sum_i eta_i^4]
    pair = 0.5 * config.gamma * (overlap**2 - (eta2 * eta2).sum(axis=0))
    bulk = (-config.alpha / 2.0 * eta2 + config.beta / 4.0 * eta2 * eta2).sum(axis=0)
    grad = (
        (np.roll(eta, -1, axis=1) - eta) ** 2
        + (np.roll(eta, -1, axis=2) - eta) ** 2
    ) / (config.dx**2)
    grad = 0.5 * config.kappa * grad.sum(axis=0)
    return float((grad + bulk + pair).sum() * config.dx**2)


def grain_areas(eta: np.ndarray, config: SimulationConfig) -> np.ndarray:
    """Continuous per-grain 'mass' int eta_i^2 dA in cells^2.

    Vanishing grains have eta_i ~ 0 everywhere, so their mass decays to zero
    continuously and can be filtered with a threshold.
    """
    return (eta * eta).sum(axis=(1, 2)) * config.dx**2


def grain_mass_fraction(eta: np.ndarray) -> np.ndarray:
    """Fraction of lattice sites with eta_i > 0.5 (a sharper alive test)."""
    return (eta > 0.5).mean(axis=(1, 2))


def equivalent_radius(eta: np.ndarray, config: SimulationConfig) -> float:
    """Mean equivalent-circle radius R of the surviving grains, in cells.

    A grain is 'alive' when more than 0.5% of the domain has eta_i > 0.5;
    the surviving grains tile the periodic domain, so the mean grain area is
    domain_area / n_alive and R = sqrt(area / pi).
    """
    alive = grain_mass_fraction(eta) > 0.005
    n_alive = int(alive.sum())
    if n_alive == 0:
        raise ValueError("no surviving grains; reduce simulation time")
    domain_area = config.grid_size**2 * config.dx**2
    return float(np.sqrt(domain_area / n_alive / np.pi))


def interface_length_density(eta: np.ndarray, config: SimulationConfig) -> float:
    """Sum_i integral |grad eta_i| dA per unit area (a continuous length scale).

    Used as a secondary, noise-free length-scale proxy: it decreases as R grows
    and is proportional to 1/R in the scaling regime.
    """
    gx = np.abs(np.roll(eta, -1, axis=1) - eta) / config.dx
    gy = np.abs(np.roll(eta, -1, axis=2) - eta) / config.dx
    total = (gx + gy).sum() * config.dx**2
    return float(total / (config.grid_size**2 * config.dx**2))


def interface_proxy_radius(
    interface_density: np.ndarray, r0: float
) -> np.ndarray:
    """Continuous radius proxy R(t) = r0 * I(0) / I(t), calibrated at t=0.

    ``interface_length_density`` is inversely proportional to grain size in
    the scaling regime.  Using it instead of the integer survivor count
    removes step noise from the kinetic fit; the calibration fixes the
    absolute scale to the directly measured equivalent-circle radius r0.
    """
    interface = np.asarray(interface_density, dtype=float)
    if interface.ndim != 1 or np.any(interface <= 0):
        raise ValueError("interface density must be a positive 1D array")
    return float(r0) * interface[0] / interface


def run(
    config: SimulationConfig,
    n_steps: int,
    sample_every: int = 10,
    collect_energy: bool = False,
) -> dict[str, np.ndarray]:
    """Integrate ``n_steps`` steps and sample metrics every ``sample_every``.

    Returns arrays ``t``, ``radius``, ``n_alive`` and ``interface`` sampled at
    t = 0, sample_every, ..., n_steps.  ``energy`` is included if requested.
    """
    if n_steps <= 0 or sample_every <= 0:
        raise ValueError("n_steps and sample_every must be positive")
    if n_steps % sample_every != 0:
        raise ValueError("n_steps must be an integer multiple of sample_every")

    eta = initial_eta(config)
    radius = [equivalent_radius(eta, config)]
    alive = [int((grain_mass_fraction(eta) > 0.005).sum())]
    interface = [interface_length_density(eta, config)]
    energy = [total_energy(eta, config)] if collect_energy else []
    times = [0]

    for k in range(1, n_steps + 1):
        eta = step(eta, config)
        if k % sample_every == 0:
            times.append(k * config.dt)
            radius.append(equivalent_radius(eta, config))
            alive.append(int((grain_mass_fraction(eta) > 0.005).sum()))
            interface.append(interface_length_density(eta, config))
            if collect_energy:
                energy.append(total_energy(eta, config))

    out = {
        "t": np.asarray(times, dtype=float),
        "radius": np.asarray(radius, dtype=float),
        "n_alive": np.asarray(alive, dtype=float),
        "interface": np.asarray(interface, dtype=float),
    }
    if collect_energy:
        out["energy"] = np.asarray(energy, dtype=float)
    return out
