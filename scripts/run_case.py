#!/usr/bin/env python3
"""Reproduce the C08 grain-growth verification and sensitivity check.

Run from the repository root:

    python scripts/run_case.py

Writes ``results/grain_growth_results.json`` (the evidence used by README.md)
and ``results/figures/growth.svg``.  All randomness is seeded.  Uses only
numpy from the repository-local virtual environment.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kinetics import fit_growth  # noqa: E402
from phase_field import (  # noqa: E402
    SimulationConfig,
    interface_proxy_radius,
    run,
)

# Declared length mapping: 1 lattice cell = 1 micrometre.  This is a chosen
# scale, not a calibration to any plant microstructure.  Time is reported in
# lattice time units set by the mobility; only the exponent and the relative
# mobility sensitivity are scale-independent physics results.
CELL_UM = 1.0


def time_to_grain_fraction(out: dict[str, np.ndarray], fraction: float) -> float:
    """Linearly interpolated time at which n_alive drops below fraction*n0."""
    target = out["n_alive"][0] * fraction
    indices = np.where(out["n_alive"] <= target)[0]
    if len(indices) == 0:
        raise RuntimeError("grains did not coarsen enough for the sensitivity check")
    j = int(indices[0])
    if j == 0:
        return float(out["t"][0])
    t0, t1 = out["t"][j - 1], out["t"][j]
    n0, n1 = out["n_alive"][j - 1], out["n_alive"][j]
    return float(t0 + (n0 - target) / (n0 - n1) * (t1 - t0))


def verification() -> tuple[dict, dict[str, np.ndarray]]:
    cfg = SimulationConfig(
        grid_size=96, n_grains=24, dt=0.1, mobility=2.0, seed=20240117
    )
    out = run(cfg, n_steps=2000, sample_every=10, collect_energy=True)
    radius = interface_proxy_radius(out["interface"], out["radius"][0])
    fit = fit_growth(out["t"], radius, t_start=0.0)

    energies = out["energy"]
    record = {
        "grid_cells": cfg.grid_size,
        "n_grains_initial": cfg.n_grains,
        "n_grains_final": int(out["n_alive"][-1]),
        "dx_um": CELL_UM,
        "dt_time_units": cfg.dt,
        "mobility_L": cfg.mobility,
        "kappa": cfg.kappa,
        "alpha": cfg.alpha,
        "beta": cfg.beta,
        "gamma": cfg.gamma,
        "seed": cfg.seed,
        "n_steps": 2000,
        "fit_window_time_units": [fit.t_start, fit.t_end],
        "R0_um": fit.R0 * CELL_UM,
        "growth_rate_K_um2_per_time_unit": fit.K * CELL_UM**2,
        "growth_exponent_n": fit.exponent_n,
        "linear_fit_r_squared": fit.r_squared,
        "equivalent_radius_initial_um": out["radius"][0] * CELL_UM,
        "equivalent_radius_final_um": out["radius"][-1] * CELL_UM,
        "free_energy_initial": energies[0],
        "free_energy_final": energies[-1],
        "free_energy_monotone_decreasing": bool(np.all(np.diff(energies) <= 1e-8)),
    }
    return record, {"t": out["t"], "radius": radius, "K": fit.K, "intercept": fit.R0**2}


def sensitivity() -> dict:
    """Coarsening timescale must scale as 1/L when mobility is varied."""
    mobilities = [1.0, 2.0, 4.0]
    times: dict[str, float] = {}
    for mobility in mobilities:
        cfg = SimulationConfig(
            grid_size=48, n_grains=12, dt=0.025, mobility=mobility, seed=42
        )
        out = run(cfg, n_steps=4800, sample_every=20)
        times[f"L={mobility:g}"] = time_to_grain_fraction(out, 0.75)
    return {
        "observable": "time for surviving grains to fall to 75% of initial count",
        "grid_cells": 48,
        "n_grains_initial": 12,
        "dt_time_units": 0.025,
        "seed": 42,
        "t_25pct_grain_loss_time_units": times,
        "ratio_L1_over_L2": times["L=1"] / times["L=2"],
        "ratio_L2_over_L4": times["L=2"] / times["L=4"],
        "expected_ratio": 2.0,
    }


def resolution_check() -> dict:
    """Coarse-grid replication of the exponent; a resolution robustness check."""
    results = {}
    for grid, grains, steps in [(48, 12, 1200), (96, 24, 2000)]:
        cfg = SimulationConfig(
            grid_size=grid, n_grains=grains, dt=0.1, mobility=2.0, seed=42
        )
        out = run(cfg, n_steps=steps, sample_every=10)
        proxy = interface_proxy_radius(out["interface"], out["radius"][0])
        fit = fit_growth(out["t"], proxy)
        results[f"{grid}x{grid}"] = {
            "n_grains_initial": grains,
            "growth_exponent_n": fit.exponent_n,
            "linear_fit_r_squared": fit.r_squared,
            "growth_rate_K_um2_per_time_unit": fit.K * CELL_UM**2,
        }
    return {
        "note": "Not a formal grid-convergence study (no GCI); same seed and "
        "mobility, exponent compared across two resolutions.",
        "cases": results,
    }


def write_figure(series: dict[str, np.ndarray], path: Path) -> None:
    """Minimal pure-Python SVG plot of R^2 vs t with the least-squares line."""
    t, radius, K = series["t"], series["radius"], series["K"]
    y = radius**2
    w, h, pad = 680, 420, 60
    xmin, xmax = 0.0, float(t.max())
    ymin, ymax = 0.0, float(y.max()) * 1.05

    def sx(v: float) -> float:
        return pad + (v - xmin) / (xmax - xmin) * (w - 2 * pad)

    def sy(v: float) -> float:
        return h - pad - (v - ymin) / (ymax - ymin) * (h - 2 * pad)

    pts = " ".join(f"{sx(float(a)):.2f},{sy(float(b)):.2f}" for a, b in zip(t, y))
    x0, x1 = xmin, xmax
    y0, y1 = series["intercept"] + K * x0, series["intercept"] + K * x1
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="340" y="28" text-anchor="middle" font-size="18">'
        "C08 grain growth: R² vs time (parabolic law)</text>",
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="black"/>',
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="black"/>',
        f'<polyline points="{pts}" fill="none" stroke="#1f77b4" stroke-width="2"/>',
        f'<line x1="{sx(x0):.2f}" y1="{sy(y0):.2f}" x2="{sx(x1):.2f}" '
        f'y2="{sy(y1):.2f}" stroke="#d62728" stroke-width="2" stroke-dasharray="6,4"/>',
        f'<text x="{w/2:.0f}" y="{h-20}" text-anchor="middle" font-size="14">'
        "time (lattice time units)</text>",
        f'<text x="16" y="{h/2:.0f}" text-anchor="middle" font-size="14" '
        'transform="rotate(-90 16 210)">R² (µm²)</text>',
        '<text x="400" y="60" font-size="13" fill="#d62728">least-squares fit</text>',
        '<text x="400" y="80" font-size="13" fill="#1f77b4">simulation</text>',
        "</svg>",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    verification_record, series = verification()
    sensitivity_record = sensitivity()
    resolution_record = resolution_check()

    results = {
        "case": "C08 phase-field grain growth",
        "units_note": "1 lattice cell = 1 µm (declared scale); time in lattice "
        "time units. K and R are scale-dependent; exponent n and "
        "mobility ratios are scale-free.",
        "verification": verification_record,
        "sensitivity": sensitivity_record,
        "resolution_check": resolution_record,
        "acceptance": {
            "exponent_target": 2.0,
            "exponent_tolerance": 0.4,
            "exponent_pass": abs(verification_record["growth_exponent_n"] - 2.0) <= 0.4,
            "r_squared_min": 0.9,
            "r_squared_pass": verification_record["linear_fit_r_squared"] > 0.9,
            "mobility_ratio_target": 2.0,
            "mobility_ratio_tolerance": 0.15,
            "mobility_pass": (
                abs(sensitivity_record["ratio_L1_over_L2"] - 2.0) <= 0.15
                and abs(sensitivity_record["ratio_L2_over_L4"] - 2.0) <= 0.15
            ),
        },
    }

    out_path = ROOT / "results" / "grain_growth_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_figure(series, ROOT / "results" / "figures" / "growth.svg")

    v = verification_record
    s = sensitivity_record
    print(f"R^2 - R0^2 = K t:  n = {v['growth_exponent_n']:.3f} "
          f"(target 2), K = {v['growth_rate_K_um2_per_time_unit']:.4f} µm²/time-unit, "
          f"R² = {v['linear_fit_r_squared']:.4f}")
    print(f"Mobility sensitivity: t(L=1)/t(L=2) = {s['ratio_L1_over_L2']:.3f}, "
          f"t(L=2)/t(L=4) = {s['ratio_L2_over_L4']:.3f} (target 2)")
    print(f"Wrote {out_path.relative_to(ROOT)} and results/figures/growth.svg")


if __name__ == "__main__":
    main()
