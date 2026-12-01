# V&V report — 2D phase-field grain growth (C08)

**Solver version:** 0.1.0 · **Date:** 2026-12-01
**Reference:** analytical normal-grain-growth law `d^n − d0^n = K t` (R24),
with `n = 2` in 2D; PRISMS-PF (R22, DOI
[10.1038/s41524-020-0298-5](https://doi.org/10.1038/s41524-020-0298-5)) is the
external cross-code comparator and is **not** run here.

## 1. Question

Code verification: does the in-house multi-order-parameter Allen-Cahn solver
reproduce the parabolic grain-growth exponent `n = 2`, and does its coarsening
timescale scale inversely with mobility?

## 2. Method

- Model: `F = ∫[(κ/2)Σ|∇η_i|² + Σ(−α/2 η_i² + β/4 η_i⁴) + γΣ_{i<j}η_i²η_j²] dA`,
  Allen-Cahn explicit Euler, 5-point periodic Laplacian.
- Parameters: `κ = α = β = γ = 1` (lattice units), `dx = 1` cell, `dt = 0.1`.
- Initial condition: seeded Voronoi partition (24 grains on 96×96, seed 20240117).
- Length scale `R` from the interface-density proxy `R(t) = R(0)·I(0)/I(t)`,
  calibrated to the direct equivalent-circle radius at `t = 0`; this removes
  the step noise of counting surviving grains.
- Fit: least squares of `R² = R0² + K t` over `t ∈ [0, 200]` (201 samples);
  exponent from `log R` vs `log(t + R0²/K)`.
- Software: Python 3.13, numpy 2.5.5, pytest 9.2.0; repo-local `.venv`;
  deterministic seeds.

## 3. Results

| Quantity | Computed | Reference | Error | Tolerance | Pass? |
|---|---|---|---|---|---|
| Growth exponent `n` | 1.995 | 2 | −0.005 | ±0.4 | yes |
| R²-vs-t linearity | 0.9804 | 1 | −0.0196 | > 0.90 | yes |
| K (µm²/time-unit) | 0.5178 | > 0 (scale-dependent) | — | — | yes |
| t(1)/t(2) mobility ratio | 2.000 | 2 | 0.000 | ±0.15 | yes |
| t(2)/t(4) mobility ratio | 2.000 | 2 | 0.000 | ±0.15 | yes |
| Energy monotone | true | true | — | — | yes |

## 4. Convergence

- Refinement levels: 48×48 (12 grains) and 96×96 (24 grains), same seed 42,
  mobility and dt; exponent 2.114 and 1.919 respectively (both within ±0.4 of 2).
- Observed order of accuracy: **not determined** — grain topology differs
  between the two cases, so this is a resolution robustness check, not a
  grid-refinement sequence.
- GCI (fine grid): **not computed**.
- Asymptotic range: **not established**.

## 5. Limitations

- 2D only; idealised single-phase, equal-mobility grains. No ternary
  segregation, no anisotropy, no thermal field coupled in this run (the C07
  coupling is described but the shipped case uses a uniform synthetic field).
- `K` depends on the chosen mobility, interface energy and declared µm mapping;
  it is not a measured alloy kinetic coefficient.
- Interface-density radius is a stereological proxy; it matches the direct
  radius at `t = 0` but is not an independent micrograph measurement. The sharp
  Voronoi start relaxes to a diffuse interface during roughly the first
  time unit (proxy R rises ~0.3 µm before coarsening dominates); this transient
  is included in the reported fit window and contributes to the fit residual.
- PRISMS-PF cross-code comparison (R22) is **external literature**, not run
  here; no claim of code-to-code agreement is made.
- No plant microstructure images or data are used.

## 6. Reproduction

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest -q
.venv/Scripts/python scripts/run_case.py
```

Exact numbers: `results/grain_growth_results.json`.
