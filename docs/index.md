# Documentation index

- `README.md` — case overview, data policy, method, results and limitations.
- `CONTRIBUTING.md` — contribution flow and evidence standard.
- `src/phase_field.py` — 2D multi-order-parameter Allen-Cahn grain-growth solver.
- `src/kinetics.py` — kinetic-fit metric (`R^n − R0^n = K t`).
- `scripts/run_case.py` — one-command reproduction; writes `results/`.
- `docs/results.md` — computed results with units and the mobility sensitivity.
- `docs/vv_report.md` — verification and validation report for this case.
- `docs/model_card.md`, `docs/vv_template.md` — reporting templates.
- `results/grain_growth_results.json`, `results/figures/growth.svg` — generated evidence.
- `.github/workflows/ci.yml` — automated checks.

Case-specific results and reproduction notes are in `README.md`, `docs/results.md`
and `docs/vv_report.md`.
