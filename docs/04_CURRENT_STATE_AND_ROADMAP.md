# 04 — Current Verified State & Implementation Roadmap

---

## 1. Current Verified State (Phases 1–3 Complete)

All three implementation phases are complete on `main`, verified with **150 passing `pytest` tests** (host `153.68s` and network-disabled `python:3.12-slim` Docker container `162.01s`) and clean absent-data execution in **16.98s** host / **19.03s** Docker (`< 180s` target).

### Implemented Modules (`src/`)
- **Data Layer ([src/data/](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/src/data/)):**
  - `schema.py`, `simulator.py`, `validation.py`, `pipeline.py`, and offline adapters (`adapters/common.py`, `fbil.py`, `nse_bse.py`, `kaggle.py`).
  - Default simulated dataset (`data/`, `seed=42`): `523` curve days, `250` bonds across `60` issuers (`16.0%` cold-start), `8,602` observed trades, `3,152` unobserved evaluation rows.
- **Fixed-Income Math ([src/pricing/pricing.py](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/src/pricing/pricing.py)):**
  - Exact DCF pricing without artificial `0.01` clean-price clipping (`dirty = clean + accrued`), explicit compounding yield-domain validation, `yield_from_clean_price`, `macaulay_duration`, `modified_duration`, `convexity`, face-scaled `dv01`, and `price_spread_distribution`.
- **Causal Feature & Peer Engine ([src/features/peers.py](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/src/features/peers.py)):**
  - Pre-split trade normalization (`normalize_observed_trades`, `normalize_trade_record`), strictly causal (`trade_date < eval_date`) 5-level time-decayed peer fallback, OU-scaled staleness $s_{\text{OU}}(\Delta t)$, and 20-day regime signals.
- **Quantile Model & Calibration ([src/models/](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/src/models/)):**
  - `quantile_model.py`: 9-quantile LightGBM (`random_state=42`), native `NaN` cold-start handling, non-crossing rearrangement, `> 1.0 bp` spread floor, `SingleRowFast` C-API single-bond predictor (non-thread-safe shared buffer documented).
  - `calibration.py`: `StandardCQR` (explicitly rejecting unsupported `ceil((n+1)*(1-alpha)) > n`), `WeightedCQR` (Kish-weighted empirical drift adaptation), conditional OU/sparsity guardrail, and strict outward nesting.
- **Walk-Forward Benchmarks & CLI ([src/evaluation/benchmarks.py](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/src/evaluation/benchmarks.py), [src/main.py](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/src/main.py)):**
  - Canonical `(trade_date, isin)` trade sorting + pre-split normalization, strict temporal split (`Train: M1–14`, `Calib: M15–18`, `Test: M19–24`), strict RFC-8259 JSON (`allow_nan=False`) output to `artifacts/benchmark_report.json`.

### Packaging & Automated Test Suite
- **Packaging:** `Makefile` (`setup`, `run`, `test`), `Dockerfile` (`python:3.12-slim` + `libgomp1` + `make`), pinned `requirements.txt`, `pyproject.toml`.
- **Tests (`tests/` — 150 passing):**
  - Phase 1–2 suites: `test_adapters.py`, `test_benchmarks.py`, `test_features.py`, `test_models_and_calibration.py`, `test_pipeline.py`, `test_pricing.py`, `test_simulator.py`, `test_validation.py`.
  - Phase 3 suites: `test_invariants.py` (DCF below `0.01`, yield domain, pull-to-par clean vs dirty, `1D`/`30Y` edge cases, unseen ISIN/issuer e2e), `test_calibration.py` (rank bounds, negative CQR scores, metadata validation, conditional guardrail & counterexample), `test_adversarial.py` (incomplete trade normalization, same-day/future perturbation, row-order invariance, truth exclusion, clean-run determinism).

---

## 2. Phase 3 Verification & Submission Gate Status

1. **Completed by Hydrogen:** Core correctness fixes (Issues #1–#4), initial Phase 3 invariant/calibration/adversarial tests, `Makefile`/`Dockerfile`/docs, `SUBMISSION.md` draft with deferred personal details.
2. **Completed by Neon:** Independent audit & reproduction of Issues #1–#4, filed Issues #5–#6 with small hardening fixes, added 10 high-value behavior/regression tests (`150` passing host & offline Docker), verified fresh `--no-cache` container install and `< 20s` offline `make run`, recorded in [docs/06_NEON_VERIFICATION_RECORD.md](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/docs/06_NEON_VERIFICATION_RECORD.md).
3. **Remaining Before Freeze:**
   - Parent verification & closing of GitHub issues #1–#6.
   - Candidate fills personal details & freezes final commit SHA in `SUBMISSION.md`.
