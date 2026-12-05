# 04 — Current Verified State & Implementation Roadmap

---

## 1. Current Verified State (Phase 1 — Complete)

The Phase 1 data acquisition, simulation, normalization, and validation layer is implemented, committed locally on `main` (head `2134f7e`), and verified with **25 passing tests** (`python3 -m unittest discover -s tests -v`).

### Existing Files
- **Core Package (`bond_pipeline/`):**
  - `bond_pipeline/__init__.py`, `bond_pipeline/__main__.py`
  - `bond_pipeline/schema.py` — `YieldCurvePoint`, `BondMasterRecord` (incl. `issue_size_cr`, `seniority`), `BondTradeRecord`, `GroundTruthRecord`, and strict CSV I/O
  - `bond_pipeline/pricing.py` — `year_fraction`, `interpolate_curve` (piecewise constant-forward + flat clamping), `accrued_interest`, `dirty_price`, `clean_price_from_yield`, `yield_from_clean_price`
  - `bond_pipeline/simulator.py` — OU curve + Feller-compliant CIR spread simulator with `seniority`/`issue_size_cr` coupling, illiquidity masking, cold-start holdouts, late stress regime, and `ground_truth_unobserved.csv` sampling
  - `bond_pipeline/validation.py` — Strict schema, weekday, enum, positive implied spread, and unobserved ground-truth disjointness validator
  - `bond_pipeline/pipeline.py` — CLI (`simulate`, `ingest`, `validate`) and orchestration API
  - `bond_pipeline/adapters/`: `common.py`, `fbil.py`, `nse_bse.py`, `kaggle.py`
- **Sample Raw Inputs (`sample_inputs/`):** `fbil_gsec_sample.csv`, `nse_corpbond15052025.csv`, `kaggle_bonds_sample.csv`
- **Tests (`tests/` — 25 passing tests):**
  - `tests/test_adapters.py` (4 tests)
  - `tests/test_pipeline.py` (7 tests — incl. Example 3.1 parity, curve clamping, CIR spread positivity, ground-truth disjointness)
  - `tests/test_pricing.py` (5 tests)
  - `tests/test_simulator.py` (3 tests)
  - `tests/test_validation.py` (6 tests)
- **Generated Default Dataset (`data/` — verified via `python3 -m bond_pipeline validate --input-dir data`):**
  - `data/yield_curve.csv`: **523** trading days (`2024-01-02` to `2025-12-31`, 9 standard tenors)
  - `data/bond_master.csv`: **250** bonds across **60** issuers
  - `data/bond_trades.csv`: **8,602** observed trades
  - `data/ground_truth_unobserved.csv`: **3,152** unobserved evaluation rows
  - **Cold-start bonds:** **40** (`16.0%`)
  - **Days between trades:** overall `median=4.0d`, `p75=12.0d`, `p95=66.0d` (`AAA`: med `3.0d` / p95 `9.0d`; `AA`: med `21.0d` / p95 `61.0d`; `A`: med `51.0d` / p95 `123.8d`; `BBB`: med `74.0d` / p95 `195.1d`)

---

## 2. Phase 2 Roadmap (Core Valuation & Calibration Engine in `src/`)

1. **Repository Layout Alignment & Environment Setup:**
   - Reorganize `bond_pipeline/` cleanly into `src/data/` (`schema.py`, `simulator.py`, `validation.py`, `adapters/`) and `src/pricing/` (`pricing.py`), keeping all 25 existing tests passing.
   - Add `requirements.txt` with exact `==` pinned versions (`numpy`, `pandas`, `scipy`, `lightgbm`, `scikit-learn`, `pytest`, `joblib`) and ensure packages are installed in the runtime environment.
2. **Extend `src/pricing/pricing.py` with Risk Sensitivities:**
   - Add `macaulay_duration`, `modified_duration`, `convexity`, `dv01`, and `price_spread_distribution(bond, eval_date, benchmark_yield_pct, spread_quantiles_bps)`.
3. **Leakage-Free Feature & Peer-Comparable Engine (`src/features/peers.py`):**
   - Strictly causal (`trade_date < eval_date`) feature builder: bond fundamentals + benchmark duration/convexity, staleness & OU-scaled staleness $s_{\text{OU}}(\Delta t)$, 5-level time-decayed peer fallback hierarchy, and 20-day market regime signals.
4. **Base Model & Conformal Calibration (`src/models/`):**
   - `src/models/quantile_model.py`: 9-quantile LightGBM (`random_state=42`), native `NaN` handling, row-wise non-crossing rearrangement, `> 1.0 bp` spread floor.
   - `src/models/calibration.py`: Standard CQR, Regime-Adaptive Exponentially Weighted CQR (`WeightedCQR`), OU-scaled staleness & peer-sparsity monotonicity guardrail, and strict interval nesting.
5. **Walk-Forward Evaluation & Benchmarks (`src/evaluation/benchmarks.py`, `src/main.py`):**
   - Temporal split (`Train: M1–14`, `Calib: M15–18`, `Test: M19–24`), evaluated separately on observed trades and `ground_truth_unobserved.csv`.
   - Output formatted summary tables and `artifacts/benchmark_report.json` (MAE/RMSE/Bias in bps & % par, PICP at 50/80/90/95%, sharpness, Winkler 90%, Pinball Loss, conditional slices by staleness/regime/rating, and p50/p95/p99 latency + throughput).

---

## 3. Phase 3 Roadmap (Invariants, Packaging & Final Submission)

1. **Dedicated Invariant, Calibration & Adversarial Test Suite (`tests/`):**
   - `tests/test_invariants.py`, `tests/test_calibration.py`, `tests/test_adversarial.py`:
     - Quantile nesting & non-crossing
     - Inverse yield–price monotonicity
     - Staleness & peer-sparsity interval-width monotonicity
     - Bond math parity (Example 3.1) & pull-to-par convergence
     - Adversarial edge cases (cold-start, zero-coupon, 1D/30Y maturity, +300 bps shock, NaNs)
     - Out-of-sample 90% empirical coverage bound `[0.86, 0.94]`
2. **Packaging & One-Command Reproducibility:**
   - `Dockerfile`, `Makefile` (`make run` < 3 minutes), updated `README.md`.
3. **Final Submission (`SUBMISSION.md`):**
   - Strict 800-word max across the exact 8 required sections (with measured benchmark numbers and Section 8: *AI Assistance Audit Log*), followed by final Git Commit SHA freeze before Sunday 5:00 PM IST.
