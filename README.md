# Illiquid Asset Valuation & Uncertainty Calibration

Modular, zero-dependency Python data layer for acquiring, simulating, normalizing, and validating datasets for **non-actively traded (illiquid) Indian Corporate Bonds / Non-Convertible Debentures (NCDs)**.

## Project Structure

- [bond_pipeline/schema.py](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/bond_pipeline/schema.py) — Canonical schemas, enums (`VALID_RATINGS`, `VALID_SECTORS`, `VALID_DAY_COUNTS`, `VALID_SENIORITIES`, `STANDARD_TENORS`), dataclasses, and deterministic CSV readers/writers.
- [bond_pipeline/pricing.py](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/bond_pipeline/pricing.py) — Day-count conventions (`ACT/ACT`, `ACT/365`, `30/360`), piecewise constant-forward-rate curve interpolation with flat end-point clamping, `accrued_interest`, `dirty_price`, `clean_price_from_yield`, and `yield_from_clean_price`.
- [bond_pipeline/simulator.py](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/bond_pipeline/simulator.py) — Deterministic, market-calibrated offline simulator using Ornstein–Uhlenbeck curve factors, Feller-compliant Cox–Ingersoll–Ross (CIR) credit spreads, `issue_size_cr` and `seniority` spread/liquidity calibration, ~15% cold-start issuer holdouts, late-horizon stress regime shift, and `ground_truth_unobserved.csv` evaluation emission.
- [bond_pipeline/adapters/fbil.py](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/bond_pipeline/adapters/fbil.py) — Offline CSV adapter for FBIL (`fbil.org.in`) G-Sec par / zero-coupon yield curves (wide, long, and matrix layouts).
- [bond_pipeline/adapters/nse_bse.py](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/bond_pipeline/adapters/nse_bse.py) — Offline CSV adapter for NSE / BSE Corporate Bond & WDM daily trade reports (including filename date inference, `issue_size_cr`/`seniority` normalization, and intraday VWAP/VWAY aggregation).
- [bond_pipeline/adapters/kaggle.py](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/bond_pipeline/adapters/kaggle.py) — Offline CSV adapter for public Kaggle corporate bond datasets (solves missing clean price or yield from bond terms, normalizes `issue_size_cr`/`seniority`, and aggregates intraday trades).
- [bond_pipeline/validation.py](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/bond_pipeline/validation.py) — Strict schema/referential/weekday/date-ordering/enum/spread validator (including `ground_truth_unobserved.csv` disjointness checks) and liquidity summary reporter.
- [bond_pipeline/pipeline.py](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/bond_pipeline/pipeline.py) — High-level API (`run_simulation_pipeline`, `ingest_real_datasets`, `load_dataset`, `save_dataset`) and CLI.

## Quickstart

### 1. Generate Default Simulated Dataset

```bash
python3 -m bond_pipeline simulate --output-dir data
```

Outputs validated CSVs into `data/`:
- `data/yield_curve.csv` (`date,tenor_years,benchmark_yield_pct`)
- `data/bond_master.csv` (`isin,issuer,sector,rating,coupon_pct,coupon_freq,day_count,issue_date,maturity_date,face_value,issue_size_cr,seniority`)
- `data/bond_trades.csv` (`trade_date,isin,clean_price,yield_pct,trade_volume_cr`)
- `data/ground_truth_unobserved.csv` (`eval_date,isin,true_spread_bps,true_yield_pct,true_clean_price`)

### 2. Ingest Real Offline CSVs

NSE/BSE + FBIL:
```bash
python3 -m bond_pipeline ingest \
  --fbil sample_inputs/fbil_gsec_sample.csv \
  --trades sample_inputs/nse_corpbond15052025.csv \
  --source nse_bse \
  --output-dir out_nse
```

Kaggle + FBIL:
```bash
python3 -m bond_pipeline ingest \
  --fbil sample_inputs/fbil_gsec_sample.csv \
  --trades sample_inputs/kaggle_bonds_sample.csv \
  --source kaggle \
  --output-dir out_kaggle
```

### 3. Validate Existing Standardized Directory

```bash
python3 -m bond_pipeline validate --input-dir data
```

### 4. Run Tests

```bash
python3 -m unittest discover -s tests -v
```
