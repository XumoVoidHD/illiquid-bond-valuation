# Illiquid Asset Valuation & Uncertainty Calibration

End-to-end deterministic valuation and conformal uncertainty calibration engine for **non-actively traded Indian Corporate Bonds and Non-Convertible Debentures (NCDs)**, separating ML credit-spread quantile inference from exact deterministic fixed-income DCF math.

## One-Command Execution (< 3 min)

Run the full build-and-evaluate pipeline end-to-end in a single command:

```bash
# Containerized (reference build + run ~80s; timing depends on hardware/network)
docker build -t illiquid-bond-valuation . && docker run --rm --network none illiquid-bond-valuation

# Local Python 3.12 (auto-bootstraps pinned dependencies if absent; reference runtime ~17s)
make run
```

## Architecture & Pipeline

1. **Data Layer & Offline Adapters ([src/data/](src/data/)):**
   - [schema.py](src/data/schema.py): Canonical dataclasses (`YieldCurvePoint`, `BondMasterRecord`, `BondTradeRecord`, `GroundTruthRecord`) and deterministic CSV I/O.
   - [simulator.py](src/data/simulator.py): Market-calibrated offline simulator (OU G-Sec curve, Feller-compliant CIR spreads, `issue_size_cr`/`seniority` liquidity coupling, ~15% cold-start issuer holdouts, late stress regime shift).
   - [adapters/](src/data/adapters/): Offline CSV adapters for FBIL G-Sec (`fbil.py`), NSE/BSE WDM (`nse_bse.py`), and Kaggle corporate bonds (`kaggle.py`). Zero runtime web scraping.
   - [validation.py](src/data/validation.py): Strict schema, weekday, enum, positive implied spread, and ground-truth disjointness validation.
2. **Deterministic Bond Pricing ([src/pricing/pricing.py](src/pricing/pricing.py)):**
   - `ACT/ACT` (ICMA coupon periods / ISDA year fractions), `ACT/365`, `30/360`; piecewise constant-forward-rate curve interpolation with flat boundary clamping.
   - Exact clean/dirty price (`dirty = clean + accrued`), YTM bisection solver, Macaulay/Modified duration, convexity, face-scaled DV01, and `price_spread_distribution`.
3. **Leakage-Free Feature Engine ([src/features/peers.py](src/features/peers.py)):**
   - Strictly causal (`trade_date < eval_date`) 5-level time-decayed peer-comparable hierarchy (`issuer` -> `(rating, sector, tenor_bucket)` -> `(rating, tenor_bucket)` -> `rating` -> market-wide), OU-scaled staleness $s_{\text{OU}}(\Delta t)$, 20-day market regime signals, and pre-split normalization (`normalize_observed_trades`).
4. **Quantile Model & Conformal Calibration ([src/models/](src/models/)):**
   - [quantile_model.py](src/models/quantile_model.py): 9-quantile LightGBM (`random_state=42`) with native `NaN` cold-start handling, non-crossing rearrangement, `> 1.0 bp` spread floor, and `SingleRowFast` C-API single-bond inference.
   - [calibration.py](src/models/calibration.py): `StandardCQR` (unweighted split-conformal, rejecting unsupported `ceil((n+1)*(1-alpha)) > n`) and `WeightedCQR` (exponentially decayed Kish-weighted empirical drift adaptation + conditional OU-staleness & peer-sparsity guardrail + strict interval nesting).
5. **Walk-Forward Evaluation ([src/evaluation/benchmarks.py](src/evaluation/benchmarks.py), [src/main.py](src/main.py)):**
   - Strict temporal split (`Train: M1–14`, `Calib: M15–18`, `Test: M19–24`), evaluated separately on observed trades and unobserved/cold-start truth, outputting console tables and strict JSON ([artifacts/benchmark_report.json](artifacts/benchmark_report.json)).

## Units & Interval Interpretation

- **Credit Spreads:** Basis points (`bps`) over the interpolated G-Sec curve; floored strictly above `1.0 bp` (`1.01 bp`).
- **Bond Prices & Accrued Interest:** `% of par` (per `100` face value), preserving `dirty = clean + accrued` without artificial price floors. Spread quantiles `[q_lo, q_hi]` invert monotonically into clean price intervals `[P(q_hi), P(q_lo)]`.
- **DV01:** Scaled to `bond.face_value` (`(face_value / 100) * D_mod * P_dirty * 1e-4`).
- **Calibration Guarantees:** `StandardCQR` satisfies finite-sample `1 - alpha` marginal coverage under exchangeability when `ceil((1 - alpha) * (n + 1)) <= n`. `WeightedCQR` uses Kish-weighted exponential decay (`decay_gamma=0.96`) as an empirical heuristic under regime drift rather than an exchangeable finite-sample guarantee. Guardrail width expansion is **conditionally monotone** in `ou_staleness` and `peer_sparsity` when raw model predictions and calibrator state are fixed (and above the spread floor).

## Setup & Commands

Requires Python 3.12, GNU Make, and OpenMP (`libgomp1` on Debian/Ubuntu). Docker installs these prerequisites. First-time local setup downloads pinned dependencies from [requirements.txt](requirements.txt); pipeline execution uses no network. Override the setup interpreter with `make setup BOOTSTRAP_PYTHON=/path/to/python3.12` if needed.

```bash
# Run end-to-end pipeline (auto-creates .venv if missing; generates data if missing -> features -> train -> calibrate -> evaluate -> JSON)
make run
# Configurable paths:
make run DATA_DIR=/tmp/clean_data OUTPUT=/tmp/clean_out/report.json SEED=42

# Optional explicit environment setup
make setup

# Run full automated pytest suite (150 tests; auto-creates .venv if missing)
make test
# Or directly: .venv/bin/python -m pytest -q
```

### Offline Data Ingestion CLI

```bash
.venv/bin/python -m src.data simulate --output-dir data
.venv/bin/python -m src.data ingest --fbil sample_inputs/fbil_gsec_sample.csv --trades sample_inputs/nse_corpbond15052025.csv --source nse_bse --output-dir out_nse
.venv/bin/python -m src.data ingest --fbil sample_inputs/fbil_gsec_sample.csv --trades sample_inputs/kaggle_bonds_sample.csv --source kaggle --output-dir out_kaggle
.venv/bin/python -m src.data validate --input-dir data
```

### Container Execution (Network-Disabled)

```bash
docker build -t illiquid-bond-valuation .
docker run --rm --network none illiquid-bond-valuation make run DATA_DIR=/tmp/clean_data OUTPUT=/tmp/clean_out/report.json
docker run --rm --network none illiquid-bond-valuation make test
```

## Report & Measured Results (`seed=42`)

Latest run writes [artifacts/benchmark_report.json](artifacts/benchmark_report.json):
- **Observed Test (`n=2,055`):** `WeightedCQR` 90% PICP `89.1%` (Normal `90.0%`, Stress `88.3%`), spread MAE `11.57 bp`, clean-price MAE `0.427% par`, Winkler-90 `58.5 bp` (vs raw `78.4%` PICP / `69.5` Winkler).
- **Unobserved & Cold-Start Test (`n=1,862`):** `WeightedCQR` 90% PICP `88.7%` (Cold-start `86.1%`, Normal `96.1%`, Stress `80.1%`), spread MAE `23.94 bp`, clean-price MAE `0.774% par`, Winkler-90 `137.4 bp`.
- **Latency & Wall Time:** Single-bond e2e `p50=0.650 ms` (`p95=0.819 ms`, `p99=1.599 ms`); batch `2,799 bonds/s`; clean absent-data end-to-end runtime `16.98s` host / `19.03s` Docker (`< 180s` limit).

## Limitations

- **Concurrency:** `QuantileSpreadModel.predict_single` reuses mutable per-instance LightGBM `SingleRowFast` native C-API buffers for sub-millisecond inference; a single fitted instance is **not thread-safe** for concurrent `predict_single` calls without external locking or per-worker instances.
- **Empirical Calibration & Synthetic Provenance:** Default benchmark metrics use synthetic market-calibrated data; `WeightedCQR` adapts empirically via exponential decay and does not guarantee exact finite-sample coverage during abrupt structural breaks (`stress` unobserved P90 `80.1%`).

## Export a Report

The container removes its filesystem on exit. To keep the generated JSON on your machine:

```bash
mkdir -p artifacts
docker run --rm --network none -v "$PWD/artifacts:/results" illiquid-bond-valuation python -m src.main --output /results/benchmark_report.json
```

## Submission Snapshot

Candidate: **Vedansh Sahay**, **VIT Chennai**, registration **23BRS1088**; selected **Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration**.

The `submission-v1` release identifies the frozen source commit. Resolve it with `git rev-parse submission-v1^{commit}`. The release includes a copy of `SUBMISSION.md` with that exact SHA filled in and a ready-to-send handoff message. The tracked document uses the release reference because a Git commit cannot embed its own hash. Submit the literal SHA from the release; later commits do not change that snapshot.
