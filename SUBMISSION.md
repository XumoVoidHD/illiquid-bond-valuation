# Submission Header

- **Candidate Name:** `[DEFERRED — Candidate Full Name]`
- **Institution & Roll Identifier:** `[DEFERRED — Institution & Roll Number]`
- **GitHub Repository Link:** `https://github.com/XumoVoidHD/illiquid-bond-valuation`
- **Target Commit Hash:** `[DEFERRED — Pending Final Submission Freeze]`

## 1. Problem Definition

Price **non-actively traded Indian Corporate Bonds / Non-Convertible Debentures (NCDs)** across `AAA`–`BBB` ratings, `Senior`/`Subordinated` structures, and liquid, stale (15–90+ day), and cold-start tiers. Point estimates alone fail without calibrated uncertainty intervals because credit spreads widen nonlinearly under market stress and cold-start bonds lack trade history.

## 2. Solution Approach with usecase

A two-layer engine separates **credit-spread quantile estimation** (bps over G-Sec) from **deterministic DCF math** (`src/pricing/pricing.py`). To value an illiquid `AA` NBFC or unseen cold-start NCD, a strictly causal feature builder (`src/features/peers.py`) aggregates historical peer spreads and staleness signals (`trade_date < eval_date`), a 9-quantile LightGBM predicts spread quantiles `[0.025..0.975]`, conformal calibration (`StandardCQR` / `WeightedCQR`) produces nested spread intervals, and exact DCF converts them into `% of par` clean/dirty prices, duration, convexity, and face-scaled DV01.

## 3. User Interface Design wherever applicable

No GUI is required; deterministic CLI entrypoints drive the system:
- `make run` (`python -m src.main --data-dir data --output artifacts/benchmark_report.json --seed 42`): loads or simulates missing data, runs walk-forward evaluation, prints tables, and writes strict JSON (`allow_nan=False`).
- `python -m src.data {simulate,ingest,validate}`: generates synthetic markets or ingests offline FBIL, NSE/BSE, and Kaggle CSVs (zero runtime scraping).
- `make test`: runs the 150-test `pytest` suite.

## 4. System Architecture & Technical Approach

- **Data Provenance (`src/data/simulator.py`):** Default `seed=42` simulator (OU G-Sec curve, Feller-compliant CIR spreads, `issue_size_cr`/`seniority` coupling, 15% cold-start issuer holdouts, late stress shift) generates `250` bonds (`60` issuers), `8,602` observed trades, and `3,152` unobserved truth rows, alongside offline CSV adapters.
- **Causal Features (`src/features/peers.py`):** Pre-split normalization derives missing `clean_price` or `yield_pct` and rejects records missing both. Features enforce `trade_date < eval_date` across a 5-level time-decayed peer hierarchy, OU staleness $s_{\text{OU}}(\Delta t) = 1 - e^{-2\kappa\Delta t/252}$, and 20-day regime signals.
- **Modeling & Calibration (`src/models/`):** 9-quantile LightGBM (`random_state=42`, native `NaN` cold-start handling, non-crossing sort, `> 1.0 bp` spread floor) paired with unweighted `StandardCQR` and empirical `WeightedCQR` (`decay_gamma=0.96`, Kish effective sample size, conditional OU/sparsity guardrail, outward nesting).

## 5. Invariants, Concurrency & Edge Conditions

- **Financial & Conformal Invariants:** Exact DCF preserves `dirty = clean + accrued` below `0.01` par, validates `1 + y/m > 0`, enforces inverse yield–price ordering, and supports `1D`/`30Y` maturities, zero coupons, and `ACT/ACT`, `ACT/365`, `30/360`. `StandardCQR` rejects `ceil((n+1)*(1-alpha)) > n`, preserves valid negative adjustments, and enforces interval nesting.
- **Conditional Guardrail & Concurrency:** Guardrail expansion is monotone in `ou_staleness` and `peer_sparsity` *only with fixed raw predictions and calibrator state* (above spread floor). `QuantileSpreadModel.predict_single` reuses mutable native `SingleRowFast` buffers and is **not thread-safe** on a shared instance without external locking.

## 6. Empirical Benchmarks & Performance Metrics

Walk-forward split (`Train: 5,032` < `2025-03-01`; `Calib: 1,515` `2025-03-01..2025-07-01`; `Test >= 2025-07-01`, `Stress >= 2025-10-03`):
- **Observed Test (`n=2,055`):** MAE `11.57 bp` (`0.427% par`). `WeightedCQR` reaches `89.1%` 90%-PICP (`43.6 bp` width, `58.5 bp` Winkler) vs `StandardCQR` (`84.4%`, `66.8`) and raw (`78.4%`, `69.5`); stress (`n=1,034`): `88.3%` vs `78.7%` / `73.1%`.
- **Unobserved & Cold-Start (`n=1,862`):** MAE `23.94 bp` (`0.774% par`). `WeightedCQR` reaches `88.7%` 90%-PICP (`86.7 bp` width, `137.4` Winkler; cold-start `n=389`: `86.1%`, normal: `96.1%`, stress: `80.1%`) vs `StandardCQR` (`76.9%`) and raw (`73.9%`).
- **Latency & Runtime:** Single-bond e2e (`n=500`): `p50=0.650 ms`, `p95=0.819 ms`, `p99=1.599 ms`; batch `2,799 bonds/s`; clean absent-data wall time `16.98s` host / `19.03s` Docker (`--network none`); `150` passing `pytest` tests (`153.68s` host, `162.01s` Docker).

## 7. Trade-Off Analysis & Scalability Limits

Quantile LightGBM + CQR trades deep sequence models for sub-millisecond inference, native `NaN` handling, and `< 20s` container runs. Kish-weighted exponential decay adapts empirically to drift without exchangeable finite-sample guarantees during abrupt breaks (`80.1%` unobserved stress 90%-PICP). Concurrent serving requires per-worker instances or locking around `predict_single`.

## 8. AI Assistance Audit Log (Mandatory)

- **Tools & Models Used:** Codex (`gpt-6.1-sol`) for Phase 3 audit/plan; Antigravity (`Gemini 4 Hydrogen`, `Gemini 4 Neon`) for implementation and independent verification.
- **Confirmed AI-Introduced Defects & Fixes:**
  1. **DCF `0.01` floor & extreme yields (`src/pricing/pricing.py`):** Clipped `clean_price` at `0.01` (breaking `dirty = clean + accrued`) and missed near-boundary underflow/sensitivity overflow. Removed clipping, validated `1 + y/m > 0`, and hardened finiteness/error handling.
  2. **Incomplete trade skipping (`src/features/peers.py`):** Dropped rows missing price or yield while keeping original `calib_dates`. Normalized once before splitting.
  3. **Conformal rank & validation (`src/models/calibration.py`):** Clamped `ceil((n+1)*(1-alpha))` at `n`, accepted non-finite floors/scales, and skipped empty `update()` shape checks. Rejected unsupported ranks/shapes/non-finite parameters.
