# Submission Header: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

- **Candidate Name:** `Vedansh Sahay`
- **Institution & Roll Identifier:** `VIT Chennai | 23BRS1088`
- **GitHub Repository Link:** `https://github.com/XumoVoidHD/illiquid-bond-valuation`
- **Target Commit Hash:** `[DEFERRED — Pending Final Submission Freeze]`

## 1. Problem Definition

Price **non-actively traded Indian Corporate Bonds / NCDs** across `AAA`–`BBB`, `Senior`/`Subordinated`, and liquid, stale (15–90+ day), and cold-start tiers. Point estimates alone fail under nonlinear stress widening; outputs must pair point valuations with calibrated confidence intervals.

## 2. Solution Approach with usecase

- **User Workflow (Step-by-Step):**
  1. **Ingest/Simulate:** Load G-Sec curve, bond master, and sparse trades (offline FBIL/NSE/BSE/Kaggle CSVs or deterministic simulator).
  2. **Causal Features:** For any stale `AA` NBFC or cold-start NCD on `eval_date`, aggregate strictly causal (`trade_date < eval_date`) peer spreads, OU staleness, and 20-day regime signals.
  3. **Spread & Interval Inference:** Predict 9 spread quantiles (`[0.025..0.975]`) via LightGBM and calibrate nested 50%/80%/90%/95% intervals (`StandardCQR`/`WeightedCQR`).
  4. **Deterministic DCF:** Map calibrated spreads to `% par` clean/dirty price intervals, YTM, duration, convexity, face-scaled DV01, and JSON output.
- **Decision Trade-Off & Rationale:** Modeling **credit spreads (bps)** over G-Sec plus exact DCF—instead of end-to-end price regression—preserves coupon/day-count parity, removes rate-level drift, and generalizes across maturities and curve shocks.

## 3. User Interface Design wherever applicable

Deterministic CLI and Python API (no GUI required):
- **One-Command Run:** `make run` (auto-bootstraps `.venv` if absent) or `docker build -t illiquid-bond-valuation . && docker run --rm illiquid-bond-valuation` writes strict JSON (`allow_nan=False`).
- **Data & Tests:** `python -m src.data {simulate,ingest,validate}` (zero runtime scraping); `make test` runs `150` `pytest` checks.

## 4. System Architecture & Technical Approach

- **Data (`src/data/`):** Market-calibrated simulator (`seed=42`, OU G-Sec curve, Feller CIR spreads, liquidity coupling, 15% cold-start holdouts, late stress) and offline CSV adapters.
- **Causal Features (`src/features/peers.py`):** Pre-split `normalize_observed_trades` derives missing price or yield and rejects records missing both. Sorted NumPy indices enable `O(log N)` slicing across a 5-level time-decayed peer hierarchy, $s_{\text{OU}}(\Delta t)=1-e^{-2\kappa\Delta t/252}$, and 20-day regime signals.
- **Models & DCF (`src/models/`, `src/pricing/pricing.py`):** 9-quantile LightGBM (`random_state=42`, native `NaN` cold-start handling, non-crossing sort, `>1.0 bp` floor, `SingleRowFast` C-API) paired with `StandardCQR` and empirical `WeightedCQR` (`decay_gamma=0.96`, Kish `n_eff`, conditional guardrail, outward nesting) and exact DCF.

## 5. Invariants, Concurrency & Edge Conditions

- **Financial & Conformal Invariants:** Exact DCF preserves `dirty = clean + accrued` below `0.01` par, checks `1+y/m > 0`, enforces inverse yield–price ordering, and handles `1D`/`30Y`, zero-coupon, and `ACT/ACT`, `ACT/365`, `30/360`. `StandardCQR` rejects `ceil((n+1)*(1-alpha)) > n`, retains negative adjustments, and enforces nesting.
- **Guardrail, Concurrency & Tests:** Guardrail width is monotone in `ou_staleness`/`peer_sparsity` *only with fixed raw predictions and calibrator state*. `predict_single` reuses mutable `SingleRowFast` buffers (**not thread-safe** without locking). `150` tests cover causality, permutation invariance, extreme-yield boundaries, and zero-peer cold-start fallbacks.

## 6. Empirical Benchmarks & Performance Metrics

- **Environment & Baseline:** Python 3.12 (`python:3.12-slim` CPU, `--network none`, `seed=42`, `decay_gamma=0.96`); 24-month daily simulator (`250` bonds, `60` issuers, `8,602` observed trades, `3,152` unobserved rows, 75–95% masking, +50 bp rate / +150 bp spread stress). Split: `Train: 5,032` (`<2025-03-01`), `Calib: 1,515` (`2025-03-01..2025-07-01`), `Test >= 2025-07-01` (`Stress >= 2025-10-03`).
- **Observed Test (`n=2,055`):** MAE `11.57 bp` (`0.427% par`). `WeightedCQR` hits `89.1%` 90%-PICP (`43.6 bp` width, `58.5` Winkler) vs `StandardCQR` (`84.4%`, `66.8`) and raw (`78.4%`, `69.5`); stress (`n=1,034`): `88.3%` vs `78.7%`/`73.1%`.
- **Unobserved & Cold-Start (`n=1,862`):** MAE `23.94 bp` (`0.774% par`). `WeightedCQR` hits `88.7%` 90%-PICP (`86.7 bp` width, `137.4` Winkler; cold-start `n=389`: `86.1%`, normal: `96.1%`, stress: `80.1%`) vs `StandardCQR` (`76.9%`) and raw (`73.9%`).
- **Latency & Runtime:** Single-bond e2e (`n=500`): `p50=0.650 ms`, `p95=0.819 ms`, `p99=1.599 ms`; batch `2,799 bonds/s`; clean absent-data wall time `16.98s` host / `19.03s` Docker; `150` tests (`153.68s` host / `162.01s` Docker).

## 7. Trade-Off Analysis & Scalability Limits

- **Trade-Offs:** LightGBM + CQR trades deep sequence models for sub-millisecond inference, native `NaN` cold-start support, and `<20s` runs. Kish decay adapts empirically without exchangeable finite-sample guarantees during abrupt breaks (`80.1%` unobserved stress P90).
- **10× Scale (~2.5k bonds, ~86k trades, 10× QPS) Bottlenecks & Remediation:** Bottlenecks are Python-loop DCF/features, `O(N log N)` daily `WeightedCQR` re-sorting, `n_jobs=1` retraining, and mutable `SingleRowFast` buffers. Remediation: vectorized NumPy/Cython DCF, incremental peer caches + order-statistic CQR, multi-core retraining, and stateless per-worker `SingleRowFast` replicas.

## 8. AI Assistance Audit Log (Mandatory)

- **Tools Used:** Codex (`gpt-6.1-sol`) for Phase 3 audit/plan; Antigravity (`Gemini 4 Hydrogen`, `Gemini 4 Neon`) for implementation and verification.
- **Confirmed AI Defects & Fixes:**
  1. **DCF floor & extreme yields (`src/pricing/pricing.py`):** Clipped `clean_price` at `0.01` (breaking `dirty = clean + accrued`) and missed boundary underflow/overflow; removed clip, enforced `1+y/m > 0`, checked finiteness.
  2. **Trade skipping (`src/features/peers.py`):** Dropped rows missing price/yield while keeping `calib_dates`; added pre-split normalization.
  3. **Conformal validation (`src/models/calibration.py`):** Clamped `ceil((n+1)*(1-alpha))` at `n`, accepted non-finite params, skipped empty `update()` shape checks; enforced strict rejection.
