# 02 — Architectural Decision Records (ADRs)

All implementation phases treat these ADRs as binding unless explicitly revised.

---

## ADR-1: Target Instrument — Illiquid Indian Corporate Bonds / NCDs
- **Decision:** Model fixed-rate Indian Corporate Bonds / Non-Convertible Debentures (NCDs) spanning:
  - **Credit Ratings:** `AAA`, `AA+`, `AA`, `AA-`, `A+`, `A`, `BBB+`, `BBB`
  - **Sectors:** `PSU`, `Banking`, `NBFC`, `Infrastructure`, `Manufacturing`, `Telecom`
  - **Maturities:** 1Y–15Y, plus zero-coupon (`coupon_freq=0`) and 30Y edge cases
  - **Structure:** `seniority` (`Senior`, `Subordinated`) and `issue_size_cr` (`50` to `2500` INR Cr)
- **Rationale:** Directly aligns with Yubi Wealth's fixed-income domain and exhibits genuine three-tier structural illiquidity:
  1. **Liquid Tier (`AAA` / large issuers):** Trades every 1–5 trading days.
  2. **Illiquid / Stale Tier (`AA`, `A`, `BBB`):** Goes untraded for 15–90+ calendar days.
  3. **Cold-Start Tier:** Newly issued or private-placement bonds with zero historical trades.

---

## ADR-2: Two-Layer Valuation (ML Credit Spread + Deterministic DCF)
- **Decision:** Predict **credit spread (bps)** over the risk-free G-Sec benchmark curve with ML, then map `[lower_spread, median_spread, upper_spread]` through exact deterministic fixed-income DCF math into Clean Price, Dirty Price, Accrued Interest, Macaulay/Modified Duration, Convexity, and DV01.
- **Rejected Alternatives:** Direct ML prediction of raw clean price.
- **Rationale:**
  - Bond prices shift mechanically due to pull-to-par, coupon accrual/ex-coupon jumps, and G-Sec curve moves.
  - Separating credit-spread inference from deterministic bond math eliminates impossible prices (e.g., prices violating pull-to-par or negative yields), guarantees strict inverse yield–price monotonicity (`price(upper_spread) <= price(median_spread) <= price(lower_spread)`), and naturally captures asymmetric price intervals via positive bond convexity.

---

## ADR-3: Base Estimator — Quantile LightGBM
- **Decision:** Use **Quantile LightGBM** (`objective="quantile"`, fixed `random_state=42`) across 9 quantiles:
  `QUANTILES = (0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975)`
  with row-wise sorting/rearrangement for non-crossing quantiles and a strict `> 1.0 bp` spread floor.
- **Rejected Alternatives:**
  - *Linear / Ridge Quantile Regression:* Assumes additive/symmetric structure; credit spreads are strongly right-skewed with non-linear rating $\times$ regime interactions.
  - *Neural Networks / Deep Ensembles:* Slower to train/tune and harder to guarantee `< 3 min` deterministic container execution.
  - *Gaussian Processes:* $O(N^3)$ scaling and poor native handling of missing values and mixed tabular features.
- **Rationale:** Sub-millisecond inference, strong tabular accuracy, non-linear interaction capture, and **native `NaN` handling** for cold-start bonds (`days_since_last_trade = NaN`, `last_observed_spread_bps = NaN`).

---

## ADR-4: Uncertainty Calibration — CQR + Regime-Adaptive Weighted CQR + Monotonicity Guardrail
- **Decision:** Wrap Quantile LightGBM with **Standard Conformalized Quantile Regression (CQR)** and **Regime-Adaptive Exponentially Weighted CQR (`WeightedCQR`)**, augmented by an **OU-scaled staleness & peer-sparsity monotonicity floor** and strict interval nesting.
- **Rejected Alternatives:**
  - *Monte Carlo / Binomial-Trinomial Trees:* Simulate *assumed* theoretical rate paths without empirical calibration against realized valuation/staleness residuals.
  - *Raw Quantile GBDTs:* Consistently under-cover out-of-sample, especially under distribution shift.
  - *Standard Split Conformal (symmetric $\pm Q$ around median):* Applies a constant width regardless of whether a bond is a fresh `AAA` PSU or a 90-day stale `BBB` NBFC.
- **Rationale:** CQR preserves adaptive, heteroscedastic per-bond interval widths while providing finite-sample coverage guarantees (~90% PICP for 90% intervals) under exchangeability in unweighted `StandardCQR`. `WeightedCQR` uses exponential decay and Kish effective sample size as an empirical adaptation heuristic under market stress drift (without claiming exchangeable split-conformal guarantees under arbitrary distribution shift). With raw quantile predictions and calibration state held fixed (before lower spread-floor clipping), the OU-scaled guardrail ensures strictly wider intervals for higher staleness and peer sparsity; end-to-end counterfactual width can still vary when base-model raw quantile widths differ across features.

---

## ADR-5: Leakage-Free Peer-Comparable Fallback Hierarchy + Staleness Features
- **Decision:** Compute features for `(eval_date, isin)` using strictly historical trades (`trade_date < eval_date`), combining:
  - 5-level time-decayed peer-comparable spread hierarchy (30-day lookback):
    1. Same `issuer` (excluding target ISIN)
    2. Same `(rating, sector, tenor_bucket)`
    3. Same `(rating, tenor_bucket)`
    4. Same `rating`
    5. Market-wide fallback
  - Staleness features (`days_since_last_trade`, `is_cold_start`, OU-scaled staleness $s_{\text{OU}}(\Delta t)$), rolling trade counts, benchmark shift since last trade, and 20-day market regime signals.
- **Rejected Alternatives:** Per-bond ARIMA or standalone Kalman Filters, which collapse completely on cold-start bonds (0 trades) and ultra-stale bonds (2–4 trades/year).

---

## ADR-6: Dual-Mode Offline Data Strategy & Strict Walk-Forward Validation
- **Decision:**
  - Default to a deterministic, market-calibrated offline simulator (`simulator.py`) for reproducible `< 3 min` container runs, while supporting plug-and-play offline CSV adapters (FBIL G-Sec, NSE/BSE WDM, Kaggle Corporate Bonds).
  - Evaluate strictly via walk-forward temporal splitting:
    - **Train:** Months 1–14 (`bond_trades.csv`)
    - **Calibration:** Months 15–18 (`bond_trades.csv`)
    - **Out-of-Sample Test (incl. stress regime):** Months 19–24, evaluated separately on observed `bond_trades.csv` and unobserved/cold-start `ground_truth_unobserved.csv`.
- **Rejected Alternatives:** Live web scraping at runtime (non-deterministic, breaks offline grading containers) and random K-fold CV (severe temporal look-ahead leakage).
