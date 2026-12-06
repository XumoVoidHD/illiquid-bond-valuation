# Submission Header: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

- **Candidate Name:** Vedansh Sahay
- **Institution & Roll Identifier:** VIT Chennai | 23BRS1088
- **GitHub Repository Link:** https://github.com/XumoVoidHD/illiquid-bond-valuation
- **Target Commit Hash:** Resolve `git rev-parse submission-v1^{commit}`; the release attachment contains the literal SHA.

## 1. Problem Definition

Estimate clean/dirty prices and uncertainty for illiquid Indian corporate bonds and NCDs, including stale trades, unseen issuers, and cold starts. Predictions must respect fixed-income identities and distinguish marginal calibration from reliability under stress.

## 2. Solution Approach with usecase

1. Load offline benchmark curves, bond terms, and sparse trades, or generate deterministic synthetic data.
2. For a stale AA NBFC bond or unseen NCD, aggregate historical peer spreads using only trades strictly before valuation.
3. Predict nine credit-spread quantiles using LightGBM; calibrate nested 50/80/90/95% intervals.
4. Convert spread quantiles through exact DCF into prices and calculate duration, convexity, and face-scaled DV01.

Modeling spreads over G-Sec rather than prices separates credit uncertainty from coupon schedules and interest-rate levels. This preserves deterministic financial math across instruments.

## 3. User Interface Design wherever applicable

The CLI supports `make run`, automatically installing pinned dependencies when absent, and `make test`. Docker provides a complete isolated runtime. `python -m src.data` handles simulation, validation, and offline FBIL/NSE/BSE/Kaggle ingestion. Results appear as console tables and strict JSON in `artifacts/benchmark_report.json`. No GUI or runtime scraping is required.

## 4. System Architecture & Technical Approach

The simulator combines OU benchmark curves, Feller-compliant CIR credit spreads, liquidity masking, cold-start holdouts, and a late stress regime. Dataclasses validate canonical inputs; missing trade price/yield is derived before splitting.

Sorted NumPy indices support causal history searches. Features include fundamentals, five-level time-decayed peers, OU staleness, and regime signals. Nine deterministic LightGBM quantile regressors support missing features, rearrange crossing quantiles, and floor spreads above 1bp. Standard CQR uses finite-sample order statistics under exchangeability; WeightedCQR applies exponential decay, Kish effective sample size, conditional width guardrails, and outward nesting. DCF reverses spread quantiles into price quantiles.

## 5. Invariants, Concurrency & Edge Conditions

Prices satisfy dirty = clean + accrued, including below 0.01% par. Tests verify inverse yield–price ordering, day-count parity, pull-to-par, nested intervals, strict spread floors, and single/batch agreement. Adversarial cases include 1D/30Y maturities, zero coupons, zero peers, unseen issuers, shocks, extreme yields, malformed inputs, and same-day/future-label perturbations.

Guardrail monotonicity holds with raw predictions and calibration state fixed. Single-row native buffers require external locking or separate model instances for concurrent callers. Unsupported small conformal samples and nonfinite numerical outputs raise explicit errors.

## 6. Empirical Benchmarks & Performance Metrics

Reference environment: Python 3.12, CPU, seed 42, decay 0.96; 24-month simulated history with 250 bonds, 60 issuers, 8,602 observed trades, and 3,152 unobserved truth rows. Train before March 2025; calibrate March–June; test July–December; stress begins October 3.

Observed test (2,055): spread MAE 11.57bp, price MAE 0.427% par; weighted 90% coverage 89.1%, versus raw 78.4% and standard CQR 84.4%. Unobserved test (1,862): MAE 23.94bp / 0.774% par; weighted coverage 88.7%, versus raw 73.9% and standard 76.9%.

Neon reference latency: p50/p95/p99 0.650/0.819/1.599ms; batch 2,799 bonds/s. Final checks confirm complete execution below 180 seconds. The suite contains 150 automated tests. Measurements depend on hardware and contention.

## 7. Trade-Off Analysis & Scalability Limits

Tree quantiles offer fast missing-data inference without deep sequence training. Synthetic benchmarks do not establish production accuracy. Weighted calibration adapts empirically without exchangeable guarantees under arbitrary drift; unobserved stress 90% coverage is only 80.1%.

At 10× data/QPS, Python DCF loops, peer aggregation, repeated calibration sorting, and single-thread training become bottlenecks. Proposed remedies are vectorized DCF, incremental peer/order-statistic caches, parallel training, and per-worker model replicas.

## 8. AI Assistance Audit Log (Mandatory)

T3 Code coordinated Codex gpt-6.1-sol for planning/tests/finalization and Antigravity Gemini 4 Hydrogen/Neon for implementation and verification. AI-generated clean-price clipping broke dirty = clean + accrued: a 30Y zero at 60% yield returned dirty 0.00007456 but clean 0.01. Regression tests exposed the identity violation; removing clipping and validating yield arithmetic fixed it. Further audits corrected skipped-trade alignment, unsupported conformal rank capping, nonfinite parameters, and wheel namespace discovery. Findings and verified fixes are recorded in GitHub issues and repository audit documents.
