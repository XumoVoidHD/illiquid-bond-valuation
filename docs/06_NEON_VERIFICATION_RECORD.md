# 06 — Independent Neon Verification Record

- **Verifier:** Antigravity (Pro) Gemini 4 Neon
- **Audited Source Baseline:** `824eae572cf623639010dbc11b73fdabbb33bd81` (plus independent reproduction of Issues #1–#4 against `3035b9a`)
- **Repository:** `https://github.com/XumoVoidHD/illiquid-bond-valuation`
- **Date (UTC):** `2026-12-05`

---

## 1. Independent Reproduction & Disposition of GitHub Issues #1–#4

Reproduced against pre-fix commit `3035b9a` in an isolated archive and verified against `824eae5`:

| Issue | Pre-Fix Reproduction (`3035b9a`) | Verified State (`824eae5`) | Recommendation |
|---|---|---|---|
| [#1](https://github.com/XumoVoidHD/illiquid-bond-valuation/issues/1) DCF `0.01` clean-price floor | 30Y ZC (`2025-01-01` → `2055-01-01`, `ACT/365`, 60% YTM) returned `dirty=0.00007455656494863713`, `clean=0.01`, `accrued=0.0` (`dirty != clean + accrued`). | Fixed for standard yield domain (`clean == dirty == 7.45565649e-5`), but two extreme-yield boundary defects remained (filed as **#5**). | Parent verify & close #1 alongside #5. |
| [#2](https://github.com/XumoVoidHD/illiquid-bond-valuation/issues/2) Incomplete trade normalization | Dropping `clean_price` on one calibration trade raised `ValueError: dates_cal length must match y_cal length`. | Fixed via pre-split `normalize_observed_trades` + canonical `(trade_date, isin)` sorting; missing both raises clear `ValueError`. | Parent verify & close #2. |
| [#3](https://github.com/XumoVoidHD/illiquid-bond-valuation/issues/3) Small-sample conformal rank capping | `weighted_conformal_quantile([10.0], weights=None, alpha=0.05)` returned `10.0` despite `ceil(0.95 * 2) = 2 > 1`. | Fixed for `ceil((1-alpha)*(n+1)) > n` rejection and negative CQR scores, but non-finite floor/scales and empty `WeightedCQR.update` shape checks had gaps (filed as **#6**). | Parent verify & close #3 alongside #6. |
| [#4](https://github.com/XumoVoidHD/illiquid-bond-valuation/issues/4) Conditional guardrail & weighted CQR docs | Fresh broad (`150 bp` raw 90% width) vs stale narrow (`8 bp` raw) yielded `110.0000 bp > 33.7941 bp` (proving monotonicity holds only with fixed raw predictions). | Fixed in code docstrings, ADR-4, `README.md`, `SUBMISSION.md`, and counterexample test; `SingleRowFast` shared-instance non-thread-safety documented. | Parent verify & close #4. |

---

## 2. New Defects Filed by Neon (Left Open for Parent Verification & Closure)

1. **[#5 — Handle DCF underflow/overflow and check sensitivity finiteness at extreme yields](https://github.com/XumoVoidHD/illiquid-bond-valuation/issues/5)** (*Medium*):
   - Near the open lower compounding boundary (`-99.99999999999999%` 30Y ZC or `-199.999999999999%` 30Y semi-annual), `base ** p_k` underflowed to `0.0` and raised unhandled `ZeroDivisionError` instead of `ValueError`.
   - On short-maturity semi-annual bonds at extreme high yield (`2e202`, `base=1e200`), `dp` succeeded but `base ** 2` in convexity ran outside `try...except OverflowError` and raised unhandled `OverflowError`; sensitivity outputs were unchecked for finiteness.
   - **Small fix applied:** Hardened `_price_from_schedule` and `_price_and_sensitivities_from_schedule` in `src/pricing/pricing.py` to catch `(OverflowError, ZeroDivisionError)` and verify finiteness of all returned prices and sensitivities, with 3 parametrized regressions in `tests/test_invariants.py`.

2. **[#6 — Validate non-finite calibration hyperparameters and empty `WeightedCQR.update` shapes](https://github.com/XumoVoidHD/illiquid-bond-valuation/issues/6)** (*Medium*):
   - `_BaseCQR.__init__` and `QuantileSpreadModel.__init__` checked `spread_floor_bps <= 1.0`, allowing `NaN`/`+inf` (`calibrate_single` silently emitted all `NaN`s on `spread_floor_bps=nan`). `_BaseCQR.__init__` and `compute_guardrail_half_widths` also accepted negative or non-finite guardrail scales.
   - `WeightedCQR.update` returned early on empty inputs without checking `y_new.ndim == 1`, `q_preds_new.shape == (0, 9)`, or 1D metadata shapes.
   - **Small fix applied:** Hardened `src/models/calibration.py` and `src/models/quantile_model.py`, with regressions in `tests/test_calibration.py`.

---

## 3. High-Value Tests Added (+10 Test Cases: 140 → 150)

- **`tests/test_invariants.py` (+5):**
  - `test_extreme_yield_underflow_and_sensitivity_overflow_raise_value_error` (3 parametrized Issue #5 regressions).
  - `test_price_identity_convexity_asymmetry_and_face_value_scaling` (exact `dirty = clean + accrued`, 9-quantile exact inversion, positive convexity asymmetry across 1D/5Y/30Y/distressed bonds, face-value scaling of DV01 vs `% par` invariance, floor-binding tied spreads).
  - `test_unseen_cold_start_zero_peer_fallback_whole_pipeline_and_extreme_curve` (full `FeatureEngine -> QuantileSpreadModel -> StandardCQR/WeightedCQR -> DCF` with zero trade history / level-6 fallback / `NaN` peers+anchor, 1D & 30Y ZC unseen bonds, normal & 25% shocked curves, single/batch parity).
- **`tests/test_calibration.py` (+2):**
  - `test_calibration_hyperparameter_and_empty_update_shape_validation` (Issue #6 regression).
  - `test_small_sample_all_confidence_boundaries_and_row_order_invariance` (exact minimal `n` across 50/80/90/95%, cross-day & same-day permutation invariance under ties for `StandardCQR` and `WeightedCQR`, negative-adjustment + floor single/batch parity).
- **`tests/test_adversarial.py` (+3, plus shared `small_sim_baseline` fixture):**
  - `test_production_benchmark_same_day_and_future_label_causality` (directly invokes `run_walk_forward_benchmark` with unobserved rows on `eval_date <= target_day` including `== target_day`, perturbing all observed trades `>= target_day` and verifying bit-for-bit identical `unobserved_test`).
  - `test_shuffling_all_tables_and_mutating_pretest_ground_truth_invariance` (simultaneous shuffle of `yield_curve`, `bond_trades`, `ground_truth_unobserved`, plus complete removal of ground truth verifying bit-for-bit identical `observed_test`).
  - `test_incomplete_trade_normalization_nonfinite_and_unknown_isin_rejection` (`NaN`/`inf`/negative price and unknown ISIN rejections).

---

## 4. Runtime, Reproducibility, Benchmark & Container Evidence

- **Host `pytest` (`.venv/bin/python -m pytest -q`, Python 3.12.16):** `150 passed in 153.68s`.
- **Host clean absent-dir CLI (`--seed 42`, isolated):** `16.98s` external wall time (`< 180s`), internal benchmark `14.53s`, single-bond `p50=0.650 ms` (`p95=0.819 ms`, `p99=1.599 ms`), batch `2,799 bonds/s`.
- **Determinism & Strict JSON:** Two clean absent-dir `--seed 42` runs produced byte-for-byte identical CSVs (`yield_curve.csv` `105,160 B`, `bond_master.csv` `27,429 B`, `bond_trades.csv` `408,248 B`, `ground_truth_unobserved.csv` `153,688 B`), matching committed `data/` and matching `observed_test`/`unobserved_test` bit-for-bit across runs, CSV reload, committed `artifacts/benchmark_report.json`, and Docker. Zero `NaN`/`Infinity` floats under strict RFC-8259 parsing.
- **Benchmark Metrics (`seed=42`, no truth-based tuning):**
  - Observed `WeightedCQR` 90% PICP: `89.15%` (`0.891484` ∈ `[0.86, 0.94]`), Normal `90.0%`, Stress `88.3%`, MAE `11.57 bp` (`0.427% par`), Winkler-90 `58.5 bp`.
  - Unobserved `WeightedCQR` 90% PICP: `88.72%` (`0.887218` ∈ `[0.86, 0.94]`), Normal `96.1%`, Cold-start `86.1%`, Stress `80.14%` (documented empirical drift limitation), MAE `23.94 bp` (`0.774% par`), Winkler-90 `137.4 bp`.
- **Docker Fresh Build & Offline Runs (`python:3.12-slim`):**
  - `docker build --no-cache -t illiquid-bond-valuation:neon-verify .`: succeeded in `60.9s` (fresh `pip install --no-cache-dir -r requirements.txt`: `29.0s`, all 16 `==` pins verified against `pyproject.toml`).
  - `docker run --rm --network none illiquid-bond-valuation:neon-verify make run DATA_DIR=/tmp/clean_data OUTPUT=/tmp/clean_out/report.json SEED=42`: `19.03s` external wall time (`< 180s`), `p50=0.656 ms`, batch `2,392 bonds/s`, exact bit-for-bit match to host metrics, strict finite JSON verified.
  - `docker run --rm --network none illiquid-bond-valuation:neon-verify make test`: `150 passed in 162.01s` (`163.86s` external wall time).
- **Offline `src.data` CLI commands (`simulate`, `validate`, `ingest --source nse_bse`, `ingest --source kaggle`):** All exited `0`.
- **Rubric & Submission Check:** All 16 `requirements.txt` pins use exact `==`; zero network imports or hardcoded ISINs in `src/`; `SUBMISSION.md` has exact 8 required headings, `<= 800` words, accurate AI audit, and deferred personal/freeze placeholders preserved.

---

## 5. Untested / Environment-Constrained Gates

- **Host `make` targets (`make setup`, `make run`, `make test` on host):** `make` binary is not installed on the Linux host (and system `python3` is `3.14.4`, whereas `.venv` and container use `3.12`). All `Makefile` `run` and `test` targets were verified inside the `python:3.12-slim` container (`--network none`), and fresh pinned dependency install was verified via `docker build --no-cache`.
- **Final submission identity & freeze commit SHA:** Explicitly deferred by the user; placeholders retained and no freeze tag created.


## 6. Parent Completion Check

- Source reviewed: `9452cf8578da6a5294269eb56e47756e817a1a1d`; verified it matched `origin/main` and the checkout was clean.
- Parent reviewed the DCF arithmetic and calibration validation diff, the normalization path, guarantee documentation, submission headings/744-word count, and this independent verification evidence.
- Focused parent regression command: `.venv/bin/python -m pytest -q tests/test_calibration.py tests/test_invariants.py tests/test_adversarial.py::test_incomplete_trade_normalization_before_splits tests/test_adversarial.py::test_incomplete_trade_normalization_nonfinite_and_unknown_isin_rejection`.
- Result: **43 passed in 22.71 seconds**; `compileall` and `git diff --check` also succeeded.
- All six GitHub issues were resolved with verified fixes and closed with commit/test evidence. No unresolved implementation findings remain.
- All three roadmap phases are implemented. Candidate identity and final submission SHA freeze remain intentionally deferred. Host `make` is an environment prerequisite; the supported Python 3.12 Docker path is fully verified offline as recorded above.
