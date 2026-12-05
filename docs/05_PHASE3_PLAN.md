# Phase 3 implementation plan

Planned by Codex gpt-6.1-sol (high), audited against baseline 3035b9a (102 tests passing). Implementer: Antigravity (Jio) gemini-4-hydrogen. Independent verifier/test author: Antigravity (Pro) gemini-4-neon.

## 1. Correctness hardening

- Remove the artificial 0.01 clean-price floor from exact DCF and sensitivity paths. Preserve dirty = clean + accrued and zero-coupon clean = dirty even below 0.01. Reproduce with 30-year zero coupon settled 2025-01-01, maturity 2055-01-01, ACT/365, yield 60%: dirty approximately 0.00007455656494863713. Validate supported yield domain.
- Normalize optional price/yield once before evaluation splits: derive either missing field with existing pricing, reject neither present, keep dates/bonds/features/targets aligned. Removing a calibration trade clean price currently causes dates_cal length mismatch.
- Unweighted finite-sample conformal rank ceil((n+1)*(1-alpha)) beyond n must be explicitly rejected or supported as an unbounded interval throughout; never silently cap while claiming the standard guarantee. Validate finite targets/scores, shapes, metadata lengths. Preserve valid negative CQR adjustments and intentional feature NaNs.
- Clarify that guardrail expansion is monotone only with raw predictions and calibration state fixed. It cannot guarantee arbitrary model counterfactual width monotonicity. Describe Kish-weighted adaptation as empirical under drift, separately from exchangeable split-conformal assumptions. Document mutable native single-row prediction buffer concurrency limitations; do not claim shared-instance thread safety without synchronization.
- Document price units (% par) and face-scaled DV01.

## 2. Invariants and adversarial acceptance

Add focused behavior tests without duplicating existing coverage. Use test_invariants.py, test_calibration.py, test_adversarial.py where appropriate.

- DCF identities below former floor, inverse yield-price ordering and +300bp shock; pull-to-par distinguishing clean from dirty final coupon.
- One-day and 30-year maturities, zero coupons, annual/semiannual schedules, supported day counts.
- Unseen ISIN and issuer through features -> model -> calibration -> DCF, without own history/peers.
- Quantile ordering, nested intervals, median containment, >1bp spread floor, single/batch parity.
- Calibration insufficient samples, tied/negative scores, invalid dimensions and nonfinite values.
- Perturb same-day/future observed labels: earlier predictions must stay unchanged. All same-day predictions precede the update; row ordering cannot create within-day leakage.
- Mutate unobserved truth: it cannot change training/calibration or predictions.
- Default seed-42 observed and unobserved 90% coverage must each be in [0.86, 0.94]. This is project empirical acceptance, not a universal guarantee; do not tune against held-out labels. Report slices honestly.

## 3. Reproducible packaging

Add Makefile setup/run/test, Dockerfile with explicit supported Python, pinned requirements and LightGBM native libraries; update project metadata, README, roadmap. make test must run pytest, not unittest discovery. make run must load or generate missing data, build features, train, calibrate, evaluate and write JSON with no runtime scraping. Support configurable data/output paths for clean-run checks.

Acceptance: install pinned requirements in a fresh environment; make test passes; complete make run from absent data directory is under 180 seconds measured externally; build Docker and run pipeline under 180 seconds with networking disabled after build; strict JSON with finite populated metrics; two seed-42 runs agree on dataset bytes and numerical metrics excluding timings. Existing report timer excludes data loading/simulation and is insufficient evidence alone.

## 4. Documentation (submission personal details deferred)

README: full setup, architecture, pipeline, offline adapters, report path, units/interval interpretation, tests, container commands and limitations. Update stale Phase 1-only roadmap.

SUBMISSION.md: <=800 words including header, exact eight section titles from docs/01_ASSIGNMENT_AND_RUBRIC.md, personal details clearly marked placeholders. User explicitly deferred candidate specifics and submission freeze. Include real measured metrics after fixes, synthetic provenance, ML-spread/DCF separation, causal dates, CLI interface, assumptions/concurrency, runtime and generalization limitations. AI audit must honestly list actual models/tools and a real confirmed AI flaw/fix. Never invent identity or a self-referential target SHA; leave target as deferred pending freeze.

## 5. Independent Neon gate

After Hydrogen completion, Neon independently reviews assignment/ADRs, adds high-value tests and reproduces each bug, runs full suite, complete/incomplete inputs, clean generation and CLI, container network-disabled run, external wall time, causality, truth exclusion, exact headings/word limit, dependency pins and report evidence. Report tested commit and concrete reproductions. Parent closes GitHub issues only after verified fixes, and commits/pushes checkpoints. Do not create a new phase or unnecessary UI/deployment.
