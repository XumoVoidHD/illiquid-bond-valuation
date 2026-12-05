# 01 — Assignment & Grading Rubric

Source: [VIT X Yubi Assignment (1).pdf](file:///home/ubuntu/.t3/scratch/2026-12-05-task-data-acquisition-simulation-ingestion-1a0e87da/resources/VIT%20X%20Yubi%20Assignment%20(1).pdf) (Yubi Wealth Engineering Campus Challenge).

## Selected Problem
- **Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration**
- **Objective:** Develop an inference engine to price **non-actively traded fixed-income instruments** (Indian Corporate Bonds / Non-Convertible Debentures), outputting point estimates accompanied by rigorous, mathematically sound confidence metrics.

## Submission Cutoff
- **Hard Cutoff:** **Sunday, 5:00 PM IST**
- **Freeze Rule:** Exact Git Commit SHA freeze at submission; zero post-deadline pushes to the submitted branch.

## Grading Rubric Weights

| Criterion | Weight | Focus |
|---|---:|---|
| 1. Correctness & System Invariants | **35%** | Financial math parity, no-arbitrage / monotonicity invariants, leakage-free evaluation, empirical coverage guarantees |
| 2. Software Engineering Rigor & Maintainability | **25%** | Clean modular `src/` architecture, typed/validated interfaces, reproducible builds, readable code |
| 3. Performance Optimization & Quantitative Depth | **20%** | Sub-millisecond inference, batch throughput, depth of fixed-income + conformal calibration modeling |
| 4. Technical Defense & Architectural Mastery | **20%** | Clear trade-offs in `SUBMISSION.md`, ability to defend every design decision live |

## Mandatory Repository Schema

```text
.
├── README.md            # Setup, architecture overview, and one-command run instructions
├── SUBMISSION.md        # Strict 800-word max, exact 8 sections incl. Section 8: AI Assistance Audit Log
├── Dockerfile           # Reproducible containerized execution
├── requirements.txt     # Strictly pinned dependencies (==)
├── Makefile             # `make run` / `make test` entrypoints
├── src/                 # Core application code
└── tests/               # Automated unit, invariant, calibration, and adversarial tests
```

## Submission Channel & `SUBMISSION.md` Template (800 Words Max)

Submit public (or representative-accessible) GitHub URL to the campus coordinator on or before **Sunday, 5:00 PM IST**, providing:
1. Candidate Full Name & College Roll Number
2. Selected Problem Statement Identifier & Title (`Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration`)
3. Public GitHub Repository URL
4. Frozen Target Git Commit SHA (7–40 chars, generated at or prior to Sunday, 5:00 PM IST)

### Required `SUBMISSION.md` Header & 8 Sections
- **Header:** `Submission Header`, `Candidate Name`, `Institution & Roll Identifier`, `GitHub Repository Link`, `Target Commit Hash`
1. `Problem Definition`
2. `Solution Approach with usecase`
3. `User Interface Design wherever applicable`
4. `System Architecture & Technical Approach`
5. `Invariants, Concurrency & Edge Conditions`
6. `Empirical Benchmarks & Performance Metrics`
7. `Trade-Off Analysis & Scalability Limits`
8. `AI Assistance Audit Log (Mandatory)` — must specify all LLM engines/AI tools used and document at least one instance where AI generated flawed logic, incorrect assumptions, or subtle bugs, plus the diagnosis and fix.

## Five Non-Negotiable Mandates
1. **One-Command Execution (< 3 min):** `make run` / `docker run` must execute end-to-end (data generation/loading, feature build, training, conformal calibration, evaluation, and report output) in **under 3 minutes**.
2. **Strict Dependency Pinning (`==`):** Every package in `requirements.txt` must use exact `==` version pins.
3. **Automated Invariant Verification:** `tests/` must explicitly assert mathematical, financial, and calibration invariants (not just smoke tests).
4. **Dynamic & Adversarial Generalization:** Zero hardcoded ISINs, zero lookup tables, and zero live web scraping at runtime. Must generalize to unseen cold-start bonds, edge-case maturities/coupons, and stress shocks.
5. **Codebase Freeze Post-5:00 PM IST:** Final submission is anchored to an immutable Git Commit SHA.
