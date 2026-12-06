# Submission readiness — 6 December 2026

Candidate: **Vedansh Sahay**, **VIT Chennai**, registration **23BRS1088**.
Selected problem: **2 — Illiquid Asset Valuation & Uncertainty Calibration**.
Repository: https://github.com/XumoVoidHD/illiquid-bond-valuation (public).

## Final verification

The final application code matches the independently reviewed implementation. Submission preparation corrected package discovery, pinned the build backend and container base, and verified the new automatic environment setup. Changes were committed and pushed individually.

- Host `make test`: **150 passed in 170.04 seconds** on Python 3.12.16, Linux ARM64.
- Host `make run` from absent data: **31.886 seconds**, including loading/generation, features, training, calibration, evaluation, and strict JSON output.
- Fresh local directory without a virtual environment: automatic setup plus `make run` completed in **48.924 seconds**.
- Docker built successfully with pinned Python image digest; all 16 Python requirement pins installed successfully.
- Offline Docker `make run` with absent data and a bind-mounted report: **28.731 seconds**. Observed and unobserved population metrics matched the committed report exactly; strict JSON parsing passed.
- Final pinned image: offline dataset validation passed.
- Source distribution and wheel built using `setuptools==80.9.0`; isolated wheel installation preserved `src.*`. Both installed console entrypoints and module entrypoints ran successfully from outside the repository.
- Incorrect Python version fails before creating/replacing the virtual environment.
- Installed dependency versions match all 16 exact requirements pins.
- `SUBMISSION.md`: candidate details complete, eight exact headings, 682 words before replacing the release reference with the literal SHA in the release attachment.
- GitHub issue #7 (installed wheel namespace) reproduced, fixed, verified, and closed. Issues #1–#6 remain resolved; no open findings.
- `git diff --check` passed. Runtime measurements include contemporaneous host contention and do not assert a universal latency bound.

## Exact SHA handoff

The `submission-v1` GitHub release and tag identify the final immutable source commit. The release notes and `SUBMISSION_HANDOFF.txt` contain its literal full SHA. The attached `SUBMISSION.md` also contains that SHA in its required header.

The tracked submission document resolves the tag instead of embedding its own hash: inserting a commit's hash into a file changes that commit's hash. The release attachment is generated from the committed document after the source commit exists, replacing only the target-hash line. This avoids inventing a self-referential hash or confusing an earlier source commit with the submitted snapshot.

The candidate will send the repository URL, selected problem, personal identifiers, and literal SHA to the coordinator. No coordinator message was sent by the agent. Submission timing is managed by the candidate.

## Documented limits

Default results are synthetic, and weighted calibration is empirical under drift. Unobserved stress 90% coverage remains about 80.1%. Shared-instance single-row prediction requires external synchronization or separate model instances. These limitations are disclosed in the technical report; no held-out-label tuning was performed.
