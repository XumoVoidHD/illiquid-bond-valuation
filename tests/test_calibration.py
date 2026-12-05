"""Conformal calibration boundary, negative score, metadata validation, and conditional guardrail tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.calibration import (
    CONFIDENCE_LEVELS,
    LEVEL_TO_QUANTILE_PAIR,
    StandardCQR,
    WeightedCQR,
    compute_guardrail_half_widths,
    enforce_interval_nesting,
    weighted_conformal_quantile,
)
from src.models.quantile_model import QUANTILES, SPREAD_FLOOR_BPS


def _base_q(n: int, center: float = 100.0, half_width_scale: float = 1.0) -> np.ndarray:
    offsets = np.array([-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0]) * half_width_scale
    return np.tile(center + offsets, (n, 1))


def test_unweighted_conformal_rank_boundary_rejections() -> None:
    """Issue #3 regression: reject ceil((n+1)*(1-alpha)) > n rather than silently capping at n."""
    # 95% confidence (alpha=0.05) requires n >= 19: ceil(0.95 * 20) = 19 <= 19
    with pytest.raises(ValueError, match="Insufficient calibration samples"):
        weighted_conformal_quantile(np.array([10.0]), weights=None, alpha=0.05)

    for n in (1, 5, 18):
        with pytest.raises(ValueError, match="Insufficient calibration samples"):
            weighted_conformal_quantile(np.arange(n, dtype=float), weights=None, alpha=0.05)
        with pytest.raises(ValueError, match="Insufficient calibration samples"):
            StandardCQR().fit(np.full(n, 100.0), _base_q(n))

    # Exact boundary n=19 succeeds and selects rank 19 (maximum score)
    scores_19 = np.arange(1.0, 20.0)
    assert weighted_conformal_quantile(scores_19, weights=None, alpha=0.05) == 19.0
    c_19 = StandardCQR().fit(np.full(19, 100.0), _base_q(19))
    assert set(c_19.adjustments_.keys()) == set(CONFIDENCE_LEVELS)

    # 90% confidence (alpha=0.10): n=8 fails, n=9 succeeds
    with pytest.raises(ValueError, match="Insufficient calibration samples"):
        weighted_conformal_quantile(np.arange(8, dtype=float), weights=None, alpha=0.10)
    assert weighted_conformal_quantile(np.arange(1.0, 10.0), weights=None, alpha=0.10) == 9.0

    # 50% confidence (alpha=0.50): n=1 has ceil(0.5 * 2) = 1 <= 1
    assert weighted_conformal_quantile(np.array([4.25]), weights=None, alpha=0.50) == 4.25


def test_preserves_tied_and_valid_negative_cqr_scores_and_adjustments() -> None:
    """Negative CQR scores (over-wide raw intervals) shrink intervals while respecting nesting and floor."""
    # Tied scores
    tied = np.full(25, 3.5)
    assert weighted_conformal_quantile(tied, weights=None, alpha=0.05) == 3.5

    # Raw 90% interval is [50, 150] (width 100); true y is always 100 -> score = -50
    n = 30
    q_wide = _base_q(n, center=100.0, half_width_scale=3.0)  # [-60, -45, -30, -15, 0, +15, +30, +45, +60]
    y_cal = np.full(n, 100.0)
    cqr = StandardCQR(use_guardrail=False).fit(y_cal, q_wide)
    for lvl in CONFIDENCE_LEVELS:
        assert cqr.adjustments_[lvl] < 0.0

    # Applying negative adjustments tightens raw intervals while keeping median=100 and floor>1
    cal = cqr.calibrate(q_wide[:1])[0]
    assert cal[4] == pytest.approx(100.0)
    assert np.all(np.diff(cal) >= 0.0)
    assert np.min(cal) >= SPREAD_FLOOR_BPS

    # Floor still protects median and bounds when raw spread is small and adjustment is negative
    low_q = _base_q(1, center=5.0, half_width_scale=3.0)
    cal_low = cqr.calibrate(low_q)[0]
    assert np.min(cal_low) >= SPREAD_FLOOR_BPS
    assert np.all(np.diff(cal_low) >= 0.0)


def test_calibration_input_shape_finiteness_and_metadata_validation() -> None:
    """Reject invalid dimensions, mismatched metadata lengths, and non-finite targets/scores."""
    q20 = _base_q(20)
    y20 = np.full(20, 100.0)

    # weighted_conformal_quantile shape/finiteness/weights checks
    with pytest.raises(ValueError):
        weighted_conformal_quantile(np.ones((4, 2)), None, 0.1)
    with pytest.raises(ValueError):
        weighted_conformal_quantile(np.array([1.0, float("nan")] * 10), None, 0.1)
    with pytest.raises(ValueError):
        weighted_conformal_quantile(np.ones(20), np.array([1.0] * 19 + [-0.1]), 0.1)
    with pytest.raises(ValueError):
        weighted_conformal_quantile(np.ones(20), np.zeros(20), 0.1)
    with pytest.raises(ValueError):
        weighted_conformal_quantile(np.ones(20), np.array([1.0] * 19 + [float("inf")]), 0.1)

    # _BaseCQR target/prediction/metadata validation
    with pytest.raises(ValueError):
        StandardCQR().fit(y20.reshape(20, 1), q20)
    with pytest.raises(ValueError):
        StandardCQR().fit(np.array([]), np.empty((0, 9)))
    with pytest.raises(ValueError):
        StandardCQR().fit(np.array([100.0] * 19 + [float("nan")]), q20)
    q_bad = q20.copy()
    q_bad[0, 4] = float("inf")
    with pytest.raises(ValueError):
        StandardCQR().fit(y20, q_bad)

    # Metadata length/shape mismatch
    with pytest.raises(ValueError):
        StandardCQR(use_guardrail=True).fit(y20, q20, ou_staleness_cal=np.array([0.5]))
    with pytest.raises(ValueError):
        StandardCQR(use_guardrail=True).fit(y20, q20, peer_sparsity_cal=np.zeros((20, 1)))

    fitted = StandardCQR(use_guardrail=True).fit(y20, q20)
    with pytest.raises(ValueError):
        fitted.calibrate(q20[:3], ou_staleness=np.array([0.2]))
    with pytest.raises(ValueError):
        fitted.calibrate(q20[:3], peer_sparsity=np.array([0.2, 0.3]))
    with pytest.raises(ValueError):
        fitted.calibrate_single({**dict(zip(QUANTILES, q20[0])), 0.50: float("nan")})
    with pytest.raises(ValueError):
        enforce_interval_nesting(q_bad)

    # WeightedCQR date shape and update validation
    w_fit = WeightedCQR(use_guardrail=False).fit(y20, q20, np.arange(20))
    with pytest.raises(ValueError):
        WeightedCQR().fit(y20, q20, np.arange(20).reshape(20, 1))
    with pytest.raises(ValueError):
        w_fit.update(y20[:2], q20[:2], np.array([], dtype=int))

    # Intentional NaNs in ou_staleness / peer_sparsity are allowed and map to 1.0
    res = fitted.calibrate(q20[:1], ou_staleness=np.array([float("nan")]), peer_sparsity=np.array([float("nan")]))
    res_one = fitted.calibrate(q20[:1], ou_staleness=np.array([1.0]), peer_sparsity=np.array([1.0]))
    np.testing.assert_allclose(res, res_one, atol=1e-12)


def test_conditional_guardrail_monotonicity_and_counterexample_when_raw_changes() -> None:
    """Issue #4 regression: guardrail is monotone with fixed raw predictions & calibrator, not unconditionally."""
    y = np.full(100, 100.0)
    q_cal = _base_q(100, center=100.0)
    cal = WeightedCQR(use_guardrail=True).fit(
        y,
        q_cal,
        dates_cal=np.arange(100),
        ou_staleness_cal=np.full(100, 0.2),
        peer_sparsity_cal=np.full(100, 0.2),
    )

    # 1. Fixed raw predictions & calibrator state -> strictly increasing width along OU & sparsity
    fixed_raw = _base_q(4, center=150.0)
    ou_grid = np.array([0.0, 0.25, 0.75, 1.0])
    sp_fixed = np.full(4, 0.2)
    out_ou = cal.calibrate(fixed_raw, ou_staleness=ou_grid, peer_sparsity=sp_fixed)
    for lvl in CONFIDENCE_LEVELS:
        lo, hi = {0.50: (3, 5), 0.80: (2, 6), 0.90: (1, 7), 0.95: (0, 8)}[lvl]
        assert np.all(np.diff(out_ou[:, hi] - out_ou[:, lo]) > 0.0)
        assert np.all(np.diff(compute_guardrail_half_widths(ou_grid, sp_fixed, lvl)) > 0.0)

    # 2. Counterexample from Issue #4: fresh broad raw 90% interval (150 bp) vs stale narrow raw interval
    # When raw model predictions change across inputs, end-to-end width is NOT guaranteed monotone.
    c_zero_adj = StandardCQR(use_guardrail=True).fit(
        y_cal=np.full(50, 100.0),
        q_preds_cal=np.tile(np.array([75.0, 80.0, 85.0, 90.0, 100.0, 110.0, 115.0, 120.0, 125.0]), (50, 1)),
        ou_staleness_cal=np.zeros(50),
        peer_sparsity_cal=np.zeros(50),
    )
    # adjustments_[0.90] == -20.0 here so guardrail adds 2 * z_0.90 * (12*sqrt(s) + 8*p)
    fresh_broad = np.array([[5.0, 25.0, 45.0, 65.0, 100.0, 135.0, 155.0, 175.0, 195.0]])  # raw 90% width = 150 bp
    stale_narrow = np.array([[95.0, 96.0, 97.0, 98.0, 100.0, 102.0, 103.0, 104.0, 105.0]])  # raw 90% width = 8 bp

    out_fresh = c_zero_adj.calibrate(fresh_broad, ou_staleness=np.array([0.0]), peer_sparsity=np.array([0.0]))
    out_stale = c_zero_adj.calibrate(stale_narrow, ou_staleness=np.array([1.0]), peer_sparsity=np.array([1.0]))
    width_fresh_90 = float(out_fresh[0, 7] - out_fresh[0, 1])
    width_stale_90 = float(out_stale[0, 7] - out_stale[0, 1])
    assert width_fresh_90 > width_stale_90
