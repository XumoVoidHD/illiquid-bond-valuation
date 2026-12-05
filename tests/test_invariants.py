"""Financial DCF invariants, edge maturities, unseen cold-start e2e, and ordering guarantees."""

from __future__ import annotations

from datetime import date, timedelta
import math

import numpy as np
import pytest

from src.data.schema import BondMasterRecord
from src.features.peers import FEATURE_COLUMNS, FeatureEngine
from src.models.calibration import CONFIDENCE_LEVELS, LEVEL_TO_QUANTILE_PAIR, StandardCQR, WeightedCQR
from src.models.quantile_model import QUANTILES, SPREAD_FLOOR_BPS, QuantileSpreadModel
from src.pricing.pricing import (
    accrued_interest,
    clean_price_from_yield,
    convexity,
    dirty_price,
    dv01,
    macaulay_duration,
    modified_duration,
    price_spread_distribution,
    yield_from_clean_price,
)
from tests.phase2_helpers import EVAL, bond, engine, trade


def test_sub_001_dcf_identities_and_distribution_mapping() -> None:
    """Issue #1 regression: exact DCF and sensitivity paths must not clip clean_price at 0.01."""
    settle = date(2025, 1, 1)
    issue = date(2025, 1, 1)
    maturity = date(2055, 1, 1)
    dp_zero = dirty_price(settle, issue, maturity, 0.0, 0, "ACT/365", 60.0)
    cp_zero = clean_price_from_yield(settle, issue, maturity, 0.0, 0, "ACT/365", 60.0)
    ai_zero = accrued_interest(settle, issue, maturity, 0.0, 0, "ACT/365")

    assert dp_zero == pytest.approx(0.00007455656494863713, abs=1e-12)
    assert ai_zero == 0.0
    assert cp_zero == dp_zero
    assert cp_zero < 0.01

    # Roundtrip YTM solve below former 0.01 floor
    assert yield_from_clean_price(settle, issue, maturity, 0.0, 0, "ACT/365", dp_zero) == pytest.approx(
        60.0, abs=1e-4
    )
    cp_mid = clean_price_from_yield(settle, issue, maturity, 0.0, 0, "ACT/365", 40.0)
    assert cp_mid < 0.01
    assert yield_from_clean_price(settle, issue, maturity, 0.0, 0, "ACT/365", cp_mid) == pytest.approx(
        40.0, abs=1e-4
    )

    # Coupon bond below 0.01 preserves dirty = clean + accrued and sensitivities
    cpn_args = (date(2025, 3, 18), date(2020, 1, 1), date(2055, 1, 1), 0.002, 2, "ACT/365")
    dp_c = dirty_price(*cpn_args, 60.0)
    cp_c = clean_price_from_yield(*cpn_args, 60.0)
    ai_c = accrued_interest(*cpn_args)
    assert dp_c < 0.01
    assert ai_c > 0.0
    assert dp_c - cp_c == pytest.approx(ai_c, abs=1e-12)
    assert all(
        math.isfinite(fn(*cpn_args, 60.0)) and fn(*cpn_args, 60.0) > 0.0
        for fn in (macaulay_duration, modified_duration, convexity, dv01)
    )

    # Spread distribution mapping below 0.01 preserves ordering and dirty = clean + accrued
    z_bond = BondMasterRecord(
        isin="INE_ZERO_30Y",
        issuer="Zero Issuer",
        sector="PSU",
        rating="BBB",
        coupon_pct=0.0,
        coupon_freq=0,
        day_count="ACT/365",
        issue_date=issue,
        maturity_date=maturity,
    )
    res = price_spread_distribution(
        z_bond,
        settle,
        benchmark_yield_pct=55.0,
        spread_quantiles_bps={0.05: 400.0, 0.50: 500.0, 0.95: 600.0},
    )
    assert res.median_dirty_price == pytest.approx(0.00007455656494863713, abs=1e-12)
    assert res.median_clean_price == res.median_dirty_price
    assert (
        res.clean_price_at_spread_quantile[0.05]
        > res.clean_price_at_spread_quantile[0.50]
        > res.clean_price_at_spread_quantile[0.95]
    )
    assert res.clean_price_at_spread_quantile[0.05] < 0.01


@pytest.mark.parametrize(
    "freq,coupon,bad_yield",
    [
        (0, 0.0, -100.0),
        (0, 0.0, -150.0),
        (1, 6.0, -100.0),
        (2, 6.0, -200.0),
        (2, 6.0, -250.0),
        (2, 6.0, float("nan")),
        (2, 6.0, float("inf")),
        (2, 6.0, float("-inf")),
    ],
)
def test_supported_yield_domain_validation(freq: int, coupon: float, bad_yield: float) -> None:
    """Reject non-finite yields and yields outside the positive compounding domain."""
    args = (EVAL, date(2020, 6, 15), date(2030, 6, 15), coupon, freq, "ACT/365")
    for fn in (
        dirty_price,
        clean_price_from_yield,
        macaulay_duration,
        modified_duration,
        convexity,
        dv01,
    ):
        with pytest.raises(ValueError):
            fn(*args, bad_yield)

    b = bond(coupon_freq=freq, coupon_pct=coupon, maturity_date=date(2030, 6, 15), day_count="ACT/365")
    with pytest.raises(ValueError):
        price_spread_distribution(b, EVAL, bad_yield, {0.50: 0.0})


def test_invalid_clean_price_rejected_in_ytm_solver() -> None:
    """Reject non-finite and non-positive clean prices in yield_from_clean_price."""
    args = (EVAL, date(2020, 6, 15), date(2030, 6, 15), 6.0, 2, "ACT/ACT")
    for bad_px in (0.0, -10.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            yield_from_clean_price(*args, bad_px)


def test_pull_to_par_clean_vs_dirty_final_coupon() -> None:
    """Clean price converges to 100 while dirty price converges to 100 + final coupon."""
    issue = date(2020, 6, 15)
    maturity = date(2025, 6, 15)
    coupon_pct = 8.0
    freq = 2
    final_coupon = coupon_pct / freq  # 4.0

    for ytm in (5.0, 8.0, 12.0):
        clean_series: list[float] = []
        dirty_series: list[float] = []
        for days_left in (120, 60, 15, 3, 1):
            settle = maturity - timedelta(days=days_left)
            cp = clean_price_from_yield(settle, issue, maturity, coupon_pct, freq, "ACT/ACT", ytm)
            dp = dirty_price(settle, issue, maturity, coupon_pct, freq, "ACT/ACT", ytm)
            ai = accrued_interest(settle, issue, maturity, coupon_pct, freq, "ACT/ACT")
            assert dp - cp == pytest.approx(ai, abs=1e-12)
            clean_series.append(cp)
            dirty_series.append(dp)
        # 1 day before maturity: clean ~ 100, dirty ~ 100 + final_coupon
        assert abs(clean_series[-1] - 100.0) < 0.05
        assert abs(dirty_series[-1] - (100.0 + final_coupon)) < 0.05
        assert abs(clean_series[-1] - 100.0) < abs(clean_series[0] - 100.0)


@pytest.mark.parametrize("days_to_mat", [1, 10957])
@pytest.mark.parametrize("freq,coupon", [(0, 0.0), (1, 7.25), (2, 7.25)])
@pytest.mark.parametrize("dc", ["ACT/ACT", "ACT/365", "30/360"])
def test_edge_maturities_schedules_day_counts_and_shock(
    days_to_mat: int,
    freq: int,
    coupon: float,
    dc: str,
) -> None:
    """Inverse yield-price ordering and +300 bps shock hold across edge maturities/schedules."""
    b = bond(
        isin=f"EDGE_{days_to_mat}_{freq}_{dc}",
        issuer="Edge Issuer",
        coupon_pct=coupon,
        coupon_freq=freq,
        day_count=dc,
        issue_date=date(2024, 1, 1),
        maturity_date=EVAL + timedelta(days=days_to_mat),
    )
    spreads = {0.05: 80.0, 0.50: 150.0, 0.95: 240.0}
    base = price_spread_distribution(b, EVAL, 7.0, spreads)
    shock = price_spread_distribution(b, EVAL, 10.0, spreads)  # +300 bps parallel shock

    assert base.median_dirty_price > shock.median_dirty_price
    assert base.median_clean_price > shock.median_clean_price
    assert base.modified_duration > 0.0
    assert base.dv01 > 0.0
    assert base.convexity > 0.0
    assert (
        base.clean_price_at_spread_quantile[0.05]
        > base.clean_price_at_spread_quantile[0.50]
        > base.clean_price_at_spread_quantile[0.95]
    )


def test_unseen_isin_and_issuer_end_to_end_invariants_and_parity() -> None:
    """Unseen ISIN/issuer flows end-to-end with nested quantiles, >1bp floor, and single/batch parity."""
    rng = np.random.default_rng(7)
    peers = [
        bond(f"P{i}", issuer=f"PeerIss{i}", rating="AA", sector="NBFC", coupon_pct=7.5)
        for i in range(6)
    ]
    trades = [trade(p, age=d, spread=120.0 + 3.0 * i) for i, p in enumerate(peers) for d in (2, 8, 15)]
    eng = engine(peers, trades)
    X_tr, y_tr, _, _ = eng.compute_observed_targets(trades)

    # Expand synthetic training/calibration matrices to sufficient sample size
    X_big = np.tile(X_tr.to_numpy(dtype=np.float64), (4, 1))
    import pandas as pd

    X_df = pd.DataFrame(X_big, columns=FEATURE_COLUMNS)
    y_big = np.tile(y_tr, 4) + rng.normal(0.0, 4.0, len(X_big))
    model = QuantileSpreadModel(n_estimators=15, min_child_samples=5, random_state=42).fit(X_df, y_big)
    q_cal_raw = model.predict_quantiles(X_df)

    std_cqr = StandardCQR(use_guardrail=False).fit(y_big, q_cal_raw)
    wcqr = WeightedCQR(use_guardrail=True).fit(
        y_big,
        q_cal_raw,
        dates_cal=np.arange(len(y_big)),
        ou_staleness_cal=X_df["ou_staleness"].to_numpy(dtype=np.float64),
        peer_sparsity_cal=X_df["peer_sparsity_score"].to_numpy(dtype=np.float64),
    )

    unseen = [
        bond("UNSEEN_1D", issuer="BrandNewIssuerA", rating="AA", sector="NBFC", maturity_date=EVAL + timedelta(days=1)),
        bond("UNSEEN_30Y_ZC", issuer="BrandNewIssuerB", rating="BBB", sector="Telecom", coupon_pct=0.0, coupon_freq=0, day_count="ACT/365", maturity_date=EVAL + timedelta(days=10957)),
        bond("UNSEEN_ANN", issuer="BrandNewIssuerC", rating="AAA", sector="PSU", coupon_pct=7.0, coupon_freq=1, day_count="30/360", maturity_date=EVAL + timedelta(days=3650)),
    ]
    reqs = [(EVAL, b) for b in unseen]
    X_batch = eng.build_features_batch(reqs)
    q_raw_batch = model.predict_quantiles(X_batch)
    ou_batch = X_batch["ou_staleness"].to_numpy(dtype=np.float64)
    sp_batch = X_batch["peer_sparsity_score"].to_numpy(dtype=np.float64)
    q_std_batch = std_cqr.calibrate(q_raw_batch)
    q_w_batch = wcqr.calibrate(q_raw_batch, ou_batch, sp_batch)

    for i, b in enumerate(unseen):
        feats = eng.build_features_single(b, EVAL)
        assert feats["is_cold_start"] == 1.0
        assert math.isnan(feats["issuer_peer_spread_bps"])

        q_raw_s = model.predict_single(feats)
        q_std_s = std_cqr.calibrate_single(q_raw_s)
        q_w_s = wcqr.calibrate_single(q_raw_s, feats["ou_staleness"], feats["peer_sparsity_score"])

        np.testing.assert_allclose(list(q_raw_s.values()), q_raw_batch[i], atol=1e-10, rtol=0)
        np.testing.assert_allclose(list(q_std_s.values()), q_std_batch[i], atol=1e-10, rtol=0)
        np.testing.assert_allclose(list(q_w_s.values()), q_w_batch[i], atol=1e-10, rtol=0)

        for q_dict in (q_raw_s, q_std_s, q_w_s):
            vals = list(q_dict.values())
            assert all(v >= SPREAD_FLOOR_BPS and v > 1.0 for v in vals)
            assert np.all(np.diff(vals) >= -1e-12)
            med = q_dict[0.50]
            prev_w = -1.0
            for lvl in CONFIDENCE_LEVELS:
                lo_q, hi_q = LEVEL_TO_QUANTILE_PAIR[lvl]
                assert q_dict[lo_q] <= med <= q_dict[hi_q]
                width = q_dict[hi_q] - q_dict[lo_q]
                assert width >= prev_w - 1e-12
                prev_w = width

        priced = price_spread_distribution(b, EVAL, feats["benchmark_yield_pct"], q_w_s)
        cp_vals = [priced.clean_price_quantiles[q] for q in QUANTILES]
        assert np.all(np.diff(cp_vals) >= -1e-12)
        assert all(math.isfinite(v) for v in cp_vals)


@pytest.mark.parametrize(
    "settle,issue,maturity,coupon,freq,dc,extreme_yield",
    [
        # Near lower compounding boundary: base > 0 yet base**tau underflows to 0.0
        (date(2025, 1, 1), date(2025, 1, 1), date(2055, 1, 1), 0.0, 0, "ACT/365", -99.99999999999999),
        (date(2025, 1, 1), date(2025, 1, 1), date(2055, 1, 1), 8.0, 2, "ACT/365", -199.999999999999),
        # Extreme high yield on short coupon bond: dp is finite, base**2 overflows in convexity
        (date(2025, 1, 1), date(2025, 1, 1), date(2025, 4, 1), 8.0, 2, "ACT/365", 2e202),
    ],
)
def test_extreme_yield_underflow_and_sensitivity_overflow_raise_value_error(
    settle: date,
    issue: date,
    maturity: date,
    coupon: float,
    freq: int,
    dc: str,
    extreme_yield: float,
) -> None:
    """Issue #5 regression: extreme yields raise ValueError, never ZeroDivisionError/OverflowError."""
    args = (settle, issue, maturity, coupon, freq, dc)
    # Sensitivities and distribution mapping must always fail cleanly with ValueError
    for fn in (macaulay_duration, modified_duration, convexity, dv01):
        with pytest.raises(ValueError):
            fn(*args, extreme_yield)

    b = bond(
        isin="EXTREME_YIELD",
        coupon_pct=coupon,
        coupon_freq=freq,
        day_count=dc,
        issue_date=issue,
        maturity_date=maturity,
    )
    with pytest.raises(ValueError):
        price_spread_distribution(b, settle, extreme_yield, {0.50: 0.0})

    # Underflow yields must also fail cleanly in price-only paths
    if extreme_yield < 0.0:
        for fn in (dirty_price, clean_price_from_yield):
            with pytest.raises(ValueError):
                fn(*args, extreme_yield)


def test_price_identity_convexity_asymmetry_and_face_value_scaling() -> None:
    """Verify dirty = clean + accrued, quantile inversion, convexity asymmetry, and DV01 scaling."""
    cases = [
        bond("NEAR_1D", coupon_pct=8.5, coupon_freq=2, day_count="ACT/ACT", maturity_date=EVAL + timedelta(days=1)),
        bond("MED_5Y", coupon_pct=7.5, coupon_freq=1, day_count="30/360", maturity_date=EVAL + timedelta(days=1826)),
        bond("LONG_30Y_ZC", coupon_pct=0.0, coupon_freq=0, day_count="ACT/365", maturity_date=EVAL + timedelta(days=10957)),
        # Distressed high-yield coupon bond where dirty_price < accrued_interest -> clean_price < 0
        bond("DISTRESSED", coupon_pct=12.0, coupon_freq=2, day_count="ACT/365", maturity_date=EVAL + timedelta(days=3650)),
    ]
    spreads_9 = {q: 60.0 + 25.0 * idx for idx, q in enumerate(QUANTILES)}

    for b in cases:
        bench = 500.0 if b.isin == "DISTRESSED" else 7.0
        res_100 = price_spread_distribution(b, EVAL, bench, spreads_9)
        res_10k = price_spread_distribution(
            BondMasterRecord(**{**b.__dict__, "face_value": 10000.0}),
            EVAL,
            bench,
            spreads_9,
        )

        # Exact dirty = clean + accrued and strict inverse quantile mapping across all 9 quantiles
        for q in QUANTILES:
            inv_q = round(1.0 - q, 6)
            assert (
                res_100.dirty_price_at_spread_quantile[q] - res_100.clean_price_at_spread_quantile[q]
                == pytest.approx(res_100.accrued_interest, abs=1e-12)
            )
            assert res_100.clean_price_quantiles[inv_q] == pytest.approx(
                res_100.clean_price_at_spread_quantile[q], abs=1e-12
            )
            assert res_100.dirty_price_quantiles[inv_q] == pytest.approx(
                res_100.dirty_price_at_spread_quantile[q], abs=1e-12
            )

        # Strict ascending price quantiles for strictly ascending spread quantiles
        cp_asc = [res_100.clean_price_quantiles[q] for q in QUANTILES]
        dp_asc = [res_100.dirty_price_quantiles[q] for q in QUANTILES]
        assert np.all(np.diff(cp_asc) > 0.0)
        assert np.all(np.diff(dp_asc) > 0.0)

        # Positive convexity: symmetric spread shocks yield larger upside than downside price move
        sym = price_spread_distribution(b, EVAL, bench, {0.10: 100.0, 0.50: 200.0, 0.90: 300.0})
        upside = sym.clean_price_at_spread_quantile[0.10] - sym.clean_price_at_spread_quantile[0.50]
        downside = sym.clean_price_at_spread_quantile[0.50] - sym.clean_price_at_spread_quantile[0.90]
        assert upside > downside > 0.0

        # % of par prices & durations invariant to face_value; DV01 scales linearly
        assert res_10k.median_clean_price == pytest.approx(res_100.median_clean_price, rel=1e-12)
        assert res_10k.accrued_interest == pytest.approx(res_100.accrued_interest, rel=1e-12)
        assert res_10k.modified_duration == pytest.approx(res_100.modified_duration, rel=1e-12)
        assert res_10k.dv01 == pytest.approx(100.0 * res_100.dv01, rel=1e-12)

    # Tied spreads (e.g. spread floor binding) produce flat, non-crossing price quantiles
    tied = price_spread_distribution(cases[1], EVAL, 7.0, {q: SPREAD_FLOOR_BPS for q in QUANTILES})
    assert np.allclose(list(tied.clean_price_quantiles.values()), tied.median_clean_price, atol=1e-12)


def test_unseen_cold_start_zero_peer_fallback_whole_pipeline_and_extreme_curve() -> None:
    """Cold-start unseen bond with zero peer history (fallback level 6) flows cleanly end-to-end."""
    import pandas as pd

    rng = np.random.default_rng(19)
    # Train model & calibrators on normal history, then infer against an engine with ZERO prior trades
    peers = [bond(f"TR{i}", issuer=f"TrainIss{i}", rating="AA", sector="Banking") for i in range(6)]
    trades = [trade(p, age=d, spread=110.0 + 4.0 * i) for i, p in enumerate(peers) for d in (2, 7, 14)]
    train_eng = engine(peers, trades)
    X_tr, y_tr, _, _ = train_eng.compute_observed_targets(trades)
    X_df = pd.DataFrame(np.tile(X_tr.to_numpy(dtype=np.float64), (3, 1)), columns=FEATURE_COLUMNS)
    y_vec = np.tile(y_tr, 3) + rng.normal(0.0, 5.0, len(X_df))

    model = QuantileSpreadModel(n_estimators=15, min_child_samples=5, random_state=42).fit(X_df, y_vec)
    q_cal = model.predict_quantiles(X_df)
    std_cqr = StandardCQR(use_guardrail=True).fit(
        y_vec, q_cal, X_df["ou_staleness"].to_numpy(), X_df["peer_sparsity_score"].to_numpy()
    )
    wcqr = WeightedCQR(use_guardrail=True).fit(
        y_vec, q_cal, np.arange(len(y_vec)), X_df["ou_staleness"].to_numpy(), X_df["peer_sparsity_score"].to_numpy()
    )

    empty_eng = engine([], [])  # Zero observed trades -> level-6 fallback, NaN peer & anchor features
    unseen_bonds = [
        bond("COLD_ZERO_1D", issuer="GhostA", rating="BBB", sector="NBFC", seniority="Subordinated",
             coupon_pct=9.25, coupon_freq=2, day_count="ACT/365", maturity_date=EVAL + timedelta(days=1)),
        bond("COLD_ZERO_30Y", issuer="GhostB", rating="A", sector="Infrastructure",
             coupon_pct=0.0, coupon_freq=0, day_count="ACT/ACT", maturity_date=EVAL + timedelta(days=10957)),
    ]
    X_cold = empty_eng.build_features_batch([(EVAL, b) for b in unseen_bonds])
    q_raw_b = model.predict_quantiles(X_cold)
    ou_b = X_cold["ou_staleness"].to_numpy(dtype=np.float64)
    sp_b = X_cold["peer_sparsity_score"].to_numpy(dtype=np.float64)
    q_std_b = std_cqr.calibrate(q_raw_b, ou_b, sp_b)
    q_w_b = wcqr.calibrate(q_raw_b, ou_b, sp_b)

    for i, b in enumerate(unseen_bonds):
        feats = empty_eng.build_features_single(b, EVAL)
        assert feats["is_cold_start"] == 1.0
        assert feats["peer_fallback_level"] == 6.0
        assert feats["peer_sparsity_score"] == 1.0
        assert math.isnan(feats["peer_spread_bps"]) and math.isnan(feats["anchor_spread_bps"])

        q_raw_s = model.predict_single(feats)
        q_std_s = std_cqr.calibrate_single(q_raw_s, feats["ou_staleness"], feats["peer_sparsity_score"])
        q_w_s = wcqr.calibrate_single(q_raw_s, feats["ou_staleness"], feats["peer_sparsity_score"])
        np.testing.assert_allclose(list(q_raw_s.values()), q_raw_b[i], atol=1e-10, rtol=0)
        np.testing.assert_allclose(list(q_std_s.values()), q_std_b[i], atol=1e-10, rtol=0)
        np.testing.assert_allclose(list(q_w_s.values()), q_w_b[i], atol=1e-10, rtol=0)

        for bench_y in (feats["benchmark_yield_pct"], 25.0):
            priced = price_spread_distribution(b, EVAL, bench_y, q_w_s)
            cp = [priced.clean_price_quantiles[q] for q in QUANTILES]
            assert all(math.isfinite(v) for v in cp)
            assert np.all(np.diff(cp) >= -1e-12)
            assert priced.modified_duration > 0.0 and priced.dv01 > 0.0 and priced.convexity > 0.0
