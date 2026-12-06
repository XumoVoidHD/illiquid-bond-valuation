"""Comprehensive regression tests for verified pricing, feature, model, adapter, CLI, and simulator edge cases."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.adapters.common import (
    normalize_day_count,
    normalize_rating,
    normalize_sector,
)
from src.data.adapters.fbil import _try_parse_tenor_column, ingest_fbil_yield_curve
from src.data.adapters.nse_bse import _infer_date_from_filename, _normalize_price_per_100
from src.data.schema import BondDataset, BondMasterRecord, BondTradeRecord, YieldCurvePoint
from src.data.simulator import SimulationConfig, simulate_bond_market
from src.evaluation.benchmarks import (
    compute_picp,
    compute_pinball_loss,
    compute_point_metrics,
    compute_sharpness,
    compute_winkler_score,
    evaluate_predictions,
)
from src.features.peers import FEATURE_COLUMNS, FeatureEngine, normalize_trade_record
from src.main import main
from src.models.quantile_model import QuantileSpreadModel
from src.pricing.pricing import (
    accrued_interest,
    clean_price_from_yield,
    convexity,
    dirty_price,
    dv01,
    interpolate_curve,
    macaulay_duration,
    modified_duration,
    price_spread_distribution,
    year_fraction,
    yield_from_clean_price,
)
from tests.phase2_helpers import EVAL, bond, engine, trade


# ---------------------------------------------------------------------------
# 1. Fixed-Income Pricing & Curve Math Edge Cases
# ---------------------------------------------------------------------------


def test_short_first_coupon_stub_accrual_dcf_and_sensitivities() -> None:
    """Short first stub accrues 0 on issue_date, pro-rates first coupon, and matches FD sensitivities."""
    issue = date(2025, 5, 1)
    maturity = date(2025, 7, 15)  # 75-day short stub inside notional [2025-01-15, 2025-07-15]
    coupon_pct = 8.0
    freq = 2
    dc = "ACT/ACT"

    # Zero accrued interest on issuance date
    assert accrued_interest(issue, issue, maturity, coupon_pct, freq, dc) == pytest.approx(0.0, abs=1e-12)
    dp_iss = dirty_price(issue, issue, maturity, coupon_pct, freq, dc, 8.0)
    cp_iss = clean_price_from_yield(issue, issue, maturity, coupon_pct, freq, dc, 8.0)
    assert dp_iss == pytest.approx(cp_iss, abs=1e-12)

    # Mid-stub settlement: accrual starts at issue_date and satisfies dirty = clean + accrued
    mid = date(2025, 6, 1)
    expected_ai = (coupon_pct / freq) * ((mid - issue).days / (maturity - date(2025, 1, 15)).days)
    ai_mid = accrued_interest(mid, issue, maturity, coupon_pct, freq, dc)
    assert ai_mid == pytest.approx(expected_ai, abs=1e-10)
    dp_mid = dirty_price(mid, issue, maturity, coupon_pct, freq, dc, 7.5)
    cp_mid = clean_price_from_yield(mid, issue, maturity, coupon_pct, freq, dc, 7.5)
    assert dp_mid - cp_mid == pytest.approx(ai_mid, abs=1e-12)

    # Analytical modified duration, convexity, and DV01 match central finite differences on stub
    y = 7.5
    h = 0.01  # 1 bp step avoids float64 second-difference cancellation on short 44-day stub
    delta = h / 100.0
    p0 = dirty_price(mid, issue, maturity, coupon_pct, freq, dc, y)
    pm = dirty_price(mid, issue, maturity, coupon_pct, freq, dc, y - h)
    pp = dirty_price(mid, issue, maturity, coupon_pct, freq, dc, y + h)
    fd_mod = (pm - pp) / (2.0 * delta * p0)
    fd_conv = (pm + pp - 2.0 * p0) / ((delta ** 2) * p0)
    assert modified_duration(mid, issue, maturity, coupon_pct, freq, dc, y) == pytest.approx(fd_mod, rel=2e-7)
    assert convexity(mid, issue, maturity, coupon_pct, freq, dc, y) == pytest.approx(fd_conv, rel=2e-5)
    assert dv01(mid, issue, maturity, coupon_pct, freq, dc, y) == pytest.approx(
        (pm - pp) / (2.0 * delta) * 1e-4, rel=2e-7
    )

    # 1 day before maturity: clean pulls to 100, dirty pulls to 100 + pro-rated first_c
    near = maturity - timedelta(days=1)
    first_c = (coupon_pct / freq) * ((maturity - issue).days / (maturity - date(2025, 1, 15)).days)
    assert clean_price_from_yield(near, issue, maturity, coupon_pct, freq, dc, 7.5) == pytest.approx(
        100.0, abs=0.05
    )
    assert dirty_price(near, issue, maturity, coupon_pct, freq, dc, 7.5) == pytest.approx(
        100.0 + first_c, abs=0.05
    )


def test_pricing_rejects_pre_issuance_invalid_dates_and_bad_coupons() -> None:
    """Reject settle_date < issue_date, issue_date >= maturity_date, and negative/non-finite coupons."""
    with pytest.raises(ValueError, match="settle_date"):
        dirty_price(date(2024, 12, 31), date(2025, 1, 1), date(2030, 1, 1), 7.0, 2, "ACT/ACT", 7.0)
    with pytest.raises(ValueError, match="issue_date"):
        accrued_interest(date(2025, 1, 1), date(2030, 1, 1), date(2030, 1, 1), 7.0, 2, "ACT/ACT")
    for bad_cpn in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="coupon_pct"):
            accrued_interest(date(2025, 6, 1), date(2024, 1, 1), date(2030, 1, 1), bad_cpn, 2, "ACT/ACT")


def test_30_360_jan30_to_jan31_convention_boundary() -> None:
    """Document and test US/ISDA 30/360 convention boundary where Jan 30 -> Jan 31 has 0 accrual days."""
    d1, d2 = date(2025, 1, 30), date(2025, 1, 31)
    assert year_fraction(d1, d2, "30/360") == 0.0
    # Zero-coupon bond applies 1e-6 floor so duration/DV01 remain finite and positive
    assert macaulay_duration(d1, date(2020, 1, 31), d2, 0.0, 0, "30/360", 7.0) == pytest.approx(1e-6)
    # Coupon bond has w = 0 under 30/360 on Jan 30 -> Jan 31, yielding finite non-negative sensitivities
    assert modified_duration(d1, date(2020, 1, 31), d2, 8.0, 2, "30/360", 7.0) == pytest.approx(0.0)
    assert dv01(d1, date(2020, 1, 31), d2, 8.0, 2, "30/360", 7.0) == pytest.approx(0.0)


def test_interpolate_curve_validation_and_continuous_negative_yields() -> None:
    """Reject NaN/Inf/duplicate/non-positive curve inputs and interpolate negative yields continuously."""
    valid_curve = {1.0: 6.5, 5.0: 7.1, 10.0: 7.5}
    for bad_tenor in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="tenor must be finite"):
            interpolate_curve(valid_curve, bad_tenor)
    with pytest.raises(ValueError, match="Duplicate tenor"):
        interpolate_curve([(1.0, 6.0), (1.0, 7.0), (5.0, 7.2)], 3.0)
    with pytest.raises(ValueError, match="pillar tenor"):
        interpolate_curve([(0.0, 6.0), (5.0, 7.0)], 2.0)
    with pytest.raises(ValueError, match="pillar tenor"):
        interpolate_curve([(-1.0, 6.0), (5.0, 7.0)], 2.0)
    with pytest.raises(ValueError, match="pillar yield"):
        interpolate_curve({1.0: float("nan"), 5.0: 7.0}, 2.0)

    # Negative yield curve interpolates continuously without jumping to 0.0
    neg_curve = {1.0: -2.0, 3.0: -1.0}
    y_near = interpolate_curve(neg_curve, 1.0001)
    y_mid = interpolate_curve(neg_curve, 2.0)
    assert y_near == pytest.approx(-2.0, abs=1e-3)
    assert -2.0 < y_mid < -1.0


def test_yield_from_clean_price_rejects_out_of_bracket_and_bad_tol_while_preserving_boundaries() -> None:
    """Reject prices outside [-5%, 60%] instead of silently clamping, while keeping exact boundary roots."""
    args = (date(2025, 1, 1), date(2020, 1, 1), date(2026, 1, 1), 8.0, 2, "ACT/ACT")
    with pytest.raises(ValueError, match="below solvable bracket"):
        yield_from_clean_price(*args, 500.0)
    with pytest.raises(ValueError, match="above solvable bracket"):
        yield_from_clean_price(date(2025, 1, 1), date(2020, 1, 1), date(2025, 1, 2), 8.0, 2, "ACT/ACT", 95.0)
    for bad_tol in (0.0, -1e-6, float("nan")):
        with pytest.raises(ValueError, match="tol"):
            yield_from_clean_price(*args, 100.0, tol=bad_tol)

    # Exact boundary roots at -5.0% and 60.0% still solve accurately
    px_low = clean_price_from_yield(*args, -5.0)
    px_high = clean_price_from_yield(*args, 60.0)
    assert yield_from_clean_price(*args, px_low) == pytest.approx(-5.0, abs=1e-6)
    assert yield_from_clean_price(*args, px_high) == pytest.approx(60.0, abs=1e-6)


def test_price_spread_distribution_complement_collision_and_even_grid_median() -> None:
    """Reject colliding complement keys and compute midpoint median on even grids without 0.50."""
    b = bond()
    with pytest.raises(ValueError, match="collide"):
        price_spread_distribution(b, EVAL, 6.0, {0.5000001: 100.0, 0.5000002: 105.0})

    even_res = price_spread_distribution(b, EVAL, 6.0, {0.05: 80.0, 0.95: 160.0})
    assert even_res.median_spread_bps == pytest.approx(120.0)
    assert even_res.median_yield_pct == pytest.approx(7.2)
    assert even_res.clean_price_quantiles[0.05] < even_res.median_clean_price < even_res.clean_price_quantiles[0.95]


# ---------------------------------------------------------------------------
# 2. Feature & Peer-Comparable Engine Edge Cases
# ---------------------------------------------------------------------------


def test_regime_spread_trend_is_invariant_to_missing_tier_composition_shift() -> None:
    """Missing BBB trades in recent 7d must not fabricate a negative trend when spreads are flat."""
    b_aaa = bond("AAA1", issuer="IssA", rating="AAA", sector="PSU")
    b_bbb = bond("BBB1", issuer="IssB", rating="BBB", sector="NBFC")
    trades = [
        trade(b_aaa, age=20, spread=50.0),
        trade(b_bbb, age=20, spread=400.0),
        trade(b_aaa, age=2, spread=50.0),
    ]
    fe = engine([b_aaa, b_bbb], trades)
    feats = fe.build_features_single(b_aaa, EVAL)
    assert feats["regime_spread_trend_20d_bps"] == pytest.approx(0.0, abs=1e-12)

    # When AAA genuinely widens by +40 bps while BBB is absent recently, trend equals +40 bps
    trades_widen = [
        trade(b_aaa, age=20, spread=50.0),
        trade(b_bbb, age=20, spread=400.0),
        trade(b_aaa, age=2, spread=90.0),
    ]
    fe_w = engine([b_aaa, b_bbb], trades_widen)
    assert fe_w.build_features_single(b_aaa, EVAL)["regime_spread_trend_20d_bps"] == pytest.approx(40.0)


def test_feature_engine_rejects_malformed_trades_and_invalid_static_terms() -> None:
    """Reject NaN/Inf trades, out-of-life trades, pre-curve trades, and invalid static bond attributes."""
    b = bond("B1")
    with pytest.raises(ValueError, match="non-finite yield_pct"):
        engine([b], [BondTradeRecord(EVAL - timedelta(days=2), "B1", 100.0, float("nan"), 5.0)])
    with pytest.raises(ValueError, match="trade_volume_cr"):
        engine([b], [BondTradeRecord(EVAL - timedelta(days=2), "B1", 100.0, 7.0, 0.0)])
    with pytest.raises(ValueError, match="outside bond life"):
        engine([b], [BondTradeRecord(b.maturity_date, "B1", 100.0, 7.0, 5.0)])
    with pytest.raises(ValueError, match="outside bond life"):
        normalize_trade_record(BondTradeRecord(b.issue_date - timedelta(days=1), "B1", 100.0, 7.0, 5.0), b)
    with pytest.raises(ValueError, match="No benchmark yield curve"):
        engine(
            [b],
            [BondTradeRecord(date(2024, 5, 1), "B1", 100.0, 7.0, 5.0)],
            curve=[YieldCurvePoint(date(2024, 6, 3), 1.0, 6.5)],
        )

    fe = engine([b], [trade(b, age=2)])
    with pytest.raises(ValueError, match="issue_date"):
        fe.build_features_single(b, b.issue_date - timedelta(days=1))
    with pytest.raises(ValueError, match="Unsupported rating"):
        fe.build_features_single(replace(b, rating="D"), EVAL)
    with pytest.raises(ValueError, match="Unsupported sector"):
        fe.build_features_single(replace(b, sector="Crypto"), EVAL)
    with pytest.raises(ValueError, match="Unsupported seniority"):
        fe.build_features_single(replace(b, seniority="Equity"), EVAL)
    with pytest.raises(ValueError, match="issue_size_cr"):
        fe.build_features_single(replace(b, issue_size_cr=float("nan")), EVAL)


def test_ex_issuer_isolation_and_mask_to_cold_start_coherence() -> None:
    """When only same-issuer siblings exist, ex_issuer_peer is NaN and cold-start mask drops to L6."""
    b1 = bond("ISS_A_1", issuer="OnlyIssuer", rating="AA", sector="NBFC")
    b2 = bond("ISS_A_2", issuer="OnlyIssuer", rating="AA", sector="NBFC")
    fe_single_issuer = engine([b1, b2], [trade(b2, age=2, spread=444.0)])

    X_raw = fe_single_issuer.build_features_batch([(EVAL, b1)])
    assert X_raw.iloc[0]["peer_fallback_level"] == 1.0
    assert math.isnan(X_raw.iloc[0]["ex_issuer_peer_spread_bps"])
    assert math.isnan(X_raw.iloc[0]["rating_peer_spread_bps"])

    X_masked = FeatureEngine.mask_to_cold_start(X_raw)
    assert X_masked.iloc[0]["peer_fallback_level"] == 6.0
    assert X_masked.iloc[0]["peer_count"] == 0.0
    assert X_masked.iloc[0]["peer_sparsity_score"] == 1.0
    assert math.isnan(X_masked.iloc[0]["peer_spread_bps"])
    assert math.isnan(X_masked.iloc[0]["anchor_spread_bps"])
    assert math.isnan(X_masked.iloc[0]["peer_spread_std_bps"])
    assert math.isnan(X_masked.iloc[0]["peer_spread_iqr_bps"])
    assert math.isnan(X_masked.iloc[0]["peer_avg_age_days"])

    # When external issuers DO exist, masked L1 row uses ex-issuer spread and clears stale L1 std/iqr/age
    ext = bond("EXT_1", issuer="ExternalIssuer", rating="AA", sector="NBFC")
    fe_ext = engine([b1, b2, ext], [trade(b2, age=1, spread=444.0), trade(ext, age=5, spread=130.0)])
    X_ext_masked = FeatureEngine.mask_to_cold_start(fe_ext.build_features_batch([(EVAL, b1)]))
    assert X_ext_masked.iloc[0]["peer_spread_bps"] == pytest.approx(130.0)
    assert X_ext_masked.iloc[0]["anchor_spread_bps"] == pytest.approx(130.0)
    assert math.isnan(X_ext_masked.iloc[0]["peer_spread_std_bps"])
    assert math.isnan(X_ext_masked.iloc[0]["peer_spread_iqr_bps"])
    assert math.isnan(X_ext_masked.iloc[0]["peer_avg_age_days"])


# ---------------------------------------------------------------------------
# 3. Quantile Model, Benchmarks & CLI Edge Cases
# ---------------------------------------------------------------------------


def test_quantile_model_rejects_duplicate_quantiles_bad_hparams_2d_y_and_bad_anchor() -> None:
    """Reject duplicate quantiles, invalid hyperparameters, 2D targets, and mismatched anchor shapes."""
    with pytest.raises(ValueError, match="strictly unique"):
        QuantileSpreadModel(quantiles=(0.5, 0.5))
    with pytest.raises(ValueError, match="n_estimators"):
        QuantileSpreadModel(n_estimators=0)
    with pytest.raises(ValueError, match="learning_rate"):
        QuantileSpreadModel(learning_rate=0.0)
    with pytest.raises(ValueError, match="cold_start_aug_fraction"):
        QuantileSpreadModel(cold_start_aug_fraction=-0.1)

    X = pd.DataFrame(np.zeros((25, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    X["anchor_spread_bps"] = 100.0
    m = QuantileSpreadModel(n_estimators=5, min_child_samples=5)
    with pytest.raises(ValueError, match="1D"):
        m.fit(X, np.full((25, 1), 100.0))

    m.fit(X, np.full(25, 100.0))
    with pytest.raises(ValueError, match="anchor_bps"):
        m.predict_quantiles(X.iloc[:5], anchor_bps=np.array([100.0]))
    with pytest.raises(ValueError, match="anchor_bps"):
        m.predict_quantiles(X.iloc[:5].to_numpy(), anchor_bps=np.array([100.0, 105.0]))


def test_benchmark_metrics_reject_shape_mismatches() -> None:
    """Metric helpers must raise ValueError on mismatched lengths rather than broadcasting."""
    y3 = np.array([100.0, 110.0, 120.0])
    a1 = np.array([90.0])
    hi3 = np.array([130.0, 130.0, 130.0])

    with pytest.raises(ValueError, match="Mismatched"):
        compute_picp(y3, a1, hi3)
    with pytest.raises(ValueError, match="Mismatched"):
        compute_sharpness(a1, hi3)
    with pytest.raises(ValueError, match="Mismatched"):
        compute_winkler_score(y3, a1, hi3)
    with pytest.raises(ValueError, match="Mismatched"):
        compute_pinball_loss(y3, a1, 0.5)
    with pytest.raises(ValueError, match="Mismatched"):
        compute_point_metrics(y3, a1)
    with pytest.raises(ValueError, match="shape"):
        evaluate_predictions(y3, y3, np.zeros((2, 9)), np.zeros((3, 9)))
    with pytest.raises(ValueError, match="shape"):
        evaluate_predictions(y3, y3, np.zeros((3, 8)), np.zeros((3, 9)))


def test_cli_refuses_to_overwrite_partial_data_dir_without_simulate_flag(tmp_path: Path) -> None:
    """Partial --data-dir raises FileNotFoundError and preserves existing files unless --simulate is set."""
    partial_dir = tmp_path / "partial_data"
    partial_dir.mkdir()
    sentinel = "date,tenor_years,benchmark_yield_pct\n2025-05-15,1.0,6.6000\n"
    yc_file = partial_dir / "yield_curve.csv"
    yc_file.write_text(sentinel, encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Incomplete dataset directory"):
        main(["--data-dir", str(partial_dir), "--output", str(tmp_path / "out.json")])

    # Existing user file must remain completely untouched
    assert yc_file.read_text(encoding="utf-8") == sentinel


# ---------------------------------------------------------------------------
# 4. Adapter & Simulator Edge Cases
# ---------------------------------------------------------------------------


def test_adapter_rating_sector_day_count_price_date_and_fbil_edge_cases(tmp_path: Path) -> None:
    """Verify Indian agency ratings, sector word boundaries, 30E/360 rejection, price/date/FBIL parsing."""
    # Indian agency prefixes containing 'A' must not misclassify as 'A'
    assert normalize_rating("CARE AA+/Stable") == "AA+"
    assert normalize_rating("ICRA AAA") == "AAA"
    assert normalize_rating("INDIA RATINGS BBB") == "BBB"
    assert normalize_rating("ACUITE AA-") == "AA-"
    assert normalize_rating("[ICRA]AA+") == "AA+"
    assert normalize_rating("IND AAA(SO)") == "AAA"
    assert normalize_rating("CRISIL AA+/Stable") == "AA+"
    # Non-supported or unrated strings must fall back to default rather than matching 'A'
    assert normalize_rating("Unrated", default="AA") == "AA"
    assert normalize_rating("CARE D", default="AA") == "AA"
    assert normalize_rating("CRISIL A1+", default="AA") == "AA"
    assert normalize_rating("BWR BB+", default="AA") == "AA"

    # Sector normalization must not collide on substrings like 'rec' or 'port'
    assert normalize_sector("Direct Manufacturing") == "Manufacturing"
    assert normalize_sector("Export Manufacturing") == "Manufacturing"
    assert normalize_sector("Asset Reconstruction NBFC") == "NBFC"
    assert normalize_sector("NBFC", issuer_hint="Power Export Corp") == "NBFC"

    # European 30E/360 differs from US/ISDA 30/360 and must not be silently conflated
    with pytest.raises(ValueError, match="30E/360"):
        normalize_day_count("30E/360")
    assert normalize_day_count("30/360 ISDA") == "30/360"

    # NSE/BSE price scaling for 1000-par / 100000-par premium bonds and ambiguous quote rejection
    assert _normalize_price_per_100(985.5, None) == pytest.approx(98.55)
    assert _normalize_price_per_100(1025.0, None) == pytest.approx(102.5)
    assert _normalize_price_per_100(102500.0, None) == pytest.approx(102.5)
    assert _normalize_price_per_100(1025.0, 1000.0) == pytest.approx(102.5)
    with pytest.raises(ValueError, match="Ambiguous bond quote price"):
        _normalize_price_per_100(3162.0, None)

    # Filename date inference avoids matching embedded 4-digit prefix + partial date
    assert _infer_date_from_filename(Path("nse2024_05122025.csv")) == date(2025, 12, 5)
    assert _infer_date_from_filename(Path("nse_corpbond15052025.csv")) == date(2025, 5, 15)
    assert _infer_date_from_filename(Path("corpbond_2025-05-15.csv")) == date(2025, 5, 15)

    # FBIL lowercase tenor headers parse case-insensitively
    assert _try_parse_tenor_column("1y par yield (%)") == pytest.approx(1.0)
    assert _try_parse_tenor_column("10Y yield") == pytest.approx(10.0)
    fbil_csv = tmp_path / "fbil_lower.csv"
    fbil_csv.write_text("date,1y par yield (%),10y yield (%)\n2025-05-15,6.60,7.30\n", encoding="utf-8")
    pts = ingest_fbil_yield_curve(fbil_csv, resample_to_standard_tenors=False)
    assert {(p.tenor_years, p.benchmark_yield_pct) for p in pts} == {(1.0, 6.6), (10.0, 7.3)}


def test_simulator_config_validation_and_zero_cold_start_fraction() -> None:
    """Honor cold_start_issuer_fraction=0.0 and reject invalid SimulationConfig boundaries."""
    ds_zero_cold = simulate_bond_market(
        SimulationConfig(seed=7, months=6, num_issuers=10, num_bonds=20, cold_start_issuer_fraction=0.0)
    )
    assert len(ds_zero_cold.bond_master) == 20
    traded_issuers = {
        next(b.issuer for b in ds_zero_cold.bond_master if b.isin == t.isin)
        for t in ds_zero_cold.bond_trades
    }
    assert len(traded_issuers) == 10

    for bad_cfg in (
        SimulationConfig(months=0),
        SimulationConfig(num_issuers=0, num_bonds=10),
        SimulationConfig(num_issuers=10, num_bonds=5),
        SimulationConfig(cold_start_issuer_fraction=-0.1),
        SimulationConfig(cold_start_issuer_fraction=1.5),
        SimulationConfig(regime_shift_trading_days=-1),
        SimulationConfig(ground_truth_samples_per_bond=-1),
    ):
        with pytest.raises(ValueError):
            simulate_bond_market(bad_cfg)
