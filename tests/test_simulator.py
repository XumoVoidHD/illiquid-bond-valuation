"""Tests for the market-calibrated deterministic offline simulator."""

from collections import defaultdict
import statistics
import unittest

from bond_pipeline.schema import RATING_TO_TIER, STANDARD_TENORS, VALID_RATINGS, VALID_SECTORS
from bond_pipeline.simulator import SimulationConfig, simulate_bond_market
from bond_pipeline.validation import compute_summary, validate_dataset


class SimulatorTests(unittest.TestCase):
    def test_deterministic_reproducibility(self) -> None:
        ds1 = simulate_bond_market(SimulationConfig(seed=123))
        ds2 = simulate_bond_market(SimulationConfig(seed=123))
        self.assertEqual(ds1.yield_curve, ds2.yield_curve)
        self.assertEqual(ds1.bond_master, ds2.bond_master)
        self.assertEqual(ds1.bond_trades, ds2.bond_trades)

    def test_universe_profile_edge_cases_and_illiquidity(self) -> None:
        ds = simulate_bond_market(SimulationConfig(seed=42))
        validate_dataset(ds)
        summary = compute_summary(ds)

        self.assertEqual(summary.total_bonds, 250)
        self.assertEqual(summary.total_issuers, 60)
        self.assertGreaterEqual(summary.yield_curve_days, 500)

        # All ratings and sectors present
        ratings_present = {b.rating for b in ds.bond_master}
        sectors_present = {b.sector for b in ds.bond_master}
        self.assertEqual(ratings_present, set(VALID_RATINGS))
        self.assertEqual(sectors_present, set(VALID_SECTORS))

        # Edge cases: zero-coupon bonds and ~30-year bonds exist
        zero_coupons = [b for b in ds.bond_master if b.coupon_freq == 0 and b.coupon_pct == 0.0]
        long_bonds = [b for b in ds.bond_master if (b.maturity_date - b.issue_date).days >= 28 * 365]
        self.assertGreaterEqual(len(zero_coupons), 5)
        self.assertGreaterEqual(len(long_bonds), 4)

        # Standard tenors per curve day
        tenors_present = {p.tenor_years for p in ds.yield_curve}
        self.assertEqual(tenors_present, set(STANDARD_TENORS))

        # Cold-start issuer holdout (~15% of issuers)
        traded_isins = {t.isin for t in ds.bond_trades}
        issuers_with_trades = {b.issuer for b in ds.bond_master if b.isin in traded_isins}
        cold_issuers = {b.issuer for b in ds.bond_master} - issuers_with_trades
        self.assertGreaterEqual(len(cold_issuers), 7)
        self.assertLessEqual(len(cold_issuers), 12)
        self.assertGreater(summary.cold_start_pct, 10.0)

        # Illiquidity structure: AAA trades frequently; AA/A/BBB have multi-week gaps
        tier_stats = {st.tier: st for st in summary.tier_stats}
        self.assertLessEqual(tier_stats["AAA"].gap_median_days or 999, 7.0)
        self.assertGreaterEqual(tier_stats["AA"].gap_median_days or 0, 12.0)
        self.assertGreaterEqual(tier_stats["A"].gap_p75_days or 0, 30.0)
        self.assertGreaterEqual(tier_stats["BBB"].gap_p95_days or 0, 60.0)

    def test_regime_shift_elevates_yields_and_spreads_in_final_months(self) -> None:
        ds = simulate_bond_market(SimulationConfig(seed=42))
        ten_year = sorted(
            [(p.date, p.benchmark_yield_pct) for p in ds.yield_curve if p.tenor_years == 10.0]
        )
        pre_stress = [y for _, y in ten_year[:-65]]
        stress_window = [y for _, y in ten_year[-55:]]
        self.assertGreater(statistics.mean(stress_window) - statistics.mean(pre_stress), 0.30)

        # Check credit spread widening for BBB bonds in final stress window
        curve_10y = {d: y for d, y in ten_year}
        rating_by_isin = {b.isin: b.rating for b in ds.bond_master}
        all_dates = [d for d, _ in ten_year]
        stress_cutoff = all_dates[-35]
        pre_stress_cutoff = all_dates[-75]

        early_bbb_spreads: list[float] = []
        late_bbb_spreads: list[float] = []
        for t in ds.bond_trades:
            if t.yield_pct is None:
                continue
            if RATING_TO_TIER[rating_by_isin[t.isin]] != "BBB":
                continue
            spread = t.yield_pct - curve_10y[t.trade_date]
            if t.trade_date < pre_stress_cutoff:
                early_bbb_spreads.append(spread)
            elif t.trade_date >= stress_cutoff:
                late_bbb_spreads.append(spread)

        self.assertGreater(len(early_bbb_spreads), 20)
        self.assertGreater(len(late_bbb_spreads), 10)
        self.assertGreater(
            statistics.mean(late_bbb_spreads) - statistics.mean(early_bbb_spreads),
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
