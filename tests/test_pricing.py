"""Tests for fixed-income day-count conventions, curve interpolation, and pricing math."""

from datetime import date
import unittest

from bond_pipeline.pricing import (
    clean_price_from_yield,
    interpolate_curve,
    year_fraction,
    yield_from_clean_price,
)


class PricingTests(unittest.TestCase):
    def test_day_counts(self) -> None:
        self.assertAlmostEqual(year_fraction(date(2025, 1, 1), date(2025, 7, 1), "30/360"), 0.5)
        self.assertAlmostEqual(year_fraction(date(2025, 1, 1), date(2026, 1, 1), "ACT/365"), 1.0)
        # 2024 is a leap year (366 days)
        self.assertAlmostEqual(year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT"), 1.0)

    def test_par_bond_price_equals_100_on_coupon_date(self) -> None:
        px = clean_price_from_yield(
            settle_date=date(2025, 5, 15),
            issue_date=date(2023, 5, 15),
            maturity_date=date(2030, 5, 15),
            coupon_pct=8.0,
            coupon_freq=2,
            day_count="ACT/ACT",
            yield_pct=8.0,
        )
        self.assertAlmostEqual(px, 100.0, places=5)

    def test_zero_coupon_bond_pricing_and_roundtrip(self) -> None:
        px = clean_price_from_yield(
            settle_date=date(2025, 1, 1),
            issue_date=date(2022, 1, 1),
            maturity_date=date(2030, 1, 1),
            coupon_pct=0.0,
            coupon_freq=0,
            day_count="ACT/365",
            yield_pct=7.5,
        )
        self.assertLess(px, 75.0)
        ytm = yield_from_clean_price(
            settle_date=date(2025, 1, 1),
            issue_date=date(2022, 1, 1),
            maturity_date=date(2030, 1, 1),
            coupon_pct=0.0,
            coupon_freq=0,
            day_count="ACT/365",
            clean_price=px,
        )
        self.assertAlmostEqual(ytm, 7.5, places=5)

    def test_coupon_bond_roundtrip_off_coupon_date(self) -> None:
        for freq in (1, 2):
            for dc in ("ACT/ACT", "ACT/365", "30/360"):
                px = clean_price_from_yield(
                    settle_date=date(2025, 3, 18),
                    issue_date=date(2022, 6, 15),
                    maturity_date=date(2032, 6, 15),
                    coupon_pct=7.85,
                    coupon_freq=freq,
                    day_count=dc,
                    yield_pct=8.42,
                )
                solved_y = yield_from_clean_price(
                    settle_date=date(2025, 3, 18),
                    issue_date=date(2022, 6, 15),
                    maturity_date=date(2032, 6, 15),
                    coupon_pct=7.85,
                    coupon_freq=freq,
                    day_count=dc,
                    clean_price=px,
                )
                self.assertAlmostEqual(solved_y, 8.42, places=4)

    def test_curve_interpolation_and_flat_extrapolation(self) -> None:
        curve = {1.0: 6.60, 3.0: 6.90, 15.0: 7.40}
        self.assertAlmostEqual(interpolate_curve(curve, 0.25), 6.60)
        # Piecewise constant forward between 1Y (6.60%) and 3Y (6.90%) at 2Y -> 6.825%
        self.assertAlmostEqual(interpolate_curve(curve, 2.0), 6.825, places=6)
        self.assertAlmostEqual(interpolate_curve(curve, 30.0), 7.40)


if __name__ == "__main__":
    unittest.main()
