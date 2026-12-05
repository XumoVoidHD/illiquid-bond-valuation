"""Tests for fixed-income day-count conventions, curve interpolation, and pricing math."""

from datetime import date
import unittest

from src.pricing.pricing import (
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


# Phase 2 sensitivity and distribution tests. Original five tests above unchanged.
import math
from dataclasses import FrozenInstanceError
import pytest
from src.pricing.pricing import (
    accrued_interest, dirty_price, macaulay_duration, modified_duration, convexity,
    dv01, price_spread_distribution,
)
from tests.phase2_helpers import bond, EVAL


@pytest.mark.parametrize("freq,coupon", [(1, 6.0), (2, 6.0), (0, 0.0)])
@pytest.mark.parametrize("dc", ["ACT/ACT", "ACT/365", "30/360"])
@pytest.mark.parametrize("maturity", [date(2032, 6, 15), date(2055, 6, 16)])
def test_sensitivities_central_finite_difference(freq, coupon, dc, maturity):
    args = (EVAL, date(2020, 6, 15), maturity, coupon, freq, dc)
    y, h = 7.0, 0.001  # h is percentage points; derivatives use decimal yield.
    p, pm, pp = [dirty_price(*args, z) for z in (y, y-h, y+h)]
    delta = h / 100
    fd_mod = (pm-pp)/(2*delta*p)
    assert modified_duration(*args, y) == pytest.approx(fd_mod, rel=2e-7)
    base = 1+y/(100*(freq or 1))
    assert macaulay_duration(*args, y) == pytest.approx(fd_mod*base, rel=2e-7)
    assert convexity(*args, y) == pytest.approx((pm+pp-2*p)/(delta**2*p), rel=2e-5)
    assert dv01(*args, y) == pytest.approx((pm-pp)/(2*delta)*1e-4, rel=2e-7)
    assert dv01(*args, y, face_value=1000) == pytest.approx(10*dv01(*args, y))
    if not freq:
        assert macaulay_duration(*args, y) == year_fraction(EVAL, maturity, dc)


def test_example_3_1_and_near_maturity():
    args = (date(2017, 1, 5), date(2010, 11, 15), date(2017, 11, 15), 3.0, 2, "ACT/ACT")
    assert dirty_price(*args, 4.0) == pytest.approx(99.5833, abs=0.0001)
    assert accrued_interest(*args) == pytest.approx(0.4227, abs=0.0001)
    assert clean_price_from_yield(*args, 4.0) == pytest.approx(99.1607, abs=0.0001)
    for fn in (macaulay_duration, modified_duration, convexity, dv01):
        assert fn(*args, 4.0) > 0
    near = (date(2025, 6, 14), date(2020, 6, 15), date(2025, 6, 15), 6.0, 2, "ACT/ACT")
    assert clean_price_from_yield(*near, 7.0) == pytest.approx(100, abs=0.01)
    assert 0 < macaulay_duration(*near, 7.0) < 0.004


@pytest.mark.parametrize("freq,coupon,maturity", [(2,6,date(2032,6,15)), (0,0,date(2032,6,15)), (2,6,date(2055,6,16))])
def test_spread_distribution_ordering_convexity_serialization(freq,coupon,maturity):
    b = bond(coupon_freq=freq,coupon_pct=coupon,maturity_date=maturity)
    spreads = {0.05: 50., 0.5: 100., 0.95: 150.}
    r = price_spread_distribution(b, EVAL, 6., spreads)
    assert list(r.clean_price_quantiles) == [0.05,0.5,0.95]
    assert list(r.clean_price_quantiles.values()) == sorted(r.clean_price_quantiles.values())
    prices = list(r.clean_price_at_spread_quantile.values())
    assert prices[0] > prices[1] > prices[2]
    assert prices[0]-prices[1] > prices[1]-prices[2]
    for q in spreads:
        assert r.dirty_price_at_spread_quantile[q]-r.clean_price_at_spread_quantile[q] == pytest.approx(r.accrued_interest)
        assert r.yield_quantiles_pct[q] == pytest.approx(6+spreads[q]/100)
    d = r.to_dict()
    assert d["isin"] == b.isin and d["eval_date"] == EVAL.isoformat()
    assert d["median_clean_price"] == r.median_clean_price
    with pytest.raises(FrozenInstanceError):
        r.isin = "changed"
    shocked = price_spread_distribution(b,EVAL,9.,spreads)
    assert 0 < shocked.median_clean_price < r.median_clean_price
    assert all(math.isfinite(getattr(shocked, key)) and getattr(shocked,key)>0
               for key in ("convexity","dv01","modified_duration"))


@pytest.mark.parametrize("spreads", [{}, {0:100}, {1:100}, {-0.1:100}, {float('nan'):100}, {0.5:float('nan')}, {0.5:float('inf')}, {0.1:200,0.9:100}])
def test_invalid_spread_distributions_rejected(spreads):
    with pytest.raises(ValueError):
        price_spread_distribution(bond(),EVAL,6.,spreads)
