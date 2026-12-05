"""Fixed-income day-count conventions, curve interpolation, and clean-price/YTM math."""

from __future__ import annotations

import calendar
from datetime import date
import math
from typing import Mapping, Sequence

from bond_pipeline.schema import VALID_COUPON_FREQS, VALID_DAY_COUNTS


def is_leap_year(year: int) -> bool:
    """Return True if *year* is a Gregorian leap year."""
    return calendar.isleap(year)


def add_months(anchor: date, months: int) -> date:
    """Shift *anchor* by *months* (positive or negative), clamping to month-end."""
    total_months = (anchor.year * 12 + (anchor.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(anchor.day, last_day))


def year_fraction(start: date, end: date, day_count: str) -> float:
    """Compute accrual year fraction between *start* and *end*."""
    if day_count not in VALID_DAY_COUNTS:
        raise ValueError(f"Unsupported day_count {day_count!r}; expected one of {VALID_DAY_COUNTS}")
    if end <= start:
        return 0.0

    if day_count == "ACT/365":
        return (end - start).days / 365.0

    if day_count == "30/360":
        d1 = min(start.day, 30)
        d2 = min(end.day, 30) if d1 == 30 else end.day
        return (
            360 * (end.year - start.year)
            + 30 * (end.month - start.month)
            + (d2 - d1)
        ) / 360.0

    # ACT/ACT (ISDA): split across calendar year boundaries
    if start.year == end.year:
        denom = 366.0 if is_leap_year(start.year) else 365.0
        return (end - start).days / denom

    total = 0.0
    first_year_end = date(start.year + 1, 1, 1)
    total += (first_year_end - start).days / (366.0 if is_leap_year(start.year) else 365.0)
    for _yr in range(start.year + 1, end.year):
        total += 1.0
    last_year_start = date(end.year, 1, 1)
    total += (end - last_year_start).days / (366.0 if is_leap_year(end.year) else 365.0)
    return total


def interpolate_curve(curve_points: Sequence[tuple[float, float]] | Mapping[float, float], tenor: float) -> float:
    """Interpolate benchmark yield (pct) using piecewise constant-forward-rate discount factors.

    Tenors outside [min_pillar, max_pillar] are flat-clamped to the boundary pillar yields.
    """
    items = sorted(curve_points.items() if isinstance(curve_points, Mapping) else curve_points)
    if not items:
        raise ValueError("Cannot interpolate an empty yield curve")
    if tenor <= items[0][0]:
        return float(items[0][1])
    if tenor >= items[-1][0]:
        return float(items[-1][1])

    for (t1, y1_pct), (t2, y2_pct) in zip(items, items[1:]):
        if t1 <= tenor <= t2:
            if t2 == t1 or tenor == t1:
                return float(y1_pct)
            if tenor == t2:
                return float(y2_pct)
            y1 = y1_pct / 100.0
            y2 = y2_pct / 100.0
            p1 = math.exp(-y1 * t1)
            p2 = math.exp(-y2 * t2)
            fwd = math.log(p1 / p2) / (t2 - t1)
            p_t = p1 * math.exp(-fwd * (tenor - t1))
            y_t = -math.log(p_t) / tenor
            return max(0.0, y_t * 100.0)
    return float(items[-1][1])


def _coupon_bounds_and_count(
    settle_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_freq: int,
) -> tuple[date, date, int]:
    """Return (prev_coupon_date, next_coupon_date, remaining_coupon_count)."""
    step_months = 12 // coupon_freq
    dates: list[date] = []
    idx = 0
    while True:
        cpn_date = add_months(maturity_date, -idx * step_months)
        dates.append(cpn_date)
        if cpn_date <= settle_date:
            break
        if cpn_date <= issue_date:
            break
        idx += 1
    future_dates = [d for d in dates if d > settle_date]
    past_or_settle = [d for d in dates if d <= settle_date]
    prev_cpn = max(past_or_settle) if past_or_settle else issue_date
    next_cpn = min(future_dates)
    return prev_cpn, next_cpn, len(future_dates)


def _period_weight(
    settle_date: date,
    prev_cpn: date,
    next_cpn: date,
    day_count: str,
) -> float:
    """Return remaining fraction w in [0, 1] of the current coupon period."""
    if day_count == "ACT/ACT":
        # ICMA ACT/ACT for bond coupon periods: exact actual days within the coupon period
        period_days = (next_cpn - prev_cpn).days
        if period_days <= 0:
            return 1.0
        w = (next_cpn - settle_date).days / period_days
        return min(max(w, 0.0), 1.0)

    period_len = year_fraction(prev_cpn, next_cpn, day_count)
    to_next = year_fraction(settle_date, next_cpn, day_count)
    w = (to_next / period_len) if period_len > 0 else 1.0
    return min(max(w, 0.0), 1.0)


def accrued_interest(
    settle_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_pct: float,
    coupon_freq: int,
    day_count: str,
) -> float:
    """Compute accrued interest per 100 face value."""
    if settle_date >= maturity_date:
        raise ValueError(f"settle_date ({settle_date}) must be < maturity_date ({maturity_date})")
    if coupon_freq not in VALID_COUPON_FREQS:
        raise ValueError(f"Invalid coupon_freq {coupon_freq!r}")
    if coupon_freq == 0 or coupon_pct == 0.0:
        return 0.0

    prev_cpn, next_cpn, _ = _coupon_bounds_and_count(
        settle_date=settle_date,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_freq=coupon_freq,
    )
    w = _period_weight(settle_date, prev_cpn, next_cpn, day_count)
    c = coupon_pct / coupon_freq
    return c * (1.0 - w)


def dirty_price(
    settle_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_pct: float,
    coupon_freq: int,
    day_count: str,
    yield_pct: float,
) -> float:
    """Compute dirty (full) price per 100 face value from yield-to-maturity (pct)."""
    if settle_date >= maturity_date:
        raise ValueError(f"settle_date ({settle_date}) must be < maturity_date ({maturity_date})")
    if coupon_freq not in VALID_COUPON_FREQS:
        raise ValueError(f"Invalid coupon_freq {coupon_freq!r}")

    y = yield_pct / 100.0
    if coupon_freq == 0 or coupon_pct == 0.0:
        t = max(year_fraction(settle_date, maturity_date, day_count), 1e-6)
        base = max(1.0 + y, 1e-6)
        return 100.0 / (base ** t)

    prev_cpn, next_cpn, num_remaining = _coupon_bounds_and_count(
        settle_date=settle_date,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_freq=coupon_freq,
    )
    w = _period_weight(settle_date, prev_cpn, next_cpn, day_count)

    c = coupon_pct / coupon_freq
    r = y / coupon_freq
    base = max(1.0 + r, 1e-6)

    pv = 0.0
    for k in range(num_remaining):
        pv += c / (base ** (k + w))
    pv += 100.0 / (base ** (num_remaining - 1 + w))
    return pv


dirty_price_from_yield = dirty_price


def clean_price_from_yield(
    settle_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_pct: float,
    coupon_freq: int,
    day_count: str,
    yield_pct: float,
) -> float:
    """Compute clean price per 100 face value from yield-to-maturity (pct)."""
    dp = dirty_price(
        settle_date=settle_date,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_pct=coupon_pct,
        coupon_freq=coupon_freq,
        day_count=day_count,
        yield_pct=yield_pct,
    )
    ai = accrued_interest(
        settle_date=settle_date,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_pct=coupon_pct,
        coupon_freq=coupon_freq,
        day_count=day_count,
    )
    return max(dp - ai, 0.01)


def yield_from_clean_price(
    settle_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_pct: float,
    coupon_freq: int,
    day_count: str,
    clean_price: float,
    tol: float = 1e-7,
) -> float:
    """Solve yield-to-maturity (pct) from clean price per 100 face value using bisection."""
    if clean_price <= 0:
        raise ValueError(f"clean_price must be positive, got {clean_price}")

    low = -5.0
    high = 60.0

    def residual(y_pct: float) -> float:
        return (
            clean_price_from_yield(
                settle_date=settle_date,
                issue_date=issue_date,
                maturity_date=maturity_date,
                coupon_pct=coupon_pct,
                coupon_freq=coupon_freq,
                day_count=day_count,
                yield_pct=y_pct,
            )
            - clean_price
        )

    f_low = residual(low)
    f_high = residual(high)
    if f_low < 0:
        return low
    if f_high > 0:
        return high

    for _ in range(80):
        mid = 0.5 * (low + high)
        f_mid = residual(mid)
        if abs(f_mid) < tol or (high - low) < 1e-8:
            return mid
        if f_mid > 0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)
