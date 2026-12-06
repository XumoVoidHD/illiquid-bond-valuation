"""Fixed-income day-count conventions, curve interpolation, and clean-price/YTM math."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from src.data.schema import BondMasterRecord

VALID_DAY_COUNTS: tuple[str, ...] = ("ACT/ACT", "ACT/365", "30/360")
VALID_COUPON_FREQS: tuple[int, ...] = (0, 1, 2)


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
    tenor_f = float(tenor)
    if not math.isfinite(tenor_f):
        raise ValueError(f"tenor must be finite, got {tenor!r}")

    raw_items = curve_points.items() if isinstance(curve_points, Mapping) else curve_points
    items: list[tuple[float, float]] = []
    for raw_t, raw_y in raw_items:
        t_f = float(raw_t)
        y_f = float(raw_y)
        if not math.isfinite(t_f) or t_f <= 0.0:
            raise ValueError(f"Curve pillar tenor must be finite and > 0, got {raw_t!r}")
        if not math.isfinite(y_f):
            raise ValueError(f"Curve pillar yield must be finite, got {raw_y!r}")
        items.append((t_f, y_f))

    if not items:
        raise ValueError("Cannot interpolate an empty yield curve")
    items.sort(key=lambda pair: pair[0])
    for (t1, _), (t2, _) in zip(items, items[1:]):
        if t2 == t1:
            raise ValueError(f"Duplicate tenor pillar {t1!r} in yield curve")

    if tenor_f <= items[0][0]:
        return float(items[0][1])
    if tenor_f >= items[-1][0]:
        return float(items[-1][1])

    for (t1, y1_pct), (t2, y2_pct) in zip(items, items[1:]):
        if t1 <= tenor_f <= t2:
            if tenor_f == t1:
                return float(y1_pct)
            if tenor_f == t2:
                return float(y2_pct)
            y1 = y1_pct / 100.0
            y2 = y2_pct / 100.0
            # Equivalent to piecewise constant forward rate on discount factors P(t)=exp(-y*t)
            # computed directly in log-discount space to prevent exp() overflow/underflow.
            fwd = (y2 * t2 - y1 * t1) / (t2 - t1)
            y_t = (y1 * t1 + fwd * (tenor_f - t1)) / tenor_f
            y_pct = y_t * 100.0
            if not math.isfinite(y_pct):
                raise ValueError(f"Non-finite interpolated yield at tenor={tenor_f}")
            if y1_pct >= 0.0 and y2_pct >= 0.0:
                return max(0.0, y_pct)
            return y_pct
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


@dataclass(frozen=True, slots=True)
class _BondScheduleParams:
    """Cached coupon-schedule quantities for single-pass pricing across quantiles."""

    is_zero: bool
    tau: float
    num_remaining: int
    w: float
    c: float
    first_c: float
    ai: float


def _bond_schedule_params(
    settle_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_pct: float,
    coupon_freq: int,
    day_count: str,
) -> _BondScheduleParams:
    """Validate bond schedule inputs and precompute period weights and accrued interest."""
    if issue_date >= maturity_date:
        raise ValueError(f"issue_date ({issue_date}) must be < maturity_date ({maturity_date})")
    if settle_date < issue_date:
        raise ValueError(f"settle_date ({settle_date}) must be >= issue_date ({issue_date})")
    if settle_date >= maturity_date:
        raise ValueError(f"settle_date ({settle_date}) must be < maturity_date ({maturity_date})")
    if coupon_freq not in VALID_COUPON_FREQS:
        raise ValueError(f"Invalid coupon_freq {coupon_freq!r}")
    cpn_f = float(coupon_pct)
    if not math.isfinite(cpn_f) or cpn_f < 0.0:
        raise ValueError(f"coupon_pct must be finite and >= 0, got {coupon_pct!r}")

    if coupon_freq == 0 or cpn_f == 0.0:
        tau = max(year_fraction(settle_date, maturity_date, day_count), 1e-6)
        return _BondScheduleParams(
            is_zero=True,
            tau=tau,
            num_remaining=0,
            w=0.0,
            c=0.0,
            first_c=0.0,
            ai=0.0,
        )

    prev_cpn, next_cpn, num_remaining = _coupon_bounds_and_count(
        settle_date=settle_date,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_freq=coupon_freq,
    )
    w = _period_weight(settle_date, prev_cpn, next_cpn, day_count)
    c = cpn_f / coupon_freq
    if prev_cpn < issue_date:
        # Short first coupon stub: accrual starts at issue_date and first coupon is pro-rated
        # over [issue_date, next_cpn] relative to the notional regular period [prev_cpn, next_cpn].
        w_issue = _period_weight(issue_date, prev_cpn, next_cpn, day_count)
        first_c = c * w_issue
        ai = c * max(0.0, w_issue - w)
    else:
        first_c = c
        ai = c * (1.0 - w)
    return _BondScheduleParams(
        is_zero=False,
        tau=0.0,
        num_remaining=num_remaining,
        w=w,
        c=c,
        first_c=first_c,
        ai=ai,
    )


def _validate_yield_pct(yield_pct: float, is_zero: bool, coupon_freq: int) -> float:
    """Validate that *yield_pct* is finite and lies inside the positive compounding domain."""
    y_pct = float(yield_pct)
    if not math.isfinite(y_pct):
        raise ValueError(f"yield_pct must be finite, got {yield_pct!r}")
    if is_zero:
        base = 1.0 + y_pct / 100.0
        if base <= 0.0:
            raise ValueError(
                f"yield_pct ({yield_pct}) must be > -100.0% so compounding base (1 + y) > 0"
            )
        return base
    m = float(coupon_freq)
    base = 1.0 + (y_pct / 100.0) / m
    if base <= 0.0:
        raise ValueError(
            f"yield_pct ({yield_pct}) must be > {-100.0 * m:.1f}% for coupon_freq={coupon_freq}"
        )
    return base


def _price_from_schedule(
    params: _BondScheduleParams,
    coupon_freq: int,
    yield_pct: float,
) -> tuple[float, float]:
    """Compute (dirty_price, clean_price) in % of par (per 100 face value) from schedule."""
    base = _validate_yield_pct(yield_pct, params.is_zero, coupon_freq)
    try:
        if params.is_zero:
            dp = 100.0 / (base ** params.tau)
            if not math.isfinite(dp) or dp <= 0.0:
                raise ValueError(f"yield_pct ({yield_pct}) produces non-positive or non-finite price {dp}")
            return dp, dp

        dp = 0.0
        for k in range(params.num_remaining):
            cpn_k = params.first_c if k == 0 else params.c
            dp += cpn_k / (base ** (k + params.w))
        dp += 100.0 / (base ** (params.num_remaining - 1 + params.w))
        clean = dp - params.ai
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError(f"yield_pct ({yield_pct}) overflows or underflows DCF discounting") from exc
    if not math.isfinite(dp) or dp <= 0.0 or not math.isfinite(clean):
        raise ValueError(f"yield_pct ({yield_pct}) produces non-positive or non-finite price {dp}")
    return dp, clean


def _price_and_sensitivities_from_schedule(
    params: _BondScheduleParams,
    coupon_freq: int,
    yield_pct: float,
    face_value: float = 100.0,
) -> tuple[float, float, float, float, float, float, float]:
    """Return (dirty_px [% par], clean_px [% par], ai [% par], mac_dur, mod_dur, convexity, dv01 [per face_value])."""
    if not math.isfinite(face_value) or face_value <= 0:
        raise ValueError(f"face_value must be finite and positive, got {face_value}")
    base = _validate_yield_pct(yield_pct, params.is_zero, coupon_freq)
    scale = face_value / 100.0

    try:
        if params.is_zero:
            dp = 100.0 / (base ** params.tau)
            if not math.isfinite(dp) or dp <= 0.0:
                raise ValueError(f"yield_pct ({yield_pct}) produces non-positive or non-finite price {dp}")
            clean = dp
            d_mac = params.tau
            d_mod = d_mac / base
            conv = params.tau * (params.tau + 1.0) / (base ** 2)
            dv01_val = d_mod * dp * 1e-4 * scale
            if not all(math.isfinite(v) for v in (dp, clean, d_mac, d_mod, conv, dv01_val)):
                raise ValueError(
                    f"yield_pct ({yield_pct}) produces non-finite price or risk sensitivities"
                )
            return dp, clean, 0.0, d_mac, d_mod, conv, dv01_val

        m = float(coupon_freq)
        dp = 0.0
        weighted_t = 0.0
        conv_sum = 0.0
        last_idx = params.num_remaining - 1
        for k in range(params.num_remaining):
            p_k = k + params.w
            cpn_k = params.first_c if k == 0 else params.c
            cf_k = cpn_k + (100.0 if k == last_idx else 0.0)
            pv_k = cf_k / (base ** p_k)
            dp += pv_k
            weighted_t += (p_k / m) * pv_k
            conv_sum += pv_k * p_k * (p_k + 1.0)

        if not math.isfinite(dp) or dp <= 0.0:
            raise ValueError(f"yield_pct ({yield_pct}) produces non-positive or non-finite price {dp}")
        clean = dp - params.ai
        d_mac = weighted_t / dp
        d_mod = d_mac / base
        conv = conv_sum / (dp * (m ** 2) * (base ** 2))
        dv01_val = d_mod * dp * 1e-4 * scale
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError(f"yield_pct ({yield_pct}) overflows or underflows DCF discounting") from exc

    if not all(math.isfinite(v) for v in (dp, clean, params.ai, d_mac, d_mod, conv, dv01_val)):
        raise ValueError(
            f"yield_pct ({yield_pct}) produces non-finite price or risk sensitivities"
        )
    return dp, clean, params.ai, d_mac, d_mod, conv, dv01_val


def accrued_interest(
    settle_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_pct: float,
    coupon_freq: int,
    day_count: str,
) -> float:
    """Compute accrued interest per 100 face value."""
    params = _bond_schedule_params(
        settle_date=settle_date,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_pct=coupon_pct,
        coupon_freq=coupon_freq,
        day_count=day_count,
    )
    return params.ai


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
    params = _bond_schedule_params(
        settle_date=settle_date,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_pct=coupon_pct,
        coupon_freq=coupon_freq,
        day_count=day_count,
    )
    dp, _ = _price_from_schedule(params, coupon_freq, yield_pct)
    return dp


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
    params = _bond_schedule_params(
        settle_date=settle_date,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_pct=coupon_pct,
        coupon_freq=coupon_freq,
        day_count=day_count,
    )
    _, clean = _price_from_schedule(params, coupon_freq, yield_pct)
    return clean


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
    """Solve yield-to-maturity (pct) from clean price (% of par, per 100 face value) using bisection."""
    if not math.isfinite(clean_price) or clean_price <= 0:
        raise ValueError(f"clean_price must be finite and positive, got {clean_price}")
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and positive, got {tol!r}")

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
    if abs(f_low) <= 1e-9:
        return low
    if abs(f_high) <= 1e-9:
        return high
    if f_low < 0.0:
        raise ValueError(
            f"clean_price ({clean_price}) implies yield below solvable bracket [{low}%, {high}%]"
        )
    if f_high > 0.0:
        raise ValueError(
            f"clean_price ({clean_price}) implies yield above solvable bracket [{low}%, {high}%]"
        )

    for _ in range(80):
        mid = 0.5 * (low + high)
        f_mid = residual(mid)
        if f_mid == 0.0 or (high - low) < tol:
            return mid
        if f_mid > 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def macaulay_duration(
    settle_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_pct: float,
    coupon_freq: int,
    day_count: str,
    yield_pct: float,
) -> float:
    """Compute Macaulay duration in years."""
    params = _bond_schedule_params(
        settle_date=settle_date,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_pct=coupon_pct,
        coupon_freq=coupon_freq,
        day_count=day_count,
    )
    _, _, _, d_mac, _, _, _ = _price_and_sensitivities_from_schedule(params, coupon_freq, yield_pct)
    return d_mac


def modified_duration(
    settle_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_pct: float,
    coupon_freq: int,
    day_count: str,
    yield_pct: float,
) -> float:
    """Compute Modified duration in years."""
    params = _bond_schedule_params(
        settle_date=settle_date,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_pct=coupon_pct,
        coupon_freq=coupon_freq,
        day_count=day_count,
    )
    _, _, _, _, d_mod, _, _ = _price_and_sensitivities_from_schedule(params, coupon_freq, yield_pct)
    return d_mod


def convexity(
    settle_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_pct: float,
    coupon_freq: int,
    day_count: str,
    yield_pct: float,
) -> float:
    """Compute bond convexity in years^2."""
    params = _bond_schedule_params(
        settle_date=settle_date,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_pct=coupon_pct,
        coupon_freq=coupon_freq,
        day_count=day_count,
    )
    _, _, _, _, _, conv, _ = _price_and_sensitivities_from_schedule(params, coupon_freq, yield_pct)
    return conv


def dv01(
    settle_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_pct: float,
    coupon_freq: int,
    day_count: str,
    yield_pct: float,
    face_value: float = 100.0,
) -> float:
    """Compute analytical dollar value of 1 bp (DV01) per *face_value*."""
    params = _bond_schedule_params(
        settle_date=settle_date,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_pct=coupon_pct,
        coupon_freq=coupon_freq,
        day_count=day_count,
    )
    _, _, _, _, _, _, dv01_val = _price_and_sensitivities_from_schedule(
        params,
        coupon_freq,
        yield_pct,
        face_value=face_value,
    )
    return dv01_val


@dataclass(frozen=True)
class SpreadValuationResult:
    """Deterministic DCF mapping of spread quantiles into % of par prices & face-scaled sensitivities.

    Clean price, dirty price, and accrued interest are expressed in % of par (per 100 face value).
    DV01 is scaled to ``bond.face_value`` (price change in currency units per +1 bp parallel shift).
    """

    isin: str
    eval_date: date
    benchmark_yield_pct: float
    accrued_interest: float
    spread_quantiles_bps: dict[float, float]
    yield_quantiles_pct: dict[float, float]
    clean_price_quantiles: dict[float, float]
    dirty_price_quantiles: dict[float, float]
    clean_price_at_spread_quantile: dict[float, float]
    dirty_price_at_spread_quantile: dict[float, float]
    median_spread_bps: float
    median_yield_pct: float
    median_clean_price: float
    median_dirty_price: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize valuation result into a JSON-compatible dictionary."""
        return {
            "isin": self.isin,
            "eval_date": self.eval_date.isoformat(),
            "benchmark_yield_pct": self.benchmark_yield_pct,
            "accrued_interest": self.accrued_interest,
            "spread_quantiles_bps": dict(self.spread_quantiles_bps),
            "yield_quantiles_pct": dict(self.yield_quantiles_pct),
            "clean_price_quantiles": dict(self.clean_price_quantiles),
            "dirty_price_quantiles": dict(self.dirty_price_quantiles),
            "clean_price_at_spread_quantile": dict(self.clean_price_at_spread_quantile),
            "dirty_price_at_spread_quantile": dict(self.dirty_price_at_spread_quantile),
            "median_spread_bps": self.median_spread_bps,
            "median_yield_pct": self.median_yield_pct,
            "median_clean_price": self.median_clean_price,
            "median_dirty_price": self.median_dirty_price,
            "macaulay_duration": self.macaulay_duration,
            "modified_duration": self.modified_duration,
            "convexity": self.convexity,
            "dv01": self.dv01,
        }


def price_spread_distribution(
    bond: BondMasterRecord,
    eval_date: date,
    benchmark_yield_pct: float,
    spread_quantiles_bps: Mapping[float, float],
) -> SpreadValuationResult:
    """Map sorted credit spread quantiles (bps) into prices and median risk sensitivities."""
    if not spread_quantiles_bps:
        raise ValueError("spread_quantiles_bps must not be empty")
    if not math.isfinite(benchmark_yield_pct):
        raise ValueError(f"benchmark_yield_pct must be finite, got {benchmark_yield_pct}")

    ordered_items = sorted((float(q), float(s)) for q, s in spread_quantiles_bps.items())
    prev_s: float | None = None
    spread_map: dict[float, float] = {}
    for q, s in ordered_items:
        if not (0.0 < q < 1.0) or not math.isfinite(q):
            raise ValueError(f"Quantile key must lie in (0, 1), got {q!r}")
        if not math.isfinite(s):
            raise ValueError(f"Spread value for quantile {q} must be finite, got {s!r}")
        if prev_s is not None:
            if s < prev_s - 1e-12:
                raise ValueError(
                    f"Spread quantiles must be non-crossing: q={q} has {s} < previous {prev_s}"
                )
            if s < prev_s:
                s = prev_s
        spread_map[q] = s
        prev_s = s

    params = _bond_schedule_params(
        settle_date=eval_date,
        issue_date=bond.issue_date,
        maturity_date=bond.maturity_date,
        coupon_pct=bond.coupon_pct,
        coupon_freq=bond.coupon_freq,
        day_count=bond.day_count,
    )

    qs = list(spread_map.keys())
    nearest_half = min(qs, key=lambda k: abs(k - 0.5))
    has_exact_median = abs(nearest_half - 0.5) <= 1e-9
    if has_exact_median:
        median_q: float | None = nearest_half
        median_spread_bps = spread_map[nearest_half]
    elif len(qs) % 2 == 1:
        median_q = qs[len(qs) // 2]
        median_spread_bps = spread_map[median_q]
    else:
        median_q = None
        mid_hi = len(qs) // 2
        median_spread_bps = 0.5 * (spread_map[qs[mid_hi - 1]] + spread_map[qs[mid_hi]])

    yield_map: dict[float, float] = {}
    clean_at_spread_q: dict[float, float] = {}
    dirty_at_spread_q: dict[float, float] = {}
    clean_inv_pairs: list[tuple[float, float]] = []
    dirty_inv_pairs: list[tuple[float, float]] = []
    seen_inv_qs: set[float] = set()

    median_sens: tuple[float, float, float, float, float, float, float] | None = None
    for q, spread_bps in spread_map.items():
        inv_q = round(1.0 - q, 6)
        if inv_q in seen_inv_qs:
            raise ValueError(
                f"Spread quantile keys collide after complement rounding to 6 decimals (inv_q={inv_q})"
            )
        seen_inv_qs.add(inv_q)

        ytm_pct = benchmark_yield_pct + spread_bps / 100.0
        yield_map[q] = ytm_pct
        if median_q is not None and q == median_q:
            median_sens = _price_and_sensitivities_from_schedule(
                params,
                bond.coupon_freq,
                ytm_pct,
                face_value=bond.face_value,
            )
            dp, clean_px = median_sens[0], median_sens[1]
        else:
            dp, clean_px = _price_from_schedule(params, bond.coupon_freq, ytm_pct)
        dirty_at_spread_q[q] = dp
        clean_at_spread_q[q] = clean_px
        dirty_inv_pairs.append((inv_q, dp))
        clean_inv_pairs.append((inv_q, clean_px))

    median_yield_pct = benchmark_yield_pct + median_spread_bps / 100.0
    if median_sens is None:
        median_sens = _price_and_sensitivities_from_schedule(
            params,
            bond.coupon_freq,
            median_yield_pct,
            face_value=bond.face_value,
        )
    med_dp, med_clean, ai, d_mac, d_mod, conv, dv01_val = median_sens

    dirty_inv_pairs.sort(key=lambda item: item[0])
    clean_inv_pairs.sort(key=lambda item: item[0])

    return SpreadValuationResult(
        isin=bond.isin,
        eval_date=eval_date,
        benchmark_yield_pct=float(benchmark_yield_pct),
        accrued_interest=ai,
        spread_quantiles_bps=spread_map,
        yield_quantiles_pct=yield_map,
        clean_price_quantiles=dict(clean_inv_pairs),
        dirty_price_quantiles=dict(dirty_inv_pairs),
        clean_price_at_spread_quantile=clean_at_spread_q,
        dirty_price_at_spread_quantile=dirty_at_spread_q,
        median_spread_bps=median_spread_bps,
        median_yield_pct=median_yield_pct,
        median_clean_price=med_clean,
        median_dirty_price=med_dp,
        macaulay_duration=d_mac,
        modified_duration=d_mod,
        convexity=conv,
        dv01=dv01_val,
    )
