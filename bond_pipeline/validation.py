"""Strict schema/domain validation and liquidity summary statistics."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence

from bond_pipeline.pricing import interpolate_curve
from bond_pipeline.schema import (
    RATING_TO_TIER,
    VALID_COUPON_FREQS,
    VALID_DAY_COUNTS,
    VALID_RATINGS,
    VALID_SECTORS,
    VALID_SENIORITIES,
    BondDataset,
)


class ValidationError(ValueError):
    """Raised when a BondDataset fails schema or domain validation."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        preview = "\n  - ".join(self.errors[:20])
        suffix = f"\n  ... and {len(self.errors) - 20} more" if len(self.errors) > 20 else ""
        super().__init__(f"Dataset validation failed with {len(self.errors)} error(s):\n  - {preview}{suffix}")


@dataclass(frozen=True)
class TierLiquidityStats:
    """Illiquidity summary for a single rating tier."""

    tier: str
    bond_count: int
    traded_bond_count: int
    cold_start_count: int
    trade_count: int
    gap_median_days: float | None
    gap_p75_days: float | None
    gap_p95_days: float | None


@dataclass(frozen=True)
class DatasetSummary:
    """Concise summary metrics for a validated BondDataset."""

    total_bonds: int
    total_issuers: int
    total_trades: int
    cold_start_bonds: int
    cold_start_pct: float
    yield_curve_days: int
    days_between_trades_median: float | None
    days_between_trades_p75: float | None
    days_between_trades_p95: float | None
    tier_stats: tuple[TierLiquidityStats, ...]
    ground_truth_count: int = 0


def percentile_linear(sorted_values: Sequence[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile (0..100) from sorted values."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (pct / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def validate_dataset(dataset: BondDataset) -> None:
    """Enforce strict schema, referential integrity, date ordering, and domain enums."""
    errors: list[str] = []

    if not dataset.yield_curve:
        errors.append("yield_curve is empty")
    if not dataset.bond_master:
        errors.append("bond_master is empty")

    # 1. Validate yield_curve
    seen_curve_keys: set[tuple[date, float]] = set()
    curve_by_date: dict[date, dict[float, float]] = defaultdict(dict)
    for idx, pt in enumerate(dataset.yield_curve):
        if not isinstance(pt.date, date):
            errors.append(f"yield_curve[{idx}]: invalid date {pt.date!r}")
        if not math.isfinite(pt.tenor_years) or pt.tenor_years <= 0:
            errors.append(f"yield_curve[{idx}]: tenor_years must be > 0, got {pt.tenor_years!r}")
        if not math.isfinite(pt.benchmark_yield_pct) or pt.benchmark_yield_pct < 0 or pt.benchmark_yield_pct > 50:
            errors.append(
                f"yield_curve[{idx}]: benchmark_yield_pct out of range (0..50), got {pt.benchmark_yield_pct!r}"
            )
        key = (pt.date, pt.tenor_years)
        if key in seen_curve_keys:
            errors.append(f"yield_curve[{idx}]: duplicate (date, tenor_years)={key}")
        seen_curve_keys.add(key)
        curve_by_date[pt.date][pt.tenor_years] = pt.benchmark_yield_pct

    # 2. Validate bond_master
    master_by_isin = {}
    for idx, bond in enumerate(dataset.bond_master):
        if not bond.isin:
            errors.append(f"bond_master[{idx}]: empty isin")
        elif bond.isin in master_by_isin:
            errors.append(f"bond_master[{idx}]: duplicate isin {bond.isin!r}")
        else:
            master_by_isin[bond.isin] = bond

        if not bond.issuer:
            errors.append(f"bond_master[{idx}] ({bond.isin}): empty issuer")
        if bond.sector not in VALID_SECTORS:
            errors.append(
                f"bond_master[{idx}] ({bond.isin}): invalid sector {bond.sector!r}; expected one of {VALID_SECTORS}"
            )
        if bond.rating not in VALID_RATINGS:
            errors.append(
                f"bond_master[{idx}] ({bond.isin}): invalid rating {bond.rating!r}; expected one of {VALID_RATINGS}"
            )
        if bond.coupon_freq not in VALID_COUPON_FREQS:
            errors.append(
                f"bond_master[{idx}] ({bond.isin}): invalid coupon_freq {bond.coupon_freq!r}; expected {VALID_COUPON_FREQS}"
            )
        if bond.day_count not in VALID_DAY_COUNTS:
            errors.append(
                f"bond_master[{idx}] ({bond.isin}): invalid day_count {bond.day_count!r}; expected {VALID_DAY_COUNTS}"
            )
        if not math.isfinite(bond.coupon_pct) or bond.coupon_pct < 0 or bond.coupon_pct > 30:
            errors.append(f"bond_master[{idx}] ({bond.isin}): invalid coupon_pct {bond.coupon_pct!r}")
        if bond.coupon_freq == 0 and bond.coupon_pct != 0.0:
            errors.append(
                f"bond_master[{idx}] ({bond.isin}): zero-coupon bond (coupon_freq=0) must have coupon_pct=0.0"
            )
        if bond.coupon_freq in (1, 2) and bond.coupon_pct == 0.0:
            errors.append(
                f"bond_master[{idx}] ({bond.isin}): coupon_pct=0.0 requires coupon_freq=0"
            )
        if bond.issue_date >= bond.maturity_date:
            errors.append(
                f"bond_master[{idx}] ({bond.isin}): issue_date ({bond.issue_date}) must be < maturity_date ({bond.maturity_date})"
            )
        if not math.isfinite(bond.face_value) or bond.face_value <= 0:
            errors.append(
                f"bond_master[{idx}] ({bond.isin}): face_value must be positive, got {bond.face_value!r}"
            )
        if not math.isfinite(bond.issue_size_cr) or bond.issue_size_cr <= 0:
            errors.append(
                f"bond_master[{idx}] ({bond.isin}): issue_size_cr must be positive, got {bond.issue_size_cr!r}"
            )
        if bond.seniority not in VALID_SENIORITIES:
            errors.append(
                f"bond_master[{idx}] ({bond.isin}): invalid seniority {bond.seniority!r}; expected one of {VALID_SENIORITIES}"
            )

    # 3. Validate bond_trades
    seen_trade_keys: set[tuple[date, str]] = set()
    for idx, trade in enumerate(dataset.bond_trades):
        if trade.trade_date.weekday() >= 5:
            errors.append(
                f"bond_trades[{idx}] ({trade.isin}): trade_date {trade.trade_date} is not a weekday (Mon-Fri)"
            )
        bond = master_by_isin.get(trade.isin)
        if bond is None:
            errors.append(f"bond_trades[{idx}]: unknown isin {trade.isin!r} not in bond_master")
        else:
            if not (bond.issue_date <= trade.trade_date < bond.maturity_date):
                errors.append(
                    f"bond_trades[{idx}] ({trade.isin}): date ordering violated: "
                    f"issue_date={bond.issue_date} <= trade_date={trade.trade_date} < maturity_date={bond.maturity_date}"
                )

        key = (trade.trade_date, trade.isin)
        if key in seen_trade_keys:
            errors.append(f"bond_trades[{idx}]: duplicate (trade_date, isin)={key}")
        seen_trade_keys.add(key)

        if not math.isfinite(trade.trade_volume_cr) or trade.trade_volume_cr <= 0:
            errors.append(
                f"bond_trades[{idx}] ({trade.isin}): trade_volume_cr must be positive, got {trade.trade_volume_cr!r}"
            )
        if trade.clean_price is not None:
            if not math.isfinite(trade.clean_price) or trade.clean_price <= 0:
                errors.append(
                    f"bond_trades[{idx}] ({trade.isin}): clean_price must be positive when present, got {trade.clean_price!r}"
                )
        if trade.yield_pct is not None:
            if not math.isfinite(trade.yield_pct) or trade.yield_pct < -5.0 or trade.yield_pct > 60.0:
                errors.append(
                    f"bond_trades[{idx}] ({trade.isin}): yield_pct out of range (-5..60), got {trade.yield_pct!r}"
                )
            elif bond is not None and trade.trade_date in curve_by_date:
                rem_years = max(0.05, (bond.maturity_date - trade.trade_date).days / 365.25)
                bench = interpolate_curve(curve_by_date[trade.trade_date], rem_years)
                if trade.yield_pct - bench <= 0.0:
                    errors.append(
                        f"bond_trades[{idx}] ({trade.isin}): implied credit spread must be > 0 "
                        f"(yield_pct={trade.yield_pct}, benchmark={bench:.4f})"
                    )

    # 4. Validate ground_truth_unobserved if present
    seen_gt_keys: set[tuple[date, str]] = set()
    for idx, rec in enumerate(dataset.ground_truth_unobserved):
        bond = master_by_isin.get(rec.isin)
        if bond is None:
            errors.append(f"ground_truth_unobserved[{idx}]: unknown isin {rec.isin!r} not in bond_master")
        else:
            if not (bond.issue_date <= rec.eval_date < bond.maturity_date):
                errors.append(
                    f"ground_truth_unobserved[{idx}] ({rec.isin}): eval_date={rec.eval_date} outside "
                    f"[{bond.issue_date}, {bond.maturity_date})"
                )
        if rec.eval_date not in curve_by_date:
            errors.append(
                f"ground_truth_unobserved[{idx}] ({rec.isin}): eval_date={rec.eval_date} not in yield_curve dates"
            )
        key = (rec.eval_date, rec.isin)
        if key in seen_gt_keys:
            errors.append(f"ground_truth_unobserved[{idx}]: duplicate (eval_date, isin)={key}")
        seen_gt_keys.add(key)
        if key in seen_trade_keys:
            errors.append(
                f"ground_truth_unobserved[{idx}]: (eval_date, isin)={key} overlaps observed bond_trades"
            )
        if not math.isfinite(rec.true_spread_bps) or rec.true_spread_bps <= 0.0:
            errors.append(
                f"ground_truth_unobserved[{idx}] ({rec.isin}): true_spread_bps must be > 0, got {rec.true_spread_bps!r}"
            )
        if not math.isfinite(rec.true_clean_price) or rec.true_clean_price <= 0.0:
            errors.append(
                f"ground_truth_unobserved[{idx}] ({rec.isin}): true_clean_price must be > 0, got {rec.true_clean_price!r}"
            )
        if not math.isfinite(rec.true_yield_pct) or rec.true_yield_pct < -5.0 or rec.true_yield_pct > 60.0:
            errors.append(
                f"ground_truth_unobserved[{idx}] ({rec.isin}): true_yield_pct out of range, got {rec.true_yield_pct!r}"
            )

    if errors:
        raise ValidationError(errors)


def _gap_percentiles(gaps: list[int]) -> tuple[float | None, float | None, float | None]:
    if not gaps:
        return (None, None, None)
    ordered = sorted(float(g) for g in gaps)
    return (
        percentile_linear(ordered, 50.0),
        percentile_linear(ordered, 75.0),
        percentile_linear(ordered, 95.0),
    )


def compute_summary(dataset: BondDataset) -> DatasetSummary:
    """Compute concise summary and illiquidity distribution metrics."""
    validate_dataset(dataset)

    trades_by_isin: dict[str, list[date]] = defaultdict(list)
    for trade in dataset.bond_trades:
        trades_by_isin[trade.isin].append(trade.trade_date)

    all_gaps: list[int] = []
    tier_gaps: dict[str, list[int]] = defaultdict(list)
    tier_bonds: dict[str, int] = defaultdict(int)
    tier_traded: dict[str, int] = defaultdict(int)
    tier_cold: dict[str, int] = defaultdict(int)
    tier_trade_count: dict[str, int] = defaultdict(int)

    cold_start_bonds = 0
    for bond in dataset.bond_master:
        tier = RATING_TO_TIER[bond.rating]
        tier_bonds[tier] += 1
        dates = sorted(trades_by_isin.get(bond.isin, []))
        if not dates:
            cold_start_bonds += 1
            tier_cold[tier] += 1
            continue
        tier_traded[tier] += 1
        tier_trade_count[tier] += len(dates)
        for prev_d, next_d in zip(dates, dates[1:]):
            gap = (next_d - prev_d).days
            all_gaps.append(gap)
            tier_gaps[tier].append(gap)

    med, p75, p95 = _gap_percentiles(all_gaps)

    tier_stats: list[TierLiquidityStats] = []
    for tier in ("AAA", "AA", "A", "BBB"):
        t_med, t_p75, t_p95 = _gap_percentiles(tier_gaps[tier])
        tier_stats.append(
            TierLiquidityStats(
                tier=tier,
                bond_count=tier_bonds[tier],
                traded_bond_count=tier_traded[tier],
                cold_start_count=tier_cold[tier],
                trade_count=tier_trade_count[tier],
                gap_median_days=t_med,
                gap_p75_days=t_p75,
                gap_p95_days=t_p95,
            )
        )

    total_bonds = len(dataset.bond_master)
    total_issuers = len({b.issuer for b in dataset.bond_master})
    cold_pct = (100.0 * cold_start_bonds / total_bonds) if total_bonds else 0.0
    yc_days = len({pt.date for pt in dataset.yield_curve})

    return DatasetSummary(
        total_bonds=total_bonds,
        total_issuers=total_issuers,
        total_trades=len(dataset.bond_trades),
        cold_start_bonds=cold_start_bonds,
        cold_start_pct=cold_pct,
        yield_curve_days=yc_days,
        days_between_trades_median=med,
        days_between_trades_p75=p75,
        days_between_trades_p95=p95,
        tier_stats=tuple(tier_stats),
        ground_truth_count=len(dataset.ground_truth_unobserved),
    )


def _fmt_days(val: float | None) -> str:
    return "n/a" if val is None else f"{val:.1f}d"


def format_summary_report(summary: DatasetSummary) -> str:
    """Format a human-readable validation and illiquidity report."""
    lines = [
        "=== Bond Dataset Summary Report ===",
        f"Yield curve days      : {summary.yield_curve_days}",
        f"Total bonds           : {summary.total_bonds}",
        f"Total issuers         : {summary.total_issuers}",
        f"Total trades          : {summary.total_trades}",
        *(
            [f"Unobserved eval rows  : {summary.ground_truth_count}"]
            if summary.ground_truth_count > 0
            else []
        ),
        f"Cold-start bonds      : {summary.cold_start_bonds} ({summary.cold_start_pct:.1f}%)",
        "Days between trades   : "
        f"median={_fmt_days(summary.days_between_trades_median)}, "
        f"p75={_fmt_days(summary.days_between_trades_p75)}, "
        f"p95={_fmt_days(summary.days_between_trades_p95)}",
        "By rating tier:",
    ]
    for st in summary.tier_stats:
        if st.bond_count == 0:
            continue
        lines.append(
            f"  - {st.tier:<3} | bonds={st.bond_count:<3} traded={st.traded_bond_count:<3} "
            f"cold={st.cold_start_count:<2} trades={st.trade_count:<5} | "
            f"gap med={_fmt_days(st.gap_median_days):<6} "
            f"p75={_fmt_days(st.gap_p75_days):<6} "
            f"p95={_fmt_days(st.gap_p95_days):<6}"
        )
    return "\n".join(lines)
