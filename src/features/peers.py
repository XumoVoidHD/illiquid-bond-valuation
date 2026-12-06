"""Strictly causal (trade_date < eval_date) feature and 5-level peer-comparable engine."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
import math
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.data.schema import (
    RATING_TO_TIER,
    VALID_DAY_COUNTS,
    VALID_RATINGS,
    VALID_SECTORS,
    VALID_SENIORITIES,
    BondDataset,
    BondMasterRecord,
    BondTradeRecord,
    GroundTruthRecord,
    YieldCurvePoint,
)
from src.pricing.pricing import (
    _bond_schedule_params,
    _price_and_sensitivities_from_schedule,
    clean_price_from_yield,
    interpolate_curve,
    yield_from_clean_price,
)

OU_KAPPA: float = 3.0
PEER_LOOKBACK_DAYS: int = 30
PEER_HALF_LIFE_DAYS: float = 7.0
REGIME_LOOKBACK_DAYS: int = 20

RATING_TO_ORDINAL: dict[str, float] = {r: float(i) for i, r in enumerate(VALID_RATINGS)}
TIER_TO_ORDINAL: dict[str, float] = {"AAA": 0.0, "AA": 1.0, "A": 2.0, "BBB": 3.0}
SECTOR_TO_CODE: dict[str, float] = {s: float(i) for i, s in enumerate(VALID_SECTORS)}
DAY_COUNT_TO_CODE: dict[str, float] = {d: float(i) for i, d in enumerate(VALID_DAY_COUNTS)}

ANCHOR_COLUMN: str = "anchor_spread_bps"

FEATURE_COLUMNS: tuple[str, ...] = (
    # Bond static fundamentals & curve sensitivities
    "rating_ordinal",
    "tier_ordinal",
    "sector_code",
    "coupon_pct",
    "coupon_freq",
    "is_zero_coupon",
    "day_count_code",
    "seniority_subordinated",
    "log_issue_size_cr",
    "rem_years",
    "tenor_bucket",
    "bond_age_years",
    "benchmark_yield_pct",
    "benchmark_slope_10y_1y_bps",
    "benchmark_duration",
    "benchmark_convexity",
    # Bond staleness & own trade history (strictly < eval_date)
    "days_since_last_trade",
    "is_cold_start",
    "ou_staleness",
    "trade_count_30d",
    "trade_count_90d",
    "last_observed_spread_bps",
    "ewma_observed_spread_bps",
    "last_trade_volume_cr",
    "benchmark_shift_since_last_trade_bps",
    "peer_shift_since_last_trade_bps",
    "staleness_adjusted_spread_bps",
    # 5-level time-decayed peer-comparable hierarchy (strictly < eval_date)
    "peer_spread_bps",
    "peer_spread_median_bps",
    "peer_spread_std_bps",
    "peer_spread_iqr_bps",
    "peer_count",
    "peer_fallback_level",
    "peer_avg_age_days",
    "peer_sparsity_score",
    "issuer_peer_spread_bps",
    "rating_sector_peer_spread_bps",
    "rating_peer_spread_bps",
    "ex_issuer_peer_spread_bps",
    # Causal anchor & 20-day market regime signals
    "anchor_spread_bps",
    "regime_curve_vol_20d_bps",
    "regime_curve_shift_20d_bps",
    "regime_spread_iqr_20d_bps",
    "regime_aaa_spread_10d_bps",
    "regime_spread_trend_20d_bps",
    "regime_market_spread_5d_bps",
)

COLD_START_MASK_NAN_COLUMNS: tuple[str, ...] = (
    "days_since_last_trade",
    "last_observed_spread_bps",
    "ewma_observed_spread_bps",
    "last_trade_volume_cr",
    "benchmark_shift_since_last_trade_bps",
    "staleness_adjusted_spread_bps",
    "issuer_peer_spread_bps",
)

_LN2 = math.log(2.0)


def tenor_bucket(rem_years: float) -> int:
    """Assign remaining maturity (years) into one of 4 standardized tenor buckets."""
    if rem_years < 2.0:
        return 0
    if rem_years < 5.0:
        return 1
    if rem_years < 10.0:
        return 2
    return 3


def ou_staleness_transform(days_since_last_trade: float | None, kappa: float = OU_KAPPA) -> float:
    """Bounded OU-scaled staleness s_OU(dt) = 1 - exp(-2*kappa*dt/252), 1.0 for cold-start."""
    if days_since_last_trade is None:
        return 1.0
    val = float(days_since_last_trade)
    if math.isnan(val):
        return 1.0
    return 1.0 - math.exp(-2.0 * kappa * max(val, 0.0) / 252.0)


def compute_peer_sparsity(fallback_level: int, peer_count: int) -> float:
    """Compute bounded peer sparsity score in [0, 1] increasing with fallback level and low count."""
    if peer_count <= 0:
        return 1.0
    level_term = max(0, fallback_level - 1) / 4.0
    count_term = 1.0 / (1.0 + peer_count / 5.0)
    return min(1.0, max(0.0, 0.5 * level_term + 0.5 * count_term))


def normalize_trade_record(trade: BondTradeRecord, bond: BondMasterRecord) -> BondTradeRecord:
    """Derive missing clean_price or yield_pct from bond terms; reject invalid/incomplete trades."""
    if trade.trade_date < bond.issue_date or trade.trade_date >= bond.maturity_date:
        raise ValueError(
            f"Observed trade ({trade.trade_date}, {trade.isin}) outside bond life "
            f"[{bond.issue_date}, {bond.maturity_date})"
        )
    if not math.isfinite(float(trade.trade_volume_cr)) or float(trade.trade_volume_cr) <= 0.0:
        raise ValueError(
            f"Observed trade ({trade.trade_date}, {trade.isin}) has invalid trade_volume_cr={trade.trade_volume_cr!r}"
        )
    has_price = trade.clean_price is not None
    has_yield = trade.yield_pct is not None
    if not has_price and not has_yield:
        raise ValueError(
            f"Observed trade ({trade.trade_date}, {trade.isin}) is missing both "
            "clean_price and yield_pct; at least one must be provided"
        )
    if has_price and (not math.isfinite(float(trade.clean_price)) or float(trade.clean_price) <= 0.0):  # type: ignore[arg-type]
        raise ValueError(
            f"Observed trade ({trade.trade_date}, {trade.isin}) has invalid clean_price={trade.clean_price!r}"
        )
    if has_yield and not math.isfinite(float(trade.yield_pct)):  # type: ignore[arg-type]
        raise ValueError(
            f"Observed trade ({trade.trade_date}, {trade.isin}) has non-finite yield_pct={trade.yield_pct!r}"
        )

    if has_price and has_yield:
        return trade

    if not has_yield:
        ytm_pct = yield_from_clean_price(
            settle_date=trade.trade_date,
            issue_date=bond.issue_date,
            maturity_date=bond.maturity_date,
            coupon_pct=bond.coupon_pct,
            coupon_freq=bond.coupon_freq,
            day_count=bond.day_count,
            clean_price=float(trade.clean_price),  # type: ignore[arg-type]
        )
        return replace(trade, yield_pct=ytm_pct)

    clean_px = clean_price_from_yield(
        settle_date=trade.trade_date,
        issue_date=bond.issue_date,
        maturity_date=bond.maturity_date,
        coupon_pct=bond.coupon_pct,
        coupon_freq=bond.coupon_freq,
        day_count=bond.day_count,
        yield_pct=float(trade.yield_pct),  # type: ignore[arg-type]
    )
    return replace(trade, clean_price=clean_px)


def normalize_observed_trades(
    trades: Iterable[BondTradeRecord],
    bond_master: Iterable[BondMasterRecord] | Mapping[str, BondMasterRecord],
) -> list[BondTradeRecord]:
    """Normalize a sequence of observed trades once prior to feature building and temporal splitting."""
    bond_by_isin = (
        bond_master
        if isinstance(bond_master, Mapping)
        else {bond.isin: bond for bond in bond_master}
    )
    normalized: list[BondTradeRecord] = []
    for trade in trades:
        bond = bond_by_isin.get(trade.isin)
        if bond is None:
            raise KeyError(f"Unknown ISIN {trade.isin!r} in bond_master")
        normalized.append(normalize_trade_record(trade, bond))
    return normalized


@dataclass(frozen=True, slots=True)
class _TradeIndex:
    """Compact chronologically sorted NumPy arrays for O(log N) causal slicing."""

    ordinals: np.ndarray
    spreads: np.ndarray
    volumes: np.ndarray
    bench_yields: np.ndarray
    isin_ids: np.ndarray
    issuer_ids: np.ndarray


def _empty_trade_index() -> _TradeIndex:
    return _TradeIndex(
        ordinals=np.empty(0, dtype=np.int64),
        spreads=np.empty(0, dtype=np.float64),
        volumes=np.empty(0, dtype=np.float64),
        bench_yields=np.empty(0, dtype=np.float64),
        isin_ids=np.empty(0, dtype=np.int32),
        issuer_ids=np.empty(0, dtype=np.int32),
    )


def _build_trade_index(rows: list[tuple[int, float, float, float, int, int]]) -> _TradeIndex:
    if not rows:
        return _empty_trade_index()
    rows.sort(key=lambda item: (item[0], item[4]))
    return _TradeIndex(
        ordinals=np.array([r[0] for r in rows], dtype=np.int64),
        spreads=np.array([r[1] for r in rows], dtype=np.float64),
        volumes=np.array([r[2] for r in rows], dtype=np.float64),
        bench_yields=np.array([r[3] for r in rows], dtype=np.float64),
        isin_ids=np.array([r[4] for r in rows], dtype=np.int32),
        issuer_ids=np.array([r[5] for r in rows], dtype=np.int32),
    )


_EMPTY_ORD = np.empty(0, dtype=np.int64)
_EMPTY_SPR = np.empty(0, dtype=np.float64)


def _iqr_sorted(sorted_vals: np.ndarray) -> float:
    n = sorted_vals.size
    if n == 0:
        return float("nan")
    if n == 1:
        return 0.0
    pos25 = 0.25 * (n - 1)
    i25 = int(pos25)
    v25 = float(sorted_vals[i25])
    q25 = v25 + (pos25 - i25) * (float(sorted_vals[i25 + 1 if i25 + 1 < n else i25]) - v25)

    pos75 = 0.75 * (n - 1)
    i75 = int(pos75)
    v75 = float(sorted_vals[i75])
    q75 = v75 + (pos75 - i75) * (float(sorted_vals[i75 + 1 if i75 + 1 < n else i75]) - v75)
    return q75 - q25


def _iqr(values: np.ndarray) -> float:
    n = values.size
    if n == 0:
        return float("nan")
    if n == 1:
        return 0.0
    return _iqr_sorted(np.sort(values, kind="mergesort"))


def _slice_causal_arrays(
    index: _TradeIndex,
    eval_ord: int,
    lookback_days: int,
    exclude_isin_id: int = -1,
    exclude_issuer_id: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice (ordinals, spreads) strictly < eval_ord within lookback_days."""
    if index.ordinals.size == 0:
        return _EMPTY_ORD, _EMPTY_SPR

    hi = int(index.ordinals.searchsorted(eval_ord, side="left"))
    if hi == 0:
        return _EMPTY_ORD, _EMPTY_SPR
    lo = int(index.ordinals.searchsorted(eval_ord - lookback_days, side="left"))
    if hi <= lo:
        return _EMPTY_ORD, _EMPTY_SPR

    ords = index.ordinals[lo:hi]
    spr = index.spreads[lo:hi]

    mask: np.ndarray | None = None
    if exclude_isin_id >= 0:
        mask = index.isin_ids[lo:hi] != exclude_isin_id
    if exclude_issuer_id >= 0:
        iss_mask = index.issuer_ids[lo:hi] != exclude_issuer_id
        mask = iss_mask if mask is None else (mask & iss_mask)

    if mask is not None:
        if not mask.any():
            return _EMPTY_ORD, _EMPTY_SPR
        ords = ords[mask]
        spr = spr[mask]

    return ords, spr


def _stats_from_arrays(
    ords: np.ndarray,
    spr: np.ndarray,
    eval_ord: int,
    half_life_days: float,
) -> tuple[float, float, float, float, int, float]:
    """Compute (w_mean, w_median, w_std, iqr, count, w_avg_age_days) from sliced arrays."""
    count = int(spr.size)
    if count == 0:
        return math.nan, math.nan, math.nan, math.nan, 0, math.nan
    ages = (eval_ord - ords).astype(np.float64)
    if count == 1:
        val = float(spr[0])
        return val, val, 0.0, 0.0, 1, float(ages[0])

    weights = np.exp(-(_LN2 / half_life_days) * ages)
    w_sum = float(weights.sum())
    if w_sum <= 0.0:
        weights = np.ones(count, dtype=np.float64)
        w_sum = float(count)

    w_mean = float(np.dot(weights, spr) / w_sum)
    order = spr.argsort(kind="mergesort")
    sv = spr[order]
    sw = weights[order]
    cum_w = np.cumsum(sw)
    med_idx = int(cum_w.searchsorted(0.5 * cum_w[-1], side="left"))
    w_med = float(sv[med_idx if med_idx < count else count - 1])

    diff = spr - w_mean
    w_var = float(np.dot(weights, diff * diff) / w_sum)
    w_std = math.sqrt(max(w_var, 0.0))
    iqr_val = _iqr_sorted(sv)
    avg_age = float(np.dot(weights, ages) / w_sum)
    return w_mean, w_med, w_std, iqr_val, count, avg_age


def _mean_from_arrays(
    ords: np.ndarray,
    spr: np.ndarray,
    eval_ord: int,
    half_life_days: float,
) -> float:
    """Compute time-decayed weighted mean from already-sliced arrays."""
    count = int(spr.size)
    if count == 0:
        return math.nan
    if count == 1:
        return float(spr[0])
    ages = (eval_ord - ords).astype(np.float64)
    weights = np.exp(-(_LN2 / half_life_days) * ages)
    w_sum = float(weights.sum())
    if w_sum <= 0.0:
        return float(spr.mean())
    return float(np.dot(weights, spr) / w_sum)


def _time_decayed_mean_only(
    index: _TradeIndex,
    eval_ord: int,
    lookback_days: int,
    half_life_days: float,
    exclude_isin_id: int = -1,
    exclude_issuer_id: int = -1,
) -> tuple[float, int]:
    """Fast weighted mean + count strictly < eval_ord without computing median/IQR."""
    ords, spr = _slice_causal_arrays(
        index=index,
        eval_ord=eval_ord,
        lookback_days=lookback_days,
        exclude_isin_id=exclude_isin_id,
        exclude_issuer_id=exclude_issuer_id,
    )
    count = int(spr.size)
    if count == 0:
        return math.nan, 0
    return _mean_from_arrays(ords, spr, eval_ord, half_life_days), count


class FeatureEngine:
    """Strictly causal feature & peer-comparable builder for illiquid corporate bonds."""

    def __init__(self, dataset: BondDataset) -> None:
        self._build_indices(
            yield_curve=dataset.yield_curve,
            bond_master=dataset.bond_master,
            bond_trades=dataset.bond_trades,
        )

    @classmethod
    def from_tables(
        cls,
        yield_curve: Sequence[YieldCurvePoint],
        bond_master: Sequence[BondMasterRecord],
        bond_trades: Sequence[BondTradeRecord],
    ) -> FeatureEngine:
        """Construct FeatureEngine directly from standardized table sequences."""
        return cls(
            BondDataset(
                yield_curve=list(yield_curve),
                bond_master=list(bond_master),
                bond_trades=list(bond_trades),
            )
        )

    def _build_indices(
        self,
        yield_curve: Sequence[YieldCurvePoint],
        bond_master: Sequence[BondMasterRecord],
        bond_trades: Sequence[BondTradeRecord],
    ) -> None:
        curve_by_ord: dict[int, dict[float, float]] = {}
        for pt in yield_curve:
            ord_dt = pt.date.toordinal()
            curve_by_ord.setdefault(ord_dt, {})[float(pt.tenor_years)] = float(pt.benchmark_yield_pct)

        if not curve_by_ord:
            raise ValueError("FeatureEngine requires a non-empty yield_curve")

        sorted_curve_ords = sorted(curve_by_ord.keys())
        self.curve_by_ord: dict[int, dict[float, float]] = curve_by_ord
        self.curve_ordinals: np.ndarray = np.array(sorted_curve_ords, dtype=np.int64)

        curve_10y = np.array(
            [interpolate_curve(curve_by_ord[o], 10.0) for o in sorted_curve_ords],
            dtype=np.float64,
        )
        curve_1y = np.array(
            [interpolate_curve(curve_by_ord[o], 1.0) for o in sorted_curve_ords],
            dtype=np.float64,
        )
        self._curve_10y = curve_10y
        self._curve_1y = curve_1y

        # Precompute 20-trading-day rolling curve vol (bps) and 20-trading-day shift (bps)
        diffs_bps = np.diff(curve_10y, prepend=curve_10y[0]) * 100.0
        n_curve = len(sorted_curve_ords)
        vol_20d = np.zeros(n_curve, dtype=np.float64)
        shift_20d = np.zeros(n_curve, dtype=np.float64)
        for i in range(n_curve):
            start = max(1, i - REGIME_LOOKBACK_DAYS + 1)
            if i >= 1:
                window = diffs_bps[start : i + 1]
                vol_20d[i] = float(np.std(window, ddof=1)) if window.size > 1 else 0.0
            shift_base = max(0, i - REGIME_LOOKBACK_DAYS)
            shift_20d[i] = float((curve_10y[i] - curve_10y[shift_base]) * 100.0)
        self._curve_vol_20d_bps = vol_20d
        self._curve_shift_20d_bps = shift_20d

        self.bond_by_isin: dict[str, BondMasterRecord] = {}
        self._isin_to_id: dict[str, int] = {}
        self._issuer_to_id: dict[str, int] = {}
        for bond in bond_master:
            self.bond_by_isin[bond.isin] = bond
            if bond.isin not in self._isin_to_id:
                self._isin_to_id[bond.isin] = len(self._isin_to_id)
            if bond.issuer not in self._issuer_to_id:
                self._issuer_to_id[bond.issuer] = len(self._issuer_to_id)

        rows_by_isin: dict[str, list[tuple[int, float, float, float, int, int]]] = {}
        rows_by_issuer: dict[str, list[tuple[int, float, float, float, int, int]]] = {}
        rows_by_rst: dict[tuple[str, str, int], list[tuple[int, float, float, float, int, int]]] = {}
        rows_by_rt: dict[tuple[str, int], list[tuple[int, float, float, float, int, int]]] = {}
        rows_by_rs: dict[tuple[str, str], list[tuple[int, float, float, float, int, int]]] = {}
        rows_by_r: dict[str, list[tuple[int, float, float, float, int, int]]] = {}
        rows_by_tier: dict[str, list[tuple[int, float, float, float, int, int]]] = {}
        all_rows: list[tuple[int, float, float, float, int, int]] = []

        for trade in bond_trades:
            bond = self.bond_by_isin.get(trade.isin)
            if bond is None:
                continue
            if trade.yield_pct is None and trade.clean_price is None:
                continue
            if trade.trade_date < bond.issue_date or trade.trade_date >= bond.maturity_date:
                raise ValueError(
                    f"Trade ({trade.trade_date}, {trade.isin}) outside bond life "
                    f"[{bond.issue_date}, {bond.maturity_date})"
                )
            vol_cr = float(trade.trade_volume_cr)
            if not math.isfinite(vol_cr) or vol_cr <= 0.0:
                raise ValueError(
                    f"Trade ({trade.trade_date}, {trade.isin}) has invalid trade_volume_cr={trade.trade_volume_cr!r}"
                )

            trade_ord = trade.trade_date.toordinal()
            curve = self._get_curve_by_ord(trade_ord)
            rem_years = max(0.05, (bond.maturity_date - trade.trade_date).days / 365.25)
            bench_y = interpolate_curve(curve, rem_years)

            if trade.yield_pct is not None:
                ytm_pct = float(trade.yield_pct)
                if not math.isfinite(ytm_pct):
                    raise ValueError(
                        f"Trade ({trade.trade_date}, {trade.isin}) has non-finite yield_pct={trade.yield_pct!r}"
                    )
            else:
                clean_px_val = float(trade.clean_price)  # type: ignore[arg-type]
                if not math.isfinite(clean_px_val) or clean_px_val <= 0.0:
                    raise ValueError(
                        f"Trade ({trade.trade_date}, {trade.isin}) has invalid clean_price={trade.clean_price!r}"
                    )
                ytm_pct = yield_from_clean_price(
                    settle_date=trade.trade_date,
                    issue_date=bond.issue_date,
                    maturity_date=bond.maturity_date,
                    coupon_pct=bond.coupon_pct,
                    coupon_freq=bond.coupon_freq,
                    day_count=bond.day_count,
                    clean_price=clean_px_val,
                )

            spread_bps = (ytm_pct - bench_y) * 100.0
            if not math.isfinite(spread_bps):
                raise ValueError(
                    f"Trade ({trade.trade_date}, {trade.isin}) produced non-finite spread_bps={spread_bps!r}"
                )
            isin_id = self._isin_to_id[bond.isin]
            issuer_id = self._issuer_to_id[bond.issuer]
            t_bucket = tenor_bucket(rem_years)
            tier = RATING_TO_TIER[bond.rating]

            rec = (trade_ord, spread_bps, vol_cr, bench_y, isin_id, issuer_id)
            rows_by_isin.setdefault(bond.isin, []).append(rec)
            rows_by_issuer.setdefault(bond.issuer, []).append(rec)
            rows_by_rst.setdefault((bond.rating, bond.sector, t_bucket), []).append(rec)
            rows_by_rt.setdefault((bond.rating, t_bucket), []).append(rec)
            rows_by_rs.setdefault((bond.rating, bond.sector), []).append(rec)
            rows_by_r.setdefault(bond.rating, []).append(rec)
            rows_by_tier.setdefault(tier, []).append(rec)
            all_rows.append(rec)

        self._idx_by_isin: dict[str, _TradeIndex] = {
            k: _build_trade_index(v) for k, v in rows_by_isin.items()
        }
        self._idx_by_issuer: dict[str, _TradeIndex] = {
            k: _build_trade_index(v) for k, v in rows_by_issuer.items()
        }
        self._idx_by_rst: dict[tuple[str, str, int], _TradeIndex] = {
            k: _build_trade_index(v) for k, v in rows_by_rst.items()
        }
        self._idx_by_rt: dict[tuple[str, int], _TradeIndex] = {
            k: _build_trade_index(v) for k, v in rows_by_rt.items()
        }
        self._idx_by_rs: dict[tuple[str, str], _TradeIndex] = {
            k: _build_trade_index(v) for k, v in rows_by_rs.items()
        }
        self._idx_by_r: dict[str, _TradeIndex] = {
            k: _build_trade_index(v) for k, v in rows_by_r.items()
        }
        self._idx_by_tier: dict[str, _TradeIndex] = {
            k: _build_trade_index(v) for k, v in rows_by_tier.items()
        }
        self._idx_all: _TradeIndex = _build_trade_index(all_rows)
        self._empty_idx: _TradeIndex = _empty_trade_index()
        self._regime_cache: dict[int, tuple[float, float, float, float]] = {}

    def _curve_pos_for_ord(self, eval_ord: int) -> int:
        pos = int(self.curve_ordinals.searchsorted(eval_ord, side="right")) - 1
        if pos < 0:
            raise ValueError(
                f"No benchmark yield curve available on or before {date.fromordinal(eval_ord)}"
            )
        return pos

    def _get_curve_by_ord(self, eval_ord: int) -> dict[float, float]:
        pos = self._curve_pos_for_ord(eval_ord)
        return self.curve_by_ord[int(self.curve_ordinals[pos])]

    def get_curve_for_date(self, eval_date: date) -> dict[float, float]:
        """Return benchmark yield curve on *eval_date* (or latest prior date, never future)."""
        return dict(self._get_curve_by_ord(eval_date.toordinal()))

    def _get_regime_trade_signals(self, eval_ord: int) -> tuple[float, float, float, float]:
        """Compute strictly causal (< eval_ord) 20-day trade regime signals, cached by date."""
        cached = self._regime_cache.get(eval_ord)
        if cached is not None:
            return cached

        all_idx = self._idx_all
        hi = int(all_idx.ordinals.searchsorted(eval_ord, side="left"))
        if hi == 0:
            res = (math.nan, math.nan, 0.0, math.nan)
            self._regime_cache[eval_ord] = res
            return res

        lo_28 = int(all_idx.ordinals.searchsorted(eval_ord - 28, side="left"))
        spread_iqr_20d = _iqr(all_idx.spreads[lo_28:hi])

        aaa_idx = self._idx_by_tier.get("AAA", self._empty_idx)
        aaa_spread_10d, _ = _time_decayed_mean_only(
            aaa_idx,
            eval_ord=eval_ord,
            lookback_days=14,
            half_life_days=5.0,
        )

        # Matched-tier spread trend over recent 7d vs prior [eval_ord-28, eval_ord-7)
        # Comparing only tiers observed in BOTH windows prevents rating mix-shift artifacts.
        recent_vals: list[float] = []
        tier_diffs: list[float] = []
        for tier in ("AAA", "AA", "A", "BBB"):
            t_idx = self._idx_by_tier.get(tier, self._empty_idx)
            if t_idx.ordinals.size == 0:
                continue
            t_hi = int(t_idx.ordinals.searchsorted(eval_ord, side="left"))
            t_7 = int(t_idx.ordinals.searchsorted(eval_ord - 7, side="left"))
            t_28 = int(t_idx.ordinals.searchsorted(eval_ord - 28, side="left"))
            has_recent = t_hi > t_7
            has_prior = t_7 > t_28
            if has_recent:
                recent_mean = float(t_idx.spreads[t_7:t_hi].mean())
                recent_vals.append(recent_mean)
                if has_prior:
                    prior_mean = float(t_idx.spreads[t_28:t_7].mean())
                    tier_diffs.append(recent_mean - prior_mean)

        if recent_vals:
            mkt_5d = float(sum(recent_vals) / len(recent_vals))
        else:
            mkt_5d, _ = _time_decayed_mean_only(
                all_idx,
                eval_ord=eval_ord,
                lookback_days=14,
                half_life_days=5.0,
            )

        trend_20d = float(sum(tier_diffs) / len(tier_diffs)) if tier_diffs else 0.0

        res = (spread_iqr_20d, aaa_spread_10d, trend_20d, mkt_5d)
        self._regime_cache[eval_ord] = res
        return res

    def _rating_or_market_mean(
        self,
        rating: str,
        cutoff_ord_exclusive: int,
        exclude_isin_id: int,
        exclude_issuer_id: int = -1,
    ) -> float:
        r_idx = self._idx_by_r.get(rating, self._empty_idx)
        val, cnt = _time_decayed_mean_only(
            r_idx,
            eval_ord=cutoff_ord_exclusive,
            lookback_days=PEER_LOOKBACK_DAYS,
            half_life_days=PEER_HALF_LIFE_DAYS,
            exclude_isin_id=exclude_isin_id,
            exclude_issuer_id=exclude_issuer_id,
        )
        if cnt > 0 and math.isfinite(val):
            return val
        m_val, m_cnt = _time_decayed_mean_only(
            self._idx_all,
            eval_ord=cutoff_ord_exclusive,
            lookback_days=PEER_LOOKBACK_DAYS,
            half_life_days=PEER_HALF_LIFE_DAYS,
            exclude_isin_id=exclude_isin_id,
            exclude_issuer_id=exclude_issuer_id,
        )
        return m_val if m_cnt > 0 else math.nan

    def _compute_peer_hierarchy(
        self,
        bond: BondMasterRecord,
        t_bucket: int,
        eval_ord: int,
        target_isin_id: int,
    ) -> tuple[float, float, float, float, int, int, float, float, float, float, float, float]:
        """Run 5-level time-decayed peer fallback strictly < eval_ord (lazy stats evaluation)."""
        empty = self._empty_idx
        issuer_idx = self._idx_by_issuer.get(bond.issuer, empty)
        rst_idx = self._idx_by_rst.get((bond.rating, bond.sector, t_bucket), empty)
        rt_idx = self._idx_by_rt.get((bond.rating, t_bucket), empty)
        rs_idx = self._idx_by_rs.get((bond.rating, bond.sector), empty)
        r_idx = self._idx_by_r.get(bond.rating, empty)
        all_idx = self._idx_all

        # Level 1: same issuer (excluding target ISIN)
        l1_ords, l1_spr = _slice_causal_arrays(
            issuer_idx,
            eval_ord=eval_ord,
            lookback_days=PEER_LOOKBACK_DAYS,
            exclude_isin_id=target_isin_id,
        )
        issuer_peer_spread = (
            _mean_from_arrays(l1_ords, l1_spr, eval_ord, PEER_HALF_LIFE_DAYS)
            if l1_spr.size > 0
            else math.nan
        )

        chosen_ords: np.ndarray | None = None
        chosen_spr: np.ndarray | None = None
        fallback_level = 6

        l2_pair: tuple[np.ndarray, np.ndarray] | None = None
        l3_pair: tuple[np.ndarray, np.ndarray] | None = None
        l4_pair: tuple[np.ndarray, np.ndarray] | None = None
        l5_pair: tuple[np.ndarray, np.ndarray] | None = None

        if l1_spr.size >= 1:
            chosen_ords, chosen_spr = l1_ords, l1_spr
            fallback_level = 1
        else:
            l2_pair = _slice_causal_arrays(
                rst_idx, eval_ord, PEER_LOOKBACK_DAYS, exclude_isin_id=target_isin_id
            )
            if l2_pair[1].size >= 3:
                chosen_ords, chosen_spr = l2_pair
                fallback_level = 2
            else:
                l3_pair = _slice_causal_arrays(
                    rt_idx, eval_ord, PEER_LOOKBACK_DAYS, exclude_isin_id=target_isin_id
                )
                if l3_pair[1].size >= 3:
                    chosen_ords, chosen_spr = l3_pair
                    fallback_level = 3
                else:
                    l4_pair = _slice_causal_arrays(
                        r_idx, eval_ord, PEER_LOOKBACK_DAYS, exclude_isin_id=target_isin_id
                    )
                    if l4_pair[1].size >= 3:
                        chosen_ords, chosen_spr = l4_pair
                        fallback_level = 4
                    else:
                        l5_pair = _slice_causal_arrays(
                            all_idx, eval_ord, PEER_LOOKBACK_DAYS, exclude_isin_id=target_isin_id
                        )
                        chosen_ords, chosen_spr = l5_pair
                        fallback_level = 5 if l5_pair[1].size >= 1 else 6

        peer_mean, peer_med, peer_std, peer_iqr, peer_count, peer_age = _stats_from_arrays(
            chosen_ords, chosen_spr, eval_ord, PEER_HALF_LIFE_DAYS
        )
        sparsity = compute_peer_sparsity(fallback_level=fallback_level, peer_count=peer_count)

        # Dedicated ex-issuer rating & rating-sector references (prevents same-issuer
        # contamination when simulating unseen cold-start issuers during augmentation)
        target_issuer_id = self._issuer_to_id.get(bond.issuer, -1)
        r_ex_mean, r_ex_cnt = _time_decayed_mean_only(
            r_idx,
            eval_ord=eval_ord,
            lookback_days=PEER_LOOKBACK_DAYS,
            half_life_days=PEER_HALF_LIFE_DAYS,
            exclude_isin_id=target_isin_id,
            exclude_issuer_id=target_issuer_id,
        )
        if r_ex_cnt > 0 and math.isfinite(r_ex_mean):
            rating_peer = r_ex_mean
        else:
            m_ex_mean, m_ex_cnt = _time_decayed_mean_only(
                all_idx,
                eval_ord=eval_ord,
                lookback_days=PEER_LOOKBACK_DAYS,
                half_life_days=PEER_HALF_LIFE_DAYS,
                exclude_isin_id=target_isin_id,
                exclude_issuer_id=target_issuer_id,
            )
            rating_peer = m_ex_mean if m_ex_cnt > 0 else math.nan

        rs_mean, rs_cnt = _time_decayed_mean_only(
            rs_idx,
            eval_ord=eval_ord,
            lookback_days=PEER_LOOKBACK_DAYS,
            half_life_days=PEER_HALF_LIFE_DAYS,
            exclude_isin_id=target_isin_id,
            exclude_issuer_id=target_issuer_id,
        )
        rs_peer = rs_mean if rs_cnt > 0 else rating_peer

        # Strictly ex-issuer peer spread (never falls back to same-issuer trades)
        if l1_spr.size == 0 and fallback_level >= 2:
            ex_issuer_peer = peer_mean if math.isfinite(peer_mean) else rating_peer
        else:
            ex_issuer_peer = math.nan
            for idx_obj, min_req in ((rst_idx, 3), (rt_idx, 3), (r_idx, 3), (all_idx, 1)):
                cand_mean, cand_cnt = _time_decayed_mean_only(
                    idx_obj,
                    eval_ord=eval_ord,
                    lookback_days=PEER_LOOKBACK_DAYS,
                    half_life_days=PEER_HALF_LIFE_DAYS,
                    exclude_isin_id=target_isin_id,
                    exclude_issuer_id=target_issuer_id,
                )
                if cand_cnt >= min_req and math.isfinite(cand_mean):
                    ex_issuer_peer = cand_mean
                    break

        return (
            peer_mean,
            peer_med,
            peer_std,
            peer_iqr,
            peer_count,
            fallback_level,
            peer_age,
            sparsity,
            issuer_peer_spread,
            rs_peer,
            rating_peer,
            ex_issuer_peer,
        )

    def build_features_single(
        self,
        bond: BondMasterRecord,
        eval_date: date,
        curve_for_date: Mapping[float, float] | None = None,
    ) -> dict[str, float]:
        """Compute strictly causal feature dictionary for a single (eval_date, bond) request."""
        if eval_date < bond.issue_date:
            raise ValueError(
                f"eval_date ({eval_date}) must be >= issue_date ({bond.issue_date}) for {bond.isin}"
            )
        if eval_date >= bond.maturity_date:
            raise ValueError(
                f"eval_date ({eval_date}) must be < maturity_date ({bond.maturity_date}) for {bond.isin}"
            )
        if bond.rating not in RATING_TO_ORDINAL:
            raise ValueError(f"Unsupported rating {bond.rating!r}; expected one of {VALID_RATINGS}")
        if bond.sector not in SECTOR_TO_CODE:
            raise ValueError(f"Unsupported sector {bond.sector!r}; expected one of {VALID_SECTORS}")
        if bond.day_count not in DAY_COUNT_TO_CODE:
            raise ValueError(f"Unsupported day_count {bond.day_count!r}; expected one of {VALID_DAY_COUNTS}")
        if bond.seniority not in VALID_SENIORITIES:
            raise ValueError(f"Unsupported seniority {bond.seniority!r}; expected one of {VALID_SENIORITIES}")
        issue_size_f = float(bond.issue_size_cr)
        if not math.isfinite(issue_size_f) or issue_size_f <= 0.0:
            raise ValueError(f"issue_size_cr must be finite and positive, got {bond.issue_size_cr!r}")

        eval_ord = eval_date.toordinal()
        curve_pos = self._curve_pos_for_ord(eval_ord)
        if curve_for_date is None:
            curve = self.curve_by_ord[int(self.curve_ordinals[curve_pos])]
            y10 = float(self._curve_10y[curve_pos])
            y1 = float(self._curve_1y[curve_pos])
        else:
            curve = curve_for_date
            y10 = interpolate_curve(curve, 10.0)
            y1 = interpolate_curve(curve, 1.0)

        rem_years = max(0.05, (bond.maturity_date - eval_date).days / 365.25)
        t_bucket = tenor_bucket(rem_years)
        bond_age_years = max(0.0, (eval_date - bond.issue_date).days / 365.25)
        bench_y = interpolate_curve(curve, rem_years)
        slope_bps = (y10 - y1) * 100.0

        params = _bond_schedule_params(
            settle_date=eval_date,
            issue_date=bond.issue_date,
            maturity_date=bond.maturity_date,
            coupon_pct=bond.coupon_pct,
            coupon_freq=bond.coupon_freq,
            day_count=bond.day_count,
        )
        _, _, _, _, bench_dur, bench_conv, _ = _price_and_sensitivities_from_schedule(
            params,
            bond.coupon_freq,
            bench_y,
            face_value=bond.face_value,
        )

        target_isin_id = self._isin_to_id.get(bond.isin, -1)
        target_issuer_id = self._issuer_to_id.get(bond.issuer, -1)
        isin_idx = self._idx_by_isin.get(bond.isin, self._empty_idx)

        # Strictly causal own trade history: trade_date < eval_date
        own_hi = int(isin_idx.ordinals.searchsorted(eval_ord, side="left"))
        if own_hi == 0:
            days_since_last = math.nan
            is_cold_start = 1.0
            ou_stale = 1.0
            count_30d = 0.0
            count_90d = 0.0
            last_spread = math.nan
            ewma_spread = math.nan
            last_vol = math.nan
            bench_shift_bps = math.nan
            peer_shift_bps = 0.0
            stale_adj_spread = math.nan
        else:
            last_pos = own_hi - 1
            last_ord = int(isin_idx.ordinals[last_pos])
            days_since_last = float(eval_ord - last_ord)
            is_cold_start = 0.0
            ou_stale = ou_staleness_transform(days_since_last)

            lo_30 = int(isin_idx.ordinals.searchsorted(eval_ord - 30, side="left"))
            lo_90 = int(isin_idx.ordinals.searchsorted(eval_ord - 90, side="left"))
            count_30d = float(own_hi - lo_30)
            count_90d = float(own_hi - lo_90)

            last_spread = float(isin_idx.spreads[last_pos])
            last_vol = float(isin_idx.volumes[last_pos])
            last_bench_y = float(isin_idx.bench_yields[last_pos])
            bench_shift_bps = (bench_y - last_bench_y) * 100.0

            ewma_val, ewma_cnt = _time_decayed_mean_only(
                isin_idx,
                eval_ord=eval_ord,
                lookback_days=180,
                half_life_days=14.0,
            )
            ewma_spread = ewma_val if ewma_cnt > 0 else last_spread

            # Peer spread shift between last_ord (<= last_ord) and < eval_ord
            cur_r_peer = self._rating_or_market_mean(
                bond.rating,
                cutoff_ord_exclusive=eval_ord,
                exclude_isin_id=target_isin_id,
                exclude_issuer_id=target_issuer_id,
            )
            prev_r_peer = self._rating_or_market_mean(
                bond.rating,
                cutoff_ord_exclusive=last_ord + 1,
                exclude_isin_id=target_isin_id,
                exclude_issuer_id=target_issuer_id,
            )
            if math.isfinite(cur_r_peer) and math.isfinite(prev_r_peer):
                peer_shift_bps = cur_r_peer - prev_r_peer
            else:
                peer_shift_bps = 0.0
            stale_adj_spread = last_spread + peer_shift_bps

        (
            peer_mean,
            peer_med,
            peer_std,
            peer_iqr,
            peer_count,
            fallback_level,
            peer_age,
            sparsity,
            issuer_peer,
            rs_peer,
            rating_peer,
            ex_issuer_peer,
        ) = self._compute_peer_hierarchy(
            bond=bond,
            t_bucket=t_bucket,
            eval_ord=eval_ord,
            target_isin_id=target_isin_id,
        )

        # Causal anchor blend
        if is_cold_start == 0.0 and math.isfinite(stale_adj_spread):
            if math.isfinite(peer_mean):
                anchor = (1.0 - ou_stale) * stale_adj_spread + ou_stale * peer_mean
            else:
                anchor = stale_adj_spread
        else:
            anchor = peer_mean if math.isfinite(peer_mean) else rating_peer

        curve_vol_20d = float(self._curve_vol_20d_bps[curve_pos])
        curve_shift_20d = float(self._curve_shift_20d_bps[curve_pos])
        spread_iqr_20d, aaa_spread_10d, spread_trend_20d, mkt_spread_5d = (
            self._get_regime_trade_signals(eval_ord)
        )

        return {
            "rating_ordinal": RATING_TO_ORDINAL[bond.rating],
            "tier_ordinal": TIER_TO_ORDINAL[RATING_TO_TIER[bond.rating]],
            "sector_code": SECTOR_TO_CODE[bond.sector],
            "coupon_pct": float(bond.coupon_pct),
            "coupon_freq": float(bond.coupon_freq),
            "is_zero_coupon": 1.0 if (bond.coupon_freq == 0 or bond.coupon_pct == 0.0) else 0.0,
            "day_count_code": DAY_COUNT_TO_CODE[bond.day_count],
            "seniority_subordinated": 1.0 if bond.seniority == "Subordinated" else 0.0,
            "log_issue_size_cr": math.log(max(float(bond.issue_size_cr), 1.0)),
            "rem_years": rem_years,
            "tenor_bucket": float(t_bucket),
            "bond_age_years": bond_age_years,
            "benchmark_yield_pct": bench_y,
            "benchmark_slope_10y_1y_bps": slope_bps,
            "benchmark_duration": bench_dur,
            "benchmark_convexity": bench_conv,
            "days_since_last_trade": days_since_last,
            "is_cold_start": is_cold_start,
            "ou_staleness": ou_stale,
            "trade_count_30d": count_30d,
            "trade_count_90d": count_90d,
            "last_observed_spread_bps": last_spread,
            "ewma_observed_spread_bps": ewma_spread,
            "last_trade_volume_cr": last_vol,
            "benchmark_shift_since_last_trade_bps": bench_shift_bps,
            "peer_shift_since_last_trade_bps": peer_shift_bps,
            "staleness_adjusted_spread_bps": stale_adj_spread,
            "peer_spread_bps": peer_mean,
            "peer_spread_median_bps": peer_med,
            "peer_spread_std_bps": peer_std,
            "peer_spread_iqr_bps": peer_iqr,
            "peer_count": float(peer_count),
            "peer_fallback_level": float(fallback_level),
            "peer_avg_age_days": peer_age,
            "peer_sparsity_score": sparsity,
            "issuer_peer_spread_bps": issuer_peer,
            "rating_sector_peer_spread_bps": rs_peer,
            "rating_peer_spread_bps": rating_peer,
            "ex_issuer_peer_spread_bps": ex_issuer_peer,
            "anchor_spread_bps": anchor,
            "regime_curve_vol_20d_bps": curve_vol_20d,
            "regime_curve_shift_20d_bps": curve_shift_20d,
            "regime_spread_iqr_20d_bps": spread_iqr_20d,
            "regime_aaa_spread_10d_bps": aaa_spread_10d,
            "regime_spread_trend_20d_bps": spread_trend_20d,
            "regime_market_spread_5d_bps": mkt_spread_5d,
        }

    def build_features_batch(
        self,
        requests: Sequence[tuple[date, BondMasterRecord]],
    ) -> pd.DataFrame:
        """Build ordered float64 DataFrame with columns FEATURE_COLUMNS."""
        if not requests:
            return pd.DataFrame(columns=list(FEATURE_COLUMNS), dtype=np.float64)
        rows = [self.build_features_single(bond=bond, eval_date=dt) for dt, bond in requests]
        return pd.DataFrame(rows, columns=list(FEATURE_COLUMNS), dtype=np.float64)

    def compute_observed_targets(
        self,
        trades: Iterable[BondTradeRecord],
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        """Featurize observed trades and return (X, spread_bps, yield_pct, clean_price)."""
        requests: list[tuple[date, BondMasterRecord]] = []
        spreads: list[float] = []
        yields: list[float] = []
        prices: list[float] = []

        for trade in trades:
            bond = self.bond_by_isin.get(trade.isin)
            if bond is None:
                raise KeyError(f"Unknown ISIN {trade.isin!r} in bond_master")
            norm_trade = normalize_trade_record(trade, bond)
            curve = self._get_curve_by_ord(norm_trade.trade_date.toordinal())
            rem_years = max(0.05, (bond.maturity_date - norm_trade.trade_date).days / 365.25)
            bench_y = interpolate_curve(curve, rem_years)
            ytm_pct = float(norm_trade.yield_pct)  # type: ignore[arg-type]
            clean_px = float(norm_trade.clean_price)  # type: ignore[arg-type]
            spread_bps = (ytm_pct - bench_y) * 100.0
            requests.append((norm_trade.trade_date, bond))
            spreads.append(spread_bps)
            yields.append(ytm_pct)
            prices.append(clean_px)

        X = self.build_features_batch(requests)
        return (
            X,
            np.asarray(spreads, dtype=np.float64),
            np.asarray(yields, dtype=np.float64),
            np.asarray(prices, dtype=np.float64),
        )

    def compute_ground_truth_targets(
        self,
        records: Iterable[GroundTruthRecord],
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        """Featurize latent ground-truth evaluation rows and return (X, spread_bps, yield_pct, clean_price)."""
        requests: list[tuple[date, BondMasterRecord]] = []
        spreads: list[float] = []
        yields: list[float] = []
        prices: list[float] = []

        for rec in records:
            bond = self.bond_by_isin.get(rec.isin)
            if bond is None:
                raise KeyError(f"Unknown ISIN {rec.isin!r} in bond_master")
            requests.append((rec.eval_date, bond))
            spreads.append(float(rec.true_spread_bps))
            yields.append(float(rec.true_yield_pct))
            prices.append(float(rec.true_clean_price))

        X = self.build_features_batch(requests)
        return (
            X,
            np.asarray(spreads, dtype=np.float64),
            np.asarray(yields, dtype=np.float64),
            np.asarray(prices, dtype=np.float64),
        )

    @staticmethod
    def mask_to_cold_start(features_df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of *features_df* masked to simulate zero-history cold-start bonds."""
        out = features_df.copy()
        for col in COLD_START_MASK_NAN_COLUMNS:
            if col in out.columns:
                out[col] = np.nan

        if "is_cold_start" in out.columns:
            out["is_cold_start"] = 1.0
        if "ou_staleness" in out.columns:
            out["ou_staleness"] = 1.0
        if "trade_count_30d" in out.columns:
            out["trade_count_30d"] = 0.0
        if "trade_count_90d" in out.columns:
            out["trade_count_90d"] = 0.0
        if "peer_shift_since_last_trade_bps" in out.columns:
            out["peer_shift_since_last_trade_bps"] = 0.0

        if "peer_fallback_level" in out.columns and "ex_issuer_peer_spread_bps" in out.columns:
            was_l1 = out["peer_fallback_level"].to_numpy(dtype=np.float64) < 2.0
            ex_iss = out["ex_issuer_peer_spread_bps"].to_numpy(dtype=np.float64)
            has_ex = np.isfinite(ex_iss)
            if np.any(was_l1):
                peer_spr = out["peer_spread_bps"].to_numpy(dtype=np.float64).copy()
                peer_med = out["peer_spread_median_bps"].to_numpy(dtype=np.float64).copy()
                fb_lvl = out["peer_fallback_level"].to_numpy(dtype=np.float64).copy()
                p_cnt = out["peer_count"].to_numpy(dtype=np.float64).copy()

                peer_spr[was_l1] = ex_iss[was_l1]
                peer_med[was_l1] = ex_iss[was_l1]
                fb_lvl[was_l1] = np.where(has_ex[was_l1], 3.0, 6.0)
                p_cnt[was_l1] = np.where(has_ex[was_l1], 3.0, 0.0)

                out["peer_spread_bps"] = peer_spr
                out["peer_spread_median_bps"] = peer_med
                out["peer_fallback_level"] = fb_lvl
                out["peer_count"] = p_cnt

                # Clear stale same-issuer L1 dispersion & age columns so masked rows stay coherent
                for stale_l1_col in ("peer_spread_std_bps", "peer_spread_iqr_bps", "peer_avg_age_days"):
                    if stale_l1_col in out.columns:
                        vals_col = out[stale_l1_col].to_numpy(dtype=np.float64).copy()
                        vals_col[was_l1] = np.nan
                        out[stale_l1_col] = vals_col

                # Vectorized compute_peer_sparsity
                lvl_term = np.maximum(0.0, fb_lvl - 1.0) / 4.0
                cnt_term = 1.0 / (1.0 + p_cnt / 5.0)
                sparsity = np.where(
                    p_cnt <= 0.0,
                    1.0,
                    np.clip(0.5 * lvl_term + 0.5 * cnt_term, 0.0, 1.0),
                )
                out["peer_sparsity_score"] = sparsity

        if "anchor_spread_bps" in out.columns and "peer_spread_bps" in out.columns:
            p_spr = out["peer_spread_bps"].to_numpy(dtype=np.float64)
            r_spr = (
                out["rating_peer_spread_bps"].to_numpy(dtype=np.float64)
                if "rating_peer_spread_bps" in out.columns
                else np.full(len(out), np.nan, dtype=np.float64)
            )
            out["anchor_spread_bps"] = np.where(np.isfinite(p_spr), p_spr, r_spr)

        return out
