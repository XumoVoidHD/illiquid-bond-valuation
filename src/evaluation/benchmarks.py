"""Walk-forward temporal evaluation, proper scoring rules, and latency benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.data.schema import (
    RATING_TO_TIER,
    BondDataset,
    BondMasterRecord,
    YieldCurvePoint,
)
from src.features.peers import FeatureEngine, normalize_observed_trades
from src.models.calibration import StandardCQR, WeightedCQR
from src.models.quantile_model import QUANTILES, QuantileSpreadModel
from src.pricing.pricing import add_months, price_spread_distribution

_QUANTILE_ARRAY = np.asarray(QUANTILES, dtype=np.float64)


@dataclass(frozen=True)
class TemporalSplit:
    """Strict walk-forward temporal split boundaries."""

    min_date: date
    max_date: date
    train_end: date
    calib_end: date
    stress_start: date

    def to_dict(self) -> dict[str, str]:
        """Serialize split dates as ISO-8601 strings."""
        return {
            "min_date": self.min_date.isoformat(),
            "max_date": self.max_date.isoformat(),
            "train_end": self.train_end.isoformat(),
            "calib_end": self.calib_end.isoformat(),
            "stress_start": self.stress_start.isoformat(),
        }


def compute_temporal_split_dates(
    yield_curve: Sequence[YieldCurvePoint],
    train_months: int = 14,
    calib_months: int = 4,
    stress_trading_days: int = 65,
) -> TemporalSplit:
    """Compute strict Train (< train_end), Calib [train_end, calib_end), and Test (>= calib_end)."""
    unique_dates = sorted({pt.date for pt in yield_curve})
    if not unique_dates:
        raise ValueError("Cannot compute temporal split from an empty yield_curve")
    min_dt = unique_dates[0]
    max_dt = unique_dates[-1]
    anchor = date(min_dt.year, min_dt.month, 1)
    train_end = add_months(anchor, train_months)
    calib_end = add_months(anchor, train_months + calib_months)
    stress_idx = max(0, len(unique_dates) - stress_trading_days)
    stress_start = unique_dates[stress_idx]
    return TemporalSplit(
        min_date=min_dt,
        max_date=max_dt,
        train_end=train_end,
        calib_end=calib_end,
        stress_start=stress_start,
    )


def _validate_matching_1d(*named_arrays: tuple[str, np.ndarray]) -> None:
    expected_len: int | None = None
    for name, arr in named_arrays:
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
        if expected_len is None:
            expected_len = arr.shape[0]
        elif arr.shape[0] != expected_len:
            raise ValueError(
                f"Mismatched 1D lengths: {name} has length {arr.shape[0]}, expected {expected_len}"
            )


def compute_picp(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Prediction Interval Coverage Probability (fraction inside [lower, upper])."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    _validate_matching_1d(("y_true", y), ("lower", lo), ("upper", hi))
    if y.size == 0:
        return float("nan")
    return float(np.mean((y >= lo) & (y <= hi)))


def compute_sharpness(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean prediction interval width (upper - lower)."""
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    _validate_matching_1d(("lower", lo), ("upper", hi))
    if lo.size == 0:
        return float("nan")
    return float(np.mean(hi - lo))


def compute_winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Mean Winkler interval score for nominal miscoverage *alpha*."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    _validate_matching_1d(("y_true", y), ("lower", lo), ("upper", hi))
    if y.size == 0:
        return float("nan")
    width = hi - lo
    penalty = (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
    return float(np.mean(width + penalty))


def compute_pinball_loss(
    y_true: np.ndarray,
    y_pred_q: np.ndarray,
    quantile: float,
) -> float:
    """Mean pinball (check) loss for quantile *quantile* in (0, 1)."""
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must lie in (0, 1), got {quantile}")
    y = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred_q, dtype=np.float64)
    _validate_matching_1d(("y_true", y), ("y_pred_q", pred))
    if y.size == 0:
        return float("nan")
    diff = y - pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def compute_point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and mean signed bias (pred - true)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    _validate_matching_1d(("y_true", y), ("y_pred", p))
    if y.size == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "bias": float("nan")}
    err = p - y
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "bias": float(np.mean(err)),
    }


def evaluate_predictions(
    y_spread: np.ndarray,
    y_price: np.ndarray,
    pred_spread_q: np.ndarray,
    pred_price_q: np.ndarray,
) -> dict[str, Any]:
    """Compute spread & price point accuracy, PICP, sharpness, Winkler, and pinball loss."""
    y_s = np.asarray(y_spread, dtype=np.float64)
    y_p = np.asarray(y_price, dtype=np.float64)
    sq = np.asarray(pred_spread_q, dtype=np.float64)
    pq = np.asarray(pred_price_q, dtype=np.float64)
    _validate_matching_1d(("y_spread", y_s), ("y_price", y_p))
    n = int(y_s.size)
    expected_q_shape = (n, len(QUANTILES))
    if sq.shape != expected_q_shape:
        raise ValueError(f"pred_spread_q must have shape {expected_q_shape}, got {sq.shape}")
    if pq.shape != expected_q_shape:
        raise ValueError(f"pred_price_q must have shape {expected_q_shape}, got {pq.shape}")
    if n == 0:
        return {"count": 0}

    s_pt = compute_point_metrics(y_s, sq[:, 4])
    p_pt = compute_point_metrics(y_p, pq[:, 4])

    pinball_by_q = {
        f"{q:g}": compute_pinball_loss(y_s, sq[:, idx], q)
        for idx, q in enumerate(QUANTILES)
    }

    return {
        "count": n,
        "spread_mae_bps": s_pt["mae"],
        "spread_rmse_bps": s_pt["rmse"],
        "spread_bias_bps": s_pt["bias"],
        "price_mae_pct_par": p_pt["mae"],
        "price_rmse_pct_par": p_pt["rmse"],
        "price_bias_pct_par": p_pt["bias"],
        "picp_50": compute_picp(y_s, sq[:, 3], sq[:, 5]),
        "picp_80": compute_picp(y_s, sq[:, 2], sq[:, 6]),
        "picp_90": compute_picp(y_s, sq[:, 1], sq[:, 7]),
        "picp_95": compute_picp(y_s, sq[:, 0], sq[:, 8]),
        "price_picp_90": compute_picp(y_p, pq[:, 1], pq[:, 7]),
        "sharpness_50_bps": compute_sharpness(sq[:, 3], sq[:, 5]),
        "sharpness_80_bps": compute_sharpness(sq[:, 2], sq[:, 6]),
        "sharpness_90_bps": compute_sharpness(sq[:, 1], sq[:, 7]),
        "sharpness_95_bps": compute_sharpness(sq[:, 0], sq[:, 8]),
        "sharpness_90_pct_par": compute_sharpness(pq[:, 1], pq[:, 7]),
        "winkler_90_bps": compute_winkler_score(y_s, sq[:, 1], sq[:, 7], alpha=0.10),
        "winkler_90_pct_par": compute_winkler_score(y_p, pq[:, 1], pq[:, 7], alpha=0.10),
        "mean_pinball_loss_bps": float(np.mean(list(pinball_by_q.values()))),
        "pinball_loss_by_quantile": pinball_by_q,
    }


def _map_spread_quantiles_to_clean_prices(
    bonds: Sequence[BondMasterRecord],
    eval_dates: Sequence[date],
    bench_yields: np.ndarray,
    spread_q_matrix: np.ndarray,
) -> np.ndarray:
    """Convert (n, 9) spread quantiles (bps) into ascending (n, 9) clean price quantiles."""
    n = len(bonds)
    out = np.empty((n, len(QUANTILES)), dtype=np.float64)
    for i in range(n):
        row = spread_q_matrix[i]
        spread_dict = {q: float(row[j]) for j, q in enumerate(QUANTILES)}
        res = price_spread_distribution(
            bond=bonds[i],
            eval_date=eval_dates[i],
            benchmark_yield_pct=float(bench_yields[i]),
            spread_quantiles_bps=spread_dict,
        )
        cp = res.clean_price_quantiles
        for j, q in enumerate(QUANTILES):
            out[i, j] = cp[q]
    return out


def _evaluate_with_slices(
    y_spread: np.ndarray,
    y_price: np.ndarray,
    pred_spread_q: np.ndarray,
    pred_price_q: np.ndarray,
    X_df: pd.DataFrame,
    bonds: Sequence[BondMasterRecord],
    eval_dates: Sequence[date],
    stress_start: date,
) -> dict[str, Any]:
    overall = evaluate_predictions(y_spread, y_price, pred_spread_q, pred_price_q)
    if y_spread.size == 0:
        return {
            "overall": overall,
            "by_staleness": {},
            "by_regime": {},
            "by_rating_tier": {},
        }

    is_cold = X_df["is_cold_start"].to_numpy(dtype=np.float64) > 0.5
    days_stale = X_df["days_since_last_trade"].to_numpy(dtype=np.float64)
    staleness_masks = {
        "fresh_1_5d": (~is_cold) & np.isfinite(days_stale) & (days_stale <= 5.0),
        "moderate_6_30d": (~is_cold) & np.isfinite(days_stale) & (days_stale > 5.0) & (days_stale <= 30.0),
        "stale_31_plus_d": (~is_cold) & np.isfinite(days_stale) & (days_stale > 30.0),
        "cold_start": is_cold,
    }
    by_staleness = {
        name: evaluate_predictions(y_spread[m], y_price[m], pred_spread_q[m], pred_price_q[m])
        for name, m in staleness_masks.items()
    }

    date_arr = np.array([d.toordinal() for d in eval_dates], dtype=np.int64)
    stress_ord = stress_start.toordinal()
    regime_masks = {
        "normal": date_arr < stress_ord,
        "stress": date_arr >= stress_ord,
    }
    by_regime = {
        name: evaluate_predictions(y_spread[m], y_price[m], pred_spread_q[m], pred_price_q[m])
        for name, m in regime_masks.items()
    }

    tiers = np.array([RATING_TO_TIER[b.rating] for b in bonds])
    by_rating_tier = {
        tier: evaluate_predictions(
            y_spread[tiers == tier],
            y_price[tiers == tier],
            pred_spread_q[tiers == tier],
            pred_price_q[tiers == tier],
        )
        for tier in ("AAA", "AA", "A", "BBB")
    }

    return {
        "overall": overall,
        "by_staleness": by_staleness,
        "by_regime": by_regime,
        "by_rating_tier": by_rating_tier,
    }


def run_walk_forward_benchmark(
    dataset: BondDataset,
    random_state: int = 42,
    decay_gamma: float = 0.96,
    benchmark_iters: int = 500,
) -> dict[str, Any]:
    """Run strict walk-forward training, conformal calibration, evaluation, and latency profiling."""
    e2e_start = time.perf_counter()

    init_t0 = time.perf_counter()
    normalized_trades = sorted(
        normalize_observed_trades(dataset.bond_trades, dataset.bond_master),
        key=lambda t: (t.trade_date, t.isin),
    )
    normalized_dataset = BondDataset(
        yield_curve=dataset.yield_curve,
        bond_master=dataset.bond_master,
        bond_trades=normalized_trades,
        ground_truth_unobserved=dataset.ground_truth_unobserved,
    )
    engine = FeatureEngine(normalized_dataset)
    feature_init_seconds = time.perf_counter() - init_t0

    split = compute_temporal_split_dates(normalized_dataset.yield_curve)

    train_trades = [t for t in normalized_trades if t.trade_date < split.train_end]
    calib_trades = [
        t for t in normalized_trades if split.train_end <= t.trade_date < split.calib_end
    ]
    obs_test_trades = [t for t in normalized_trades if t.trade_date >= split.calib_end]
    unobs_test_records = [
        r for r in normalized_dataset.ground_truth_unobserved if r.eval_date >= split.calib_end
    ]

    if not train_trades:
        raise ValueError(f"No training trades before {split.train_end}")
    if not calib_trades:
        raise ValueError(f"No calibration trades in [{split.train_end}, {split.calib_end})")
    if not obs_test_trades:
        raise ValueError(f"No observed test trades on/after {split.calib_end}")

    X_train, y_train_spr, _, _ = engine.compute_observed_targets(train_trades)
    X_calib, y_calib_spr, _, _ = engine.compute_observed_targets(calib_trades)
    X_obs, y_obs_spr, _, y_obs_px = engine.compute_observed_targets(obs_test_trades)

    has_unobs = len(unobs_test_records) > 0
    if has_unobs:
        X_unobs, y_unobs_spr, _, y_unobs_px = engine.compute_ground_truth_targets(
            unobs_test_records
        )
    else:
        X_unobs = pd.DataFrame(columns=list(X_obs.columns), dtype=np.float64)
        y_unobs_spr = np.empty(0, dtype=np.float64)
        y_unobs_px = np.empty(0, dtype=np.float64)

    # Train base 9-quantile LightGBM strictly on M1-14
    train_t0 = time.perf_counter()
    model = QuantileSpreadModel(random_state=random_state).fit(X_train, y_train_spr)
    train_seconds = time.perf_counter() - train_t0

    pred_t0 = time.perf_counter()
    q_calib_raw = model.predict_quantiles(X_calib)
    q_obs_raw = model.predict_quantiles(X_obs)
    q_unobs_raw = model.predict_quantiles(X_unobs) if has_unobs else np.empty((0, len(QUANTILES)))
    pred_elapsed = max(time.perf_counter() - pred_t0, 1e-9)
    total_pred_rows = len(X_calib) + len(X_obs) + len(X_unobs)
    model_predict_bonds_per_second = float(total_pred_rows / pred_elapsed)

    # Standard CQR (frozen on M15-18 calibration window)
    std_cqr = StandardCQR(use_guardrail=False).fit(y_calib_spr, q_calib_raw)
    q_obs_std = std_cqr.calibrate(q_obs_raw)
    q_unobs_std = std_cqr.calibrate(q_unobs_raw) if has_unobs else np.empty((0, len(QUANTILES)))

    # Regime-Adaptive Weighted CQR (initialized on M15-18, causally updated on observed trades)
    calib_dates = [t.trade_date for t in calib_trades]
    wcqr = WeightedCQR(decay_gamma=decay_gamma, use_guardrail=True).fit(
        y_cal=y_calib_spr,
        q_preds_cal=q_calib_raw,
        dates_cal=calib_dates,
        ou_staleness_cal=X_calib["ou_staleness"].to_numpy(dtype=np.float64),
        peer_sparsity_cal=X_calib["peer_sparsity_score"].to_numpy(dtype=np.float64),
    )

    obs_dates = [t.trade_date for t in obs_test_trades]
    obs_ordinals = np.array([d.toordinal() for d in obs_dates], dtype=np.int64)
    obs_ou = X_obs["ou_staleness"].to_numpy(dtype=np.float64)
    obs_sp = X_obs["peer_sparsity_score"].to_numpy(dtype=np.float64)

    unobs_dates = [r.eval_date for r in unobs_test_records]
    unobs_ordinals = np.array([d.toordinal() for d in unobs_dates], dtype=np.int64)
    unobs_ou = X_unobs["ou_staleness"].to_numpy(dtype=np.float64) if has_unobs else np.empty(0)
    unobs_sp = (
        X_unobs["peer_sparsity_score"].to_numpy(dtype=np.float64) if has_unobs else np.empty(0)
    )

    q_obs_w = np.empty_like(q_obs_raw)
    q_unobs_w = np.empty_like(q_unobs_raw)

    all_test_ordinals = sorted(set(obs_ordinals.tolist()) | set(unobs_ordinals.tolist()))
    for d_ord in all_test_ordinals:
        mask_o = obs_ordinals == d_ord
        mask_u = unobs_ordinals == d_ord
        if np.any(mask_o):
            q_obs_w[mask_o] = wcqr.calibrate(q_obs_raw[mask_o], obs_ou[mask_o], obs_sp[mask_o])
        if has_unobs and np.any(mask_u):
            q_unobs_w[mask_u] = wcqr.calibrate(
                q_unobs_raw[mask_u], unobs_ou[mask_u], unobs_sp[mask_u]
            )
        # Strictly causal: update ONLY after pricing that day, and ONLY from realized observed trades
        if np.any(mask_o):
            wcqr.update(
                y_new=y_obs_spr[mask_o],
                q_preds_new=q_obs_raw[mask_o],
                dates_new=obs_ordinals[mask_o],
                ou_staleness_new=obs_ou[mask_o],
                peer_sparsity_new=obs_sp[mask_o],
            )

    # Map spread quantiles to clean price distributions
    obs_bonds = [engine.bond_by_isin[t.isin] for t in obs_test_trades]
    obs_bench = X_obs["benchmark_yield_pct"].to_numpy(dtype=np.float64)
    p_obs_raw = _map_spread_quantiles_to_clean_prices(obs_bonds, obs_dates, obs_bench, q_obs_raw)
    p_obs_std = _map_spread_quantiles_to_clean_prices(obs_bonds, obs_dates, obs_bench, q_obs_std)
    p_obs_w = _map_spread_quantiles_to_clean_prices(obs_bonds, obs_dates, obs_bench, q_obs_w)

    observed_results = {
        "raw_lgbm": _evaluate_with_slices(
            y_obs_spr, y_obs_px, q_obs_raw, p_obs_raw, X_obs, obs_bonds, obs_dates, split.stress_start
        ),
        "standard_cqr": _evaluate_with_slices(
            y_obs_spr, y_obs_px, q_obs_std, p_obs_std, X_obs, obs_bonds, obs_dates, split.stress_start
        ),
        "weighted_cqr": _evaluate_with_slices(
            y_obs_spr, y_obs_px, q_obs_w, p_obs_w, X_obs, obs_bonds, obs_dates, split.stress_start
        ),
    }

    unobserved_results: dict[str, Any] = {}
    if has_unobs:
        unobs_bonds = [engine.bond_by_isin[r.isin] for r in unobs_test_records]
        unobs_bench = X_unobs["benchmark_yield_pct"].to_numpy(dtype=np.float64)
        p_unobs_raw = _map_spread_quantiles_to_clean_prices(
            unobs_bonds, unobs_dates, unobs_bench, q_unobs_raw
        )
        p_unobs_std = _map_spread_quantiles_to_clean_prices(
            unobs_bonds, unobs_dates, unobs_bench, q_unobs_std
        )
        p_unobs_w = _map_spread_quantiles_to_clean_prices(
            unobs_bonds, unobs_dates, unobs_bench, q_unobs_w
        )
        unobserved_results = {
            "raw_lgbm": _evaluate_with_slices(
                y_unobs_spr,
                y_unobs_px,
                q_unobs_raw,
                p_unobs_raw,
                X_unobs,
                unobs_bonds,
                unobs_dates,
                split.stress_start,
            ),
            "standard_cqr": _evaluate_with_slices(
                y_unobs_spr,
                y_unobs_px,
                q_unobs_std,
                p_unobs_std,
                X_unobs,
                unobs_bonds,
                unobs_dates,
                split.stress_start,
            ),
            "weighted_cqr": _evaluate_with_slices(
                y_unobs_spr,
                y_unobs_px,
                q_unobs_w,
                p_unobs_w,
                X_unobs,
                unobs_bonds,
                unobs_dates,
                split.stress_start,
            ),
        }

    # Single-bond end-to-end latency benchmark
    pool_reqs: list[tuple[date, BondMasterRecord]] = list(zip(obs_dates, obs_bonds))
    if has_unobs:
        pool_reqs.extend(zip(unobs_dates, [engine.bond_by_isin[r.isin] for r in unobs_test_records]))
    n_iters = max(1, int(benchmark_iters))
    bench_reqs = [pool_reqs[(i * 7) % len(pool_reqs)] for i in range(n_iters)]

    for dt, bond in bench_reqs[: min(20, len(bench_reqs))]:
        f_warm = engine.build_features_single(bond, dt)
        q_warm = model.predict_single(f_warm)
        c_warm = wcqr.calibrate_single(
            q_warm, f_warm["ou_staleness"], f_warm["peer_sparsity_score"]
        )
        price_spread_distribution(bond, dt, f_warm["benchmark_yield_pct"], c_warm)

    latencies_ms = np.empty(len(bench_reqs), dtype=np.float64)
    for idx, (dt, bond) in enumerate(bench_reqs):
        t0 = time.perf_counter_ns()
        feats = engine.build_features_single(bond, dt)
        q_raw = model.predict_single(feats)
        q_cal = wcqr.calibrate_single(
            q_raw, feats["ou_staleness"], feats["peer_sparsity_score"]
        )
        price_spread_distribution(bond, dt, feats["benchmark_yield_pct"], q_cal)
        t1 = time.perf_counter_ns()
        latencies_ms[idx] = (t1 - t0) / 1e6

    # Batch inference throughput benchmark on observed_test
    batch_reqs = list(zip(obs_dates, obs_bonds))
    batch_t0 = time.perf_counter()
    X_batch = engine.build_features_batch(batch_reqs)
    q_batch_raw = model.predict_quantiles(X_batch)
    q_batch_cal = wcqr.calibrate(
        q_batch_raw,
        X_batch["ou_staleness"].to_numpy(dtype=np.float64),
        X_batch["peer_sparsity_score"].to_numpy(dtype=np.float64),
    )
    _map_spread_quantiles_to_clean_prices(
        obs_bonds,
        obs_dates,
        X_batch["benchmark_yield_pct"].to_numpy(dtype=np.float64),
        q_batch_cal,
    )
    batch_total_seconds = max(time.perf_counter() - batch_t0, 1e-9)

    end_to_end_seconds = time.perf_counter() - e2e_start

    return {
        "metadata": {
            "random_state": random_state,
            "decay_gamma": decay_gamma,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "split": split.to_dict(),
            "dataset_counts": {
                "total_bonds": len(dataset.bond_master),
                "total_issuers": len({b.issuer for b in dataset.bond_master}),
                "total_observed_trades": len(dataset.bond_trades),
                "train_observed": len(train_trades),
                "calib_observed": len(calib_trades),
                "test_observed": len(obs_test_trades),
                "test_unobserved": len(unobs_test_records),
            },
        },
        "observed_test": observed_results,
        "unobserved_test": unobserved_results,
        "performance": {
            "benchmark_iters": len(bench_reqs),
            "single_bond_p50_ms": float(np.percentile(latencies_ms, 50.0)),
            "single_bond_p95_ms": float(np.percentile(latencies_ms, 95.0)),
            "single_bond_p99_ms": float(np.percentile(latencies_ms, 99.0)),
            "single_bond_mean_ms": float(np.mean(latencies_ms)),
            "batch_eval_count": len(batch_reqs),
            "batch_total_seconds": float(batch_total_seconds),
            "batch_bonds_per_second": float(len(batch_reqs) / batch_total_seconds),
            "model_predict_bonds_per_second": model_predict_bonds_per_second,
            "feature_init_seconds": float(feature_init_seconds),
            "train_seconds": float(train_seconds),
            "end_to_end_seconds": float(end_to_end_seconds),
        },
    }


def _fmt_variant_row(name: str, m: dict[str, Any]) -> str:
    if m.get("count", 0) == 0:
        return f"  {name:<15} | count=0"
    return (
        f"  {name:<15} | n={m['count']:4d} | "
        f"MAE={m['spread_mae_bps']:5.2f}bp | RMSE={m['spread_rmse_bps']:5.2f}bp | "
        f"PxMAE={m['price_mae_pct_par']:5.3f}% | "
        f"P50={m['picp_50']*100:5.1f}% | P80={m['picp_80']*100:5.1f}% | "
        f"P90={m['picp_90']*100:5.1f}% | P95={m['picp_95']*100:5.1f}% | "
        f"W90={m['sharpness_90_bps']:5.1f}bp | Wink90={m['winkler_90_bps']:6.1f}"
    )


def format_benchmark_report(report: dict[str, Any]) -> str:
    """Format walk-forward evaluation and latency metrics into concise console tables."""
    meta = report["metadata"]
    counts = meta["dataset_counts"]
    split = meta["split"]
    lines = [
        "=== Walk-Forward Illiquid Bond Valuation & Conformal Calibration Report ===",
        (
            f"Split: Train < {split['train_end']} (n={counts['train_observed']}), "
            f"Calib [{split['train_end']}, {split['calib_end']}) (n={counts['calib_observed']}), "
            f"Test >= {split['calib_end']} (obs={counts['test_observed']}, unobs={counts['test_unobserved']}), "
            f"Stress >= {split['stress_start']}"
        ),
        "",
        "[1] Observed Trades (Out-of-Sample Test)",
    ]

    for variant in ("raw_lgbm", "standard_cqr", "weighted_cqr"):
        lines.append(_fmt_variant_row(variant, report["observed_test"][variant]["overall"]))

    w_obs = report["observed_test"]["weighted_cqr"]
    lines.append("  -- WeightedCQR Observed Slices (Regime & Staleness) --")
    for s_name, s_m in w_obs["by_regime"].items():
        lines.append(_fmt_variant_row(f"regime:{s_name}", s_m))
    for s_name, s_m in w_obs["by_staleness"].items():
        if s_m.get("count", 0) > 0:
            lines.append(_fmt_variant_row(f"stale:{s_name}", s_m))

    if report.get("unobserved_test"):
        lines.extend(["", "[2] Unobserved & Cold-Start Ground Truth (Out-of-Sample Test)"])
        for variant in ("raw_lgbm", "standard_cqr", "weighted_cqr"):
            lines.append(_fmt_variant_row(variant, report["unobserved_test"][variant]["overall"]))
        w_unobs = report["unobserved_test"]["weighted_cqr"]
        lines.append("  -- WeightedCQR Unobserved Slices (Regime & Staleness) --")
        for s_name, s_m in w_unobs["by_regime"].items():
            lines.append(_fmt_variant_row(f"regime:{s_name}", s_m))
        for s_name, s_m in w_unobs["by_staleness"].items():
            if s_m.get("count", 0) > 0:
                lines.append(_fmt_variant_row(f"stale:{s_name}", s_m))

    perf = report["performance"]
    lines.extend(
        [
            "",
            "[3] Latency & Throughput",
            (
                f"  Single-bond e2e (n={perf['benchmark_iters']}): "
                f"p50={perf['single_bond_p50_ms']:.3f} ms, "
                f"p95={perf['single_bond_p95_ms']:.3f} ms, "
                f"p99={perf['single_bond_p99_ms']:.3f} ms, "
                f"mean={perf['single_bond_mean_ms']:.3f} ms"
            ),
            (
                f"  Batch e2e ({perf['batch_eval_count']} bonds): "
                f"{perf['batch_total_seconds']:.2f}s ({perf['batch_bonds_per_second']:.0f} bonds/s) | "
                f"Model predict: {perf['model_predict_bonds_per_second']:.0f} bonds/s"
            ),
            (
                f"  Train (9x LGBM): {perf['train_seconds']:.2f}s | "
                f"Total benchmark runtime: {perf['end_to_end_seconds']:.2f}s"
            ),
        ]
    )
    return "\n".join(lines)
