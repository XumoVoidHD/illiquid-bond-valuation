"""Standard CQR and Regime-Adaptive Exponentially Weighted CQR calibration."""

from __future__ import annotations

from datetime import date
import math
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import norm

from src.models.quantile_model import QUANTILES, SPREAD_FLOOR_BPS

CONFIDENCE_LEVELS: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95)

LEVEL_TO_QUANTILE_PAIR: dict[float, tuple[float, float]] = {
    0.50: (0.25, 0.75),
    0.80: (0.10, 0.90),
    0.90: (0.05, 0.95),
    0.95: (0.025, 0.975),
}

LEVEL_TO_Z: dict[float, float] = {
    lvl: float(norm.ppf(1.0 - (1.0 - lvl) / 2.0)) for lvl in CONFIDENCE_LEVELS
}

_Q_TO_IDX: dict[float, int] = {q: i for i, q in enumerate(QUANTILES)}
_LEVEL_INDEX_PAIRS: dict[float, tuple[int, int]] = {
    lvl: (_Q_TO_IDX[lo_q], _Q_TO_IDX[hi_q])
    for lvl, (lo_q, hi_q) in LEVEL_TO_QUANTILE_PAIR.items()
}


def compute_guardrail_half_widths(
    ou_staleness: np.ndarray | Sequence[float] | float,
    peer_sparsity: np.ndarray | Sequence[float] | float,
    level: float,
    ou_scale_bps: float = 12.0,
    sparsity_scale_bps: float = 8.0,
) -> np.ndarray:
    """Non-decreasing uncertainty floor half-width in OU staleness and peer sparsity."""
    if level not in LEVEL_TO_Z:
        raise ValueError(f"Unsupported confidence level {level!r}; expected {CONFIDENCE_LEVELS}")
    ou_arr = np.asarray(ou_staleness, dtype=np.float64)
    sp_arr = np.asarray(peer_sparsity, dtype=np.float64)
    s = np.clip(np.where(np.isfinite(ou_arr), ou_arr, 1.0), 0.0, 1.0)
    p = np.clip(np.where(np.isfinite(sp_arr), sp_arr, 1.0), 0.0, 1.0)
    return LEVEL_TO_Z[level] * (ou_scale_bps * np.sqrt(s) + sparsity_scale_bps * p)


def enforce_interval_nesting(
    q_preds: np.ndarray,
    spread_floor_bps: float = SPREAD_FLOOR_BPS,
) -> np.ndarray:
    """Enforce outward monotonic nesting around the median and apply > 1.0 bp spread floor."""
    arr = np.asarray(q_preds, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(QUANTILES):
        raise ValueError(f"Expected shape (n, {len(QUANTILES)}), got {arr.shape}")
    if arr.shape[0] == 0:
        return arr.copy()

    out = arr.copy()
    med = out[:, 4]

    # 50% -> 80% -> 90% -> 95% outward nesting
    l50 = np.minimum(out[:, 3], med)
    u50 = np.maximum(out[:, 5], med)
    l80 = np.minimum(out[:, 2], l50)
    u80 = np.maximum(out[:, 6], u50)
    l90 = np.minimum(out[:, 1], l80)
    u90 = np.maximum(out[:, 7], u80)
    l95 = np.minimum(out[:, 0], l90)
    u95 = np.maximum(out[:, 8], u90)

    out[:, 0] = l95
    out[:, 1] = l90
    out[:, 2] = l80
    out[:, 3] = l50
    out[:, 5] = u50
    out[:, 6] = u80
    out[:, 7] = u90
    out[:, 8] = u95
    return np.maximum(out, spread_floor_bps)


def weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray | None,
    alpha: float,
) -> float:
    """Compute finite-sample conformal quantile (unweighted or Kish-weighted)."""
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        raise ValueError("Cannot compute conformal quantile from empty scores")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    if weights is None:
        n = s.size
        rank = min(n, math.ceil((1.0 - alpha) * (n + 1)))
        # Select the conformal order statistic directly. NumPy's "higher"
        # quantile indexes on (n - 1), so rank / n can select the next score.
        return float(np.partition(s, rank - 1)[rank - 1])

    w = np.asarray(weights, dtype=np.float64)
    if w.shape != s.shape:
        raise ValueError(f"weights shape {w.shape} must match scores shape {s.shape}")
    valid = np.isfinite(w) & (w > 0.0) & np.isfinite(s)
    if not np.any(valid):
        return weighted_conformal_quantile(s, None, alpha)
    s_val = s[valid]
    w_val = w[valid]

    w_sum = float(np.sum(w_val))
    w_sq_sum = float(np.sum(w_val * w_val))
    if w_sum <= 0.0 or w_sq_sum <= 0.0:
        return weighted_conformal_quantile(s_val, None, alpha)

    p = w_val / w_sum
    n_eff = (w_sum * w_sum) / w_sq_sum
    target = min(1.0, (1.0 - alpha) * (n_eff + 1.0) / n_eff) if n_eff > 1.0 else (1.0 - alpha)

    order = np.argsort(s_val, kind="mergesort")
    sorted_s = s_val[order]
    cum_p = np.cumsum(p[order])
    idx = int(np.searchsorted(cum_p, target, side="left"))
    return float(sorted_s[min(idx, sorted_s.size - 1)])


def _to_ordinal_array(dates_seq: Sequence[date | int] | np.ndarray) -> np.ndarray:
    if isinstance(dates_seq, np.ndarray) and np.issubdtype(dates_seq.dtype, np.integer):
        return dates_seq.astype(np.int64, copy=False)
    out = np.empty(len(dates_seq), dtype=np.int64)
    for i, item in enumerate(dates_seq):
        out[i] = item.toordinal() if isinstance(item, date) else int(item)
    return out


class _BaseCQR:
    """Shared guardrail application and nested interval calibration helpers."""

    def __init__(
        self,
        use_guardrail: bool,
        ou_scale_bps: float,
        sparsity_scale_bps: float,
        spread_floor_bps: float,
    ) -> None:
        if spread_floor_bps <= 1.0:
            raise ValueError(f"spread_floor_bps must be > 1.0, got {spread_floor_bps}")
        self.use_guardrail = bool(use_guardrail)
        self.ou_scale_bps = float(ou_scale_bps)
        self.sparsity_scale_bps = float(sparsity_scale_bps)
        self.spread_floor_bps = float(spread_floor_bps)
        self.adjustments_: dict[float, float] = {}

    def _apply_guardrail(
        self,
        q_preds: np.ndarray,
        ou_staleness: np.ndarray | Sequence[float] | None,
        peer_sparsity: np.ndarray | Sequence[float] | None,
    ) -> np.ndarray:
        arr = np.asarray(q_preds, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(QUANTILES):
            raise ValueError(f"Expected shape (n, {len(QUANTILES)}), got {arr.shape}")
        if arr.shape[0] == 0:
            return arr.copy()
        out = arr.copy()
        if not self.use_guardrail:
            return out
        if ou_staleness is None and peer_sparsity is None:
            return out

        s_arr = (
            np.zeros(arr.shape[0], dtype=np.float64)
            if ou_staleness is None
            else np.asarray(ou_staleness, dtype=np.float64)
        )
        p_arr = (
            np.zeros(arr.shape[0], dtype=np.float64)
            if peer_sparsity is None
            else np.asarray(peer_sparsity, dtype=np.float64)
        )
        for lvl, (lo_idx, hi_idx) in _LEVEL_INDEX_PAIRS.items():
            hw = compute_guardrail_half_widths(
                s_arr,
                p_arr,
                level=lvl,
                ou_scale_bps=self.ou_scale_bps,
                sparsity_scale_bps=self.sparsity_scale_bps,
            )
            out[:, lo_idx] -= hw
            out[:, hi_idx] += hw
        return out

    def _compute_scores(
        self,
        y_true: np.ndarray,
        q_preds: np.ndarray,
        ou_staleness: np.ndarray | Sequence[float] | None,
        peer_sparsity: np.ndarray | Sequence[float] | None,
    ) -> dict[float, np.ndarray]:
        y_arr = np.asarray(y_true, dtype=np.float64)
        guarded = self._apply_guardrail(q_preds, ou_staleness, peer_sparsity)
        if y_arr.shape[0] != guarded.shape[0]:
            raise ValueError(f"Mismatched lengths: y={y_arr.shape[0]}, q_preds={guarded.shape[0]}")
        scores: dict[float, np.ndarray] = {}
        for lvl, (lo_idx, hi_idx) in _LEVEL_INDEX_PAIRS.items():
            scores[lvl] = np.maximum(guarded[:, lo_idx] - y_arr, y_arr - guarded[:, hi_idx])
        return scores

    def calibrate(
        self,
        q_preds: np.ndarray,
        ou_staleness: np.ndarray | Sequence[float] | None = None,
        peer_sparsity: np.ndarray | Sequence[float] | None = None,
    ) -> np.ndarray:
        """Apply guardrail + learned conformal adjustments and enforce interval nesting."""
        if not self.adjustments_:
            raise RuntimeError("Calibrator must be fitted before calibrate()")
        out = self._apply_guardrail(q_preds, ou_staleness, peer_sparsity)
        if out.shape[0] == 0:
            return out
        for lvl, (lo_idx, hi_idx) in _LEVEL_INDEX_PAIRS.items():
            q_adj = self.adjustments_[lvl]
            out[:, lo_idx] -= q_adj
            out[:, hi_idx] += q_adj
        return enforce_interval_nesting(out, spread_floor_bps=self.spread_floor_bps)

    def calibrate_single(
        self,
        q_dict: Mapping[float, float],
        ou_staleness: float | None = None,
        peer_sparsity: float | None = None,
    ) -> dict[float, float]:
        """Fast single-bond calibration matching batch calibrate() exactly."""
        if not self.adjustments_:
            raise RuntimeError("Calibrator must be fitted before calibrate_single()")

        vals = [float(q_dict[q]) for q in QUANTILES]
        if self.use_guardrail and (ou_staleness is not None or peer_sparsity is not None):
            s_val = 0.0 if ou_staleness is None else float(ou_staleness)
            p_val = 0.0 if peer_sparsity is None else float(peer_sparsity)
            s_clamped = 1.0 if not math.isfinite(s_val) else min(1.0, max(0.0, s_val))
            p_clamped = 1.0 if not math.isfinite(p_val) else min(1.0, max(0.0, p_val))
            base_hw = self.ou_scale_bps * math.sqrt(s_clamped) + self.sparsity_scale_bps * p_clamped
        else:
            base_hw = 0.0

        for lvl, (lo_idx, hi_idx) in _LEVEL_INDEX_PAIRS.items():
            shift = self.adjustments_[lvl] + (LEVEL_TO_Z[lvl] * base_hw if base_hw > 0.0 else 0.0)
            vals[lo_idx] -= shift
            vals[hi_idx] += shift

        med = vals[4]
        l50 = min(vals[3], med)
        u50 = max(vals[5], med)
        l80 = min(vals[2], l50)
        u80 = max(vals[6], u50)
        l90 = min(vals[1], l80)
        u90 = max(vals[7], u80)
        l95 = min(vals[0], l90)
        u95 = max(vals[8], u90)

        nested = (l95, l90, l80, l50, med, u50, u80, u90, u95)
        floor = self.spread_floor_bps
        return {q: (v if v >= floor else floor) for q, v in zip(QUANTILES, nested)}


class StandardCQR(_BaseCQR):
    """Standard split Conformalized Quantile Regression across (50%, 80%, 90%, 95%)."""

    def __init__(
        self,
        use_guardrail: bool = False,
        ou_scale_bps: float = 12.0,
        sparsity_scale_bps: float = 8.0,
        spread_floor_bps: float = SPREAD_FLOOR_BPS,
    ) -> None:
        super().__init__(
            use_guardrail=use_guardrail,
            ou_scale_bps=ou_scale_bps,
            sparsity_scale_bps=sparsity_scale_bps,
            spread_floor_bps=spread_floor_bps,
        )

    def fit(
        self,
        y_cal: np.ndarray,
        q_preds_cal: np.ndarray,
        ou_staleness_cal: np.ndarray | Sequence[float] | None = None,
        peer_sparsity_cal: np.ndarray | Sequence[float] | None = None,
    ) -> StandardCQR:
        """Fit unweighted CQR conformal adjustments on calibration data."""
        scores = self._compute_scores(y_cal, q_preds_cal, ou_staleness_cal, peer_sparsity_cal)
        self.adjustments_ = {
            lvl: weighted_conformal_quantile(scores[lvl], weights=None, alpha=1.0 - lvl)
            for lvl in CONFIDENCE_LEVELS
        }
        return self


class WeightedCQR(_BaseCQR):
    """Regime-Adaptive Exponentially Weighted CQR with causal rolling updates."""

    def __init__(
        self,
        decay_gamma: float = 0.96,
        max_window_days: int | None = 180,
        use_guardrail: bool = True,
        ou_scale_bps: float = 12.0,
        sparsity_scale_bps: float = 8.0,
        spread_floor_bps: float = SPREAD_FLOOR_BPS,
    ) -> None:
        if not (0.0 < decay_gamma <= 1.0):
            raise ValueError(f"decay_gamma must be in (0, 1], got {decay_gamma}")
        if max_window_days is not None and max_window_days <= 0:
            raise ValueError(f"max_window_days must be positive or None, got {max_window_days}")
        super().__init__(
            use_guardrail=use_guardrail,
            ou_scale_bps=ou_scale_bps,
            sparsity_scale_bps=sparsity_scale_bps,
            spread_floor_bps=spread_floor_bps,
        )
        self.decay_gamma = float(decay_gamma)
        self.max_window_days = max_window_days
        self._ordinals: np.ndarray = np.empty(0, dtype=np.int64)
        self._scores: dict[float, np.ndarray] = {lvl: np.empty(0, dtype=np.float64) for lvl in CONFIDENCE_LEVELS}

    def _recompute_adjustments(self) -> None:
        if self._ordinals.size == 0:
            raise RuntimeError("WeightedCQR buffer is empty")
        t_max = int(np.max(self._ordinals))
        if self.max_window_days is not None:
            keep = self._ordinals >= (t_max - self.max_window_days)
            if not np.all(keep):
                self._ordinals = self._ordinals[keep]
                for lvl in CONFIDENCE_LEVELS:
                    self._scores[lvl] = self._scores[lvl][keep]

        ages = (t_max - self._ordinals).astype(np.float64)
        weights = np.power(self.decay_gamma, np.maximum(ages, 0.0))
        self.adjustments_ = {
            lvl: weighted_conformal_quantile(self._scores[lvl], weights=weights, alpha=1.0 - lvl)
            for lvl in CONFIDENCE_LEVELS
        }

    def fit(
        self,
        y_cal: np.ndarray,
        q_preds_cal: np.ndarray,
        dates_cal: Sequence[date | int] | np.ndarray,
        ou_staleness_cal: np.ndarray | Sequence[float] | None = None,
        peer_sparsity_cal: np.ndarray | Sequence[float] | None = None,
    ) -> WeightedCQR:
        """Fit exponentially weighted CQR adjustments on calibration observations."""
        ordinals = _to_ordinal_array(dates_cal)
        if ordinals.shape[0] == 0:
            raise ValueError("dates_cal must be non-empty")
        scores = self._compute_scores(y_cal, q_preds_cal, ou_staleness_cal, peer_sparsity_cal)
        if ordinals.shape[0] != next(iter(scores.values())).shape[0]:
            raise ValueError("dates_cal length must match y_cal length")

        self._ordinals = ordinals
        self._scores = scores
        self._recompute_adjustments()
        return self

    def update(
        self,
        y_new: np.ndarray,
        q_preds_new: np.ndarray,
        dates_new: Sequence[date | int] | np.ndarray,
        ou_staleness_new: np.ndarray | Sequence[float] | None = None,
        peer_sparsity_new: np.ndarray | Sequence[float] | None = None,
    ) -> WeightedCQR:
        """Causally incorporate newly realized observed trades into rolling conformal scores."""
        ordinals = _to_ordinal_array(dates_new)
        if ordinals.shape[0] == 0:
            return self
        new_scores = self._compute_scores(y_new, q_preds_new, ou_staleness_new, peer_sparsity_new)
        if ordinals.shape[0] != next(iter(new_scores.values())).shape[0]:
            raise ValueError("dates_new length must match y_new length")

        if self._ordinals.size == 0:
            self._ordinals = ordinals
            self._scores = new_scores
        else:
            self._ordinals = np.concatenate([self._ordinals, ordinals])
            for lvl in CONFIDENCE_LEVELS:
                self._scores[lvl] = np.concatenate([self._scores[lvl], new_scores[lvl]])

        self._recompute_adjustments()
        return self
