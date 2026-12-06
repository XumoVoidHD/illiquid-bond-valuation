"""9-quantile LightGBM credit-spread estimator with non-crossing & spread-floor invariants."""

from __future__ import annotations

import ctypes
import math
from typing import Any, Mapping, Sequence

import lightgbm as lgb
from lightgbm.basic import _LIB, _safe_call
import numpy as np
import pandas as pd

from src.features.peers import ANCHOR_COLUMN, FeatureEngine

QUANTILES: tuple[float, ...] = (0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975)
SPREAD_FLOOR_BPS: float = 1.01


class QuantileSpreadModel:
    """9-quantile LightGBM spread residual predictor over the causal peer/staleness anchor.

    Concurrency note:
        ``predict_single`` reuses mutable per-instance native C-API buffers
        (``_single_row_buf_``, ``_out_len_``, ``_out_val_``) to achieve sub-millisecond
        zero-allocation inference. A shared ``QuantileSpreadModel`` instance is **not**
        thread-safe for concurrent ``predict_single`` calls without external synchronization
        (e.g., per-thread model instances or a caller lock).
    """

    def __init__(
        self,
        quantiles: Sequence[float] = QUANTILES,
        random_state: int = 42,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        min_child_samples: int = 25,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        cold_start_aug_fraction: float = 0.20,
        spread_floor_bps: float = SPREAD_FLOOR_BPS,
    ) -> None:
        ordered_q = tuple(sorted(float(q) for q in quantiles))
        if not ordered_q or any(not math.isfinite(q) or not (0.0 < q < 1.0) for q in ordered_q):
            raise ValueError(f"quantiles must be non-empty finite values in (0, 1), got {quantiles!r}")
        if len(set(ordered_q)) != len(ordered_q):
            raise ValueError(f"quantiles must be strictly unique, got {quantiles!r}")
        if not math.isfinite(spread_floor_bps) or spread_floor_bps <= 1.0:
            raise ValueError(f"spread_floor_bps must be finite and > 1.0, got {spread_floor_bps}")
        if int(n_estimators) <= 0:
            raise ValueError(f"n_estimators must be > 0, got {n_estimators!r}")
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0, got {learning_rate!r}")
        if int(num_leaves) < 2:
            raise ValueError(f"num_leaves must be >= 2, got {num_leaves!r}")
        if int(min_child_samples) <= 0:
            raise ValueError(f"min_child_samples must be > 0, got {min_child_samples!r}")
        if not math.isfinite(subsample) or not (0.0 < subsample <= 1.0):
            raise ValueError(f"subsample must be in (0, 1], got {subsample!r}")
        if not math.isfinite(colsample_bytree) or not (0.0 < colsample_bytree <= 1.0):
            raise ValueError(f"colsample_bytree must be in (0, 1], got {colsample_bytree!r}")
        if not math.isfinite(reg_alpha) or reg_alpha < 0.0:
            raise ValueError(f"reg_alpha must be finite and >= 0, got {reg_alpha!r}")
        if not math.isfinite(reg_lambda) or reg_lambda < 0.0:
            raise ValueError(f"reg_lambda must be finite and >= 0, got {reg_lambda!r}")
        if not math.isfinite(cold_start_aug_fraction) or cold_start_aug_fraction < 0.0:
            raise ValueError(
                f"cold_start_aug_fraction must be finite and >= 0, got {cold_start_aug_fraction!r}"
            )

        self.quantiles: tuple[float, ...] = ordered_q
        self.random_state = int(random_state)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self.min_child_samples = int(min_child_samples)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.reg_alpha = float(reg_alpha)
        self.reg_lambda = float(reg_lambda)
        self.cold_start_aug_fraction = float(cold_start_aug_fraction)
        self.spread_floor_bps = float(spread_floor_bps)

        self.feature_names_: list[str] = []
        self.anchor_index_: int | None = None
        self.default_anchor_bps_: float = 0.0
        self.models_: dict[float, lgb.LGBMRegressor] = {}
        self.boosters_: dict[float, lgb.Booster] = {}

        # LightGBM SingleRowFast C-API runtime buffers (rebuilt on fit/unpickle)
        self._fast_handles_: list[ctypes.c_void_p] = []
        self._single_row_buf_: np.ndarray | None = None
        self._single_row_ptr_: ctypes.c_void_p | None = None
        self._out_len_: ctypes.c_int64 = ctypes.c_int64()
        self._out_val_: Any = (ctypes.c_double * 1)()
        self._out_ptr_: Any = ctypes.cast(self._out_val_, ctypes.POINTER(ctypes.c_double))

    def _free_fast_handles(self) -> None:
        handles = getattr(self, "_fast_handles_", None)
        if not handles:
            return
        for fh in handles:
            if fh and getattr(fh, "value", None):
                try:
                    _LIB.LGBM_FastConfigFree(fh)
                except Exception:
                    pass
        self._fast_handles_ = []
        self._single_row_buf_ = None
        self._single_row_ptr_ = None

    def _init_fast_handles(self) -> None:
        self._free_fast_handles()
        if not self.boosters_ or not self.feature_names_:
            return
        n_features = len(self.feature_names_)
        handles: list[ctypes.c_void_p] = []
        try:
            for q in self.quantiles:
                booster = self.boosters_[q]
                fh = ctypes.c_void_p()
                _safe_call(
                    _LIB.LGBM_BoosterPredictForMatSingleRowFastInit(
                        booster._handle,
                        ctypes.c_int(0),  # C_API_PREDICT_NORMAL
                        ctypes.c_int(0),  # start_iteration
                        ctypes.c_int(-1),  # num_iteration (all)
                        ctypes.c_int(1),  # C_API_DTYPE_FLOAT64
                        ctypes.c_int(n_features),
                        ctypes.c_char_p(b""),
                        ctypes.byref(fh),
                    )
                )
                handles.append(fh)
        except Exception:
            for fh in handles:
                if fh and getattr(fh, "value", None):
                    try:
                        _LIB.LGBM_FastConfigFree(fh)
                    except Exception:
                        pass
            self._fast_handles_ = []
            self._single_row_buf_ = None
            self._single_row_ptr_ = None
            return

        buf = np.empty(n_features, dtype=np.float64)
        self._fast_handles_ = handles
        self._single_row_buf_ = buf
        self._single_row_ptr_ = buf.ctypes.data_as(ctypes.c_void_p)
        self._out_len_ = ctypes.c_int64()
        self._out_val_ = (ctypes.c_double * 1)()
        self._out_ptr_ = ctypes.cast(self._out_val_, ctypes.POINTER(ctypes.c_double))

    def __del__(self) -> None:
        self._free_fast_handles()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_fast_handles_"] = []
        state["_single_row_buf_"] = None
        state["_single_row_ptr_"] = None
        state["_out_len_"] = None
        state["_out_val_"] = None
        state["_out_ptr_"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._fast_handles_ = []
        self._single_row_buf_ = None
        self._single_row_ptr_ = None
        self._out_len_ = ctypes.c_int64()
        self._out_val_ = (ctypes.c_double * 1)()
        self._out_ptr_ = ctypes.cast(self._out_val_, ctypes.POINTER(ctypes.c_double))
        if self.boosters_:
            self._init_fast_handles()

    def fit(self, X: pd.DataFrame, y_spread_bps: np.ndarray) -> QuantileSpreadModel:
        """Fit 9 deterministic LightGBM quantile regressors on spread residuals."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("QuantileSpreadModel.fit expects a pandas DataFrame for X")
        y_arr = np.asarray(y_spread_bps, dtype=np.float64)
        if y_arr.ndim != 1:
            raise ValueError(f"y_spread_bps must be 1D, got shape {y_arr.shape}")
        if len(X) == 0 or len(X) != len(y_arr):
            raise ValueError(f"Mismatched or empty inputs: X={len(X)}, y={len(y_arr)}")
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("y_spread_bps must contain only finite values")

        self._free_fast_handles()

        self.feature_names_ = list(X.columns)
        self.anchor_index_ = (
            self.feature_names_.index(ANCHOR_COLUMN)
            if ANCHOR_COLUMN in self.feature_names_
            else None
        )
        self.default_anchor_bps_ = float(np.nanmedian(y_arr))

        X_train = X
        y_train = y_arr

        if self.cold_start_aug_fraction > 0.0 and "is_cold_start" in X.columns:
            non_cold = np.flatnonzero(X["is_cold_start"].to_numpy(dtype=np.float64) < 0.5)
            if non_cold.size > 0:
                rng = np.random.default_rng(self.random_state)
                n_aug = min(
                    non_cold.size,
                    max(1, int(round(len(X) * self.cold_start_aug_fraction))),
                )
                chosen = rng.choice(non_cold, size=n_aug, replace=False)
                X_aug = FeatureEngine.mask_to_cold_start(X.iloc[chosen])
                y_aug = y_arr[chosen]
                X_train = pd.concat([X, X_aug], ignore_index=True)
                y_train = np.concatenate([y_arr, y_aug])

        if self.anchor_index_ is not None:
            anchors = X_train[ANCHOR_COLUMN].to_numpy(dtype=np.float64)
            anchors = np.where(np.isfinite(anchors), anchors, self.default_anchor_bps_)
        else:
            anchors = np.full(len(X_train), self.default_anchor_bps_, dtype=np.float64)

        y_res = y_train - anchors
        X_mat = X_train.to_numpy(dtype=np.float64)

        self.models_.clear()
        self.boosters_.clear()

        for q in self.quantiles:
            reg = lgb.LGBMRegressor(
                objective="quantile",
                alpha=float(q),
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                min_child_samples=self.min_child_samples,
                subsample=self.subsample,
                subsample_freq=1,
                colsample_bytree=self.colsample_bytree,
                reg_alpha=self.reg_alpha,
                reg_lambda=self.reg_lambda,
                random_state=self.random_state,
                n_jobs=1,
                deterministic=True,
                force_col_wise=True,
                verbose=-1,
            )
            reg.fit(X_mat, y_res)
            self.models_[q] = reg
            self.boosters_[q] = reg.booster_

        self._init_fast_handles()
        return self

    def predict_quantiles(
        self,
        X: pd.DataFrame | np.ndarray,
        anchor_bps: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict non-crossing spread quantiles (bps) floored strictly above 1.0 bp."""
        if not self.boosters_:
            raise RuntimeError("QuantileSpreadModel must be fitted before predict_quantiles")

        if isinstance(X, pd.DataFrame):
            X_mat = X[self.feature_names_].to_numpy(dtype=np.float64)
            if anchor_bps is None and self.anchor_index_ is not None:
                anchors = X[ANCHOR_COLUMN].to_numpy(dtype=np.float64)
            elif anchor_bps is not None:
                anchors = np.asarray(anchor_bps, dtype=np.float64)
                if anchors.ndim != 1 or anchors.shape[0] != X_mat.shape[0]:
                    raise ValueError(
                        f"anchor_bps must be 1D of length {X_mat.shape[0]}, got shape {anchors.shape}"
                    )
            else:
                anchors = np.full(len(X_mat), self.default_anchor_bps_, dtype=np.float64)
        else:
            X_mat = np.asarray(X, dtype=np.float64)
            if X_mat.ndim == 1:
                X_mat = X_mat.reshape(1, -1)
            if X_mat.shape[1] != len(self.feature_names_):
                raise ValueError(
                    f"Expected {len(self.feature_names_)} features, got {X_mat.shape[1]}"
                )
            if anchor_bps is not None:
                anchors = np.asarray(anchor_bps, dtype=np.float64)
                if anchors.ndim != 1 or anchors.shape[0] != X_mat.shape[0]:
                    raise ValueError(
                        f"anchor_bps must be 1D of length {X_mat.shape[0]}, got shape {anchors.shape}"
                    )
            elif self.anchor_index_ is not None:
                anchors = X_mat[:, self.anchor_index_]
            else:
                anchors = np.full(len(X_mat), self.default_anchor_bps_, dtype=np.float64)

        if X_mat.shape[0] == 0:
            return np.empty((0, len(self.quantiles)), dtype=np.float64)

        anchors = np.where(np.isfinite(anchors), anchors, self.default_anchor_bps_)
        preds = np.empty((X_mat.shape[0], len(self.quantiles)), dtype=np.float64)
        for idx, q in enumerate(self.quantiles):
            preds[:, idx] = self.boosters_[q].predict(X_mat) + anchors

        preds = np.sort(preds, axis=1)
        return np.maximum(preds, self.spread_floor_bps)

    def predict_single(self, features: Mapping[str, float]) -> dict[float, float]:
        """Fast single-bond spread quantile dictionary prediction using SingleRowFast.

        Not thread-safe on a shared instance without external locking because it mutates
        internal native C-API input/output buffers in place.
        """
        if not self.boosters_:
            raise RuntimeError("QuantileSpreadModel must be fitted before predict_single")

        raw_anchor = float(features.get(ANCHOR_COLUMN, self.default_anchor_bps_))
        anchor = raw_anchor if math.isfinite(raw_anchor) else self.default_anchor_bps_

        if self._fast_handles_ and self._single_row_buf_ is not None and self._single_row_ptr_ is not None:
            buf = self._single_row_buf_
            for i, col in enumerate(self.feature_names_):
                buf[i] = float(features.get(col, math.nan))
            out_len = self._out_len_
            out_len_ref = ctypes.byref(out_len)
            out_val = self._out_val_
            out_ptr = self._out_ptr_
            ptr = self._single_row_ptr_
            vals: list[float] = []
            for fh in self._fast_handles_:
                _safe_call(
                    _LIB.LGBM_BoosterPredictForMatSingleRowFast(
                        fh,
                        ptr,
                        out_len_ref,
                        out_ptr,
                    )
                )
                vals.append(float(out_val[0]) + anchor)
        else:
            row = np.array(
                [[float(features.get(col, math.nan)) for col in self.feature_names_]],
                dtype=np.float64,
            )
            vals = [float(self.boosters_[q].predict(row)[0]) + anchor for q in self.quantiles]

        vals.sort()
        floor = self.spread_floor_bps
        return {q: (val if val >= floor else floor) for q, val in zip(self.quantiles, vals)}
