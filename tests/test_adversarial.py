"""Adversarial leakage, incomplete-input normalization, ground-truth exclusion, and determinism tests."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
import json
import random

import numpy as np
import pytest

from src.data.schema import BondDataset, BondTradeRecord
from src.data.simulator import SimulationConfig, simulate_bond_market
from src.evaluation.benchmarks import compute_temporal_split_dates, run_walk_forward_benchmark
from src.features.peers import FeatureEngine
from src.main import main
from src.models.calibration import WeightedCQR
from src.models.quantile_model import QuantileSpreadModel


@pytest.fixture(scope="module")
def small_sim_dataset() -> BondDataset:
    """Compact deterministic 24-month dataset for fast adversarial walk-forward checks."""
    return simulate_bond_market(
        SimulationConfig(seed=42, months=24, num_issuers=25, num_bonds=80)
    )


@pytest.fixture(scope="module")
def small_sim_baseline(small_sim_dataset: BondDataset) -> dict:
    """Shared baseline walk-forward benchmark on small_sim_dataset (avoids redundant training)."""
    return run_walk_forward_benchmark(small_sim_dataset, benchmark_iters=10)


def test_incomplete_trade_normalization_before_splits(
    small_sim_dataset: BondDataset,
    small_sim_baseline: dict,
) -> None:
    """Issue #2 regression: missing price OR missing yield derives cleanly; missing BOTH fails."""
    split = compute_temporal_split_dates(small_sim_dataset.yield_curve)
    baseline = small_sim_baseline

    # Drop clean_price on one train, one calib, and one test trade; drop yield_pct on another calib trade
    trades_mod = list(small_sim_dataset.bond_trades)
    train_idx = next(i for i, t in enumerate(trades_mod) if t.trade_date < split.train_end)
    cal_indices = [
        i for i, t in enumerate(trades_mod) if split.train_end <= t.trade_date < split.calib_end
    ]
    test_idx = next(i for i, t in enumerate(trades_mod) if t.trade_date >= split.calib_end)

    trades_mod[train_idx] = replace(trades_mod[train_idx], clean_price=None)
    trades_mod[cal_indices[0]] = replace(trades_mod[cal_indices[0]], clean_price=None)
    trades_mod[cal_indices[1]] = replace(trades_mod[cal_indices[1]], yield_pct=None)
    trades_mod[test_idx] = replace(trades_mod[test_idx], clean_price=None)

    ds_partial = BondDataset(
        yield_curve=small_sim_dataset.yield_curve,
        bond_master=small_sim_dataset.bond_master,
        bond_trades=trades_mod,
        ground_truth_unobserved=small_sim_dataset.ground_truth_unobserved,
    )
    res_partial = run_walk_forward_benchmark(ds_partial, benchmark_iters=10)

    assert res_partial["metadata"]["dataset_counts"] == baseline["metadata"]["dataset_counts"]
    assert res_partial["observed_test"]["weighted_cqr"]["overall"]["spread_mae_bps"] == pytest.approx(
        baseline["observed_test"]["weighted_cqr"]["overall"]["spread_mae_bps"], abs=1e-4
    )
    assert res_partial["observed_test"]["weighted_cqr"]["overall"]["picp_90"] == pytest.approx(
        baseline["observed_test"]["weighted_cqr"]["overall"]["picp_90"], abs=1e-6
    )

    # Dropping BOTH clean_price and yield_pct must raise a clear ValueError
    trades_bad = list(small_sim_dataset.bond_trades)
    trades_bad[cal_indices[0]] = replace(trades_bad[cal_indices[0]], clean_price=None, yield_pct=None)
    ds_bad = BondDataset(
        yield_curve=small_sim_dataset.yield_curve,
        bond_master=small_sim_dataset.bond_master,
        bond_trades=trades_bad,
        ground_truth_unobserved=small_sim_dataset.ground_truth_unobserved,
    )
    with pytest.raises(ValueError, match="missing both clean_price and yield_pct"):
        run_walk_forward_benchmark(ds_bad, benchmark_iters=5)


def test_same_day_and_future_label_perturbation_and_row_order_invariance(
    small_sim_dataset: BondDataset,
    small_sim_baseline: dict,
) -> None:
    """Perturbing day D / future labels or shuffling trade rows cannot leak into predictions <= D."""
    split = compute_temporal_split_dates(small_sim_dataset.yield_curve)
    obs_test = sorted(
        [t for t in small_sim_dataset.bond_trades if t.trade_date >= split.calib_end],
        key=lambda t: (t.trade_date, t.isin),
    )
    unique_test_dates = sorted({t.trade_date for t in obs_test})
    target_day = unique_test_dates[len(unique_test_dates) // 2]

    def _run_day_predictions(trades: list[BondTradeRecord]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ds = BondDataset(
            yield_curve=small_sim_dataset.yield_curve,
            bond_master=small_sim_dataset.bond_master,
            bond_trades=trades,
            ground_truth_unobserved=[],
        )
        eng = FeatureEngine(ds)
        tr = [t for t in trades if t.trade_date < split.train_end]
        cal = [t for t in trades if split.train_end <= t.trade_date < split.calib_end]
        tst = sorted([t for t in trades if t.trade_date >= split.calib_end], key=lambda t: (t.trade_date, t.isin))

        X_tr, y_tr, _, _ = eng.compute_observed_targets(tr)
        X_cal, y_cal, _, _ = eng.compute_observed_targets(cal)
        X_tst, y_tst, _, _ = eng.compute_observed_targets(tst)

        model = QuantileSpreadModel(n_estimators=40, random_state=42).fit(X_tr, y_tr)
        q_cal = model.predict_quantiles(X_cal)
        q_tst = model.predict_quantiles(X_tst)

        wcqr = WeightedCQR(decay_gamma=0.96, use_guardrail=True).fit(
            y_cal=y_cal,
            q_preds_cal=q_cal,
            dates_cal=[t.trade_date for t in cal],
            ou_staleness_cal=X_cal["ou_staleness"].to_numpy(dtype=np.float64),
            peer_sparsity_cal=X_cal["peer_sparsity_score"].to_numpy(dtype=np.float64),
        )

        tst_ords = np.array([t.trade_date.toordinal() for t in tst], dtype=np.int64)
        tst_ou = X_tst["ou_staleness"].to_numpy(dtype=np.float64)
        tst_sp = X_tst["peer_sparsity_score"].to_numpy(dtype=np.float64)
        q_w = np.empty_like(q_tst)
        for d_ord in sorted(set(tst_ords.tolist())):
            m = tst_ords == d_ord
            q_w[m] = wcqr.calibrate(q_tst[m], tst_ou[m], tst_sp[m])
            wcqr.update(y_tst[m], q_tst[m], tst_ords[m], tst_ou[m], tst_sp[m])

        le_mask = tst_ords <= target_day.toordinal()
        return X_tst.iloc[le_mask].to_numpy(dtype=np.float64), q_tst[le_mask], q_w[le_mask]

    base_X, base_raw, base_w = _run_day_predictions(small_sim_dataset.bond_trades)

    # 1. Perturb all observed labels on target_day and later days (> target_day)
    perturbed = [
        replace(t, yield_pct=float(t.yield_pct or 0.0) + 8.0, clean_price=max(10.0, float(t.clean_price or 100.0) - 25.0))
        if t.trade_date >= target_day
        else t
        for t in small_sim_dataset.bond_trades
    ]
    pert_X, pert_raw, pert_w = _run_day_predictions(perturbed)
    np.testing.assert_array_equal(pert_X, base_X)
    np.testing.assert_array_equal(pert_raw, base_raw)
    np.testing.assert_array_equal(pert_w, base_w)

    # 2. Shuffle input row order across all dates (including within-day order)
    shuffled = list(small_sim_dataset.bond_trades)
    random.Random(99).shuffle(shuffled)
    shuf_res = run_walk_forward_benchmark(
        BondDataset(
            yield_curve=small_sim_dataset.yield_curve,
            bond_master=small_sim_dataset.bond_master,
            bond_trades=shuffled,
            ground_truth_unobserved=small_sim_dataset.ground_truth_unobserved,
        ),
        benchmark_iters=10,
    )
    base_res = small_sim_baseline
    assert shuf_res["observed_test"]["weighted_cqr"]["overall"] == base_res["observed_test"]["weighted_cqr"]["overall"]


def test_mutating_unobserved_truth_does_not_affect_model_or_predictions(
    small_sim_dataset: BondDataset,
    small_sim_baseline: dict,
) -> None:
    """Unobserved ground_truth_unobserved must never influence training, calibration, or intervals."""
    base_res = small_sim_baseline
    mutated_gt = [
        replace(
            r,
            true_spread_bps=r.true_spread_bps + 750.0,
            true_yield_pct=r.true_yield_pct + 7.5,
            true_clean_price=max(1.0, r.true_clean_price - 25.0),
        )
        for r in small_sim_dataset.ground_truth_unobserved
    ]
    mut_ds = BondDataset(
        yield_curve=small_sim_dataset.yield_curve,
        bond_master=small_sim_dataset.bond_master,
        bond_trades=small_sim_dataset.bond_trades,
        ground_truth_unobserved=mutated_gt,
    )
    mut_res = run_walk_forward_benchmark(mut_ds, benchmark_iters=10)

    # Observed evaluation must be identical
    assert mut_res["observed_test"] == base_res["observed_test"]
    # Predicted interval sharpnesses on unobserved rows must be identical (only y_true changed)
    for variant in ("raw_lgbm", "standard_cqr", "weighted_cqr"):
        for key in (
            "sharpness_50_bps",
            "sharpness_80_bps",
            "sharpness_90_bps",
            "sharpness_95_bps",
            "sharpness_90_pct_par",
        ):
            assert mut_res["unobserved_test"][variant]["overall"][key] == pytest.approx(
                base_res["unobserved_test"][variant]["overall"][key], abs=1e-12
            )


def test_cli_clean_absent_dir_strict_json_and_determinism(tmp_path) -> None:
    """Two fresh seed-42 CLI runs on absent directories agree byte-for-byte on CSVs and metrics."""
    dir_a = tmp_path / "run_a" / "data"
    out_a = tmp_path / "run_a" / "report.json"
    dir_b = tmp_path / "run_b" / "data"
    out_b = tmp_path / "run_b" / "report.json"

    assert main(["--data-dir", str(dir_a), "--output", str(out_a), "--seed", "42", "--benchmark-iters", "10"]) == 0
    assert main(["--data-dir", str(dir_b), "--output", str(out_b), "--seed", "42", "--benchmark-iters", "10"]) == 0

    for fname in ("yield_curve.csv", "bond_master.csv", "bond_trades.csv", "ground_truth_unobserved.csv"):
        assert (dir_a / fname).read_bytes() == (dir_b / fname).read_bytes()

    raw_a = out_a.read_text(encoding="utf-8")
    raw_b = out_b.read_text(encoding="utf-8")
    rep_a = json.loads(raw_a, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-JSON {c}")))
    rep_b = json.loads(raw_b, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-JSON {c}")))

    assert rep_a["observed_test"] == rep_b["observed_test"]
    assert rep_a["unobserved_test"] == rep_b["unobserved_test"]
    assert rep_a["metadata"]["split"] == rep_b["metadata"]["split"]
    assert rep_a["metadata"]["dataset_counts"] == rep_b["metadata"]["dataset_counts"]


def test_production_benchmark_same_day_and_future_label_causality(
    small_sim_dataset: BondDataset,
) -> None:
    """Directly verify run_walk_forward_benchmark never leaks same-day/future observed labels into day <= D."""
    split = compute_temporal_split_dates(small_sim_dataset.yield_curve)
    obs_test_dates = sorted({t.trade_date for t in small_sim_dataset.bond_trades if t.trade_date >= split.calib_end})
    target_day = obs_test_dates[len(obs_test_dates) // 2]

    # Restrict unobserved evaluation rows to <= target_day (specifically including same-day == target_day)
    gt_le_day = [r for r in small_sim_dataset.ground_truth_unobserved if split.calib_end <= r.eval_date <= target_day]
    assert any(r.eval_date == target_day for r in gt_le_day) or len(gt_le_day) > 0
    if not any(r.eval_date == target_day for r in gt_le_day):
        # Pick a test date that has both observed trades and unobserved ground truth rows
        obs_date_set = set(obs_test_dates)
        common_days = sorted({r.eval_date for r in small_sim_dataset.ground_truth_unobserved if r.eval_date in obs_date_set})
        target_day = common_days[len(common_days) // 2]
        gt_le_day = [r for r in small_sim_dataset.ground_truth_unobserved if split.calib_end <= r.eval_date <= target_day]
        assert any(r.eval_date == target_day for r in gt_le_day)

    ds_base = BondDataset(
        yield_curve=small_sim_dataset.yield_curve,
        bond_master=small_sim_dataset.bond_master,
        bond_trades=small_sim_dataset.bond_trades,
        ground_truth_unobserved=gt_le_day,
    )
    # Massively perturb ALL observed trade labels on target_day and all future days (> target_day)
    perturbed_trades = [
        replace(
            t,
            yield_pct=float(t.yield_pct or 0.0) + 12.0,
            clean_price=max(5.0, float(t.clean_price or 100.0) - 35.0),
            trade_volume_cr=t.trade_volume_cr * 10.0,
        )
        if t.trade_date >= target_day
        else t
        for t in small_sim_dataset.bond_trades
    ]
    ds_pert = BondDataset(
        yield_curve=small_sim_dataset.yield_curve,
        bond_master=small_sim_dataset.bond_master,
        bond_trades=perturbed_trades,
        ground_truth_unobserved=gt_le_day,
    )

    rep_base = run_walk_forward_benchmark(ds_base, benchmark_iters=5)
    rep_pert = run_walk_forward_benchmark(ds_pert, benchmark_iters=5)

    # All predictions on unobserved rows with eval_date <= target_day (including eval_date == target_day!)
    # must precede the day's WeightedCQR update and ignore same-day/future observed trades.
    assert rep_pert["unobserved_test"] == rep_base["unobserved_test"]


def test_shuffling_all_tables_and_mutating_pretest_ground_truth_invariance(
    small_sim_dataset: BondDataset,
    small_sim_baseline: dict,
) -> None:
    """Shuffling curve/trades/ground-truth and removing/mutating ground truth preserve observed results."""
    base_res = small_sim_baseline

    rng = random.Random(2026)
    shuf_curve = list(small_sim_dataset.yield_curve)
    shuf_trades = list(small_sim_dataset.bond_trades)
    shuf_gt = list(small_sim_dataset.ground_truth_unobserved)
    rng.shuffle(shuf_curve)
    rng.shuffle(shuf_trades)
    rng.shuffle(shuf_gt)

    shuf_res = run_walk_forward_benchmark(
        BondDataset(
            yield_curve=shuf_curve,
            bond_master=small_sim_dataset.bond_master,
            bond_trades=shuf_trades,
            ground_truth_unobserved=shuf_gt,
        ),
        benchmark_iters=5,
    )
    assert shuf_res["observed_test"] == base_res["observed_test"]
    for variant in ("raw_lgbm", "standard_cqr", "weighted_cqr"):
        for key, base_val in base_res["unobserved_test"][variant]["overall"].items():
            if isinstance(base_val, (int, float)):
                assert shuf_res["unobserved_test"][variant]["overall"][key] == pytest.approx(base_val, abs=1e-11)

    # Dropping ground_truth_unobserved completely must leave observed_test bit-for-bit identical
    no_gt_res = run_walk_forward_benchmark(
        BondDataset(
            yield_curve=small_sim_dataset.yield_curve,
            bond_master=small_sim_dataset.bond_master,
            bond_trades=small_sim_dataset.bond_trades,
            ground_truth_unobserved=[],
        ),
        benchmark_iters=5,
    )
    assert no_gt_res["observed_test"] == base_res["observed_test"]
    assert no_gt_res["unobserved_test"] == {}


def test_incomplete_trade_normalization_nonfinite_and_unknown_isin_rejection(
    small_sim_dataset: BondDataset,
) -> None:
    """Reject non-finite price/yield values and unknown ISINs cleanly during normalization."""
    from src.features.peers import normalize_observed_trades

    t0 = small_sim_dataset.bond_trades[0]
    for bad_trade in (
        replace(t0, clean_price=float("nan")),
        replace(t0, yield_pct=float("inf")),
        replace(t0, clean_price=-10.0, yield_pct=None),
    ):
        with pytest.raises(ValueError):
            normalize_observed_trades([bad_trade], small_sim_dataset.bond_master)

    with pytest.raises(KeyError, match="Unknown ISIN"):
        normalize_observed_trades([replace(t0, isin="INE_NONEXISTENT")], small_sim_dataset.bond_master)
