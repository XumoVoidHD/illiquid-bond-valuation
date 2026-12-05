"""Hand-computed metrics and full supplied-data walk-forward/CLI acceptance tests."""
import json
import math
from pathlib import Path
import numpy as np
import pytest
from src.data.pipeline import load_dataset
from src.evaluation.benchmarks import (compute_picp, compute_sharpness, compute_winkler_score,
    compute_pinball_loss, compute_point_metrics, evaluate_predictions,
    compute_temporal_split_dates, run_walk_forward_benchmark, format_benchmark_report)
from src.main import main


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(input_dir=Path("data"),print_report=False)


@pytest.fixture(scope="module")
def report(dataset):
    return run_walk_forward_benchmark(dataset,benchmark_iters=50)


def test_exact_metric_values():
    y=np.array([-1.,1.,3.]); lo=np.zeros(3); hi=np.full(3,2.)
    assert compute_picp(y,lo,hi)==pytest.approx(1/3)
    assert compute_picp(np.array([0.,2.]),lo[:2],hi[:2])==1
    assert compute_sharpness(lo,hi)==2
    assert compute_winkler_score(y,lo,hi,alpha=.1)==pytest.approx((22+2+22)/3)
    assert compute_winkler_score(y[1:2],lo[:1],hi[:1])==2
    assert compute_pinball_loss(np.array([0.,4.]),np.array([2.,2.]),.25)==1
    assert compute_pinball_loss(y,lo,.5)==compute_pinball_loss(lo,y,.5)
    assert compute_pinball_loss(np.array([0.,4.]),np.array([4.,0.]),.5)==2
    m=compute_point_metrics(np.array([1.,2.,3.]),np.array([2.,0.,3.]))
    assert m==pytest.approx(dict(mae=1.,rmse=math.sqrt(5/3),bias=-1/3))


def test_empty_metrics_and_validation():
    a=np.array([])
    assert math.isnan(compute_picp(a,a,a))
    assert math.isnan(compute_sharpness(a,a))
    assert math.isnan(compute_winkler_score(a,a,a))
    assert math.isnan(compute_pinball_loss(a,a,.5))
    assert all(math.isnan(v) for v in compute_point_metrics(a,a).values())
    assert evaluate_predictions(a,a,np.empty((0,9)),np.empty((0,9)))=={"count":0}
    for alpha in (0,1):
        with pytest.raises(ValueError): compute_winkler_score(a,a,a,alpha)
        with pytest.raises(ValueError): compute_pinball_loss(a,a,alpha)


def test_temporal_splits_are_strict_disjoint_and_exhaustive(dataset):
    s=compute_temporal_split_dates(dataset.yield_curve)
    assert s.min_date<s.train_end<s.calib_end<s.stress_start<s.max_date
    dates=np.array([x.trade_date.toordinal() for x in dataset.bond_trades])
    masks=[dates<s.train_end.toordinal(),(dates>=s.train_end.toordinal())&(dates<s.calib_end.toordinal()),dates>=s.calib_end.toordinal()]
    assert all(np.any(m) for m in masks)
    np.testing.assert_array_equal(np.sum(masks,axis=0),np.ones(len(dates)))
    assert all(isinstance(v,str) for v in s.to_dict().values())
    with pytest.raises(ValueError): compute_temporal_split_dates([])


@pytest.mark.parametrize("population",["observed_test","unobserved_test"])
def test_walk_forward_population_coverage_and_stress_advantage(report,population):
    variants=report[population]
    for name in ("raw_lgbm","standard_cqr","weighted_cqr"):
        assert {"overall","by_staleness","by_regime","by_rating_tier"}<=variants[name].keys()
        assert variants[name]["overall"]["count"]>0
        assert {"normal","stress"}==variants[name]["by_regime"].keys()
        assert {"AAA","AA","A","BBB"}==variants[name]["by_rating_tier"].keys()
    w=variants["weighted_cqr"]
    assert .86<=w["overall"]["picp_90"]<=.94
    for other in ("raw_lgbm","standard_cqr"):
        assert w["by_regime"]["stress"]["picp_90"]>variants[other]["by_regime"]["stress"]["picp_90"]


def test_real_pipeline_stale_and_cold_intervals_wider_than_fresh(report):
    slices=report["unobserved_test"]["weighted_cqr"]["by_staleness"]
    for name in ("fresh_1_5d","stale_31_plus_d","cold_start"):
        assert slices[name]["count"]>0
    fresh=slices["fresh_1_5d"]["sharpness_90_bps"]
    assert slices["stale_31_plus_d"]["sharpness_90_bps"]>fresh
    assert slices["cold_start"]["sharpness_90_bps"]>fresh


def test_benchmark_performance_and_readable_report(report):
    p=report["performance"]
    for field,value in p.items():
        assert math.isfinite(value) and value>0,field
    assert p["single_bond_p50_ms"]<2.
    assert p["end_to_end_seconds"]<60.
    assert p["benchmark_iters"]==50
    text=format_benchmark_report(report)
    for word in ("Observed","Unobserved","weighted_cqr","Latency","Stress"):
        assert word in text


def test_cli_end_to_end_json(tmp_path,capsys):
    output=tmp_path/"nested"/"report.json"
    assert main(["--data-dir","data","--output",str(output),"--benchmark-iters","20"])==0
    result=json.loads(output.read_text())
    assert result["observed_test"]["weighted_cqr"]["overall"]["count"]>0
    assert result["unobserved_test"]["weighted_cqr"]["overall"]["count"]>0
    assert result["performance"]["benchmark_iters"]==20
    assert "Saved benchmark report" in capsys.readouterr().out
