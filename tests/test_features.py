"""Causality, peer hierarchy, regime and adversarial feature contracts."""
from dataclasses import replace
from datetime import date, timedelta
import math
import numpy as np
import pandas as pd
import pytest
from src.data.schema import YieldCurvePoint, GroundTruthRecord
from src.features.peers import (FeatureEngine, FEATURE_COLUMNS, COLD_START_MASK_NAN_COLUMNS,
    ou_staleness_transform, tenor_bucket, compute_peer_sparsity, PEER_HALF_LIFE_DAYS)
from tests.phase2_helpers import bond, trade, curves, engine, EVAL


def assert_same(a,b):
    assert a.keys() == b.keys()
    np.testing.assert_array_equal(list(a.values()), list(b.values()))


@pytest.mark.parametrize("mutation", [False, True])
def test_strict_trade_causality_and_next_day_visibility(mutation):
    target = bond()
    issuer = bond("ISSUER", issuer=target.issuer)
    market = bond("MARKET", rating="BBB",sector="Telecom")
    bonds = [target,issuer,market]
    history = [trade(b, age=4) for b in bonds]
    future = [trade(b,when=EVAL+timedelta(days=d),spread=500) for b in bonds for d in (0,1)]
    before = engine(bonds,history + (future if mutation else []))
    after = engine(bonds,history + [replace(t,yield_pct=30.,trade_volume_cr=999.) for t in future])
    assert_same(before.build_features_single(target,EVAL),after.build_features_single(target,EVAL))
    tomorrow = after.build_features_single(target,EVAL+timedelta(days=1))
    assert tomorrow["days_since_last_trade"] == 1
    assert tomorrow["last_observed_spread_bps"] == pytest.approx(2400)
    w_old, w_new = 2**(-5/7), 2**(-1/7)
    assert tomorrow["peer_spread_bps"] == pytest.approx((100*w_old+2400*w_new)/(w_old+w_new))
    assert tomorrow["peer_spread_bps"] > before.build_features_single(target,EVAL)["peer_spread_bps"]


@pytest.mark.parametrize("level", range(1,7))
def test_peer_fallback_levels_and_target_exclusion(level):
    target = bond()
    kwargs = {1:dict(issuer=target.issuer),2:{},3:dict(sector="Telecom"),
              4:dict(maturity_date=date(2026,6,15)),5:dict(rating="BBB"),6:{}}[level]
    count = 1 if level in (1,5) else (0 if level==6 else 3)
    peers = [bond(f"P{i}",**kwargs) for i in range(count)]
    # Huge own trade must never enter peers, even at market-wide fallback.
    e = engine([target]+peers,[trade(target,spread=9000)]+[trade(p,spread=120) for p in peers])
    f=e.build_features_single(target,EVAL)
    assert f["peer_fallback_level"] == level
    assert f["peer_count"] == count
    if count:
        assert f["peer_spread_bps"] == pytest.approx(120)


def test_peer_threshold_and_lookback_boundaries():
    t,p = bond(),bond("P")
    for ages,level,count in [([1,2],5,2),([1,2,30],2,3),([1,2,31],5,2),([31],6,0)]:
        f=engine([t,p],[trade(p,age=a) for a in ages]).build_features_single(t,EVAL)
        assert (f["peer_fallback_level"],f["peer_count"]) == (level,count)


def test_time_decay_seven_day_half_life():
    t,p=bond(),bond("P",issuer="TARGET")
    f=engine([t,p],[trade(p,age=1,spread=200),trade(p,age=8,spread=50)]).build_features_single(t,EVAL)
    assert PEER_HALF_LIFE_DAYS == 7
    assert f["peer_spread_bps"] == pytest.approx((2*200+50)/3)
    assert f["peer_avg_age_days"] == pytest.approx((2*1+8)/3)


def test_cold_start_mask_and_ou_boundaries():
    t,p=bond(),bond("P")
    e=engine([t,p],[trade(p)])
    f=e.build_features_single(t,EVAL)
    assert f["is_cold_start"] == f["ou_staleness"] == 1.
    assert f["trade_count_30d"] == 0.
    for c in ("days_since_last_trade","last_observed_spread_bps"):
        assert math.isnan(f[c])
    for c in ("peer_spread_bps","anchor_spread_bps","regime_market_spread_5d_bps","benchmark_duration"):
        assert math.isfinite(f[c])
    values=[ou_staleness_transform(d) for d in (0,1,5,30,100,500)]
    assert all(0<=x<=1 for x in values) and np.all(np.diff(values)>0)
    assert ou_staleness_transform(float('inf')) == 1
    assert ou_staleness_transform(None) == ou_staleness_transform(float('nan')) == 1
    source=e.build_features_batch([(EVAL,p)])
    saved=source.copy(deep=True)
    masked=FeatureEngine.mask_to_cold_start(source)
    pd.testing.assert_frame_equal(source,saved)
    assert masked[list(COLD_START_MASK_NAN_COLUMNS)].isna().all().all()
    assert masked.iloc[0]["is_cold_start"] == masked.iloc[0]["ou_staleness"] == 1
    assert masked.iloc[0]["trade_count_30d"] == 0


def test_regime_shocks_are_causal_and_shift_signals():
    t,p=bond(),bond("P")
    history=[trade(p,age=a,spread=100) for a in range(1,29)]
    base=engine([t,p],history)
    shock_day=EVAL-timedelta(days=10)
    shock_curve=[replace(c,benchmark_yield_pct=9.) if c.date>=shock_day else c for c in curves()]
    shock_trades=[replace(x,yield_pct=9.+(300 if x.trade_date.day%2 else 600)/100)
                  if x.trade_date>=shock_day else x for x in history]
    shocked=engine([t,p],shock_trades,shock_curve)
    assert_same(base.build_features_single(t,shock_day-timedelta(days=1)),
                shocked.build_features_single(t,shock_day-timedelta(days=1)))
    a,b=base.build_features_single(t,EVAL),shocked.build_features_single(t,EVAL)
    for key in ("regime_curve_vol_20d_bps","regime_curve_shift_20d_bps",
                "regime_spread_iqr_20d_bps","regime_spread_trend_20d_bps"):
        assert b[key]>a[key],key
    assert b["regime_spread_iqr_20d_bps"] > 100.


@pytest.mark.parametrize("days,coupon,freq", [(1,6,2),(10958,6,2),(10958,0,0)])
def test_unseen_bonds_shocked_curve_and_batch_parity(days,coupon,freq):
    p=bond("P")
    e=engine([p],[trade(p)])
    unseen=bond("UNSEEN",maturity_date=EVAL+timedelta(days=days),coupon_pct=coupon,coupon_freq=freq)
    req=[(EVAL,unseen),(EVAL-timedelta(days=1),p)]
    batch=e.build_features_batch(req)
    assert tuple(batch.columns)==FEATURE_COLUMNS
    assert all(dtype==np.float64 for dtype in batch.dtypes)
    for i,(dt,b) in enumerate(req):
        np.testing.assert_array_equal(batch.iloc[i].values,list(e.build_features_single(b,dt).values()))
    f=e.build_features_single(unseen,EVAL,{1.:9.,10.:9.,30.:9.})
    assert f["benchmark_yield_pct"] == 9.
    allowed=set(COLD_START_MASK_NAN_COLUMNS)|{"issuer_peer_spread_bps"}
    assert all(math.isfinite(v) or (math.isnan(v) and k in allowed) for k,v in f.items())


def test_curve_backward_lookup_and_bucket_sparsity():
    t=bond()
    e=engine([t],[],[YieldCurvePoint(EVAL-timedelta(days=3),1.,6.),YieldCurvePoint(EVAL+timedelta(days=1),1.,9.)])
    assert e.get_curve_for_date(EVAL)=={1.:6.}
    assert e.get_curve_for_date(EVAL+timedelta(days=1))=={1.:9.}
    with pytest.raises(ValueError): e.get_curve_for_date(EVAL-timedelta(days=4))
    assert [tenor_bucket(x) for x in (0,1.999,2,4.999,5,9.999,10,30)] == [0,0,1,1,2,2,3,3]
    assert compute_peer_sparsity(6,0)==1
    assert compute_peer_sparsity(1,10)<compute_peer_sparsity(1,1)<compute_peer_sparsity(5,1)


def test_observed_and_ground_truth_targets_units_and_order():
    t,p=bond(),bond("P")
    trades=[trade(t,age=2,spread=110),trade(p,age=1,spread=210)]
    e=engine([t,p],trades)
    X,s,y,px=e.compute_observed_targets(trades)
    np.testing.assert_allclose(s,[110,210]); np.testing.assert_allclose(y,[7.1,8.1])
    np.testing.assert_array_equal(px,[100,100])
    pd.testing.assert_frame_equal(X,e.build_features_batch([(t.trade_date,e.bond_by_isin[t.isin]) for t in trades]))
    records=[GroundTruthRecord(EVAL,t.isin,150,7.5,95)]
    X,s,y,px=e.compute_ground_truth_targets(records)
    np.testing.assert_array_equal(s,[150]); np.testing.assert_array_equal(y,[7.5]); np.testing.assert_array_equal(px,[95])
    assert len(X)==1
