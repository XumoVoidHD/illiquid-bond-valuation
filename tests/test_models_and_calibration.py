"""Quantile model, native fast prediction, serialization and conformal contracts."""
import gc
import pickle
import joblib
import numpy as np
import pandas as pd
import pytest
from src.features.peers import FeatureEngine, FEATURE_COLUMNS
from src.models.quantile_model import QuantileSpreadModel, QUANTILES, SPREAD_FLOOR_BPS
from src.models.calibration import (StandardCQR, WeightedCQR, enforce_interval_nesting,
    compute_guardrail_half_widths, weighted_conformal_quantile, CONFIDENCE_LEVELS)


def base(n):
    return np.tile(np.array([80,85,90,95,100,105,110,115,120.]),(n,1))


@pytest.fixture(scope="module")
def trained():
    rng=np.random.default_rng(42)
    X=pd.DataFrame(rng.normal(size=(160,len(FEATURE_COLUMNS))),columns=FEATURE_COLUMNS)
    X["anchor_spread_bps"]=100+rng.normal(0,15,len(X))
    X["ex_issuer_peer_spread_bps"]=X["anchor_spread_bps"]
    X["is_cold_start"]=0.
    X["peer_sparsity_score"]=0.3
    y=X["anchor_spread_bps"].values+10*X["rem_years"].values+rng.normal(0,3,len(X))
    m=QuantileSpreadModel(n_estimators=20,min_child_samples=5).fit(X,y)
    return X,y,m


def test_model_shape_floor_nan_handling_and_determinism(trained):
    X,y,m=trained
    cold=FeatureEngine.mask_to_cold_start(X.iloc[:10])
    cases=pd.concat([X,cold],ignore_index=True)
    pred=m.predict_quantiles(cases)
    assert pred.shape==(170,9) and np.isfinite(pred).all()
    assert np.all(np.diff(pred,axis=1)>=0) and np.min(pred)>1
    m2=QuantileSpreadModel(n_estimators=20,min_child_samples=5).fit(X,y)
    np.testing.assert_array_equal(pred,m2.predict_quantiles(cases))
    low=X.iloc[:10].copy(); low["anchor_spread_bps"]=-10000
    assert np.all(m.predict_quantiles(low)==SPREAD_FLOOR_BPS)
    tiny=QuantileSpreadModel(n_estimators=3).fit(X,np.full(len(X),-5.))
    assert np.all(tiny.predict_quantiles(X)>1.)
    assert m.predict_quantiles(X.iloc[:0]).shape==(0,9)


def test_single_row_fast_matches_batch_and_serialization(trained,tmp_path):
    X,_,m=trained
    rows=pd.concat([X.iloc[:5],FeatureEngine.mask_to_cold_start(X.iloc[5:10])])
    expected=m.predict_quantiles(rows)
    assert len(m._fast_handles_)==9  # Exercise C API, not just its fallback.
    for i,(_,row) in enumerate(rows.iterrows()):
        np.testing.assert_allclose(list(m.predict_single(row.to_dict()).values()),expected[i],rtol=0,atol=1e-10)
    for _ in range(3):
        clone=pickle.loads(pickle.dumps(m))
        path=tmp_path/"model.joblib"; joblib.dump(m,path)
        other=joblib.load(path)
        for restored in (clone,other):
            np.testing.assert_array_equal(restored.predict_quantiles(rows),expected)
            np.testing.assert_allclose(list(restored.predict_single(rows.iloc[0]).values()),expected[0],rtol=0,atol=1e-10)
            assert len(restored._fast_handles_)==9
        del clone,other,restored
        gc.collect()
    # Refit must release the previous native configs and reinitialize safely.
    m._free_fast_handles()
    assert not m._fast_handles_
    m._init_fast_handles()
    np.testing.assert_array_equal(m.predict_quantiles(rows),expected)


def test_nesting_repairs_crossing_and_floor_without_mutation():
    a=np.array([[120,130,-5,140,100,80,60,40,20],[-8]*9],dtype=float)
    saved=a.copy(); out=enforce_interval_nesting(a)
    np.testing.assert_array_equal(a,saved)
    assert np.all(np.diff(out,axis=1)>=0) and out.min()>=1.01
    assert out[0,4]==100
    assert enforce_interval_nesting(np.empty((0,9))).shape==(0,9)
    with pytest.raises(ValueError): enforce_interval_nesting(np.zeros((3,8)))


@pytest.mark.parametrize("kind",[StandardCQR,WeightedCQR])
@pytest.mark.parametrize("ou,sp",[(0.,0.1),(0.5,0.5),(1.,1.),(float('nan'),float('nan'))])
def test_calibration_single_batch_parity(kind,ou,sp):
    y=100+np.random.default_rng(4).normal(0,15,200)
    c=kind(use_guardrail=True)
    kwargs={"dates_cal":np.arange(200)} if kind is WeightedCQR else {}
    c.fit(y,base(200),ou_staleness_cal=np.full(200,0.2),peer_sparsity_cal=np.full(200,0.3),**kwargs)
    batch=c.calibrate(base(1),[ou],[sp])[0]
    single=c.calibrate_single(dict(zip(QUANTILES,base(1)[0])),ou,sp)
    np.testing.assert_allclose(list(single.values()),batch,atol=1e-12,rtol=0)


@pytest.mark.parametrize("kind",[StandardCQR,WeightedCQR])
@pytest.mark.parametrize("axis",["ou","sparsity"])
def test_guardrail_strict_width_monotonicity(kind,axis):
    c=kind(use_guardrail=True)
    y=100+np.random.default_rng(123).normal(0,20,500)
    c.fit(y,base(500),**({"dates_cal":np.arange(500)} if kind is WeightedCQR else {}))
    ou=np.array([0.,0.5,1.]) if axis=="ou" else np.full(3,0.2)
    sp=np.array([0.1,0.5,1.]) if axis=="sparsity" else np.full(3,0.1)
    out=c.calibrate(base(3),ou,sp)
    for level,(lo,hi) in zip(CONFIDENCE_LEVELS,[(3,5),(2,6),(1,7),(0,8)]):
        assert np.all(np.diff(compute_guardrail_half_widths(ou,sp,level))>0)
        assert np.all(np.diff(out[:,hi]-out[:,lo])>0)


def test_weighted_regime_adaptation_after_observed_updates():
    rng=np.random.default_rng(12345)
    calm=200+rng.normal(0,5,1000)
    stress=200+rng.normal(0,40,600)
    test=200+rng.normal(0,40,10000)
    def q(n): return base(n)+100
    frozen=StandardCQR().fit(calm,q(len(calm)))
    adaptive=WeightedCQR(use_guardrail=False).fit(calm,q(len(calm)),np.repeat(np.arange(100),10))
    pre=adaptive.calibrate(q(1))[0]
    adaptive.update(stress,q(len(stress)),np.repeat(np.arange(100,160),10))
    post=adaptive.calibrate(q(len(test)))
    standard=frozen.calibrate(q(len(test)))
    cov=lambda a: np.mean((test>=a[:,1])&(test<=a[:,7]))
    assert post[0,7]-post[0,1]>3*(pre[7]-pre[1])
    assert cov(post)>cov(standard)+0.4
    assert cov(post)>0.85


@pytest.mark.parametrize("kind",[StandardCQR,WeightedCQR])
def test_exchangeable_finite_sample_coverage(kind):
    rng=np.random.default_rng(222)
    y=200+rng.normal(0,20,4000); test=200+rng.normal(0,20,20000)
    c=kind(**({"decay_gamma":1.,"max_window_days":None,"use_guardrail":False} if kind is WeightedCQR else {}))
    c.fit(y,base(len(y))+100,**({"dates_cal":np.zeros(len(y),dtype=int)} if kind is WeightedCQR else {}))
    pred=c.calibrate(base(len(test))+100)
    coverage=np.mean((test>=pred[:,1])&(test<=pred[:,7]))
    assert 0.88<=coverage<=0.92


def test_weighted_quantile_order_statistic_and_invalid_inputs():
    # ceil((n+1)*(1-alpha)) = 3 for n=4, alpha=.4.
    scores=np.array([0.,10.,20.,30.])
    assert weighted_conformal_quantile(scores,None,.4)==20.
    assert weighted_conformal_quantile(scores,np.array([1.,1.,1.,100.]),.1)==30.
    for scores,weights,alpha in [(np.array([]),None,.1),(scores,None,0),(scores,np.ones(2),.1)]:
        with pytest.raises(ValueError): weighted_conformal_quantile(scores,weights,alpha)
    with pytest.raises(RuntimeError): StandardCQR().calibrate(base(1))
    with pytest.raises(ValueError): WeightedCQR(decay_gamma=0)
    with pytest.raises(ValueError): WeightedCQR(max_window_days=0)


@pytest.mark.parametrize("kind", [StandardCQR,WeightedCQR])
def test_guardrails_enter_scores_before_conformal_fit(kind):
    c=kind(use_guardrail=True)
    n=50; ou=np.full(n,0.5); sp=np.full(n,0.3)
    c.fit(np.full(n,125.),base(n),ou_staleness_cal=ou,peer_sparsity_cal=sp,
          **({"dates_cal":np.arange(n)} if kind is WeightedCQR else {}))
    hw=float(compute_guardrail_half_widths(.5,.3,.9))
    assert c.adjustments_[.9]==pytest.approx(10.-hw)
    # The guardrail must not be counted twice: identical calibration metadata
    # recovers the observed nonconformity boundary exactly.
    assert c.calibrate(base(1),[.5],[.3])[0,7]==pytest.approx(125.)


def test_weighted_rolling_window_discards_expired_scores():
    c=WeightedCQR(max_window_days=10,use_guardrail=False)
    c.fit(np.array([200.,110.]),base(2),np.array([0,20]))
    np.testing.assert_array_equal(c._ordinals,[20])
    before=c.calibrate(base(1)).copy()
    assert c.update(np.array([]),np.empty((0,9)),np.array([],dtype=int)) is c
    np.testing.assert_array_equal(c.calibrate(base(1)),before)
    c.update(np.array([150.]),base(1),np.array([31]))
    np.testing.assert_array_equal(c._ordinals,[31])
    assert c.calibrate(base(1))[0,7]>before[0,7]
