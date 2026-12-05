"""Small explicit fixtures shared by Phase 2 tests (no simulator assumptions)."""
from datetime import date, timedelta
from src.data.schema import BondMasterRecord, BondTradeRecord, YieldCurvePoint
from src.features.peers import FeatureEngine

EVAL = date(2025, 6, 16)


def bond(isin="TARGET", **changes):
    args = dict(isin=isin, issuer=isin, sector="Banking", rating="AAA",
                coupon_pct=6.0, coupon_freq=2, day_count="ACT/ACT",
                issue_date=date(2020, 6, 15), maturity_date=date(2032, 6, 15))
    args.update(changes)
    return BondMasterRecord(**args)


def trade(b, age=1, spread=100.0, when=None):
    return BondTradeRecord(when or EVAL - timedelta(days=age), b.isin, 100.0,
                           6.0 + spread / 100.0, 5.0)


def curves():
    return [YieldCurvePoint(EVAL - timedelta(days=i), t, 6.0)
            for i in range(100) for t in (1.0, 10.0, 30.0)]


def engine(bonds, trades, curve=None):
    return FeatureEngine.from_tables(curves() if curve is None else curve, bonds, trades)
