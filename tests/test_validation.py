"""Tests for strict dataset validation and summary reporting."""

from datetime import date
import unittest

from bond_pipeline.schema import (
    BondDataset,
    BondMasterRecord,
    BondTradeRecord,
    GroundTruthRecord,
    YieldCurvePoint,
)
from bond_pipeline.validation import ValidationError, compute_summary, validate_dataset


def _valid_dataset() -> BondDataset:
    return BondDataset(
        yield_curve=[
            YieldCurvePoint(date=date(2025, 5, 15), tenor_years=1.0, benchmark_yield_pct=6.6),
            YieldCurvePoint(date=date(2025, 5, 15), tenor_years=5.0, benchmark_yield_pct=7.1),
        ],
        bond_master=[
            BondMasterRecord(
                isin="INE001A07XX1",
                issuer="Alpha Corp",
                sector="PSU",
                rating="AAA",
                coupon_pct=7.5,
                coupon_freq=1,
                day_count="ACT/ACT",
                issue_date=date(2023, 1, 1),
                maturity_date=date(2030, 1, 1),
                face_value=100.0,
            ),
            BondMasterRecord(
                isin="INE002A07YY2",
                issuer="Beta Infra",
                sector="Infrastructure",
                rating="BBB",
                coupon_pct=0.0,
                coupon_freq=0,
                day_count="ACT/365",
                issue_date=date(2024, 1, 1),
                maturity_date=date(2029, 1, 1),
                face_value=100.0,
            ),
        ],
        bond_trades=[
            BondTradeRecord(
                trade_date=date(2025, 5, 1),
                isin="INE001A07XX1",
                clean_price=101.25,
                yield_pct=7.18,
                trade_volume_cr=25.0,
            ),
            BondTradeRecord(
                trade_date=date(2025, 5, 15),
                isin="INE001A07XX1",
                clean_price=None,
                yield_pct=None,
                trade_volume_cr=10.0,
            ),
        ],
    )


class ValidationTests(unittest.TestCase):
    def test_valid_dataset_with_nullable_eval_fields_and_cold_start(self) -> None:
        ds = _valid_dataset()
        validate_dataset(ds)
        summary = compute_summary(ds)
        self.assertEqual(summary.total_bonds, 2)
        self.assertEqual(summary.total_issuers, 2)
        self.assertEqual(summary.total_trades, 2)
        self.assertEqual(summary.cold_start_bonds, 1)
        self.assertAlmostEqual(summary.cold_start_pct, 50.0)
        self.assertAlmostEqual(summary.days_between_trades_median or 0.0, 14.0)

    def test_rejects_unknown_isin_in_trades(self) -> None:
        ds = _valid_dataset()
        ds.bond_trades.append(
            BondTradeRecord(
                trade_date=date(2025, 5, 16),
                isin="INE999Z99999",
                clean_price=100.0,
                yield_pct=7.5,
                trade_volume_cr=5.0,
            )
        )
        with self.assertRaises(ValidationError) as ctx:
            validate_dataset(ds)
        self.assertIn("unknown isin", str(ctx.exception))

    def test_rejects_date_ordering_violation(self) -> None:
        ds = _valid_dataset()
        ds.bond_trades.append(
            BondTradeRecord(
                trade_date=date(2030, 1, 1),  # equal to maturity_date (violates < maturity_date)
                isin="INE001A07XX1",
                clean_price=100.0,
                yield_pct=7.5,
                trade_volume_cr=5.0,
            )
        )
        with self.assertRaises(ValidationError) as ctx:
            validate_dataset(ds)
        self.assertIn("date ordering violated", str(ctx.exception))

    def test_rejects_duplicate_trade_date_isin(self) -> None:
        ds = _valid_dataset()
        ds.bond_trades.append(
            BondTradeRecord(
                trade_date=date(2025, 5, 1),
                isin="INE001A07XX1",
                clean_price=101.3,
                yield_pct=7.17,
                trade_volume_cr=12.0,
            )
        )
        with self.assertRaises(ValidationError) as ctx:
            validate_dataset(ds)
        self.assertIn("duplicate (trade_date, isin)", str(ctx.exception))

    def test_rejects_invalid_enums_and_non_positive_numbers(self) -> None:
        ds = _valid_dataset()
        ds.bond_master[0] = BondMasterRecord(
            isin="INE001A07XX1",
            issuer="Alpha Corp",
            sector="InvalidSector",
            rating="C",
            coupon_pct=7.5,
            coupon_freq=1,
            day_count="30/365",
            issue_date=date(2023, 1, 1),
            maturity_date=date(2030, 1, 1),
            face_value=-100.0,
            issue_size_cr=0.0,
            seniority="Equity",
        )
        ds.bond_trades[0] = BondTradeRecord(
            trade_date=date(2025, 5, 1),
            isin="INE001A07XX1",
            clean_price=-98.0,
            yield_pct=7.18,
            trade_volume_cr=0.0,
        )
        with self.assertRaises(ValidationError) as ctx:
            validate_dataset(ds)
        msg = str(ctx.exception)
        self.assertIn("invalid sector", msg)
        self.assertIn("invalid rating", msg)
        self.assertIn("invalid day_count", msg)
        self.assertIn("face_value must be positive", msg)
        self.assertIn("issue_size_cr must be positive", msg)
        self.assertIn("invalid seniority", msg)
        self.assertIn("clean_price must be positive", msg)
        self.assertIn("trade_volume_cr must be positive", msg)

    def test_rejects_weekend_trade_negative_spread_and_gt_overlap(self) -> None:
        ds = _valid_dataset()
        # 2025-05-17 is a Saturday
        ds.bond_trades.append(
            BondTradeRecord(
                trade_date=date(2025, 5, 17),
                isin="INE002A07YY2",
                clean_price=95.0,
                yield_pct=7.8,
                trade_volume_cr=5.0,
            )
        )
        # Negative implied credit spread vs 2025-05-15 curve (~7.05)
        ds.bond_trades.append(
            BondTradeRecord(
                trade_date=date(2025, 5, 15),
                isin="INE002A07YY2",
                clean_price=105.0,
                yield_pct=5.5,
                trade_volume_cr=5.0,
            )
        )
        # Ground truth overlapping observed trade on (2025-05-15, INE001A07XX1)
        ds.ground_truth_unobserved.append(
            GroundTruthRecord(
                eval_date=date(2025, 5, 15),
                isin="INE001A07XX1",
                true_spread_bps=65.0,
                true_yield_pct=7.75,
                true_clean_price=99.1,
            )
        )
        with self.assertRaises(ValidationError) as ctx:
            validate_dataset(ds)
        msg = str(ctx.exception)
        self.assertIn("not a weekday", msg)
        self.assertIn("implied credit spread must be > 0", msg)
        self.assertIn("overlaps observed bond_trades", msg)


if __name__ == "__main__":
    unittest.main()
