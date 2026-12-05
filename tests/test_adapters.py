"""Tests for offline FBIL, NSE/BSE, and Kaggle CSV adapters."""

from datetime import date
from pathlib import Path
import tempfile
import unittest

from bond_pipeline.adapters import (
    ingest_fbil_yield_curve,
    ingest_kaggle_corporate_bonds,
    ingest_nse_bse_trades,
)
from bond_pipeline.schema import STANDARD_TENORS, BondDataset
from bond_pipeline.validation import validate_dataset

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "sample_inputs"


class AdapterTests(unittest.TestCase):
    def test_fbil_wide_sample_ingestion(self) -> None:
        points = ingest_fbil_yield_curve(SAMPLES_DIR / "fbil_gsec_sample.csv")
        self.assertEqual(len(points), 3 * len(STANDARD_TENORS))
        tenors = {p.tenor_years for p in points}
        self.assertEqual(tenors, set(STANDARD_TENORS))
        day1_10y = [p.benchmark_yield_pct for p in points if p.date == date(2025, 5, 15) and p.tenor_years == 10.0]
        self.assertEqual(day1_10y, [7.31])

    def test_fbil_long_and_matrix_layouts_with_resampling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            long_csv = Path(tmp) / "fbil_long.csv"
            long_csv.write_text(
                "Date,Tenor,Par Yield (%)\n"
                "2025-05-15,3M,5.84\n"
                "2025-05-15,1Y,6.60\n"
                "2025-05-15,5Y,7.10\n"
                "2025-05-15,15Y,7.40\n",
                encoding="utf-8",
            )
            pts = ingest_fbil_yield_curve(long_csv, resample_to_standard_tenors=True)
            self.assertEqual(len(pts), len(STANDARD_TENORS))
            # Piecewise constant-forward interpolation between 1Y (6.60) and 5Y (7.10) at 3Y -> 7.0167
            y_3y = [p.benchmark_yield_pct for p in pts if p.tenor_years == 3.0][0]
            self.assertAlmostEqual(y_3y, 7.0167, places=4)

    def test_nse_bse_ingestion_vwap_aggregation_and_filename_date(self) -> None:
        master, trades = ingest_nse_bse_trades(SAMPLES_DIR / "nse_corpbond15052025.csv")
        self.assertEqual(len(master), 4)
        self.assertEqual(len(trades), 4)

        # INE001A07SW1 had two fills (2500L @ 101.40/7.60 and 7500L @ 101.60/7.55)
        hdfc_trade = [t for t in trades if t.isin == "INE001A07SW1"][0]
        self.assertEqual(hdfc_trade.trade_date, date(2025, 5, 15))
        self.assertAlmostEqual(hdfc_trade.trade_volume_cr, 100.0, places=4)
        self.assertAlmostEqual(hdfc_trade.clean_price or 0.0, 101.55, places=4)
        self.assertAlmostEqual(hdfc_trade.yield_pct or 0.0, 7.5625, places=4)

        # Combine with FBIL curve and run full validator
        yc = ingest_fbil_yield_curve(SAMPLES_DIR / "fbil_gsec_sample.csv")
        validate_dataset(BondDataset(yield_curve=yc, bond_master=master, bond_trades=trades))

    def test_kaggle_ingestion_solves_missing_price_or_yield(self) -> None:
        master, trades = ingest_kaggle_corporate_bonds(SAMPLES_DIR / "kaggle_bonds_sample.csv")
        self.assertEqual(len(master), 4)
        self.assertEqual(len(trades), 5)
        for t in trades:
            self.assertIsNotNone(t.clean_price)
            self.assertIsNotNone(t.yield_pct)
            self.assertGreater(t.trade_volume_cr, 0.0)

        yc = ingest_fbil_yield_curve(SAMPLES_DIR / "fbil_gsec_sample.csv")
        validate_dataset(BondDataset(yield_curve=yc, bond_master=master, bond_trades=trades))


if __name__ == "__main__":
    unittest.main()
