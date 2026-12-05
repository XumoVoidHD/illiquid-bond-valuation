"""End-to-end integration tests for simulation, ingestion, CSV round-trip, and CLI."""

from collections import defaultdict
from datetime import date
from pathlib import Path
import tempfile
import unittest

from bond_pipeline.pipeline import (
    ingest_real_datasets,
    load_dataset,
    main,
    run_simulation_pipeline,
)
from bond_pipeline.pricing import (
    accrued_interest,
    clean_price_from_yield,
    dirty_price,
    interpolate_curve,
)
from bond_pipeline.schema import (
    BOND_MASTER_COLUMNS,
    BOND_TRADES_COLUMNS,
    GROUND_TRUTH_COLUMNS,
    VALID_SENIORITIES,
    YIELD_CURVE_COLUMNS,
)
from bond_pipeline.simulator import SimulationConfig, simulate_bond_market

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "sample_inputs"


class PipelineIntegrationTests(unittest.TestCase):
    def test_simulate_save_and_reload_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds, summary = run_simulation_pipeline(
                output_dir=tmp,
                config=SimulationConfig(seed=7, months=6, num_issuers=20, num_bonds=40),
                print_report=False,
            )
            self.assertEqual(summary.total_bonds, 40)

            # Verify exact CSV headers
            yc_header = (Path(tmp) / "yield_curve.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
            bm_header = (Path(tmp) / "bond_master.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
            bt_header = (Path(tmp) / "bond_trades.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
            gt_header = (Path(tmp) / "ground_truth_unobserved.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
            self.assertEqual(tuple(yc_header), YIELD_CURVE_COLUMNS)
            self.assertEqual(tuple(bm_header), BOND_MASTER_COLUMNS)
            self.assertEqual(tuple(bt_header), BOND_TRADES_COLUMNS)
            self.assertEqual(tuple(gt_header), GROUND_TRUTH_COLUMNS)

            reloaded = load_dataset(tmp, print_report=False)
            self.assertEqual(reloaded.yield_curve, ds.yield_curve)
            self.assertEqual(reloaded.bond_master, ds.bond_master)
            self.assertEqual(reloaded.bond_trades, ds.bond_trades)
            self.assertEqual(reloaded.ground_truth_unobserved, ds.ground_truth_unobserved)

            for bond in reloaded.bond_master:
                self.assertGreater(bond.issue_size_cr, 0.0)
                self.assertIn(bond.seniority, VALID_SENIORITIES)

    def test_ingest_real_samples_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nse_out = Path(tmp) / "nse"
            ds_nse, sum_nse = ingest_real_datasets(
                fbil_paths=SAMPLES_DIR / "fbil_gsec_sample.csv",
                trades_paths=SAMPLES_DIR / "nse_corpbond15052025.csv",
                source_type="nse_bse",
                output_dir=nse_out,
                print_report=False,
            )
            self.assertEqual(sum_nse.total_bonds, 4)
            self.assertEqual(len(ds_nse.bond_trades), 4)
            self.assertTrue(all(b.seniority == "Senior" and b.issue_size_cr == 500.0 for b in ds_nse.bond_master))

            kag_out = Path(tmp) / "kaggle"
            ds_kag, sum_kag = ingest_real_datasets(
                fbil_paths=SAMPLES_DIR / "fbil_gsec_sample.csv",
                trades_paths=SAMPLES_DIR / "kaggle_bonds_sample.csv",
                source_type="kaggle",
                output_dir=kag_out,
                print_report=False,
            )
            self.assertEqual(sum_kag.total_bonds, 4)
            self.assertEqual(len(ds_kag.bond_trades), 5)
            self.assertTrue(all(b.seniority == "Senior" and b.issue_size_cr == 500.0 for b in ds_kag.bond_master))

    def test_textbook_bond_math_parity(self) -> None:
        settle = date(2017, 1, 5)
        issue = date(2012, 11, 15)
        maturity = date(2017, 11, 15)
        dp = dirty_price(settle, issue, maturity, 3.0, 2, "ACT/ACT", 4.0)
        ai = accrued_interest(settle, issue, maturity, 3.0, 2, "ACT/ACT")
        cp = clean_price_from_yield(settle, issue, maturity, 3.0, 2, "ACT/ACT", 4.0)
        self.assertAlmostEqual(dp, 99.583, delta=1e-2)
        self.assertAlmostEqual(ai, 0.4227, delta=1e-2)
        self.assertAlmostEqual(cp, 99.160, delta=1e-2)

    def test_curve_clamping_and_positivity(self) -> None:
        curve = {
            0.25: 5.80,
            0.50: 6.20,
            1.00: 6.60,
            2.00: 6.75,
            3.00: 6.90,
            5.00: 7.10,
            7.00: 7.20,
            10.00: 7.30,
            15.00: 7.40,
        }
        self.assertAlmostEqual(interpolate_curve(curve, 30.0), 7.40, places=6)
        self.assertAlmostEqual(interpolate_curve(curve, 0.10), 5.80, places=6)
        for t in (0.35, 0.75, 1.5, 4.0, 8.5, 12.0, 25.0, 30.0):
            y = interpolate_curve(curve, t)
            self.assertGreater(y, 0.0)
            self.assertLessEqual(y, 7.40 + 1e-9)

    def test_cir_strict_spread_positivity(self) -> None:
        ds = simulate_bond_market(SimulationConfig(seed=42))
        curve_by_date: dict[date, dict[float, float]] = defaultdict(dict)
        for pt in ds.yield_curve:
            curve_by_date[pt.date][pt.tenor_years] = pt.benchmark_yield_pct
        bond_by_isin = {b.isin: b for b in ds.bond_master}

        self.assertGreater(len(ds.bond_trades), 0)
        for t in ds.bond_trades:
            self.assertIsNotNone(t.yield_pct)
            b = bond_by_isin[t.isin]
            rem_years = max(0.05, (b.maturity_date - t.trade_date).days / 365.25)
            bench = interpolate_curve(curve_by_date[t.trade_date], rem_years)
            self.assertGreater((t.yield_pct or 0.0) - bench, 0.0)

        self.assertGreater(len(ds.ground_truth_unobserved), 0)
        for gt in ds.ground_truth_unobserved:
            self.assertGreater(gt.true_spread_bps, 0.0)
            b = bond_by_isin[gt.isin]
            rem_years = max(0.05, (b.maturity_date - gt.eval_date).days / 365.25)
            bench = interpolate_curve(curve_by_date[gt.eval_date], rem_years)
            self.assertGreater(gt.true_yield_pct - bench, 0.0)

    def test_unobserved_ground_truth_disjointness_and_cold_start_coverage(self) -> None:
        ds = simulate_bond_market(SimulationConfig(seed=42))
        observed_keys = {(t.trade_date, t.isin) for t in ds.bond_trades}
        gt_keys = {(r.eval_date, r.isin) for r in ds.ground_truth_unobserved}
        self.assertEqual(len(gt_keys), len(ds.ground_truth_unobserved))
        self.assertTrue(observed_keys.isdisjoint(gt_keys))

        traded_isins = {t.isin for t in ds.bond_trades}
        cold_start_isins = {b.isin for b in ds.bond_master} - traded_isins
        gt_isins = {r.isin for r in ds.ground_truth_unobserved}
        self.assertGreater(len(cold_start_isins), 0)
        self.assertTrue(cold_start_isins.issubset(gt_isins))

    def test_cli_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc_sim = main(["simulate", "--output-dir", tmp, "--months", "3", "--num-issuers", "15", "--num-bonds", "30"])
            self.assertEqual(rc_sim, 0)
            rc_val = main(["validate", "--input-dir", tmp])
            self.assertEqual(rc_val, 0)


if __name__ == "__main__":
    unittest.main()
