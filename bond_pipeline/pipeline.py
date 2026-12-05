"""Pipeline orchestration, dataset I/O, and CLI entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Literal

from bond_pipeline.adapters import (
    ingest_fbil_yield_curve,
    ingest_kaggle_corporate_bonds,
    ingest_nse_bse_trades,
)
from bond_pipeline.schema import (
    BondDataset,
    read_bond_master_csv,
    read_bond_trades_csv,
    read_ground_truth_csv,
    read_yield_curve_csv,
    write_bond_master_csv,
    write_bond_trades_csv,
    write_ground_truth_csv,
    write_yield_curve_csv,
)
from bond_pipeline.simulator import SimulationConfig, simulate_bond_market
from bond_pipeline.validation import (
    DatasetSummary,
    compute_summary,
    format_summary_report,
    validate_dataset,
)


def save_dataset(
    dataset: BondDataset,
    output_dir: str | Path,
    print_report: bool = True,
) -> DatasetSummary:
    """Validate *dataset*, write the three standardized CSV files, and compute summary."""
    validate_dataset(dataset)
    summary = compute_summary(dataset)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_yield_curve_csv(dataset.yield_curve, out / "yield_curve.csv")
    write_bond_master_csv(dataset.bond_master, out / "bond_master.csv")
    write_bond_trades_csv(dataset.bond_trades, out / "bond_trades.csv")
    gt_path = out / "ground_truth_unobserved.csv"
    if dataset.ground_truth_unobserved:
        write_ground_truth_csv(dataset.ground_truth_unobserved, gt_path)
    elif gt_path.exists():
        gt_path.unlink()

    if print_report:
        print(format_summary_report(summary))
    return summary


def load_dataset(
    input_dir: str | Path,
    print_report: bool = True,
) -> BondDataset:
    """Load standardized CSVs from *input_dir* and enforce strict validation before returning."""
    root = Path(input_dir)
    gt_path = root / "ground_truth_unobserved.csv"
    dataset = BondDataset(
        yield_curve=read_yield_curve_csv(root / "yield_curve.csv"),
        bond_master=read_bond_master_csv(root / "bond_master.csv"),
        bond_trades=read_bond_trades_csv(root / "bond_trades.csv"),
        ground_truth_unobserved=read_ground_truth_csv(gt_path) if gt_path.exists() else [],
    )
    validate_dataset(dataset)
    if print_report:
        summary = compute_summary(dataset)
        print(format_summary_report(summary))
    return dataset


def run_simulation_pipeline(
    output_dir: str | Path = "data",
    config: SimulationConfig | None = None,
    print_report: bool = True,
) -> tuple[BondDataset, DatasetSummary]:
    """Run the market-calibrated simulator, validate, save CSVs, and return dataset + summary."""
    dataset = simulate_bond_market(config)
    summary = save_dataset(dataset, output_dir=output_dir, print_report=print_report)
    return dataset, summary


def ingest_real_datasets(
    fbil_paths: str | Path | Iterable[str | Path],
    trades_paths: str | Path | Iterable[str | Path],
    source_type: Literal["nse_bse", "kaggle"] = "nse_bse",
    output_dir: str | Path = "data",
    reference_master_path: str | Path | None = None,
    volume_divisor_to_cr: float = 1e7,
    print_report: bool = True,
) -> tuple[BondDataset, DatasetSummary]:
    """Ingest offline FBIL + NSE/BSE or Kaggle CSVs into validated standardized outputs."""
    yield_curve = ingest_fbil_yield_curve(fbil_paths)
    if source_type == "nse_bse":
        bond_master, bond_trades = ingest_nse_bse_trades(
            trades_paths,
            reference_master_path=reference_master_path,
        )
    elif source_type == "kaggle":
        if isinstance(trades_paths, (str, Path)):
            kaggle_path = trades_paths
        else:
            path_list = list(trades_paths)
            if len(path_list) != 1:
                raise ValueError("Kaggle adapter expects a single CSV file path")
            kaggle_path = path_list[0]
        bond_master, bond_trades = ingest_kaggle_corporate_bonds(
            kaggle_path,
            reference_master_path=reference_master_path,
            volume_divisor_to_cr=volume_divisor_to_cr,
        )
    else:
        raise ValueError(f"Unsupported source_type: {source_type!r}")

    dataset = BondDataset(
        yield_curve=yield_curve,
        bond_master=bond_master,
        bond_trades=bond_trades,
    )
    summary = save_dataset(dataset, output_dir=output_dir, print_report=print_report)
    return dataset, summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bond-pipeline",
        description="Acquisition, simulation, normalization, and validation for illiquid Indian bonds.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sim_p = sub.add_parser("simulate", help="Generate default market-calibrated offline dataset.")
    sim_p.add_argument("--output-dir", default="data", help="Destination directory for standardized CSVs.")
    sim_p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    sim_p.add_argument("--months", type=int, default=24, help="Simulation horizon in months.")
    sim_p.add_argument("--num-issuers", type=int, default=60, help="Number of corporate issuers.")
    sim_p.add_argument("--num-bonds", type=int, default=250, help="Number of corporate bonds.")

    ing_p = sub.add_parser("ingest", help="Ingest offline FBIL + NSE/BSE or Kaggle CSVs.")
    ing_p.add_argument("--fbil", required=True, help="FBIL yield curve CSV file or directory.")
    ing_p.add_argument("--trades", required=True, help="Corporate bond CSV file or directory.")
    ing_p.add_argument(
        "--source",
        choices=("nse_bse", "kaggle"),
        default="nse_bse",
        help="Trade dataset format adapter.",
    )
    ing_p.add_argument("--reference-master", default=None, help="Optional static bond_master CSV.")
    ing_p.add_argument("--output-dir", default="data", help="Destination directory for standardized CSVs.")

    val_p = sub.add_parser("validate", help="Validate an existing standardized output directory.")
    val_p.add_argument("--input-dir", default="data", help="Directory containing the 3 standardized CSVs.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "simulate":
        cfg = SimulationConfig(
            seed=args.seed,
            months=args.months,
            num_issuers=args.num_issuers,
            num_bonds=args.num_bonds,
        )
        run_simulation_pipeline(output_dir=args.output_dir, config=cfg, print_report=True)
        return 0

    if args.command == "ingest":
        ingest_real_datasets(
            fbil_paths=args.fbil,
            trades_paths=args.trades,
            source_type=args.source,
            output_dir=args.output_dir,
            reference_master_path=args.reference_master,
            print_report=True,
        )
        return 0

    if args.command == "validate":
        load_dataset(input_dir=args.input_dir, print_report=True)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
