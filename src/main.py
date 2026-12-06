"""End-to-end CLI entrypoint for illiquid bond valuation, calibration, and benchmarking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.pipeline import load_dataset, run_simulation_pipeline
from src.data.simulator import SimulationConfig
from src.evaluation.benchmarks import format_benchmark_report, run_walk_forward_benchmark


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.main",
        description="Run end-to-end illiquid corporate bond valuation, calibration, and benchmark report.",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory containing standardized bond CSV datasets.",
    )
    parser.add_argument(
        "--output",
        default="artifacts/benchmark_report.json",
        help="Destination path for JSON benchmark report.",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Force regenerating the deterministic simulated dataset into --data-dir.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for simulation and Quantile LightGBM.",
    )
    parser.add_argument(
        "--decay-gamma",
        type=float,
        default=0.96,
        help="Exponential decay factor per calendar day for WeightedCQR.",
    )
    parser.add_argument(
        "--benchmark-iters",
        type=int,
        default=500,
        help="Number of single-bond end-to-end calls for latency benchmarking.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Load/simulate data, run walk-forward valuation & calibration, print tables, and save JSON."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    required_files = (
        data_dir / "yield_curve.csv",
        data_dir / "bond_master.csv",
        data_dir / "bond_trades.csv",
    )
    existing_files = [path for path in required_files if path.exists()]
    if args.simulate or not existing_files:
        cfg = SimulationConfig(seed=args.seed)
        dataset, _ = run_simulation_pipeline(output_dir=data_dir, config=cfg, print_report=False)
    elif len(existing_files) == len(required_files):
        dataset = load_dataset(input_dir=data_dir, print_report=False)
    else:
        missing = [path.name for path in required_files if not path.exists()]
        raise FileNotFoundError(
            f"Incomplete dataset directory {data_dir}: missing {', '.join(missing)}. "
            "Pass --simulate to overwrite with simulated data."
        )

    report = run_walk_forward_benchmark(
        dataset=dataset,
        random_state=args.seed,
        decay_gamma=args.decay_gamma,
        benchmark_iters=args.benchmark_iters,
    )

    print(format_benchmark_report(report))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)

    print(f"\nSaved benchmark report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
