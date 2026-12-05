"""Data acquisition, simulation, normalization, and validation for illiquid Indian bonds."""

from __future__ import annotations

from typing import TYPE_CHECKING

from bond_pipeline.schema import (
    BOND_MASTER_COLUMNS,
    BOND_TRADES_COLUMNS,
    GROUND_TRUTH_COLUMNS,
    STANDARD_TENORS,
    VALID_COUPON_FREQS,
    VALID_DAY_COUNTS,
    VALID_RATINGS,
    VALID_SECTORS,
    VALID_SENIORITIES,
    YIELD_CURVE_COLUMNS,
    BondDataset,
    BondMasterRecord,
    BondTradeRecord,
    GroundTruthRecord,
    YieldCurvePoint,
)
from bond_pipeline.validation import (
    DatasetSummary,
    ValidationError,
    compute_summary,
    format_summary_report,
    validate_dataset,
)

if TYPE_CHECKING:
    from bond_pipeline.pipeline import (
        ingest_real_datasets,
        load_dataset,
        run_simulation_pipeline,
        save_dataset,
    )

_PIPELINE_EXPORTS = {
    "ingest_real_datasets",
    "load_dataset",
    "run_simulation_pipeline",
    "save_dataset",
}


def __getattr__(name: str):
    if name in _PIPELINE_EXPORTS:
        from bond_pipeline import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BOND_MASTER_COLUMNS",
    "BOND_TRADES_COLUMNS",
    "GROUND_TRUTH_COLUMNS",
    "STANDARD_TENORS",
    "VALID_COUPON_FREQS",
    "VALID_DAY_COUNTS",
    "VALID_RATINGS",
    "VALID_SECTORS",
    "VALID_SENIORITIES",
    "YIELD_CURVE_COLUMNS",
    "BondDataset",
    "BondMasterRecord",
    "BondTradeRecord",
    "DatasetSummary",
    "GroundTruthRecord",
    "ValidationError",
    "YieldCurvePoint",
    "compute_summary",
    "format_summary_report",
    "ingest_real_datasets",
    "load_dataset",
    "run_simulation_pipeline",
    "save_dataset",
    "validate_dataset",
]
