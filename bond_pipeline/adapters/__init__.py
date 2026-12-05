"""Offline CSV ingestion adapters for public Indian and global bond datasets."""

from bond_pipeline.adapters.fbil import ingest_fbil_yield_curve
from bond_pipeline.adapters.kaggle import ingest_kaggle_corporate_bonds
from bond_pipeline.adapters.nse_bse import ingest_nse_bse_trades

__all__ = [
    "ingest_fbil_yield_curve",
    "ingest_kaggle_corporate_bonds",
    "ingest_nse_bse_trades",
]
