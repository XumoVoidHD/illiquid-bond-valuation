"""Standardized schema definitions and CSV serialization for the bond data pipeline."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Optional

VALID_RATINGS: tuple[str, ...] = (
    "AAA",
    "AA+",
    "AA",
    "AA-",
    "A+",
    "A",
    "BBB+",
    "BBB",
)

RATING_TO_TIER: dict[str, str] = {
    "AAA": "AAA",
    "AA+": "AA",
    "AA": "AA",
    "AA-": "AA",
    "A+": "A",
    "A": "A",
    "BBB+": "BBB",
    "BBB": "BBB",
}

VALID_SECTORS: tuple[str, ...] = (
    "PSU",
    "Banking",
    "NBFC",
    "Infrastructure",
    "Manufacturing",
    "Telecom",
)

VALID_DAY_COUNTS: tuple[str, ...] = (
    "ACT/ACT",
    "ACT/365",
    "30/360",
)

VALID_COUPON_FREQS: tuple[int, ...] = (0, 1, 2)

VALID_SENIORITIES: tuple[str, ...] = ("Senior", "Subordinated")

STANDARD_TENORS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0)

YIELD_CURVE_COLUMNS: tuple[str, ...] = ("date", "tenor_years", "benchmark_yield_pct")

BOND_MASTER_COLUMNS: tuple[str, ...] = (
    "isin",
    "issuer",
    "sector",
    "rating",
    "coupon_pct",
    "coupon_freq",
    "day_count",
    "issue_date",
    "maturity_date",
    "face_value",
    "issue_size_cr",
    "seniority",
)

BOND_TRADES_COLUMNS: tuple[str, ...] = (
    "trade_date",
    "isin",
    "clean_price",
    "yield_pct",
    "trade_volume_cr",
)

GROUND_TRUTH_COLUMNS: tuple[str, ...] = (
    "eval_date",
    "isin",
    "true_spread_bps",
    "true_yield_pct",
    "true_clean_price",
)


@dataclass(frozen=True)
class YieldCurvePoint:
    """Single point on the daily risk-free benchmark yield curve."""

    date: date
    tenor_years: float
    benchmark_yield_pct: float


@dataclass(frozen=True)
class BondMasterRecord:
    """Static reference metadata for a corporate bond or NCD."""

    isin: str
    issuer: str
    sector: str
    rating: str
    coupon_pct: float
    coupon_freq: int
    day_count: str
    issue_date: date
    maturity_date: date
    face_value: float = 100.0
    issue_size_cr: float = 500.0
    seniority: str = "Senior"


@dataclass(frozen=True)
class BondTradeRecord:
    """Observed secondary-market corporate bond transaction (or evaluation request)."""

    trade_date: date
    isin: str
    clean_price: Optional[float]
    yield_pct: Optional[float]
    trade_volume_cr: float


@dataclass(frozen=True)
class GroundTruthRecord:
    """Latent ground-truth spread/yield/price on unobserved dates (simulator-only)."""

    eval_date: date
    isin: str
    true_spread_bps: float
    true_yield_pct: float
    true_clean_price: float


@dataclass
class BondDataset:
    """Container holding the standardized tables of the pipeline."""

    yield_curve: list[YieldCurvePoint]
    bond_master: list[BondMasterRecord]
    bond_trades: list[BondTradeRecord]
    ground_truth_unobserved: list[GroundTruthRecord] = field(default_factory=list)


def parse_iso_date(value: str) -> date:
    """Parse an exact YYYY-MM-DD date string."""
    if not isinstance(value, str) or len(value.strip()) != 10:
        raise ValueError(f"Expected YYYY-MM-DD date string, got {value!r}")
    return datetime.strptime(value.strip(), "%Y-%m-%d").date()


def _parse_optional_float(value: str) -> Optional[float]:
    stripped = value.strip()
    if stripped == "" or stripped.lower() in {"null", "none", "na", "nan"}:
        return None
    return float(stripped)


def _format_optional_float(value: Optional[float], decimals: int = 4) -> str:
    if value is None:
        return ""
    return f"{value:.{decimals}f}"


def _verify_exact_header(actual: Optional[list[str]], expected: tuple[str, ...], path: Path) -> None:
    if actual is None:
        raise ValueError(f"Empty CSV file (missing header): {path}")
    if tuple(actual) != expected:
        raise ValueError(
            f"Invalid CSV header in {path}: expected {list(expected)}, got {actual}"
        )


def write_yield_curve_csv(points: Iterable[YieldCurvePoint], path: str | Path) -> Path:
    """Write standardized yield_curve.csv sorted by (date, tenor_years)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(points, key=lambda p: (p.date, p.tenor_years))
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(YIELD_CURVE_COLUMNS)
        for pt in ordered:
            writer.writerow(
                [
                    pt.date.isoformat(),
                    f"{float(pt.tenor_years)}",
                    f"{pt.benchmark_yield_pct:.4f}",
                ]
            )
    return out_path


def write_bond_master_csv(bonds: Iterable[BondMasterRecord], path: str | Path) -> Path:
    """Write standardized bond_master.csv sorted by isin."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(bonds, key=lambda b: b.isin)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(BOND_MASTER_COLUMNS)
        for bond in ordered:
            writer.writerow(
                [
                    bond.isin,
                    bond.issuer,
                    bond.sector,
                    bond.rating,
                    f"{bond.coupon_pct:.4f}",
                    str(bond.coupon_freq),
                    bond.day_count,
                    bond.issue_date.isoformat(),
                    bond.maturity_date.isoformat(),
                    f"{bond.face_value:.4f}",
                    f"{bond.issue_size_cr:.4f}",
                    bond.seniority,
                ]
            )
    return out_path


def write_bond_trades_csv(trades: Iterable[BondTradeRecord], path: str | Path) -> Path:
    """Write standardized bond_trades.csv sorted by (trade_date, isin)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(trades, key=lambda t: (t.trade_date, t.isin))
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(BOND_TRADES_COLUMNS)
        for trade in ordered:
            writer.writerow(
                [
                    trade.trade_date.isoformat(),
                    trade.isin,
                    _format_optional_float(trade.clean_price, 4),
                    _format_optional_float(trade.yield_pct, 4),
                    f"{trade.trade_volume_cr:.4f}",
                ]
            )
    return out_path


def write_ground_truth_csv(records: Iterable[GroundTruthRecord], path: str | Path) -> Path:
    """Write simulator-only ground_truth_unobserved.csv sorted by (eval_date, isin)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: (r.eval_date, r.isin))
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(GROUND_TRUTH_COLUMNS)
        for rec in ordered:
            writer.writerow(
                [
                    rec.eval_date.isoformat(),
                    rec.isin,
                    f"{rec.true_spread_bps:.4f}",
                    f"{rec.true_yield_pct:.4f}",
                    f"{rec.true_clean_price:.4f}",
                ]
            )
    return out_path


def read_yield_curve_csv(path: str | Path) -> list[YieldCurvePoint]:
    """Read and type-parse a standardized yield_curve.csv file."""
    in_path = Path(path)
    points: list[YieldCurvePoint] = []
    with in_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        _verify_exact_header(header, YIELD_CURVE_COLUMNS, in_path)
        for row_idx, row in enumerate(reader, start=2):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            if len(row) != len(YIELD_CURVE_COLUMNS):
                raise ValueError(f"{in_path}:{row_idx}: expected {len(YIELD_CURVE_COLUMNS)} columns, got {len(row)}")
            points.append(
                YieldCurvePoint(
                    date=parse_iso_date(row[0]),
                    tenor_years=float(row[1]),
                    benchmark_yield_pct=float(row[2]),
                )
            )
    return points


def read_bond_master_csv(path: str | Path) -> list[BondMasterRecord]:
    """Read and type-parse a standardized bond_master.csv file."""
    in_path = Path(path)
    bonds: list[BondMasterRecord] = []
    with in_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        _verify_exact_header(header, BOND_MASTER_COLUMNS, in_path)
        for row_idx, row in enumerate(reader, start=2):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            if len(row) != len(BOND_MASTER_COLUMNS):
                raise ValueError(f"{in_path}:{row_idx}: expected {len(BOND_MASTER_COLUMNS)} columns, got {len(row)}")
            bonds.append(
                BondMasterRecord(
                    isin=row[0].strip(),
                    issuer=row[1].strip(),
                    sector=row[2].strip(),
                    rating=row[3].strip(),
                    coupon_pct=float(row[4]),
                    coupon_freq=int(row[5]),
                    day_count=row[6].strip(),
                    issue_date=parse_iso_date(row[7]),
                    maturity_date=parse_iso_date(row[8]),
                    face_value=float(row[9]),
                    issue_size_cr=float(row[10]),
                    seniority=row[11].strip(),
                )
            )
    return bonds


def read_bond_trades_csv(path: str | Path) -> list[BondTradeRecord]:
    """Read and type-parse a standardized bond_trades.csv file."""
    in_path = Path(path)
    trades: list[BondTradeRecord] = []
    with in_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        _verify_exact_header(header, BOND_TRADES_COLUMNS, in_path)
        for row_idx, row in enumerate(reader, start=2):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            if len(row) != len(BOND_TRADES_COLUMNS):
                raise ValueError(f"{in_path}:{row_idx}: expected {len(BOND_TRADES_COLUMNS)} columns, got {len(row)}")
            trades.append(
                BondTradeRecord(
                    trade_date=parse_iso_date(row[0]),
                    isin=row[1].strip(),
                    clean_price=_parse_optional_float(row[2]),
                    yield_pct=_parse_optional_float(row[3]),
                    trade_volume_cr=float(row[4]),
                )
            )
    return trades


def read_ground_truth_csv(path: str | Path) -> list[GroundTruthRecord]:
    """Read and type-parse a standardized ground_truth_unobserved.csv file."""
    in_path = Path(path)
    records: list[GroundTruthRecord] = []
    with in_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        _verify_exact_header(header, GROUND_TRUTH_COLUMNS, in_path)
        for row_idx, row in enumerate(reader, start=2):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            if len(row) != len(GROUND_TRUTH_COLUMNS):
                raise ValueError(f"{in_path}:{row_idx}: expected {len(GROUND_TRUTH_COLUMNS)} columns, got {len(row)}")
            records.append(
                GroundTruthRecord(
                    eval_date=parse_iso_date(row[0]),
                    isin=row[1].strip(),
                    true_spread_bps=float(row[2]),
                    true_yield_pct=float(row[3]),
                    true_clean_price=float(row[4]),
                )
            )
    return records
