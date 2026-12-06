"""Offline CSV adapter for FBIL (fbil.org.in) India G-Sec Par / Zero-Coupon Yield Curves."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
import re
from typing import Iterable

from src.data.adapters.common import (
    build_header_map,
    find_matching_header,
    get_col,
    parse_flexible_date,
    parse_flexible_float,
    parse_tenor_years,
)
from src.pricing.pricing import interpolate_curve
from src.data.schema import STANDARD_TENORS, YieldCurvePoint

_DATE_ALIASES = ("date", "trade_date", "as_on_date", "curve_date", "valuation_date")
_TENOR_ALIASES = ("tenor", "tenor_years", "tenor_yrs", "maturity", "maturity_years", "term")
_YIELD_ALIASES = (
    "benchmark_yield_pct",
    "par_yield",
    "par_yield_pct",
    "zero_coupon_yield",
    "zcy",
    "yield",
    "yield_pct",
    "rate",
)


def _try_parse_tenor_column(header_name: str) -> float | None:
    cleaned = header_name.strip()
    lower = cleaned.lower()
    if lower in {a.lower() for a in _DATE_ALIASES} or lower in {"curve_type", "currency", "source"}:
        return None
    # Strip trailing % or "par yield"/"yield" wrappers case-insensitively
    cleaned = re.sub(r"(?i)\(\s*%\s*\)|\bpar\s+yield\b|\byield\b", "", cleaned).strip()
    try:
        tenor = parse_tenor_years(cleaned)
        if 0.05 <= tenor <= 40.0:
            return tenor
    except ValueError:
        return None
    return None


def _parse_single_fbil_csv(path: Path) -> dict[date, dict[float, float]]:
    curves: dict[date, dict[float, float]] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Empty FBIL CSV file: {path}")

        header_map = build_header_map(reader.fieldnames)
        date_col = find_matching_header(header_map, _DATE_ALIASES)
        tenor_col = find_matching_header(header_map, _TENOR_ALIASES)
        yield_col = find_matching_header(header_map, _YIELD_ALIASES)

        # Case 1: Long format (date, tenor, yield)
        if date_col and tenor_col and yield_col:
            for row in reader:
                dt_raw = get_col(row, header_map, _DATE_ALIASES)
                tn_raw = get_col(row, header_map, _TENOR_ALIASES)
                yd_raw = get_col(row, header_map, _YIELD_ALIASES)
                if not dt_raw or not tn_raw:
                    continue
                yd = parse_flexible_float(yd_raw)
                if yd is None:
                    continue
                dt = parse_flexible_date(dt_raw)
                tenor = parse_tenor_years(tn_raw)
                curves.setdefault(dt, {})[tenor] = round(yd, 4)
            return curves

        # Case 2: Wide format (date column + tenor columns)
        if date_col:
            tenor_cols: list[tuple[str, float]] = []
            for raw_col in reader.fieldnames:
                if raw_col == date_col:
                    continue
                parsed_tenor = _try_parse_tenor_column(raw_col)
                if parsed_tenor is not None:
                    tenor_cols.append((raw_col, parsed_tenor))
            if not tenor_cols:
                raise ValueError(
                    f"Could not detect tenor columns or long-format columns in FBIL CSV: {path}"
                )
            for row in reader:
                dt_raw = row.get(date_col, "").strip()
                if not dt_raw:
                    continue
                dt = parse_flexible_date(dt_raw)
                day_curve = curves.setdefault(dt, {})
                for raw_col, tenor in tenor_cols:
                    yd = parse_flexible_float(row.get(raw_col))
                    if yd is not None:
                        day_curve[tenor] = round(yd, 4)
            return curves

        # Case 3: Matrix format with tenor rows and date columns (e.g. Tenor, 15-05-2025, 16-05-2025)
        if tenor_col:
            date_cols: list[tuple[str, date]] = []
            for raw_col in reader.fieldnames:
                if raw_col == tenor_col:
                    continue
                try:
                    date_cols.append((raw_col, parse_flexible_date(raw_col)))
                except ValueError:
                    continue
            if date_cols:
                for row in reader:
                    tn_raw = row.get(tenor_col, "").strip()
                    if not tn_raw:
                        continue
                    tenor = parse_tenor_years(tn_raw)
                    for raw_col, dt in date_cols:
                        yd = parse_flexible_float(row.get(raw_col))
                        if yd is not None:
                            curves.setdefault(dt, {})[tenor] = round(yd, 4)
                return curves

    raise ValueError(f"Unsupported FBIL CSV layout in {path}")


def ingest_fbil_yield_curve(
    paths: str | Path | Iterable[str | Path],
    resample_to_standard_tenors: bool = True,
) -> list[YieldCurvePoint]:
    """Ingest one or more downloaded FBIL G-Sec CSV files into standardized YieldCurvePoints."""
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        file_list = sorted(p.glob("*.csv")) if p.is_dir() else [p]
    else:
        file_list = [Path(p) for p in paths]

    if not file_list:
        raise FileNotFoundError("No FBIL CSV files found to ingest")

    merged_curves: dict[date, dict[float, float]] = {}
    for file_path in file_list:
        parsed = _parse_single_fbil_csv(file_path)
        for dt, tenor_map in parsed.items():
            merged_curves.setdefault(dt, {}).update(tenor_map)

    points: list[YieldCurvePoint] = []
    for dt in sorted(merged_curves):
        raw_map = merged_curves[dt]
        if not raw_map:
            continue
        if resample_to_standard_tenors:
            for tenor in STANDARD_TENORS:
                val = raw_map.get(tenor)
                if val is None:
                    val = interpolate_curve(raw_map, tenor)
                points.append(
                    YieldCurvePoint(
                        date=dt,
                        tenor_years=tenor,
                        benchmark_yield_pct=round(val, 4),
                    )
                )
        else:
            for tenor, val in sorted(raw_map.items()):
                points.append(
                    YieldCurvePoint(
                        date=dt,
                        tenor_years=tenor,
                        benchmark_yield_pct=round(val, 4),
                    )
                )
    return points
