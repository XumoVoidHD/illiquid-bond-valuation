"""Offline CSV adapter for NSE / BSE Corporate Bond & WDM traded report CSVs."""

from __future__ import annotations

import csv
from dataclasses import replace
from datetime import date, timedelta
import math
from pathlib import Path
import re
from typing import Iterable, Optional

from src.data.adapters.common import (
    aggregate_intraday_trades,
    build_header_map,
    extract_coupon_from_description,
    find_matching_header,
    get_col,
    normalize_coupon_freq,
    normalize_day_count,
    normalize_rating,
    normalize_sector,
    normalize_seniority,
    parse_flexible_date,
    parse_flexible_float,
    parse_issue_size_cr,
)
from src.pricing.pricing import add_months, clean_price_from_yield, yield_from_clean_price
from src.data.schema import BondMasterRecord, BondTradeRecord, read_bond_master_csv

_FILENAME_YYYYMMDD_SEP = re.compile(r"(?<!\d)(\d{4})[-_](\d{2})[-_](\d{2})(?!\d)")
_FILENAME_DDMMYYYY_SEP = re.compile(r"(?<!\d)(\d{2})[-_](\d{2})[-_](\d{4})(?!\d)")
_FILENAME_8DIGIT = re.compile(r"(?<!\d)(\d{8})(?!\d)")

_ISIN_ALIASES = ("isin", "isin_no", "isin_code", "security_isin")
_ISSUER_ALIASES = ("issuer", "issuer_name", "company", "company_name", "name_of_issuer")
_DESC_ALIASES = ("security_description", "description", "security_name", "bond_name", "descriptor", "symbol")
_SECTOR_ALIASES = ("sector", "industry", "category", "issuer_type")
_RATING_ALIASES = ("rating", "credit_rating", "rating_assigned", "agency_rating")
_COUPON_ALIASES = ("coupon", "coupon_pct", "coupon_rate", "interest_rate", "rate_of_interest")
_FREQ_ALIASES = ("coupon_freq", "coupon_frequency", "frequency", "interest_payment_frequency")
_DAY_COUNT_ALIASES = ("day_count", "day_count_convention", "basis")
_ISSUE_DATE_ALIASES = ("issue_date", "allotment_date", "date_of_allotment")
_MATURITY_DATE_ALIASES = ("maturity_date", "redemption_date", "date_of_maturity", "maturity")
_FACE_VALUE_ALIASES = ("face_value", "fv", "par_value")
_SENIORITY_ALIASES = ("seniority", "ranking", "debt_type", "instrument_type")

_TRADE_DATE_ALIASES = ("trade_date", "date", "deal_date", "settlement_date", "trd_dt")
_PRICE_ALIASES = (
    "clean_price",
    "weighted_avg_price",
    "wtd_avg_price",
    "wap",
    "last_traded_price",
    "ltp",
    "price",
    "trade_price",
)
_YIELD_ALIASES = (
    "yield_pct",
    "weighted_avg_yield",
    "wtd_avg_yield",
    "way",
    "ytm",
    "yield",
    "last_traded_yield",
)
_VOL_CR_ALIASES = (
    "trade_volume_cr",
    "traded_value_cr",
    "value_cr",
    "total_traded_value_cr",
    "turnover_cr",
    "volume_cr",
)
_VOL_LAKH_ALIASES = (
    "traded_value_lakhs",
    "value_lakhs",
    "total_traded_value_lakhs",
    "turnover_lakhs",
    "traded_value_in_lakhs",
    "value_in_lakhs",
)
_VOL_RAW_ALIASES = ("trade_value", "traded_value", "value", "volume", "notional", "quantity")


def _infer_date_from_filename(path: Path) -> Optional[date]:
    name = path.stem
    for pattern, is_ymd in ((_FILENAME_YYYYMMDD_SEP, True), (_FILENAME_DDMMYYYY_SEP, False)):
        for match in pattern.finditer(name):
            g1, g2, g3 = int(match.group(1)), int(match.group(2)), int(match.group(3))
            y, m, d = (g1, g2, g3) if is_ymd else (g3, g2, g1)
            if 1990 <= y <= 2100:
                try:
                    return date(y, m, d)
                except ValueError:
                    pass

    for match in _FILENAME_8DIGIT.finditer(name):
        token = match.group(1)
        # Try YYYYMMDD first if leading 4 digits are a plausible calendar year
        y1, m1, d1 = int(token[:4]), int(token[4:6]), int(token[6:8])
        if 1990 <= y1 <= 2100:
            try:
                return date(y1, m1, d1)
            except ValueError:
                pass
        # Otherwise try DDMMYYYY
        d2, m2, y2 = int(token[:2]), int(token[2:4]), int(token[4:8])
        if 1990 <= y2 <= 2100:
            try:
                return date(y2, m2, d2)
            except ValueError:
                pass
    return None


def _extract_issuer(raw_issuer: Optional[str], description: str, isin: str) -> str:
    if raw_issuer:
        return raw_issuer
    if description:
        # Strip leading coupon/percentage and trailing maturity/year tokens
        cleaned = re.sub(r"^\d+(?:\.\d+)?\s*%?\s*", "", description).strip()
        cleaned = re.sub(r"\b\d{4}\b.*$", "", cleaned).strip(" -")
        if cleaned:
            return cleaned
    return f"Issuer-{isin[:6]}"


def _normalize_price_per_100(raw_price: Optional[float], reported_fv: Optional[float]) -> Optional[float]:
    if raw_price is None or not math.isfinite(raw_price) or raw_price <= 0:
        return None
    # Prices per 100 par typically sit in 30..200; if quoted against 1000/100000 par, scale cleanly
    if reported_fv is not None and math.isfinite(reported_fv) and reported_fv > 200 and raw_price > 200:
        return round((raw_price / reported_fv) * 100.0, 4)
    if raw_price > 500:
        log_val = math.log10(raw_price)
        power = round(log_val)
        if abs(log_val - power) > 0.35:
            raise ValueError(
                f"Ambiguous bond quote price {raw_price} without face_value; provide face_value to scale to per-100 par"
            )
        scale = 10 ** (power - 2)
        return round(raw_price / scale, 4)
    return round(raw_price, 4)


def _extract_volume_cr(row: dict[str, str], header_map: dict[str, str]) -> Optional[float]:
    vol_cr = parse_flexible_float(get_col(row, header_map, _VOL_CR_ALIASES))
    if vol_cr is not None:
        return vol_cr
    vol_lakhs = parse_flexible_float(get_col(row, header_map, _VOL_LAKH_ALIASES))
    if vol_lakhs is not None:
        return round(vol_lakhs / 100.0, 4)
    raw_col = find_matching_header(header_map, _VOL_RAW_ALIASES)
    if raw_col is not None:
        val = parse_flexible_float(row.get(raw_col))
        if val is None:
            return None
        col_lower = raw_col.lower()
        if "lakh" in col_lower:
            return round(val / 100.0, 4)
        if "cr" in col_lower or "crore" in col_lower:
            return round(val, 4)
        # Heuristic: large raw INR numbers (> 100,000) are likely INR rupees; convert to crores (1e7)
        if val >= 100_000:
            return round(val / 1e7, 4)
        return round(val, 4)
    return None


def ingest_nse_bse_trades(
    paths: str | Path | Iterable[str | Path],
    reference_master_path: str | Path | None = None,
) -> tuple[list[BondMasterRecord], list[BondTradeRecord]]:
    """Ingest downloaded NSE/BSE Corporate Bond or WDM CSVs into standardized tables."""
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        file_list = sorted(p.glob("*.csv")) if p.is_dir() else [p]
    else:
        file_list = [Path(p) for p in paths]

    if not file_list:
        raise FileNotFoundError("No NSE/BSE CSV files found to ingest")

    master_by_isin: dict[str, BondMasterRecord] = {}
    if reference_master_path is not None:
        for bond in read_bond_master_csv(reference_master_path):
            master_by_isin[bond.isin] = bond

    raw_trades: list[BondTradeRecord] = []

    for file_path in file_list:
        fallback_date = _infer_date_from_filename(file_path)
        with file_path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"Empty NSE/BSE CSV file: {file_path}")
            header_map = build_header_map(reader.fieldnames)

            for row in reader:
                isin = get_col(row, header_map, _ISIN_ALIASES)
                if not isin:
                    continue
                isin = isin.upper()

                td_raw = get_col(row, header_map, _TRADE_DATE_ALIASES)
                if td_raw:
                    trade_dt = parse_flexible_date(td_raw)
                elif fallback_date is not None:
                    trade_dt = fallback_date
                else:
                    raise ValueError(f"Missing trade date in row and filename for {file_path}: {isin}")

                vol_cr = _extract_volume_cr(row, header_map)
                if vol_cr is None or vol_cr <= 0:
                    continue

                desc = get_col(row, header_map, _DESC_ALIASES) or ""
                reported_fv = parse_flexible_float(get_col(row, header_map, _FACE_VALUE_ALIASES))
                clean_px = _normalize_price_per_100(
                    parse_flexible_float(get_col(row, header_map, _PRICE_ALIASES)),
                    reported_fv,
                )
                ytm_pct = parse_flexible_float(get_col(row, header_map, _YIELD_ALIASES))

                if isin not in master_by_isin:
                    mat_raw = get_col(row, header_map, _MATURITY_DATE_ALIASES)
                    if not mat_raw:
                        raise ValueError(f"Missing maturity_date for new ISIN {isin} in {file_path}")
                    maturity_dt = parse_flexible_date(mat_raw)

                    issue_raw = get_col(row, header_map, _ISSUE_DATE_ALIASES)
                    if issue_raw:
                        issue_dt = parse_flexible_date(issue_raw)
                    else:
                        # Default to 5 years prior to maturity, capped at or before trade_dt
                        inferred_issue = add_months(maturity_dt, -60)
                        issue_dt = min(inferred_issue, trade_dt)

                    if issue_dt >= maturity_dt:
                        issue_dt = min(trade_dt, maturity_dt - timedelta(days=1))

                    coupon = parse_flexible_float(get_col(row, header_map, _COUPON_ALIASES))
                    if coupon is None:
                        coupon = extract_coupon_from_description(desc)
                    if coupon is None:
                        coupon = 0.0

                    freq = normalize_coupon_freq(get_col(row, header_map, _FREQ_ALIASES), coupon, default=1)
                    if coupon == 0.0:
                        freq = 0
                    day_count = normalize_day_count(get_col(row, header_map, _DAY_COUNT_ALIASES), default="ACT/365")
                    issuer = _extract_issuer(get_col(row, header_map, _ISSUER_ALIASES), desc, isin)
                    sector = normalize_sector(get_col(row, header_map, _SECTOR_ALIASES), issuer_hint=f"{issuer} {desc}")
                    rating = normalize_rating(get_col(row, header_map, _RATING_ALIASES), default="AA")
                    seniority = normalize_seniority(get_col(row, header_map, _SENIORITY_ALIASES), desc_hint=desc)
                    issue_size_cr = parse_issue_size_cr(row, header_map, default=500.0)

                    master_by_isin[isin] = BondMasterRecord(
                        isin=isin,
                        issuer=issuer,
                        sector=sector,
                        rating=rating,
                        coupon_pct=round(coupon, 4),
                        coupon_freq=freq,
                        day_count=day_count,
                        issue_date=issue_dt,
                        maturity_date=maturity_dt,
                        face_value=100.0,
                        issue_size_cr=issue_size_cr,
                        seniority=seniority,
                    )
                else:
                    # Ensure existing inferred issue_date covers earlier trade if loaded chronologically out-of-order
                    existing = master_by_isin[isin]
                    if trade_dt < existing.issue_date:
                        master_by_isin[isin] = replace(existing, issue_date=trade_dt)

                bond = master_by_isin[isin]
                if trade_dt >= bond.maturity_date:
                    continue

                if clean_px is None and ytm_pct is not None:
                    clean_px = round(
                        clean_price_from_yield(
                            settle_date=trade_dt,
                            issue_date=bond.issue_date,
                            maturity_date=bond.maturity_date,
                            coupon_pct=bond.coupon_pct,
                            coupon_freq=bond.coupon_freq,
                            day_count=bond.day_count,
                            yield_pct=ytm_pct,
                        ),
                        4,
                    )
                elif ytm_pct is None and clean_px is not None:
                    ytm_pct = round(
                        yield_from_clean_price(
                            settle_date=trade_dt,
                            issue_date=bond.issue_date,
                            maturity_date=bond.maturity_date,
                            coupon_pct=bond.coupon_pct,
                            coupon_freq=bond.coupon_freq,
                            day_count=bond.day_count,
                            clean_price=clean_px,
                        ),
                        4,
                    )

                raw_trades.append(
                    BondTradeRecord(
                        trade_date=trade_dt,
                        isin=isin,
                        clean_price=round(clean_px, 4) if clean_px is not None else None,
                        yield_pct=round(ytm_pct, 4) if ytm_pct is not None else None,
                        trade_volume_cr=round(vol_cr, 4),
                    )
                )

    trades = aggregate_intraday_trades(raw_trades)
    return list(master_by_isin.values()), trades
