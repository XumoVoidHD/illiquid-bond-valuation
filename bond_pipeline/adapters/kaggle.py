"""Offline CSV adapter for public Kaggle corporate bond trade datasets."""

from __future__ import annotations

import csv
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from bond_pipeline.adapters.common import (
    aggregate_intraday_trades,
    build_header_map,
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
from bond_pipeline.pricing import clean_price_from_yield, yield_from_clean_price
from bond_pipeline.schema import BondMasterRecord, BondTradeRecord, read_bond_master_csv

_ID_ALIASES = ("isin", "bond_id", "cusip", "security_id", "id")
_ISSUER_ALIASES = ("issuer", "issuer_name", "company", "borrower")
_SECTOR_ALIASES = ("sector", "industry", "industry_sector", "gics_sector")
_RATING_ALIASES = ("rating", "credit_rating", "sp_rating", "moody_rating")
_COUPON_ALIASES = ("coupon", "coupon_pct", "coupon_rate")
_FREQ_ALIASES = ("coupon_freq", "coupon_frequency", "freq", "payment_frequency")
_DAY_COUNT_ALIASES = ("day_count", "day_count_convention", "basis")
_ISSUE_DATE_ALIASES = ("issue_date", "dated_date", "offering_date")
_MATURITY_DATE_ALIASES = ("maturity_date", "maturity")
_TTM_YEARS_ALIASES = ("time_to_maturity", "ttm_years", "maturity_years")
_FACE_VALUE_ALIASES = ("face_value", "par_value")
_SENIORITY_ALIASES = ("seniority", "ranking", "debt_type", "security_level")

_TRADE_DATE_ALIASES = ("trade_date", "date", "execution_date")
_PRICE_ALIASES = ("clean_price", "trade_price", "price", "last_price")
_YIELD_ALIASES = ("yield_pct", "yield", "ytm", "trade_yield")
_VOLUME_ALIASES = ("trade_volume_cr", "trade_size", "volume", "notional", "size")


def ingest_kaggle_corporate_bonds(
    path: str | Path,
    reference_master_path: str | Path | None = None,
    volume_divisor_to_cr: float = 1e7,
) -> tuple[list[BondMasterRecord], list[BondTradeRecord]]:
    """Ingest a downloaded Kaggle corporate bond CSV into standardized tables.

    Args:
        path: Path to Kaggle CSV file.
        reference_master_path: Optional standardized bond_master.csv to enrich static terms.
        volume_divisor_to_cr: Divisor applied to raw notional volume (e.g. 1e7 for INR/USD
            raw units, or 1.0 if already expressed in crores-equivalent units).
    """
    in_path = Path(path)
    master_by_isin: dict[str, BondMasterRecord] = {}
    if reference_master_path is not None:
        for bond in read_bond_master_csv(reference_master_path):
            master_by_isin[bond.isin] = bond

    raw_trades: list[BondTradeRecord] = []

    with in_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Empty Kaggle CSV file: {in_path}")
        header_map = build_header_map(reader.fieldnames)

        for idx, row in enumerate(reader, start=1):
            bond_id = get_col(row, header_map, _ID_ALIASES)
            if not bond_id:
                continue
            isin = bond_id.upper()

            td_raw = get_col(row, header_map, _TRADE_DATE_ALIASES)
            if not td_raw:
                raise ValueError(f"{in_path}:{idx}: missing trade_date")
            trade_dt = parse_flexible_date(td_raw)

            vol_raw = parse_flexible_float(get_col(row, header_map, _VOLUME_ALIASES))
            if vol_raw is None or vol_raw <= 0:
                continue
            # If column already says _cr, keep as-is; otherwise scale down large raw notionals
            if get_col(row, header_map, ("trade_volume_cr",)) is not None:
                vol_cr = vol_raw
            else:
                vol_cr = vol_raw / volume_divisor_to_cr if vol_raw >= 1000.0 else vol_raw
            vol_cr = round(max(0.0001, vol_cr), 4)

            if isin not in master_by_isin:
                mat_raw = get_col(row, header_map, _MATURITY_DATE_ALIASES)
                if mat_raw:
                    maturity_dt = parse_flexible_date(mat_raw)
                else:
                    ttm = parse_flexible_float(get_col(row, header_map, _TTM_YEARS_ALIASES))
                    if ttm is None or ttm <= 0:
                        raise ValueError(f"{in_path}:{idx}: missing maturity_date / time_to_maturity for {isin}")
                    maturity_dt = trade_dt + timedelta(days=max(1, round(ttm * 365.25)))

                issue_raw = get_col(row, header_map, _ISSUE_DATE_ALIASES)
                issue_dt = parse_flexible_date(issue_raw) if issue_raw else min(trade_dt, maturity_dt - timedelta(days=365))
                if issue_dt >= maturity_dt:
                    issue_dt = min(trade_dt, maturity_dt - timedelta(days=1))

                coupon = parse_flexible_float(get_col(row, header_map, _COUPON_ALIASES))
                coupon = 0.0 if coupon is None else coupon
                freq = normalize_coupon_freq(get_col(row, header_map, _FREQ_ALIASES), coupon, default=2)
                if coupon == 0.0:
                    freq = 0
                day_count = normalize_day_count(get_col(row, header_map, _DAY_COUNT_ALIASES), default="30/360")
                issuer = get_col(row, header_map, _ISSUER_ALIASES) or f"Kaggle Issuer {isin}"
                sector = normalize_sector(get_col(row, header_map, _SECTOR_ALIASES), issuer_hint=issuer)
                rating = normalize_rating(get_col(row, header_map, _RATING_ALIASES), default="AA")
                fv = parse_flexible_float(get_col(row, header_map, _FACE_VALUE_ALIASES)) or 100.0
                if fv <= 0:
                    fv = 100.0
                seniority = normalize_seniority(get_col(row, header_map, _SENIORITY_ALIASES))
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
                    face_value=100.0 if fv > 500 else round(fv, 4),
                    issue_size_cr=issue_size_cr,
                    seniority=seniority,
                )

            bond = master_by_isin[isin]
            if trade_dt < bond.issue_date:
                bond = replace(bond, issue_date=trade_dt)
                master_by_isin[isin] = bond

            if trade_dt >= bond.maturity_date:
                continue

            clean_px = parse_flexible_float(get_col(row, header_map, _PRICE_ALIASES))
            ytm_pct = parse_flexible_float(get_col(row, header_map, _YIELD_ALIASES))

            if clean_px is None and ytm_pct is not None:
                clean_px = clean_price_from_yield(
                    settle_date=trade_dt,
                    issue_date=bond.issue_date,
                    maturity_date=bond.maturity_date,
                    coupon_pct=bond.coupon_pct,
                    coupon_freq=bond.coupon_freq,
                    day_count=bond.day_count,
                    yield_pct=ytm_pct,
                )
            elif ytm_pct is None and clean_px is not None:
                ytm_pct = yield_from_clean_price(
                    settle_date=trade_dt,
                    issue_date=bond.issue_date,
                    maturity_date=bond.maturity_date,
                    coupon_pct=bond.coupon_pct,
                    coupon_freq=bond.coupon_freq,
                    day_count=bond.day_count,
                    clean_price=clean_px,
                )

            raw_trades.append(
                BondTradeRecord(
                    trade_date=trade_dt,
                    isin=isin,
                    clean_price=round(clean_px, 4) if clean_px is not None else None,
                    yield_pct=round(ytm_pct, 4) if ytm_pct is not None else None,
                    trade_volume_cr=vol_cr,
                )
            )

    trades = aggregate_intraday_trades(raw_trades)
    return list(master_by_isin.values()), trades
