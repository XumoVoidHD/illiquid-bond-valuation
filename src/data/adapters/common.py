"""Shared normalization, date/numeric parsing, and intraday VWAP aggregation helpers."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
import re
from typing import Iterable, Mapping, Optional, Sequence

from src.data.schema import (
    VALID_DAY_COUNTS,
    VALID_RATINGS,
    VALID_SECTORS,
    BondTradeRecord,
)

_DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%d-%b-%y",
    "%d %b %Y",
    "%Y/%m/%d",
    "%m/%d/%Y",
)

_RATING_PATTERN = re.compile(
    r"(?<![A-Z0-9])(AAA|AA\+|AA-|AA|A\+|A-|A|BBB\+|BBB-|BBB)(?![A-Z0-9])"
)
_COUPON_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_TENOR_STR_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([ymdwYMDW]?)\s*$")
_SECTOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PSU", re.compile(r"\b(?:psu|public\s+sector|govt|government|ntpc|power\s+grid|pfc|rec|irfc|nhpc|gail|hudco)\b")),
    ("Banking", re.compile(r"\b(?:bank|banking|sbi|hdfc\s+bank|icici\s+bank|axis\s+bank|kotak)\b")),
    ("NBFC", re.compile(r"\b(?:nbfc|housing\s+finance|finserv|bajaj\s+finance|shriram|cholamandalam|muthoot|financial\s+services)\b")),
    ("Infrastructure", re.compile(r"\b(?:infra|infrastructure|highway|road|port|ports|airport|power|energy|toll|l&t|larsen)\b")),
    ("Telecom", re.compile(r"\b(?:telecom|telecommunications|airtel|jio|vodafone|indus\s+towers|communication|communications)\b")),
    ("Manufacturing", re.compile(r"\b(?:manufacturing|manufactur\w*|steel|cement|auto|automotive|chem\w*|pharma\w*|metal\w*|industrial|reliance|tata\s+steel)\b")),
)


def normalize_header(col: str) -> str:
    """Normalize a CSV header name for resilient alias matching."""
    return re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")


def build_header_map(fieldnames: Sequence[str]) -> dict[str, str]:
    """Map normalized column names back to raw CSV header names."""
    return {normalize_header(name): name for name in fieldnames if name is not None}


def get_col(row: Mapping[str, str], header_map: Mapping[str, str], aliases: Sequence[str]) -> Optional[str]:
    """Return stripped cell value for the first matching normalized column alias."""
    for alias in aliases:
        raw_key = header_map.get(normalize_header(alias))
        if raw_key is not None:
            val = row.get(raw_key, "")
            if val is not None and val.strip() != "":
                return val.strip()
    return None


def find_matching_header(header_map: Mapping[str, str], aliases: Sequence[str]) -> Optional[str]:
    """Return raw CSV header name for the first matching alias."""
    for alias in aliases:
        raw_key = header_map.get(normalize_header(alias))
        if raw_key is not None:
            return raw_key
    return None


def parse_flexible_date(value: str) -> date:
    """Parse common Indian and international CSV date strings into datetime.date."""
    cleaned = value.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date format: {value!r}")


def parse_flexible_float(value: Optional[str]) -> Optional[float]:
    """Parse float strings that may contain commas, percent signs, or NA tokens."""
    if value is None:
        return None
    cleaned = value.strip().replace(",", "").replace("%", "")
    if cleaned == "" or cleaned.lower() in {"na", "n/a", "null", "none", "nan", "-", "--"}:
        return None
    return float(cleaned)


def parse_tenor_years(value: str) -> float:
    """Parse tenor expressions like '0.25', '3M', '6M', '1Y', '10 Yr', '15 Years'."""
    cleaned = value.strip().lower()
    cleaned = cleaned.replace("years", "y").replace("year", "y").replace("yrs", "y").replace("yr", "y")
    cleaned = cleaned.replace("months", "m").replace("month", "m").replace("mos", "m").replace("mo", "m")
    cleaned = cleaned.replace("days", "d").replace("day", "d")
    match = _TENOR_STR_PATTERN.match(cleaned)
    if not match:
        raise ValueError(f"Cannot parse tenor {value!r}")
    num = float(match.group(1))
    unit = match.group(2)
    if unit == "m":
        return round(num / 12.0, 6)
    if unit == "w":
        return round(num / 52.0, 6)
    if unit == "d":
        return round(num / 365.0, 6)
    return num


def normalize_rating(raw_rating: Optional[str], default: str = "AA") -> str:
    """Extract canonical rating (AAA..BBB) from agency strings like 'CRISIL AA+/Stable'."""
    if not raw_rating:
        return default
    upper = raw_rating.upper().strip()
    match = _RATING_PATTERN.search(upper)
    if match:
        token = match.group(1)
        # Map A- and BBB- to nearest supported schema ratings if encountered in raw feeds
        if token == "A-":
            return "BBB+"
        if token == "BBB-":
            return "BBB"
        if token in VALID_RATINGS:
            return token
    return default


def normalize_sector(raw_sector: Optional[str], issuer_hint: str = "", default: str = "Manufacturing") -> str:
    """Map raw industry/sector text to one of VALID_SECTORS."""
    if raw_sector:
        stripped = raw_sector.strip()
        for valid in VALID_SECTORS:
            if stripped.lower() == valid.lower():
                return valid
    text = f"{raw_sector or ''} {issuer_hint}".lower()
    for sector, pattern in _SECTOR_PATTERNS:
        if pattern.search(text):
            return sector
    return default


def normalize_day_count(raw_day_count: Optional[str], default: str = "ACT/365") -> str:
    """Normalize day-count strings to ACT/ACT, ACT/365, or 30/360."""
    if not raw_day_count:
        return default
    upper = raw_day_count.strip().upper().replace("ACTUAL", "ACT")
    if upper in ("30E/360", "30E/360 ISDA", "EUROBOND 30/360"):
        raise ValueError(
            f"Unsupported day-count convention {raw_day_count!r}: European 30E/360 differs from US/ISDA 30/360"
        )
    if upper in ("ACT/ACT", "ACT/ACT ISDA", "ACT/ACT ICMA"):
        return "ACT/ACT"
    if upper in ("ACT/365", "ACT/365F", "ACT/365 FIXED"):
        return "ACT/365"
    if upper in ("30/360", "30/360 US", "30/360 ISDA"):
        return "30/360"
    if upper in VALID_DAY_COUNTS:
        return upper
    return default


def normalize_seniority(raw_seniority: Optional[str], desc_hint: str = "", default: str = "Senior") -> str:
    """Normalize seniority text into 'Senior' or 'Subordinated'."""
    text = f"{raw_seniority or ''} {desc_hint}".lower()
    if any(k in text for k in ("subord", "sub-", "sub ", "tier ii", "tier 2", "tier-ii", "tier-2", "junior")):
        return "Subordinated"
    if "senior" in text:
        return "Senior"
    return default


def parse_issue_size_cr(
    row: Mapping[str, str],
    header_map: Mapping[str, str],
    default: float = 500.0,
) -> float:
    """Extract issue size in INR crores from common issue-size column aliases."""
    cr_aliases = ("issue_size_cr", "issue_amount_cr", "amount_outstanding_cr")
    cr_val = parse_flexible_float(get_col(row, header_map, cr_aliases))
    if cr_val is not None and cr_val > 0:
        return round(cr_val, 4)

    raw_col = find_matching_header(header_map, ("issue_size", "issue_amount", "amount_outstanding"))
    if raw_col is not None:
        val = parse_flexible_float(row.get(raw_col))
        if val is not None and val > 0:
            lower = raw_col.lower()
            if "lakh" in lower:
                return round(val / 100.0, 4)
            if val >= 100_000:
                return round(val / 1e7, 4)
            return round(val, 4)
    return default


def normalize_coupon_freq(raw_freq: Optional[str], coupon_pct: float, default: int = 1) -> int:
    """Normalize coupon frequency text/int into 0, 1, or 2."""
    if coupon_pct == 0.0:
        return 0
    if not raw_freq:
        return default
    cleaned = raw_freq.strip().lower()
    if cleaned in ("0", "zero", "zero coupon", "zc", "none"):
        return 0
    if cleaned in ("1", "annual", "annually", "yearly", "pa"):
        return 1
    if cleaned in ("2", "semi-annual", "semi annual", "semiannual", "half-yearly", "half yearly", "sa"):
        return 2
    try:
        parsed = int(float(cleaned))
        if parsed in (0, 1, 2):
            return parsed
    except ValueError:
        pass
    return default


def extract_coupon_from_description(description: str) -> Optional[float]:
    """Extract coupon percentage from security descriptions like '8.45% HDFC BANK 2029'."""
    match = _COUPON_PATTERN.search(description)
    if match:
        return float(match.group(1))
    if "zero" in description.lower() or "zcb" in description.lower():
        return 0.0
    return None


def aggregate_intraday_trades(trades: Iterable[BondTradeRecord]) -> list[BondTradeRecord]:
    """Aggregate multiple intraday fills on the same (trade_date, isin) by VWAP/VWAY."""
    grouped: dict[tuple[date, str], list[BondTradeRecord]] = defaultdict(list)
    for trade in trades:
        grouped[(trade.trade_date, trade.isin)].append(trade)

    aggregated: list[BondTradeRecord] = []
    for (dt, isin), rows in sorted(grouped.items()):
        if len(rows) == 1:
            aggregated.append(rows[0])
            continue

        total_vol = sum(r.trade_volume_cr for r in rows)
        price_rows = [(r.clean_price, r.trade_volume_cr) for r in rows if r.clean_price is not None]
        yield_rows = [(r.yield_pct, r.trade_volume_cr) for r in rows if r.yield_pct is not None]

        vwap_price: Optional[float] = None
        if price_rows:
            p_vol = sum(v for _, v in price_rows)
            vwap_price = round(sum(p * v for p, v in price_rows) / p_vol, 4) if p_vol > 0 else price_rows[0][0]

        vwap_yield: Optional[float] = None
        if yield_rows:
            y_vol = sum(v for _, v in yield_rows)
            vwap_yield = round(sum(y * v for y, v in yield_rows) / y_vol, 4) if y_vol > 0 else yield_rows[0][0]

        aggregated.append(
            BondTradeRecord(
                trade_date=dt,
                isin=isin,
                clean_price=vwap_price,
                yield_pct=vwap_yield,
                trade_volume_cr=round(total_vol, 4),
            )
        )
    return aggregated
