"""Market-calibrated deterministic offline simulator for illiquid Indian corporate bonds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import math
import random

from src.pricing.pricing import add_months, clean_price_from_yield, interpolate_curve
from src.data.schema import (
    RATING_TO_TIER,
    STANDARD_TENORS,
    VALID_DAY_COUNTS,
    VALID_SECTORS,
    BondDataset,
    BondMasterRecord,
    BondTradeRecord,
    GroundTruthRecord,
    YieldCurvePoint,
)

# Anchor Indian G-Sec yields (%) matching market-calibrated profile
BASE_ANCHOR_CURVE: dict[float, float] = {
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

# Credit spreads in percentage points (e.g. 0.50 == 50 bps)
RATING_BASE_SPREAD_PCT: dict[str, float] = {
    "AAA": 0.50,
    "AA+": 0.85,
    "AA": 1.20,
    "AA-": 1.65,
    "A+": 1.95,
    "A": 2.20,
    "BBB+": 3.00,
    "BBB": 3.80,
}

SECTOR_SPREAD_ADJ_PCT: dict[str, float] = {
    "PSU": -0.10,
    "Banking": -0.05,
    "Manufacturing": 0.05,
    "Telecom": 0.15,
    "NBFC": 0.25,
    "Infrastructure": 0.30,
}

# Realistic Indian issuer name stems per sector (10 per sector = 60 issuers)
ISSUER_NAMES_BY_SECTOR: dict[str, tuple[str, ...]] = {
    "PSU": (
        "Power Grid Corp of India",
        "NTPC Ltd",
        "Indian Railway Finance Corp",
        "REC Ltd",
        "Power Finance Corp",
        "NHPC Ltd",
        "GAIL India Ltd",
        "ONGC Petro Additions",
        "HUDCO Ltd",
        "SJVN Ltd",
    ),
    "Banking": (
        "State Bank of India",
        "HDFC Bank Ltd",
        "ICICI Bank Ltd",
        "Axis Bank Ltd",
        "Kotak Mahindra Bank",
        "Bank of Baroda",
        "Canara Bank",
        "IndusInd Bank Ltd",
        "Federal Bank Ltd",
        "IDFC First Bank Ltd",
    ),
    "NBFC": (
        "Bajaj Finance Ltd",
        "LIC Housing Finance Ltd",
        "Shriram Finance Ltd",
        "Cholamandalam Inv & Fin",
        "Mahindra & Mahindra Fin",
        "Muthoot Finance Ltd",
        "Sundaram Finance Ltd",
        "L&T Finance Ltd",
        "Piramal Enterprises Ltd",
        "IIFL Finance Ltd",
    ),
    "Infrastructure": (
        "Larsen & Toubro Ltd",
        "Adani Ports & SEZ Ltd",
        "IRB Infrastructure Dev",
        "GMR Airports Infra Ltd",
        "Tata Power Co Ltd",
        "JSW Energy Ltd",
        "Torrent Power Ltd",
        "Dilip Buildcon Ltd",
        "Ashoka Buildcon Ltd",
        "Kalpataru Projects Intl",
    ),
    "Manufacturing": (
        "Reliance Industries Ltd",
        "Tata Steel Ltd",
        "JSW Steel Ltd",
        "UltraTech Cement Ltd",
        "Hindalco Industries Ltd",
        "Grasim Industries Ltd",
        "Bharat Forge Ltd",
        "Shree Cement Ltd",
        "Vedanta Ltd",
        "JK Lakshmi Cement Ltd",
    ),
    "Telecom": (
        "Bharti Airtel Ltd",
        "Reliance Jio Infocomm",
        "Vodafone Idea Ltd",
        "Indus Towers Ltd",
        "Tata Communications Ltd",
        "Bharti Hexacom Ltd",
        "Sterlite Technologies Ltd",
        "HFCL Ltd",
        "Route Mobile Infra",
        "RailTel Corp of India",
    ),
}

# Sector-to-rating-pool mapping so issuer profiles mirror Indian market structure
SECTOR_RATING_POOL: dict[str, tuple[str, ...]] = {
    "PSU": ("AAA", "AAA", "AA+", "AA+", "AA"),
    "Banking": ("AAA", "AAA", "AA+", "AA", "AA-", "A+"),
    "NBFC": ("AAA", "AA+", "AA", "AA-", "A+", "A", "BBB+"),
    "Infrastructure": ("AA+", "AA", "AA-", "A+", "A", "BBB+", "BBB"),
    "Manufacturing": ("AAA", "AA+", "AA", "AA-", "A+", "A", "BBB+", "BBB"),
    "Telecom": ("AAA", "AA+", "AA", "A+", "A", "BBB+", "BBB"),
}

_DT_TRADING_YEAR = 1.0 / 252.0


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration parameters for deterministic bond market simulation."""

    seed: int = 42
    start_date: date = date(2024, 1, 2)
    months: int = 24
    num_issuers: int = 60
    num_bonds: int = 250
    cold_start_issuer_fraction: float = 0.15
    regime_shift_trading_days: int = 65
    regime_benchmark_shift_bps: float = 50.0
    regime_spread_widening_bps: float = 150.0
    ground_truth_samples_per_bond: int = 12


@dataclass(frozen=True)
class _IssuerProfile:
    issuer: str
    sector: str
    rating: str
    isin_prefix: str
    idiosyncratic_spread_pct: float
    is_large_liquid: bool
    is_cold_start: bool


def _generate_trading_dates(start_date: date, months: int) -> list[date]:
    end_date = add_months(start_date, months)
    dates: list[date] = []
    cur = start_date
    while cur < end_date:
        if cur.weekday() < 5:  # Monday..Friday
            dates.append(cur)
        cur += timedelta(days=1)
    return dates


def _simulate_yield_curve(
    trading_dates: list[date],
    config: SimulationConfig,
    rng: random.Random,
) -> tuple[list[YieldCurvePoint], dict[date, dict[float, float]], list[float]]:
    """Simulate daily G-Sec curves using a mean-reverting Ornstein-Uhlenbeck (OU) process."""
    n_days = len(trading_dates)
    shift_start_idx = max(0, n_days - config.regime_shift_trading_days)
    bench_shift_pct = config.regime_benchmark_shift_bps / 100.0

    dt_step = _DT_TRADING_YEAR
    sqrt_dt = math.sqrt(dt_step)

    # Annualized OU mean-reversion speeds (kappa) and volatilities (sigma)
    kappa_level, sigma_level = 15.0, 0.22
    kappa_slope, sigma_slope = 16.0, 0.18
    kappa_curv, sigma_curv = 18.0, 0.14

    level = 0.0
    slope = 0.0
    curvature = 0.0

    points: list[YieldCurvePoint] = []
    curve_by_date: dict[date, dict[float, float]] = {}
    regime_intensity_by_day: list[float] = []

    for idx, dt in enumerate(trading_dates):
        if idx >= shift_start_idx:
            days_into_stress = idx - shift_start_idx + 1
            stress = min(1.0, days_into_stress / 10.0)
            vol_mult = 2.0
        else:
            stress = 0.0
            vol_mult = 1.0
        regime_intensity_by_day.append(stress)

        # OU discretization: dX = -kappa * X * dt + sigma * dW
        level += (-kappa_level * level) * dt_step + (sigma_level * vol_mult) * sqrt_dt * rng.gauss(0.0, 1.0)
        slope += (-kappa_slope * slope) * dt_step + (sigma_slope * vol_mult) * sqrt_dt * rng.gauss(0.0, 1.0)
        curvature += (-kappa_curv * curvature) * dt_step + (sigma_curv * vol_mult) * sqrt_dt * rng.gauss(0.0, 1.0)

        day_map: dict[float, float] = {}
        for tenor in STANDARD_TENORS:
            base = BASE_ANCHOR_CURVE[tenor]
            slope_loading = (math.log1p(tenor) / math.log1p(15.0)) - 0.5
            curv_loading = math.exp(-((math.log(tenor + 0.5) - math.log(3.5)) ** 2) / 1.5) - 0.4
            micro = rng.gauss(0.0, 0.004 * vol_mult)
            y = base + level + slope * slope_loading + curvature * curv_loading + stress * bench_shift_pct + micro
            y = round(max(3.50, y), 4)
            day_map[tenor] = y
            points.append(YieldCurvePoint(date=dt, tenor_years=tenor, benchmark_yield_pct=y))
        curve_by_date[dt] = day_map

    return points, curve_by_date, regime_intensity_by_day


def _build_issuers(config: SimulationConfig, rng: random.Random) -> list[_IssuerProfile]:
    issuers: list[_IssuerProfile] = []
    all_pairs: list[tuple[str, str]] = []
    for sector in VALID_SECTORS:
        for name in ISSUER_NAMES_BY_SECTOR[sector]:
            all_pairs.append((sector, name))

    if config.num_issuers > len(all_pairs):
        for extra_idx in range(config.num_issuers - len(all_pairs)):
            sector = VALID_SECTORS[extra_idx % len(VALID_SECTORS)]
            all_pairs.append((sector, f"{sector} Corp Issuer {extra_idx + 1}"))
    selected_pairs = all_pairs[: config.num_issuers]

    mandatory_ratings = ["AAA", "AA+", "AA", "AA-", "A+", "A", "BBB+", "BBB"]
    issuer_ratings: list[str] = []
    for idx, (sector, _) in enumerate(selected_pairs):
        if idx < len(mandatory_ratings):
            issuer_ratings.append(mandatory_ratings[idx])
        else:
            issuer_ratings.append(rng.choice(SECTOR_RATING_POOL[sector]))
    rng.shuffle(issuer_ratings)

    if config.cold_start_issuer_fraction == 0.0:
        n_cold = 0
    else:
        n_cold = min(len(selected_pairs), max(1, round(len(selected_pairs) * config.cold_start_issuer_fraction)))
    cold_indices = set(rng.sample(range(len(selected_pairs)), n_cold)) if n_cold > 0 else set()

    for idx, ((sector, name), rating) in enumerate(zip(selected_pairs, issuer_ratings)):
        tier = RATING_TO_TIER[rating]
        is_large_liquid = (tier == "AAA") and (idx not in cold_indices)
        isin_prefix = f"INE{100 + idx:03d}A"
        # Keep idiosyncratic issuer offset well-behaved so total credit spread remains positive
        raw_idio = rng.gauss(0.0, 0.10 if tier in ("AAA", "AA") else 0.18)
        idio_spread = max(-0.18, min(0.45, raw_idio))
        issuers.append(
            _IssuerProfile(
                issuer=name,
                sector=sector,
                rating=rating,
                isin_prefix=isin_prefix,
                idiosyncratic_spread_pct=idio_spread,
                is_large_liquid=is_large_liquid,
                is_cold_start=(idx in cold_indices),
            )
        )
    return issuers


def _draw_issue_size_cr(tier: str, sector: str, rng: random.Random) -> float:
    """Draw realistic issue size in INR crores (50 to 2500)."""
    lo, hi = {
        "AAA": (400.0, 2500.0),
        "AA": (150.0, 1500.0),
        "A": (75.0, 750.0),
        "BBB": (50.0, 450.0),
    }[tier]
    if sector in ("PSU", "Banking"):
        lo = min(hi, lo * 1.25)
    # Log-uniform draw clamped to [50, 2500]
    val = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    return round(min(2500.0, max(50.0, val)), 2)


def _issue_size_liquidity_spread_pct(issue_size_cr: float) -> float:
    """Modest liquidity premium (0 to +25 bps) for smaller issue sizes."""
    norm = (math.log(issue_size_cr) - math.log(50.0)) / (math.log(2500.0) - math.log(50.0))
    norm = min(max(norm, 0.0), 1.0)
    return round(0.25 * (1.0 - norm), 4)


def _build_bonds(
    issuers: list[_IssuerProfile],
    trading_dates: list[date],
    curve_by_date: dict[date, dict[float, float]],
    config: SimulationConfig,
    rng: random.Random,
) -> tuple[list[BondMasterRecord], dict[str, _IssuerProfile], dict[str, float]]:
    sim_start = trading_dates[0]
    sim_end = trading_dates[-1]
    initial_curve = curve_by_date[sim_start]

    n_issuers = len(issuers)
    counts = [1] * n_issuers
    remaining = max(0, config.num_bonds - n_issuers)
    for _ in range(remaining):
        weights = [1.4 if iss.rating in ("AAA", "AA+", "AA") else 0.9 for iss in issuers]
        chosen = rng.choices(range(n_issuers), weights=weights, k=1)[0]
        counts[chosen] += 1

    bonds: list[BondMasterRecord] = []
    issuer_by_isin: dict[str, _IssuerProfile] = {}
    seniority_premium_by_isin: dict[str, float] = {}

    edge_zero_coupon_assigned = 0
    edge_thirty_year_assigned = 0

    for iss, bond_count in zip(issuers, counts):
        tier = RATING_TO_TIER[iss.rating]
        for b_idx in range(bond_count):
            series_num = 700 + b_idx + 1
            check_char = chr(ord("A") + ((b_idx + len(iss.issuer)) % 26))
            isin = f"{iss.isin_prefix}{series_num:03d}{check_char}1"
            while isin in issuer_by_isin:
                series_num += 1
                isin = f"{iss.isin_prefix}{series_num:03d}{check_char}1"

            is_zero_coupon = False
            is_thirty_year = False
            if edge_zero_coupon_assigned < 10 and not iss.is_cold_start and b_idx == 0 and iss.rating in ("AA+", "AA", "A+", "A"):
                is_zero_coupon = True
                edge_zero_coupon_assigned += 1
            elif edge_thirty_year_assigned < 8 and iss.sector in ("PSU", "Infrastructure") and iss.rating in ("AAA", "AA+", "AA"):
                is_thirty_year = True
                edge_thirty_year_assigned += 1

            if rng.random() < 0.85:
                lookback_months = rng.randint(3, 60)
                issue_dt = add_months(sim_start, -lookback_months)
            else:
                max_offset = max(1, len(trading_dates) - 45)
                issue_dt = trading_dates[rng.randint(1, max_offset)]

            if is_thirty_year:
                tenor_years = 30
            else:
                tenor_years = rng.choice((2, 3, 4, 5, 6, 7, 8, 10, 12, 15))
                if tenor_years == 2 and issue_dt < add_months(sim_start, -18):
                    tenor_years = rng.choice((5, 7, 10))

            maturity_dt = add_months(issue_dt, tenor_years * 12)
            if maturity_dt <= sim_start + timedelta(days=30):
                maturity_dt = add_months(sim_end, rng.randint(6, 84))

            # Seniority & issue size
            sub_prob = 0.25 if iss.sector in ("Banking", "NBFC") else 0.15
            if is_zero_coupon or is_thirty_year:
                seniority = "Senior"
            else:
                seniority = "Subordinated" if rng.random() < sub_prob else "Senior"
            sen_prem = rng.uniform(0.35, 0.75) if seniority == "Subordinated" else 0.0
            issue_size_cr = _draw_issue_size_cr(tier, iss.sector, rng)
            size_prem = _issue_size_liquidity_spread_pct(issue_size_cr)

            if is_zero_coupon:
                coupon_freq = 0
                coupon_pct = 0.0
            else:
                coupon_freq = rng.choices((1, 2), weights=(0.65, 0.35), k=1)[0]
                bench_at_tenor = interpolate_curve(initial_curve, float(tenor_years))
                par_spread = (
                    RATING_BASE_SPREAD_PCT[iss.rating]
                    + SECTOR_SPREAD_ADJ_PCT[iss.sector]
                    + iss.idiosyncratic_spread_pct
                    + sen_prem
                    + size_prem
                )
                coupon_pct = round(max(4.5, bench_at_tenor + par_spread + rng.gauss(0.0, 0.20)), 2)

            day_count = rng.choices(VALID_DAY_COUNTS, weights=(0.45, 0.35, 0.20), k=1)[0]

            bond = BondMasterRecord(
                isin=isin,
                issuer=iss.issuer,
                sector=iss.sector,
                rating=iss.rating,
                coupon_pct=coupon_pct,
                coupon_freq=coupon_freq,
                day_count=day_count,
                issue_date=issue_dt,
                maturity_date=maturity_dt,
                face_value=100.0,
                issue_size_cr=issue_size_cr,
                seniority=seniority,
            )
            bonds.append(bond)
            issuer_by_isin[isin] = iss
            seniority_premium_by_isin[isin] = sen_prem

    return bonds, issuer_by_isin, seniority_premium_by_isin


def _daily_trade_probability(
    bond: BondMasterRecord,
    iss: _IssuerProfile,
    rng: random.Random,
) -> float:
    """Return baseline daily probability of observing a secondary-market trade.

    Smaller issue_size_cr bonds receive a lower active probability (higher masking).
    """
    tier = RATING_TO_TIER[bond.rating]
    if tier == "AAA":
        base = rng.uniform(0.25, 0.45) if iss.is_large_liquid else rng.uniform(0.18, 0.25)
    elif tier == "AA":
        base = rng.uniform(0.06, 0.115)
    elif tier == "A":
        base = rng.uniform(0.035, 0.06)
    else:
        base = rng.uniform(0.022, 0.04)

    # Modest issue-size liquidity scaling: 50 Cr -> 0.72x, 2500 Cr -> 1.18x
    size_norm = (math.log(bond.issue_size_cr) - math.log(50.0)) / (math.log(2500.0) - math.log(50.0))
    size_norm = min(max(size_norm, 0.0), 1.0)
    size_mult = 0.72 + 0.46 * size_norm
    return min(0.65, max(0.015, base * size_mult))


def _cir_step(
    current: float,
    theta: float,
    b_speed: float,
    sigma: float,
    dt_step: float,
    rng: random.Random,
) -> float:
    """Advance CIR process dX = (a - b X) dt + sigma sqrt(X) dW enforcing Feller a >= sigma^2 / 2."""
    min_a = 0.5 * sigma * sigma + 1e-4
    a = max(b_speed * theta, min_a)
    x_pos = max(current, 1e-4)
    dw = math.sqrt(dt_step) * rng.gauss(0.0, 1.0)
    x_next = current + (a - b_speed * x_pos) * dt_step + sigma * math.sqrt(x_pos) * dw
    return max(x_next, 0.05)


def _select_ground_truth_eval_rows(
    unobserved_by_bond: list[tuple[BondMasterRecord, bool, list[tuple[date, float]]]],
    trading_dates: list[date],
    curve_by_date: dict[date, dict[float, float]],
    config: SimulationConfig,
    rng: random.Random,
) -> list[GroundTruthRecord]:
    """Sample clean evaluation rows across fresh, stale, and cold-start bonds.

    Weights sampling toward the final 6 months (~130 trading days) / stress regime.
    """
    if not trading_dates:
        return []
    late_cutoff = trading_dates[max(0, len(trading_dates) - 130)]
    selected: list[GroundTruthRecord] = []

    for bond, is_cold, candidates in unobserved_by_bond:
        if not candidates:
            continue
        target_n = config.ground_truth_samples_per_bond + (4 if is_cold else 0)
        if len(candidates) <= target_n:
            chosen = candidates
        else:
            late_pool = [item for item in candidates if item[0] >= late_cutoff]
            early_pool = [item for item in candidates if item[0] < late_cutoff]

            n_late = min(len(late_pool), max(1, round(target_n * 0.70)))
            n_early = min(len(early_pool), target_n - n_late)
            if n_late + n_early < target_n and len(late_pool) > n_late:
                n_late = min(len(late_pool), target_n - n_early)

            chosen = []
            if n_late > 0:
                chosen.extend(rng.sample(late_pool, n_late))
            if n_early > 0:
                chosen.extend(rng.sample(early_pool, n_early))

        for dt, true_spread_pct in chosen:
            rem_years = max(0.05, (bond.maturity_date - dt).days / 365.25)
            bench_yield = interpolate_curve(curve_by_date[dt], rem_years)
            true_ytm = round(bench_yield + true_spread_pct, 4)
            true_clean_px = round(
                clean_price_from_yield(
                    settle_date=dt,
                    issue_date=bond.issue_date,
                    maturity_date=bond.maturity_date,
                    coupon_pct=bond.coupon_pct,
                    coupon_freq=bond.coupon_freq,
                    day_count=bond.day_count,
                    yield_pct=true_ytm,
                ),
                4,
            )
            selected.append(
                GroundTruthRecord(
                    eval_date=dt,
                    isin=bond.isin,
                    true_spread_bps=round(true_spread_pct * 100.0, 4),
                    true_yield_pct=true_ytm,
                    true_clean_price=true_clean_px,
                )
            )

    return selected


def _simulate_trades_and_ground_truth(
    bonds: list[BondMasterRecord],
    issuer_by_isin: dict[str, _IssuerProfile],
    seniority_premium_by_isin: dict[str, float],
    trading_dates: list[date],
    curve_by_date: dict[date, dict[float, float]],
    regime_intensity_by_day: list[float],
    config: SimulationConfig,
    rng: random.Random,
) -> tuple[list[BondTradeRecord], list[GroundTruthRecord]]:
    trades: list[BondTradeRecord] = []
    unobserved_by_bond: list[tuple[BondMasterRecord, bool, list[tuple[date, float]]]] = []

    spread_widen_pct = config.regime_spread_widening_bps / 100.0
    dt_step = _DT_TRADING_YEAR
    b_cir = 16.0

    for bond in bonds:
        iss = issuer_by_isin[bond.isin]
        tier = RATING_TO_TIER[bond.rating]
        base_prob = _daily_trade_probability(bond, iss, rng)

        # Static credit spread components (in percentage points)
        size_liq_prem = _issue_size_liquidity_spread_pct(bond.issue_size_cr)
        sen_prem = seniority_premium_by_isin[bond.isin]
        bond_noise_prem = max(-0.08, rng.gauss(0.0, 0.05 if tier == "AAA" else 0.12))
        base_theta = max(
            0.25,
            RATING_BASE_SPREAD_PCT[bond.rating]
            + SECTOR_SPREAD_ADJ_PCT[bond.sector]
            + iss.idiosyncratic_spread_pct
            + sen_prem
            + size_liq_prem
            + bond_noise_prem,
        )

        # Initialize CIR spread state at equilibrium
        x_spread = base_theta
        dormant_days_remaining = 0
        vol_mu = {"AAA": 3.4, "AA": 2.4, "A": 1.5, "BBB": 0.9}[tier]
        tier_stress_scale = {"AAA": 0.65, "AA": 0.95, "A": 1.15, "BBB": 1.35}[tier]

        bond_unobserved: list[tuple[date, float]] = []

        for day_idx, dt in enumerate(trading_dates):
            if not (bond.issue_date <= dt < bond.maturity_date):
                continue

            stress = regime_intensity_by_day[day_idx]
            theta_t = max(0.25, base_theta + stress * spread_widen_pct * tier_stress_scale)
            sigma_cir = 0.55 if stress > 0 else 0.35

            x_spread = _cir_step(
                current=x_spread,
                theta=theta_t,
                b_speed=b_cir,
                sigma=sigma_cir,
                dt_step=dt_step,
                rng=rng,
            )

            true_spread_pct = max(0.05, x_spread)

            if iss.is_cold_start:
                bond_unobserved.append((dt, true_spread_pct))
                continue

            # Determine if a secondary-market trade occurs on this day
            trade_happens = False
            if dormant_days_remaining > 0:
                dormant_days_remaining -= 1
            else:
                effective_prob = base_prob * (0.75 if (stress > 0 and tier in ("A", "BBB")) else 1.0)
                if rng.random() < effective_prob:
                    trade_happens = True

            if not trade_happens:
                bond_unobserved.append((dt, true_spread_pct))
                continue

            rem_years = max(0.05, (bond.maturity_date - dt).days / 365.25)
            bench_yield = interpolate_curve(curve_by_date[dt], rem_years)

            # Observed trade includes small bid-ask execution noise while preserving strict spread positivity
            micro_noise = rng.gauss(0.0, 0.025 if tier == "AAA" else 0.05)
            obs_spread_pct = max(0.05, true_spread_pct + micro_noise)
            ytm_pct = round(bench_yield + obs_spread_pct, 4)
            clean_px = round(
                clean_price_from_yield(
                    settle_date=dt,
                    issue_date=bond.issue_date,
                    maturity_date=bond.maturity_date,
                    coupon_pct=bond.coupon_pct,
                    coupon_freq=bond.coupon_freq,
                    day_count=bond.day_count,
                    yield_pct=ytm_pct,
                ),
                4,
            )

            vol_cr = round(min(250.0, max(0.25, math.exp(rng.gauss(vol_mu, 0.65)))), 4)
            trades.append(
                BondTradeRecord(
                    trade_date=dt,
                    isin=bond.isin,
                    clean_price=clean_px,
                    yield_pct=ytm_pct,
                    trade_volume_cr=vol_cr,
                )
            )

            if tier in ("AA", "A", "BBB") and rng.random() < (0.35 if tier == "AA" else 0.55):
                lo, hi = {"AA": (10, 25), "A": (15, 45), "BBB": (20, 70)}[tier]
                dormant_days_remaining = rng.randint(lo, hi)

        unobserved_by_bond.append((bond, iss.is_cold_start, bond_unobserved))

    ground_truth = _select_ground_truth_eval_rows(
        unobserved_by_bond=unobserved_by_bond,
        trading_dates=trading_dates,
        curve_by_date=curve_by_date,
        config=config,
        rng=rng,
    )
    return trades, ground_truth


def _validate_simulation_config(cfg: SimulationConfig) -> None:
    if cfg.months < 1:
        raise ValueError(f"months must be >= 1, got {cfg.months}")
    if cfg.num_issuers < 1:
        raise ValueError(f"num_issuers must be >= 1, got {cfg.num_issuers}")
    if cfg.num_bonds < cfg.num_issuers:
        raise ValueError(f"num_bonds ({cfg.num_bonds}) must be >= num_issuers ({cfg.num_issuers})")
    if not math.isfinite(cfg.cold_start_issuer_fraction) or not (0.0 <= cfg.cold_start_issuer_fraction <= 1.0):
        raise ValueError(
            f"cold_start_issuer_fraction must be in [0, 1], got {cfg.cold_start_issuer_fraction!r}"
        )
    if cfg.regime_shift_trading_days < 0:
        raise ValueError(f"regime_shift_trading_days must be >= 0, got {cfg.regime_shift_trading_days}")
    if cfg.ground_truth_samples_per_bond < 0:
        raise ValueError(
            f"ground_truth_samples_per_bond must be >= 0, got {cfg.ground_truth_samples_per_bond}"
        )


def simulate_bond_market(config: SimulationConfig | None = None) -> BondDataset:
    """Generate a deterministic, market-calibrated Indian corporate bond dataset."""
    cfg = config or SimulationConfig()
    _validate_simulation_config(cfg)
    rng = random.Random(cfg.seed)

    trading_dates = _generate_trading_dates(cfg.start_date, cfg.months)
    yield_curve, curve_by_date, regime_intensity = _simulate_yield_curve(trading_dates, cfg, rng)
    issuers = _build_issuers(cfg, rng)
    bonds, issuer_by_isin, seniority_prem_by_isin = _build_bonds(
        issuers, trading_dates, curve_by_date, cfg, rng
    )
    trades, ground_truth = _simulate_trades_and_ground_truth(
        bonds=bonds,
        issuer_by_isin=issuer_by_isin,
        seniority_premium_by_isin=seniority_prem_by_isin,
        trading_dates=trading_dates,
        curve_by_date=curve_by_date,
        regime_intensity_by_day=regime_intensity,
        config=cfg,
        rng=rng,
    )

    return BondDataset(
        yield_curve=sorted(yield_curve, key=lambda p: (p.date, p.tenor_years)),
        bond_master=sorted(bonds, key=lambda b: b.isin),
        bond_trades=sorted(trades, key=lambda t: (t.trade_date, t.isin)),
        ground_truth_unobserved=sorted(ground_truth, key=lambda r: (r.eval_date, r.isin)),
    )
