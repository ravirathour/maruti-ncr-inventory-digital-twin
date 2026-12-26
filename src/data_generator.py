"""Deterministic simulated operational dataset generator (CLEARLY LABELLED SIMULATED).

No real Maruti Suzuki ERP, DMS, WMS, or dealership records are used.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import DEALERSHIPS, HUBS, SKUS


def _festive_calendar_flag(d: date) -> int:
    """Approximate Indian automotive festive peak windows (Navratri/Diwali & year-end)."""
    # Navratri + Dussehra + Diwali window (Oct 1 – Nov 15) + year-end push (Dec 18 – Dec 31)
    md = (d.month, d.day)
    if (10, 1) <= md <= (11, 15):
        return 1
    if (12, 18) <= md <= (12, 31):
        return 1
    # Akshaya Tritiya / spring peak (late Apr)
    if (4, 22) <= md <= (5, 4):
        return 1
    return 0


def generate_historical_demand(
    days: int = 365,
    end_date: date | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate 365 days of realistic simulated daily spare-parts demand per dealership/SKU.

    Captures:
    - Day-of-week workshop rhythm (Sat peak, Sun lower)
    - Seasonal NCR temperature and monsoon rain curves
    - Monsoon uplift on wiper blades, brake pads, and suspension parts
    - Festive service/pre-delivery surge (+20% to +35%)
    - Subtle annual fleet growth trend (+4%)
    """
    rng = np.random.default_rng(seed)
    end_dt = end_date or date.today()
    start_dt = end_dt - timedelta(days=days - 1)

    rows = []
    for i in range(days):
        cur_date = start_dt + timedelta(days=i)
        dow = cur_date.weekday()  # 0=Mon ... 6=Sun
        month = cur_date.month
        is_festive = _festive_calendar_flag(cur_date)

        # Realistic Delhi NCR ambient temperature seasonality (°C)
        seasonal_angle = 2 * np.pi * (cur_date.timetuple().tm_yday - 20) / 365.0
        base_temp = 26.5 - 12.5 * np.cos(seasonal_angle)
        temp_c = round(float(np.clip(base_temp + rng.normal(0, 2.2), 6.0, 46.0)), 1)

        # Delhi NCR monsoon rain profile (Jul–Sep heavy)
        if month in (7, 8):
            rain_prob, rain_scale = 0.50, 14.0
        elif month in (6, 9):
            rain_prob, rain_scale = 0.28, 8.5
        elif month in (1, 2):
            rain_prob, rain_scale = 0.12, 3.5
        else:
            rain_prob, rain_scale = 0.05, 2.0
        rain_mm = (
            round(float(rng.gamma(shape=1.6, scale=rain_scale)), 1)
            if rng.random() < rain_prob
            else 0.0
        )

        # Workshop day-of-week multiplier (Saturday peak, Sunday reduced bay hours)
        dow_mult = {0: 1.03, 1: 0.98, 2: 0.97, 3: 1.00, 4: 1.06, 5: 1.24, 6: 0.68}[dow]
        growth_mult = 1.0 + 0.04 * (i / max(days - 1, 1))

        for dlr in DEALERSHIPS:
            for sku in SKUS:
                base = sku["base_daily_demand"] * dlr["demand_multiplier"]
                # Weather sensitivity by part category
                rain_factor = 1.0
                if sku["sku_id"] == "SKU-WB-06":
                    rain_factor += min(0.65, 0.028 * rain_mm)
                elif sku["sku_id"] in ("SKU-BP-01", "SKU-SS-03"):
                    rain_factor += min(0.28, 0.010 * rain_mm)
                elif sku["sku_id"] == "SKU-AF-05":
                    # Dusty summer drives air filter demand slightly higher
                    rain_factor += 0.10 if (month in (4, 5, 6) and rain_mm == 0) else 0.0
                else:
                    rain_factor += min(0.08, 0.003 * rain_mm)

                # Festive uplift (stronger for fast-moving and drivetrain/braking kits)
                festive_factor = 1.0
                if is_festive:
                    festive_factor = 1.30 if sku["abc_class"] in ("A", "C") else 1.20

                # Summer AC/engine stress slight bump
                temp_factor = 1.06 if (temp_c >= 36.0 and sku["category"] in ("Engine", "Filtration")) else 1.0

                mean_demand = base * dow_mult * growth_mult * rain_factor * festive_factor * temp_factor
                sigma = max(0.8, mean_demand * sku["demand_cv"] * 0.85)
                qty = int(max(0, round(rng.normal(mean_demand, sigma))))

                rows.append(
                    {
                        "date": cur_date.isoformat(),
                        "dealership_id": dlr["node_id"],
                        "sku_id": sku["sku_id"],
                        "demand_qty": qty,
                        "is_festive": is_festive,
                        "rain_mm": rain_mm,
                        "temp_c": temp_c,
                        "data_source": "SIMULATED",
                    }
                )

    return pd.DataFrame(rows)


def generate_initial_inventory(
    seed: int = 108,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic starting inventory for dealerships and distribution hubs.

    Deliberately creates a realistic mix of CRITICAL, REORDER NOW, WATCH,
    HEALTHY, and OVERSTOCK positions across Delhi NCR so the risk engine
    and LP transfer optimizer have meaningful trade-offs to resolve.
    """
    rng = np.random.default_rng(seed)

    # Carefully varied coverage profiles (in days of baseline demand)
    dealer_rows = []
    # Targeted edge cases so executive demo highlights real supply chain dynamics
    forced_profiles = {
        ("DLR_DELHI", "SKU-BP-01"): (0.9, 0.0),       # Critical stockout risk
        ("DLR_DELHI", "SKU-CL-02"): (1.5, 0.0),       # Critical / high urgency
        ("DLR_NOIDA", "SKU-SS-03"): (1.2, 0.3),       # Critical
        ("DLR_NOIDA", "SKU-WB-06"): (1.8, 0.0),       # Reorder now (monsoon sensitive)
        ("DLR_GHAZIABAD", "SKU-OF-07"): (1.1, 0.0),   # Critical fast-mover
        ("DLR_GHAZIABAD", "SKU-BP-01"): (2.4, 0.0),   # Reorder now
        ("DLR_FARIDABAD", "SKU-AB-04"): (1.6, 0.0),   # Critical
        ("DLR_FARIDABAD", "SKU-AF-05"): (9.5, 0.0),   # Overstock
        ("DLR_GURUGRAM", "SKU-SP-08"): (8.8, 0.0),    # Overstock
        ("DLR_GURUGRAM", "SKU-CL-02"): (2.2, 0.5),    # Reorder now
    }

    for dlr in DEALERSHIPS:
        for sku in SKUS:
            avg = sku["base_daily_demand"] * dlr["demand_multiplier"]
            key = (dlr["node_id"], sku["sku_id"])
            if key in forced_profiles:
                on_hand_days, transit_days = forced_profiles[key]
            else:
                on_hand_days = float(rng.uniform(2.2, 7.6))
                transit_days = float(rng.choice([0.0, 0.0, 0.0, 0.8, 1.2]))

            on_hand = int(max(2, round(avg * on_hand_days)))
            in_transit = int(round(avg * transit_days))
            dealer_rows.append(
                {
                    "node_id": dlr["node_id"],
                    "node_name": dlr["node_name"],
                    "node_type": "DEALERSHIP",
                    "sku_id": sku["sku_id"],
                    "on_hand_qty": on_hand,
                    "in_transit_qty": in_transit,
                    "data_source": "SIMULATED",
                }
            )

    hub_rows = []
    for sku in SKUS:
        network_daily = sum(sku["base_daily_demand"] * d["demand_multiplier"] for d in DEALERSHIPS)
        # Manesar Mega-Hub carries ~12-16 days of network demand; Gurugram carries ~4.5-6.5 days
        for hub in HUBS:
            if hub["node_id"] == "HUB_MANESAR":
                cover_days = float(rng.uniform(11.5, 16.5))
            else:
                cover_days = float(rng.uniform(4.2, 6.8))
            qty = int(round(network_daily * cover_days))
            hub_rows.append(
                {
                    "node_id": hub["node_id"],
                    "node_name": hub["node_name"],
                    "node_type": "HUB",
                    "sku_id": sku["sku_id"],
                    "on_hand_qty": qty,
                    "in_transit_qty": 0,
                    "data_source": "SIMULATED",
                }
            )

    return pd.DataFrame(dealer_rows), pd.DataFrame(hub_rows)
