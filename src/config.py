"""Configuration, network topology, SKU catalog, scenarios, and design tokens."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "digital_twin.db"

# Design palette — Maruti-inspired automotive control tower
COLORS = {
    "navy": "#0B2E6B",
    "blue": "#1D4ED8",
    "sky": "#38BDF8",
    "teal": "#0D9488",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "orange": "#EA580C",
    "crimson": "#DC2626",
    "slate": "#475569",
    "muted": "#94A3B8",
    "bg_card": "#F8FAFC",
}

STATUS_COLORS = {
    "CRITICAL": "#DC2626",
    "REORDER NOW": "#EA580C",
    "WATCH": "#F59E0B",
    "HEALTHY": "#10B981",
    "OVERSTOCK": "#3B82F6",
}

# NCR Distribution Hubs (2)
HUBS: List[dict] = [
    {
        "node_id": "HUB_MANESAR",
        "node_name": "Manesar Regional Hub",
        "node_type": "HUB",
        "city": "Manesar",
        "zone": "West NCR Industrial",
        "lat": 28.3563,
        "lon": 76.9366,
        "demand_multiplier": 0.0,
        "capacity_units": 32000,
        "role": "Primary Regional Mega-Hub",
        "dispatch_cost_per_trip": 950.0,
    },
    {
        "node_id": "HUB_GURUGRAM",
        "node_name": "Gurugram Satellite Hub",
        "node_type": "HUB",
        "city": "Gurugram",
        "zone": "Central NCR",
        "lat": 28.4817,
        "lon": 77.0873,
        "demand_multiplier": 0.0,
        "capacity_units": 14000,
        "role": "Fast-Moving Urban Satellite Hub",
        "dispatch_cost_per_trip": 600.0,
    },
]

# Delhi NCR Dealerships (5)
DEALERSHIPS: List[dict] = [
    {
        "node_id": "DLR_DELHI",
        "node_name": "Delhi Dealership",
        "node_type": "DEALERSHIP",
        "city": "Delhi",
        "zone": "Central Delhi",
        "lat": 28.6139,
        "lon": 77.2090,
        "demand_multiplier": 1.38,
        "capacity_units": 6500,
        "role": "Flagship Metro Service Center",
        "dispatch_cost_per_trip": 0.0,
    },
    {
        "node_id": "DLR_GURUGRAM",
        "node_name": "Gurugram Dealership",
        "node_type": "DEALERSHIP",
        "city": "Gurugram",
        "zone": "South-West NCR",
        "lat": 28.4595,
        "lon": 77.0266,
        "demand_multiplier": 1.15,
        "capacity_units": 5200,
        "role": "Urban High-Throughput Workshop",
        "dispatch_cost_per_trip": 0.0,
    },
    {
        "node_id": "DLR_NOIDA",
        "node_name": "Noida Dealership",
        "node_type": "DEALERSHIP",
        "city": "Noida",
        "zone": "East NCR",
        "lat": 28.5355,
        "lon": 77.3910,
        "demand_multiplier": 1.08,
        "capacity_units": 4800,
        "role": "Expressway Corridor Center",
        "dispatch_cost_per_trip": 0.0,
    },
    {
        "node_id": "DLR_FARIDABAD",
        "node_name": "Faridabad Dealership",
        "node_type": "DEALERSHIP",
        "city": "Faridabad",
        "zone": "South NCR",
        "lat": 28.4089,
        "lon": 77.3178,
        "demand_multiplier": 0.88,
        "capacity_units": 4200,
        "role": "Industrial Belt Service Hub",
        "dispatch_cost_per_trip": 0.0,
    },
    {
        "node_id": "DLR_GHAZIABAD",
        "node_name": "Ghaziabad Dealership",
        "node_type": "DEALERSHIP",
        "city": "Ghaziabad",
        "zone": "North-East NCR",
        "lat": 28.6692,
        "lon": 77.4538,
        "demand_multiplier": 0.96,
        "capacity_units": 4400,
        "role": "Peri-Urban Volume Dealership",
        "dispatch_cost_per_trip": 0.0,
    },
]

# Simulated Automotive Spare Parts Catalog (8 SKUs, ABC classified)
SKUS: List[dict] = [
    {
        "sku_id": "SKU-BP-01",
        "part_name": "Brake Pad Set",
        "category": "Braking",
        "abc_class": "A",
        "unit_cost_inr": 1850.0,
        "weight_kg": 2.4,
        "ordering_cost_inr": 1600.0,
        "holding_rate_annual": 0.22,
        "base_daily_demand": 26.0,
        "demand_cv": 0.24,
        "lead_time_days": 2.2,
        "lead_time_std_days": 0.45,
        "criticality_multiplier": 2.2,
        "compatible_models": "Swift, Baleno, Dzire, Fronx",
    },
    {
        "sku_id": "SKU-CL-02",
        "part_name": "Clutch Assembly Kit",
        "category": "Drivetrain",
        "abc_class": "A",
        "unit_cost_inr": 4450.0,
        "weight_kg": 6.2,
        "ordering_cost_inr": 2600.0,
        "holding_rate_annual": 0.24,
        "base_daily_demand": 10.5,
        "demand_cv": 0.28,
        "lead_time_days": 3.2,
        "lead_time_std_days": 0.65,
        "criticality_multiplier": 2.8,
        "compatible_models": "Ertiga, Brezza, Dzire, XL6",
    },
    {
        "sku_id": "SKU-SS-03",
        "part_name": "Suspension Strut Kit",
        "category": "Suspension",
        "abc_class": "A",
        "unit_cost_inr": 3200.0,
        "weight_kg": 5.5,
        "ordering_cost_inr": 2200.0,
        "holding_rate_annual": 0.23,
        "base_daily_demand": 12.0,
        "demand_cv": 0.26,
        "lead_time_days": 3.0,
        "lead_time_std_days": 0.55,
        "criticality_multiplier": 2.4,
        "compatible_models": "Grand Vitara, Brezza, Baleno",
    },
    {
        "sku_id": "SKU-AB-04",
        "part_name": "Alternator Drive Belt",
        "category": "Engine",
        "abc_class": "A",
        "unit_cost_inr": 980.0,
        "weight_kg": 0.55,
        "ordering_cost_inr": 1150.0,
        "holding_rate_annual": 0.20,
        "base_daily_demand": 18.0,
        "demand_cv": 0.22,
        "lead_time_days": 2.0,
        "lead_time_std_days": 0.35,
        "criticality_multiplier": 2.0,
        "compatible_models": "WagonR, Alto K10, Celerio, Swift",
    },
    {
        "sku_id": "SKU-AF-05",
        "part_name": "Air Filter Element",
        "category": "Filtration",
        "abc_class": "B",
        "unit_cost_inr": 420.0,
        "weight_kg": 0.45,
        "ordering_cost_inr": 900.0,
        "holding_rate_annual": 0.19,
        "base_daily_demand": 38.0,
        "demand_cv": 0.18,
        "lead_time_days": 1.8,
        "lead_time_std_days": 0.30,
        "criticality_multiplier": 1.3,
        "compatible_models": "Swift, WagonR, Baleno, Brezza",
    },
    {
        "sku_id": "SKU-WB-06",
        "part_name": "Wiper Blade Pair",
        "category": "Body & Safety",
        "abc_class": "B",
        "unit_cost_inr": 560.0,
        "weight_kg": 0.65,
        "ordering_cost_inr": 950.0,
        "holding_rate_annual": 0.19,
        "base_daily_demand": 22.0,
        "demand_cv": 0.32,
        "lead_time_days": 2.0,
        "lead_time_std_days": 0.35,
        "criticality_multiplier": 1.5,
        "compatible_models": "All NCR passenger models",
    },
    {
        "sku_id": "SKU-OF-07",
        "part_name": "Oil Filter Cartridge",
        "category": "Filtration",
        "abc_class": "C",
        "unit_cost_inr": 240.0,
        "weight_kg": 0.38,
        "ordering_cost_inr": 750.0,
        "holding_rate_annual": 0.18,
        "base_daily_demand": 54.0,
        "demand_cv": 0.16,
        "lead_time_days": 1.5,
        "lead_time_std_days": 0.25,
        "criticality_multiplier": 1.2,
        "compatible_models": "All K-Series petrol models",
    },
    {
        "sku_id": "SKU-SP-08",
        "part_name": "Iridium Spark Plug Set",
        "category": "Ignition",
        "abc_class": "C",
        "unit_cost_inr": 310.0,
        "weight_kg": 0.28,
        "ordering_cost_inr": 800.0,
        "holding_rate_annual": 0.18,
        "base_daily_demand": 42.0,
        "demand_cv": 0.19,
        "lead_time_days": 1.8,
        "lead_time_std_days": 0.30,
        "criticality_multiplier": 1.1,
        "compatible_models": "Swift, Dzire, Baleno, Fronx",
    },
]

# NCR transportation parameters (simulated rates in INR)
ROAD_DISTANCE_FACTOR = 1.28  # Haversine-to-road multiplier for NCR corridors
FREIGHT_RATE_INR_PER_KG_KM = 0.62  # Variable LTL freight cost
HUB_HANDLING_INR_PER_UNIT: Dict[str, float] = {
    "HUB_MANESAR": 8.5,      # Lower mega-hub handling cost
    "HUB_GURUGRAM": 14.0,    # Slightly higher urban satellite storage/handling cost
}

# Pre-configured planning scenarios
SCENARIOS: Dict[str, dict] = {
    "Normal Operations": {
        "description": "Baseline NCR demand, standard highway lead times, full hub capacity.",
        "festive_flag": 0,
        "demand_uplift_pct": 0,
        "rain_override_mm": None,
        "extra_delay_days": 0.0,
        "service_level": 0.95,
        "hub_availability": {"HUB_MANESAR": 1.0, "HUB_GURUGRAM": 1.0},
    },
    "Pre-Festive (Navratri)": {
        "description": "Moderate pre-delivery & periodic service surge (+18% demand) across NCR.",
        "festive_flag": 1,
        "demand_uplift_pct": 18,
        "rain_override_mm": None,
        "extra_delay_days": 0.3,
        "service_level": 0.96,
        "hub_availability": {"HUB_MANESAR": 1.0, "HUB_GURUGRAM": 1.0},
    },
    "Peak Festive (Diwali)": {
        "description": "High-season workshop surge (+35% demand) with NCR congestion (+0.8 day delay).",
        "festive_flag": 1,
        "demand_uplift_pct": 35,
        "rain_override_mm": None,
        "extra_delay_days": 0.8,
        "service_level": 0.98,
        "hub_availability": {"HUB_MANESAR": 1.0, "HUB_GURUGRAM": 1.0},
    },
    "Monsoon Disruption": {
        "description": "Heavy rainfall (28 mm/day), wiper/brake wear spike (+12%), flooded corridors (+1.2 day delay).",
        "festive_flag": 0,
        "demand_uplift_pct": 12,
        "rain_override_mm": 28.0,
        "extra_delay_days": 1.2,
        "service_level": 0.96,
        "hub_availability": {"HUB_MANESAR": 1.0, "HUB_GURUGRAM": 1.0},
    },
    "Manesar Hub Disruption": {
        "description": "Stress test: Manesar Mega-Hub operates at 35% capacity; Gurugram Satellite Hub absorbs load.",
        "festive_flag": 0,
        "demand_uplift_pct": 5,
        "rain_override_mm": None,
        "extra_delay_days": 0.5,
        "service_level": 0.95,
        "hub_availability": {"HUB_MANESAR": 0.35, "HUB_GURUGRAM": 1.0},
    },
    "Custom Scenario": {
        "description": "Adjust sliders below to stress-test custom demand, service level, and transit delays.",
        "festive_flag": 0,
        "demand_uplift_pct": 10,
        "rain_override_mm": None,
        "extra_delay_days": 0.0,
        "service_level": 0.95,
        "hub_availability": {"HUB_MANESAR": 1.0, "HUB_GURUGRAM": 1.0},
    },
}

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
TOMTOM_FLOW_URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData/relative0/10/json"

WMO_WEATHER_CODES: Dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Light snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm w/ hail",
    99: "Severe thunderstorm",
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two GPS coordinates."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * r * math.asin(math.sqrt(a))


def estimated_road_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Estimate NCR road driving distance using a calibrated corridor multiplier."""
    return round(haversine_km(lat1, lon1, lat2, lon2) * ROAD_DISTANCE_FACTOR, 1)


def get_nodes_df() -> pd.DataFrame:
    """Return combined DataFrame of hubs and dealerships."""
    return pd.DataFrame(HUBS + DEALERSHIPS)


def get_skus_df() -> pd.DataFrame:
    """Return DataFrame of simulated spare-parts SKU catalog."""
    return pd.DataFrame(SKUS)


def compute_distance_matrix() -> pd.DataFrame:
    """Build hub-to-dealership road distance and unit freight matrix."""
    rows = []
    for hub in HUBS:
        for dlr in DEALERSHIPS:
            air_km = round(haversine_km(hub["lat"], hub["lon"], dlr["lat"], dlr["lon"]), 1)
            road_km = estimated_road_km(hub["lat"], hub["lon"], dlr["lat"], dlr["lon"])
            # Typical transit time in hours assuming ~34 km/h NCR urban-highway average
            transit_hours = round(max(0.35, road_km / 34.0), 2)
            rows.append(
                {
                    "hub_id": hub["node_id"],
                    "hub_name": hub["node_name"],
                    "dealership_id": dlr["node_id"],
                    "dealership_name": dlr["node_name"],
                    "air_km": air_km,
                    "road_km": road_km,
                    "est_transit_hours": transit_hours,
                    "handling_cost_per_unit": HUB_HANDLING_INR_PER_UNIT[hub["node_id"]],
                }
            )
    return pd.DataFrame(rows)
