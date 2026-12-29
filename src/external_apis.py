"""Live external telemetry clients: Open-Meteo weather & optional TomTom Traffic Flow.

STRICT TRANSPARENCY:
- Never fabricates live weather or traffic telemetry.
- Returns explicit status flags ('LIVE', 'NOT_CONFIGURED', 'UNAVAILABLE').
"""

from __future__ import annotations

from datetime import datetime
from typing import Tuple

import pandas as pd
import requests

from src.config import OPEN_METEO_URL, TOMTOM_FLOW_URL, WMO_WEATHER_CODES

_PLACEHOLDER_KEYS = {"", "your_tomtom_api_key", "your_tomtom_api_key_here"}


def _now_ist_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fetch_all_weather(nodes_df: pd.DataFrame, timeout: int = 12) -> Tuple[pd.DataFrame, str, bool]:
    """Fetch current live weather for all NCR hubs & dealerships via Open-Meteo batch API.

    Returns (weather_df, status_message, is_live).
    """
    fetched_at = _now_ist_str()
    if nodes_df.empty:
        return pd.DataFrame(), "No network nodes configured", False

    lats = ",".join(f"{float(v):.4f}" for v in nodes_df["lat"])
    lons = ",".join(f"{float(v):.4f}" for v in nodes_df["lon"])
    params = {
        "latitude": lats,
        "longitude": lons,
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code",
        "timezone": "Asia/Kolkata",
    }

    try:
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        # Open-Meteo returns a dict for 1 coordinate, or a list for multiple coordinates
        items = payload if isinstance(payload, list) else [payload]

        rows = []
        for idx, (_, node) in enumerate(nodes_df.iterrows()):
            current = items[idx].get("current", {}) if idx < len(items) else {}
            wcode = current.get("weather_code")
            wlabel = WMO_WEATHER_CODES.get(int(wcode), f"Code {wcode}") if wcode is not None else "Unknown"
            rows.append(
                {
                    "fetched_at": fetched_at,
                    "node_id": node["node_id"],
                    "node_name": node["node_name"],
                    "node_type": node["node_type"],
                    "lat": float(node["lat"]),
                    "lon": float(node["lon"]),
                    "temperature_2m": current.get("temperature_2m"),
                    "relative_humidity_2m": current.get("relative_humidity_2m"),
                    "precipitation": current.get("precipitation"),
                    "wind_speed_10m": current.get("wind_speed_10m"),
                    "weather_code": int(wcode) if wcode is not None else None,
                    "weather_label": wlabel,
                    "status": "LIVE",
                    "data_source": "OPEN-METEO LIVE API",
                }
            )
        return pd.DataFrame(rows), f"Live Open-Meteo weather connected ({len(rows)} NCR nodes)", True

    except Exception as exc:
        rows = []
        for _, node in nodes_df.iterrows():
            rows.append(
                {
                    "fetched_at": fetched_at,
                    "node_id": node["node_id"],
                    "node_name": node["node_name"],
                    "node_type": node["node_type"],
                    "lat": float(node["lat"]),
                    "lon": float(node["lon"]),
                    "temperature_2m": None,
                    "relative_humidity_2m": None,
                    "precipitation": None,
                    "wind_speed_10m": None,
                    "weather_code": None,
                    "weather_label": "Unavailable",
                    "status": "UNAVAILABLE",
                    "data_source": "UNAVAILABLE",
                }
            )
        return pd.DataFrame(rows), f"Open-Meteo unavailable: {type(exc).__name__}", False


def fetch_all_traffic(
    dealerships_df: pd.DataFrame,
    api_key: str | None,
    timeout: int = 10,
) -> Tuple[pd.DataFrame, str, bool]:
    """Fetch live road-segment traffic flow from TomTom API for each NCR dealership.

    If no valid API key is supplied, returns explicit NOT_CONFIGURED rows with None values.
    Never fabricates live traffic speeds.
    """
    fetched_at = _now_ist_str()
    clean_key = (api_key or "").strip()
    if clean_key.lower() in _PLACEHOLDER_KEYS:
        rows = [
            {
                "fetched_at": fetched_at,
                "node_id": row["node_id"],
                "node_name": row["node_name"],
                "current_speed_kmph": None,
                "free_flow_speed_kmph": None,
                "congestion_ratio": None,
                "delay_multiplier": 1.0,
                "confidence": None,
                "status": "NOT_CONFIGURED",
                "data_source": "NONE (KEY NOT SET)",
            }
            for _, row in dealerships_df.iterrows()
        ]
        return (
            pd.DataFrame(rows),
            "TomTom API key not configured — live traffic intentionally disabled (not fabricated)",
            False,
        )

    rows = []
    live_count = 0
    errors = []
    for _, node in dealerships_df.iterrows():
        params = {
            "point": f"{float(node['lat']):.5f},{float(node['lon']):.5f}",
            "unit": "KMPH",
            "key": clean_key,
        }
        try:
            resp = requests.get(TOMTOM_FLOW_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            d = resp.json().get("flowSegmentData", {})
            cur_spd = float(d["currentSpeed"]) if d.get("currentSpeed") is not None else None
            ff_spd = float(d["freeFlowSpeed"]) if d.get("freeFlowSpeed") is not None else None
            conf = float(d["confidence"]) if d.get("confidence") is not None else None

            if cur_spd is not None and ff_spd and ff_spd > 0:
                ratio = max(0.15, min(1.2, cur_spd / ff_spd))
                # Delay multiplier: 1.0 when free-flowing (>=85%), scales upward with congestion
                delay_mult = round(min(2.2, max(1.0, 0.90 / ratio)), 2) if ratio < 0.85 else 1.0
            else:
                ratio = None
                delay_mult = 1.0

            live_count += 1
            rows.append(
                {
                    "fetched_at": fetched_at,
                    "node_id": node["node_id"],
                    "node_name": node["node_name"],
                    "current_speed_kmph": round(cur_spd, 1) if cur_spd is not None else None,
                    "free_flow_speed_kmph": round(ff_spd, 1) if ff_spd is not None else None,
                    "congestion_ratio": round(ratio, 3) if ratio is not None else None,
                    "delay_multiplier": delay_mult,
                    "confidence": round(conf, 2) if conf is not None else None,
                    "status": "LIVE",
                    "data_source": "TOMTOM LIVE API",
                }
            )
        except Exception as exc:
            errors.append(f"{node['city']}: {type(exc).__name__}")
            rows.append(
                {
                    "fetched_at": fetched_at,
                    "node_id": node["node_id"],
                    "node_name": node["node_name"],
                    "current_speed_kmph": None,
                    "free_flow_speed_kmph": None,
                    "congestion_ratio": None,
                    "delay_multiplier": 1.0,
                    "confidence": None,
                    "status": "UNAVAILABLE",
                    "data_source": "UNAVAILABLE",
                }
            )

    if live_count > 0:
        msg = f"Live TomTom traffic connected ({live_count}/{len(dealerships_df)} corridors)"
        if errors:
            msg += f" | Partial errors: {'; '.join(errors[:2])}"
        return pd.DataFrame(rows), msg, True

    return (
        pd.DataFrame(rows),
        f"TomTom API unavailable ({'; '.join(errors[:2]) or 'check key/quota'})",
        False,
    )


def simulate_traffic_demo(
    dealerships_df: pd.DataFrame,
    profile: str = "Moderate Rush Hour",
) -> Tuple[pd.DataFrame, str]:
    """Generate explicitly labelled SIMULATED traffic conditions for demo purposes ONLY.

    Never labeled as 'LIVE' or 'TOMTOM'. Only invoked when the user explicitly turns on
    Simulated Traffic Demo mode in the sidebar while no live TomTom API key is active.
    """
    fetched_at = _now_ist_str()
    presets = {
        "Light / Free-Flow": (39.0, 44.0, 0.04),
        "Moderate Rush Hour": (25.0, 42.0, 0.08),
        "Heavy NCR Congestion": (15.5, 42.0, 0.12),
    }
    base_spd, ff_spd, spread = presets.get(profile, presets["Moderate Rush Hour"])
    # Deterministic per-city corridor offsets so Delhi/Gurugram feel slightly busier
    city_factor = {
        "Delhi": 0.86,
        "Gurugram": 0.90,
        "Noida": 0.96,
        "Ghaziabad": 0.93,
        "Faridabad": 1.04,
    }
    rows = []
    for _, node in dealerships_df.iterrows():
        mult = city_factor.get(str(node.get("city", "")), 1.0)
        cur_spd = round(max(8.0, min(ff_spd, base_spd * mult)), 1)
        ratio = max(0.18, min(1.0, cur_spd / ff_spd))
        delay_mult = round(min(2.2, max(1.0, 0.90 / ratio)), 2) if ratio < 0.85 else 1.0
        rows.append(
            {
                "fetched_at": fetched_at,
                "node_id": node["node_id"],
                "node_name": node["node_name"],
                "current_speed_kmph": cur_spd,
                "free_flow_speed_kmph": ff_spd,
                "congestion_ratio": round(ratio, 3),
                "delay_multiplier": delay_mult,
                "confidence": None,
                "status": "SIMULATED",
                "data_source": f"SIMULATED DEMO ({profile})",
            }
        )
    return (
        pd.DataFrame(rows),
        f"SIMULATED Traffic Demo active ({profile}) — NOT live TomTom data",
    )
