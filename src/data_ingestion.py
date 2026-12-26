"""Live data ingestion, CSV/Excel validation, template generation, and safe overrides.

Allows users to upload CSV/XLSX files (Inventory, Historical Demand, SKU Parameters)
or edit facts & figures inline via Streamlit's interactive data editor.
Preserves full transparency by tagging uploaded records as 'USER_UPLOADED'.
"""

from __future__ import annotations

import io
from typing import Dict, List, Tuple

import pandas as pd

from src.config import get_nodes_df, get_skus_df

INV_REQUIRED_COLS = ["node_id", "sku_id", "on_hand_qty", "in_transit_qty"]
DEMAND_REQUIRED_COLS = ["date", "dealership_id", "sku_id", "demand_qty"]
SKU_REQUIRED_COLS = ["sku_id", "unit_cost_inr", "lead_time_days", "ordering_cost_inr", "holding_rate_annual"]


def read_uploaded_table(uploaded_file) -> pd.DataFrame:
    """Read a Streamlit UploadedFile (CSV or XLSX) into a DataFrame."""
    name = (uploaded_file.name or "").lower()
    raw = uploaded_file.getvalue()
    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(raw))
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to UTF-8 CSV bytes for download templates."""
    return df.to_csv(index=False).encode("utf-8")


def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    return out


def validate_and_merge_inventory(
    uploaded_df: pd.DataFrame,
    current_inv_df: pd.DataFrame,
) -> Tuple[pd.DataFrame | None, pd.DataFrame | None, List[str], List[str]]:
    """Validate uploaded dealership/hub inventory and merge safely onto the current state.

    Supports partial updates (e.g., uploading only 5 rows for Delhi updates those 5 rows
    while keeping all other rows intact).
    Returns: (dealer_inv_df, hub_inv_df, errors, warnings)
    """
    errors: List[str] = []
    warnings: List[str] = []
    df = _normalize_cols(uploaded_df)

    missing = [c for c in INV_REQUIRED_COLS if c not in df.columns]
    if missing:
        return None, None, [f"Missing required columns: {', '.join(missing)}"], warnings

    nodes_map = get_nodes_df().set_index("node_id")[["node_name", "node_type"]].to_dict(orient="index")
    valid_skus = set(get_skus_df()["sku_id"].tolist())

    # Coerce numeric columns cleanly
    for col in ("on_hand_qty", "in_transit_qty"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            errors.append(f"Column '{col}' contains non-numeric or blank values.")
        elif (df[col] < 0).any():
            errors.append(f"Column '{col}' cannot contain negative numbers.")

    df["node_id"] = df["node_id"].astype(str).str.strip().str.upper()
    df["sku_id"] = df["sku_id"].astype(str).str.strip().str.upper()

    bad_nodes = sorted(set(df["node_id"]) - set(nodes_map.keys()))
    if bad_nodes:
        errors.append(f"Unknown node_id values: {', '.join(bad_nodes[:5])}")

    bad_skus = sorted(set(df["sku_id"]) - valid_skus)
    if bad_skus:
        errors.append(f"Unknown sku_id values: {', '.join(bad_skus[:5])}")

    if errors:
        return None, None, errors, warnings

    # Start from current snapshot and apply row-level overrides
    base = current_inv_df[
        ["node_id", "node_name", "node_type", "sku_id", "on_hand_qty", "in_transit_qty", "data_source"]
    ].copy()
    base["key"] = base["node_id"] + "||" + base["sku_id"]
    base_idx = base.set_index("key")

    updated_count = 0
    for _, row in df.iterrows():
        key = f"{row['node_id']}||{row['sku_id']}"
        oh = int(round(float(row["on_hand_qty"])))
        it = int(round(float(row["in_transit_qty"])))
        if key in base_idx.index:
            base_idx.loc[key, "on_hand_qty"] = oh
            base_idx.loc[key, "in_transit_qty"] = it
            base_idx.loc[key, "data_source"] = "USER_UPLOADED"
            updated_count += 1
        else:
            meta = nodes_map[row["node_id"]]
            base_idx.loc[key] = [
                row["node_id"],
                meta["node_name"],
                meta["node_type"],
                row["sku_id"],
                oh,
                it,
                "USER_UPLOADED",
            ]
            updated_count += 1

    merged = base_idx.reset_index(drop=True)
    if updated_count < len(merged):
        warnings.append(
            f"Partial upload applied: updated {updated_count} row(s), retained {len(merged) - updated_count} existing row(s)."
        )
    else:
        warnings.append(f"Updated all {updated_count} inventory rows from your uploaded data.")

    dealer_df = merged[merged["node_type"] == "DEALERSHIP"].copy().reset_index(drop=True)
    hub_df = merged[merged["node_type"] == "HUB"].copy().reset_index(drop=True)
    return dealer_df, hub_df, errors, warnings


def validate_historical_demand(
    uploaded_df: pd.DataFrame,
) -> Tuple[pd.DataFrame | None, List[str], List[str]]:
    """Validate uploaded historical daily demand CSV/XLSX for ML retraining."""
    errors: List[str] = []
    warnings: List[str] = []
    df = _normalize_cols(uploaded_df)

    missing = [c for c in DEMAND_REQUIRED_COLS if c not in df.columns]
    if missing:
        return None, [f"Missing required columns: {', '.join(missing)}"], warnings

    valid_dealers = set(
        get_nodes_df().query("node_type == 'DEALERSHIP'")["node_id"].tolist()
    )
    valid_skus = set(get_skus_df()["sku_id"].tolist())

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        errors.append("Column 'date' contains invalid date values.")

    df["demand_qty"] = pd.to_numeric(df["demand_qty"], errors="coerce")
    if df["demand_qty"].isna().any() or (df["demand_qty"] < 0).any():
        errors.append("Column 'demand_qty' must contain non-negative numbers.")

    df["dealership_id"] = df["dealership_id"].astype(str).str.strip().str.upper()
    df["sku_id"] = df["sku_id"].astype(str).str.strip().str.upper()

    bad_dlrs = sorted(set(df["dealership_id"]) - valid_dealers)
    if bad_dlrs:
        errors.append(f"Unknown dealership_id values: {', '.join(bad_dlrs[:5])}")

    bad_skus = sorted(set(df["sku_id"]) - valid_skus)
    if bad_skus:
        errors.append(f"Unknown sku_id values: {', '.join(bad_skus[:5])}")

    if len(df) < 120:
        errors.append(f"At least 120 historical rows are needed to retrain ML models (received {len(df)}).")

    if errors:
        return None, errors, warnings

    # Optional enrichment columns default sensibly if omitted
    if "is_festive" not in df.columns:
        df["is_festive"] = 0
        warnings.append("Column 'is_festive' omitted — defaulted to 0.")
    else:
        df["is_festive"] = pd.to_numeric(df["is_festive"], errors="coerce").fillna(0).astype(int).clip(0, 1)

    if "rain_mm" not in df.columns:
        df["rain_mm"] = 0.0
        warnings.append("Column 'rain_mm' omitted — defaulted to 0.0.")
    else:
        df["rain_mm"] = pd.to_numeric(df["rain_mm"], errors="coerce").fillna(0.0).clip(lower=0.0)

    if "temp_c" not in df.columns:
        df["temp_c"] = 25.0
        warnings.append("Column 'temp_c' omitted — defaulted to 25.0°C.")
    else:
        df["temp_c"] = pd.to_numeric(df["temp_c"], errors="coerce").fillna(25.0)

    df["demand_qty"] = df["demand_qty"].round().astype(int)
    df["data_source"] = "USER_UPLOADED"
    keep = ["date", "dealership_id", "sku_id", "demand_qty", "is_festive", "rain_mm", "temp_c", "data_source"]
    clean = df[keep].sort_values(["date", "dealership_id", "sku_id"]).reset_index(drop=True)
    return clean, errors, warnings


def validate_and_merge_skus(
    uploaded_df: pd.DataFrame,
    current_skus_df: pd.DataFrame,
) -> Tuple[pd.DataFrame | None, List[str], List[str]]:
    """Validate uploaded SKU cost / lead-time parameters and merge onto catalog."""
    errors: List[str] = []
    warnings: List[str] = []
    df = _normalize_cols(uploaded_df)

    missing = [c for c in SKU_REQUIRED_COLS if c not in df.columns]
    if missing:
        return None, [f"Missing required columns: {', '.join(missing)}"], warnings

    df["sku_id"] = df["sku_id"].astype(str).str.strip().str.upper()
    valid_skus = set(current_skus_df["sku_id"].tolist())
    bad_skus = sorted(set(df["sku_id"]) - valid_skus)
    if bad_skus:
        errors.append(f"Unknown sku_id values: {', '.join(bad_skus[:5])}")

    numeric_checks = [
        ("unit_cost_inr", 1.0, 500000.0),
        ("lead_time_days", 0.25, 60.0),
        ("ordering_cost_inr", 10.0, 100000.0),
        ("holding_rate_annual", 0.01, 1.5),
    ]
    if "weight_kg" in df.columns:
        numeric_checks.append(("weight_kg", 0.05, 500.0))

    for col, lo, hi in numeric_checks:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any() or (df[col] < lo).any() or (df[col] > hi).any():
            errors.append(f"Column '{col}' must be numeric within [{lo}, {hi}].")

    if errors:
        return None, errors, warnings

    merged = current_skus_df.set_index("sku_id").copy()
    update_cols = [c for c, _, _ in numeric_checks]
    for extra in ("part_name", "abc_class", "criticality_multiplier"):
        if extra in df.columns:
            update_cols.append(extra)

    updated = 0
    for _, row in df.iterrows():
        sid = row["sku_id"]
        if sid in merged.index:
            for col in update_cols:
                if pd.notna(row[col]):
                    merged.loc[sid, col] = row[col]
            updated += 1

    warnings.append(f"Updated pricing/lead-time parameters for {updated} SKU(s).")
    return merged.reset_index(), errors, warnings


def build_data_templates(
    current_inv_df: pd.DataFrame,
    skus_df: pd.DataFrame,
    hist_df: pd.DataFrame,
) -> Dict[str, bytes]:
    """Generate downloadable CSV templates pre-filled with current valid IDs."""
    inv_tpl = current_inv_df[["node_id", "node_name", "node_type", "sku_id", "on_hand_qty", "in_transit_qty"]].copy()
    sku_tpl = skus_df[
        [
            "sku_id",
            "part_name",
            "abc_class",
            "unit_cost_inr",
            "weight_kg",
            "ordering_cost_inr",
            "holding_rate_annual",
            "lead_time_days",
            "criticality_multiplier",
        ]
    ].copy()
    dem_tpl = hist_df.tail(280).copy()
    dem_tpl["date"] = pd.to_datetime(dem_tpl["date"]).dt.strftime("%Y-%m-%d")
    dem_tpl = dem_tpl[["date", "dealership_id", "sku_id", "demand_qty", "is_festive", "rain_mm", "temp_c"]]

    return {
        "inventory_template.csv": to_csv_bytes(inv_tpl),
        "sku_parameters_template.csv": to_csv_bytes(sku_tpl),
        "historical_demand_template.csv": to_csv_bytes(dem_tpl),
    }
