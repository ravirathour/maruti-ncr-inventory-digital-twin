"""SQLite persistence layer for simulation snapshots, forecasts, live API logs, and transfers."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.config import DATA_DIR, DB_PATH, get_nodes_df, get_skus_df
from src.data_generator import generate_historical_demand, generate_initial_inventory


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection ensuring the parent data directory exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=20.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS nodes (
            node_id TEXT PRIMARY KEY,
            node_name TEXT NOT NULL,
            node_type TEXT NOT NULL,
            city TEXT,
            zone TEXT,
            lat REAL,
            lon REAL,
            demand_multiplier REAL,
            capacity_units INTEGER,
            role TEXT,
            dispatch_cost_per_trip REAL
        );

        CREATE TABLE IF NOT EXISTS skus (
            sku_id TEXT PRIMARY KEY,
            part_name TEXT NOT NULL,
            category TEXT,
            abc_class TEXT,
            unit_cost_inr REAL,
            weight_kg REAL,
            ordering_cost_inr REAL,
            holding_rate_annual REAL,
            base_daily_demand REAL,
            demand_cv REAL,
            lead_time_days REAL,
            lead_time_std_days REAL,
            criticality_multiplier REAL,
            compatible_models TEXT
        );

        CREATE TABLE IF NOT EXISTS historical_demand (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            dealership_id TEXT NOT NULL,
            sku_id TEXT NOT NULL,
            demand_qty INTEGER NOT NULL,
            is_festive INTEGER NOT NULL,
            rain_mm REAL,
            temp_c REAL,
            data_source TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_hist_date ON historical_demand(date);
        CREATE INDEX IF NOT EXISTS idx_hist_pair ON historical_demand(dealership_id, sku_id);

        CREATE TABLE IF NOT EXISTS inventory_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_ts TEXT NOT NULL,
            node_id TEXT NOT NULL,
            node_name TEXT,
            node_type TEXT NOT NULL,
            sku_id TEXT NOT NULL,
            on_hand_qty INTEGER NOT NULL,
            in_transit_qty INTEGER NOT NULL,
            data_source TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_inv_ts ON inventory_snapshots(snapshot_ts);

        CREATE TABLE IF NOT EXISTS weather_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fetched_at TEXT NOT NULL,
            node_id TEXT NOT NULL,
            node_name TEXT,
            node_type TEXT,
            temperature_2m REAL,
            relative_humidity_2m REAL,
            precipitation REAL,
            wind_speed_10m REAL,
            weather_code INTEGER,
            weather_label TEXT,
            status TEXT,
            data_source TEXT
        );

        CREATE TABLE IF NOT EXISTS traffic_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fetched_at TEXT NOT NULL,
            node_id TEXT NOT NULL,
            node_name TEXT,
            current_speed_kmph REAL,
            free_flow_speed_kmph REAL,
            congestion_ratio REAL,
            delay_multiplier REAL,
            confidence REAL,
            status TEXT,
            data_source TEXT
        );

        CREATE TABLE IF NOT EXISTS simulation_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_ts TEXT NOT NULL,
            scenario_name TEXT NOT NULL,
            service_level_target REAL,
            demand_uplift_pct REAL,
            extra_delay_days REAL,
            stockout_rate_pct REAL,
            expected_service_level_pct REAL,
            inventory_value_inr REAL,
            annual_holding_cost_inr REAL,
            replenishment_units INTEGER,
            replenishment_value_inr REAL,
            optimized_transport_cost_inr REAL,
            baseline_transport_cost_inr REAL,
            savings_inr REAL,
            shortage_units INTEGER,
            live_weather_ok INTEGER,
            live_traffic_ok INTEGER,
            notes_json TEXT
        );

        CREATE TABLE IF NOT EXISTS transfer_recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            hub_id TEXT NOT NULL,
            hub_name TEXT,
            dealership_id TEXT NOT NULL,
            dealership_name TEXT,
            sku_id TEXT NOT NULL,
            part_name TEXT,
            qty INTEGER NOT NULL,
            road_km REAL,
            unit_transport_cost_inr REAL,
            total_transport_cost_inr REAL,
            priority TEXT,
            FOREIGN KEY (run_id) REFERENCES simulation_runs(run_id)
        );

        CREATE TABLE IF NOT EXISTS forecast_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at TEXT NOT NULL,
            model_name TEXT NOT NULL,
            mae REAL,
            rmse REAL,
            mape REAL,
            r2 REAL,
            is_best INTEGER,
            train_rows INTEGER,
            test_rows INTEGER
        );
        """
    )


def init_and_seed_db(db_path: Path = DB_PATH, force_reseed: bool = False) -> None:
    """Create schema and seed initial reference and simulated tables idempotently."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with get_connection(db_path) as conn:
        _create_schema(conn)

        if force_reseed:
            for tbl in ("nodes", "skus", "historical_demand", "inventory_snapshots"):
                conn.execute(f"DELETE FROM {tbl}")
            conn.commit()

        node_count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        if node_count == 0:
            get_nodes_df().to_sql("nodes", conn, if_exists="append", index=False)

        sku_count = conn.execute("SELECT COUNT(*) FROM skus").fetchone()[0]
        if sku_count == 0:
            get_skus_df().to_sql("skus", conn, if_exists="append", index=False)

        hist_count = conn.execute("SELECT COUNT(*) FROM historical_demand").fetchone()[0]
        if hist_count == 0:
            hist_df = generate_historical_demand(days=365, seed=42)
            hist_df.to_sql("historical_demand", conn, if_exists="append", index=False)

        inv_count = conn.execute("SELECT COUNT(*) FROM inventory_snapshots").fetchone()[0]
        if inv_count == 0:
            dealer_inv, hub_inv = generate_initial_inventory(seed=108)
            ts = datetime.now().isoformat(timespec="seconds")
            snap = pd.concat([dealer_inv, hub_inv], ignore_index=True)
            snap.insert(0, "snapshot_ts", ts)
            snap.to_sql("inventory_snapshots", conn, if_exists="append", index=False)

        conn.commit()


def load_historical_demand(db_path: Path = DB_PATH) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT date, dealership_id, sku_id, demand_qty, is_festive, rain_mm, temp_c, data_source "
            "FROM historical_demand ORDER BY date, dealership_id, sku_id",
            conn,
        )
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_latest_inventory(db_path: Path = DB_PATH) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        latest_ts = conn.execute("SELECT MAX(snapshot_ts) FROM inventory_snapshots").fetchone()[0]
        if not latest_ts:
            return pd.DataFrame()
        df = pd.read_sql_query(
            "SELECT snapshot_ts, node_id, node_name, node_type, sku_id, on_hand_qty, in_transit_qty, data_source "
            "FROM inventory_snapshots WHERE snapshot_ts = ?",
            conn,
            params=(latest_ts,),
        )
    return df


def log_inventory_snapshot(
    dealer_inv: pd.DataFrame,
    hub_inv: pd.DataFrame,
    db_path: Path = DB_PATH,
) -> str:
    ts = datetime.now().isoformat(timespec="seconds")
    cols = ["node_id", "node_name", "node_type", "sku_id", "on_hand_qty", "in_transit_qty", "data_source"]
    snap = pd.concat([dealer_inv[cols], hub_inv[cols]], ignore_index=True)
    snap.insert(0, "snapshot_ts", ts)
    with get_connection(db_path) as conn:
        snap.to_sql("inventory_snapshots", conn, if_exists="append", index=False)
        conn.commit()
    return ts


def log_weather(weather_df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    if weather_df is None or weather_df.empty:
        return
    cols = [
        "fetched_at",
        "node_id",
        "node_name",
        "node_type",
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "weather_code",
        "weather_label",
        "status",
        "data_source",
    ]
    keep = [c for c in cols if c in weather_df.columns]
    with get_connection(db_path) as conn:
        weather_df[keep].to_sql("weather_logs", conn, if_exists="append", index=False)
        conn.commit()


def log_traffic(traffic_df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    if traffic_df is None or traffic_df.empty:
        return
    cols = [
        "fetched_at",
        "node_id",
        "node_name",
        "current_speed_kmph",
        "free_flow_speed_kmph",
        "congestion_ratio",
        "delay_multiplier",
        "confidence",
        "status",
        "data_source",
    ]
    keep = [c for c in cols if c in traffic_df.columns]
    with get_connection(db_path) as conn:
        traffic_df[keep].to_sql("traffic_logs", conn, if_exists="append", index=False)
        conn.commit()


def log_forecast_metrics(metrics_df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    if metrics_df is None or metrics_df.empty:
        return
    ts = datetime.now().isoformat(timespec="seconds")
    df = metrics_df.copy()
    df["logged_at"] = ts
    cols = ["logged_at", "model_name", "mae", "rmse", "mape", "r2", "is_best", "train_rows", "test_rows"]
    with get_connection(db_path) as conn:
        df[cols].to_sql("forecast_metrics", conn, if_exists="append", index=False)
        conn.commit()


def save_simulation_run(
    scenario_name: str,
    params: Dict,
    kpis: Dict,
    opt_summary: Dict,
    transfers_df: pd.DataFrame,
    live_weather_ok: bool,
    live_traffic_ok: bool,
    db_path: Path = DB_PATH,
) -> int:
    run_ts = datetime.now().isoformat(timespec="seconds")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO simulation_runs (
                run_ts, scenario_name, service_level_target, demand_uplift_pct,
                extra_delay_days, stockout_rate_pct, expected_service_level_pct,
                inventory_value_inr, annual_holding_cost_inr, replenishment_units,
                replenishment_value_inr, optimized_transport_cost_inr,
                baseline_transport_cost_inr, savings_inr, shortage_units,
                live_weather_ok, live_traffic_ok, notes_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_ts,
                scenario_name,
                float(params.get("service_level", 0.95)),
                float(params.get("demand_uplift_pct", 0.0)),
                float(params.get("extra_delay_days", 0.0)),
                float(kpis.get("stockout_rate_pct", 0.0)),
                float(kpis.get("expected_service_level_pct", 0.0)),
                float(kpis.get("inventory_value_inr", 0.0)),
                float(kpis.get("annual_holding_cost_inr", 0.0)),
                int(kpis.get("replenishment_units", 0)),
                float(kpis.get("replenishment_value_inr", 0.0)),
                float(opt_summary.get("optimized_transport_cost_inr", 0.0)),
                float(opt_summary.get("baseline_transport_cost_inr", 0.0)),
                float(opt_summary.get("cost_savings_inr", 0.0)),
                int(opt_summary.get("unmet_shortage_units", 0)),
                int(bool(live_weather_ok)),
                int(bool(live_traffic_ok)),
                json.dumps(params),
            ),
        )
        run_id = int(cur.lastrowid)

        if transfers_df is not None and not transfers_df.empty:
            tdf = transfers_df.copy()
            tdf["run_id"] = run_id
            cols = [
                "run_id",
                "hub_id",
                "hub_name",
                "dealership_id",
                "dealership_name",
                "sku_id",
                "part_name",
                "qty",
                "road_km",
                "unit_transport_cost_inr",
                "total_transport_cost_inr",
                "priority",
            ]
            tdf[cols].to_sql("transfer_recommendations", conn, if_exists="append", index=False)

        conn.commit()
    return run_id


def fetch_simulation_runs(limit: int = 50, db_path: Path = DB_PATH) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            f"SELECT * FROM simulation_runs ORDER BY run_id DESC LIMIT {int(limit)}",
            conn,
        )


def fetch_table_counts(db_path: Path = DB_PATH) -> pd.DataFrame:
    tables: List[str] = [
        "nodes",
        "skus",
        "historical_demand",
        "inventory_snapshots",
        "weather_logs",
        "traffic_logs",
        "simulation_runs",
        "transfer_recommendations",
        "forecast_metrics",
    ]
    rows = []
    with get_connection(db_path) as conn:
        for t in tables:
            cnt = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            rows.append({"Table": t, "Row Count": int(cnt)})
    return pd.DataFrame(rows)


def fetch_recent_weather_logs(limit: int = 35, db_path: Path = DB_PATH) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            f"SELECT * FROM weather_logs ORDER BY id DESC LIMIT {int(limit)}",
            conn,
        )


def fetch_recent_traffic_logs(limit: int = 35, db_path: Path = DB_PATH) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            f"SELECT * FROM traffic_logs ORDER BY id DESC LIMIT {int(limit)}",
            conn,
        )


def fetch_recent_transfers(run_id: int | None = None, limit: int = 100, db_path: Path = DB_PATH) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        if run_id is not None:
            return pd.read_sql_query(
                "SELECT * FROM transfer_recommendations WHERE run_id = ? ORDER BY qty DESC",
                conn,
                params=(int(run_id),),
            )
        return pd.read_sql_query(
            f"SELECT * FROM transfer_recommendations ORDER BY id DESC LIMIT {int(limit)}",
            conn,
        )


def load_skus(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load SKU catalog (reflects any user-uploaded parameter overrides)."""
    with get_connection(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM skus ORDER BY abc_class, sku_id", conn)
    return df if not df.empty else get_skus_df()


def replace_skus(skus_df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    """Persist updated SKU catalog parameters into SQLite."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM skus")
        skus_df.to_sql("skus", conn, if_exists="append", index=False)
        conn.commit()


def replace_historical_demand(demand_df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    """Replace historical_demand table with validated user-uploaded rows."""
    df = demand_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    cols = ["date", "dealership_id", "sku_id", "demand_qty", "is_festive", "rain_mm", "temp_c", "data_source"]
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM historical_demand")
        df[cols].to_sql("historical_demand", conn, if_exists="append", index=False)
        conn.commit()


def detect_data_provenance(inv_df: pd.DataFrame, hist_df: pd.DataFrame) -> str:
    """Return concise provenance label: 'USER_UPLOADED', 'MIXED', or 'SIMULATED'."""
    inv_sources = set(inv_df["data_source"].dropna().unique()) if not inv_df.empty else set()
    hist_sources = set(hist_df["data_source"].dropna().unique()) if not hist_df.empty else set()
    all_src = inv_sources | hist_sources
    if all_src == {"USER_UPLOADED"}:
        return "USER_UPLOADED"
    if "USER_UPLOADED" in all_src:
        return "MIXED"
    return "SIMULATED"

