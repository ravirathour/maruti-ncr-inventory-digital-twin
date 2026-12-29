"""Automated unit & integration tests for the Maruti NCR Inventory Digital Twin."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import compute_distance_matrix, get_nodes_df, get_skus_df
from src.data_generator import generate_historical_demand, generate_initial_inventory
from src.data_ingestion import (
    build_data_templates,
    validate_and_merge_inventory,
    validate_and_merge_skus,
    validate_historical_demand,
)
from src.database import (
    detect_data_provenance,
    fetch_simulation_runs,
    fetch_table_counts,
    init_and_seed_db,
    load_historical_demand,
    load_latest_inventory,
    save_simulation_run,
)
from src.external_apis import fetch_all_traffic, simulate_traffic_demo
from src.forecasting import predict_scenario_forecast, train_and_evaluate_models
from src.inventory_math import compute_inventory_policy, compute_network_kpis
from src.optimizer import optimize_transfers


def test_distance_matrix_and_catalog():
    nodes = get_nodes_df()
    skus = get_skus_df()
    dist = compute_distance_matrix()
    assert len(nodes) == 7  # 2 hubs + 5 dealerships
    assert len(skus) == 8
    assert len(dist) == 10  # 2 hubs * 5 dealerships
    assert (dist["road_km"] > 0).all()
    assert (dist["road_km"] >= dist["air_km"]).all()


def test_database_seed_and_persistence(tmp_path: Path):
    db = tmp_path / "test_twin.db"
    init_and_seed_db(db_path=db)
    counts = fetch_table_counts(db_path=db).set_index("Table")["Row Count"].to_dict()
    assert counts["nodes"] == 7
    assert counts["skus"] == 8
    assert counts["historical_demand"] == 365 * 5 * 8
    assert counts["inventory_snapshots"] == (5 + 2) * 8

    # Idempotency check
    init_and_seed_db(db_path=db)
    counts2 = fetch_table_counts(db_path=db).set_index("Table")["Row Count"].to_dict()
    assert counts2["historical_demand"] == counts["historical_demand"]

    hist = load_historical_demand(db_path=db)
    inv = load_latest_inventory(db_path=db)
    assert not hist.empty and not inv.empty


def test_traffic_never_fabricates_without_key():
    dlr_df = get_nodes_df()
    dlr_df = dlr_df[dlr_df["node_type"] == "DEALERSHIP"]
    tdf, msg, is_live = fetch_all_traffic(dlr_df, api_key="")
    assert is_live is False
    assert (tdf["status"] == "NOT_CONFIGURED").all()
    assert tdf["current_speed_kmph"].isna().all()
    assert "not fabricated" in msg.lower()


def test_simulated_traffic_demo_is_explicitly_labeled():
    dlr_df = get_nodes_df()
    dlr_df = dlr_df[dlr_df["node_type"] == "DEALERSHIP"]
    sim_df, sim_msg = simulate_traffic_demo(dlr_df, profile="Heavy NCR Congestion")
    assert len(sim_df) == 5
    assert (sim_df["status"] == "SIMULATED").all()
    assert sim_df["data_source"].str.contains("SIMULATED DEMO").all()
    assert (sim_df["delay_multiplier"] > 1.0).all()
    assert "not live" in sim_msg.lower()


def test_end_to_end_ml_math_lp_pipeline(tmp_path: Path):
    db = tmp_path / "e2e_twin.db"
    init_and_seed_db(db_path=db)

    hist = load_historical_demand(db_path=db)
    skus = get_skus_df()
    dealer_inv, hub_inv = generate_initial_inventory(seed=108)

    bundle = train_and_evaluate_models(hist)
    assert len(bundle.metrics_df) == 3
    assert bundle.metrics_df["rmse"].notna().all()
    assert bundle.metrics_df["r2"].iloc[0] > 0.50

    pair_fcst, horizon = predict_scenario_forecast(
        bundle=bundle,
        weather_by_node={},
        festive_flag=1,
        demand_uplift_pct=25,
        rain_override_mm=10.0,
        horizon_days=14,
    )
    assert len(pair_fcst) == 5 * 8
    assert len(horizon) == 14 * 5 * 8
    assert (pair_fcst["forecast_daily_demand"] > 0).all()

    policy = compute_inventory_policy(
        dealer_inv_df=dealer_inv,
        skus_df=skus,
        pair_forecast_df=pair_fcst,
        service_level=0.95,
        extra_delay_days=0.5,
    )
    assert (policy["safety_stock"] > 0).all()
    assert (policy["eoq"] > 0).all()
    assert (policy["reorder_point"] >= policy["safety_stock"]).all()
    assert policy["risk_status"].isin(["CRITICAL", "REORDER NOW", "WATCH", "HEALTHY", "OVERSTOCK"]).all()

    # Normal LP run
    transfers, hub_sum, opt_summary = optimize_transfers(policy, hub_inv, skus)
    assert opt_summary["allocated_units"] >= 0
    assert opt_summary["fill_rate_pct"] >= 0.0
    # Strict hub capacity check
    for _, hs in hub_sum.iterrows():
        assert hs["dispatched_units"] <= hs["effective_available_units"]

    # Hub disruption stress test (Manesar at 25%)
    _, hub_sum_d, opt_sum_d = optimize_transfers(
        policy, hub_inv, skus, hub_availability_factors={"HUB_MANESAR": 0.25, "HUB_GURUGRAM": 1.0}
    )
    assert opt_sum_d["unmet_shortage_units"] >= 0
    for _, hs in hub_sum_d.iterrows():
        assert hs["dispatched_units"] <= hs["effective_available_units"]

    kpis = compute_network_kpis(policy, hub_inv, skus, opt_summary)
    assert kpis["inventory_value_inr"] > 0
    assert kpis["annual_holding_cost_inr"] > 0

    run_id = save_simulation_run(
        scenario_name="Peak Festive (Diwali)",
        params={"service_level": 0.95},
        kpis=kpis,
        opt_summary=opt_summary,
        transfers_df=transfers,
        live_weather_ok=False,
        live_traffic_ok=False,
        db_path=db,
    )
    assert run_id == 1
    runs = fetch_simulation_runs(db_path=db)
    assert len(runs) == 1


def test_data_ingestion_validation_and_partial_merge(tmp_path: Path):
    db = tmp_path / "ingest_twin.db"
    init_and_seed_db(db_path=db)
    inv = load_latest_inventory(db_path=db)
    skus = get_skus_df()
    hist = load_historical_demand(db_path=db)

    # Templates generate cleanly
    tpls = build_data_templates(inv, skus, hist)
    assert len(tpls) == 3 and all(len(v) > 100 for v in tpls.values())

    # Valid partial inventory upload updates 1 row & tags USER_UPLOADED
    partial = pd.DataFrame(
        [{"node_id": "DLR_DELHI", "sku_id": "SKU-BP-01", "on_hand_qty": 999, "in_transit_qty": 50}]
    )
    d_new, h_new, errs, warns = validate_and_merge_inventory(partial, inv)
    assert errs == []
    assert d_new is not None and h_new is not None
    row = d_new[(d_new["node_id"] == "DLR_DELHI") & (d_new["sku_id"] == "SKU-BP-01")].iloc[0]
    assert int(row["on_hand_qty"]) == 999
    assert row["data_source"] == "USER_UPLOADED"
    assert detect_data_provenance(pd.concat([d_new, h_new]), hist) == "MIXED"

    # Negative stock rejected
    bad_inv = pd.DataFrame(
        [{"node_id": "DLR_DELHI", "sku_id": "SKU-BP-01", "on_hand_qty": -5, "in_transit_qty": 0}]
    )
    _, _, bad_errs, _ = validate_and_merge_inventory(bad_inv, inv)
    assert len(bad_errs) > 0

    # SKU cost override
    sku_patch = pd.DataFrame(
        [{"sku_id": "SKU-BP-01", "unit_cost_inr": 2100, "lead_time_days": 2.5, "ordering_cost_inr": 1700, "holding_rate_annual": 0.25}]
    )
    s_new, s_errs, _ = validate_and_merge_skus(sku_patch, skus)
    assert s_errs == []
    assert float(s_new[s_new["sku_id"] == "SKU-BP-01"]["unit_cost_inr"].iloc[0]) == 2100.0

    # Demand upload validation (requires >= 120 rows)
    clean_dem, dem_errs, _ = validate_historical_demand(hist.head(200))
    assert dem_errs == [] and len(clean_dem) == 200
    assert (clean_dem["data_source"] == "USER_UPLOADED").all()
