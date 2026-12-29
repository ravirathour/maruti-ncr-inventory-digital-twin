"""AI-Driven Regional Spare Parts & Inventory Distribution Digital Twin for Maruti Suzuki India.

Interactive executive control tower covering Delhi NCR (Manesar & Gurugram Hubs -> 5 Dealerships).
Supports LIVE Open-Meteo weather, optional LIVE TomTom traffic, USER-UPLOADED CSV/XLSX data
overrides, inline spreadsheet editing, ML demand forecasting, EOQ/ROP/SS math, SciPy LP
optimization, and SQLite persistence.
"""

from __future__ import annotations

import importlib
import os
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

import src.external_apis as _external_apis_mod
from src.config import COLORS, SCENARIOS, STATUS_COLORS, get_nodes_df
from src.data_generator import generate_initial_inventory
from src.data_ingestion import (
    build_data_templates,
    read_uploaded_table,
    validate_and_merge_inventory,
    validate_and_merge_skus,
    validate_historical_demand,
)
from src.database import (
    detect_data_provenance,
    fetch_recent_traffic_logs,
    fetch_recent_transfers,
    fetch_recent_weather_logs,
    fetch_simulation_runs,
    fetch_table_counts,
    init_and_seed_db,
    load_historical_demand,
    load_latest_inventory,
    load_skus,
    log_forecast_metrics,
    log_inventory_snapshot,
    log_traffic,
    log_weather,
    replace_historical_demand,
    replace_skus,
    save_simulation_run,
)

# Ensure newly added functions are picked up if Streamlit hot-reloads app.py
if not hasattr(_external_apis_mod, "simulate_traffic_demo"):
    _external_apis_mod = importlib.reload(_external_apis_mod)
fetch_all_traffic = _external_apis_mod.fetch_all_traffic
fetch_all_weather = _external_apis_mod.fetch_all_weather
simulate_traffic_demo = _external_apis_mod.simulate_traffic_demo
from src.forecasting import predict_scenario_forecast, train_and_evaluate_models
from src.inventory_math import compute_inventory_policy, compute_network_kpis
from src.optimizer import optimize_transfers
from src.ui_components import (
    CUSTOM_CSS,
    build_abc_pareto_chart,
    build_actual_vs_pred_chart,
    build_cost_breakdown_chart,
    build_horizon_forecast_chart,
    build_kpi_gauge,
    build_ncr_distribution_map,
    build_optimizer_comparison_chart,
    build_risk_heatmap,
    build_sankey_flow,
    build_sensitivity_heatmap,
    build_status_donut,
    build_stock_vs_rop_chart,
    format_inr,
    kpi_card_html,
    render_hero,
)

# Load .env securely without overriding system environment variables
load_dotenv(override=False)

st.set_page_config(
    page_title="Maruti Suzuki NCR Inventory Digital Twin",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Cached resource & data loaders
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def _bootstrap_db() -> bool:
    init_and_seed_db()
    return True


@st.cache_resource(show_spinner="Training ML demand forecasting models (RF, GBR, Ridge)...")
def _get_ml_bundle(cache_version: int = 1):
    hist_df = load_historical_demand()
    bundle = train_and_evaluate_models(hist_df)
    log_forecast_metrics(bundle.metrics_df)
    return bundle


@st.cache_data(ttl=900, show_spinner=False)
def _cached_weather(refresh_token: int):
    return fetch_all_weather(get_nodes_df())


@st.cache_data(ttl=300, show_spinner=False)
def _cached_traffic(api_key: str, refresh_token: int):
    dlr_df = get_nodes_df().query("node_type == 'DEALERSHIP'").copy()
    return fetch_all_traffic(dlr_df, api_key)


_bootstrap_db()

# Session counters for live refresh & ML retraining
if "refresh_token" not in st.session_state:
    st.session_state.refresh_token = 0
if "last_refresh_str" not in st.session_state:
    st.session_state.last_refresh_str = datetime.now().strftime("%d %b %Y, %H:%M:%S")
if "ml_version" not in st.session_state:
    st.session_state.ml_version = 1
if "scenario_choice" not in st.session_state:
    st.session_state.scenario_choice = "Normal Operations"

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎛️ Control Tower Settings")

    scenario_names = list(SCENARIOS.keys())
    scenario_name = st.selectbox(
        "Planning Scenario",
        scenario_names,
        index=scenario_names.index(st.session_state.scenario_choice)
        if st.session_state.scenario_choice in scenario_names
        else 0,
        key="sidebar_scenario_select",
    )
    st.session_state.scenario_choice = scenario_name
    sc = SCENARIOS[scenario_name]
    st.caption(sc["description"])

    if scenario_name == "Custom Scenario":
        festive_flag = int(st.checkbox("Festive Season Flag", value=bool(sc["festive_flag"])))
        demand_uplift_pct = st.slider("Demand Uplift (%)", -20, 60, int(sc["demand_uplift_pct"]), step=2)
        extra_delay_days = st.slider("Extra Transit Delay (days)", 0.0, 3.0, float(sc["extra_delay_days"]), step=0.1)
        service_level = st.slider("Target Service Level", 0.85, 0.99, float(sc["service_level"]), step=0.01)
        manesar_cap = st.slider("Manesar Hub Availability (%)", 0, 100, 100, step=5) / 100.0
        gurugram_cap = st.slider("Gurugram Hub Availability (%)", 0, 100, 100, step=5) / 100.0
        hub_avail_factors = {"HUB_MANESAR": manesar_cap, "HUB_GURUGRAM": gurugram_cap}
        rain_override = st.slider("Rain Override (mm/day, 0 = use live)", 0.0, 50.0, 0.0, step=2.0)
        rain_override_mm = None if rain_override == 0.0 else rain_override
    else:
        festive_flag = int(sc["festive_flag"])
        demand_uplift_pct = float(sc["demand_uplift_pct"])
        extra_delay_days = float(sc["extra_delay_days"])
        service_level = float(sc["service_level"])
        hub_avail_factors = dict(sc["hub_availability"])
        rain_override_mm = sc["rain_override_mm"]

    st.divider()
    st.markdown("### 🔎 Network Filters")
    nodes_df = get_nodes_df()
    skus_df = load_skus()
    all_dealers = nodes_df[nodes_df["node_type"] == "DEALERSHIP"]["node_name"].tolist()
    all_parts = skus_df["part_name"].tolist()

    selected_dealers = st.multiselect("Dealerships", all_dealers, default=all_dealers)
    selected_parts = st.multiselect("Spare Parts (SKUs)", all_parts, default=all_parts)

    st.divider()
    st.markdown("### 🔑 Live Traffic API (Optional)")
    env_tomtom = os.getenv("TOMTOM_API_KEY", "")
    if not env_tomtom:
        try:
            env_tomtom = str(st.secrets.get("TOMTOM_API_KEY", ""))
        except Exception:
            env_tomtom = ""
    tomtom_key = st.text_input(
        "TomTom API Key",
        type="password",
        value=env_tomtom,
        help="Set TOMTOM_API_KEY in .env, Streamlit Cloud Secrets, or paste locally. Never committed to Git.",
    )
    use_sim_traffic = st.checkbox(
        "Simulate traffic (Demo only — not live)",
        value=False,
        help="Explicitly simulates NCR traffic congestion when no TomTom key is active. Always labelled SIMULATED.",
    )
    sim_traffic_profile = "Moderate Rush Hour"
    if use_sim_traffic:
        sim_traffic_profile = st.selectbox(
            "Demo Traffic Profile",
            ["Light / Free-Flow", "Moderate Rush Hour", "Heavy NCR Congestion"],
            index=1,
        )

    st.divider()
    st.markdown("### 🔄 Data Refresh & Persistence")
    col_r1, col_r2 = st.columns(2)
    refresh_clicked = col_r1.button("Refresh Live", width="stretch", type="primary")
    reseed_inv_clicked = col_r2.button("New Sim Stock", width="stretch")
    save_run_clicked = st.button("💾 Save Scenario Run to SQLite", width="stretch")

    if refresh_clicked:
        st.cache_data.clear()
        st.session_state.refresh_token += 1
        st.session_state.last_refresh_str = datetime.now().strftime("%d %b %Y, %H:%M:%S")
        w_tmp, _, _ = _cached_weather(st.session_state.refresh_token)
        t_tmp, _, _ = _cached_traffic(tomtom_key, st.session_state.refresh_token)
        log_weather(w_tmp)
        log_traffic(t_tmp)
        st.toast("Live external signals refreshed and logged to SQLite.", icon="✅")

    if reseed_inv_clicked:
        new_seed = int(datetime.now().timestamp()) % 100000
        d_new, h_new = generate_initial_inventory(seed=new_seed)
        log_inventory_snapshot(d_new, h_new)
        st.toast("Generated & persisted a fresh simulated inventory snapshot.", icon="📦")

    st.caption("Tip: Open the **📤 Upload & Edit Data** tab to upload CSV/Excel files or edit stock & costs inline.")

# Guard empty multiselects
if not selected_dealers:
    selected_dealers = all_dealers
if not selected_parts:
    selected_parts = all_parts

# ---------------------------------------------------------------------------
# Load Data, Live Signals, ML Forecasts, Inventory Policy & LP Optimization
# ---------------------------------------------------------------------------
latest_inv = load_latest_inventory()
hist_raw_df = load_historical_demand()
data_provenance = detect_data_provenance(latest_inv, hist_raw_df)

dealer_inv_all = latest_inv[latest_inv["node_type"] == "DEALERSHIP"].copy()
hub_inv_all = latest_inv[latest_inv["node_type"] == "HUB"].copy()

weather_df, weather_status, weather_live = _cached_weather(st.session_state.refresh_token)
traffic_df, traffic_status, traffic_live = _cached_traffic(tomtom_key, st.session_state.refresh_token)
traffic_configured = bool(
    tomtom_key and tomtom_key.strip() not in {"your_tomtom_api_key", "your_tomtom_api_key_here"}
)
traffic_simulated = False
if (not traffic_live) and use_sim_traffic:
    dlr_only_df = nodes_df[nodes_df["node_type"] == "DEALERSHIP"].copy()
    traffic_df, traffic_status = simulate_traffic_demo(dlr_only_df, profile=sim_traffic_profile)
    traffic_simulated = True

weather_by_node = weather_df.set_index("node_id").to_dict(orient="index") if not weather_df.empty else {}

ml_bundle = _get_ml_bundle(st.session_state.ml_version)
pair_forecast_df, daily_horizon_df = predict_scenario_forecast(
    bundle=ml_bundle,
    weather_by_node=weather_by_node,
    festive_flag=festive_flag,
    demand_uplift_pct=demand_uplift_pct,
    rain_override_mm=rain_override_mm,
    horizon_days=14,
)

policy_all = compute_inventory_policy(
    dealer_inv_df=dealer_inv_all,
    skus_df=skus_df,
    pair_forecast_df=pair_forecast_df,
    traffic_df=traffic_df,
    service_level=service_level,
    extra_delay_days=extra_delay_days,
)

transfers_all, hub_summary_df, opt_summary = optimize_transfers(
    policy_df=policy_all,
    hub_inv_df=hub_inv_all,
    skus_df=skus_df,
    hub_availability_factors=hub_avail_factors,
    traffic_df=traffic_df,
)

kpis = compute_network_kpis(policy_all, hub_inv_all, skus_df, opt_summary)

if save_run_clicked:
    run_params = {
        "festive_flag": festive_flag,
        "demand_uplift_pct": demand_uplift_pct,
        "extra_delay_days": extra_delay_days,
        "service_level": service_level,
        "rain_override_mm": rain_override_mm,
        "hub_availability": hub_avail_factors,
        "data_provenance": data_provenance,
    }
    log_weather(weather_df)
    log_traffic(traffic_df)
    rid = save_simulation_run(
        scenario_name=scenario_name,
        params=run_params,
        kpis=kpis,
        opt_summary=opt_summary,
        transfers_df=transfers_all,
        live_weather_ok=weather_live,
        live_traffic_ok=traffic_live,
    )
    st.sidebar.success(f"Saved Run #{rid} to SQLite!")

# Filtered views
policy_view = policy_all[
    policy_all["node_name"].isin(selected_dealers) & policy_all["part_name"].isin(selected_parts)
].copy()
transfers_view = (
    transfers_all[
        transfers_all["dealership_name"].isin(selected_dealers) & transfers_all["part_name"].isin(selected_parts)
    ].copy()
    if not transfers_all.empty
    else transfers_all
)
dlr_ids_view = nodes_df[nodes_df["node_name"].isin(selected_dealers)]["node_id"].tolist()
sku_ids_view = skus_df[skus_df["part_name"].isin(selected_parts)]["sku_id"].tolist()
horizon_view = daily_horizon_df[
    daily_horizon_df["dealership_id"].isin(dlr_ids_view) & daily_horizon_df["sku_id"].isin(sku_ids_view)
].copy()

# ---------------------------------------------------------------------------
# Hero Banner & Executive KPI Ribbon
# ---------------------------------------------------------------------------
st.markdown(
    render_hero(
        scenario_name=scenario_name,
        weather_live=weather_live,
        traffic_live=traffic_live,
        traffic_configured=traffic_configured,
        last_updated=st.session_state.last_refresh_str,
        data_provenance=data_provenance,
        traffic_simulated=traffic_simulated,
    ),
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.markdown(
    kpi_card_html(
        "Stockout Risk Rate",
        f"{kpis['stockout_rate_pct']:.1f}%",
        f"{kpis['critical_count']} critical | {kpis['reorder_count']} reorder",
        COLORS["crimson"] if kpis["critical_count"] > 0 else COLORS["emerald"],
    ),
    unsafe_allow_html=True,
)
k2.markdown(
    kpi_card_html(
        "Network Service Level",
        f"{kpis['expected_service_level_pct']:.1f}%",
        f"Target: {service_level * 100:.0f}% CSL",
        COLORS["emerald"] if kpis["expected_service_level_pct"] >= service_level * 100 - 3 else COLORS["amber"],
    ),
    unsafe_allow_html=True,
)
k3.markdown(
    kpi_card_html(
        "Total Inventory Value",
        format_inr(kpis["inventory_value_inr"]),
        f"Dealers {format_inr(kpis['dealer_inventory_value_inr'])} | Hubs {format_inr(kpis['hub_inventory_value_inr'])}",
        COLORS["navy"],
    ),
    unsafe_allow_html=True,
)
k4.markdown(
    kpi_card_html(
        "Holding Cost (Annual)",
        format_inr(kpis["annual_holding_cost_inr"]),
        f"Daily: {format_inr(kpis['daily_holding_cost_inr'])} / day",
        COLORS["blue"],
    ),
    unsafe_allow_html=True,
)
k5.markdown(
    kpi_card_html(
        "Replenishment Need",
        f"{kpis['replenishment_units']:,} u",
        f"Value: {format_inr(kpis['replenishment_value_inr'])}",
        COLORS["orange"],
    ),
    unsafe_allow_html=True,
)
k6.markdown(
    kpi_card_html(
        "LP Fill Rate / Savings",
        f"{opt_summary['fill_rate_pct']:.1f}%",
        f"Cost: {format_inr(opt_summary['optimized_transport_cost_inr'])} | Δ {format_inr(opt_summary['cost_savings_inr'])}",
        COLORS["teal"],
    ),
    unsafe_allow_html=True,
)

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Multi-Tab Interactive Workspace (7 Tabs)
# ---------------------------------------------------------------------------
(
    tab_overview,
    tab_upload,
    tab_inventory,
    tab_ml,
    tab_opt,
    tab_live,
    tab_history,
) = st.tabs(
    [
        "🗺️ Executive Overview",
        "📤 Upload & Edit Live Data",
        "📦 Inventory & Risk Tower",
        "🤖 ML Demand Forecasting",
        "🚚 Transfer Optimizer (LP)",
        "🌦️ Live Weather & Traffic",
        "🗄️ History & SQLite Logs",
    ]
)

# ================= TAB 1: EXECUTIVE OVERVIEW & MAP =================
with tab_overview:
    col_map, col_side = st.columns([1.65, 1.0])
    with col_map:
        st.subheader("Delhi NCR Spare-Parts Distribution Network")
        ncr_map = build_ncr_distribution_map(
            nodes_df=nodes_df,
            policy_df=policy_all,
            transfers_df=transfers_all,
            weather_df=weather_df,
            traffic_df=traffic_df,
            hub_summary_df=hub_summary_df,
        )
        st.plotly_chart(ncr_map, width="stretch")
        st.caption(
            "★ Navy Hubs: Manesar Regional & Gurugram Satellite | ● Dealerships sized by replenishment need & colored by stockout risk "
            "| Arc width proportional to LP-recommended transfer volume (hover any node or arc)."
        )

    with col_side:
        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(
                build_kpi_gauge(
                    kpis["expected_service_level_pct"],
                    service_level * 100.0,
                    "Cycle Service Level",
                    COLORS["emerald"] if kpis["expected_service_level_pct"] >= service_level * 100 - 3 else COLORS["amber"],
                ),
                width="stretch",
            )
        with g2:
            st.plotly_chart(
                build_kpi_gauge(
                    opt_summary["fill_rate_pct"],
                    98.0,
                    "LP Transfer Fill Rate",
                    COLORS["teal"] if opt_summary["fill_rate_pct"] >= 95 else COLORS["orange"],
                ),
                width="stretch",
            )
        st.plotly_chart(build_status_donut(policy_view), width="stretch")

    st.plotly_chart(build_risk_heatmap(policy_view), width="stretch")

    st.divider()
    st.subheader("🔍 Interactive Dealership Drill-Down")
    drill_dealer = st.selectbox("Select Dealership to Inspect", all_dealers, key="drill_dealer_select")
    d_meta = nodes_df[nodes_df["node_name"] == drill_dealer].iloc[0]
    d_policy = policy_all[policy_all["node_name"] == drill_dealer].copy()
    d_transfers = (
        transfers_all[transfers_all["dealership_name"] == drill_dealer].copy()
        if not transfers_all.empty
        else pd.DataFrame()
    )
    w_d = weather_by_node.get(d_meta["node_id"], {})
    w_line = (
        f"{w_d.get('temperature_2m')}°C · {w_d.get('precipitation')} mm · {w_d.get('weather_label')}"
        if w_d.get("temperature_2m") is not None
        else "Weather unavailable"
    )
    d_crit = int((d_policy["risk_status"] == "CRITICAL").sum())
    d_req = int(d_policy["replenishment_qty"].sum())
    d_val = float(d_policy["inventory_value_inr"].sum())
    st.markdown(
        f"""
        <div class="spotlight-card">
            <div class="spotlight-title">{drill_dealer} &nbsp;<span style="font-size:0.84rem;color:#64748B;">({d_meta['zone']} · {d_meta['role']})</span></div>
            <div class="spotlight-meta">
                <strong>On-Hand Value:</strong> {format_inr(d_val)} &nbsp;|&nbsp;
                <strong>Critical SKUs:</strong> {d_crit} &nbsp;|&nbsp;
                <strong>Recommended Inbound:</strong> {d_req:,} units &nbsp;|&nbsp;
                <strong>Live Weather:</strong> {w_line}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    dc1, dc2 = st.columns([1.25, 1.0])
    with dc1:
        st.dataframe(
            d_policy[
                ["part_name", "on_hand_qty", "reorder_point", "days_of_supply", "risk_score", "risk_status", "replenishment_qty"]
            ].rename(
                columns={
                    "part_name": "Part",
                    "on_hand_qty": "On-Hand",
                    "reorder_point": "ROP",
                    "days_of_supply": "DoS (d)",
                    "risk_score": "Risk",
                    "risk_status": "Status",
                    "replenishment_qty": "Need",
                }
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d"),
            },
        )
    with dc2:
        if d_transfers.empty:
            st.success(f"No inbound transfers needed for {drill_dealer} under current settings.")
        else:
            st.dataframe(
                d_transfers[["hub_name", "part_name", "qty", "est_transit_hours", "total_transport_cost_inr", "priority"]].rename(
                    columns={
                        "hub_name": "From Hub",
                        "part_name": "Part",
                        "qty": "Units",
                        "est_transit_hours": "ETA (h)",
                        "total_transport_cost_inr": "Cost",
                        "priority": "Priority",
                    }
                ),
                width="stretch",
                hide_index=True,
                column_config={"Cost": st.column_config.NumberColumn("Cost", format="₹%.0f")},
            )

# ================= TAB 2: UPLOAD & EDIT LIVE DATA =================
with tab_upload:
    st.subheader("📤 Upload Live Data or Edit Facts & Figures Inline")
    st.info(
        "Upload your own **CSV or Excel (`.xlsx`)** files — or directly double-click any cell in the interactive tables below — "
        "to update stock levels, pricing, lead times, or historical demand. Every KPI, chart, map arc, risk alert, and LP transfer "
        "plan updates **immediately** and saves into SQLite tagged as **`USER_UPLOADED`**."
    )

    templates = build_data_templates(latest_inv, skus_df, hist_raw_df)
    with st.expander("📥 Step 1 — Download Ready-to-Edit CSV Templates", expanded=True):
        td1, td2, td3 = st.columns(3)
        td1.download_button(
            "⬇️ Inventory Template (Hubs + Dealers)",
            data=templates["inventory_template.csv"],
            file_name="inventory_template.csv",
            mime="text/csv",
            width="stretch",
        )
        td2.download_button(
            "⬇️ SKU Costs & Lead Times Template",
            data=templates["sku_parameters_template.csv"],
            file_name="sku_parameters_template.csv",
            mime="text/csv",
            width="stretch",
        )
        td3.download_button(
            "⬇️ Historical Demand Template",
            data=templates["historical_demand_template.csv"],
            file_name="historical_demand_template.csv",
            mime="text/csv",
            width="stretch",
        )

    up_sub1, up_sub2, up_sub3 = st.tabs(
        ["📦 Inventory Upload & Editor", "💰 SKU Costs & Lead Times", "📈 Historical Demand (Retrain ML)"]
    )

    # --- Subtab A: Inventory Upload + Live Inline Editor ---
    with up_sub1:
        inv_file = st.file_uploader(
            "Upload Dealership/Hub Inventory CSV or Excel (partial updates supported)",
            type=["csv", "xlsx", "xls"],
            key="inv_uploader",
        )
        if inv_file is not None:
            try:
                raw_inv = read_uploaded_table(inv_file)
                st.caption(f"Preview of `{inv_file.name}` ({len(raw_inv)} rows):")
                st.dataframe(raw_inv.head(10), width="stretch", hide_index=True)
                d_new, h_new, errs, warns = validate_and_merge_inventory(raw_inv, latest_inv)
                for e in errs:
                    st.error(e)
                for w in warns:
                    st.warning(w)
                if not errs and d_new is not None and h_new is not None:
                    if st.button("✅ Apply Uploaded Inventory Live", type="primary", key="apply_inv_upload"):
                        log_inventory_snapshot(d_new, h_new)
                        st.success("Uploaded inventory applied & saved to SQLite! Refreshing control tower...")
                        st.rerun()
            except Exception as exc:
                st.error(f"Could not read uploaded file: {exc}")

        st.markdown("#### ✏️ Inline Live Stock Editor (Double-click any cell to edit)")
        editor_df = latest_inv[
            ["node_id", "node_name", "node_type", "sku_id", "on_hand_qty", "in_transit_qty", "data_source"]
        ].copy()
        edited_inv = st.data_editor(
            editor_df,
            width="stretch",
            hide_index=True,
            num_rows="fixed",
            disabled=["node_id", "node_name", "node_type", "sku_id", "data_source"],
            column_config={
                "node_id": "Node ID",
                "node_name": "Location",
                "node_type": "Type",
                "sku_id": "SKU",
                "on_hand_qty": st.column_config.NumberColumn("On-Hand Qty", min_value=0, step=1),
                "in_transit_qty": st.column_config.NumberColumn("In-Transit Qty", min_value=0, step=1),
                "data_source": "Source",
            },
            key="inv_inline_editor",
        )
        if st.button("💾 Save Inline Inventory Edits Live", type="primary", key="save_inline_inv"):
            changed_mask = (
                (edited_inv["on_hand_qty"].astype(int) != editor_df["on_hand_qty"].astype(int))
                | (edited_inv["in_transit_qty"].astype(int) != editor_df["in_transit_qty"].astype(int))
            )
            if not changed_mask.any():
                st.info("No cell changes detected yet. Double-click an On-Hand or In-Transit value first.")
            else:
                updated_copy = edited_inv.copy()
                updated_copy.loc[changed_mask, "data_source"] = "USER_UPLOADED"
                d_ed = updated_copy[updated_copy["node_type"] == "DEALERSHIP"].copy()
                h_ed = updated_copy[updated_copy["node_type"] == "HUB"].copy()
                log_inventory_snapshot(d_ed, h_ed)
                st.success(f"Updated {int(changed_mask.sum())} row(s) live in SQLite!")
                st.rerun()

    # --- Subtab B: SKU Pricing & Lead Times ---
    with up_sub2:
        sku_file = st.file_uploader(
            "Upload SKU Parameters CSV or Excel",
            type=["csv", "xlsx", "xls"],
            key="sku_uploader",
        )
        if sku_file is not None:
            try:
                raw_sku = read_uploaded_table(sku_file)
                st.dataframe(raw_sku.head(10), width="stretch", hide_index=True)
                merged_skus, errs, warns = validate_and_merge_skus(raw_sku, skus_df)
                for e in errs:
                    st.error(e)
                for w in warns:
                    st.warning(w)
                if not errs and merged_skus is not None:
                    if st.button("✅ Apply Uploaded SKU Parameters", type="primary", key="apply_sku_upload"):
                        replace_skus(merged_skus)
                        st.success("SKU parameters updated! EOQ, inventory value, and freight costs recalculated.")
                        st.rerun()
            except Exception as exc:
                st.error(f"Could not read SKU file: {exc}")

        st.markdown("#### ✏️ Inline SKU Cost & Lead-Time Editor")
        sku_edit_cols = [
            "sku_id",
            "part_name",
            "abc_class",
            "unit_cost_inr",
            "lead_time_days",
            "ordering_cost_inr",
            "holding_rate_annual",
            "weight_kg",
        ]
        edited_skus = st.data_editor(
            skus_df[sku_edit_cols],
            width="stretch",
            hide_index=True,
            num_rows="fixed",
            disabled=["sku_id", "part_name"],
            column_config={
                "unit_cost_inr": st.column_config.NumberColumn("Unit Cost (₹)", min_value=1.0, step=50.0),
                "lead_time_days": st.column_config.NumberColumn("Lead Time (days)", min_value=0.25, max_value=30.0, step=0.25),
                "ordering_cost_inr": st.column_config.NumberColumn("Order Cost (₹)", min_value=10.0, step=50.0),
                "holding_rate_annual": st.column_config.NumberColumn("Holding Rate", min_value=0.01, max_value=1.0, step=0.01, format="%.2f"),
                "weight_kg": st.column_config.NumberColumn("Weight (kg)", min_value=0.05, step=0.1),
            },
            key="sku_inline_editor",
        )
        if st.button("💾 Save SKU Parameter Edits Live", type="primary", key="save_inline_skus"):
            full_skus = skus_df.set_index("sku_id").copy()
            for _, row in edited_skus.iterrows():
                for c in ["abc_class", "unit_cost_inr", "lead_time_days", "ordering_cost_inr", "holding_rate_annual", "weight_kg"]:
                    full_skus.loc[row["sku_id"], c] = row[c]
            replace_skus(full_skus.reset_index())
            st.success("SKU parameters saved to SQLite! All financial & EOQ metrics updated.")
            st.rerun()

    # --- Subtab C: Historical Demand Upload (Retrain ML) ---
    with up_sub3:
        st.caption(
            "Required columns: `date`, `dealership_id`, `sku_id`, `demand_qty` (minimum 120 rows). "
            "Optional columns: `is_festive`, `rain_mm`, `temp_c`."
        )
        dem_file = st.file_uploader(
            "Upload Historical Daily Demand CSV or Excel",
            type=["csv", "xlsx", "xls"],
            key="dem_uploader",
        )
        if dem_file is not None:
            try:
                raw_dem = read_uploaded_table(dem_file)
                st.caption(f"Preview of `{dem_file.name}` ({len(raw_dem)} rows):")
                st.dataframe(raw_dem.head(10), width="stretch", hide_index=True)
                clean_dem, errs, warns = validate_historical_demand(raw_dem)
                for e in errs:
                    st.error(e)
                for w in warns:
                    st.warning(w)
                if not errs and clean_dem is not None:
                    if st.button("🚀 Replace Demand & Retrain ML Models", type="primary", key="apply_dem_upload"):
                        replace_historical_demand(clean_dem)
                        st.session_state.ml_version += 1
                        st.success(f"Loaded {len(clean_dem):,} demand rows and queued ML retraining!")
                        st.rerun()
            except Exception as exc:
                st.error(f"Could not read demand file: {exc}")

    st.divider()
    rc1, rc2 = st.columns([2.2, 1.0])
    rc1.caption(f"Current Active Data Provenance: **{data_provenance}** | Revert anytime back to the original simulated dataset.")
    if rc2.button("↩️ Reset All to Simulated Demo Data", width="stretch"):
        init_and_seed_db(force_reseed=True)
        st.session_state.ml_version += 1
        st.toast("Reset SQLite database back to default simulated demo data.", icon="↩️")
        st.rerun()

# ================= TAB 3: INVENTORY & RISK CONTROL TOWER =================
with tab_inventory:
    st.subheader("Inventory Policy Engine — Safety Stock, ROP, EOQ & Stockout Risk")
    c_f1, c_f2, c_f3 = st.columns([1.6, 0.9, 1.1])
    with c_f1:
        status_filter = st.multiselect(
            "Filter Risk Status",
            ["CRITICAL", "REORDER NOW", "WATCH", "HEALTHY", "OVERSTOCK"],
            default=["CRITICAL", "REORDER NOW", "WATCH", "HEALTHY", "OVERSTOCK"],
        )
    with c_f2:
        abc_filter = st.multiselect("ABC Class", ["A", "B", "C"], default=["A", "B", "C"])
    with c_f3:
        search_q = st.text_input("Search SKU / Part / Dealership", placeholder="e.g., Brake, Delhi, SKU-CL-02")

    inv_tbl = policy_view[
        policy_view["risk_status"].isin(status_filter) & policy_view["abc_class"].isin(abc_filter)
    ].copy()
    if search_q.strip():
        q = search_q.strip().lower()
        inv_tbl = inv_tbl[
            inv_tbl["node_name"].str.lower().str.contains(q)
            | inv_tbl["part_name"].str.lower().str.contains(q)
            | inv_tbl["sku_id"].str.lower().str.contains(q)
        ]

    display_cols = [
        "node_name",
        "sku_id",
        "part_name",
        "abc_class",
        "on_hand_qty",
        "in_transit_qty",
        "forecast_daily_demand",
        "effective_lead_time_days",
        "safety_stock",
        "reorder_point",
        "eoq",
        "days_of_supply",
        "replenishment_qty",
        "annual_holding_cost_inr",
        "annual_ordering_cost_inr",
        "risk_score",
        "risk_status",
        "projected_stockout_date",
    ]
    st.dataframe(
        inv_tbl[display_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "node_name": "Dealership",
            "sku_id": "SKU",
            "part_name": "Part Name",
            "abc_class": "ABC",
            "on_hand_qty": "On-Hand",
            "in_transit_qty": "In-Transit",
            "forecast_daily_demand": st.column_config.NumberColumn("Fcst/Day", format="%.1f"),
            "effective_lead_time_days": st.column_config.NumberColumn("Eff. LT (d)", format="%.2f"),
            "safety_stock": "Safety Stock",
            "reorder_point": "ROP",
            "eoq": "EOQ",
            "days_of_supply": st.column_config.NumberColumn("DoS (d)", format="%.1f"),
            "replenishment_qty": "Order Qty",
            "annual_holding_cost_inr": st.column_config.NumberColumn("Hold Cost/yr", format="₹%.0f"),
            "annual_ordering_cost_inr": st.column_config.NumberColumn("Order Cost/yr", format="₹%.0f"),
            "risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100, format="%d"),
            "risk_status": "Status",
            "projected_stockout_date": "Proj. Stockout",
        },
    )

    st.download_button(
        "⬇️ Export Inventory Policy CSV",
        data=inv_tbl[display_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"maruti_ncr_inventory_policy_{scenario_name.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )

    c_ch1, c_ch2 = st.columns(2)
    with c_ch1:
        st.plotly_chart(build_stock_vs_rop_chart(policy_view), width="stretch")
    with c_ch2:
        st.plotly_chart(build_abc_pareto_chart(policy_view), width="stretch")
    st.plotly_chart(build_cost_breakdown_chart(kpis, opt_summary), width="stretch")

# ================= TAB 4: ML DEMAND FORECASTING =================
with tab_ml:
    st.subheader("Machine Learning Demand Forecasting Pipeline")
    st.info(
        f"**Zero-Leakage Chronological Validation:** Trained on **{ml_bundle.train_rows:,}** observations "
        f"and evaluated out-of-sample on the most recent **{ml_bundle.test_rows:,}** observations (80/20 date split). "
        f"Champion model selected by lowest RMSE: **{ml_bundle.best_model_name}**."
    )

    cm1, cm2 = st.columns([1.2, 1.0])
    with cm1:
        st.markdown("#### Model Benchmark Leaderboard")
        st.dataframe(
            ml_bundle.metrics_df.assign(
                Selected=ml_bundle.metrics_df["is_best"].map({1: "★ Champion", 0: "—"})
            )[["model_name", "mae", "rmse", "mape", "r2", "Selected"]],
            width="stretch",
            hide_index=True,
            column_config={
                "model_name": "Model",
                "mae": st.column_config.NumberColumn("MAE (units)", format="%.2f"),
                "rmse": st.column_config.NumberColumn("RMSE (units)", format="%.2f"),
                "mape": st.column_config.NumberColumn("MAPE (%)", format="%.2f%%"),
                "r2": st.column_config.NumberColumn("R²", format="%.4f"),
            },
        )
    with cm2:
        fi_fig = px.bar(
            ml_bundle.feature_importance_df.head(10).sort_values("Importance", ascending=True),
            x="Importance",
            y="Feature",
            orientation="h",
            title=f"Top Feature Drivers ({ml_bundle.best_model_name})",
            labels={"Importance": "Relative Share (%)"},
            color_discrete_sequence=[COLORS["navy"]],
        )
        fi_fig.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=270)
        st.plotly_chart(fi_fig, width="stretch")

    st.plotly_chart(
        build_actual_vs_pred_chart(ml_bundle.test_predictions_df, ml_bundle.best_model_name),
        width="stretch",
    )
    cs1, cs2 = st.columns([1.05, 1.0])
    with cs1:
        st.plotly_chart(build_horizon_forecast_chart(horizon_view), width="stretch")
    with cs2:
        st.plotly_chart(build_sensitivity_heatmap(policy_view), width="stretch")

# ================= TAB 5: TRANSFER OPTIMIZER (LP) =================
with tab_opt:
    st.subheader("Hub-to-Dealership Distribution Optimizer (SciPy Linear Program / HiGHS)")
    st.caption(
        "Objective: minimize total outbound freight + hub handling cost + criticality-weighted shortage penalties "
        "subject to Manesar & Gurugram hub capacity and dealership replenishment requirements."
    )

    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Requested Units", f"{opt_summary['total_requested_units']:,}")
    o2.metric("LP Allocated Units", f"{opt_summary['allocated_units']:,}", f"{opt_summary['fill_rate_pct']:.1f}% fill")
    o3.metric(
        "Unmet Shortage",
        f"{opt_summary['unmet_shortage_units']:,}",
        delta=f"{opt_summary['unmet_shortage_units'] - opt_summary['baseline_shortage_units']} vs base",
        delta_color="inverse",
    )
    o4.metric(
        "Avg Cost / Unit Shipped",
        f"₹{opt_summary['avg_unit_cost_opt_inr']:.2f}",
        delta=f"₹{opt_summary['avg_unit_cost_opt_inr'] - opt_summary['avg_unit_cost_base_inr']:.2f} vs base",
        delta_color="inverse",
    )

    co1, co2 = st.columns([1.15, 1.0])
    with co1:
        st.plotly_chart(build_sankey_flow(transfers_view), width="stretch")
    with co2:
        st.plotly_chart(build_optimizer_comparison_chart(opt_summary), width="stretch")

    st.markdown("#### Hub Capacity & Dispatch Utilization")
    st.dataframe(
        hub_summary_df,
        width="stretch",
        hide_index=True,
        column_config={
            "hub_name": "Distribution Hub",
            "capacity_factor_pct": st.column_config.NumberColumn("Capacity %", format="%.0f%%"),
            "raw_stock_units": "Total Stock",
            "effective_available_units": "Available (Scenario)",
            "dispatched_units": "Dispatched",
            "remaining_units": "Remaining",
            "utilization_pct": st.column_config.ProgressColumn("Dispatch Util %", min_value=0, max_value=100, format="%.1f%%"),
            "dispatch_cost_inr": st.column_config.NumberColumn("Dispatch Cost", format="₹%.0f"),
        },
    )

    st.markdown("#### Recommended Stock Transfer Orders")
    if transfers_view.empty:
        st.success("No replenishment transfers required for the active filter selection.")
    else:
        st.dataframe(
            transfers_view[
                [
                    "priority",
                    "hub_name",
                    "dealership_name",
                    "sku_id",
                    "part_name",
                    "qty",
                    "road_km",
                    "est_transit_hours",
                    "weight_kg_total",
                    "unit_transport_cost_inr",
                    "total_transport_cost_inr",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "priority": "Priority",
                "hub_name": "Source Hub",
                "dealership_name": "Destination",
                "sku_id": "SKU",
                "part_name": "Part",
                "qty": "Units",
                "road_km": st.column_config.NumberColumn("Road km", format="%.1f"),
                "est_transit_hours": st.column_config.NumberColumn("ETA (hrs)", format="%.2f"),
                "weight_kg_total": st.column_config.NumberColumn("Weight (kg)", format="%.1f"),
                "unit_transport_cost_inr": st.column_config.NumberColumn("Cost/Unit", format="₹%.2f"),
                "total_transport_cost_inr": st.column_config.NumberColumn("Total Cost", format="₹%.0f"),
            },
        )
        st.download_button(
            "⬇️ Export Transfer Plan CSV",
            data=transfers_view.to_csv(index=False).encode("utf-8"),
            file_name=f"maruti_ncr_transfer_plan_{scenario_name.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )

    if opt_summary.get("shortages_detail"):
        with st.expander(f"⚠️ View {len(opt_summary['shortages_detail'])} Unmet Shortage Exceptions (Hub Capacity Constrained)"):
            st.dataframe(pd.DataFrame(opt_summary["shortages_detail"]), width="stretch", hide_index=True)

# ================= TAB 6: LIVE WEATHER & TRAFFIC =================
with tab_live:
    st.subheader("Live External Operating Conditions — Delhi NCR")
    col_w_hdr, col_t_hdr = st.columns(2)
    with col_w_hdr:
        st.success(f"🌦️ {weather_status}") if weather_live else st.warning(f"🌦️ {weather_status}")
    with col_t_hdr:
        if traffic_live:
            st.success(f"🚦 {traffic_status}")
        elif traffic_simulated:
            st.warning(f"🚦 {traffic_status}")
        elif traffic_configured:
            st.warning(f"🚦 {traffic_status}")
        else:
            st.info(f"🚦 {traffic_status}")

    st.markdown("#### Live Weather Telemetry (Open-Meteo API)")
    st.dataframe(
        weather_df[
            [
                "node_name",
                "node_type",
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "wind_speed_10m",
                "weather_label",
                "data_source",
                "fetched_at",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "node_name": "Location",
            "node_type": "Type",
            "temperature_2m": "Temp (°C)",
            "relative_humidity_2m": "Humidity (%)",
            "precipitation": "Rain (mm)",
            "wind_speed_10m": "Wind (km/h)",
            "weather_label": "Condition",
            "data_source": "Source",
            "fetched_at": "Timestamp",
        },
    )
    if weather_live and weather_df["temperature_2m"].notna().any():
        cw1, cw2 = st.columns(2)
        with cw1:
            fig_t = px.bar(
                weather_df,
                x="node_name",
                y="temperature_2m",
                color="node_type",
                title="Live Temperature Across NCR Hubs & Dealerships (°C)",
                color_discrete_sequence=[COLORS["navy"], COLORS["orange"]],
            )
            fig_t.update_layout(xaxis_title="", margin=dict(l=10, r=10, t=42, b=10), height=300)
            st.plotly_chart(fig_t, width="stretch")
        with cw2:
            fig_w = px.bar(
                weather_df,
                x="node_name",
                y="wind_speed_10m",
                color="node_type",
                title="Live Wind Speed (km/h)",
                color_discrete_sequence=[COLORS["teal"], COLORS["blue"]],
            )
            fig_w.update_layout(xaxis_title="", margin=dict(l=10, r=10, t=42, b=10), height=300)
            st.plotly_chart(fig_w, width="stretch")

    st.markdown("#### Live Road Traffic Flow (TomTom Traffic Flow API)")
    st.dataframe(
        traffic_df[
            [
                "node_name",
                "current_speed_kmph",
                "free_flow_speed_kmph",
                "congestion_ratio",
                "delay_multiplier",
                "confidence",
                "status",
                "data_source",
                "fetched_at",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
    if not traffic_live:
        st.caption(
            "To activate real-time road congestion multipliers, create a free developer key at developer.tomtom.com, "
            "add `TOMTOM_API_KEY=...` to `.env` / Streamlit Secrets, or paste it into the sidebar password box. "
            "Without a live key, traffic delay defaults neutrally to `1.0x` and is never fabricated."
        )

# ================= TAB 7: HISTORY & SQLITE LOGS =================
with tab_history:
    st.subheader("SQLite Historical Persistence & Audit Logs")
    ch1, ch2 = st.columns([1.0, 2.0])
    with ch1:
        st.markdown("#### Database Table Inventory")
        st.dataframe(fetch_table_counts(), width="stretch", hide_index=True)
    with ch2:
        st.markdown("#### Saved Scenario Simulation Runs")
        runs_df = fetch_simulation_runs(limit=50)
        if runs_df.empty:
            st.info("No scenario runs saved yet. Click **💾 Save Scenario Run to SQLite** in the sidebar to log one.")
        else:
            st.dataframe(
                runs_df[
                    [
                        "run_id",
                        "run_ts",
                        "scenario_name",
                        "stockout_rate_pct",
                        "expected_service_level_pct",
                        "inventory_value_inr",
                        "optimized_transport_cost_inr",
                        "savings_inr",
                        "shortage_units",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

    if not runs_df.empty and len(runs_df) >= 2:
        trend_fig = px.line(
            runs_df.sort_values("run_id"),
            x="run_id",
            y=["stockout_rate_pct", "expected_service_level_pct"],
            markers=True,
            title="KPI Trajectory Across Saved Simulation Runs",
            labels={"run_id": "Run ID", "value": "Percentage (%)"},
        )
        trend_fig.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=300)
        st.plotly_chart(trend_fig, width="stretch")

    with st.expander("Recent Live Weather API Logs"):
        w_logs = fetch_recent_weather_logs(35)
        st.dataframe(w_logs, width="stretch", hide_index=True) if not w_logs.empty else st.caption("No weather logs yet.")
    with st.expander("Recent Live Traffic API Logs"):
        t_logs = fetch_recent_traffic_logs(35)
        st.dataframe(t_logs, width="stretch", hide_index=True) if not t_logs.empty else st.caption("No traffic logs yet.")
    with st.expander("Recent Persisted Transfer Recommendations"):
        tr_logs = fetch_recent_transfers(limit=100)
        st.dataframe(tr_logs, width="stretch", hide_index=True) if not tr_logs.empty else st.caption("No saved transfer plans yet.")

# ---------------------------------------------------------------------------
# Transparency Footer
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="disclaimer-bar">
        <strong>Academic &amp; Portfolio Transparency Notice:</strong>
        Active operational data provenance: <strong>{data_provenance}</strong> (stored locally in <code>data/digital_twin.db</code>).
        This application does <strong>not</strong> access Maruti Suzuki India's private ERP, DMS, WMS, or dealership sales systems.
        Weather readings are live external observations from <strong>Open-Meteo</strong>; road traffic is live from
        <strong>TomTom Traffic Flow</strong> only when a valid <code>TOMTOM_API_KEY</code> is configured.
    </div>
    """,
    unsafe_allow_html=True,
)
