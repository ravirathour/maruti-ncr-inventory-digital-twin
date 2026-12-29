"""Reusable Streamlit CSS theme, KPI cards, Plotly charts, and Delhi NCR distribution map."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import COLORS, STATUS_COLORS

CUSTOM_CSS = """
<style>
    .main .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1480px;
    }
    .hero-banner {
        background: linear-gradient(120deg, #071E4A 0%, #0B2E6B 55%, #1E40AF 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.7rem;
        border-radius: 14px;
        margin-bottom: 1.0rem;
        box-shadow: 0 8px 24px rgba(7, 30, 74, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-title {
        font-size: 1.68rem;
        font-weight: 750;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.25;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #CBD5E1;
        margin-top: 0.3rem;
        margin-bottom: 0.65rem;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.35rem;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.22rem 0.62rem;
        border-radius: 999px;
        letter-spacing: 0.02em;
    }
    .pill-live { background: rgba(16, 185, 129, 0.22); color: #A7F3D0; border: 1px solid rgba(16, 185, 129, 0.55); }
    .pill-warn { background: rgba(245, 158, 11, 0.22); color: #FDE68A; border: 1px solid rgba(245, 158, 11, 0.55); }
    .pill-sim  { background: rgba(56, 189, 248, 0.18); color: #BAE6FD; border: 1px solid rgba(56, 189, 248, 0.45); }
    .pill-off  { background: rgba(148, 163, 184, 0.22); color: #E2E8F0; border: 1px solid rgba(148, 163, 184, 0.45); }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3.5px solid #0B2E6B;
        border-radius: 12px;
        padding: 0.85rem 0.98rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        height: 100%;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(11, 46, 107, 0.10);
    }
    .spotlight-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F1F5F9 100%);
        border: 1px solid #CBD5E1;
        border-left: 5px solid #0B2E6B;
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.7rem;
    }
    .spotlight-title { font-size: 1.08rem; font-weight: 750; color: #0F172A; margin: 0; }
    .spotlight-meta  { font-size: 0.82rem; color: #475569; margin-top: 0.2rem; }
    .pill-user { background: rgba(168, 85, 247, 0.25); color: #F3E8FF; border: 1px solid rgba(192, 132, 252, 0.65); }
    @keyframes pulseDot {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.45; }
    }
    .live-dot { animation: pulseDot 1.8s infinite; display: inline-block; }
    .kpi-label {
        font-size: 0.73rem;
        font-weight: 650;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 780;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-note {
        font-size: 0.74rem;
        color: #475569;
        margin-top: 0.26rem;
    }
    .disclaimer-bar {
        background: #F1F5F9;
        border-left: 4px solid #0B2E6B;
        padding: 0.65rem 0.95rem;
        border-radius: 6px;
        font-size: 0.81rem;
        color: #334155;
        margin-top: 0.8rem;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 600;
        font-size: 0.88rem;
    }
</style>
"""


def format_inr(value: float) -> str:
    """Format INR currency compactly (Lakhs / Crores for executive readability)."""
    v = float(value or 0.0)
    if abs(v) >= 1e7:
        return f"₹{v / 1e7:.2f} Cr"
    if abs(v) >= 1e5:
        return f"₹{v / 1e5:.2f} L"
    return f"₹{v:,.0f}"


def render_hero(
    scenario_name: str,
    weather_live: bool,
    traffic_live: bool,
    traffic_configured: bool,
    last_updated: str,
    data_provenance: str = "SIMULATED",
    traffic_simulated: bool = False,
) -> str:
    w_pill = (
        '<span class="pill pill-live"><span class="live-dot">●</span> LIVE Weather: Open-Meteo</span>'
        if weather_live
        else '<span class="pill pill-warn">○ Weather: Unavailable</span>'
    )
    if traffic_live:
        t_pill = '<span class="pill pill-live"><span class="live-dot">●</span> LIVE Traffic: TomTom</span>'
    elif traffic_simulated:
        t_pill = '<span class="pill pill-warn">◆ Traffic: SIMULATED DEMO (not live)</span>'
    elif traffic_configured:
        t_pill = '<span class="pill pill-warn">○ Traffic: API Error</span>'
    else:
        t_pill = '<span class="pill pill-off">○ Traffic: Key Not Set</span>'

    if data_provenance == "USER_UPLOADED":
        d_pill = '<span class="pill pill-user">▲ USER UPLOADED DATA ACTIVE</span>'
    elif data_provenance == "MIXED":
        d_pill = '<span class="pill pill-user">◐ HYBRID: Uploaded + Simulated</span>'
    else:
        d_pill = '<span class="pill pill-sim">◆ SIMULATED: Inventory &amp; Demand</span>'

    html = f"""
    <div class="hero-banner">
        <div class="hero-title">🚗 Maruti Suzuki India — Regional Spare Parts &amp; Inventory Digital Twin</div>
        <div class="hero-sub">
            Delhi NCR Control Tower &nbsp;|&nbsp; Manesar &amp; Gurugram Hubs → 5 Regional Dealerships
            &nbsp;|&nbsp; Active Scenario: <strong>{scenario_name}</strong>
        </div>
        <div class="badge-row">
            {w_pill}
            {t_pill}
            {d_pill}
            <span class="pill pill-off">Updated: {last_updated} IST</span>
        </div>
    </div>
    """
    return html


def kpi_card_html(label: str, value: str, note: str, accent: str = COLORS["navy"]) -> str:
    return (
        f'<div class="kpi-card" style="border-top-color:{accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-note">{note}</div>'
        f"</div>"
    )


def build_ncr_distribution_map(
    nodes_df: pd.DataFrame,
    policy_df: pd.DataFrame,
    transfers_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    traffic_df: pd.DataFrame,
    hub_summary_df: pd.DataFrame,
) -> go.Figure:
    """Interactive Delhi NCR map showing hubs, dealerships, risk bubbles, and LP transfer routes."""
    use_scattermap = hasattr(go, "Scattermap")
    Trace = go.Scattermap if use_scattermap else go.Scattermapbox

    node_coords = nodes_df.set_index("node_id")[["lat", "lon", "node_name"]].to_dict(orient="index")
    w_map = weather_df.set_index("node_id").to_dict(orient="index") if not weather_df.empty else {}
    t_map = traffic_df.set_index("node_id").to_dict(orient="index") if not traffic_df.empty else {}

    fig = go.Figure()

    # 1. Aggregated Hub -> Dealership flow arcs
    if transfers_df is not None and not transfers_df.empty:
        arc_df = (
            transfers_df.groupby(["hub_id", "hub_name", "dealership_id", "dealership_name"], as_index=False)
            .agg(
                total_qty=("qty", "sum"),
                total_cost=("total_transport_cost_inr", "sum"),
                road_km=("road_km", "first"),
                avg_hours=("est_transit_hours", "mean"),
                skus=("sku_id", "nunique"),
            )
        )
        max_qty = max(float(arc_df["total_qty"].max()), 1.0)
        for _, row in arc_df.iterrows():
            h_coord = node_coords.get(row["hub_id"])
            d_coord = node_coords.get(row["dealership_id"])
            if not h_coord or not d_coord:
                continue
            line_color = "#0B2E6B" if row["hub_id"] == "HUB_MANESAR" else "#0D9488"
            width = 1.8 + 4.6 * (float(row["total_qty"]) / max_qty)
            hover = (
                f"<b>{row['hub_name']} → {row['dealership_name']}</b><br>"
                f"Allocated Units: {int(row['total_qty']):,}<br>"
                f"SKUs Shipped: {int(row['skus'])}<br>"
                f"Est. Road Distance: {row['road_km']:.1f} km<br>"
                f"Est. Transit Time: {row['avg_hours']:.1f} h<br>"
                f"Transport Cost: ₹{row['total_cost']:,.0f}"
            )
            fig.add_trace(
                Trace(
                    lat=[h_coord["lat"], d_coord["lat"]],
                    lon=[h_coord["lon"], d_coord["lon"]],
                    mode="lines",
                    line=dict(width=width, color=line_color),
                    opacity=0.68,
                    hoverinfo="text",
                    text=[hover, hover],
                    name=f"Flow from {row['hub_name'].split()[0]}",
                    showlegend=False,
                )
            )

    # 2. Dealership markers sized by replenishment need & colored by worst stockout risk
    dlr_nodes = nodes_df[nodes_df["node_type"] == "DEALERSHIP"].copy()
    dlr_stats = (
        policy_df.groupby("node_id", as_index=False)
        .agg(
            on_hand=("on_hand_qty", "sum"),
            replen_qty=("replenishment_qty", "sum"),
            replen_val=("replenishment_value_inr", "sum"),
            critical_cnt=("risk_status", lambda s: int((s == "CRITICAL").sum())),
            reorder_cnt=("risk_status", lambda s: int((s == "REORDER NOW").sum())),
            max_risk=("risk_score", "max"),
            avg_dos=("days_of_supply", "mean"),
        )
    )
    dlr_plot = dlr_nodes.merge(dlr_stats, on="node_id", how="left").fillna(0)

    d_colors, d_sizes, d_hovers = [], [], []
    max_replen = max(float(dlr_plot["replen_qty"].max()), 1.0)
    for _, r in dlr_plot.iterrows():
        if r["critical_cnt"] >= 2:
            col = STATUS_COLORS["CRITICAL"]
            lbl = "CRITICAL RISK"
        elif r["critical_cnt"] == 1 or r["reorder_cnt"] >= 2:
            col = STATUS_COLORS["REORDER NOW"]
            lbl = "HIGH REORDER"
        elif r["reorder_cnt"] == 1:
            col = STATUS_COLORS["WATCH"]
            lbl = "WATCH"
        else:
            col = STATUS_COLORS["HEALTHY"]
            lbl = "HEALTHY"
        d_colors.append(col)
        d_sizes.append(16 + 18 * (float(r["replen_qty"]) / max_replen))

        w = w_map.get(r["node_id"], {})
        t = t_map.get(r["node_id"], {})
        w_str = f"{w.get('temperature_2m')}°C, {w.get('precipitation')} mm ({w.get('weather_label')})" if w.get("temperature_2m") is not None else "N/A"
        t_label = "LIVE" if t.get("status") == "LIVE" else ("SIMULATED" if t.get("status") == "SIMULATED" else "STATUS")
        t_str = f"{t.get('current_speed_kmph')} / {t.get('free_flow_speed_kmph')} km/h" if t.get("current_speed_kmph") is not None else "Not connected"
        d_hovers.append(
            f"<b>{r['node_name']}</b> [{lbl}]<br>"
            f"Zone: {r['zone']}<br>"
            f"On-Hand Units: {int(r['on_hand']):,}<br>"
            f"Avg Days of Supply: {r['avg_dos']:.1f} d<br>"
            f"Critical SKUs: {int(r['critical_cnt'])} | Reorder SKUs: {int(r['reorder_cnt'])}<br>"
            f"Replenishment Need: {int(r['replen_qty']):,} units ({format_inr(r['replen_val'])})<br>"
            f"Weather (LIVE): {w_str}<br>"
            f"Traffic ({t_label}): {t_str}"
        )

    fig.add_trace(
        Trace(
            lat=dlr_plot["lat"],
            lon=dlr_plot["lon"],
            mode="markers+text",
            marker=dict(size=d_sizes, color=d_colors, opacity=0.92),
            text=dlr_plot["city"],
            textposition="top right",
            textfont=dict(size=12, color="#0F172A"),
            hoverinfo="text",
            hovertext=d_hovers,
            name="Dealerships (color = risk)",
        )
    )

    # 3. Hub markers
    hub_nodes = nodes_df[nodes_df["node_type"] == "HUB"].copy()
    hub_plot = hub_nodes.merge(hub_summary_df, left_on="node_id", right_on="hub_id", how="left").fillna(0)
    h_hovers = []
    for _, r in hub_plot.iterrows():
        w = w_map.get(r["node_id"], {})
        w_str = f"{w.get('temperature_2m')}°C, {w.get('precipitation')} mm" if w.get("temperature_2m") is not None else "N/A"
        h_hovers.append(
            f"<b>★ {r['node_name']}</b><br>"
            f"{r['role']}<br>"
            f"Capacity Factor: {r['capacity_factor_pct']:.0f}%<br>"
            f"Available Stock: {int(r['effective_available_units']):,} units<br>"
            f"Recommended Dispatch: {int(r['dispatched_units']):,} units ({r['utilization_pct']:.1f}%)<br>"
            f"Weather (LIVE): {w_str}"
        )

    fig.add_trace(
        Trace(
            lat=hub_plot["lat"],
            lon=hub_plot["lon"],
            mode="markers+text",
            marker=dict(size=24, color="#0B2E6B", opacity=0.96),
            text=[f"★ {c} Hub" for c in hub_plot["city"]],
            textposition="bottom left",
            textfont=dict(size=12, color="#0B2E6B"),
            hoverinfo="text",
            hovertext=h_hovers,
            name="Distribution Hubs",
        )
    )

    map_layout_key = "map" if use_scattermap else "mapbox"
    fig.update_layout(
        **{
            map_layout_key: dict(
                style="open-street-map",
                center=dict(lat=28.51, lon=77.19),
                zoom=9.2,
            )
        },
        margin=dict(l=0, r=0, t=10, b=0),
        height=445,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.88)",
        ),
    )
    return fig


def build_status_donut(policy_df: pd.DataFrame) -> go.Figure:
    counts = (
        policy_df["risk_status"]
        .value_counts()
        .reindex(["CRITICAL", "REORDER NOW", "WATCH", "HEALTHY", "OVERSTOCK"], fill_value=0)
        .reset_index()
    )
    counts.columns = ["Status", "Count"]
    counts = counts[counts["Count"] > 0]
    fig = px.pie(
        counts,
        names="Status",
        values="Count",
        hole=0.58,
        color="Status",
        color_discrete_map=STATUS_COLORS,
        title="SKU × Dealership Risk Mix",
    )
    fig.update_traces(textposition="outside", textinfo="label+value")
    fig.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=320, showlegend=False)
    return fig


def build_stock_vs_rop_chart(policy_df: pd.DataFrame, title: str = "On-Hand Stock vs Reorder Point & Safety Stock") -> go.Figure:
    agg = (
        policy_df.groupby("part_name", as_index=False)
        .agg(
            on_hand=("on_hand_qty", "sum"),
            in_transit=("in_transit_qty", "sum"),
            reorder_point=("reorder_point", "sum"),
            safety_stock=("safety_stock", "sum"),
        )
        .sort_values("reorder_point", ascending=False)
    )
    fig = go.Figure()
    fig.add_bar(name="On-Hand Stock", x=agg["part_name"], y=agg["on_hand"], marker_color=COLORS["navy"])
    fig.add_bar(name="In-Transit", x=agg["part_name"], y=agg["in_transit"], marker_color=COLORS["sky"])
    fig.add_bar(name="Reorder Point (ROP)", x=agg["part_name"], y=agg["reorder_point"], marker_color=COLORS["orange"])
    fig.add_bar(name="Safety Stock", x=agg["part_name"], y=agg["safety_stock"], marker_color=COLORS["crimson"])
    fig.update_layout(
        barmode="group",
        title=title,
        xaxis_title="",
        yaxis_title="Units",
        margin=dict(l=10, r=10, t=45, b=10),
        height=370,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_abc_pareto_chart(policy_df: pd.DataFrame) -> go.Figure:
    agg = (
        policy_df.groupby(["part_name", "abc_class"], as_index=False)["inventory_value_inr"]
        .sum()
        .sort_values("inventory_value_inr", ascending=False)
    )
    agg["cum_pct"] = agg["inventory_value_inr"].cumsum() / max(agg["inventory_value_inr"].sum(), 1.0) * 100.0
    fig = go.Figure()
    fig.add_bar(
        x=agg["part_name"],
        y=agg["inventory_value_inr"],
        name="Inventory Value (INR)",
        marker_color=[
            COLORS["crimson"] if c == "A" else (COLORS["amber"] if c == "B" else COLORS["teal"])
            for c in agg["abc_class"]
        ],
    )
    fig.add_scatter(
        x=agg["part_name"],
        y=agg["cum_pct"],
        name="Cumulative %",
        yaxis="y2",
        mode="lines+markers",
        line=dict(color=COLORS["navy"], width=2.5),
    )
    fig.update_layout(
        title="ABC Inventory Value Pareto",
        yaxis=dict(title="Inventory Value (INR)"),
        yaxis2=dict(title="Cumulative %", overlaying="y", side="right", range=[0, 108]),
        margin=dict(l=10, r=10, t=45, b=10),
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_sankey_flow(transfers_df: pd.DataFrame) -> go.Figure:
    if transfers_df.empty:
        return go.Figure()
    flow = transfers_df.groupby(["hub_name", "dealership_name"], as_index=False)["qty"].sum()
    hubs = flow["hub_name"].unique().tolist()
    dealers = flow["dealership_name"].unique().tolist()
    labels = hubs + dealers
    idx_map = {name: i for i, name in enumerate(labels)}

    node_colors = [COLORS["navy"] if l in hubs else COLORS["teal"] for l in labels]
    link_colors = [
        "rgba(11, 46, 107, 0.38)" if h == "Manesar Regional Hub" else "rgba(13, 148, 136, 0.42)"
        for h in flow["hub_name"]
    ]
    fig = go.Figure(
        data=[
            go.Sankey(
                node=dict(pad=18, thickness=22, label=labels, color=node_colors),
                link=dict(
                    source=[idx_map[h] for h in flow["hub_name"]],
                    target=[idx_map[d] for d in flow["dealership_name"]],
                    value=flow["qty"].tolist(),
                    color=link_colors,
                ),
            )
        ]
    )
    fig.update_layout(
        title="Optimized Distribution Flow (Units: Hub → Dealership)",
        margin=dict(l=10, r=10, t=44, b=10),
        height=360,
    )
    return fig


def build_actual_vs_pred_chart(test_eval_df: pd.DataFrame, model_name: str) -> go.Figure:
    daily = (
        test_eval_df.groupby("date", as_index=False)
        .agg(actual=("demand_qty", "sum"), predicted=("predicted_qty", "sum"))
        .sort_values("date")
    )
    fig = go.Figure()
    fig.add_scatter(
        x=daily["date"], y=daily["actual"], name="Simulated Actual Demand", mode="lines+markers",
        line=dict(color=COLORS["navy"], width=2), marker=dict(size=4)
    )
    fig.add_scatter(
        x=daily["date"], y=daily["predicted"], name=f"{model_name} Prediction", mode="lines",
        line=dict(color=COLORS["orange"], width=2.2, dash="dash")
    )
    fig.update_layout(
        title=f"Out-of-Sample Test Set: Network Daily Demand ({model_name})",
        xaxis_title="Date",
        yaxis_title="Total Units / Day",
        margin=dict(l=10, r=10, t=45, b=10),
        height=355,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_horizon_forecast_chart(daily_horizon_df: pd.DataFrame) -> go.Figure:
    agg = daily_horizon_df.groupby("date", as_index=False)["forecast_qty"].sum().sort_values("date")
    fig = px.area(
        agg,
        x="date",
        y="forecast_qty",
        title="14-Day Scenario Demand Forecast (Network Total)",
        labels={"date": "Forecast Date", "forecast_qty": "Predicted Units / Day"},
        color_discrete_sequence=[COLORS["teal"]],
    )
    fig.update_traces(mode="lines+markers")
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=320)
    return fig


def build_optimizer_comparison_chart(opt_summary: Dict) -> go.Figure:
    df = pd.DataFrame(
        {
            "Strategy": ["Nearest-Hub Heuristic (Baseline)", "LP Cost Optimizer (HiGHS)"],
            "Transport Cost (INR)": [
                opt_summary.get("baseline_transport_cost_inr", 0.0),
                opt_summary.get("optimized_transport_cost_inr", 0.0),
            ],
            "Fill Rate (%)": [
                opt_summary.get("baseline_fill_rate_pct", 0.0),
                opt_summary.get("fill_rate_pct", 0.0),
            ],
        }
    )
    fig = px.bar(
        df,
        x="Strategy",
        y="Transport Cost (INR)",
        color="Strategy",
        text_auto=",.0f",
        color_discrete_sequence=[COLORS["muted"], COLORS["emerald"]],
        title="Transport & Handling Cost: Baseline vs LP Optimizer",
    )
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=45, b=10), height=320)
    return fig


def build_risk_heatmap(policy_df: pd.DataFrame) -> go.Figure:
    """Interactive Dealership × Spare Part stockout risk matrix heatmap."""
    pivot_score = policy_df.pivot_table(
        index="node_name", columns="part_name", values="risk_score", aggfunc="mean", fill_value=0
    )
    pivot_dos = policy_df.pivot_table(
        index="node_name", columns="part_name", values="days_of_supply", aggfunc="mean", fill_value=0
    )
    pivot_oh = policy_df.pivot_table(
        index="node_name", columns="part_name", values="on_hand_qty", aggfunc="sum", fill_value=0
    )
    pivot_rop = policy_df.pivot_table(
        index="node_name", columns="part_name", values="reorder_point", aggfunc="sum", fill_value=0
    )

    hover_text = []
    for dlr in pivot_score.index:
        row_t = []
        for part in pivot_score.columns:
            sc = pivot_score.loc[dlr, part]
            dos = pivot_dos.loc[dlr, part]
            oh = int(pivot_oh.loc[dlr, part])
            rop = int(pivot_rop.loc[dlr, part])
            row_t.append(
                f"<b>{dlr}</b><br>{part}<br>"
                f"Risk Score: {sc:.0f} / 100<br>"
                f"Days of Supply: {dos:.1f} d<br>"
                f"On-Hand: {oh:,} | ROP: {rop:,}"
            )
        hover_text.append(row_t)

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot_score.values,
            x=list(pivot_score.columns),
            y=list(pivot_score.index),
            colorscale=[
                [0.0, "#10B981"],
                [0.35, "#FDE047"],
                [0.65, "#F97316"],
                [1.0, "#DC2626"],
            ],
            zmin=0,
            zmax=100,
            text=[[f"{v:.0f}" for v in row] for row in pivot_score.values],
            texttemplate="%{text}",
            textfont=dict(size=12, color="#0F172A"),
            hovertext=hover_text,
            hoverinfo="text",
            colorbar=dict(title="Risk Score"),
        )
    )
    fig.update_layout(
        title="Stockout Risk Heatmap (Dealership × SKU, 0 = Safe → 100 = Critical)",
        xaxis_title="",
        yaxis_title="",
        margin=dict(l=10, r=10, t=46, b=10),
        height=340,
    )
    return fig


def build_kpi_gauge(value: float, target: float, title: str, bar_color: str = COLORS["emerald"]) -> go.Figure:
    """Compact executive radial gauge for Service Level or Fill Rate."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=round(float(value), 1),
            number={"suffix": "%", "font": {"size": 26, "color": "#0F172A"}},
            delta={"reference": round(float(target), 1), "suffix": " pp"},
            title={"text": title, "font": {"size": 13, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 75], "color": "#FEE2E2"},
                    {"range": [75, 90], "color": "#FEF3C7"},
                    {"range": [90, 100], "color": "#D1FAE5"},
                ],
                "threshold": {
                    "line": {"color": COLORS["navy"], "width": 3},
                    "thickness": 0.78,
                    "value": target,
                },
            },
        )
    )
    fig.update_layout(margin=dict(l=18, r=18, t=42, b=12), height=225)
    return fig


def build_cost_breakdown_chart(kpis: Dict, opt_summary: Dict) -> go.Figure:
    """Stacked/grouped comparison of annual supply chain cost components."""
    df = pd.DataFrame(
        {
            "Cost Component": [
                "Annual Holding Cost",
                "Annual Ordering Cost",
                "Current Cycle Freight (LP)",
                "Baseline Freight (Nearest-Hub)",
            ],
            "Amount (INR)": [
                kpis.get("annual_holding_cost_inr", 0.0),
                kpis.get("annual_ordering_cost_inr", 0.0),
                opt_summary.get("optimized_transport_cost_inr", 0.0),
                opt_summary.get("baseline_transport_cost_inr", 0.0),
            ],
            "Category": ["Inventory", "Inventory", "Distribution", "Distribution"],
        }
    )
    fig = px.bar(
        df,
        x="Cost Component",
        y="Amount (INR)",
        color="Category",
        text_auto=",.0f",
        color_discrete_map={"Inventory": COLORS["navy"], "Distribution": COLORS["teal"]},
        title="Supply Chain Cost Breakdown (INR)",
    )
    fig.update_layout(margin=dict(l=10, r=10, t=44, b=10), height=320, xaxis_title="")
    return fig


def build_sensitivity_heatmap(policy_base_df: pd.DataFrame) -> go.Figure:
    """Interactive What-If sensitivity matrix: Demand Surge % × Transit Delay (days) → Critical SKUs."""
    uplifts = [-10, 0, 15, 30, 45]
    delays = [0.0, 0.5, 1.0, 1.5, 2.0]

    z_vals = []
    hover_vals = []
    for dl in delays:
        row_z, row_h = [], []
        for up in uplifts:
            mult = 1.0 + up / 100.0
            fcst = (policy_base_df["forecast_daily_demand"] * mult).clip(lower=0.5)
            eff_lt = policy_base_df["effective_lead_time_days"] + dl
            crit_cnt = int((policy_base_df["on_hand_qty"] < fcst * eff_lt).sum())
            row_z.append(crit_cnt)
            row_h.append(
                f"Demand Surge: {up:+d}%<br>Extra Delay: +{dl:.1f} days<br><b>Projected Critical Pairs: {crit_cnt} / {len(policy_base_df)}</b>"
            )
        z_vals.append(row_z)
        hover_vals.append(row_h)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=[f"{u:+d}%" for u in uplifts],
            y=[f"+{d:.1f} d" for d in delays],
            colorscale=[[0.0, "#10B981"], [0.4, "#FDE047"], [0.7, "#F97316"], [1.0, "#DC2626"]],
            text=[[str(v) for v in r] for r in z_vals],
            texttemplate="%{text}",
            textfont=dict(size=13, color="#0F172A"),
            hovertext=hover_vals,
            hoverinfo="text",
            colorbar=dict(title="Critical Pairs"),
        )
    )
    fig.update_layout(
        title="What-If Stress Matrix: Critical Stockout Pairs (Demand Surge × Transit Delay)",
        xaxis_title="Additional Demand Uplift (%)",
        yaxis_title="Additional Lead-Time Delay (days)",
        margin=dict(l=10, r=10, t=46, b=10),
        height=320,
    )
    return fig
