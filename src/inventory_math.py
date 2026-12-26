"""Supply chain inventory policy engine: Safety Stock, ROP, EOQ, Stockout Risk, Costs & KPIs."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_inventory_policy(
    dealer_inv_df: pd.DataFrame,
    skus_df: pd.DataFrame,
    pair_forecast_df: pd.DataFrame,
    traffic_df: pd.DataFrame | None = None,
    service_level: float = 0.95,
    extra_delay_days: float = 0.0,
) -> pd.DataFrame:
    """Calculate Safety Stock, Reorder Point, EOQ, Stockout Risk, and Holding/Ordering costs."""
    z_score = float(norm.ppf(np.clip(service_level, 0.50, 0.999)))

    df = dealer_inv_df.copy()
    df = df.merge(skus_df, on="sku_id", how="left")
    df = df.merge(
        pair_forecast_df,
        left_on=["node_id", "sku_id"],
        right_on=["dealership_id", "sku_id"],
        how="left",
    )

    # Merge live traffic delay multiplier ONLY if available; otherwise neutral 1.0
    if traffic_df is not None and not traffic_df.empty:
        tmap = traffic_df[["node_id", "delay_multiplier", "status"]].rename(
            columns={"delay_multiplier": "traffic_delay_mult", "status": "traffic_status"}
        )
        df = df.merge(tmap, on="node_id", how="left")
        df["traffic_delay_mult"] = df["traffic_delay_mult"].fillna(1.0)
        df["traffic_status"] = df["traffic_status"].fillna("NOT_CONFIGURED")
    else:
        df["traffic_delay_mult"] = 1.0
        df["traffic_status"] = "NOT_CONFIGURED"

    df["forecast_daily_demand"] = df["forecast_daily_demand"].fillna(df["base_daily_demand"]).clip(lower=0.5)
    df["demand_std_daily"] = df["demand_std_daily"].fillna(df["forecast_daily_demand"] * df["demand_cv"])
    df["inventory_position"] = df["on_hand_qty"] + df["in_transit_qty"]

    # Effective lead time incorporating live congestion (if connected) + scenario delay
    df["effective_lead_time_days"] = (
        df["lead_time_days"] * df["traffic_delay_mult"] + float(extra_delay_days)
    ).clip(lower=0.5).round(2)

    # Combined demand + lead-time uncertainty safety stock:
    # SS = z * sqrt(L * sigma_d^2 + mu_d^2 * sigma_L^2)
    df["safety_stock"] = np.ceil(
        z_score
        * np.sqrt(
            df["effective_lead_time_days"] * (df["demand_std_daily"] ** 2)
            + (df["forecast_daily_demand"] ** 2) * (df["lead_time_std_days"] ** 2)
        )
    ).astype(int)

    df["reorder_point"] = np.ceil(
        df["forecast_daily_demand"] * df["effective_lead_time_days"] + df["safety_stock"]
    ).astype(int)

    # Economic Order Quantity (EOQ) = sqrt(2 * D_annual * S / H)
    df["annual_demand"] = df["forecast_daily_demand"] * 365.0
    df["unit_holding_cost_annual"] = df["unit_cost_inr"] * df["holding_rate_annual"]
    df["eoq"] = np.ceil(
        np.sqrt(2.0 * df["annual_demand"] * df["ordering_cost_inr"] / df["unit_holding_cost_annual"].clip(lower=1.0))
    ).astype(int)

    # Order-up-to target (s, S policy blend anchored by ROP + 0.65 * EOQ for practical NCR replenishment cycles)
    df["target_stock"] = np.ceil(df["reorder_point"] + 0.65 * df["eoq"]).astype(int)
    df["replenishment_qty"] = np.maximum(0, df["target_stock"] - df["inventory_position"]).astype(int)
    df["replenishment_value_inr"] = (df["replenishment_qty"] * df["unit_cost_inr"]).round(2)

    # Days of Supply (on-hand only vs total position)
    df["days_of_supply"] = (df["on_hand_qty"] / df["forecast_daily_demand"]).round(1)
    df["position_days"] = (df["inventory_position"] / df["forecast_daily_demand"]).round(1)

    # Financial costs
    df["inventory_value_inr"] = (df["on_hand_qty"] * df["unit_cost_inr"]).round(2)
    df["annual_holding_cost_inr"] = (df["on_hand_qty"] * df["unit_holding_cost_annual"]).round(2)
    df["daily_holding_cost_inr"] = (df["annual_holding_cost_inr"] / 365.0).round(2)
    df["annual_ordering_cost_inr"] = (
        (df["annual_demand"] / df["eoq"].clip(lower=1)) * df["ordering_cost_inr"]
    ).round(2)

    # Cycle service level estimate via normal CDF over lead-time demand
    lt_mean = df["forecast_daily_demand"] * df["effective_lead_time_days"]
    lt_std = np.sqrt(
        df["effective_lead_time_days"] * (df["demand_std_daily"] ** 2)
        + (df["forecast_daily_demand"] ** 2) * (df["lead_time_std_days"] ** 2)
    ).clip(lower=0.5)
    z_actual = (df["inventory_position"] - lt_mean) / lt_std
    df["est_cycle_service_level_pct"] = (norm.cdf(z_actual) * 100.0).round(1)
    df["stockout_prob_pct"] = (100.0 - df["est_cycle_service_level_pct"]).round(1)

    # Stockout Risk Classification & quantitative 0–100 score
    statuses = []
    risk_scores = []
    stockout_dates = []
    today = date.today()

    for _, r in df.iterrows():
        pos = r["inventory_position"]
        rop = r["reorder_point"]
        ss = r["safety_stock"]
        dos = r["days_of_supply"]
        lt = r["effective_lead_time_days"]
        prob = r["stockout_prob_pct"]

        if r["on_hand_qty"] < r["forecast_daily_demand"] * lt or pos <= ss:
            status = "CRITICAL"
            score = min(100, int(round(75 + 0.25 * prob)))
        elif pos < rop:
            status = "REORDER NOW"
            score = min(84, int(round(52 + 0.35 * prob)))
        elif pos < rop * 1.18:
            status = "WATCH"
            score = min(58, int(round(28 + 0.30 * prob)))
        elif r["position_days"] > lt + 8.5 and pos > r["target_stock"] * 1.12:
            status = "OVERSTOCK"
            score = max(3, int(round(prob * 0.4)))
        else:
            status = "HEALTHY"
            score = max(5, int(round(min(30, 8 + 0.35 * prob))))

        statuses.append(status)
        risk_scores.append(score)
        proj_days = int(max(0, round(dos)))
        stockout_dates.append((today + timedelta(days=proj_days)).isoformat() if dos <= 14 else "> 14 days")

    df["risk_status"] = statuses
    df["risk_score"] = risk_scores
    df["projected_stockout_date"] = stockout_dates
    df["z_score_target"] = round(z_score, 3)

    return df.sort_values(["risk_score", "replenishment_value_inr"], ascending=[False, False]).reset_index(drop=True)


def compute_network_kpis(
    policy_df: pd.DataFrame,
    hub_inv_df: pd.DataFrame,
    skus_df: pd.DataFrame,
    opt_summary: Dict | None = None,
) -> Dict:
    """Aggregate executive supply-chain KPIs across the Delhi NCR network."""
    total_pairs = max(1, len(policy_df))
    critical_cnt = int((policy_df["risk_status"] == "CRITICAL").sum())
    reorder_cnt = int((policy_df["risk_status"] == "REORDER NOW").sum())
    watch_cnt = int((policy_df["risk_status"] == "WATCH").sum())
    overstock_cnt = int((policy_df["risk_status"] == "OVERSTOCK").sum())
    healthy_cnt = int((policy_df["risk_status"] == "HEALTHY").sum())

    dealer_val = float(policy_df["inventory_value_inr"].sum())
    hub_merged = hub_inv_df.merge(skus_df[["sku_id", "unit_cost_inr", "holding_rate_annual"]], on="sku_id", how="left")
    hub_val = float((hub_merged["on_hand_qty"] * hub_merged["unit_cost_inr"]).sum())
    hub_holding = float(
        (hub_merged["on_hand_qty"] * hub_merged["unit_cost_inr"] * hub_merged["holding_rate_annual"]).sum()
    )

    avg_service_level = float(policy_df["est_cycle_service_level_pct"].mean())
    avg_stockout_prob = float(policy_df["stockout_prob_pct"].mean())
    dealer_holding = float(policy_df["annual_holding_cost_inr"].sum())
    annual_ordering = float(policy_df["annual_ordering_cost_inr"].sum())

    return {
        "total_sku_dealer_pairs": int(total_pairs),
        "critical_count": critical_cnt,
        "reorder_count": reorder_cnt,
        "watch_count": watch_cnt,
        "healthy_count": healthy_cnt,
        "overstock_count": overstock_cnt,
        "stockout_rate_pct": round((critical_cnt / total_pairs) * 100.0, 1),
        "avg_stockout_prob_pct": round(avg_stockout_prob, 1),
        "expected_service_level_pct": round(avg_service_level, 1),
        "dealer_inventory_value_inr": round(dealer_val, 0),
        "hub_inventory_value_inr": round(hub_val, 0),
        "inventory_value_inr": round(dealer_val + hub_val, 0),
        "annual_holding_cost_inr": round(dealer_holding + hub_holding, 0),
        "daily_holding_cost_inr": round((dealer_holding + hub_holding) / 365.0, 0),
        "annual_ordering_cost_inr": round(annual_ordering, 0),
        "replenishment_units": int(policy_df["replenishment_qty"].sum()),
        "replenishment_value_inr": round(float(policy_df["replenishment_value_inr"].sum()), 0),
        "avg_days_of_supply": round(float(policy_df["days_of_supply"].mean()), 1),
        "total_on_hand_units": int(policy_df["on_hand_qty"].sum()),
        "hub_on_hand_units": int(hub_inv_df["on_hand_qty"].sum()),
        "optimized_transport_cost_inr": round(float((opt_summary or {}).get("optimized_transport_cost_inr", 0.0)), 0),
        "cost_savings_inr": round(float((opt_summary or {}).get("cost_savings_inr", 0.0)), 0),
    }
