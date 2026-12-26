"""Linear Programming (LP) stock transfer & distribution optimizer (SciPy HiGHS).

Minimizes total outbound transportation + handling cost + criticality-weighted shortage
penalty subject to hub inventory availability and dealership replenishment requirements.
Benchmarks against a Naive Nearest-Hub Greedy heuristic to quantify cost savings.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from src.config import FREIGHT_RATE_INR_PER_KG_KM, compute_distance_matrix


def _unit_cost(
    road_km: float,
    weight_kg: float,
    handling_cost: float,
    traffic_delay_mult: float,
) -> float:
    """Estimated INR cost to ship 1 unit from a hub to a dealership."""
    # Congestion adds mild fuel/idle surcharge (30% sensitivity to delay multiplier above 1.0)
    congestion_surcharge = 1.0 + 0.30 * max(0.0, traffic_delay_mult - 1.0)
    freight = road_km * weight_kg * FREIGHT_RATE_INR_PER_KG_KM * congestion_surcharge
    return round(float(freight + handling_cost), 2)


def _solve_baseline_nearest_hub(
    hub_avail: Dict[str, int],
    dealer_demands: List[Tuple[str, int, float]],  # (dealer_id, demand, priority_score)
    dist_lookup: Dict[Tuple[str, str], float],
    cost_lookup: Dict[Tuple[str, str], float],
) -> Tuple[float, int]:
    """Naive baseline: serve dealerships in arbitrary order from nearest hub with stock."""
    remaining = dict(hub_avail)
    total_cost = 0.0
    total_shortage = 0
    hub_ids = list(hub_avail.keys())

    # Naive order (unsorted by criticality) picking strictly closest available hub
    for dlr_id, qty, _ in dealer_demands:
        need = int(qty)
        ordered_hubs = sorted(hub_ids, key=lambda h: dist_lookup[(h, dlr_id)])
        for h_id in ordered_hubs:
            if need <= 0:
                break
            ship = min(need, remaining[h_id])
            if ship > 0:
                total_cost += ship * cost_lookup[(h_id, dlr_id)]
                remaining[h_id] -= ship
                need -= ship
        total_shortage += need
    return total_cost, total_shortage


def optimize_transfers(
    policy_df: pd.DataFrame,
    hub_inv_df: pd.DataFrame,
    skus_df: pd.DataFrame,
    hub_availability_factors: Dict[str, float] | None = None,
    traffic_df: pd.DataFrame | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Solve minimum-cost hub-to-dealership replenishment LP per SKU.

    Returns:
      - transfers_df: recommended shipments (one row per positive hub->dealer->SKU flow)
      - hub_summary_df: before/after stock & utilization per hub
      - summary_dict: cost, fill-rate, shortage, and baseline savings comparison
    """
    dist_df = compute_distance_matrix()
    factors = hub_availability_factors or {"HUB_MANESAR": 1.0, "HUB_GURUGRAM": 1.0}
    hub_ids = sorted(hub_inv_df["node_id"].unique().tolist())
    hub_names = dict(zip(hub_inv_df["node_id"], hub_inv_df["node_name"]))
    dealer_names = dict(zip(policy_df["node_id"], policy_df["node_name"]))
    sku_info = skus_df.set_index("sku_id").to_dict(orient="index")

    traffic_mult_map: Dict[str, float] = {}
    if traffic_df is not None and not traffic_df.empty:
        for _, tr in traffic_df.iterrows():
            traffic_mult_map[tr["node_id"]] = float(tr.get("delay_multiplier") or 1.0)

    dist_lookup = {(r["hub_id"], r["dealership_id"]): float(r["road_km"]) for _, r in dist_df.iterrows()}
    time_lookup = {(r["hub_id"], r["dealership_id"]): float(r["est_transit_hours"]) for _, r in dist_df.iterrows()}
    handle_lookup = {
        (r["hub_id"], r["dealership_id"]): float(r["handling_cost_per_unit"]) for _, r in dist_df.iterrows()
    }

    # Track effective hub starting stock after disruption factors
    eff_hub_stock = {}
    for _, hr in hub_inv_df.iterrows():
        h_id, s_id = hr["node_id"], hr["sku_id"]
        factor = max(0.0, min(1.0, float(factors.get(h_id, 1.0))))
        eff_hub_stock[(h_id, s_id)] = int(round(hr["on_hand_qty"] * factor))

    transfer_rows = []
    shortage_rows = []
    opt_transport_cost = 0.0
    baseline_transport_cost = 0.0
    opt_shortage_total = 0
    baseline_shortage_total = 0
    total_demand_units = 0

    for sku_id, sku_group in policy_df.groupby("sku_id"):
        req_group = sku_group[sku_group["replenishment_qty"] > 0].copy()
        if req_group.empty:
            continue

        s_meta = sku_info[sku_id]
        weight_kg = float(s_meta["weight_kg"])
        unit_val = float(s_meta["unit_cost_inr"])
        crit_mult = float(s_meta["criticality_multiplier"])

        dealers = req_group["node_id"].tolist()
        demands = req_group["replenishment_qty"].astype(int).tolist()
        risk_scores = req_group["risk_score"].astype(float).tolist()
        statuses = req_group["risk_status"].tolist()
        total_demand_units += sum(demands)

        n_h = len(hub_ids)
        n_d = len(dealers)
        # Decision vector z = [x_{h,d} for h in H, d in D | shortage_d for d in D]
        n_x = n_h * n_d
        n_vars = n_x + n_d

        cost_lookup: Dict[Tuple[str, str], float] = {}
        c = np.zeros(n_vars, dtype=float)
        for ih, h_id in enumerate(hub_ids):
            for id_, d_id in enumerate(dealers):
                t_mult = traffic_mult_map.get(d_id, 1.0)
                uc = _unit_cost(dist_lookup[(h_id, d_id)], weight_kg, handle_lookup[(h_id, d_id)], t_mult)
                cost_lookup[(h_id, d_id)] = uc
                c[ih * n_d + id_] = uc

        # Shortage penalty scaled by SKU criticality & dealership stockout risk score
        for id_, d_id in enumerate(dealers):
            risk_w = 1.0 + (risk_scores[id_] / 100.0) * 1.5
            c[n_x + id_] = unit_val * crit_mult * 0.45 * risk_w + 500.0

        # Hub capacity constraints: sum_d x_{h,d} <= eff_avail[h]
        hub_avail_map = {h_id: eff_hub_stock.get((h_id, sku_id), 0) for h_id in hub_ids}
        A_ub = np.zeros((n_h, n_vars), dtype=float)
        b_ub = np.zeros(n_h, dtype=float)
        for ih, h_id in enumerate(hub_ids):
            for id_ in range(n_d):
                A_ub[ih, ih * n_d + id_] = 1.0
            b_ub[ih] = float(hub_avail_map[h_id])

        # Demand satisfaction equality: sum_h x_{h,d} + shortage_d == demand_d
        A_eq = np.zeros((n_d, n_vars), dtype=float)
        b_eq = np.array(demands, dtype=float)
        for id_ in range(n_d):
            for ih in range(n_h):
                A_eq[id_, ih * n_d + id_] = 1.0
            A_eq[id_, n_x + id_] = 1.0

        res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")

        # Baseline nearest-hub comparison (with identical available hub stock)
        b_cost, b_short = _solve_baseline_nearest_hub(
            hub_avail_map,
            list(zip(dealers, demands, risk_scores)),
            dist_lookup,
            cost_lookup,
        )
        baseline_transport_cost += b_cost
        baseline_shortage_total += b_short

        if not res.success:
            continue

        sol = res.x
        rem_hub = dict(hub_avail_map)

        # Round flow quantities carefully while respecting hub capacity
        for ih, h_id in enumerate(hub_ids):
            for id_, d_id in enumerate(dealers):
                raw_qty = float(sol[ih * n_d + id_])
                qty = int(round(raw_qty))
                if qty <= 0:
                    continue
                qty = min(qty, rem_hub[h_id])
                if qty <= 0:
                    continue
                rem_hub[h_id] -= qty
                uc = cost_lookup[(h_id, d_id)]
                tot_c = round(qty * uc, 2)
                opt_transport_cost += tot_c
                priority = (
                    "P1 - URGENT"
                    if statuses[id_] == "CRITICAL"
                    else ("P2 - HIGH" if statuses[id_] == "REORDER NOW" else "P3 - ROUTINE")
                )
                transfer_rows.append(
                    {
                        "hub_id": h_id,
                        "hub_name": hub_names.get(h_id, h_id),
                        "dealership_id": d_id,
                        "dealership_name": dealer_names.get(d_id, d_id),
                        "sku_id": sku_id,
                        "part_name": s_meta["part_name"],
                        "abc_class": s_meta["abc_class"],
                        "qty": qty,
                        "road_km": dist_lookup[(h_id, d_id)],
                        "est_transit_hours": round(
                            time_lookup[(h_id, d_id)] * traffic_mult_map.get(d_id, 1.0), 2
                        ),
                        "weight_kg_total": round(qty * weight_kg, 1),
                        "unit_transport_cost_inr": uc,
                        "total_transport_cost_inr": tot_c,
                        "priority": priority,
                        "risk_status": statuses[id_],
                    }
                )

        # Compute exact post-rounding shortage per dealership
        for id_, d_id in enumerate(dealers):
            shipped_d = sum(
                r["qty"]
                for r in transfer_rows
                if r["sku_id"] == sku_id and r["dealership_id"] == d_id
            )
            short_d = max(0, demands[id_] - shipped_d)
            if short_d > 0:
                opt_shortage_total += short_d
                shortage_rows.append(
                    {
                        "dealership_id": d_id,
                        "dealership_name": dealer_names.get(d_id, d_id),
                        "sku_id": sku_id,
                        "part_name": s_meta["part_name"],
                        "unmet_qty": short_d,
                    }
                )

    transfers_df = pd.DataFrame(transfer_rows)
    if not transfers_df.empty:
        transfers_df = transfers_df.sort_values(
            ["priority", "total_transport_cost_inr"], ascending=[True, False]
        ).reset_index(drop=True)

    # Hub utilization summary
    hub_rows = []
    for h_id in hub_ids:
        raw_tot = int(hub_inv_df[hub_inv_df["node_id"] == h_id]["on_hand_qty"].sum())
        factor = max(0.0, min(1.0, float(factors.get(h_id, 1.0))))
        eff_tot = sum(v for (hh, _), v in eff_hub_stock.items() if hh == h_id)
        dispatched = int(transfers_df[transfers_df["hub_id"] == h_id]["qty"].sum()) if not transfers_df.empty else 0
        dispatch_cost = (
            float(transfers_df[transfers_df["hub_id"] == h_id]["total_transport_cost_inr"].sum())
            if not transfers_df.empty
            else 0.0
        )
        hub_rows.append(
            {
                "hub_id": h_id,
                "hub_name": hub_names.get(h_id, h_id),
                "capacity_factor_pct": round(factor * 100.0, 0),
                "raw_stock_units": raw_tot,
                "effective_available_units": eff_tot,
                "dispatched_units": dispatched,
                "remaining_units": max(0, eff_tot - dispatched),
                "utilization_pct": round((dispatched / max(eff_tot, 1)) * 100.0, 1),
                "dispatch_cost_inr": round(dispatch_cost, 0),
            }
        )
    hub_summary_df = pd.DataFrame(hub_rows)

    shipped_total = max(0, total_demand_units - opt_shortage_total)
    fill_rate = round((shipped_total / max(total_demand_units, 1)) * 100.0, 1) if total_demand_units > 0 else 100.0
    baseline_fill = (
        round(((total_demand_units - baseline_shortage_total) / max(total_demand_units, 1)) * 100.0, 1)
        if total_demand_units > 0
        else 100.0
    )
    # Fair cost-per-unit comparison when shortages differ
    cost_savings = round(baseline_transport_cost - opt_transport_cost, 0)
    cost_savings_pct = (
        round((cost_savings / baseline_transport_cost) * 100.0, 1) if baseline_transport_cost > 0 else 0.0
    )
    avg_unit_cost_opt = (
        round(opt_transport_cost / max(shipped_total, 1), 2) if shipped_total > 0 else 0.0
    )
    base_shipped = max(0, total_demand_units - baseline_shortage_total)
    avg_unit_cost_base = (
        round(baseline_transport_cost / max(base_shipped, 1), 2) if base_shipped > 0 else 0.0
    )

    summary = {
        "total_requested_units": int(total_demand_units),
        "allocated_units": int(shipped_total),
        "unmet_shortage_units": int(opt_shortage_total),
        "fill_rate_pct": fill_rate,
        "optimized_transport_cost_inr": round(opt_transport_cost, 0),
        "baseline_transport_cost_inr": round(baseline_transport_cost, 0),
        "cost_savings_inr": cost_savings,
        "cost_savings_pct": cost_savings_pct,
        "baseline_fill_rate_pct": baseline_fill,
        "baseline_shortage_units": int(baseline_shortage_total),
        "avg_unit_cost_opt_inr": avg_unit_cost_opt,
        "avg_unit_cost_base_inr": avg_unit_cost_base,
        "total_routes": int(len(transfers_df)),
        "shortages_detail": shortage_rows,
    }
    return transfers_df, hub_summary_df, summary
