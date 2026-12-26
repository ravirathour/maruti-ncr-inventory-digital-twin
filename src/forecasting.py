"""Time-based ML spare-parts demand forecasting pipeline (Scikit-learn).

Uses strict chronological 80/20 train/test split to avoid temporal data leakage.
Benchmarks Random Forest, Gradient Boosting, and Ridge Regression baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_FEATURES = [
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_festive",
    "rain_mm",
    "temp_c",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_28",
]
CAT_FEATURES = ["dealership_id", "sku_id"]


@dataclass
class ForecastBundle:
    metrics_df: pd.DataFrame
    best_model_name: str
    best_pipeline: Pipeline
    test_predictions_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    latest_pair_stats: pd.DataFrame
    train_rows: int
    test_rows: int


def _engineer_features(hist_df: pd.DataFrame) -> pd.DataFrame:
    df = hist_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["dealership_id", "sku_id", "date"]).reset_index(drop=True)

    dow = df["date"].dt.dayofweek
    month = df["date"].dt.month
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    df["is_weekend"] = (dow >= 5).astype(int)

    grp = df.groupby(["dealership_id", "sku_id"])["demand_qty"]
    df["lag_7"] = grp.shift(7)
    df["lag_14"] = grp.shift(14)
    # Shift by 1 before rolling to ensure strictly past observations only
    df["rolling_mean_7"] = grp.transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
    df["rolling_mean_28"] = grp.transform(lambda s: s.shift(1).rolling(28, min_periods=7).mean())

    return df.dropna(subset=["lag_7", "lag_14", "rolling_mean_7", "rolling_mean_28"]).reset_index(drop=True)


def _compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def _aggregate_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """Aggregate one-hot encoded importances back to clean human-readable feature names."""
    prep: ColumnTransformer = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    raw_names = prep.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        weights = np.abs(model.feature_importances_)
    elif hasattr(model, "coef_"):
        weights = np.abs(model.coef_)
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    agg: Dict[str, float] = {}
    for name, val in zip(raw_names, weights):
        clean = name.replace("num__", "").replace("cat__", "")
        if clean.startswith("dealership_id_"):
            clean = "dealership_id"
        elif clean.startswith("sku_id_"):
            clean = "sku_id"
        agg[clean] = agg.get(clean, 0.0) + float(val)

    total = sum(agg.values()) or 1.0
    rows = [{"Feature": k, "Importance": round(v / total * 100.0, 2)} for k, v in agg.items()]
    return pd.DataFrame(rows).sort_values("Importance", ascending=False).reset_index(drop=True)


def train_and_evaluate_models(hist_df: pd.DataFrame) -> ForecastBundle:
    """Train and compare 3 ML regressors using a chronological 80/20 split."""
    feat_df = _engineer_features(hist_df)
    unique_dates = np.sort(feat_df["date"].unique())
    split_idx = int(len(unique_dates) * 0.80)
    cutoff_date = unique_dates[split_idx]

    train_df = feat_df[feat_df["date"] < cutoff_date].copy()
    test_df = feat_df[feat_df["date"] >= cutoff_date].copy()

    feature_cols = NUM_FEATURES + CAT_FEATURES
    X_train, y_train = train_df[feature_cols], train_df["demand_qty"].values
    X_test, y_test = test_df[feature_cols], test_df["demand_qty"].values

    candidates = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=14,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=130,
            learning_rate=0.07,
            max_depth=4,
            subsample=0.85,
            random_state=42,
        ),
        "Ridge Regression": Ridge(alpha=2.0),
    }

    metrics_rows: List[dict] = []
    fitted: Dict[str, Pipeline] = {}
    preds_map: Dict[str, np.ndarray] = {}

    for name, estimator in candidates.items():
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUM_FEATURES),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
            ]
        )
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        y_pred = np.maximum(0.0, pipe.predict(X_test))

        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mape = _compute_mape(y_test, y_pred)
        r2 = float(r2_score(y_test, y_pred))

        fitted[name] = pipe
        preds_map[name] = y_pred
        metrics_rows.append(
            {
                "model_name": name,
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "mape": round(mape, 2),
                "r2": round(r2, 4),
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("rmse", ascending=True).reset_index(drop=True)
    metrics_df["is_best"] = [1 if i == 0 else 0 for i in range(len(metrics_df))]
    best_name = str(metrics_df.iloc[0]["model_name"])
    best_pipe = fitted[best_name]

    test_eval = test_df[["date", "dealership_id", "sku_id", "demand_qty", "is_festive", "rain_mm"]].copy()
    test_eval["predicted_qty"] = np.round(preds_map[best_name], 2)
    test_eval["residual"] = np.round(test_eval["demand_qty"] - test_eval["predicted_qty"], 2)

    # Latest pair statistics used as clean anchors for forward scenario forecasting
    sorted_raw = hist_df.copy()
    sorted_raw["date"] = pd.to_datetime(sorted_raw["date"])
    sorted_raw = sorted_raw.sort_values(["dealership_id", "sku_id", "date"])

    pair_stats = []
    for (dlr_id, sku_id), grp in sorted_raw.groupby(["dealership_id", "sku_id"]):
        tail28 = grp.tail(28)["demand_qty"].values
        tail7 = grp.tail(7)["demand_qty"].values
        lag7 = float(tail7[0]) if len(tail7) >= 7 else float(np.mean(tail7))
        lag14 = float(grp.tail(14)["demand_qty"].values[0]) if len(grp) >= 14 else lag7
        # Non-festive empirical standard deviation for safety stock
        non_fest = grp[grp["is_festive"] == 0]["demand_qty"].values
        emp_std = float(np.std(non_fest if len(non_fest) >= 15 else grp["demand_qty"].values, ddof=1))
        emp_mean = float(np.mean(tail28))
        pair_stats.append(
            {
                "dealership_id": dlr_id,
                "sku_id": sku_id,
                "lag_7": round(lag7, 2),
                "lag_14": round(lag14, 2),
                "rolling_mean_7": round(float(np.mean(tail7)), 2),
                "rolling_mean_28": round(emp_mean, 2),
                "demand_std_daily": round(max(1.0, emp_std), 2),
                "hist_mean_temp": round(float(grp.tail(7)["temp_c"].mean()), 1),
            }
        )

    feat_imp = _aggregate_feature_importance(best_pipe)

    return ForecastBundle(
        metrics_df=metrics_df,
        best_model_name=best_name,
        best_pipeline=best_pipe,
        test_predictions_df=test_eval,
        feature_importance_df=feat_imp,
        latest_pair_stats=pd.DataFrame(pair_stats),
        train_rows=int(len(train_df)),
        test_rows=int(len(test_df)),
    )


def predict_scenario_forecast(
    bundle: ForecastBundle,
    weather_by_node: Dict[str, dict],
    festive_flag: int,
    demand_uplift_pct: float,
    rain_override_mm: float | None = None,
    horizon_days: int = 14,
    start_date: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate per-(dealership, sku) scenario daily demand and a 14-day daily horizon curve.

    Returns:
      - pair_forecast_df: average forecasted daily demand per (dealership_id, sku_id)
      - daily_horizon_df: day-by-day forecast curve for charting
    """
    base_dt = start_date or date.today()
    stats = bundle.latest_pair_stats
    scenario_mult = max(0.2, 1.0 + float(demand_uplift_pct) / 100.0)
    # Prevent double-counting when festive_flag already drives ~22-28% model uplift
    uplift_residual_mult = scenario_mult / 1.24 if (festive_flag == 1 and demand_uplift_pct >= 18) else scenario_mult

    rows = []
    for offset in range(1, horizon_days + 1):
        d = base_dt + timedelta(days=offset)
        dow = d.weekday()
        month = d.month
        for _, st in stats.iterrows():
            w = weather_by_node.get(st["dealership_id"], {})
            live_rain = w.get("precipitation")
            live_temp = w.get("temperature_2m")
            rain_val = float(rain_override_mm) if rain_override_mm is not None else float(live_rain or 0.0)
            temp_val = float(live_temp) if live_temp is not None else float(st["hist_mean_temp"])

            rows.append(
                {
                    "date": d,
                    "dealership_id": st["dealership_id"],
                    "sku_id": st["sku_id"],
                    "dow_sin": np.sin(2 * np.pi * dow / 7.0),
                    "dow_cos": np.cos(2 * np.pi * dow / 7.0),
                    "month_sin": np.sin(2 * np.pi * month / 12.0),
                    "month_cos": np.cos(2 * np.pi * month / 12.0),
                    "is_weekend": int(dow >= 5),
                    "is_festive": int(festive_flag),
                    "rain_mm": rain_val,
                    "temp_c": temp_val,
                    "lag_7": st["lag_7"],
                    "lag_14": st["lag_14"],
                    "rolling_mean_7": st["rolling_mean_7"],
                    "rolling_mean_28": st["rolling_mean_28"],
                }
            )

    horizon_X = pd.DataFrame(rows)
    feature_cols = NUM_FEATURES + CAT_FEATURES
    raw_preds = np.maximum(0.5, bundle.best_pipeline.predict(horizon_X[feature_cols]))
    horizon_X["forecast_qty"] = np.round(raw_preds * uplift_residual_mult, 2)

    daily_horizon_df = horizon_X[["date", "dealership_id", "sku_id", "forecast_qty"]].copy()
    pair_forecast_df = (
        daily_horizon_df.groupby(["dealership_id", "sku_id"], as_index=False)["forecast_qty"]
        .mean()
        .rename(columns={"forecast_qty": "forecast_daily_demand"})
    )
    pair_forecast_df["forecast_daily_demand"] = pair_forecast_df["forecast_daily_demand"].round(2)
    pair_forecast_df = pair_forecast_df.merge(
        stats[["dealership_id", "sku_id", "demand_std_daily", "rolling_mean_28"]],
        on=["dealership_id", "sku_id"],
        how="left",
    )
    return pair_forecast_df, daily_horizon_df
