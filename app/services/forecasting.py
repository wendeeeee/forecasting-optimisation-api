from datetime import date
import numpy as np
import pandas as pd
from app.schemas import ForecastRequest, ForecastResponse
from .features import build_origin_features
from .distributions import forecast_ppf

FEATURES = ['store_id', 'item_id', 'demand_class', 'horizon', 'pack_size', 'adi', 'cv_squared', 'sales_mean_4', 'sales_mean_12', 'sales_mean_52', 'sales_mean_all', 'sales_std_12', 'history_weeks', 'observed_weeks_12', 'zero_sales_ratio_12', 'weeks_since_last_sale', 'store_department_mean', 'last_price', 'historical_avg_price', 'relative_price', 'price_mean_4', 'price_std_4', 'price_change_pct', 'sales_lag_1', 'sales_lag_2', 'sales_lag_4', 'sales_lag_8', 'sales_lag_12', 'sales_lag_26', 'sales_lag_52', 'seasonal_lag_52', 'series_age_weeks', 'year', 'month', 'quarter', 'week_of_year', 'month_sin', 'month_cos', 'week_sin', 'week_cos', 'snap_days', 'event_days']

def validate_bundle(bundle):
    needed = {"model", "features", "category_mappings", "categorical_features",
              "model_name", "alpha", "forecast_cutoff", "forecast_horizon"}
    if not needed.issubset(bundle):
        raise ValueError(f"Missing bundle keys: {needed - set(bundle)}")
    if list(bundle["features"]) != FEATURES or set(bundle["categorical_features"]) != {"store_id", "item_id", "demand_class"}:
        raise ValueError("Unexpected model feature contract")
    alpha = float(bundle["alpha"])
    if not np.isfinite(alpha) or not 0 <= alpha <= 100:
        raise ValueError("Invalid saved dispersion")
    if int(bundle["forecast_horizon"]) != 12:
        raise ValueError("Unexpected model horizon")
    for col in bundle["categorical_features"]:
        if not bundle["category_mappings"].get(col):
            raise ValueError(f"Missing categories: {col}")
    if getattr(bundle["model"], "feature_name_", bundle["features"]) != list(bundle["features"]):
        raise ValueError("Saved model and feature list disagree")

def prepare_model_features(data, bundle):
    X = data[list(bundle["features"])].copy()
    for column in bundle["categorical_features"]:
        X[column] = pd.Categorical(
            X[column].astype(str),
            categories=bundle["category_mappings"][column]
        )
    return X

def forecast(bundle, request: ForecastRequest) -> ForecastResponse:
    maps = bundle["category_mappings"]
    if request.store_id not in maps["store_id"]:
        raise ValueError("Unknown store_id; see /model/info")
    unknown = sorted({p.item_id for p in request.products} - set(maps["item_id"]))
    if unknown:
        raise ValueError(f"Unknown item_id: {', '.join(unknown)}")
    if request.forecast_origin < date.fromisoformat(str(bundle["forecast_cutoff"])):
        raise ValueError("forecast_origin predates the model's training cutoff")
    history = pd.DataFrame([
        {**row.model_dump(), "store_id": request.store_id,
         "item_id": product.item_id, "pack_size": product.pack_size}
        for product in request.products for row in product.history
    ])
    history["week_start"] = pd.to_datetime(history["week_start"])
    calendar = pd.DataFrame([row.model_dump() for row in request.calendar])
    calendar["week_start"] = pd.to_datetime(calendar["week_start"])
    state = request.store_id.split("_")[0]
    calendar = calendar.rename(columns={"snap_days": f"snap_{state}"}).set_index("week_start")
    calendar["days_in_week"] = 7
    features = build_origin_features(history, pd.Timestamp(request.forecast_origin),
                                    calendar, request.horizon)
    X = prepare_model_features(features, bundle)
    # Keep missing numerical values; LightGBM handles these as in training.
    numeric = X.drop(columns=bundle["categorical_features"]).to_numpy(dtype=float)
    if np.isinf(numeric).any():
        raise ValueError("Feature engineering produced infinite values")
    means = np.maximum(bundle["model"].predict(X), 0)
    alpha = float(bundle["alpha"])
    quantiles = np.column_stack([
        forecast_ppf(q, means, alpha) for q in [0.1, 0.5, 0.9]
    ])
    variance = means + alpha * means**2
    if not np.isfinite(means).all() or not np.isfinite(quantiles).all() or not np.isfinite(variance).all():
        raise RuntimeError("Model produced non-finite forecasts")
    result = []
    for i, row in enumerate(features.itertuples(index=False)):
        result.append({
            "store_id": row.store_id, "item_id": row.item_id,
            "week_start": row.week_start.date(), "horizon": int(row.horizon),
            "demand_class": row.demand_class, "pack_size": int(row.pack_size),
            "last_price": float(row.last_price),
            "predicted_mean": float(means[i]), "predicted_variance": float(variance[i]),
            "alpha": alpha, "p10": int(quantiles[i, 0]),
            "p50": int(quantiles[i, 1]), "p90": int(quantiles[i, 2])
        })
    return ForecastResponse(model_name=bundle["model_name"],
                            forecast_origin=request.forecast_origin, forecasts=result)
