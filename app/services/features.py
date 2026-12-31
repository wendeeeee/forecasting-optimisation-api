import numpy as np
import pandas as pd

def safe_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return values.mean() if len(values) else np.nan

def safe_std(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return values.std() if len(values) else np.nan

def safe_lag(values, lag):
    if len(values) >= lag:
        return values[-lag]
    return np.nan

def classify_demand(values):
    values = np.asarray(values, dtype=float)
    observed = values[np.isfinite(values)]
    positive = observed[observed > 0]

    if len(positive) == 0:
        return "No demand", np.nan, np.nan

    adi = len(observed) / len(positive)

    cv_squared = (
        positive.std() / positive.mean()
    ) ** 2

    if adi < 1.32 and cv_squared < 0.49:
        demand_class = "Smooth"
    elif adi >= 1.32 and cv_squared < 0.49:
        demand_class = "Intermittent"
    elif adi < 1.32 and cv_squared >= 0.49:
        demand_class = "Erratic"
    else:
        demand_class = "Lumpy"

    return demand_class, adi, cv_squared

def build_origin_features(history, origin, calendar_weekly, horizon=12):

    origin = pd.Timestamp(origin)

    assert history["week_start"].max() < origin

    history = history.copy()

    history["dept_id"] = (
        history["item_id"]
        .str.rsplit("_", n=1)
        .str[0]
    )

    # Treat suspected stockouts as unknown historical demand
    history["usable_sales"] = (
        history["weekly_sales"]
        .where(~history["suspected_stockout"])
    )

    department_average = (
        history.groupby(["store_id", "dept_id"])
        ["usable_sales"]
        .mean()
        .to_dict()
    )

    future_weeks = pd.date_range(
        start=origin,
        periods=horizon,
        freq="7D"
    )

    future_calendar = calendar_weekly.reindex(
        future_weeks
    )

    assert future_calendar["days_in_week"].eq(7).all()

    records = []

    for (store_id, item_id), group in history.groupby(
        ["store_id", "item_id"]
    ):

        group = group.sort_values("week_start")

        # Preserve weekly positions, including missing weeks
        dates = pd.date_range(
            group["week_start"].min(),
            origin - pd.Timedelta(weeks=1),
            freq="7D"
        )

        group = group.set_index("week_start")

        raw_sales = (
            group["weekly_sales"]
            .reindex(dates)
            .to_numpy(dtype=float)
        )

        sales = (
            group["usable_sales"]
            .reindex(dates)
            .to_numpy(dtype=float)
        )

        prices = (
            group["sell_price"]
            .reindex(dates)
            .to_numpy(dtype=float)
        )

        valid_prices = prices[np.isfinite(prices)]

        last_price = valid_prices[-1]
        average_price = valid_prices.mean()

        previous_price = (
            valid_prices[-2]
            if len(valid_prices) >= 2
            else np.nan
        )

        demand_class, adi, cv_squared = (
            classify_demand(raw_sales)
        )

        positive_positions = np.flatnonzero(
            np.isfinite(sales) & (sales > 0)
        )

        weeks_since_sale = (
            len(sales) - positive_positions[-1]
            if len(positive_positions)
            else np.nan
        )

        recent_sales = sales[-12:]

        recent_observed = recent_sales[
            np.isfinite(recent_sales)
        ]

        zero_ratio = (
            (recent_observed == 0).mean()
            if len(recent_observed)
            else np.nan
        )

        dept_id = item_id.rsplit("_", 1)[0]

        state = store_id.split("_")[0]

        launch_week = dates[0]

        shared_features = {
            "store_id": store_id,
            "item_id": item_id,
            "demand_class": demand_class,
            "adi": adi,
            "cv_squared": cv_squared,

            "pack_size": group["pack_size"].dropna().iloc[-1],

            "sales_mean_4": safe_mean(sales[-4:]),
            "sales_mean_12": safe_mean(sales[-12:]),
            "sales_mean_52": safe_mean(sales[-52:]),
            "sales_mean_all": safe_mean(sales),
            "sales_std_12": safe_std(sales[-12:]),

            "history_weeks": len(sales),
            "observed_weeks_12": len(recent_observed),

            "zero_sales_ratio_12": zero_ratio,
            "weeks_since_last_sale": weeks_since_sale,

            "store_department_mean": department_average[
                (store_id, dept_id)
            ],

            "last_price": last_price,
            "historical_avg_price": average_price,

            "relative_price": (
                last_price / average_price
                if average_price > 0
                else np.nan
            ),

            "price_mean_4": safe_mean(prices[-4:]),
            "price_std_4": safe_std(prices[-4:]),

            "price_change_pct": (
                (last_price / previous_price) - 1
                if previous_price > 0
                else np.nan
            ),

            # Reserved for baseline evaluation
            "baseline_mean_12": safe_mean(raw_sales[-12:]),

            "baseline_history_weeks": int(
                np.isfinite(raw_sales[-12:]).sum()
            )
        }

        # Origin-based historical lags
        for lag in [1, 2, 4, 8, 12, 26, 52]:

            shared_features[f"sales_lag_{lag}"] = (
                safe_lag(sales, lag)
            )

        # Create a row for each forecast horizon
        for horizon, week in enumerate(
            future_weeks,
            start=1
        ):

            calendar_row = future_calendar.loc[week]

            annual_phase = (
                week.dayofyear - 1
            ) / 365.2425

            row = {
                **shared_features,

                "forecast_origin": origin,
                "week_start": week,
                "horizon": horizon,

                "series_age_weeks": (
                    week - launch_week
                ).days // 7,

                "year": week.year,
                "month": week.month,
                "quarter": week.quarter,

                "week_of_year": int(
                    week.isocalendar().week
                ),

                "month_sin": np.sin(
                    2 * np.pi * week.month / 12
                ),

                "month_cos": np.cos(
                    2 * np.pi * week.month / 12
                ),

                "week_sin": np.sin(
                    2 * np.pi * annual_phase
                ),

                "week_cos": np.cos(
                    2 * np.pi * annual_phase
                ),

                "snap_days": calendar_row[
                    f"snap_{state}"
                ],

                "event_days": calendar_row["event_days"],

                "seasonal_lag_52": safe_lag(
                    sales,
                    53 - horizon
                )
            }

            records.append(row)

    return pd.DataFrame(records)
