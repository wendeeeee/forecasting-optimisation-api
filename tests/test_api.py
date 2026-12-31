import json
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
from fastapi.testclient import TestClient
from app.main import create_app
from scripts.export_reference import make_payload, reference

FEATURES = [
    "store_id","item_id","demand_class","horizon","pack_size","adi","cv_squared",
    "sales_mean_4","sales_mean_12","sales_mean_52","sales_mean_all","sales_std_12",
    "history_weeks","observed_weeks_12","zero_sales_ratio_12","weeks_since_last_sale",
    "store_department_mean","last_price","historical_avg_price","relative_price",
    "price_mean_4","price_std_4","price_change_pct","sales_lag_1","sales_lag_2",
    "sales_lag_4","sales_lag_8","sales_lag_12","sales_lag_26","sales_lag_52",
    "seasonal_lag_52","series_age_weeks","year","month","quarter","week_of_year",
    "month_sin","month_cos","week_sin","week_cos","snap_days","event_days"
]
class StandInModel:
    def predict(self, X):
        # Sensitive to several features, including cross-product history and horizon.
        assert list(X.columns) == FEATURES
        assert str(X["store_id"].dtype) == "category"
        return np.maximum(X["sales_mean_all"].fillna(0).to_numpy()
                          + X["store_department_mean"].fillna(0).to_numpy() * 0.2
                          + X["horizon"].to_numpy() * 0.1, 0)

def make_bundle():
    return {"model":StandInModel(), "features":FEATURES, "categorical_features":FEATURES[:3],
            "category_mappings":{"store_id":["CA_1"],"item_id":["FOODS_3_006","FOODS_3_007"],
                                 "demand_class":["Smooth","Intermittent","Erratic","Lumpy","No demand"]},
            "model_name":"Test stand-in","alpha":0.3110629044440755,
            "forecast_cutoff":"2016-02-27","forecast_horizon":12}

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.bundle = make_bundle()
        joblib.dump(self.bundle, root/"final_forecasting_model.joblib")
        for filename in ["final_model_metadata.json","optimization_metadata.json","simulation_metadata.json"]:
            (root/filename).write_text("{}")
        for filename in ["final_test_results.csv","policy_comparison.csv"]:
            (root/filename).write_text("metric,value\ntest,1\n")
        self.client = TestClient(create_app(root))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)
        self.payload = make_payload(self.bundle)

    def test_information_endpoints(self):
        for path in ["/","/health","/model/info","/evaluation"]:
            self.assertEqual(self.client.get(path).status_code,200)
        self.assertTrue(self.client.get("/health").json()["model_loaded"])

    def test_reference_prediction(self):
        response = self.client.post("/forecast",json=self.payload)
        self.assertEqual(response.status_code,200,response.text)
        actual = response.json()["forecasts"]
        expected = reference(self.bundle, self.payload)
        self.assertEqual(len(actual),24)
        for a,e in zip(actual,expected):
            for col in ("item_id","store_id","week_start","horizon","p10","p50","p90"):
                self.assertEqual(a[col],e[col])
            self.assertAlmostEqual(a["predicted_mean"],e["predicted_mean"])
            self.assertLessEqual(a["p10"],a["p50"])
            self.assertLessEqual(a["p50"],a["p90"])

    def test_future_history_rejected(self):
        self.payload["products"][0]["history"][0]["week_start"] = self.payload["forecast_origin"]
        self.assertEqual(self.client.post("/forecast",json=self.payload).status_code,422)

    def test_unknown_item_rejected(self):
        self.payload["products"][0]["item_id"] = "UNKNOWN"
        self.assertEqual(self.client.post("/forecast",json=self.payload).status_code,422)

    def test_short_horizon(self):
        self.payload["horizon"] = 1
        self.payload["calendar"] = self.payload["calendar"][:1]
        response = self.client.post("/forecast",json=self.payload)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(len(response.json()["forecasts"]),2)

    def test_duplicate_or_incomplete_calendar_rejected(self):
        self.payload["calendar"].pop()
        self.assertEqual(self.client.post("/forecast",json=self.payload).status_code,422)

    def test_combined_starts_only_first_week(self):
        for p in self.payload["products"]:
            p["starting_stock"] = 2
        self.payload.update(weekly_capacity=12,policy="newsvendor",n_scenarios=30)
        r=self.client.post("/forecast-and-optimize",json=self.payload)
        self.assertEqual(r.status_code,200,r.text)
        data=r.json()
        self.assertEqual(len(data["forecast"]["forecasts"]),24)
        self.assertEqual(len(data["optimization"]["recommendations"]),2)
        self.assertLessEqual(data["optimization"]["total_ordered_units"],12)

    def test_optimization_valid_and_invalid(self):
        payload=json.loads((Path(__file__).resolve().parents[1]/"examples/optimize_request.json").read_text())
        r=self.client.post("/optimize",json=payload)
        self.assertEqual(r.status_code,200,r.text)
        for row in r.json()["recommendations"]:
            self.assertEqual(row["order_quantity"] % row["pack_size"],0)
        payload["products"][0]["starting_stock"]=-1
        self.assertEqual(self.client.post("/optimize",json=payload).status_code,422)
