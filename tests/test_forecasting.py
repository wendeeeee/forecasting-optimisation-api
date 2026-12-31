import json
import unittest
from pathlib import Path
import joblib
import numpy as np
from app.config import ARTIFACT_DIR, MODEL_FILE
from app.main import create_app
from fastapi.testclient import TestClient
from app.schemas import ForecastRow
from app.services.forecasting import validate_bundle

REFERENCE = Path(__file__).resolve().parents[1]/"examples/reference_forecasts.json"

class RealModelTests(unittest.TestCase):
    @unittest.skipUnless(REFERENCE.is_file() and (ARTIFACT_DIR/MODEL_FILE).is_file(),
                         "Generate synthetic reference and supply saved model first")
    def test_colab_prediction_parity(self):
        bundle=joblib.load(ARTIFACT_DIR/MODEL_FILE)
        validate_bundle(bundle)
        example=json.loads(REFERENCE.read_text())
        with TestClient(create_app(ARTIFACT_DIR)) as client:
            response = client.post("/forecast", json=example["request"])
            self.assertEqual(response.status_code, 200, response.text)
        forecasts = [ForecastRow.model_validate(row) for row in response.json()["forecasts"]]
        actual={(r.store_id,r.item_id,r.week_start.isoformat()):r for r in forecasts}
        self.assertEqual(len(actual),len(example["expected"]))
        for row in example["expected"]:
            a=actual[(row["store_id"],row["item_id"],row["week_start"])]
            np.testing.assert_allclose(a.predicted_mean,row["predicted_mean"],rtol=1e-8,atol=1e-8)
            self.assertEqual((a.p10,a.p50,a.p90),(row["p10"],row["p50"],row["p90"]))
