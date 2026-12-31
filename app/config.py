from pathlib import Path
import os

ARTIFACT_DIR = Path(os.environ.get(
    "ARTIFACT_DIR", Path(__file__).resolve().parents[1] / "artifacts"
))
MODEL_FILE = "final_forecasting_model.joblib"
