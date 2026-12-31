from contextlib import asynccontextmanager
from pathlib import Path
import json
import logging
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from app.config import ARTIFACT_DIR, MODEL_FILE
from app.schemas import (ForecastRequest, ForecastResponse, OptimizeRequest,
                         OrderResponse, CombinedRequest, CombinedResponse)
from app.services.forecasting import forecast, validate_bundle
from app.services.optimization import optimize

logger = logging.getLogger(__name__)

def create_app(artifact_dir: Path = ARTIFACT_DIR):
    artifact_dir = Path(artifact_dir)
    @asynccontextmanager
    async def lifespan(api):
        bundle = joblib.load(artifact_dir / MODEL_FILE)
        validate_bundle(bundle)
        api.state.bundle = bundle
        api.state.metadata = json.loads((artifact_dir / "final_model_metadata.json").read_text())
        api.state.simulation = json.loads((artifact_dir / "simulation_metadata.json").read_text())
        api.state.optimization_metadata = json.loads((artifact_dir / "optimization_metadata.json").read_text())
        api.state.evaluation = {
            "scope": "Historical test replay; not actual Walmart cost savings",
            "forecast_metrics": json.loads(pd.read_csv(artifact_dir / "final_test_results.csv").to_json(orient="records")),
            "policy_metrics": json.loads(pd.read_csv(artifact_dir / "policy_comparison.csv").to_json(orient="records"))
        }
        yield

    api = FastAPI(title="Forecasting and Optimization API", version="1.0.0",
                  description="12-week probabilistic demand forecasting and single-week inventory ordering.",
                  lifespan=lifespan)

    @api.get("/")
    def home():
        return {"service": "forecasting-optimization-api", "docs": "/docs"}

    @api.get("/health")
    def health(request: Request):
        loaded = getattr(request.app.state, "bundle", None) is not None
        if not loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")
        return {"status": "healthy", "model_loaded": True}

    @api.get("/model/info")
    def model_info(request: Request):
        bundle = request.app.state.bundle
        return {**request.app.state.metadata,
                "supported_stores": bundle["category_mappings"]["store_id"],
                "supported_items": bundle["category_mappings"]["item_id"],
                "default_policy": "newsvendor",
                "optimization_assumptions": request.app.state.optimization_metadata}

    @api.get("/evaluation")
    def evaluation(request: Request):
        return {**request.app.state.evaluation,
                "simulation_assumptions": request.app.state.simulation}

    @api.post("/forecast", response_model=ForecastResponse)
    def forecast_endpoint(payload: ForecastRequest, request: Request):
        try:
            return forecast(request.app.state.bundle, payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/optimize", response_model=OrderResponse)
    def optimize_endpoint(payload: OptimizeRequest):
        try:
            return optimize(payload)
        except ImportError as exc:
            logger.exception("MILP solver dependency missing")
            raise HTTPException(status_code=503, detail="MILP solver unavailable") from exc
        except RuntimeError as exc:
            logger.exception("Optimization failed")
            raise HTTPException(status_code=503, detail="Optimization unavailable") from exc

    @api.post("/forecast-and-optimize", response_model=CombinedResponse)
    def combined_endpoint(payload: CombinedRequest, request: Request):
        try:
            forecasts = forecast(request.app.state.bundle, payload)
            starting = {p.item_id: p.starting_stock for p in payload.products}
            # Only week 1 can use the submitted current stock; future stock is unknown.
            order_request = OptimizeRequest(
                store_id=payload.store_id, week_start=payload.forecast_origin,
                weekly_capacity=payload.weekly_capacity, policy=payload.policy,
                n_scenarios=payload.n_scenarios,
                products=[{
                    "item_id": f.item_id, "pack_size": f.pack_size,
                    "starting_stock": starting[f.item_id], "predicted_mean": f.predicted_mean,
                    "alpha": f.alpha, "sell_price": f.last_price
                } for f in forecasts.forecasts if f.horizon == 1]
            )
            return CombinedResponse(forecast=forecasts, optimization=optimize_endpoint(order_request))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return api

app = create_app()
