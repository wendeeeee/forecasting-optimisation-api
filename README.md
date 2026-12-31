# Forecasting and Optimization API

A FastAPI service for probabilistic retail demand forecasting and inventory order recommendations. The model was developed in Google Colab using a subset of the M5 data. This service reuses the notebook's origin-based features and fitted Negative Binomial distribution, with the Newsvendor and stochastic MILP ordering policies from the final simulation.

## Setup

Use the Python 3.13 virtual environment created in WSL. The source archive does not contain the trained model or any raw M5 data. Keep the six exported files in `artifacts/`:

- final_forecasting_model.joblib
- final_model_metadata.json
- final_test_results.csv
- optimization_metadata.json
- policy_comparison.csv
- simulation_metadata.json

From the project directory:

```bash
source .venv/bin/activate
python -m pip check
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open http://localhost:8000/docs for Swagger UI. The API loads the trusted local model and evaluation files once at startup. Missing or incompatible artifacts prevent startup. Do not load untrusted joblib files.

## Endpoints

| Method | Path | Function |
|---|---|---|
| GET | / | Service information |
| GET | /health | Model readiness |
| GET | /model/info | Saved metadata, supported store and item IDs |
| GET | /evaluation | Historical forecast and simulation metrics |
| POST | /forecast | 1 to 12 weekly mean forecasts and P10/P50/P90 |
| POST | /optimize | One store-week order recommendation |
| POST | /forecast-and-optimize | Forecast all requested weeks, recommend orders for week 1 only |

## Request data

Forecast requests supply a single supported store, a forecast origin on a Saturday, 1–120 known products, each product's pack size and available weekly sales history, and the calendar for the requested weeks (event days and SNAP days for that store). History must strictly precede the origin; duplicates and future observations are rejected. Missing intervening weeks remain missing. Suspected stockout flags must be supplied by the caller; they are not inferred by the API. Price forecasts assume last known price, as in the notebook. The fitted model receives exactly 42 features with the original categorical mappings.

Supply all relevant product histories within the store's department to reproduce the training definition of store_department_mean. A request with only a subset computes that average over the provided subset and may differ from forecasts made with the full panel. Short or incomplete histories can also reduce accuracy. Unknown stores/items are rejected for forecasting. The independent optimization endpoint can accept any product IDs because it uses user-supplied forecast parameters rather than the LightGBM model.

Optimization accepts current stock, mean demand and dispersion, pack size (1, 6, 12), last known price and total weekly order capacity (0–10,000 units). It computes the notebook's assumed unit cost (70% of price), shortage penalty (margin plus 20% of price), and holding cost (3% of unit cost). Capacity limits new ordered units, not all inventory on hand. Expected costs are computed on 30 or 60 independent demand scenarios and exclude procurement costs. MILP uses the executed Milestone 8 solver formulation, a 5-second solve limit and a feasible fallback; inspect solver_status and mip_gap_pct. The combined endpoint only recommends first-week orders because later starting stock is unknown.

## Generate synthetic test requests

The included script uses the original notebook functions and your trained model to generate two synthetic product histories and calendar inputs. It does not need the M5 dataset.

```bash
python scripts/export_reference.py --model artifacts/final_forecasting_model.joblib --out examples/reference_forecasts.json
```

It creates reference_forecasts.json, forecast_request.json and combined_request.json in examples/. For independent cross-environment parity, run this same script in Colab against the original saved model and copy the resulting reference_forecasts.json over the local version.

```bash
curl http://localhost:8000/health
curl -sS http://localhost:8000/forecast -H 'Content-Type: application/json' --data-binary @examples/forecast_request.json
curl -sS http://localhost:8000/optimize -H 'Content-Type: application/json' --data-binary @examples/optimize_request.json
curl -sS http://localhost:8000/forecast-and-optimize -H 'Content-Type: application/json' --data-binary @examples/combined_request.json
```

## Automated tests

```bash
python -m pytest -v
```

The API contract tests use a deterministic stand-in for LightGBM. The solver tests check pack/capacity constraints and compare MILP with a brute-force solution on a tiny instance. The real model parity test calls /forecast with the separately exported synthetic reference and checks the exact quantiles and numerical agreement of the predicted means. It is skipped without the saved model/reference. Colab parity is not confirmed until that test passes with the Colab reference.

## Evaluation

On a 12-week historical replay, the Newsvendor policy produced the lowest simulated cost ($6,545.65) and a 95.78% fill rate, compared with $14,798.64 and 81.88% for the historical rule. MILP-30 had a simulated cost of $6,625.87. The 55.77% simulated reduction in cost is not an actual Walmart saving. The frozen 2016 model and assumptions have not been validated for present-day demand. The default policy was selected retrospectively and needs independent evaluation.

## Deployment notes

This is a portfolio demonstration, not a live inventory management system. The API is stateless. Clients provide history, calendar, capacity and stock. Before publicly exposing the API, configure request-body and concurrency/rate limits in front of the service, and decide whether authentication is required. Pin the final dependency versions (including OR-Tools) after the tests pass. Docker and hosting are the next milestone. Do not commit raw M5 data; check data terms before publishing model artifacts and reference outputs.
