# Forecasting and Optimization API

A FastAPI service that forecasts retail demand and recommends inventory orders. The project uses a LightGBM model trained in Google Colab on a subset of the M5 dataset.

The service uses a Negative Binomial distribution to estimate demand uncertainty. It supports Newsvendor and Mixed-Integer Linear Programming (MILP) for inventory optimization.

### Demo : [Live endpoint](https://forecasting-optimisation-api.onrender.com/docs)

## Features

- Weekly demand forecasts for up to 12 weeks.
- Probabilistic forecasts with P10, P50, and P90 estimates.
- Automated feature engineering with 42 model features.
- Inventory optimization with pack size and capacity constraints.
- Historical policy evaluation.
- Automated API and model tests.

## Setup

Use Python 3.13. Place the exported model and evaluation files in the `artifacts/` directory:

- `final_forecasting_model.joblib`
- `final_model_metadata.json`
- `final_test_results.csv`
- `optimization_metadata.json`
- `policy_comparison.csv`
- `simulation_metadata.json`

Activate the virtual environment and start the API:

```bash
source .venv/bin/activate
python -m pip check
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open http://localhost:8000/docs to access the Swagger documentation.

The API loads the saved model and evaluation files at startup. Missing or incompatible files prevent the API from starting.

Do not load untrusted joblib files.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Service and model status |
| GET | `/model/info` | Model information and supported products |
| GET | `/evaluation` | Forecast and policy evaluation results |
| POST | `/forecast` | Generate probabilistic demand forecasts |
| POST | `/optimize` | Recommend inventory orders |
| POST | `/forecast-and-optimize` | Forecast demand and recommend first-week orders |

## Forecasting

The forecasting endpoint accepts:

- A supported store ID.
- A forecast start date on a Saturday.
- Between 1 and 120 supported products.
- Historical weekly sales and prices.
- Product pack sizes.
- Suspected stockout flags.
- Future calendar information, including events and SNAP days.

The API generates the 42 features required by the trained model. It returns predicted mean demand, variance, and P10, P50, and P90 forecasts.

The API rejects duplicate records, future sales records, and unknown store or product IDs. Missing historical weeks remain missing.

Provide all relevant product histories within the store department for consistent departmental sales averages. Incomplete histories can reduce forecast accuracy.

The model uses the last known selling price for future weeks.

## Inventory Optimization

The API supports two ordering policies:

- Newsvendor: the default policy, which balances excess inventory and shortage costs.
- MILP: an alternative policy that minimizes expected inventory costs under capacity constraints.

The optimization endpoint accepts current inventory, predicted demand, dispersion, selling price, pack size, and weekly order capacity.

| Parameter | Configuration |
|---|---|
| Pack sizes | 1, 6, or 12 units |
| Weekly order capacity | 0 to 10,000 units |
| Demand scenarios | 30 or 60 |
| Unit cost | 70% of selling price |
| Shortage cost | Unit margin plus 20% of selling price |
| Holding cost | 3% of unit cost |
| MILP solve limit | 5 seconds |

Capacity limits new orders, not existing inventory. Expected costs include holding and shortage costs but exclude procurement costs.

The combined endpoint forecasts up to 12 weeks but recommends orders for the first week only. Future inventory levels depend on actual demand.

## Sample Requests

Generate synthetic test requests without the original M5 dataset:

```bash
python scripts/export_reference.py --model artifacts/final_forecasting_model.joblib --out examples/reference_forecasts.json
```

The script generates:

- `reference_forecasts.json`
- `forecast_request.json`
- `combined_request.json`

Test the endpoints:

```bash
curl http://localhost:8000/health

curl -sS http://localhost:8000/forecast -H 'Content-Type: application/json' --data-binary @examples/forecast_request.json

curl -sS http://localhost:8000/optimize -H 'Content-Type: application/json' --data-binary @examples/optimize_request.json

curl -sS http://localhost:8000/forecast-and-optimize -H 'Content-Type: application/json' --data-binary @examples/combined_request.json
```

## Automated Testing

Run the tests:

```bash
python -m pytest -v
```

The tests cover:

- API endpoints and input validation.
- Forecast accuracy against reference predictions.
- Inventory capacity and pack size constraints.
- MILP optimality.
- Reproducible demand scenarios.
- Forecasting and optimization integration.

Generate the reference predictions in Google Colab to compare the API predictions with the original notebook results.

The prediction comparison test requires the saved model and reference file.

## Evaluation Results

Four inventory policies were evaluated across 360 product-store combinations over a 12-week historical simulation.

| Policy | Total Cost | Fill Rate | Cost Reduction |
|---|---:|---:|---:|
| Historical Rule | $14,798.64 | 81.88% | Baseline |
| Newsvendor | $6,545.65 | 95.78% | 55.77% |
| MILP-30 | $6,625.87 | 95.30% | 55.23% |
| MILP-60 | $6,628.00 | 95.47% | 55.21% |

Newsvendor achieved the lowest simulated cost and the highest fill rate. The API therefore uses Newsvendor as its default ordering policy.

These results represent simulated outcomes, not actual Walmart cost savings.

## Technology Stack

- Python 3.13
- FastAPI
- LightGBM
- Pandas
- NumPy
- SciPy
- Scikit-learn
- Google OR-Tools
- Joblib
- Pytest
- Docker

## Limitations

- The model uses historical data from 2016. Its accuracy on current demand remains unknown.
- Observed sales serve as an estimate of actual demand.
- Inventory costs and capacity constraints are based on assumptions.
- The selected ordering policy requires further evaluation on independent data.
- The API does not store inventory state between requests.

This project is a portfolio demonstration, not a live inventory management system.

Configure request limits and appropriate access controls before public deployment.

The repository does not include raw M5 data. Review the dataset terms before publishing model artifacts or reference outputs.
