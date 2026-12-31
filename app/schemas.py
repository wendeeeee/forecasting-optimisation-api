from datetime import date, timedelta
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[str, Field(min_length=1, max_length=64)]
Units = Annotated[int, Field(strict=True, ge=0, le=100_000)]
Price = Annotated[float, Field(ge=0.01, le=10_000, allow_inf_nan=False)]
Mean = Annotated[float, Field(ge=0, le=100_000, allow_inf_nan=False)]
Alpha = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
Pack = Literal[1, 6, 12]
Policy = Literal["newsvendor", "milp"]

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

class WeeklySale(StrictModel):
    week_start: date
    weekly_sales: Units
    sell_price: Price
    suspected_stockout: bool

class CalendarWeek(StrictModel):
    week_start: date
    event_days: Annotated[int, Field(strict=True, ge=0, le=7)]
    snap_days: Annotated[int, Field(strict=True, ge=0, le=7)]

class ProductHistory(StrictModel):
    item_id: Identifier
    pack_size: Pack
    history: list[WeeklySale] = Field(min_length=1, max_length=520)

class ForecastRequest(StrictModel):
    store_id: Identifier
    forecast_origin: date
    horizon: int = Field(default=12, ge=1, le=12, strict=True)
    products: list[ProductHistory] = Field(min_length=1, max_length=120)
    calendar: list[CalendarWeek] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def validate_history_and_calendar(self):
        origin = self.forecast_origin
        if origin.weekday() != 5:
            raise ValueError("forecast_origin must be a Saturday")
        if origin.year > 2100:
            raise ValueError("forecast_origin must be no later than 2100")
        if len({p.item_id for p in self.products}) != len(self.products):
            raise ValueError("item_id must be unique within the store")
        expected = {origin + timedelta(weeks=i) for i in range(self.horizon)}
        actual = [row.week_start for row in self.calendar]
        if len(actual) != self.horizon or set(actual) != expected:
            raise ValueError("calendar must contain each forecast week exactly once")
        for p in self.products:
            dates = [row.week_start for row in p.history]
            if len(set(dates)) != len(dates):
                raise ValueError(f"Duplicate history weeks for {p.item_id}")
            if any(d.weekday() != 5 or d >= origin or (origin-d).days > 520*7 for d in dates):
                raise ValueError("History must use Saturdays in the 520 weeks before forecast_origin")
        return self

class OrderProduct(StrictModel):
    item_id: Identifier
    pack_size: Pack
    starting_stock: Units
    predicted_mean: Mean
    alpha: Alpha
    sell_price: Price

class OptimizeRequest(StrictModel):
    store_id: Identifier
    week_start: date
    weekly_capacity: int = Field(ge=0, le=10_000, strict=True)
    policy: Policy = "newsvendor"
    n_scenarios: Literal[30, 60] = 30
    products: list[OrderProduct] = Field(min_length=1, max_length=120)

    @model_validator(mode="after")
    def validate_products(self):
        if self.week_start.weekday() != 5:
            raise ValueError("week_start must be a Saturday")
        if len({p.item_id for p in self.products}) != len(self.products):
            raise ValueError("item_id must be unique within the store")
        return self

class CombinedProduct(ProductHistory):
    starting_stock: Units

class CombinedRequest(ForecastRequest):
    products: list[CombinedProduct] = Field(min_length=1, max_length=120)
    weekly_capacity: int = Field(ge=0, le=10_000, strict=True)
    policy: Policy = "newsvendor"
    n_scenarios: Literal[30, 60] = 30

class ForecastRow(StrictModel):
    store_id: str
    item_id: str
    week_start: date
    horizon: int
    demand_class: str
    pack_size: int
    last_price: float
    predicted_mean: float
    predicted_variance: float
    alpha: float
    p10: int
    p50: int
    p90: int

class ForecastResponse(StrictModel):
    model_name: str
    forecast_origin: date
    forecasts: list[ForecastRow]

class OrderRow(StrictModel):
    item_id: str
    starting_stock: int
    pack_size: int
    predicted_mean: float
    critical_ratio: float
    newsvendor_target_stock: int
    order_quantity: int
    available_stock: int
    expected_holding_cost: float
    expected_shortage_cost: float
    expected_total_cost: float
    expected_shortage_units: float
    expected_leftover_units: float

class OrderResponse(StrictModel):
    store_id: str
    week_start: date
    policy: Policy
    n_scenarios: int
    solver_status: str
    solver: str | None
    mip_gap_pct: float | None
    runtime_seconds: float
    weekly_capacity: int
    total_ordered_units: int
    expected_total_cost: float
    recommendations: list[OrderRow]

class CombinedResponse(StrictModel):
    forecast: ForecastResponse
    optimization: OrderResponse
