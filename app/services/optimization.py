import heapq
import time
import zlib
import numpy as np
import pandas as pd
from .distributions import forecast_ppf, forecast_cdf

TIME_LIMIT_MS = 5000
SEED = 42

def validate_policy_inputs(group, starting_stock):
    packs = group["pack_size"].to_numpy(dtype=int)
    capacity_values = group["weekly_capacity"].unique()
    assert len(capacity_values) == 1
    capacity = int(capacity_values[0])
    stock = np.asarray(starting_stock, dtype=float)
    assert stock.shape == (len(group),)
    assert np.isfinite(stock).all()
    assert (stock >= 0).all()
    assert np.allclose(stock, np.round(stock))
    assert (packs > 0).all()
    assert capacity >= 0
    return packs, capacity, stock.astype(int)

def newsvendor_policy(group, starting_stock):
    packs, capacity, stock = validate_policy_inputs(group, starting_stock)
    means = group["predicted_mean"].to_numpy()
    alphas = group["alpha"].to_numpy()
    critical_ratios = group["critical_ratio"].to_numpy()
    holding = group["holding_cost"].to_numpy()
    shortage = group["shortage_cost"].to_numpy()

    target_stock = forecast_ppf(critical_ratios, means, alphas)
    assert np.isfinite(target_stock).all()
    target_stock = target_stock.astype(int)
    required_units = np.maximum(target_stock - stock, 0)

    unconstrained_packs = np.ceil(required_units / packs).astype(int)
    unconstrained_orders = unconstrained_packs * packs
    ordered_packs = np.minimum(unconstrained_packs, capacity // packs)
    total_order = int(np.sum(ordered_packs * packs))

    if total_order > capacity:
        removal_scores = {}
        heap = []
        for i in range(len(group)):
            count = ordered_packs[i]
            if count == 0:
                continue
            inventory_positions = stock[i] + np.arange(count * packs[i])
            cdf_values = forecast_cdf(inventory_positions, means[i], alphas[i])
            unit_benefit = shortage[i] - (shortage[i] + holding[i]) * cdf_values
            scores = unit_benefit.reshape(count, packs[i]).mean(axis=1)
            removal_scores[i] = scores
            heapq.heappush(heap, (scores[count - 1], i))

        while total_order > capacity:
            _, i = heapq.heappop(heap)
            ordered_packs[i] -= 1
            total_order -= packs[i]
            if ordered_packs[i] > 0:
                next_score = removal_scores[i][ordered_packs[i] - 1]
                heapq.heappush(heap, (next_score, i))

    orders = ordered_packs * packs
    return {
        "target_stock": target_stock,
        "unconstrained_orders": unconstrained_orders,
        "orders": orders
    }

def milp_policy(group, starting_stock, scenarios, hint_orders=None, time_limit_ms=TIME_LIMIT_MS):
    packs, capacity, stock = validate_policy_inputs(group, starting_stock)
    scenarios = np.asarray(scenarios, dtype=int)
    n_products = len(group)
    holding = group["holding_cost"].to_numpy()
    shortage = group["shortage_cost"].to_numpy()

    from ortools.linear_solver import pywraplp
    solver_name = "SCIP"
    solver = pywraplp.Solver.CreateSolver(solver_name)
    if solver is None:
        solver_name = "CBC"
        solver = pywraplp.Solver.CreateSolver(solver_name)
    if solver is None:
        raise RuntimeError("Neither SCIP nor CBC is available.")

    solver.SetTimeLimit(int(time_limit_ms))
    max_required = np.maximum(scenarios.max(axis=1) - stock, 0)
    max_packs = np.minimum(np.ceil(max_required / packs).astype(int), capacity // packs)

    pack_variables = []
    cost_variables = []

    for i in range(n_products):
        pack_var = solver.IntVar(0, int(max_packs[i]), f"packs_{i}")
        cost_var = solver.NumVar(0, solver.infinity(), f"expected_cost_{i}")
        pack_variables.append(pack_var)
        cost_variables.append(cost_var)

        net_demand = scenarios[i] - stock[i]
        maximum_order = max_packs[i] * packs[i]
        breakpoints = np.unique(np.concatenate([[0], net_demand[(net_demand > 0) & (net_demand <= maximum_order)]]))

        for breakpoint in breakpoints:
            available = stock[i] + breakpoint
            cost_at_breakpoint = np.mean(
                holding[i] * np.maximum(available - scenarios[i], 0) +
                shortage[i] * np.maximum(scenarios[i] - available, 0)
            )
            fraction_satisfied = (scenarios[i] <= available).mean()
            slope = holding[i] * fraction_satisfied - shortage[i] * (1 - fraction_satisfied)
            intercept = cost_at_breakpoint - slope * breakpoint
            solver.Add(cost_var >= float(intercept) + float(slope * packs[i]) * pack_var)

    solver.Add(solver.Sum([int(packs[i]) * pack_variables[i] for i in range(n_products)]) <= capacity)
    objective = solver.Objective()
    for variable in cost_variables:
        objective.SetCoefficient(variable, 1)
    objective.SetMinimization()

    if hint_orders is None:
        hint_orders = newsvendor_policy(group, stock)["orders"]
    hint_packs = np.minimum(np.asarray(hint_orders) // packs, max_packs)
    feasible_hint_orders = hint_packs * packs

    # Solve
    started = time.perf_counter()
    status = solver.Solve()
    solve_seconds = time.perf_counter() - started

    if status in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
        status_name = "OPTIMAL" if status == pywraplp.Solver.OPTIMAL else "FEASIBLE"
        optimized_packs = np.array([int(round(variable.solution_value())) for variable in pack_variables])
        orders = optimized_packs * packs
        objective_value = objective.Value()
        best_bound = objective.BestBound()
        mip_gap_pct = 100 * max(0, objective_value - best_bound) / max(abs(objective_value), 1e-9)
    else:
        status_name = f"FALLBACK_{status}"
        orders = feasible_hint_orders
        mip_gap_pct = np.nan

    return {
        "orders": orders,
        "status": status_name,
        "solver": solver_name,
        "solve_seconds": solve_seconds,
        "mip_gap_pct": mip_gap_pct
    }

def calculate_scenario_cost(group, starting_stock, orders, scenarios):
    stock = np.asarray(starting_stock)
    orders = np.asarray(orders)
    available = (stock + orders)[:, None]
    leftover = np.maximum(available - scenarios, 0)
    unmet_demand = np.maximum(scenarios - available, 0)
    holding = group["holding_cost"].to_numpy()[:, None]
    shortage = group["shortage_cost"].to_numpy()[:, None]
    expected_holding_cost = (leftover * holding).mean(axis=1)
    expected_shortage_cost = (unmet_demand * shortage).mean(axis=1)
    return {
        "holding_cost": expected_holding_cost,
        "shortage_cost": expected_shortage_cost,
        "total_cost": expected_holding_cost + expected_shortage_cost,
        "leftover_units": leftover.mean(axis=1),
        "shortage_units": unmet_demand.mean(axis=1)
    }

def store_week_seed(store_id, week_start):
    key = f"{store_id}|{pd.Timestamp(week_start).date()}"
    return (SEED + zlib.crc32(key.encode())) % (2 ** 32)

def generate_demand_scenarios(group, n_scenarios, seed):
    rng = np.random.default_rng(seed)
    means = group["predicted_mean"].to_numpy(dtype=float)
    alphas = group["alpha"].to_numpy(dtype=float)
    uniforms = rng.random((n_scenarios, len(group)))
    uniforms = np.clip(uniforms, 1e-12, 1 - 1e-12)
    demand = forecast_ppf(uniforms, means[None, :], alphas[None, :])
    return demand.astype(int).T

def optimize(request):
    """Apply identical cost assumptions and stable item ordering."""
    from app.schemas import OrderResponse
    started = time.perf_counter()
    group = pd.DataFrame([p.model_dump() for p in request.products]).sort_values("item_id").reset_index(drop=True)
    group["weekly_capacity"] = request.weekly_capacity
    group["unit_cost"] = group["sell_price"] * 0.70
    group["unit_margin"] = group["sell_price"] - group["unit_cost"]
    group["shortage_cost"] = group["unit_margin"] + 0.20 * group["sell_price"]
    group["holding_cost"] = 0.03 * group["unit_cost"]
    group["critical_ratio"] = group["shortage_cost"] / (group["shortage_cost"] + group["holding_cost"])
    stock = group["starting_stock"].to_numpy(dtype=int)
    scenarios = generate_demand_scenarios(group, request.n_scenarios,
                                          store_week_seed(request.store_id, request.week_start))
    nv = newsvendor_policy(group, stock)
    if request.policy == "milp":
        result = milp_policy(group, stock, scenarios, hint_orders=nv["orders"])
        orders = result["orders"]
        status, solver = result["status"], result["solver"]
        gap = float(result["mip_gap_pct"])
        gap = gap if np.isfinite(gap) else None
    else:
        orders, status, solver, gap = nv["orders"], "HEURISTIC", None, None
    if (orders < 0).any() or (orders % group["pack_size"].to_numpy()).any() or orders.sum() > request.weekly_capacity:
        raise RuntimeError("Order constraint violation")
    costs = calculate_scenario_cost(group, stock, orders, scenarios)
    rows = []
    for i, product in enumerate(group.itertuples(index=False)):
        rows.append({
            "item_id": product.item_id, "starting_stock": int(stock[i]),
            "pack_size": int(product.pack_size), "predicted_mean": float(product.predicted_mean),
            "critical_ratio": float(product.critical_ratio),
            "newsvendor_target_stock": int(nv["target_stock"][i]),
            "order_quantity": int(orders[i]), "available_stock": int(stock[i]+orders[i]),
            "expected_holding_cost": float(costs["holding_cost"][i]),
            "expected_shortage_cost": float(costs["shortage_cost"][i]),
            "expected_total_cost": float(costs["total_cost"][i]),
            "expected_shortage_units": float(costs["shortage_units"][i]),
            "expected_leftover_units": float(costs["leftover_units"][i])
        })
    return OrderResponse(store_id=request.store_id, week_start=request.week_start,
                         policy=request.policy, n_scenarios=request.n_scenarios,
                         solver_status=status, solver=solver, mip_gap_pct=gap,
                         runtime_seconds=time.perf_counter()-started,
                         weekly_capacity=request.weekly_capacity,
                         total_ordered_units=int(orders.sum()),
                         expected_total_cost=float(costs["total_cost"].sum()),
                         recommendations=rows)
