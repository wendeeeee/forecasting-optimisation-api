import importlib.util
import itertools
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from app.schemas import OptimizeRequest
from app.services.optimization import optimize, generate_demand_scenarios, calculate_scenario_cost, milp_policy

class OptimizationTests(unittest.TestCase):
    def setUp(self):
        self.raw=json.loads((Path(__file__).resolve().parents[1]/"examples/optimize_request.json").read_text())

    def test_zero_capacity_and_pack_constraints(self):
        for cap in [0,12,48]:
            self.raw["weekly_capacity"]=cap
            out=optimize(OptimizeRequest.model_validate(self.raw))
            self.assertLessEqual(out.total_ordered_units,cap)
            for r in out.recommendations:
                self.assertGreaterEqual(r.order_quantity,0)
                self.assertEqual(r.order_quantity%r.pack_size,0)
                self.assertAlmostEqual(r.expected_total_cost,r.expected_holding_cost+r.expected_shortage_cost)

    def test_reproducible_scenarios(self):
        group=pd.DataFrame({"predicted_mean":[10.,15.],"alpha":[0.,.3]})
        a=generate_demand_scenarios(group,30,42)
        b=generate_demand_scenarios(group,60,42)
        np.testing.assert_array_equal(a,b[:,:30])

    @unittest.skipUnless(importlib.util.find_spec("ortools"),"OR-Tools not installed")
    def test_milp_with_brute_force(self):
        group=pd.DataFrame({"predicted_mean":[8.,12.],"alpha":[.3,.3],"pack_size":[2,3],
                            "weekly_capacity":[9,9],"holding_cost":[.1,.1],
                            "shortage_cost":[1.,1.],"critical_ratio":[1/1.1,1/1.1]})
        stock=np.array([0,2])
        scenarios=generate_demand_scenarios(group,30,42)
        result=milp_policy(group,stock,scenarios)
        self.assertEqual(result["status"],"OPTIMAL")
        score=lambda orders: calculate_scenario_cost(group,stock,np.array(orders),scenarios)["total_cost"].sum()
        optimum=min(score([a,b]) for a,b in itertools.product(range(0,10,2),range(0,10,3)) if a+b<=9)
        self.assertAlmostEqual(score(result["orders"]),optimum,places=6)

    @unittest.skipUnless(importlib.util.find_spec("ortools"),"OR-Tools not installed")
    def test_milp_response(self):
        self.raw["policy"]="milp"
        out=optimize(OptimizeRequest.model_validate(self.raw))
        self.assertIn(out.solver_status,["OPTIMAL","FEASIBLE"])
        self.assertLessEqual(out.total_ordered_units,48)
