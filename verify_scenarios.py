"""Регрессионные проверки практической модели и физического календаря закупок."""
import json
from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np

from named_scenarios import financials, october_cycle, solve_plan, source_scenario
from procurement import calendar, lot_size, physical_usage, validate_inputs
from solve_bakery import load_inputs

ROOT = Path(__file__).resolve().parent


class ScenarioChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_inputs(ROOT/"data/bakery-inputs.xlsx")
        cls.quotes = json.loads((ROOT/"data/wholesale.json").read_text())
        cls.cycle = october_cycle(cls.data,cls.quotes)
        cls.pack = lot_size(cls.quotes["rows"][1])

    def test_current_input_and_price_mismatch(self):
        validate_inputs(self.data,self.quotes)
        changed = deepcopy(self.data)
        changed["resources"][3,2] += 1
        with self.assertRaisesRegex(ValueError,"масло"):
            validate_inputs(changed,self.quotes)

    def test_physical_units_do_not_move_with_price(self):
        mix = np.array([[0,0,1,0,0,0]]*3,dtype=float)
        need = physical_usage(self.data,self.quotes,mix)
        self.assertAlmostEqual(need[0,11],.003)
        changed = deepcopy(self.quotes)
        changed["rows"][11]["model_unit_price_rub"] *= 2
        changed["rows"][11]["minimum_order_rub"] *= 2
        np.testing.assert_allclose(physical_usage(self.data,changed,mix),need)
        self.assertEqual(lot_size(changed["rows"][11]),1)
        # Собственная согласованная ценовая таблица должна проходить проверку.
        data = deepcopy(self.data)
        data["process"][9] *= 2
        validate_inputs(data,changed)

    def test_solutions_and_deliveries(self):
        cases = [(.9,1,652,328221.64,318594.34,[25222.47,20097.12,30068.17]),
                 (1,1,626,306702.22,299542.93,[25222.47,20097.12,23480.67]),
                 (.9,.9,614,295959.81,289495.97,[25222.47,20299.62,20563.55])]
        for speed,labour,boxes,economic,cash,orders in cases:
            with self.subTest(speed=speed,labour=labour):
                data = source_scenario(self.data,speed,self.cycle,labour_factor=labour)
                plan = solve_plan(data,self.pack)
                self.assertAlmostEqual(plan["boxes"],boxes)
                self.assertAlmostEqual(plan["economic"],economic,places=2)
                self.assertTrue(plan["solver"]["success"])
                self.assertEqual(plan["solver"]["mip_gap"],0)
                raw = calendar(data,self.quotes,plan)
                self.assertTrue(raw["feasible"])
                self.assertAlmostEqual(financials(data,plan,raw)["cash_all_ingredients"],cash,places=2)
                np.testing.assert_allclose([r[1] for r in raw["delivery"]],orders,atol=.005)
                for _,_,_,opening,used,_,bought,closing,_ in raw["orders"]:
                    self.assertGreaterEqual(closing,-1e-7)
                    self.assertAlmostEqual(opening+bought-used,closing)
                if labour==.9:
                    self.assertFalse(raw["baseline_delivery"][1][1] >= 20000)
                    self.assertAlmostEqual(raw["baseline_delivery"][1][1]+5400,19107.12)

    def test_general_calendar_and_unreachable_order_minimum(self):
        data = source_scenario(self.data,.9,self.cycle)
        plan = solve_plan(data,self.pack)
        for threshold,possible in [(23000,True),(100000,False)]:
            quotes = deepcopy(self.quotes)
            quotes["terms"]["minimum_for_delivery_rub"] = threshold
            raw = calendar(data,quotes,plan)
            self.assertIs(raw["feasible"],possible)
            self.assertAlmostEqual(raw["ingredient_cash"],75387.76,places=2)
            self.assertEqual(all(r[3]<1e-7 for r in raw["delivery"]),possible)


if __name__ == "__main__":
    unittest.main()
