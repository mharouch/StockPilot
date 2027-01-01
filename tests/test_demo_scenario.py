from datetime import date, datetime, timedelta
import unittest

import pandas as pd

from src.stockpilot.demo_scenario import (
    DEMO_ORIGIN,
    STOCK_PROFILES,
    generate_demo_scenario,
    initialize_demo_simulation,
)
from src.stockpilot.stock_simulator import simulate_until


class TestDemoScenario(unittest.TestCase):
    def _build_canonical_sales(
        self,
        stores: list[str] | None = None,
        items: list[str] | None = None,
        num_history_days: int = 10,
        num_future_days: int = 5,
        future_multiplier: int = 1,
    ) -> pd.DataFrame:
        stores = stores or ["STORE-03", "STORE-01", "STORE-02"]
        items = items or [
            "ITEM-006",
            "ITEM-002",
            "ITEM-001",
            "ITEM-005",
            "ITEM-003",
            "ITEM-004",
        ]
        start = date(2017, 10, 1)
        rows = []

        for store_idx, store_id in enumerate(stores, start=1):
            for item_idx, item_id in enumerate(items, start=1):
                base_units = 5 + store_idx * 2 + item_idx
                for offset in range(num_history_days, 0, -1):
                    day = start - timedelta(days=offset)
                    rows.append(
                        {
                            "sales_date": day.isoformat(),
                            "store_external_id": store_id,
                            "item_external_id": item_id,
                            "units_sold": base_units + (offset % 3),
                            "origin": "kaggle",
                        }
                    )
                for offset in range(num_future_days):
                    day = start + timedelta(days=offset)
                    rows.append(
                        {
                            "sales_date": day.isoformat(),
                            "store_external_id": store_id,
                            "item_external_id": item_id,
                            "units_sold": base_units * future_multiplier,
                            "origin": "kaggle",
                        }
                    )

        return pd.DataFrame(rows)

    def test_generation_is_deterministic_and_selects_sorted_default_scope(self):
        sales = self._build_canonical_sales()

        scenario_a = generate_demo_scenario(sales, scenario_id="demo-1", seed=42)
        scenario_b = generate_demo_scenario(sales, scenario_id="demo-1", seed=42)
        scenario_other_seed = generate_demo_scenario(
            sales, scenario_id="demo-1", seed=99
        )

        self.assertEqual(scenario_a, scenario_b)
        self.assertNotEqual(scenario_a.sku_policies, scenario_other_seed.sku_policies)

        self.assertEqual(len(scenario_a.sku_policies), 10)
        selected_stores = sorted(
            {policy.store_external_id for policy in scenario_a.sku_policies}
        )
        selected_items = sorted(
            {policy.item_external_id for policy in scenario_a.sku_policies}
        )
        self.assertEqual(selected_stores, ["STORE-01", "STORE-02"])
        self.assertEqual(
            selected_items,
            ["ITEM-001", "ITEM-002", "ITEM-003", "ITEM-004", "ITEM-005"],
        )

    def test_simulated_tags_profiles_and_supplier_consistency(self):
        sales = self._build_canonical_sales()
        scenario = generate_demo_scenario(sales, scenario_id="demo-tags", seed=7)

        self.assertTrue(scenario.is_simulated)
        self.assertEqual(scenario.origin, DEMO_ORIGIN)
        self.assertGreaterEqual(len(scenario.suppliers), 1)

        suppliers_by_id = {supplier.supplier_id: supplier for supplier in scenario.suppliers}
        for supplier in scenario.suppliers:
            self.assertTrue(supplier.is_simulated)
            self.assertEqual(supplier.origin, DEMO_ORIGIN)
            self.assertGreater(supplier.lead_time_days, 0)
            self.assertGreater(supplier.review_period_days, 0)

        observed_profiles = set()
        for policy in scenario.sku_policies:
            self.assertTrue(policy.is_simulated)
            self.assertEqual(policy.origin, DEMO_ORIGIN)
            self.assertIn(policy.stock_profile, STOCK_PROFILES)
            observed_profiles.add(policy.stock_profile)

            supplier = suppliers_by_id[policy.supplier_id]
            self.assertEqual(policy.lead_time_days, supplier.lead_time_days)
            self.assertEqual(policy.review_period_days, supplier.review_period_days)
            self.assertGreater(policy.order_multiple, 0)
            self.assertGreaterEqual(policy.min_order_qty, policy.order_multiple)
            self.assertEqual(policy.min_order_qty % policy.order_multiple, 0)
            self.assertGreaterEqual(policy.safety_stock, 0)
            self.assertGreaterEqual(policy.initial_stock, 0)

        self.assertEqual(observed_profiles, set(STOCK_PROFILES))

    def test_calibration_has_no_future_leakage(self):
        baseline_sales = self._build_canonical_sales(future_multiplier=1)
        distorted_future_sales = self._build_canonical_sales(future_multiplier=100)

        scenario_base = generate_demo_scenario(
            baseline_sales,
            scenario_id="demo-leakage",
            seed=42,
            start_date=date(2017, 10, 1),
        )
        scenario_distorted = generate_demo_scenario(
            distorted_future_sales,
            scenario_id="demo-leakage",
            seed=42,
            start_date=date(2017, 10, 1),
        )

        self.assertEqual(scenario_base, scenario_distorted)

    def test_handles_single_pre_start_observation_without_nan_safety_stock(self):
        single_obs_sales = pd.DataFrame(
            {
                "sales_date": ["2017-09-30", "2017-10-01"],
                "store_external_id": ["STORE-01", "STORE-01"],
                "item_external_id": ["ITEM-001", "ITEM-001"],
                "units_sold": [12, 15],
                "origin": ["kaggle", "kaggle"],
            }
        )

        scenario = generate_demo_scenario(
            single_obs_sales,
            scenario_id="demo-short-history",
            seed=11,
            start_date=date(2017, 10, 1),
            store_count=1,
            item_count=1,
        )

        policy = scenario.sku_policies[0]
        self.assertIsInstance(policy.safety_stock, int)
        self.assertGreaterEqual(policy.safety_stock, 1)
        self.assertIsInstance(policy.initial_stock, int)
        self.assertGreaterEqual(policy.initial_stock, 0)

    def test_supports_explicit_store_and_item_ids_and_initializes_simulation(self):
        sales = self._build_canonical_sales()
        scenario = generate_demo_scenario(
            sales,
            scenario_id="demo-custom",
            seed=123,
            store_ids=["STORE-03"],
            item_ids=["ITEM-006", "ITEM-002"],
        )

        self.assertEqual(len(scenario.sku_policies), 2)
        self.assertEqual(
            [(p.store_external_id, p.item_external_id) for p in scenario.sku_policies],
            [("STORE-03", "ITEM-002"), ("STORE-03", "ITEM-006")],
        )

        state = initialize_demo_simulation(scenario)
        results = simulate_until(state, sales, end_date=date(2017, 10, 3))

        self.assertEqual(len(results), 3)
        self.assertEqual(state.last_simulated_date, date(2017, 10, 3))
        for result in results:
            for event in result.events:
                self.assertGreaterEqual(event.ending_stock, 0)

    def test_rejects_invalid_inputs_and_raw_kaggle_data(self):
        sales = self._build_canonical_sales()

        with self.assertRaises(ValueError):
            generate_demo_scenario(sales, start_date=datetime(2017, 10, 1))

        # No rows strictly before 2017-09-01
        with self.assertRaises(ValueError):
            generate_demo_scenario(sales, start_date=date(2017, 9, 1))

        with self.assertRaises(ValueError):
            generate_demo_scenario(sales, store_count=0)

        with self.assertRaises(ValueError):
            generate_demo_scenario(sales, store_ids=["STORE-99"])

        with self.assertRaises(ValueError):
            generate_demo_scenario(sales, store_ids=["STORE-01", "STORE-01"])

        with self.assertRaises(ValueError):
            generate_demo_scenario(sales, seed=True)

        raw_kaggle = pd.DataFrame(
            {"date": ["2017-09-30"], "store": [1], "item": [1], "sales": [10]}
        )
        with self.assertRaises(ValueError):
            generate_demo_scenario(raw_kaggle, store_count=1, item_count=1)
