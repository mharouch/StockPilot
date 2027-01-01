from datetime import date, datetime, timezone
import unittest
from unittest.mock import patch

import pandas as pd

from src.stockpilot.canonical_sales import validate_canonical_sales
from src.stockpilot.stock_simulator import (
    ScheduledReceipt,
    filter_sales_history_as_of,
    initialize_simulation_state,
    schedule_receipt,
    simulate_day,
    simulate_until,
)


class TestFilterSalesHistoryAsOf(unittest.TestCase):
    def _build_canonical_sales(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "sales_date": ["2017-09-29", "2017-09-30", "2017-10-01", "2017-10-02"],
                "store_external_id": ["STORE-01"] * 4,
                "item_external_id": ["ITEM-001"] * 4,
                "units_sold": [10, 12, 15, 20],
                "origin": ["kaggle"] * 4,
            }
        )

    def test_excludes_as_of_date_and_future_by_default(self):
        sales = self._build_canonical_sales()
        original = sales.copy()

        history = filter_sales_history_as_of(sales, as_of_date=date(2017, 10, 1))

        pd.testing.assert_frame_equal(sales, original)
        self.assertEqual(
            history["sales_date"].tolist(),
            [pd.Timestamp("2017-09-29"), pd.Timestamp("2017-09-30")],
        )

    def test_can_include_as_of_date_while_excluding_future(self):
        sales = self._build_canonical_sales()

        history = filter_sales_history_as_of(
            sales,
            as_of_date=date(2017, 10, 1),
            include_as_of_date=True,
        )

        self.assertEqual(
            history["sales_date"].tolist(),
            [
                pd.Timestamp("2017-09-29"),
                pd.Timestamp("2017-09-30"),
                pd.Timestamp("2017-10-01"),
            ],
        )

    def test_rejects_datetime_and_raw_kaggle_columns(self):
        sales = self._build_canonical_sales()
        for bad_date in (
            datetime(2017, 10, 1),
            datetime(2017, 10, 1, tzinfo=timezone.utc),
            pd.Timestamp("2017-10-01"),
            "2017-10-01",
        ):
            with self.subTest(bad_date=bad_date):
                with self.assertRaises(ValueError):
                    filter_sales_history_as_of(sales, as_of_date=bad_date)

        raw_kaggle = pd.DataFrame(
            {"date": ["2017-09-30"], "store": [1], "item": [1], "sales": [10]}
        )
        with self.assertRaises(ValueError):
            filter_sales_history_as_of(raw_kaggle, as_of_date=date(2017, 10, 1))


class TestStockSimulator(unittest.TestCase):
    def _build_sales(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "sales_date": [
                    "2017-10-01",
                    "2017-10-01",
                    "2017-10-02",
                    "2017-10-03",
                ],
                "store_external_id": [
                    "STORE-01",
                    "STORE-01",
                    "STORE-01",
                    "STORE-01",
                ],
                "item_external_id": [
                    "ITEM-001",
                    "ITEM-002",
                    "ITEM-001",
                    "ITEM-001",
                ],
                "units_sold": [12, 0, 8, 5],
                "origin": ["kaggle"] * 4,
            }
        )

    def test_applies_same_day_receipt_before_demand_and_holds_next_day_receipt(self):
        sales = self._build_sales()
        day1_receipt = ScheduledReceipt(
            receipt_id="REC-001",
            store_external_id="STORE-01",
            item_external_id="ITEM-001",
            expected_date=date(2017, 10, 1),
            quantity=10,
        )
        day2_receipt = ScheduledReceipt(
            receipt_id="REC-002",
            store_external_id="STORE-01",
            item_external_id="ITEM-001",
            expected_date=date(2017, 10, 2),
            quantity=6,
        )
        state = initialize_simulation_state(
            scenario_id="sim-test",
            start_date=date(2017, 10, 1),
            initial_stock={("STORE-01", "ITEM-001"): 5, ("STORE-01", "ITEM-002"): 4},
            pending_receipts=[day1_receipt, day2_receipt],
        )

        day1 = simulate_day(state, sales, as_of_date=date(2017, 10, 1))

        self.assertEqual(day1.applied_receipts, (day1_receipt,))
        self.assertEqual(state.pending_receipts, [day2_receipt])

        event_item1 = day1.events[0]
        self.assertEqual(event_item1.opening_stock, 5)
        self.assertEqual(event_item1.received_units, 10)
        self.assertEqual(event_item1.available_stock, 15)
        self.assertEqual(event_item1.demand_units, 12)
        self.assertTrue(event_item1.demand_observed)
        self.assertEqual(event_item1.fulfilled_units, 12)
        self.assertEqual(event_item1.unfulfilled_units, 0)
        self.assertEqual(event_item1.ending_stock, 3)
        self.assertFalse(event_item1.stockout_simulated)

        day2 = simulate_day(state, sales, as_of_date=date(2017, 10, 2))

        self.assertEqual(day2.applied_receipts, (day2_receipt,))
        self.assertEqual(state.pending_receipts, [])
        event_item1_day2 = day2.events[0]
        self.assertEqual(event_item1_day2.opening_stock, 3)
        self.assertEqual(event_item1_day2.received_units, 6)
        self.assertEqual(event_item1_day2.available_stock, 9)
        self.assertEqual(event_item1_day2.fulfilled_units, 8)
        self.assertEqual(event_item1_day2.ending_stock, 1)

    def test_caps_fulfilled_units_at_available_stock_without_negative_balance(self):
        sales = self._build_sales()
        state = initialize_simulation_state(
            scenario_id="sim-stockout",
            start_date=date(2017, 10, 1),
            initial_stock={("STORE-01", "ITEM-001"): 4},
        )

        day1 = simulate_day(state, sales, as_of_date=date(2017, 10, 1))
        event = day1.events[0]

        self.assertEqual(event.available_stock, 4)
        self.assertEqual(event.demand_units, 12)
        self.assertEqual(event.fulfilled_units, 4)
        self.assertEqual(event.unfulfilled_units, 8)
        self.assertEqual(event.ending_stock, 0)
        self.assertTrue(event.stockout_simulated)
        self.assertEqual(state.on_hand_stock[("STORE-01", "ITEM-001")], 0)

    def test_distinguishes_zero_observed_sales_from_missing_sales_date(self):
        sales = self._build_sales()
        state = initialize_simulation_state(
            scenario_id="sim-missing",
            start_date=date(2017, 10, 1),
            initial_stock={("STORE-01", "ITEM-001"): 20, ("STORE-01", "ITEM-002"): 7},
        )

        # Day 1 has observed sales = 0 for ITEM-002.
        day1 = simulate_day(state, sales, as_of_date=date(2017, 10, 1))
        self.assertEqual(day1.missing_demand_pairs, ())
        event_item2_day1 = day1.events[1]
        self.assertTrue(event_item2_day1.demand_observed)
        self.assertEqual(event_item2_day1.demand_units, 0)
        self.assertEqual(event_item2_day1.ending_stock, 7)

        # Day 2 has no canonical sales row at all for ITEM-002.
        day2 = simulate_day(state, sales, as_of_date=date(2017, 10, 2))
        self.assertEqual(day2.missing_demand_pairs, (("STORE-01", "ITEM-002"),))
        event_item2_day2 = day2.events[1]
        self.assertFalse(event_item2_day2.demand_observed)
        self.assertIsNone(event_item2_day2.demand_units)
        self.assertEqual(event_item2_day2.fulfilled_units, 0)
        self.assertEqual(event_item2_day2.unfulfilled_units, 0)
        self.assertFalse(event_item2_day2.stockout_simulated)
        self.assertEqual(event_item2_day2.ending_stock, 7)

    def test_enforces_unique_receipt_ids_across_pending_and_applied_receipts(self):
        sales = self._build_sales()
        first = ScheduledReceipt(
            receipt_id="REC-DUP",
            store_external_id="STORE-01",
            item_external_id="ITEM-001",
            expected_date=date(2017, 10, 1),
            quantity=5,
        )
        duplicate_pending = ScheduledReceipt(
            receipt_id="REC-DUP",
            store_external_id="STORE-01",
            item_external_id="ITEM-001",
            expected_date=date(2017, 10, 2),
            quantity=3,
        )

        with self.assertRaises(ValueError):
            initialize_simulation_state(
                scenario_id="sim-dup-init",
                start_date=date(2017, 10, 1),
                initial_stock={("STORE-01", "ITEM-001"): 10},
                pending_receipts=[first, duplicate_pending],
            )

        state = initialize_simulation_state(
            scenario_id="sim-dup-applied",
            start_date=date(2017, 10, 1),
            initial_stock={("STORE-01", "ITEM-001"): 10},
            pending_receipts=[first],
        )
        simulate_day(state, sales, as_of_date=date(2017, 10, 1))

        # Reusing an already applied receipt_id must still be rejected.
        with self.assertRaises(ValueError):
            schedule_receipt(state, duplicate_pending)

    def test_rejects_out_of_order_dates_datetime_args_and_invalid_receipts(self):
        sales = self._build_sales()

        with self.assertRaises(ValueError):
            ScheduledReceipt(
                receipt_id="REC-DT",
                store_external_id="STORE-01",
                item_external_id="ITEM-001",
                expected_date=datetime(2017, 10, 1),
                quantity=5,
            )

        with self.assertRaises(ValueError):
            ScheduledReceipt(
                receipt_id="REC-ZERO",
                store_external_id="STORE-01",
                item_external_id="ITEM-001",
                expected_date=date(2017, 10, 1),
                quantity=0,
            )

        with self.assertRaises(ValueError):
            initialize_simulation_state(
                scenario_id="sim-dt",
                start_date=datetime(2017, 10, 1),
                initial_stock={("STORE-01", "ITEM-001"): 10},
            )

        state = initialize_simulation_state(
            scenario_id="sim-order",
            start_date=date(2017, 10, 1),
            initial_stock={("STORE-01", "ITEM-001"): 10},
        )

        with self.assertRaises(ValueError):
            schedule_receipt(
                state,
                ScheduledReceipt(
                    receipt_id="REC-UNKNOWN",
                    store_external_id="STORE-99",
                    item_external_id="ITEM-001",
                    expected_date=date(2017, 10, 1),
                    quantity=5,
                ),
            )

        with self.assertRaises(ValueError):
            schedule_receipt(
                state,
                ScheduledReceipt(
                    receipt_id="REC-PAST",
                    store_external_id="STORE-01",
                    item_external_id="ITEM-001",
                    expected_date=date(2017, 9, 30),
                    quantity=5,
                ),
            )

        # Skipping day 1 must fail.
        with self.assertRaises(ValueError):
            simulate_day(state, sales, as_of_date=date(2017, 10, 2))

        with self.assertRaises(ValueError):
            simulate_day(state, sales, as_of_date=datetime(2017, 10, 1))

        simulate_day(state, sales, as_of_date=date(2017, 10, 1))

        # Re-simulating an already simulated day must fail.
        with self.assertRaises(ValueError):
            simulate_day(state, sales, as_of_date=date(2017, 10, 1))

        with self.assertRaises(ValueError):
            simulate_until(state, sales, end_date=date(2017, 10, 1))

        with self.assertRaises(ValueError):
            simulate_until(state, sales, end_date=datetime(2017, 10, 3))

    def test_simulate_until_runs_multi_day_and_validates_sales_once(self):
        sales = self._build_sales()
        state = initialize_simulation_state(
            scenario_id="sim-multi",
            start_date=date(2017, 10, 1),
            initial_stock={("STORE-01", "ITEM-001"): 15},
            pending_receipts=[
                ScheduledReceipt(
                    receipt_id="REC-DAY3",
                    store_external_id="STORE-01",
                    item_external_id="ITEM-001",
                    expected_date=date(2017, 10, 3),
                    quantity=10,
                )
            ],
        )

        with patch(
            "src.stockpilot.stock_simulator.validate_canonical_sales",
            wraps=validate_canonical_sales,
        ) as mock_validate:
            results = simulate_until(state, sales, end_date=date(2017, 10, 3))

        self.assertEqual(mock_validate.call_count, 1)
        self.assertEqual(len(results), 3)
        self.assertEqual(len(state.history), 3)
        self.assertEqual(state.last_simulated_date, date(2017, 10, 3))
        # Day 1: 15 - 12 = 3; Day 2: 3 - 8 -> 0 (5 unfulfilled); Day 3: 0 + 10 - 5 = 5
        self.assertEqual(
            [r.events[0].ending_stock for r in results],
            [3, 0, 5],
        )
        self.assertEqual(
            [r.events[0].unfulfilled_units for r in results],
            [0, 5, 0],
        )
