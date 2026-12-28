from datetime import date, datetime, timezone
import unittest

import pandas as pd

from src.stockpilot.canonical_sales import (
    ALLOWED_ORIGINS,
    CANONICAL_SALES_COLUMNS,
    CanonicalSalesSummary,
    validate_canonical_sales,
)


class TestValidateCanonicalSales(unittest.TestCase):
    def _build_valid_sales(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "origin": ["demo", "kaggle", "user"],
                "units_sold": [0, 15, 8],
                "item_external_id": ["ITEM-002", "ITEM-001", "ITEM-001"],
                "store_external_id": ["STORE-02", "STORE-01", "STORE-01"],
                "sales_date": ["2017-01-03", "2017-01-01", "2017-01-03"],
            }
        )

    def test_valid_sales_are_sorted_typed_and_summarized(self):
        sales = self._build_valid_sales()
        original = sales.copy()

        validated, summary = validate_canonical_sales(sales)

        pd.testing.assert_frame_equal(sales, original)
        self.assertEqual(validated.columns.tolist(), list(CANONICAL_SALES_COLUMNS))
        self.assertEqual(validated.index.tolist(), [0, 1, 2])
        self.assertEqual(
            validated["sales_date"].tolist(),
            [
                pd.Timestamp("2017-01-01"),
                pd.Timestamp("2017-01-03"),
                pd.Timestamp("2017-01-03"),
            ],
        )
        self.assertEqual(
            validated["store_external_id"].tolist(),
            ["STORE-01", "STORE-01", "STORE-02"],
        )
        self.assertEqual(
            validated["item_external_id"].tolist(),
            ["ITEM-001", "ITEM-001", "ITEM-002"],
        )
        self.assertEqual(validated["units_sold"].tolist(), [15, 8, 0])
        self.assertEqual(validated["units_sold"].dtype, "int64")
        self.assertEqual(validated["sales_date"].dtype, "datetime64[ns]")
        self.assertEqual(
            summary,
            CanonicalSalesSummary(
                row_count=3,
                store_count=2,
                item_count=2,
                min_date=date(2017, 1, 1),
                max_date=date(2017, 1, 3),
                origins=tuple(sorted(ALLOWED_ORIGINS)),
            ),
        )

    def test_missing_calendar_dates_are_preserved_as_absent(self):
        sales = pd.DataFrame(
            {
                "sales_date": ["2017-01-01", "2017-01-05"],
                "store_external_id": ["STORE-01", "STORE-01"],
                "item_external_id": ["ITEM-001", "ITEM-001"],
                "units_sold": [10, 12],
                "origin": ["kaggle", "kaggle"],
            }
        )

        validated, summary = validate_canonical_sales(sales)

        self.assertEqual(len(validated), 2)
        self.assertEqual(summary.row_count, 2)
        self.assertNotIn(pd.Timestamp("2017-01-02"), validated["sales_date"].tolist())

    def test_accepts_naive_date_and_timestamp_objects(self):
        sales = pd.DataFrame(
            {
                "sales_date": [date(2017, 1, 1), pd.Timestamp("2017-01-02")],
                "store_external_id": ["STORE-01", "STORE-01"],
                "item_external_id": ["ITEM-001", "ITEM-001"],
                "units_sold": [5, 7],
                "origin": ["user", "user"],
            }
        )

        validated, summary = validate_canonical_sales(sales)

        self.assertEqual(summary.min_date, date(2017, 1, 1))
        self.assertEqual(summary.max_date, date(2017, 1, 2))
        self.assertEqual(validated["sales_date"].dtype, "datetime64[ns]")

    def test_rejects_empty_dataframe(self):
        empty = pd.DataFrame(columns=list(CANONICAL_SALES_COLUMNS))
        with self.assertRaises(ValueError):
            validate_canonical_sales(empty)

    def test_rejects_missing_or_unexpected_columns(self):
        missing_col = self._build_valid_sales().drop(columns=["origin"])
        with self.assertRaises(ValueError):
            validate_canonical_sales(missing_col)

        extra_col = self._build_valid_sales()
        extra_col["extra"] = 1
        with self.assertRaises(ValueError):
            validate_canonical_sales(extra_col)

    def test_rejects_missing_values(self):
        for column in CANONICAL_SALES_COLUMNS:
            sales = self._build_valid_sales()
            sales.loc[0, column] = None
            with self.subTest(column=column):
                with self.assertRaises(ValueError):
                    validate_canonical_sales(sales)

    def test_rejects_blank_identifiers(self):
        for column in ("store_external_id", "item_external_id"):
            sales = self._build_valid_sales()
            sales.loc[0, column] = "   "
            with self.subTest(column=column):
                with self.assertRaises(ValueError):
                    validate_canonical_sales(sales)

    def test_rejects_unsupported_origin(self):
        sales = self._build_valid_sales()
        sales.loc[0, "origin"] = "external_csv"
        with self.assertRaises(ValueError):
            validate_canonical_sales(sales)

    def test_rejects_invalid_and_non_iso_text_dates(self):
        bad_dates = [
            "not-a-date",
            "2017-02-30",
            "2017-1-1",
            "01/01/2017",
            "2017-01-01 00:00:00",
            "2017-01-01T00:00:00Z",
        ]
        for bad_date in bad_dates:
            sales = pd.DataFrame(
                {
                    "sales_date": [bad_date],
                    "store_external_id": ["STORE-01"],
                    "item_external_id": ["ITEM-001"],
                    "units_sold": [10],
                    "origin": ["kaggle"],
                }
            )
            with self.subTest(bad_date=bad_date):
                with self.assertRaises(ValueError):
                    validate_canonical_sales(sales)

    def test_rejects_timezone_aware_and_non_midnight_dates(self):
        tz_series_df = pd.DataFrame(
            {
                "sales_date": pd.to_datetime(["2017-01-01"], utc=True),
                "store_external_id": ["STORE-01"],
                "item_external_id": ["ITEM-001"],
                "units_sold": [10],
                "origin": ["kaggle"],
            }
        )
        with self.assertRaises(ValueError):
            validate_canonical_sales(tz_series_df)

        tz_object_df = pd.DataFrame(
            {
                "sales_date": [datetime(2017, 1, 1, tzinfo=timezone.utc)],
                "store_external_id": ["STORE-01"],
                "item_external_id": ["ITEM-001"],
                "units_sold": [10],
                "origin": ["kaggle"],
            }
        )
        with self.assertRaises(ValueError):
            validate_canonical_sales(tz_object_df)

        non_midnight_df = pd.DataFrame(
            {
                "sales_date": pd.to_datetime(["2017-01-01 14:30:00"]),
                "store_external_id": ["STORE-01"],
                "item_external_id": ["ITEM-001"],
                "units_sold": [10],
                "origin": ["kaggle"],
            }
        )
        with self.assertRaises(ValueError):
            validate_canonical_sales(non_midnight_df)

    def test_rejects_invalid_units_sold(self):
        invalid_values = [
            [-1],
            [12.5],
            ["10"],
            ["abc"],
            [True],
            [float("inf")],
        ]
        for values in invalid_values:
            sales = pd.DataFrame(
                {
                    "sales_date": ["2017-01-01"],
                    "store_external_id": ["STORE-01"],
                    "item_external_id": ["ITEM-001"],
                    "units_sold": values,
                    "origin": ["kaggle"],
                }
            )
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    validate_canonical_sales(sales)

    def test_rejects_duplicate_canonical_keys(self):
        sales = pd.DataFrame(
            {
                "sales_date": ["2017-01-01", "2017-01-01"],
                "store_external_id": ["STORE-01", "STORE-01"],
                "item_external_id": ["ITEM-001", "ITEM-001"],
                "units_sold": [10, 12],
                "origin": ["kaggle", "user"],
            }
        )
        with self.assertRaises(ValueError):
            validate_canonical_sales(sales)
