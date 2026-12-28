from datetime import date
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.stockpilot.canonical_sales import (
    CANONICAL_SALES_COLUMNS,
    CanonicalSalesSummary,
)
from src.stockpilot.kaggle_adapter import (
    adapt_kaggle_sales,
    format_kaggle_item_id,
    format_kaggle_store_id,
    load_kaggle_sales,
)


class TestKaggleAdapter(unittest.TestCase):
    def test_format_kaggle_identifiers(self):
        self.assertEqual(format_kaggle_store_id(1), "STORE-01")
        self.assertEqual(format_kaggle_store_id(10), "STORE-10")
        self.assertEqual(format_kaggle_item_id(1), "ITEM-001")
        self.assertEqual(format_kaggle_item_id(50), "ITEM-050")

        for invalid in (0, -1, 1.5, True, "1"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    format_kaggle_store_id(invalid)
                with self.assertRaises(ValueError):
                    format_kaggle_item_id(invalid)

    def test_adapt_kaggle_sales_converts_and_preserves_missing_dates(self):
        raw_sales = pd.DataFrame(
            {
                "date": ["2017-01-03", "2017-01-01", "2017-01-01"],
                "store": [10, 1, 1],
                "item": [50, 1, 2],
                "sales": [0, 13, 21],
            }
        )
        original = raw_sales.copy()

        canonical, summary = adapt_kaggle_sales(raw_sales)

        pd.testing.assert_frame_equal(raw_sales, original)
        self.assertEqual(canonical.columns.tolist(), list(CANONICAL_SALES_COLUMNS))
        self.assertEqual(len(canonical), 3)
        self.assertEqual(
            canonical["sales_date"].tolist(),
            [
                pd.Timestamp("2017-01-01"),
                pd.Timestamp("2017-01-01"),
                pd.Timestamp("2017-01-03"),
            ],
        )
        self.assertEqual(
            canonical["store_external_id"].tolist(),
            ["STORE-01", "STORE-01", "STORE-10"],
        )
        self.assertEqual(
            canonical["item_external_id"].tolist(),
            ["ITEM-001", "ITEM-002", "ITEM-050"],
        )
        self.assertEqual(canonical["units_sold"].tolist(), [13, 21, 0])
        self.assertEqual(canonical["origin"].tolist(), ["kaggle", "kaggle", "kaggle"])
        self.assertEqual(
            summary,
            CanonicalSalesSummary(
                row_count=3,
                store_count=2,
                item_count=3,
                min_date=date(2017, 1, 1),
                max_date=date(2017, 1, 3),
                origins=("kaggle",),
            ),
        )

    def test_adapt_rejects_missing_columns_or_empty_data(self):
        with self.assertRaises(ValueError):
            adapt_kaggle_sales(pd.DataFrame({"date": ["2017-01-01"], "store": [1]}))

        empty = pd.DataFrame(columns=["date", "store", "item", "sales"])
        with self.assertRaises(ValueError):
            adapt_kaggle_sales(empty)

    def test_adapt_rejects_invalid_store_item_sales_or_duplicates(self):
        invalid_frames = [
            pd.DataFrame(
                {"date": ["2017-01-01"], "store": [0], "item": [1], "sales": [5]}
            ),
            pd.DataFrame(
                {"date": ["2017-01-01"], "store": [1.5], "item": [1], "sales": [5]}
            ),
            pd.DataFrame(
                {"date": ["2017-01-01"], "store": [True], "item": [1], "sales": [5]}
            ),
            pd.DataFrame(
                {"date": ["2017-01-01"], "store": [1], "item": [-2], "sales": [5]}
            ),
            pd.DataFrame(
                {"date": ["2017-01-01"], "store": [1], "item": [1], "sales": [-3]}
            ),
            pd.DataFrame(
                {"date": ["2017-01-01"], "store": [1], "item": [1], "sales": [4.5]}
            ),
            pd.DataFrame(
                {
                    "date": ["2017-01-01", "2017-01-01"],
                    "store": [1, 1],
                    "item": [1, 1],
                    "sales": [5, 6],
                }
            ),
        ]

        for frame in invalid_frames:
            with self.subTest(frame=frame.to_dict(orient="list")):
                with self.assertRaises(ValueError):
                    adapt_kaggle_sales(frame)

    def test_load_kaggle_sales_reads_and_validates_csv(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            valid_csv = Path(tmp_dir) / "valid_kaggle.csv"
            valid_csv.write_text(
                "date,store,item,sales\n"
                "2017-01-02,2,15,9\n"
                "2017-01-01,1,1,4\n",
                encoding="utf-8",
            )

            canonical, summary = load_kaggle_sales(valid_csv)

            self.assertEqual(summary.row_count, 2)
            self.assertEqual(summary.store_count, 2)
            self.assertEqual(summary.item_count, 2)
            self.assertEqual(summary.min_date, date(2017, 1, 1))
            self.assertEqual(summary.max_date, date(2017, 1, 2))
            self.assertEqual(summary.origins, ("kaggle",))
            self.assertEqual(
                canonical["store_external_id"].tolist(),
                ["STORE-01", "STORE-02"],
            )

            bad_csv = Path(tmp_dir) / "bad_kaggle.csv"
            bad_csv.write_text(
                "date,store,item,sales\n"
                "01/01/2017,1,1,4\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_kaggle_sales(bad_csv)
