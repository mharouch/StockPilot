from pathlib import Path

import numpy as np
import pandas as pd

from src.stockpilot.canonical_sales import (
    CanonicalSalesSummary,
    validate_canonical_sales,
)


KAGGLE_REQUIRED_COLUMNS: tuple[str, ...] = ("date", "store", "item", "sales")
KAGGLE_ORIGIN: str = "kaggle"


def _validate_positive_int_id(value: int, field_name: str) -> int:
    """Validate that an external Kaggle numeric identifier is a positive integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field_name} must be a positive integer.")

    int_value = int(value)
    if int_value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")

    return int_value


def format_kaggle_store_id(store_id: int) -> str:
    """Format a Kaggle integer store ID into the canonical external ID."""
    validated_id = _validate_positive_int_id(store_id, "store_id")
    return f"STORE-{validated_id:02d}"


def format_kaggle_item_id(item_id: int) -> str:
    """Format a Kaggle integer item ID into the canonical external ID."""
    validated_id = _validate_positive_int_id(item_id, "item_id")
    return f"ITEM-{validated_id:03d}"


def _convert_positive_id_series(
    series: pd.Series,
    column_name: str,
    formatter,
) -> pd.Series:
    """Validate a Kaggle ID column and map unique values to canonical IDs."""
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        raise ValueError(f"Kaggle column '{column_name}' must contain positive integers.")

    values = series.to_numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"Kaggle column '{column_name}' must contain finite integers.")

    if not pd.api.types.is_integer_dtype(series):
        if np.any(values % 1 != 0):
            raise ValueError(
                f"Kaggle column '{column_name}' must contain whole integers."
            )

    int_series = series.astype("int64")
    if (int_series <= 0).any():
        raise ValueError(f"Kaggle column '{column_name}' must contain positive integers.")

    # Format only unique IDs once to avoid row-by-row Python overhead on large files.
    mapping = {
        int(raw_id): formatter(int(raw_id)) for raw_id in int_series.unique()
    }
    return int_series.map(mapping)


def adapt_kaggle_sales(
    raw_sales: pd.DataFrame,
) -> tuple[pd.DataFrame, CanonicalSalesSummary]:
    """Convert raw Kaggle sales data to the validated canonical daily format."""
    missing_columns = [
        column for column in KAGGLE_REQUIRED_COLUMNS if column not in raw_sales.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing required Kaggle columns: {missing_columns}")

    if raw_sales.empty:
        raise ValueError("Kaggle sales dataset must not be empty.")

    source = raw_sales.loc[:, list(KAGGLE_REQUIRED_COLUMNS)]
    columns_with_missing = [
        column for column in KAGGLE_REQUIRED_COLUMNS if source[column].isna().any()
    ]
    if columns_with_missing:
        raise ValueError(
            f"Kaggle sales contains missing values in columns: {columns_with_missing}"
        )

    canonical = pd.DataFrame(
        {
            "sales_date": source["date"],
            "store_external_id": _convert_positive_id_series(
                source["store"], "store", format_kaggle_store_id
            ),
            "item_external_id": _convert_positive_id_series(
                source["item"], "item", format_kaggle_item_id
            ),
            "units_sold": source["sales"],
            "origin": KAGGLE_ORIGIN,
        }
    )

    return validate_canonical_sales(canonical)


def load_kaggle_sales(
    file_path: str | Path,
) -> tuple[pd.DataFrame, CanonicalSalesSummary]:
    """Load a Kaggle sales CSV file and return validated canonical daily sales."""
    raw_sales = pd.read_csv(file_path)
    return adapt_kaggle_sales(raw_sales)
