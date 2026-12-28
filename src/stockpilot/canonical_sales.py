from dataclasses import dataclass
from datetime import date, datetime
import re

import numpy as np
import pandas as pd


CANONICAL_SALES_COLUMNS: tuple[str, ...] = (
    "sales_date",
    "store_external_id",
    "item_external_id",
    "units_sold",
    "origin",
)

CANONICAL_SALES_KEY_COLUMNS: tuple[str, ...] = (
    "sales_date",
    "store_external_id",
    "item_external_id",
)

ALLOWED_ORIGINS: tuple[str, ...] = ("kaggle", "demo", "user")

_ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class CanonicalSalesSummary:
    """Structured summary of a validated canonical daily sales dataset."""

    row_count: int
    store_count: int
    item_count: int
    min_date: date
    max_date: date
    origins: tuple[str, ...]


def _validate_sales_dates(series: pd.Series) -> pd.Series:
    """Parse and validate daily dates, rejecting timezones and non-midnight times."""
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        raise ValueError("sales_date must not be timezone-aware.")

    if pd.api.types.is_datetime64_any_dtype(series):
        if (series != series.dt.normalize()).any():
            raise ValueError("sales_date must not contain a time component.")
        return series.astype("datetime64[ns]")

    if pd.api.types.is_string_dtype(series):
        # Enforce strict YYYY-MM-DD format so ambiguous or timestamped strings fail early.
        if not series.str.fullmatch(_ISO_DATE_PATTERN).all():
            raise ValueError("sales_date text values must follow YYYY-MM-DD format.")
        try:
            return pd.to_datetime(series, format="%Y-%m-%d", exact=True)
        except ValueError as exc:
            raise ValueError("sales_date contains invalid calendar dates.") from exc

    parsed_values: list[pd.Timestamp] = []
    for value in series:
        if isinstance(value, str):
            if not _ISO_DATE_PATTERN.fullmatch(value):
                raise ValueError("sales_date text values must follow YYYY-MM-DD format.")
            try:
                parsed_values.append(pd.to_datetime(value, format="%Y-%m-%d", exact=True))
            except ValueError as exc:
                raise ValueError("sales_date contains invalid calendar dates.") from exc
        elif isinstance(value, (pd.Timestamp, datetime)):
            if value.tzinfo is not None:
                raise ValueError("sales_date must not be timezone-aware.")
            if (
                value.hour != 0
                or value.minute != 0
                or value.second != 0
                or value.microsecond != 0
                or getattr(value, "nanosecond", 0) != 0
            ):
                raise ValueError("sales_date must not contain a time component.")
            parsed_values.append(pd.Timestamp(value))
        elif isinstance(value, date) and not isinstance(value, bool):
            parsed_values.append(pd.Timestamp(value))
        else:
            raise ValueError(
                "sales_date must contain valid YYYY-MM-DD strings or naive date values."
            )

    return pd.Series(parsed_values, index=series.index, dtype="datetime64[ns]")


def _validate_non_empty_text(series: pd.Series, column_name: str) -> pd.Series:
    """Validate that a column contains only non-empty strings."""
    if not pd.api.types.is_string_dtype(series):
        raise ValueError(f"{column_name} must contain string values.")

    if series.str.strip().eq("").any():
        raise ValueError(f"{column_name} must not contain empty or blank values.")

    return series.astype(str)


def _validate_units_sold(series: pd.Series) -> pd.Series:
    """Validate that units_sold contains non-negative whole numbers."""
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        raise ValueError("units_sold must contain non-negative integer values.")

    numeric = series.to_numpy()
    if not np.isfinite(numeric).all():
        raise ValueError("units_sold must contain finite integer values.")

    if not pd.api.types.is_integer_dtype(series):
        if np.any(numeric % 1 != 0):
            raise ValueError("units_sold must contain whole numbers without decimals.")

    if np.any(numeric < 0):
        raise ValueError("units_sold must be greater than or equal to 0.")

    return series.astype("int64")


def validate_canonical_sales(
    sales: pd.DataFrame,
) -> tuple[pd.DataFrame, CanonicalSalesSummary]:
    """Validate a daily sales DataFrame against the canonical contract.

    Missing calendar dates are preserved as absent and never filled with zeros.
    """
    missing_columns = [
        column for column in CANONICAL_SALES_COLUMNS if column not in sales.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing required canonical columns: {missing_columns}")

    unexpected_columns = [
        column for column in sales.columns if column not in CANONICAL_SALES_COLUMNS
    ]
    if unexpected_columns:
        raise ValueError(f"Unexpected columns in canonical sales: {unexpected_columns}")

    if sales.empty:
        raise ValueError("Canonical sales dataset must not be empty.")

    validated = sales.loc[:, list(CANONICAL_SALES_COLUMNS)].copy()

    columns_with_missing = [
        column for column in CANONICAL_SALES_COLUMNS if validated[column].isna().any()
    ]
    if columns_with_missing:
        raise ValueError(
            f"Canonical sales contains missing values in columns: {columns_with_missing}"
        )

    validated["sales_date"] = _validate_sales_dates(validated["sales_date"])
    validated["store_external_id"] = _validate_non_empty_text(
        validated["store_external_id"], "store_external_id"
    )
    validated["item_external_id"] = _validate_non_empty_text(
        validated["item_external_id"], "item_external_id"
    )
    validated["units_sold"] = _validate_units_sold(validated["units_sold"])
    validated["origin"] = _validate_non_empty_text(validated["origin"], "origin")

    invalid_origins = sorted(set(validated["origin"].unique()) - set(ALLOWED_ORIGINS))
    if invalid_origins:
        raise ValueError(
            f"Unsupported origin values: {invalid_origins}. "
            f"Allowed origins are: {list(ALLOWED_ORIGINS)}"
        )

    if validated.duplicated(subset=list(CANONICAL_SALES_KEY_COLUMNS)).any():
        raise ValueError(
            "Duplicate rows found for canonical key "
            f"{list(CANONICAL_SALES_KEY_COLUMNS)}."
        )

    validated = validated.sort_values(
        by=list(CANONICAL_SALES_KEY_COLUMNS),
        kind="mergesort",
    ).reset_index(drop=True)

    summary = CanonicalSalesSummary(
        row_count=len(validated),
        store_count=int(validated["store_external_id"].nunique()),
        item_count=int(validated["item_external_id"].nunique()),
        min_date=validated["sales_date"].min().date(),
        max_date=validated["sales_date"].max().date(),
        origins=tuple(sorted(validated["origin"].unique().tolist())),
    )

    return validated, summary
