from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd

from src.stockpilot.canonical_sales import validate_canonical_sales


SkuKey = tuple[str, str]


def _validate_civil_date(value: date, field_name: str) -> date:
    """Ensure a date argument is a plain calendar date, not a datetime."""
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(
            f"{field_name} must be a datetime.date instance, not datetime."
        )
    return value


def _validate_non_empty_string(value: str, field_name: str) -> str:
    """Validate that an identifier is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value


def _validate_non_negative_int(value: int, field_name: str) -> int:
    """Validate that a stock quantity is an integer >= 0 (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be an integer greater than or equal to 0.")
    return value


def _validate_positive_int(value: int, field_name: str) -> int:
    """Validate that a quantity is an integer > 0 (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")
    return value


@dataclass(frozen=True)
class ScheduledReceipt:
    """Replenishment delivery expected at the start of expected_date."""

    receipt_id: str
    store_external_id: str
    item_external_id: str
    expected_date: date
    quantity: int
    is_simulated: bool = True

    def __post_init__(self) -> None:
        _validate_non_empty_string(self.receipt_id, "receipt_id")
        _validate_non_empty_string(self.store_external_id, "store_external_id")
        _validate_non_empty_string(self.item_external_id, "item_external_id")
        _validate_civil_date(self.expected_date, "expected_date")
        _validate_positive_int(self.quantity, "quantity")
        if not isinstance(self.is_simulated, bool):
            raise ValueError("is_simulated must be a boolean.")

    @property
    def sku_key(self) -> SkuKey:
        return (self.store_external_id, self.item_external_id)


@dataclass(frozen=True)
class DailyStockEvent:
    """Daily stock balance and simulated fulfillment record for one store-item pair."""

    event_date: date
    store_external_id: str
    item_external_id: str
    opening_stock: int
    received_units: int
    available_stock: int
    demand_units: int | None
    demand_observed: bool
    fulfilled_units: int
    unfulfilled_units: int
    ending_stock: int
    stockout_simulated: bool


@dataclass(frozen=True)
class DailySimulationResult:
    """Complete output of simulating a single calendar day."""

    as_of_date: date
    events: tuple[DailyStockEvent, ...]
    applied_receipts: tuple[ScheduledReceipt, ...]
    missing_demand_pairs: tuple[SkuKey, ...]


@dataclass
class SimulationState:
    """Mutable state of an ongoing daily stock simulation."""

    scenario_id: str
    start_date: date
    on_hand_stock: dict[SkuKey, int]
    pending_receipts: list[ScheduledReceipt] = field(default_factory=list)
    last_simulated_date: date | None = None
    history: list[DailySimulationResult] = field(default_factory=list)
    seen_receipt_ids: set[str] = field(default_factory=set)

    @property
    def next_expected_date(self) -> date:
        if self.last_simulated_date is None:
            return self.start_date
        return self.last_simulated_date + timedelta(days=1)


def filter_sales_history_as_of(
    canonical_sales: pd.DataFrame,
    as_of_date: date,
    include_as_of_date: bool = False,
) -> pd.DataFrame:
    """Return canonical sales visible as of a given calendar date.

    By default (include_as_of_date=False), only rows strictly before as_of_date
    are returned to prevent same-day or future demand leakage during morning decisions.
    """
    validated_date = _validate_civil_date(as_of_date, "as_of_date")
    if not isinstance(include_as_of_date, bool):
        raise ValueError("include_as_of_date must be a boolean.")

    validated_sales, _ = validate_canonical_sales(canonical_sales)
    cutoff = pd.Timestamp(validated_date)

    if include_as_of_date:
        mask = validated_sales["sales_date"] <= cutoff
    else:
        mask = validated_sales["sales_date"] < cutoff

    return validated_sales.loc[mask].reset_index(drop=True).copy()


def initialize_simulation_state(
    scenario_id: str,
    start_date: date,
    initial_stock: Mapping[SkuKey, int],
    pending_receipts: Sequence[ScheduledReceipt] = (),
) -> SimulationState:
    """Create a validated SimulationState ready to start on start_date."""
    _validate_non_empty_string(scenario_id, "scenario_id")
    validated_start = _validate_civil_date(start_date, "start_date")

    if not initial_stock:
        raise ValueError("initial_stock must contain at least one store-item pair.")

    normalized_stock: dict[SkuKey, int] = {}
    for sku_key, units in sorted(initial_stock.items()):
        if not isinstance(sku_key, tuple) or len(sku_key) != 2:
            raise ValueError(
                "initial_stock keys must be (store_external_id, item_external_id) tuples."
            )
        store_id, item_id = sku_key
        _validate_non_empty_string(store_id, "store_external_id")
        _validate_non_empty_string(item_id, "item_external_id")
        normalized_stock[(store_id, item_id)] = _validate_non_negative_int(
            units, f"initial_stock[{sku_key}]"
        )

    state = SimulationState(
        scenario_id=scenario_id,
        start_date=validated_start,
        on_hand_stock=normalized_stock,
    )

    for receipt in pending_receipts:
        schedule_receipt(state, receipt)

    return state


def schedule_receipt(state: SimulationState, receipt: ScheduledReceipt) -> None:
    """Register a scheduled replenishment receipt in the simulation state."""
    if not isinstance(receipt, ScheduledReceipt):
        raise ValueError("receipt must be a ScheduledReceipt instance.")

    if receipt.receipt_id in state.seen_receipt_ids:
        raise ValueError(f"Duplicate receipt_id '{receipt.receipt_id}'.")

    if receipt.sku_key not in state.on_hand_stock:
        raise ValueError(
            f"Unknown store-item pair {receipt.sku_key} for receipt '{receipt.receipt_id}'."
        )

    if receipt.expected_date < state.next_expected_date:
        raise ValueError(
            f"Receipt '{receipt.receipt_id}' expected_date ({receipt.expected_date}) "
            f"cannot precede next_expected_date ({state.next_expected_date})."
        )

    state.pending_receipts.append(receipt)
    state.seen_receipt_ids.add(receipt.receipt_id)


def _simulate_day_from_lookup(
    state: SimulationState,
    daily_demand: Mapping[SkuKey, int],
    as_of_date: date,
) -> DailySimulationResult:
    """Apply start-of-day receipts and serve observed demand for one validated day."""
    expected_date = state.next_expected_date
    if as_of_date != expected_date:
        raise ValueError(
            f"as_of_date ({as_of_date}) must equal next_expected_date ({expected_date})."
        )

    applied_receipts: list[ScheduledReceipt] = []
    remaining_receipts: list[ScheduledReceipt] = []
    received_by_sku: dict[SkuKey, int] = {}

    for receipt in state.pending_receipts:
        if receipt.expected_date == as_of_date:
            applied_receipts.append(receipt)
            received_by_sku[receipt.sku_key] = (
                received_by_sku.get(receipt.sku_key, 0) + receipt.quantity
            )
        else:
            remaining_receipts.append(receipt)

    events: list[DailyStockEvent] = []
    missing_demand_pairs: list[SkuKey] = []
    updated_stock: dict[SkuKey, int] = {}

    for sku_key in sorted(state.on_hand_stock):
        store_id, item_id = sku_key
        opening_stock = state.on_hand_stock[sku_key]
        received_units = received_by_sku.get(sku_key, 0)
        available_stock = opening_stock + received_units

        if sku_key in daily_demand:
            demand_observed = True
            demand_units: int | None = daily_demand[sku_key]
            fulfilled_units = min(available_stock, demand_units)
            unfulfilled_units = demand_units - fulfilled_units
            ending_stock = available_stock - fulfilled_units
        else:
            # Missing canonical sales rows are recorded explicitly instead of assumed to be zero.
            demand_observed = False
            demand_units = None
            fulfilled_units = 0
            unfulfilled_units = 0
            ending_stock = available_stock
            missing_demand_pairs.append(sku_key)

        updated_stock[sku_key] = ending_stock
        events.append(
            DailyStockEvent(
                event_date=as_of_date,
                store_external_id=store_id,
                item_external_id=item_id,
                opening_stock=opening_stock,
                received_units=received_units,
                available_stock=available_stock,
                demand_units=demand_units,
                demand_observed=demand_observed,
                fulfilled_units=fulfilled_units,
                unfulfilled_units=unfulfilled_units,
                ending_stock=ending_stock,
                stockout_simulated=unfulfilled_units > 0,
            )
        )

    state.on_hand_stock = updated_stock
    state.pending_receipts = remaining_receipts
    state.last_simulated_date = as_of_date

    result = DailySimulationResult(
        as_of_date=as_of_date,
        events=tuple(events),
        applied_receipts=tuple(applied_receipts),
        missing_demand_pairs=tuple(missing_demand_pairs),
    )
    state.history.append(result)
    return result


def simulate_day(
    state: SimulationState,
    canonical_sales: pd.DataFrame,
    as_of_date: date,
) -> DailySimulationResult:
    """Validate inputs and advance the simulation by one exact chronological day."""
    validated_date = _validate_civil_date(as_of_date, "as_of_date")
    if validated_date != state.next_expected_date:
        raise ValueError(
            f"as_of_date ({validated_date}) must equal "
            f"next_expected_date ({state.next_expected_date})."
        )

    validated_sales, _ = validate_canonical_sales(canonical_sales)
    day_rows = validated_sales.loc[
        validated_sales["sales_date"] == pd.Timestamp(validated_date)
    ]

    tracked_keys = state.on_hand_stock.keys()
    daily_demand: dict[SkuKey, int] = {}
    for row in day_rows.itertuples(index=False):
        sku_key = (row.store_external_id, row.item_external_id)
        if sku_key in tracked_keys:
            daily_demand[sku_key] = int(row.units_sold)

    return _simulate_day_from_lookup(state, daily_demand, validated_date)


def simulate_until(
    state: SimulationState,
    canonical_sales: pd.DataFrame,
    end_date: date,
) -> list[DailySimulationResult]:
    """Run daily simulations chronologically through end_date inclusive.

    Validates canonical_sales once before iterating day by day to avoid repeated
    validation overhead over multi-day horizons.
    """
    validated_end = _validate_civil_date(end_date, "end_date")
    start_day = state.next_expected_date
    if validated_end < start_day:
        raise ValueError(
            f"end_date ({validated_end}) cannot precede next_expected_date ({start_day})."
        )

    validated_sales, _ = validate_canonical_sales(canonical_sales)

    tracked_stores = {store_id for store_id, _ in state.on_hand_stock}
    tracked_items = {item_id for _, item_id in state.on_hand_stock}
    tracked_keys = set(state.on_hand_stock)

    window = validated_sales.loc[
        (validated_sales["sales_date"] >= pd.Timestamp(start_day))
        & (validated_sales["sales_date"] <= pd.Timestamp(validated_end))
        & (validated_sales["store_external_id"].isin(tracked_stores))
        & (validated_sales["item_external_id"].isin(tracked_items))
    ]

    demand_by_date: dict[date, dict[SkuKey, int]] = {}
    for row in window.itertuples(index=False):
        sku_key = (row.store_external_id, row.item_external_id)
        if sku_key not in tracked_keys:
            continue
        event_day = row.sales_date.date()
        demand_by_date.setdefault(event_day, {})[sku_key] = int(row.units_sold)

    results: list[DailySimulationResult] = []
    current_day = start_day
    while current_day <= validated_end:
        results.append(
            _simulate_day_from_lookup(
                state,
                demand_by_date.get(current_day, {}),
                current_day,
            )
        )
        current_day += timedelta(days=1)

    return results
