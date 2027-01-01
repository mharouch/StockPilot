from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
import math
import random

import pandas as pd

from src.stockpilot.stock_simulator import (
    ScheduledReceipt,
    SimulationState,
    _validate_civil_date,
    _validate_non_empty_string,
    _validate_positive_int,
    filter_sales_history_as_of,
    initialize_simulation_state,
)


DEFAULT_SCENARIO_START_DATE = date(2017, 10, 1)
DEFAULT_STORE_COUNT = 2
DEFAULT_ITEM_COUNT = 5
DEMO_ORIGIN = "demo"
STOCK_PROFILES: tuple[str, ...] = ("tight", "balanced", "comfortable")

_CALIBRATION_WINDOW_DAYS = 28
_ORDER_MULTIPLES: tuple[int, ...] = (1, 6, 12)
_MOQ_PACK_COUNTS: tuple[int, ...] = (1, 2, 3)


@dataclass(frozen=True)
class DemoSupplier:
    """Simulated supplier definition for a deterministic demo scenario."""

    supplier_id: str
    name: str
    lead_time_days: int
    review_period_days: int
    is_simulated: bool = True
    origin: str = DEMO_ORIGIN


@dataclass(frozen=True)
class SkuPolicy:
    """Simulated replenishment and initial stock parameters for one store-item pair."""

    store_external_id: str
    item_external_id: str
    supplier_id: str
    lead_time_days: int
    min_order_qty: int
    order_multiple: int
    safety_stock: int
    review_period_days: int
    initial_stock: int
    stock_profile: str
    is_simulated: bool = True
    origin: str = DEMO_ORIGIN


@dataclass(frozen=True)
class DemoScenario:
    """Deterministic simulated scenario built from pre-start canonical sales history."""

    scenario_id: str
    seed: int
    start_date: date
    suppliers: tuple[DemoSupplier, ...]
    sku_policies: tuple[SkuPolicy, ...]
    is_simulated: bool = True
    origin: str = DEMO_ORIGIN


def _build_demo_suppliers() -> tuple[DemoSupplier, ...]:
    """Create a small catalog of simulated suppliers with distinct lead times."""
    return (
        DemoSupplier(
            supplier_id="SUP-DEMO-01",
            name="Simulated Regional Wholesaler",
            lead_time_days=2,
            review_period_days=3,
        ),
        DemoSupplier(
            supplier_id="SUP-DEMO-02",
            name="Simulated National Distributor",
            lead_time_days=4,
            review_period_days=5,
        ),
        DemoSupplier(
            supplier_id="SUP-DEMO-03",
            name="Simulated Extended-Lead Supplier",
            lead_time_days=7,
            review_period_days=7,
        ),
    )


def _select_scope_ids(
    available_ids: list[str],
    requested_ids: Sequence[str] | None,
    count: int,
    label: str,
) -> list[str]:
    """Select sorted store or item IDs deterministically from available history."""
    if requested_ids is not None:
        if len(requested_ids) == 0:
            raise ValueError(f"{label}_ids must not be empty when provided.")

        cleaned = [_validate_non_empty_string(value, f"{label}_id") for value in requested_ids]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError(f"{label}_ids must not contain duplicates.")

        available_set = set(available_ids)
        missing = sorted(set(cleaned) - available_set)
        if missing:
            raise ValueError(
                f"Requested {label}_ids not found in pre-start history: {missing}"
            )
        return sorted(cleaned)

    validated_count = _validate_positive_int(count, f"{label}_count")
    if validated_count > len(available_ids):
        raise ValueError(
            f"Requested {label}_count ({validated_count}) exceeds available "
            f"pre-start {label}s ({len(available_ids)})."
        )
    return available_ids[:validated_count]


def _calibrate_safety_stock(
    demand_values: pd.Series,
    avg_daily_demand: float,
    lead_time_days: int,
) -> int:
    """Compute a finite integer safety stock even when pre-start history is short."""
    if avg_daily_demand <= 0:
        return 0

    if len(demand_values) >= 2:
        std_demand = float(demand_values.std(ddof=1))
        if math.isnan(std_demand):
            std_demand = 0.0
    else:
        # With fewer than 2 historical observations, std(ddof=1) is undefined;
        # fall back to a conservative dispersion proxy based on observed demand.
        std_demand = 0.25 * avg_daily_demand

    return max(1, math.ceil(0.5 * std_demand * math.sqrt(lead_time_days)))


def _calibrate_initial_stock(
    avg_daily_demand: float,
    profile: str,
    lead_time_days: int,
    review_period_days: int,
    rng: random.Random,
) -> int:
    """Calibrate initial stock at t0 according to the assigned stock tension profile."""
    if profile == "tight":
        days_of_cover = rng.uniform(1.0, 2.2)
        return max(0, round(avg_daily_demand * days_of_cover))

    if profile == "balanced":
        days_of_cover = lead_time_days + rng.uniform(2.0, 4.0)
        return max(0, round(avg_daily_demand * days_of_cover))

    if profile == "comfortable":
        days_of_cover = lead_time_days + review_period_days + rng.uniform(5.0, 8.0)
        return max(0, round(avg_daily_demand * days_of_cover))

    raise ValueError(f"Unsupported stock profile: {profile}")


def generate_demo_scenario(
    canonical_sales: pd.DataFrame,
    scenario_id: str = "demo-default",
    seed: int = 42,
    start_date: date = DEFAULT_SCENARIO_START_DATE,
    store_count: int = DEFAULT_STORE_COUNT,
    item_count: int = DEFAULT_ITEM_COUNT,
    store_ids: Sequence[str] | None = None,
    item_ids: Sequence[str] | None = None,
) -> DemoScenario:
    """Generate a deterministic simulated scenario using only sales before start_date."""
    _validate_non_empty_string(scenario_id, "scenario_id")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    validated_start = _validate_civil_date(start_date, "start_date")

    history = filter_sales_history_as_of(
        canonical_sales,
        as_of_date=validated_start,
        include_as_of_date=False,
    )
    if history.empty:
        raise ValueError(
            f"No historical sales found strictly before start_date ({validated_start})."
        )

    available_stores = sorted(history["store_external_id"].unique().tolist())
    available_items = sorted(history["item_external_id"].unique().tolist())

    selected_stores = _select_scope_ids(
        available_stores, store_ids, store_count, "store"
    )
    selected_items = _select_scope_ids(available_items, item_ids, item_count, "item")

    rng = random.Random(seed)
    suppliers = _build_demo_suppliers()

    item_supplier_map = {
        item_id: rng.choice(suppliers) for item_id in selected_items
    }
    item_order_constraints: dict[str, tuple[int, int]] = {}
    for item_id in selected_items:
        order_multiple = rng.choice(_ORDER_MULTIPLES)
        min_order_qty = order_multiple * rng.choice(_MOQ_PACK_COUNTS)
        item_order_constraints[item_id] = (min_order_qty, order_multiple)

    selected_pairs = [
        (store_id, item_id)
        for store_id in selected_stores
        for item_id in selected_items
    ]
    profiles = [
        STOCK_PROFILES[index % len(STOCK_PROFILES)]
        for index in range(len(selected_pairs))
    ]
    rng.shuffle(profiles)

    scoped_history = history.loc[
        history["store_external_id"].isin(selected_stores)
        & history["item_external_id"].isin(selected_items)
    ]
    window_start = pd.Timestamp(validated_start - timedelta(days=_CALIBRATION_WINDOW_DAYS))

    grouped_history = {
        key: group for key, group in scoped_history.groupby(
            ["store_external_id", "item_external_id"], sort=False
        )
    }

    sku_policies: list[SkuPolicy] = []
    for (store_id, item_id), profile in zip(selected_pairs, profiles):
        pair_history = grouped_history.get((store_id, item_id))
        if pair_history is None or pair_history.empty:
            raise ValueError(
                f"No pre-start sales history found for store-item pair "
                f"({store_id}, {item_id}) before {validated_start}."
            )

        recent = pair_history.loc[pair_history["sales_date"] >= window_start]
        calibration_rows = recent if not recent.empty else pair_history
        demand_values = calibration_rows["units_sold"]
        avg_daily_demand = float(demand_values.mean())

        supplier = item_supplier_map[item_id]
        min_order_qty, order_multiple = item_order_constraints[item_id]

        safety_stock = _calibrate_safety_stock(
            demand_values=demand_values,
            avg_daily_demand=avg_daily_demand,
            lead_time_days=supplier.lead_time_days,
        )
        initial_stock = _calibrate_initial_stock(
            avg_daily_demand=avg_daily_demand,
            profile=profile,
            lead_time_days=supplier.lead_time_days,
            review_period_days=supplier.review_period_days,
            rng=rng,
        )

        sku_policies.append(
            SkuPolicy(
                store_external_id=store_id,
                item_external_id=item_id,
                supplier_id=supplier.supplier_id,
                lead_time_days=supplier.lead_time_days,
                min_order_qty=min_order_qty,
                order_multiple=order_multiple,
                safety_stock=safety_stock,
                review_period_days=supplier.review_period_days,
                initial_stock=initial_stock,
                stock_profile=profile,
            )
        )

    return DemoScenario(
        scenario_id=scenario_id,
        seed=seed,
        start_date=validated_start,
        suppliers=suppliers,
        sku_policies=tuple(sku_policies),
    )


def initialize_demo_simulation(
    scenario: DemoScenario,
    pending_receipts: Sequence[ScheduledReceipt] = (),
) -> SimulationState:
    """Build a SimulationState from a DemoScenario at its start_date."""
    if not isinstance(scenario, DemoScenario):
        raise ValueError("scenario must be a DemoScenario instance.")

    initial_stock = {
        (policy.store_external_id, policy.item_external_id): policy.initial_stock
        for policy in scenario.sku_policies
    }
    return initialize_simulation_state(
        scenario_id=scenario.scenario_id,
        start_date=scenario.start_date,
        initial_stock=initial_stock,
        pending_receipts=pending_receipts,
    )
