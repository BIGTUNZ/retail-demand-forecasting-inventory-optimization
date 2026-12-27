"""
Inventory Optimization Engine for Retail Demand Forecasting (Stage C).

Converts product-store daily demand forecasts into transparent, periodic-review
(R, S) replenishment recommendations and runs a retrospective inventory simulation
against actual validation demand.

Note on data vs assumptions:
- Demand forecasts and actual validation demand come from Stage B outputs
  (reports/metrics/baseline_validation_predictions.csv).
- Supplier lead time, target service level, review period, and opening inventory
  are configurable policy/simulation assumptions — NOT actual Walmart inventory data.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

ID_COLS = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
PROJ_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class InventoryPolicyConfig:
    """Configurable parameters for periodic-review inventory policy and simulation."""

    lead_time_days: int = 7
    service_level: float = 0.95
    review_period_days: int = 7
    initial_inventory_days: float = 7.0
    initial_inventory_override: float | None = None
    forecast_col: str = 'lightgbm'

    def validate(self) -> None:
        if isinstance(self.lead_time_days, bool) or self.lead_time_days <= 0:
            raise ValueError(f'lead_time_days must be a positive integer, got {self.lead_time_days!r}.')
        if not (0.0 < self.service_level < 1.0) or not math.isfinite(self.service_level):
            raise ValueError(f'service_level must be strictly between 0 and 1, got {self.service_level!r}.')
        if isinstance(self.review_period_days, bool) or self.review_period_days < 0:
            raise ValueError(f'review_period_days must be a non-negative integer, got {self.review_period_days!r}.')
        if not math.isfinite(self.initial_inventory_days) or self.initial_inventory_days < 0:
            raise ValueError(
                f'initial_inventory_days must be finite and >= 0, got {self.initial_inventory_days!r}.'
            )
        if self.initial_inventory_override is not None:
            if not math.isfinite(self.initial_inventory_override) or self.initial_inventory_override < 0:
                raise ValueError(
                    f'initial_inventory_override must be finite and >= 0, got {self.initial_inventory_override!r}.'
                )
        if not self.forecast_col:
            raise ValueError('forecast_col must be a non-empty column name.')


def service_level_to_z(service_level: float) -> float:
    """Convert cycle service level (0 < p < 1) to standard normal z-score."""
    if not (0.0 < service_level < 1.0) or not math.isfinite(service_level):
        raise ValueError(f'service_level must be strictly between 0 and 1, got {service_level!r}.')
    return float(NormalDist().inv_cdf(service_level))


def _validate_demand_array(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f'{name} must be a non-empty 1D array.')
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} contains NaN or infinite values.')
    if np.any(arr < 0):
        raise ValueError(f'{name} contains negative values, which are invalid for demand.')
    return arr


def calculate_safety_stock(
    demand_std: float,
    lead_time_days: int,
    service_level: float,
    review_period_days: int = 0,
) -> float:
    """
    Calculate safety stock using the standard normal approximation over the
    protection period (lead_time_days + review_period_days):

        SS = z(service_level) * demand_std * sqrt(lead_time_days + review_period_days)

    Uses demand variability across the daily forecast horizon as a practical proxy
    for daily demand standard deviation when future forecast errors are unavailable.
    """
    if not math.isfinite(demand_std) or demand_std < 0:
        raise ValueError(f'demand_std must be finite and >= 0, got {demand_std!r}.')
    if lead_time_days <= 0:
        raise ValueError(f'lead_time_days must be > 0, got {lead_time_days!r}.')
    if review_period_days < 0:
        raise ValueError(f'review_period_days must be >= 0, got {review_period_days!r}.')
    z = service_level_to_z(service_level)
    protection_days = lead_time_days + review_period_days
    return float(z * demand_std * math.sqrt(protection_days))


def calculate_reorder_point(
    avg_daily_demand: float,
    lead_time_days: int,
    safety_stock: float,
) -> float:
    """
    Calculate reorder point (ROP):

        ROP = avg_daily_demand * lead_time_days + safety_stock
    """
    if not math.isfinite(avg_daily_demand) or avg_daily_demand < 0:
        raise ValueError(f'avg_daily_demand must be finite and >= 0, got {avg_daily_demand!r}.')
    if lead_time_days <= 0:
        raise ValueError(f'lead_time_days must be > 0, got {lead_time_days!r}.')
    if not math.isfinite(safety_stock) or safety_stock < 0:
        raise ValueError(f'safety_stock must be finite and >= 0, got {safety_stock!r}.')
    return float(avg_daily_demand * lead_time_days + safety_stock)


def calculate_replenishment_qty(
    target_stock_level: float,
    inventory_position: float,
) -> float:
    """
    Calculate non-negative replenishment order quantity to bring inventory position
    up to the target stock level:

        Q = max(0, target_stock_level - inventory_position)
    """
    if not math.isfinite(target_stock_level) or target_stock_level < 0:
        raise ValueError(f'target_stock_level must be finite and >= 0, got {target_stock_level!r}.')
    if not math.isfinite(inventory_position) or inventory_position < 0:
        raise ValueError(f'inventory_position must be finite and >= 0, got {inventory_position!r}.')
    return float(max(0.0, target_stock_level - inventory_position))


def compute_series_policy(
    forecast_demand: np.ndarray,
    config: InventoryPolicyConfig,
) -> dict[str, float]:
    """Compute transparent inventory policy metrics for a single product-store series."""
    config.validate()
    fc = _validate_demand_array(forecast_demand, 'forecast_demand')

    avg_daily_demand = float(np.mean(fc))
    demand_std = float(np.std(fc, ddof=1)) if fc.size > 1 else 0.0
    lead_time_demand = float(avg_daily_demand * config.lead_time_days)
    safety_stock = calculate_safety_stock(
        demand_std=demand_std,
        lead_time_days=config.lead_time_days,
        service_level=config.service_level,
        review_period_days=config.review_period_days,
    )
    reorder_point = calculate_reorder_point(
        avg_daily_demand=avg_daily_demand,
        lead_time_days=config.lead_time_days,
        safety_stock=safety_stock,
    )
    # Order-up-to target stock covers lead time + review period + safety stock
    target_stock_level = float(
        avg_daily_demand * (config.lead_time_days + config.review_period_days) + safety_stock
    )
    initial_inventory = (
        float(config.initial_inventory_override)
        if config.initial_inventory_override is not None
        else float(avg_daily_demand * config.initial_inventory_days)
    )
    recommended_order_qty = calculate_replenishment_qty(target_stock_level, initial_inventory)

    return {
        'avg_daily_demand': avg_daily_demand,
        'lead_time_demand': lead_time_demand,
        'demand_std': demand_std,
        'safety_stock': safety_stock,
        'reorder_point': reorder_point,
        'target_stock_level': target_stock_level,
        'initial_inventory_simulated': initial_inventory,
        'recommended_order_qty': recommended_order_qty,
    }


def simulate_series_inventory(
    forecast_demand: np.ndarray,
    actual_demand: np.ndarray,
    config: InventoryPolicyConfig,
) -> dict[str, float | int]:
    """
    Run a retrospective day-by-day periodic-review (R, S) inventory simulation.

    Timing convention on each day t:
    1. Any scheduled replenishment arriving on day t enters on-hand inventory.
    2. On review days (every review_period_days starting on day 0), an order of
       max(0, target_stock_level - (on_hand + on_order)) is placed and scheduled
       to arrive on day t + lead_time_days.
    3. Actual validation demand is observed and fulfilled up to available on_hand.
    4. Ending on-hand inventory is recorded.

    Estimated excess inventory is defined as max(0, ending_inventory - reorder_point),
    measuring ending units held above lead-time demand plus safety stock.
    """
    policy = compute_series_policy(forecast_demand, config)
    fc = _validate_demand_array(forecast_demand, 'forecast_demand')
    act = _validate_demand_array(actual_demand, 'actual_demand')
    if fc.size != act.size:
        raise ValueError(f'forecast_demand length ({fc.size}) != actual_demand length ({act.size}).')

    horizon = act.size
    on_hand = policy['initial_inventory_simulated']
    target_stock = policy['target_stock_level']
    arrivals = np.zeros(horizon, dtype=np.float64)
    on_order = 0.0

    total_ordered = 0.0
    total_received = 0.0
    total_fulfilled = 0.0
    total_unfulfilled = 0.0
    stockout_days = 0
    inv_history = np.zeros(horizon, dtype=np.float64)

    review_every = config.review_period_days
    for t in range(horizon):
        if arrivals[t] > 0.0:
            qty_in = arrivals[t]
            on_hand += qty_in
            on_order = max(0.0, on_order - qty_in)
            total_received += qty_in

        # Place periodic-review order (if review_period_days == 0, review daily like continuous check)
        is_review_day = True if review_every == 0 else (t % review_every == 0)
        if is_review_day:
            inv_position = on_hand + on_order
            order_qty = calculate_replenishment_qty(target_stock, inv_position)
            if order_qty > 0.0:
                total_ordered += order_qty
                on_order += order_qty
                arrival_day = t + config.lead_time_days
                if arrival_day < horizon:
                    arrivals[arrival_day] += order_qty

        demand_t = act[t]
        fulfilled_t = min(on_hand, demand_t)
        unfulfilled_t = demand_t - fulfilled_t
        on_hand -= fulfilled_t

        total_fulfilled += fulfilled_t
        total_unfulfilled += unfulfilled_t
        if unfulfilled_t > 1e-9:
            stockout_days += 1

        inv_history[t] = on_hand

    total_actual = float(np.sum(act))
    fill_rate_pct = (total_fulfilled / total_actual * 100.0) if total_actual > 0.0 else 100.0
    ending_inventory = float(on_hand)
    estimated_excess = float(max(0.0, ending_inventory - policy['reorder_point']))

    return {
        **policy,
        'total_forecast_demand': float(np.sum(fc)),
        'total_actual_demand': total_actual,
        'fulfilled_demand': float(total_fulfilled),
        'unfulfilled_demand': float(total_unfulfilled),
        'fill_rate_pct': float(fill_rate_pct),
        'stockout_days': int(stockout_days),
        'average_inventory': float(np.mean(inv_history)),
        'ending_inventory': ending_inventory,
        'ending_on_order': float(on_order),
        'total_replenishment_ordered': float(total_ordered),
        'total_replenishment_received': float(total_received),
        'estimated_excess_inventory': estimated_excess,
    }


def optimize_inventory_table(
    predictions_df: pd.DataFrame,
    config: InventoryPolicyConfig,
) -> pd.DataFrame:
    """
    Generate per-series inventory recommendations and retrospective simulation metrics
    from a long-format predictions DataFrame.
    """
    config.validate()
    required_cols = set(ID_COLS + ['horizon', 'actual', config.forecast_col])
    missing = sorted(required_cols - set(predictions_df.columns))
    if missing:
        raise ValueError(f'Missing required columns in predictions DataFrame: {missing}')

    ordered_df = predictions_df.sort_values(['id', 'horizon'], kind='stable')
    rows: list[dict[str, Any]] = []

    for _, group in ordered_df.groupby('id', sort=False):
        meta = group.iloc[0]
        sim = simulate_series_inventory(
            forecast_demand=group[config.forecast_col].to_numpy(dtype=np.float64),
            actual_demand=group['actual'].to_numpy(dtype=np.float64),
            config=config,
        )
        row = {col: meta[col] for col in ID_COLS}
        row['forecast_source'] = config.forecast_col
        row['lead_time_days'] = config.lead_time_days
        row['service_level'] = config.service_level
        row['review_period_days'] = config.review_period_days
        row.update(sim)
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_simulation(
    rec_df: pd.DataFrame,
    config: InventoryPolicyConfig,
    validation_period: str = 'd_1914 to d_1941',
) -> dict[str, Any]:
    """Aggregate portfolio-level inventory simulation summary metrics."""
    total_actual = float(rec_df['total_actual_demand'].sum())
    total_fulfilled = float(rec_df['fulfilled_demand'].sum())
    total_unfulfilled = float(rec_df['unfulfilled_demand'].sum())
    portfolio_fill_rate = (total_fulfilled / total_actual * 100.0) if total_actual > 0.0 else 100.0
    zero_actual_series = int((rec_df['total_actual_demand'] == 0).sum())
    series_with_stockouts = int((rec_df['stockout_days'] > 0).sum())

    cat_summary: dict[str, dict[str, float | int]] = {}
    for cat_id, grp in rec_df.groupby('cat_id', sort=True):
        cat_act = float(grp['total_actual_demand'].sum())
        cat_ful = float(grp['fulfilled_demand'].sum())
        cat_summary[str(cat_id)] = {
            'series_count': int(len(grp)),
            'total_actual_demand': round(cat_act, 2),
            'unfulfilled_demand': round(float(grp['unfulfilled_demand'].sum()), 2),
            'portfolio_fill_rate_pct': round((cat_ful / cat_act * 100.0) if cat_act > 0 else 100.0, 2),
            'stockout_days': int(grp['stockout_days'].sum()),
            'ending_inventory': round(float(grp['ending_inventory'].sum()), 2),
            'estimated_excess_inventory': round(float(grp['estimated_excess_inventory'].sum()), 2),
        }

    return {
        'forecast_source': config.forecast_col,
        'series_count': int(len(rec_df)),
        'horizon_days': 28,
        'validation_period': validation_period,
        'series_with_zero_actual_demand': zero_actual_series,
        'series_with_any_stockout': series_with_stockouts,
        'total_forecast_demand': round(float(rec_df['total_forecast_demand'].sum()), 2),
        'total_actual_demand': round(total_actual, 2),
        'total_fulfilled_demand': round(total_fulfilled, 2),
        'total_unfulfilled_demand': round(total_unfulfilled, 2),
        'portfolio_fill_rate_pct': round(portfolio_fill_rate, 2),
        'mean_series_fill_rate_pct': round(float(rec_df['fill_rate_pct'].mean()), 2),
        'total_stockout_days': int(rec_df['stockout_days'].sum()),
        'mean_stockout_days_per_series': round(float(rec_df['stockout_days'].mean()), 2),
        'total_initial_inventory_simulated': round(float(rec_df['initial_inventory_simulated'].sum()), 2),
        'total_safety_stock': round(float(rec_df['safety_stock'].sum()), 2),
        'total_recommended_day1_order_qty': round(float(rec_df['recommended_order_qty'].sum()), 2),
        'total_replenishment_ordered': round(float(rec_df['total_replenishment_ordered'].sum()), 2),
        'total_replenishment_received': round(float(rec_df['total_replenishment_received'].sum()), 2),
        'total_average_inventory': round(float(rec_df['average_inventory'].sum()), 2),
        'total_ending_inventory': round(float(rec_df['ending_inventory'].sum()), 2),
        'total_ending_on_order': round(float(rec_df['ending_on_order'].sum()), 2),
        'total_estimated_excess_inventory': round(float(rec_df['estimated_excess_inventory'].sum()), 2),
        'by_category': cat_summary,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Stage C: Inventory Optimization Engine')
    parser.add_argument(
        '--predictions',
        type=Path,
        default=PROJ_ROOT / 'reports' / 'metrics' / 'baseline_validation_predictions.csv',
    )
    parser.add_argument('--lead-time', type=int, default=7)
    parser.add_argument('--service-level', type=float, default=0.95)
    parser.add_argument('--review-period', type=int, default=7)
    parser.add_argument('--initial-inventory-days', type=float, default=7.0)
    parser.add_argument('--initial-inventory-override', type=float, default=None)
    parser.add_argument('--forecast-col', type=str, default='lightgbm')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = InventoryPolicyConfig(
        lead_time_days=args.lead_time,
        service_level=args.service_level,
        review_period_days=args.review_period,
        initial_inventory_days=args.initial_inventory_days,
        initial_inventory_override=args.initial_inventory_override,
        forecast_col=args.forecast_col,
    )
    config.validate()

    predictions_df = pd.read_csv(args.predictions)
    rec_df = optimize_inventory_table(predictions_df, config)
    primary_summary = summarize_simulation(rec_df, config)

    # Also evaluate Seasonal Naive under the identical policy assumptions for reference
    reference_summary: dict[str, Any] | None = None
    if 'seasonal_naive' in predictions_df.columns and config.forecast_col != 'seasonal_naive':
        sn_cfg = InventoryPolicyConfig(
            lead_time_days=config.lead_time_days,
            service_level=config.service_level,
            review_period_days=config.review_period_days,
            initial_inventory_days=config.initial_inventory_days,
            initial_inventory_override=config.initial_inventory_override,
            forecast_col='seasonal_naive',
        )
        sn_rec_df = optimize_inventory_table(predictions_df, sn_cfg)
        reference_summary = summarize_simulation(sn_rec_df, sn_cfg)

    metrics_dir = PROJ_ROOT / 'reports' / 'metrics'
    metrics_dir.mkdir(parents=True, exist_ok=True)

    rec_path = metrics_dir / 'inventory_recommendations.csv'
    rec_df.to_csv(rec_path, index=False)

    summary_payload = {
        'stage': 'C - Inventory Optimization Engine',
        'simulation_type': 'retrospective_simulation_not_actual_walmart_inventory',
        'actual_dataset_basis': {
            'source_predictions_file': str(args.predictions.relative_to(PROJ_ROOT))
            if args.predictions.is_relative_to(PROJ_ROOT)
            else str(args.predictions),
            'validation_period': 'd_1914 to d_1941',
            'date_range': f'{predictions_df["date"].min()} to {predictions_df["date"].max()}',
            'series_count': int(predictions_df['id'].nunique()),
            'actual_demand_source': 'sales_train_evaluation.csv (d_1914 to d_1941)',
            'forecast_source': config.forecast_col,
        },
        'simulated_assumptions': {
            **asdict(config),
            'z_score': round(service_level_to_z(config.service_level), 6),
            'opening_inventory_rule': (
                f'fixed {config.initial_inventory_override} units per series'
                if config.initial_inventory_override is not None
                else f'{config.initial_inventory_days} days of forecast average daily demand'
            ),
            'review_policy': 'periodic-review order-up-to (R, S)',
        },
        'formulas': {
            'avg_daily_demand': 'mean(forecast_demand[1..H])',
            'lead_time_demand': 'avg_daily_demand * lead_time_days',
            'demand_std': 'sample std(forecast_demand[1..H], ddof=1)',
            'safety_stock': 'z(service_level) * demand_std * sqrt(lead_time_days + review_period_days)',
            'reorder_point': 'avg_daily_demand * lead_time_days + safety_stock',
            'target_stock_level': 'avg_daily_demand * (lead_time_days + review_period_days) + safety_stock',
            'recommended_order_qty': 'max(0, target_stock_level - inventory_position)',
            'estimated_excess_inventory': 'max(0, ending_inventory - reorder_point)',
        },
        'primary_policy_results': primary_summary,
        'reference_seasonal_naive_policy_results': reference_summary,
        'limitations': [
            'Simulated inventory figures are retrospective estimates, NOT actual Walmart historical inventory.',
            'Opening inventory, supplier lead time, review period, and service level are configurable assumptions.',
            'Safety stock uses variability of the daily forecast profile as a proxy rather than out-of-sample forecast error variance.',
            'Evaluated on the 300 top-volume Stage B series only — not representative of the full 30,490-series M5 dataset.',
            'Assumes deterministic lead time, no minimum order quantities (MOQs), no case packs, no holding/stockout cost optimization, and no shelf-life constraints.',
            'Series with zero actual sales during d_1914 to d_1941 (e.g., temporary stockouts or discontinued items) may show elevated simulated excess inventory when forecasts are positive.',
        ],
    }

    summary_path = metrics_dir / 'inventory_simulation_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary_payload, f, indent=2)

    print(f'Saved recommendations: {rec_path} ({len(rec_df)} rows, {len(rec_df.columns)} cols)')
    print(f'Saved summary:         {summary_path}')
    print(f'\nPrimary Policy ({config.forecast_col}):')
    print(f'  Portfolio fill rate:        {primary_summary["portfolio_fill_rate_pct"]:.2f}%')
    print(f'  Total actual demand:        {primary_summary["total_actual_demand"]:,.1f}')
    print(f'  Total unfulfilled demand:   {primary_summary["total_unfulfilled_demand"]:,.1f}')
    print(f'  Total stockout days:        {primary_summary["total_stockout_days"]:,} (series affected: {primary_summary["series_with_any_stockout"]}/{primary_summary["series_count"]})')
    print(f'  Total avg inventory:        {primary_summary["total_average_inventory"]:,.1f}')
    print(f'  Total ending inventory:     {primary_summary["total_ending_inventory"]:,.1f}')
    print(f'  Total excess inventory:     {primary_summary["total_estimated_excess_inventory"]:,.1f}')
    print(f'  Total ordered / received:   {primary_summary["total_replenishment_ordered"]:,.1f} / {primary_summary["total_replenishment_received"]:,.1f}')


if __name__ == '__main__':
    main()
