"""Focused unit tests for src/inventory_optimization.py."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from inventory_optimization import (  # noqa: E402
    InventoryPolicyConfig,
    calculate_reorder_point,
    calculate_replenishment_qty,
    calculate_safety_stock,
    compute_series_policy,
    service_level_to_z,
    simulate_series_inventory,
)


class TestInventoryOptimization(unittest.TestCase):
    def test_safety_stock_calculation(self) -> None:
        z_95 = service_level_to_z(0.95)
        expected = z_95 * 4.0 * math.sqrt(7 + 7)
        actual = calculate_safety_stock(
            demand_std=4.0,
            lead_time_days=7,
            service_level=0.95,
            review_period_days=7,
        )
        self.assertAlmostEqual(z_95, 1.6448536, places=5)
        self.assertAlmostEqual(actual, expected, places=8)

        # Zero review period reduces protection period to lead time only
        actual_no_review = calculate_safety_stock(4.0, 7, 0.95, review_period_days=0)
        self.assertAlmostEqual(actual_no_review, z_95 * 4.0 * math.sqrt(7), places=8)

    def test_reorder_point_calculation(self) -> None:
        rop = calculate_reorder_point(avg_daily_demand=10.0, lead_time_days=7, safety_stock=15.5)
        self.assertAlmostEqual(rop, 85.5, places=8)

    def test_replenishment_quantity(self) -> None:
        self.assertAlmostEqual(calculate_replenishment_qty(150.0, 60.0), 90.0, places=8)
        self.assertAlmostEqual(calculate_replenishment_qty(150.0, 150.0), 0.0, places=8)

    def test_non_negative_order_quantities(self) -> None:
        # Overstocked position returns 0, never negative
        self.assertEqual(calculate_replenishment_qty(100.0, 250.0), 0.0)

        cfg = InventoryPolicyConfig(
            lead_time_days=7,
            service_level=0.95,
            review_period_days=7,
            initial_inventory_override=5000.0,
        )
        policy = compute_series_policy(np.full(28, 10.0), cfg)
        self.assertEqual(policy['recommended_order_qty'], 0.0)

    def test_zero_demand_product(self) -> None:
        cfg = InventoryPolicyConfig(lead_time_days=7, service_level=0.95, review_period_days=7)
        zeros = np.zeros(28, dtype=np.float64)
        sim = simulate_series_inventory(zeros, zeros, cfg)

        self.assertEqual(sim['avg_daily_demand'], 0.0)
        self.assertEqual(sim['lead_time_demand'], 0.0)
        self.assertEqual(sim['demand_std'], 0.0)
        self.assertEqual(sim['safety_stock'], 0.0)
        self.assertEqual(sim['reorder_point'], 0.0)
        self.assertEqual(sim['target_stock_level'], 0.0)
        self.assertEqual(sim['recommended_order_qty'], 0.0)
        self.assertEqual(sim['total_replenishment_ordered'], 0.0)
        self.assertEqual(sim['stockout_days'], 0)
        self.assertEqual(sim['unfulfilled_demand'], 0.0)
        self.assertEqual(sim['fill_rate_pct'], 100.0)
        self.assertEqual(sim['ending_inventory'], 0.0)
        self.assertEqual(sim['estimated_excess_inventory'], 0.0)

    def test_invalid_input_handling(self) -> None:
        with self.assertRaises(ValueError):
            InventoryPolicyConfig(lead_time_days=0).validate()
        with self.assertRaises(ValueError):
            InventoryPolicyConfig(service_level=1.0).validate()
        with self.assertRaises(ValueError):
            InventoryPolicyConfig(service_level=0.0).validate()
        with self.assertRaises(ValueError):
            InventoryPolicyConfig(review_period_days=-1).validate()
        with self.assertRaises(ValueError):
            InventoryPolicyConfig(initial_inventory_days=-2.0).validate()
        with self.assertRaises(ValueError):
            InventoryPolicyConfig(initial_inventory_override=-5.0).validate()

        cfg = InventoryPolicyConfig()
        with self.assertRaises(ValueError):
            compute_series_policy(np.array([1.0, -2.0, 3.0]), cfg)
        with self.assertRaises(ValueError):
            compute_series_policy(np.array([1.0, np.nan, 3.0]), cfg)
        with self.assertRaises(ValueError):
            compute_series_policy(np.array([]), cfg)
        with self.assertRaises(ValueError):
            simulate_series_inventory(np.ones(10), np.ones(9), cfg)
        with self.assertRaises(ValueError):
            calculate_safety_stock(-1.0, 7, 0.95)
        with self.assertRaises(ValueError):
            calculate_replenishment_qty(10.0, -1.0)

    def test_simulation_inventory_balance(self) -> None:
        cfg = InventoryPolicyConfig(
            lead_time_days=7,
            service_level=0.95,
            review_period_days=7,
            initial_inventory_days=7.0,
        )
        fc = np.array([10.0, 12.0, 8.0, 15.0] * 7)
        act = np.array([11.0, 14.0, 7.0, 13.0] * 7)
        sim = simulate_series_inventory(fc, act, cfg)

        lhs = sim['initial_inventory_simulated'] + sim['total_replenishment_received'] - sim['fulfilled_demand']
        self.assertAlmostEqual(lhs, sim['ending_inventory'], places=6)
        self.assertGreaterEqual(sim['recommended_order_qty'], 0.0)
        self.assertGreaterEqual(sim['ending_inventory'], 0.0)
        self.assertAlmostEqual(
            sim['fulfilled_demand'] + sim['unfulfilled_demand'],
            sim['total_actual_demand'],
            places=6,
        )


if __name__ == '__main__':
    unittest.main(verbosity=2)
