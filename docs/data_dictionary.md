# Data Dictionary

## Overview

This document defines all variables in the M5 Forecasting Accuracy dataset. For detailed information about data files and structures, see [`data_source.md`](data_source.md).

---

## `calendar.csv`

Calendar information linking day numbers to dates and special events.

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `d` | int | Day identifier (1–1,969) | 1, 500, 1969 |
| `date` | str (YYYY-MM-DD) | Calendar date | 2011-01-29, 2016-06-15 |
| `wm_yr_wk` | int | Walmart week number | 11101, 16625 |
| `weekday` | str | Day of week | Monday, Tuesday, ..., Sunday |
| `wday` | int | Numeric day of week | 1 (Mon) to 7 (Sun) |
| `month` | int | Month | 1–12 |
| `year` | int | Year | 2011–2016 |
| `event_name_1` | str | Major event/holiday | "New Year", "Thanksgiving", "Super Bowl", "Black Friday" |
| `event_type_1` | str | Event category | "Holiday", "Sporting", "Cultural" |
| `event_name_2` | str | Secondary event (if any) | "Ramadan", "Labor Day" |
| `event_type_2` | str | Secondary event type | "Holiday", "Religious" |
| `snap_CA` | int (0/1) | SNAP benefits day in California | 0 = No, 1 = Yes |
| `snap_TX` | int (0/1) | SNAP benefits day in Texas | 0 = No, 1 = Yes |
| `snap_WI` | int (0/1) | SNAP benefits day in Wisconsin | 0 = No, 1 = Yes |

**Notes**:
- SNAP (Supplemental Nutrition Assistance Program) days typically occur around 15th of month but vary by state
- Food product sales often spike on SNAP days
- Major events include holidays (New Year, Thanksgiving, Christmas) and sporting events (Super Bowl)

---

## `sales_train_validation.csv`

Historical daily sales data for training and validation periods.

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `id` | str | Unique product-store identifier | HOBBIES_1_001_CA_1_validation |
| `item_id` | str | Product identifier | HOBBIES_1_001, FOODS_1_123 |
| `dept_id` | str | Department identifier | HOBBIES_1, HOUSEHOLD_1, FOODS_1, FOODS_3 |
| `cat_id` | str | Product category | HOBBIES, HOUSEHOLD, FOODS |
| `store_id` | str | Store identifier | CA_1, TX_2, WI_3 |
| `state_id` | str | State code | CA, TX, WI |
| `d_1` to `d_1913` | int | Daily unit sales | 0, 1, 5, 123 |

**Data Characteristics**:
- Each row represents a unique product-store combination
- Columns `d_1` to `d_1913` contain daily sales quantities (1,913 day columns; 1,919 total columns)
- Sales values are non-negative integers (0 or more units)
- Zeros represent days with no sales (legitimate, not missing data)
- No missing values – all training days are present

**Coverage**:
- Days 1–1,913: Training period (~5.2 years)

**Hierarchy**:
```
State (CA: 4 stores, TX: 3 stores, WI: 3 stores)
  └── Store (10 stores total)
      └── Category (HOBBIES, HOUSEHOLD, FOODS)
          └── Department (7 departments: HOBBIES_1–2, HOUSEHOLD_1–2, FOODS_1–3)
              └── Product (3,049 unique items)
```

**Total Rows**: 30,490 unique product-store combinations

---

## `sales_train_evaluation.csv`

Historical daily sales data for training and validation periods.

| Column | Type | Description |
|--------|------|-------------|
| All metadata columns identical to `sales_train_validation.csv` (`id` suffix `_evaluation`) | | |
| `d_1` to `d_1941` | int | Daily unit sales (extends through the 28-day validation period) |

**Coverage**:
- Days 1–1,913: Training period
- Days 1,914–1,941: Validation period (28 days) ← Available in this file, not in `sales_train_validation.csv`

**Purpose**: 
- Supplies held-out validation actuals (`d_1914`–`d_1941`) for retrospective model evaluation
- Align rows with `sales_train_validation.csv` using `['item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']` (since `id` ends with `_validation` vs. `_evaluation`)

**Total Rows**: 30,490

---

## `sell_prices.csv`

Weekly product-level pricing by store.

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `store_id` | str | Store identifier | CA_1, TX_2, WI_3 |
| `item_id` | str | Product identifier | HOBBIES_1_001 |
| `wm_yr_wk` | int | Walmart week number (matches calendar.csv) | 11101, 16625 |
| `sell_price` | float | Weekly selling price (USD) | 2.50, 15.99 |

**Data Characteristics**:
- Weekly granularity (not daily)
- Some product-store-week combinations may be missing (represents unavailable items or stock-outs)
- Prices may vary by store for the same product
- Prices may vary by week for the same product at same store

**Total Rows**: ~6.8 million

**Usage**:
- Price changes can indicate promotions or regular pricing updates
- Can create features: price relative to baseline, price change from previous week, promotional intensity
- Link to calendar via `wm_yr_wk` to map weekly prices to daily sales

---

## `sample_submission.csv`

Template showing expected submission format (reference only).

| Column | Type | Description |
|--------|------|-------------|
| `id` | str | Identifier (product-store-forecast-type) | HOBBIES_1_001_CA_1_evaluation |
| `F1` to `F28` | float | Forecast for 28 days ahead | 10.5, 25.3, 0.0 |

**Format**:
- One row per product-store combination
- 28 forecast columns (one per day ahead)
- ID includes `_evaluation` suffix to indicate this is for validation/test forecasts

**Notes**:
- Forecasts can be non-integer values (decimals acceptable)
- Forecasts must be non-negative
- No constraints on forecast values (can be fractions or large numbers)

---

## Derived Features (For Reference)

These features will be **created during analysis** and are not in raw data:

### Time-Based Features
| Feature | Description | Range |
|---------|-------------|-------|
| `is_weekend` | Binary: weekend day | 0, 1 |
| `day_of_month` | Day within month | 1–31 |
| `week_of_year` | Week within year (ISO) | 1–53 |
| `is_month_start` | First 3 days of month | 0, 1 |
| `is_month_end` | Last 3 days of month | 0, 1 |

### Lag Features (for ML)
| Feature | Description |
|---------|-------------|
| `sales_lag_1` to `sales_lag_365` | Sales from N days ago |
| `sales_roll_mean_7` | 7-day rolling average |
| `sales_roll_mean_30` | 30-day rolling average |
| `sales_roll_std_7` | 7-day rolling standard deviation |

### Price Features
| Feature | Description |
|---------|-------------|
| `price_change` | Weekly price change |
| `price_relative_to_baseline` | Price / median price for product-store |
| `is_promotional` | Binary: price below typical | 

### Category Features
| Feature | Description |
|---------|-------------|
| `is_food` | Binary: food category | 
| `affected_by_snap` | Binary: sensitive to SNAP benefits |

### Event Features
| Feature | Description |
|---------|-------------|
| `is_holiday` | Binary: official holiday |
| `is_snap_eligible_day` | Binary: SNAP benefit day in that state |

---

## Missing Data and Zeroes

### Important Distinction

**Zero Sales ≠ Missing Data**

- A sales value of `0` means no units were sold on that day (legitimate)
- This is **not** missing data and should **not** be imputed
- Many products naturally have zero-demand days

**What's NOT in the data**:
- No missing values (`NaN`, `NULL`) in sales values or `sell_prices.csv` (calendar event columns are legitimately empty on non-event days)
- `sales_train_validation.csv` has all 1,913 training days (`d_1`–`d_1913`) and `sales_train_evaluation.csv` has 1,941 days (`d_1`–`d_1941`) for all 30,490 product-store combinations
- `calendar.csv` extends through `d_1969` (1,969 days) to support the competition test horizon

---

## Data Quality Checks

### Validation Rules

Before using data:

1. **Calendar Completeness**
   - Should have exactly 1,969 rows (d_1 to d_1969)
   - Dates should be sequential and no gaps
   
2. **Sales Data Consistency**
   - Should have 30,490 rows (product-store combinations)
   - `sales_train_validation.csv` should have 1,913 day columns (d_1 to d_1913; 1,919 total columns)
   - `sales_train_evaluation.csv` should have 1,941 day columns (d_1 to d_1941; 1,947 total columns)
   - All sales values should be non-negative integers (≥ 0)
   - No `NaN` or missing values

3. **Price Data Integrity**
   - Prices should be positive floats (> 0)
   - `wm_yr_wk` should match calendar values
   - Some product-store-week combinations may be intentionally missing

4. **Hierarchy Consistency**
   - All products should belong to exactly one department
   - All departments should belong to exactly one category
   - All products should be associated with exactly one state

---

## References

- **M5 Competition Paper**: Makridakis, Spyros, et al. (2022). "The M5 Accuracy Dataset: Results, Findings, and Methods." *International Journal of Forecasting*, 38(4), 1346-1364.
- **Kaggle Dataset**: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

---

*Document Version: 1.0*  
*Last Updated: 2026-12-27*
