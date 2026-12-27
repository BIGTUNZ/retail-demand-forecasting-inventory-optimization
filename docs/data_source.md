# Data Source Documentation

## Official Source

**Kaggle M5 Forecasting Accuracy Competition**

- **Link**: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
- **License**: Data is provided for non-commercial, educational purposes
- **Download**: Manual download from Kaggle (account required)

## Dataset Files

All required files must be downloaded from Kaggle and placed in `data/raw/`.

### 1. `calendar.csv`

**Purpose**: Provides calendar information linking day numbers to dates and special events.

**Schema**:
| Column | Type | Description |
|--------|------|-------------|
| `d` | int | Day number (d_1 to d_1969) |
| `date` | date | Calendar date (YYYY-MM-DD) |
| `wm_yr_wk` | int | Walmart year-week identifier |
| `weekday` | str | Day of week (Mon, Tue, ..., Sun) |
| `wday` | int | Day of week (1=Mon, ..., 7=Sun) |
| `month` | int | Month (1-12) |
| `year` | int | Year |
| `event_name_1` | str | Major holiday/event (e.g., "Thanksgiving", "Christmas", "Super Bowl", etc.) |
| `event_type_1` | str | Event type (e.g., "Holiday", "Sporting", "Cultural") |
| `event_name_2` | str | Secondary event (if applicable) |
| `event_type_2` | str | Secondary event type |
| `snap_CA`, `snap_TX`, `snap_WI` | binary | SNAP eligibility (1=SNAP benefits eligible, 0=not eligible) for each state |

**Rows**: 1,969 (one row per day)

**Key Insight**: 
- SNAP (Supplemental Nutrition Assistance Program) days are marked. Products affected by SNAP may show demand spikes on these dates.
- Calendar events (holidays, sports) may correlate with demand changes (e.g., Thanksgiving spike for certain products).

---

### 2. `sales_train_validation.csv`

**Purpose**: Historical sales data used for training and validation forecasts.

**Schema**:
| Column | Type | Description |
|--------|------|-------------|
| `id` | str | Unique identifier for product-store combination (format: `PROD_id_STORE_id`) |
| `item_id` | str | Product identifier (e.g., `HOBBIES_1_001`) |
| `dept_id` | str | Department identifier (e.g., `HOBBIES_1`) |
| `cat_id` | str | Category identifier (e.g., `HOBBIES`) |
| `store_id` | str | Store identifier (e.g., `CA_1`) |
| `state_id` | str | State code (CA, TX, WI) |
| `d_1`, `d_2`, ..., `d_1913` | int | Sales quantity for day 1 through day 1,913 |

**Rows**: 30,490 (product-store combinations)

**Coverage**: Days 1–1,913 (training period; 1,919 total columns)

**Data Types**: 
- Sales values are **non-negative integers** (units sold per day)
- **Zero values are common** – many products have multiple zero-demand days
- **No missing values** – all training days are represented (zeros represent no sales)

**Purpose in Analysis**:
- Days 1–1,913: Training data for EDA and model development

---

### 3. `sales_train_evaluation.csv`

**Purpose**: Historical sales data including the 28-day validation period (`d_1914`–`d_1941`).

**Schema**: Same metadata columns as `sales_train_validation.csv` (with `_evaluation` suffix on `id`), plus day columns `d_1`–`d_1941` (1,947 total columns).

**Coverage**: Days 1–1,941 (training + 28-day validation period)

**Rows**: 30,490

**Key Difference from `sales_train_validation.csv`**:
- Extends through day 1,941 (supplies the validation actuals for `d_1914`–`d_1941`)
- The hidden competition test period (`d_1942`–`d_1969`) is present in `calendar.csv` but not in these sales CSVs

**Purpose in Analysis**:
- Days 1–1,913: Training
- Days 1,914–1,941: Validation actuals used in Stage B and Stage C
- Days 1,942–1,969: Test (final evaluation, performance assessment)

---

### 4. `sell_prices.csv`

**Purpose**: Weekly product prices at store level (supports price-based features).

**Schema**:
| Column | Type | Description |
|--------|------|-------------|
| `store_id` | str | Store identifier |
| `item_id` | str | Product identifier |
| `wm_yr_wk` | int | Walmart year-week identifier (matches calendar.csv) |
| `sell_price` | float | Weekly selling price in USD |

**Rows**: ~6.8M rows (product-store-week combinations)

**Data Coverage**:
- Weekly granularity (not daily)
- Some product-store-week combinations may be missing (represents unavailable items or stock-outs)
- Prices vary across stores for the same product

**Usage**:
- Price changes can be indicators of promotions or demand shifts
- Can engineer features: price relative to baseline, price change from previous week, etc.

---

### 5. `sample_submission.csv`

**Purpose**: Template for submission format (reference only).

**Schema**:
| Column | Type | Description |
|--------|------|-------------|
| `id` | str | Identifier combining product, store, and forecast day |
| `F1`, `F2`, ..., `F28` | float | Forecast values for days 1–28 ahead |

**Format**: One row per product-store combination, 28 forecast columns.

**Example ID**: `PROD_id_STORE_id_evaluation` (indicates this is for the validation/test period)

---

## Data File Sizes (Actual)

| File | Size | Rows | Columns |
|------|------|------|---------|
| `calendar.csv` | ~0.10 MB | 1,969 | 14 |
| `sales_train_validation.csv` | ~114.5 MB | 30,490 | 1,919 |
| `sales_train_evaluation.csv` | ~116.1 MB | 30,490 | 1,947 |
| `sell_prices.csv` | ~194.0 MB | 6,841,121 | 4 |
| `sample_submission.csv` | ~5.0 MB | 60,980 | 29 |

**Total**: ~430 MB (uncompressed)

---

## Important Data Characteristics

### 1. **Sparse Time Series**
- Many product-store pairs have sporadic or seasonal demand
- Zero-sales days are common and legitimate (not missing data)
- Cannot assume every product sells every day

### 2. **Hierarchical Structure**
```
State (CA, TX, WI)
  └── Store (CA_1, CA_2, ..., WI_3)
      └── Category (HOBBIES, HOUSEHOLD, FOODS, etc.)
          └── Department (HOBBIES_1, HOBBIES_2, etc.)
              └── Product (HOBBIES_1_001, HOBBIES_1_002, etc.)
```
- Sales can be aggregated or disaggregated through this hierarchy
- Forecasts should ideally be coherent across levels (hierarchical reconciliation)

### 3. **Strong Seasonality**
- Weekly patterns (weekday effects)
- Seasonal patterns (holiday demand, back-to-school, etc.)
- Event-driven spikes (Black Friday, Thanksgiving, Super Bowl, etc.)

### 4. **Price Variations**
- Same product priced differently across stores
- Promotional pricing creates temporary demand shifts
- Weekly granularity means price-demand feature engineering must handle day-to-week mapping

### 5. **State-Level Effects (SNAP)**
- SNAP eligibility varies by state and day
- Food product sales likely sensitive to SNAP benefit timing
- Need to consider state-level confounds

---

## Data Quality Assumptions

### ✓ What We Trust
- Sales quantities are accurate unit counts
- Dates and day numbers are consistent
- Product IDs and store IDs are consistent across files
- Calendar information is complete (no missing days)

### ⚠ What Needs Validation
- Whether zero sales represent genuine zero demand or missing data/stock-outs
- Whether all product-store combinations have full history
- Potential data entry errors or outliers
- Price data completeness and accuracy

---

## Downloading and Storing Data

### Manual Download Process

1. **Visit Kaggle**: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
2. **Log in** to your Kaggle account (create one if needed)
3. **Accept competition rules** (if applicable)
4. **Download all files**:
   - `calendar.csv`
   - `sales_train_validation.csv`
   - `sales_train_evaluation.csv`
   - `sell_prices.csv`
   - `sample_submission.csv`

5. **Place in directory**: `data/raw/`
   - Exact path: `c:\Users\USER\Documents\portfolio\Data Science\Retail_Demand_Forecasting\data\raw\`

### Storage Notes
- **Never modify** original CSV files
- Keep raw files for reference and reproducibility
- Create copies in `data/interim/` for processing
- Derived datasets go in `data/processed/`
- Raw data is excluded from Git (see `.gitignore`)

---

## Alternative Data Access (Not Recommended)

**Kaggle CLI Alternative** (if you have `kaggle` CLI installed):
```powershell
kaggle competitions download -c m5-forecasting-accuracy -p .\data\raw\
```

However, the **manual download** approach is recommended to ensure you understand the data source and licensing.

---

## Citation and Licensing

**How to Cite This Dataset**:

Makridakis, Spyros, et al. (2022). "The M5 Accuracy Dataset: Results, Findings, and Methods." *International Journal of Forecasting*, 38(4), 1346-1364.

**License**: 
- Dataset provided for non-commercial, educational use
- If used for publication or business purposes, verify licensing terms on Kaggle

---

## References and Further Reading

1. **Official M5 Competition Page**: https://www.kaggle.com/competitions/m5-forecasting-accuracy
2. **M5 Papers**: Search "M5 forecasting" in academic databases (journal article linked above)
3. **Kaggle Discussions**: Forum discussions often contain data quality insights and feature engineering ideas

---

*Document Version: 1.0*  
*Last Updated: 2026-12-27*
