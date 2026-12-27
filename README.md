# Retail Demand Forecasting & Inventory Optimization

An end-to-end Data Science portfolio project built on the **Kaggle M5 Forecasting – Accuracy** Walmart dataset. It combines full-dataset exploratory data analysis, leak-free baseline demand forecasting, a configurable periodic-review inventory optimization engine, and an interactive Streamlit dashboard.

---

## 1. Project Overview

This repository demonstrates how historical daily retail sales can be analyzed, forecasted over a 28-day horizon, and translated into actionable replenishment recommendations for store and inventory managers.

**Completed Pipeline Stages:**
- **Stage A — Exploratory Data Analysis:** Full-dataset analysis of **all 30,490 product-store series × 1,913 training days** (`58,327,370` observations) in an executed Jupyter notebook.
- **Stage B — Baseline Forecasting:** Chronological, leak-free comparison between a weekly **Seasonal Naive** baseline and a global recursive **LightGBM** model on **300 top-volume product-store series** (`d_1914`–`d_1941`).
- **Stage C — Inventory Optimization Engine:** Reusable periodic-review `(R, S)` safety-stock, reorder-point, and replenishment simulator evaluated retrospectively against actual validation demand.
- **Stage D — Interactive Streamlit Dashboard:** Multi-tab Plotly/Streamlit application connecting the Stage B forecasts and Stage C inventory engine for non-technical decision-makers.

---

## 2. Business Problem

Retail stores balance two competing costs every day:
- **Stockouts** (unfulfilled demand, lost sales, and poor customer experience) when replenishment lags demand spikes.
- **Excess inventory** (tied-up working capital, storage overhead, and spoilage/markdown risk) when orders overshoot slow or intermittent demand.

Accurate short-horizon demand forecasts—paired with transparent safety-stock and replenishment rules—help turn historical point-of-sale data into disciplined ordering decisions.

---

## 3. Project Objectives

1. Understand demand sparsity, seasonality, hierarchy, calendar events, SNAP effects, and price variation across the M5 dataset.
2. Establish honest, leakage-free 28-day forecasting baselines using chronological splits and M5-aligned error metrics.
3. Convert daily forecasts into configurable, non-negative replenishment recommendations using transparent inventory formulas.
4. Provide unit-tested Python modules and an interactive dashboard ready for stakeholder walkthroughs.

---

## 4. Dataset Source

- **Source:** [Kaggle M5 Forecasting – Accuracy Competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
- **Access:** Raw CSV files are **not committed** to this repository (excluded via `.gitignore` because individual sales and price files exceed GitHub's 100 MB limit). Download them manually from Kaggle and place them in `data/raw/`.

---

## 5. Dataset Structure and Scope

| File | Dimensions | Time Span | Role in This Project |
|---|---:|---|---|
| `calendar.csv` | 1,969 rows × 14 cols | `d_1`–`d_1969` (`2011-01-29` to `2016-06-19`) | Dates, weekdays, events, state SNAP flags |
| `sell_prices.csv` | 6,841,121 rows × 4 cols | 282 weeks (`11101`–`11621`) | Weekly SKU-store selling prices |
| `sales_train_validation.csv` | 30,490 rows × 1,919 cols | `d_1`–`d_1913` (1,913 days) | Training history (EDA + Stage B training) |
| `sales_train_evaluation.csv` | 30,490 rows × 1,947 cols | `d_1`–`d_1941` (1,941 days) | Validation actuals (`d_1914`–`d_1941`) |

**Hierarchy:** 3 states (`CA`, `TX`, `WI`) · 10 stores · 3 categories (`FOODS`, `HOUSEHOLD`, `HOBBIES`) · 7 departments · 3,049 unique items · 30,490 product-store series.

**Evaluation Scope Disclosure:**
- **EDA (Stage A)** covers **all 30,490 product-store series** across `d_1`–`d_1913`.
- **Model Validation (Stage B)** and **Inventory Simulation (Stage C)** cover **300 top-volume product-store series** selected using training-period volume (`d_1`–`d_1913`) only (`FOODS`: 275, `HOUSEHOLD`: 22, `HOBBIES`: 3; `CA`: 140, `WI`: 84, `TX`: 76). They are **not** a representative evaluation of the complete 30,490-series M5 dataset.

---

## 6. EDA Findings (All 30,490 Series, `d_1`–`d_1913`)

Executed in [notebooks/01_exploratory_data_analysis.ipynb](notebooks/01_exploratory_data_analysis.ipynb) (zero errors, all outputs embedded).

- **Data integrity:** Zero missing sales values, zero negative sales, zero duplicate keys across all tables, and exact row-order key alignment between `sales_train_validation.csv` and `sales_train_evaluation.csv`. Calendar nulls appear only in the four sparse event columns.
- **Volume & trend:** `65,695,409` total units sold (`34,342` units/day, std `7,346`, CV `21.4%`; `240,407` units/week across 273 full weeks). Average daily volume grew from `26,281` (2011, partial) to `32,956` (2012), `35,988` (2013), `35,862` (2014), `37,810` (2015), and `41,310` (first 115 days of 2016).
- **Sparsity & zero sales:** **68.20%** of all `58,327,370` observations are zero—split between **21.23% leading zeros** (`23,511` series start with zeros before first sale) and **59.62% post-launch intermittent zeros**. Median per-series zero rate is **73.5%**. By category: `FOODS` `62.0%` (`51.1%` post-launch), `HOUSEHOLD` `71.8%` (`64.6%`), `HOBBIES` `77.3%` (`71.5%`); `HOBBIES_2` reaches `88.5%`.
- **Weekly & intra-month seasonality:** **Saturday (`41,547` units/day)** and **Sunday (`41,130`)** peak at **1.38× Wednesday (`30,010`)**. Within each month, days 1–7 (`36,404`) drop to days 8–21 (`34,919`) and days 22–31 (`31,936`, `-12.3%` vs. week 1). Calendar months range from `May` (`32,504`) to `Aug` (`35,947`).
- **Hierarchy & stores:** `FOODS` drives **68.6%** of units (`FOODS_3` alone: **49.3%**). `CA` drives **43.6%** (4 stores), `TX` **28.8%** (3 stores), `WI` **27.6%** (3 stores). `CA_3` (`17.0%`, `5,849`/day) sells **2.7×** the volume of `CA_4` (`6.2%`, `2,145`/day).
- **Calendar & SNAP effects:** Major holidays diverge sharply (`Christmas`: `-100.0%`, `Thanksgiving`: `-38.7%`, `NewYear`: `-25.3%` vs. `LaborDay`: `+22.2%`, `SuperBowl`: `+18.7%`, `Easter`: `+14.6%`). Matched state-level SNAP lift is **`WI` +21.8%**, **`TX` +11.5%**, and **`CA` +8.0%**; by category, **`FOODS` lifts +14.9%** vs. `HOUSEHOLD` `+3.7%` and `HOBBIES` `+2.2%`.
- **Pricing:** `sell_prices.csv` covers **79.0%** of training SKU-store-weeks (`6,597,201 / 8,354,260`). Mean price is `$3.25` (`FOODS`), `$5.33` (`HOBBIES`, CV `0.905`), and `$5.47` (`HOUSEHOLD`, max `$107.32`). **73.0%** of SKU-store pairs change price at least once (median `2` distinct prices, max `21`; median spread `$0.28`, 90th pct `$1.52`).

![Category, Department, and Store Patterns](reports/figures/04_category_and_store_patterns.png)

![Event and SNAP Sales Effects](reports/figures/07_snap_and_event_effects.png)

---

## 7. Forecasting Methodology

Both baselines forecast `d_1914`–`d_1941` (28 days × 300 series = `8,400` validation observations) strictly from `d_1`–`d_1913` training history with no validation-period target leakage:

1. **Seasonal Naive (Weekly):** Repeats the last observed training week (`d_1907`–`d_1913`) cyclically across the 28-day horizon.
2. **Global LightGBM (Recursive):**
   - **Features (18):** Categorical IDs (`store_id`, `item_id`, `dept_id`, `cat_id`, `state_id`), lags (`lag_1`, `lag_7`, `lag_14`, `lag_28`), shifted rolling statistics (`roll_mean_7`, `roll_mean_28`, `roll_std_7`), calendar features (`dow`, `day`, `month`, `is_weekend`), state-matched `snap`, and forward-filled `sell_price`.
   - **Validation & training:** Internal temporal early stopping on `d_1886`–`d_1913` selected `best_iteration = 266` (`inner_rmse = 9.5669`); the final model refit on `d_29`–`d_1913` (`565,500` rows, `266` trees).
   - **Multi-step inference:** Forecasts step-by-step recursively over `h = 1..28`, feeding only clipped (`>= 0`) prior predictions back into lag and rolling windows.

**Metric Definitions:**
- `MAE` = mean absolute error (units)
- `RMSE` = root mean squared error (units)
- `WAPE` = $\frac{\sum |y - \hat{y}|}{\sum |y|} \times 100\%$
- **Mean Series RMSSE** = unweighted mean across the 300 sampled series of $\sqrt{\frac{\text{MSE}_{\text{val}, i}}{\text{mean}(\Delta y_{\text{train}, i}^2)}}$, using the **full `d_1`–`d_1913` training history including leading zeros**. **This is not official M5 WRMSSE** (which weights RMSSE across all 42,840 hierarchical series by dollar sales).

---

## 8. Model Comparison (`d_1914`–`d_1941`, 300 Top-Volume Series)

Values match [reports/metrics/baseline_comparison.csv](reports/metrics/baseline_comparison.csv):

| Model | MAE | RMSE | WAPE (%) | Mean Series RMSSE |
|---|---:|---:|---:|---:|
| Seasonal Naive (weekly) | 8.253810 | 12.812206 | 43.2347% | 0.818648 |
| Global LightGBM (recursive) | 7.469864 | 10.794882 | 39.1283% | 0.716225 |
| **LightGBM Improvement** | **−9.50%** | **−15.75%** | **−9.50%** | **−12.51%** |

![Stage B Baseline Model Comparison](reports/figures/baseline_model_comparison.png)

---

## 9. Inventory Optimization Methodology

Implemented in [src/inventory_optimization.py](src/inventory_optimization.py) as a configurable periodic-review order-up-to **`(R, S)`** policy.

**Default Policy Assumptions (configurable via CLI or Streamlit):**
- Supplier lead time (`L`): **7 days**
- Target cycle service level: **95%** ($z = 1.644854$)
- Review period (`R`): **7 days**
- Simulated opening inventory: **7.0 days** of forecast average daily demand (optional fixed-unit override supported)

**Formulas per product-store series** (daily 28-day forecast vector `f`):
- Average daily demand: $\mu = \text{mean}(f)$
- Lead-time demand: $D_L = \mu \times L$
- Forecast demand variability (proxy): $\sigma = \text{std}(f, \text{ddof}=1)$
- Safety stock: $SS = z \times \sigma \times \sqrt{L + R}$
- Reorder point: $ROP = \mu \times L + SS$
- Target stock level: $S = \mu \times (L + R) + SS$
- Recommended replenishment quantity: $Q = \max(0,\; S - \text{inventory\_position})$
- Estimated excess inventory: $\max(0,\; \text{ending\_inventory} - ROP)$

---

## 10. Retrospective Simulation Results & Limitations

Simulated retrospectively over `d_1914`–`d_1941` against actual validation demand ([reports/metrics/inventory_simulation_summary.json](reports/metrics/inventory_simulation_summary.json)). These are **simulated policy outputs, not actual Walmart inventory records**.

| Indicator | Primary Policy (`lightgbm`) | Reference (`seasonal_naive`) |
|---|---:|---:|
| Total Forecast Demand | 173,455.17 | 154,996.00 |
| Total Actual Demand | 160,362.00 | 160,362.00 |
| Portfolio Fill Rate | **94.67%** | 93.14% |
| Mean Series Fill Rate | **95.41%** | 90.65% |
| Unfulfilled Demand Units | **8,551.20** | 11,002.13 |
| Stockout Days (Series Affected) | **441** (138/300) | 581 (169/300) |
| Total Safety Stock | 7,408.12 | 12,645.27 |
| Total Average Inventory | 31,585.30 | 28,266.04 |
| Total Ending Inventory (On-Order) | 18,572.19 (38,474.41) | 15,861.16 (37,115.27) |
| Estimated Excess Inventory (`> ROP`) | 1,762.02 | 85.00 |

Unit tests in [tests/test_inventory_optimization.py](tests/test_inventory_optimization.py): **7/7 passing** (safety stock, ROP, replenishment qty, non-negative orders, zero-demand products, invalid inputs, inventory balance).

**Key trade-off observed:** LightGBM cuts unfulfilled demand by `2,451` units and stockout days by `140` vs. Seasonal Naive, even with lower safety stock (`7,408` vs. `12,645`). However, its `+8.2%` upward forecast bias relative to validation actuals—combined with **18 series that had zero actual sales during `d_1914`–`d_1941`**—raises ending excess inventory above ROP (`1,762` vs. `85`).

---

## 11. Streamlit Dashboard Features

Implemented in [app/streamlit_app.py](app/streamlit_app.py) using Plotly and reusing `src/inventory_optimization.py` directly:

- **Executive Overview:** 6 KPI cards (`Total Forecast Demand`, `Actual Validation Demand`, `LightGBM WAPE`, `Inventory Fill Rate`, `Unfulfilled Demand`, `Stockout Days`), plain-English explanations, and aggregate 28-day demand chart.
- **Demand Forecasting:** Interactive store, item, and model (`LightGBM` / `Seasonal Naive`) selectors with 28-day forecast-vs-actual chart and daily comparison table (labeled historical validation `d_1914`–`d_1941`).
- **Inventory Optimization:** Live configurable sliders for lead time, service level, review period, and opening stock (days of cover or fixed units), plain-English manager ordering guidance, all 7 policy/excess metrics, simulated 28-day inventory trajectory chart, and full 300-series table.
- **Store & Category Analysis:** Store-level demand, fill-rate, and stockout charts; category-level excess vs. unfulfilled demand and fill-rate breakdowns.
- **Model Comparison:** Corrected `MAE`, `RMSE`, `WAPE`, and `Mean Series RMSSE` (never labeled WRMSSE) with 4-panel chart and downstream inventory impact table.
- **Methodology & Limitations Disclosure:** Persistent visible panel detailing all sample, simulation, and proxy assumptions.

*Note: This application runs locally and is not publicly deployed.*

---

## 12. Project Architecture & Directory Structure

```text
Retail_Demand_Forecasting/
├── README.md
├── .gitignore
├── requirements.txt
├── stage_b_baseline_models.py               # Stage B training & evaluation pipeline
├── app/
│   └── streamlit_app.py                     # Stage D interactive dashboard
├── data/
│   └── raw/                                 # Kaggle M5 CSVs (excluded from Git)
├── docs/                                    # Project planning & schema docs
├── models/
│   └── baseline_lightgbm_model.txt          # Trained LightGBM model (553 KB, 266 trees)
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb   # Executed EDA notebook (37 cells, 7 charts)
├── reports/
│   ├── figures/                             # 7 EDA PNGs + baseline comparison chart
│   └── metrics/
│       ├── baseline_comparison.csv
│       ├── baseline_validation_predictions.csv
│       ├── stage_b_summary.json
│       ├── inventory_recommendations.csv
│       └── inventory_simulation_summary.json
├── src/
│   ├── baselines.py                         # Seasonal Naive, LightGBM features, M5 metrics
│   └── inventory_optimization.py            # Stage C (R, S) policy engine & simulator
└── tests/
    └── test_inventory_optimization.py       # 7 unit tests (unittest)
```

---

## 13. Installation Instructions

1. Clone this repository and navigate to the project root.
2. Download the M5 dataset from [Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) and extract the CSVs (`calendar.csv`, `sell_prices.csv`, `sales_train_validation.csv`, `sales_train_evaluation.csv`) into `data/raw/`.
3. Install dependencies in your Python environment (verified on Python 3.13):
   ```powershell
   pip install -r requirements.txt
   ```
   `requirements.txt` pins the exact versions used to generate and verify all outputs in this repository (`pandas 2.3.3`, `numpy 2.3.5`, `scikit-learn 1.7.2`, `lightgbm 4.7.0`, `matplotlib 3.10.6`, `seaborn 0.13.2`, `streamlit 1.51.0`, `plotly 6.3.0`, plus `ipykernel`/`nbformat`/`nbconvert`).

---

## 14. How to Execute the EDA Notebook

```powershell
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/01_exploratory_data_analysis.ipynb
```
Or open `notebooks/01_exploratory_data_analysis.ipynb` in JupyterLab / VS Code and run all cells sequentially.

---

## 15. How to Run the Forecasting & Inventory Pipeline

Run Stage B baseline training and evaluation (requires raw M5 CSVs in `data/raw/`):
```powershell
python stage_b_baseline_models.py --sample-size 300
```

Run Stage C inventory optimization and unit tests (uses Stage B predictions CSV):
```powershell
python src/inventory_optimization.py --lead-time 7 --service-level 0.95 --review-period 7 --initial-inventory-days 7
python -m unittest tests/test_inventory_optimization.py -v
```

---

## 16. How to Launch the Streamlit Dashboard

```powershell
python -m streamlit run app/streamlit_app.py
```

---

## 17. Methodological Limitations

- **Sampled evaluation:** Only **300 top-volume product-store series** were used for forecasting validation and inventory simulation; this is not representative of all 30,490 M5 series (especially intermittent `HOBBIES` / `HOUSEHOLD_2` items).
- **Simulated inventory:** Opening stock, supplier lead time, review period, and service level are configurable assumptions—not actual Walmart inventory data.
- **Historical validation window:** Simulations evaluate policy behavior against historical validation demand (`d_1914`–`d_1941`), not live demand streams.
- **Safety-stock proxy:** Safety stock uses the sample standard deviation of the daily forecast profile, **not** calibrated out-of-sample forecast-error variance.
- **Service-level target:** The 95% service-level setting is a policy target, **not** a guaranteed achieved fill rate.
- **Metric distinction:** Reported `Mean Series RMSSE` is an unweighted mean across sampled series using the full `d_1`–`d_1913` denominator (including leading zeros) and is **not** official M5 `WRMSSE`.
- **Operational simplifications:** Assumes deterministic lead time with no MOQs, case packs, shelf-life limits, or holding/stockout cost optimization.

---

## 18. Acknowledgement, Dataset Attribution & License

Dataset provided by the University of Nicosia Makridakis Open Forecasting Center (MOFC) and Walmart through the [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) competition on Kaggle. Users must obtain the raw dataset directly from Kaggle under the competition's terms and conditions.

**License:** The original source code, notebooks, and scripts in this repository are released under the **MIT License** (see [LICENSE](LICENSE)). The MIT License applies **only to the original project code** and does **not** cover the M5 dataset, which remains subject to its own Kaggle competition terms and conditions.
