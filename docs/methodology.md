# Methodology

> **Status Note (Original Project Plan):** This document preserves the initial design blueprint created before implementation. In the completed project, **Stages A–D** were delivered as follows:
> - **Stage A (EDA):** Full scan of all 30,490 series (`d_1`–`d_1913`) in `notebooks/01_exploratory_data_analysis.ipynb`.
> - **Stage B (Forecasting):** Weekly **Seasonal Naive** baseline vs. global recursive **LightGBM** on **300 top-volume series** (`d_1`–`d_1913` train, `d_1914`–`d_1941` validation) evaluated with `MAE`, `RMSE`, `WAPE`, and unweighted **`Mean Series RMSSE`** (full `d_1`–`d_1913` denominator, not official M5 `WRMSSE`). Exponential Smoothing, ARIMA/SARIMA, Random Forest, XGBoost, and a `d_1942`–`d_1969` test split were **not implemented**.
> - **Stage C (Inventory Optimization):** Configurable periodic-review `(R, S)` simulation in `src/inventory_optimization.py`.
> - **Stage D (Dashboard):** Interactive Streamlit + Plotly app in `app/streamlit_app.py`.

## Overview

This document outlines the technical approach, modeling strategy, and design decisions for the Retail Demand Forecasting project.

---

## Forecasting Pipeline Architecture

```
Raw Data
   ↓
[Data Loading & Validation]
   ↓
[Exploratory Data Analysis]
   ↓
[Feature Engineering]
   ├─→ Time-based features (day of week, month, etc.)
   ├─→ Lag features (previous 1-90 day sales)
   ├─→ Rolling statistics (7-day, 30-day averages)
   └─→ Calendar & price features
   ↓
[Train/Validation Split - Chronological]
   ├─→ Training: Days 1-1913
   ├─→ Validation: Days 1914-1941 (28 days)
   └─→ Test: Days 1942-1969 (28 days)
   ↓
[Model Training]
   ├─→ Baseline Models (Naive, Seasonal Naive, MA)
   ├─→ Statistical Models (Exponential Smoothing, ARIMA)
   └─→ ML Models (Random Forest, XGBoost, LightGBM)
   ↓
[Evaluation & Comparison]
   └─→ M5 Metrics (MAE, RMSE, RMSSE, WRMSSE)
   ↓
[Model Selection]
   ↓
[Final Forecasting & Deliverables]
```

---

## Stage A: Data Understanding

### Objectives
1. Validate data integrity and schema
2. Understand demand patterns and seasonality
3. Identify anomalies and special cases
4. Assess data quality issues

### Key Analyses
- **Missing Values & Zeros**: Distinguish between legitimate zeros and data issues
- **Demand Distributions**: Histogram and statistical summaries per product category
- **Trend Analysis**: Overall sales trends across time and stores
- **Seasonality Detection**: Weekly, monthly, and yearly patterns
- **Hierarchy Analysis**: Sales by store, category, and product
- **Calendar Effects**: Impact of holidays and events
- **SNAP Effects**: Food product spikes on SNAP benefit days
- **Price Analysis**: Price ranges, variation, and promotional periods

### Output
- Exploratory data analysis notebook
- Summary statistics and visualizations
- Data quality report

---

## Stage B: Baseline Models

### Rationale
"Before complex models, establish what simple models achieve."

Simple baselines are surprisingly effective for time series and prevent overengineering.

### Baseline Approaches

#### 1. Naive Forecast
- **Formula**: Forecast = Last observed value
- **Implementation**: `forecast[t+h] = observation[t]`
- **Use Case**: Assumes no change from last value
- **Expected Performance**: Weak for seasonal data, reasonable for trending data

#### 2. Seasonal Naive Forecast
- **Formula**: Forecast = Same day from previous cycle (e.g., 365 days ago)
- **Implementation**: `forecast[t+h] = observation[t-365+h]`
- **Use Case**: Captures yearly seasonality
- **Expected Performance**: Often competitive for retail data with strong seasonality

#### 3. Moving Average Forecast
- **Formula**: Forecast = Mean of last N periods
- **Implementation**: `forecast[t+h] = mean(observation[t-N+1:t])`
- **Variants**: N = 7 (weekly), 30 (monthly), 90 (quarterly)
- **Use Case**: Smooths noise, captures local trend
- **Expected Performance**: Baseline for trend-stable data

### Evaluation Strategy
- Train on days 1–1913
- Forecast days 1914–1941 (validation period)
- Compute M5 metrics
- Document baseline performance for comparison

### Output
- Baseline model implementations
- Validation metrics (MAE, RMSE, RMSSE, WRMSSE)
- Benchmark for advanced models

---

## Stage C: Statistical Models

### Exponential Smoothing

#### Simple Exponential Smoothing (SES)
- **When**: For non-seasonal, relatively stationary data
- **Formula**: 
  ```
  Level[t] = α * observation[t] + (1-α) * level[t-1]
  Forecast[t+h] = level[t]
  ```
- **Parameter**: α (smoothing level, 0 to 1)
- **Assumption**: Data has no strong trend or seasonality

#### Holt's Linear Trend Method
- **When**: Data has trend but no seasonality
- **Components**: Level + Trend
- **Parameters**: α (level), β (trend smoothing)

#### Holt-Winters Seasonal Method
- **When**: Data has both trend and strong seasonality
- **Components**: Level + Trend + Seasonality
- **Variants**: Additive (absolute changes) or multiplicative (percentage changes)
- **Seasonality Period**: Typically 365 (yearly) or 7 (weekly)
- **Parameters**: α (level), β (trend), γ (seasonality)

#### Implementation
- Use `statsmodels.tsa.holtwinters.ExponentialSmoothing`
- Automatic parameter optimization available
- Produces prediction intervals (useful for uncertainty quantification)

### ARIMA/SARIMA Models

#### Why ARIMA?
- Captures autoregressive (AR) and moving average (MA) patterns
- Useful when data shows temporal dependencies
- Provides statistical significance testing

#### When to Use
- For products with strong autocorrelation
- When stationarity can be achieved through differencing
- For short-term forecasting (best within 1-3 periods ahead)

#### Challenges with Retail Data
- Many product-store combinations have zero-heavy distributions
- ARIMA assumes continuous, normally distributed residuals
- May require pre-filtering or zero-inflation models for sparse series

#### Implementation
- Use `statsmodels.tsa.statespace.SARIMAX` or `pmdarima.auto_arima()`
- Automated parameter selection (p,d,q,P,D,Q) via auto_arima
- Cross-validation on validation period

### Statistical Model Selection
- **For highly seasonal data**: Holt-Winters (multiplicative)
- **For trend + seasonality**: SARIMA with seasonal differencing
- **For sparse/zero-heavy**: Consider zero-inflated or hurdle models
- **For simplicity & interpretability**: Exponential smoothing

---

## Stage D: Machine Learning Models

### Feature Engineering for ML

#### Lag Features
- **Why**: Capture temporal dependencies in a form tree-based models can use
- **Implementation**:
  ```
  sales_lag_1 = sales[t-1]
  sales_lag_7 = sales[t-7]  # Weekly pattern
  sales_lag_365 = sales[t-365]  # Yearly pattern
  ```
- **Range**: Typically lag 1–90 days depending on seasonality
- **Handling Missing**: Forward-fill or drop rows with insufficient history

#### Rolling Statistics
- **7-day rolling mean**: Smooths weekly noise
- **7-day rolling std**: Captures volatility
- **30-day rolling mean**: Longer-term trend
- **Implementation**: `pandas.rolling()`

#### Calendar Features
- `day_of_week`: 1–7 (Monday–Sunday)
- `month`: 1–12
- `is_weekend`: Binary
- `days_to_holiday`: Distance to nearest major holiday
- `is_holiday`: Binary
- `snap_eligible`: Binary (SNAP benefit day in that state)

#### Price Features
- `price`: Current week's price
- `price_change`: Week-to-week change
- `price_relative_to_baseline`: Price / median price (product-store specific)
- `is_promotional`: Binary (price below X% of baseline)

#### Category Dummies
- `is_food`: Whether product is food category (may be SNAP-sensitive)
- `is_seasonal`: Manual or data-driven classification
- Product and store identifiers (one-hot encoded or as categorical)

#### Data Leakage Prevention
- **Never use**: Future prices, future holidays, future sales
- **Never use**: Global statistics computed on validation/test data
- **Always**: Compute statistics only from training data or use expanding window

### Random Forest Baseline

#### Why Random Forest?
- Handles non-linear relationships
- Robust to outliers
- Feature importance estimation
- No hyperparameter tuning required for reasonable results

#### Implementation
```python
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1  # Parallel processing
)
model.fit(X_train, y_train)
```

#### Considerations
- Memory-intensive for large datasets
- Can be slow for retraining
- Good baseline for feature importance analysis

### XGBoost

#### Why XGBoost?
- State-of-the-art gradient boosting
- Faster training than deep learning
- Built-in handling of sparse features
- Lower memory footprint than Random Forest
- Strong empirical performance on tabular data

#### Hyperparameter Tuning
Key parameters:
- `n_estimators`: Number of trees (start 100–500)
- `max_depth`: Tree depth (3–8 for stability)
- `learning_rate`: Shrinkage (0.01–0.1)
- `subsample`: Row subsampling (0.5–1.0)
- `colsample_bytree`: Feature subsampling (0.5–1.0)

#### Implementation
```python
import xgboost as xgb

model = xgb.XGBRegressor(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=20)
```

### LightGBM (If Resources Allow)

#### Why LightGBM?
- Lower memory usage than XGBoost
- Faster training (column-wise tree growth)
- Better for large datasets
- Comparable or better accuracy

#### When to Use
- If dataset is very large (>10GB in memory)
- If training time is constraint
- If computational resources are limited

#### Implementation
```python
import lightgbm as lgb

model = lgb.LGBMRegressor(
    n_estimators=200,
    num_leaves=31,
    learning_rate=0.05,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
```

### Model Training Strategy

#### Training Setup
1. **Define feature matrix**: Combine all engineered features
2. **Align data**: Ensure features and targets align chronologically
3. **Split chronologically**: 
   - Train: Days 1–1913 + (shifted) features
   - Validation: Days 1914–1941
   - Test: Days 1942–1969

4. **Handle missing**: Drop rows with insufficient lag history
5. **Scaling**: Consider standardizing features (optional for tree-based models)

#### Cross-Validation Strategy
- **Do NOT use**: k-fold or random splits (violates time series structure)
- **Do use**: Walk-forward validation (sliding window)
  ```
  For each validation window (every 28 days):
      Train on all data before window
      Forecast window
      Compute metrics
  Aggregate metrics across windows
  ```

#### Hyperparameter Tuning
- Use walk-forward validation, not random CV
- Grid search or random search on validation metrics
- Monitor for overfitting (training vs validation gap)

---

## Stage E: Model Evaluation

### M5 Evaluation Metrics

#### MAE (Mean Absolute Error)
```
MAE = (1/n) * Σ |actual - forecast|
```
- **Interpretation**: Average magnitude of errors (same units as sales)
- **Properties**: Robust to outliers
- **Use case**: Easy to interpret, focus on typical error

#### RMSE (Root Mean Squared Error)
```
RMSE = √[(1/n) * Σ (actual - forecast)²]
```
- **Interpretation**: Square root of average squared error
- **Properties**: Penalizes larger errors more heavily
- **Use case**: When large errors are particularly undesirable

#### RMSSE (Rooted Mean Squared Scaled Error)
```
RMSSE = √[(1/n) * Σ (actual - forecast)² / (1/(n-1) * Σ (actual[t] - actual[t-1])²)]
```
- **Interpretation**: RMSE scaled by seasonal naive model
- **Properties**: Dimensionless, normalized by baseline
- **Use case**: Compare forecasts across products with different scales
- **Value < 1**: Better than seasonal naive forecast

#### WRMSSE (Weighted RMSSE)
```
WRMSSE = Σ (weight[i] * RMSSE[i]) / Σ weight[i]
```
- **Weights**: Typically sales volume or importance weights
- **Interpretation**: Weighted average of product-level errors
- **Use case**: Focus on high-volume products
- **Note**: M5 uses specific hierarchical weights for each product

### Evaluation Protocol

#### Validation Period (Days 1914–1941)
- Primary evaluation period
- Used for model selection and hyperparameter tuning
- 28 days of forecasts
- Compare all models on same period

#### Test Period (Days 1942–1969)
- Held-out test set (learned from `sales_train_evaluation.csv`)
- Final model evaluation
- 28 days of forecasts
- Shows true generalization performance

### Model Comparison Table

| Model | MAE | RMSE | RMSSE | Training Time | Interpretability |
|-------|-----|------|-------|---------------|-----------------|
| Naive | — | — | — | Instant | Perfect |
| Seasonal Naive | — | — | — | Instant | Perfect |
| Exponential Smoothing | — | — | — | Fast | High |
| ARIMA | — | — | — | Moderate | High |
| Random Forest | — | — | — | Moderate | Medium |
| XGBoost | — | — | — | Moderate | Low |
| LightGBM | — | — | — | Fast | Low |

---

## Stage F: Model Selection

### Decision Criteria

1. **Validation RMSSE < Seasonal Naive RMSSE**
   - If not satisfied, model is not worth deploying
   
2. **Interpretability vs Accuracy Trade-off**
   - For high-stakes forecasts: Prefer interpretable statistical models
   - For portfolio project: Can use black-box models if performance justifies

3. **Computational Efficiency**
   - Training time
   - Inference speed
   - Resource requirements for deployment

4. **Robustness**
   - Performance consistency across product categories
   - Handling of edge cases (zero demand, promotional periods)
   - Stability over time

### Final Approach

Likely strategy:
- **For seasonal, trending data**: XGBoost with lag features (best balance)
- **For interpretability**: Holt-Winters or ARIMA with documentation
- **Ensemble approach**: Average forecasts from multiple models
- **Category-specific**: Different models for food (SNAP-sensitive) vs other categories

---

## Deliverables

### 1. Code Artifacts
- `src/data/`: Data loading and preprocessing
- `src/features/`: Feature engineering functions
- `src/models/`: Model classes and training logic
- `src/evaluation/`: Metric computation and validation

### 2. Notebooks
- `01_eda.ipynb`: Exploratory data analysis
- `02_baseline.ipynb`: Baseline model development
- `03_statistical.ipynb`: Statistical models
- `04_ml_models.ipynb`: Machine learning models
- `05_evaluation.ipynb`: Model comparison and selection

### 3. Trained Models
- Serialized model files (`.pkl`, `.joblib`)
- Feature encodings and preprocessing objects
- Model metadata (hyperparameters, training time, metrics)

### 4. Reports
- `model_evaluation_summary.md`: Final results and comparisons
- `forecast_results.csv`: Predictions on validation and test periods
- Visualizations of forecasts vs actuals

### 5. Streamlit Application
- Interactive product/store selection
- Historical demand visualization
- 28-day forecast display
- Model performance metrics
- Uncertainty bounds (where applicable)

---

*Document Version: 1.0*  
*Last Updated: 2026-12-27*
