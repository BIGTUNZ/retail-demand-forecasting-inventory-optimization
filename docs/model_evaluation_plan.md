# Model Evaluation Plan

> **Status Note (Original Project Plan):** This document reflects the initial evaluation plan. For the completed project results and exact implemented metrics, see `README.md`, `reports/metrics/baseline_comparison.csv`, and `reports/metrics/stage_b_summary.json`. Key differences from this initial plan:
> - Evaluation covers **300 top-volume product-store series** on `d_1914`–`d_1941` (not all 30,490 series or a `d_1942`–`d_1969` test set).
> - Implemented models are **Seasonal Naive (weekly)** and **Global LightGBM (recursive)**; Exponential Smoothing, ARIMA, Random Forest, and XGBoost were not implemented.
> - Reported scaled metric is **unweighted `Mean Series RMSSE`** using the full `d_1`–`d_1913` naive 1-step MSE denominator (including leading zeros) — **not** official M5 `WRMSSE`.

## Overview

This document outlines the comprehensive evaluation strategy for the Retail Demand Forecasting project, ensuring models are assessed fairly and rigorously before deployment.

---

## Evaluation Principles

### 1. **Respect Temporal Structure**
- Never use random splits or k-fold cross-validation
- Always use chronological splits (train → validate → test)
- Respect the time series property: future cannot inform past

### 2. **Establish Baselines First**
- Simple models often beat complex ones
- Any advanced model must beat baselines or it's not worth using
- Document why complex models are justified

### 3. **Same Validation Period for All Models**
- All models forecast the same 28 days (days 1914–1941)
- Enables fair comparison
- Prevents cherry-picking evaluation windows

### 4. **Multiple Metrics**
- Single metric (MAE, RMSE) can be misleading
- Use multiple M5 metrics for comprehensive assessment
- Document trade-offs between metrics

### 5. **Category-Specific Performance**
- Different product categories may need different models
- Food products (SNAP-sensitive) ≠ Hobby products
- Report performance broken down by category

### 6. **Realistic Forecast Scenario**
- Validation period simulates true forecasting task
- Use only information available at forecast origin
- No look-ahead bias in feature engineering

---

## Data Splits

### Training Period
- **Days**: d_1 to d_1913
- **Duration**: 1,913 days (~5.3 years)
- **Purpose**: Model development, hyperparameter tuning on training metrics only
- **Usage**: Train all models here

### Validation Period
- **Days**: d_1914 to d_1941
- **Duration**: 28 days (4 weeks)
- **Purpose**: Model selection, hyperparameter optimization
- **Usage**: Primary evaluation metric
- **Why 28 days**: Matches M5 competition, realistic forecast horizon

### Test Period
- **Days**: d_1942 to d_1969
- **Duration**: 28 days (4 weeks)
- **Purpose**: Final model evaluation (learned from `sales_train_evaluation.csv`)
- **Usage**: Assess generalization to truly held-out data
- **Why separate**: Simulates competition; model selected on validation, evaluated on test

### Visual Timeline
```
Training Period (1,913 days)        Validation (28 days)    Test (28 days)
|-----------------------------------|----------------------|-------------|
d_1              d_1913            d_1914    d_1941        d_1942    d_1969
↑                                  ↑                        ↑
Model training                     Model selection         Final eval
```

---

## Evaluation Metrics

### Primary Metrics

#### 1. MAE (Mean Absolute Error)
```
MAE = (1/n) * Σ |actual[t] - forecast[t]|
```

**Interpretation**:
- Average absolute deviation between forecast and actual
- Units: Same as sales (number of units)
- Example: MAE=10 means forecast off by average 10 units

**Advantages**:
- Easy to interpret
- Robust to outliers
- In original scale (units, not squared)

**Disadvantages**:
- Doesn't penalize large errors more than small errors
- Not dimensionless (can't compare across products)

**When to Use**:
- Communicating to business stakeholders
- When errors are uniformly important
- As primary metric for most use cases

---

#### 2. RMSE (Root Mean Squared Error)
```
RMSE = √[(1/n) * Σ (actual[t] - forecast[t])²]
```

**Interpretation**:
- Square root of average squared error
- Units: Same as sales (number of units)
- Large errors penalized more heavily

**Advantages**:
- Penalizes large errors
- Differentiable (useful for optimization)
- Statistical properties well understood

**Disadvantages**:
- More sensitive to outliers than MAE
- Harder to interpret (squared errors conceptually)
- Not dimensionless

**When to Use**:
- When large errors are particularly undesirable
- As secondary metric alongside MAE
- When outliers matter (e.g., holiday demand spikes)

---

#### 3. RMSSE (Rooted Mean Squared Scaled Error)
```
RMSSE = √[(1/n) * Σ (actual[t] - forecast[t])² / (1/(n-1) * Σ (actual[t] - actual[t-1])²)]

Denominator = (1/(n-1) * Σ (actual[t] - actual[t-1])²)
            = Variance of seasonal naive (day-to-day differences)
```

**Interpretation**:
- RMSE scaled by seasonal naive baseline
- RMSSE = 1: Same error as seasonal naive
- RMSSE < 1: Better than seasonal naive ✓
- RMSSE > 1: Worse than seasonal naive ✗
- Dimensionless – can compare across products

**Advantages**:
- Normalized by baseline (easy interpretation)
- Dimensionless
- Handles different product scales
- Official M5 metric

**Disadvantages**:
- More complex to interpret
- Sensitive to denominator (bad if baseline volatile)

**When to Use**:
- **Primary metric for this project**
- Comparing across product categories
- Against seasonal naive baseline
- In formal competition submissions

---

#### 4. WRMSSE (Weighted Rooted Mean Squared Scaled Error)
```
WRMSSE = Σ[weight[i] * RMSSE[i]] / Σ weight[i]

where:
- weight[i] = average historical sales of product i (or store i, category i)
- RMSSE[i] = RMSSE for product i (computed separately)
```

**Interpretation**:
- Weighted average of product-level errors
- Higher weight on high-sales products
- Focuses evaluation on products that matter most
- Dimensionless

**M5 Weight Structure**:
The M5 competition uses hierarchical weighting:
- Each product assigned weight based on historical sales
- Food products sometimes excluded or down-weighted in certain metrics
- Weights vary by aggregation level (product, store, category)

**Advantages**:
- Reflects business importance
- Focuses on high-volume products
- Official M5 metric

**Disadvantages**:
- Requires careful weight definition
- Can obscure poor performance on niche products
- More complex to compute

**When to Use**:
- For business-focused evaluation
- When some products are more important
- In final model comparison
- Alongside unweighted metrics for complete picture

---

### Secondary Metrics

#### MAPE (Mean Absolute Percentage Error)
```
MAPE = (1/n) * Σ |actual[t] - forecast[t]| / |actual[t]|
```

**Note**: Not recommended for this project because:
- Problematic when actual sales are zero
- Retail data has many zero-demand days
- Can produce infinite or undefined values

**Use only if**: Excluding zero-demand days (not recommended for time series)

---

## Evaluation Procedures

### Walk-Forward Validation (Recommended)

**Purpose**: Simulate realistic forecasting scenarios

**Procedure**:
```
For each period in validation window (days 1914-1941):
    1. Use all data up to current day for training
    2. Generate forecast for next day
    3. Compare to actual
    4. Advance one day
    
Aggregate metrics across entire validation window
```

**Advantages**:
- Respects temporal structure
- Avoids look-ahead bias
- Realistic (mimics actual forecasting)

**Disadvantages**:
- Computationally expensive
- Retrains model many times

**When to Use**: 
- For final model evaluation
- When computational resources available
- For thorough validation

---

### Standard Validation (Practical Alternative)

**Procedure**:
```
1. Train model on days 1-1913
2. Generate forecasts for entire validation period (days 1914-1941)
3. Compute metrics on 28-day forecasts
```

**Advantages**:
- Faster than walk-forward
- Simpler to implement
- Sufficient for initial model comparison

**Disadvantages**:
- Uses only single training window
- May not catch performance degradation

**When to Use**:
- For initial model exploration
- When resources are limited
- For portfolio project (acceptable trade-off)

---

## Metric Computation Workflow

### Step 1: Generate Forecasts
```python
# For validation period (days 1914-1941)
forecasts = model.predict(X_validation)  # 28 days × 30,490 products
actuals = y_validation                     # 28 days × 30,490 products
```

### Step 2: Compute Product-Level Metrics
```python
for product_id in products:
    product_forecast = forecasts[product_id]
    product_actual = actuals[product_id]
    
    mae = mean_absolute_error(product_actual, product_forecast)
    rmse = sqrt(mean_squared_error(product_actual, product_forecast))
    
    # RMSSE requires baseline (seasonal naive)
    seasonal_naive_forecast = product_actual[-(365-7):-7]  # Same days from last year
    rmsse = compute_rmsse(product_actual, product_forecast, seasonal_naive_forecast)
    
    metrics[product_id] = {'mae': mae, 'rmse': rmse, 'rmsse': rmsse}
```

### Step 3: Aggregate to Dataset Level
```python
# Simple average across products
overall_mae = mean(all_product_maes)
overall_rmse = mean(all_product_rmses)
overall_rmsse = mean(all_product_rmsses)

# Weighted average (by historical sales)
weights = average_historical_sales[product_id]
overall_wrmsse = sum(weights * rmsse[product_id]) / sum(weights)
```

### Step 4: Category-Level Breakdown
```python
for category in ['HOBBIES', 'HOUSEHOLD', 'FOODS']:
    category_products = get_products_by_category(category)
    category_rmsse = mean(rmsse[p] for p in category_products)
    # Report by category
```

---

## Model Comparison Framework

### Baseline Comparison Table

| Model | MAE | RMSE | RMSSE | Notes |
|-------|-----|------|-------|-------|
| **Baselines** | | | | |
| Naive | X.X | X.X | X.X | Forecast = last value |
| Seasonal Naive | X.X | X.X | 1.00 | Forecast = same day last year (reference) |
| Moving Avg (7d) | X.X | X.X | X.X | Forecast = 7-day average |
| **Statistical** | | | | |
| Exponential Smoothing | X.X | X.X | X.X | Additive / Multiplicative |
| ARIMA | X.X | X.X | X.X | p,d,q parameters |
| **ML** | | | | |
| Random Forest | X.X | X.X | X.X | Baseline ML; interpretable |
| XGBoost | X.X | X.X | X.X | Expected best performer |
| LightGBM | X.X | X.X | X.X | If resources allow |

### Selection Criteria

**Tier 1 – Mandatory**:
1. RMSSE < 1.0 (better than seasonal naive)
2. Forecasts are non-negative (no negative sales)
3. No data leakage (no look-ahead bias)

**Tier 2 – Preferred**:
4. RMSSE < 0.95 (at least 5% better than baseline)
5. Reasonable MAE (interpretable, business-friendly)
6. Consistent across categories

**Tier 3 – Nice-to-Have**:
7. Interpretable or explainable
8. Fast inference (for real-time deployment)
9. Produces uncertainty estimates

---

## Detailed Evaluation Procedures

### Category-Specific Analysis

**Food Products (Prone to SNAP Effects)**
```
Evaluate separately:
- Food products (FOODS category)
- Non-food products (HOBBIES, HOUSEHOLD)

Compare:
- Do food forecasts benefit from SNAP features?
- Is RMSSE different between categories?
- Should use different models for each?
```

**Store-Specific Analysis**
```
Evaluate by state:
- CA stores vs TX vs WI
- By store size (high-volume vs low-volume)
- Do patterns differ by region?
```

### Forecast Bias and Error Analysis

**Bias** (Systematic Over/Underprediction):
```
Bias = mean(forecast - actual)

- Positive bias: Consistently overpredicting
- Negative bias: Consistently underpredicting
- Should be close to zero
```

**Error Distribution**:
```
Plot histogram of residuals (actual - forecast):
- Should be approximately normal
- Mean ≈ 0 (no systematic bias)
- Check for outliers or heteroscedasticity
```

**Seasonal Patterns in Error**:
```
Plot forecast error over time:
- Do errors increase on holidays?
- Do errors increase during SNAP periods?
- Do errors increase at month-end?
- Indicates whether model captures these patterns
```

---

## Final Model Selection Decision

### Decision Tree

```
RMSSE > 1.0?
├─ YES → FAIL – Model worse than baseline
│         (Reconsider features or model)
│
└─ NO → PASS – Better than baseline
        
        RMSSE < 0.95?
        ├─ YES → PREFERRED
        │        Select this model or ensemble
        │
        └─ NO → ACCEPTABLE
                Use if other models don't perform better
```

### Documentation Requirements

For selected model, document:
1. **Why**: Justification (accuracy, interpretability, resources)
2. **What**: Model type and hyperparameters
3. **How**: Features used and preprocessing steps
4. **Performance**: Metrics on validation and test periods
5. **Limitations**: Known issues or failure modes
6. **Deployment**: How to use in production (Streamlit app)

---

## Reporting Results

### Format: Evaluation Summary Report

```markdown
# Model Evaluation Results

## Overview
- Validation Period: Days 1914–1941 (28 days)
- Number of Products: 30,490

## Best Model: [Model Name]

### Validation Metrics
- MAE: X.XX units
- RMSE: X.XX units
- RMSSE: X.XXX (baseline=1.0)
- WRMSSE: X.XXX

### Performance by Category
| Category | RMSSE | Products |
|----------|-------|----------|
| HOBBIES | X.XX | N |
| HOUSEHOLD | X.XX | N |
| FOODS | X.XX | N |

### Comparison to Baselines
- Seasonal Naive RMSSE: 1.000
- Improvement: X.X%

### Analysis
- [Key insights]
- [Limitations]
- [Recommendations]
```

---

## Checklist

Before finalizing model:

- [ ] All metrics computed (MAE, RMSE, RMSSE, WRMSSE)
- [ ] Validation period used (days 1914–1941)
- [ ] No data leakage detected (feature engineering checked)
- [ ] Category-level analysis completed
- [ ] Forecast bias checked (mean residual ≈ 0)
- [ ] Error distribution plotted (checked for outliers)
- [ ] RMSSE > 1.0 (better than baseline)
- [ ] Comparison table created (all models)
- [ ] Selection justification documented
- [ ] Test set evaluation completed
- [ ] Streamlit app updated with selected model
- [ ] Results reproducible (code and notebooks)

---

*Document Version: 1.0*  
*Last Updated: 2026-12-27*
