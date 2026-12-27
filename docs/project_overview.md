# Project Overview: Retail Demand Forecasting

> **Status Note (Original Project Plan):** This document captures the initial project scope. The completed repository implements **Stage A** (full-dataset EDA on 30,490 series, `d_1`–`d_1913`), **Stage B** (weekly Seasonal Naive vs. recursive Global LightGBM on 300 top-volume series, `d_1914`–`d_1941`, evaluated with `MAE`, `RMSE`, `WAPE`, and unweighted `Mean Series RMSSE`), **Stage C** (simulated periodic-review `(R, S)` inventory optimization), and **Stage D** (interactive Streamlit dashboard in `app/streamlit_app.py`). Exponential Smoothing, ARIMA/SARIMA, Random Forest, XGBoost, and official M5 `WRMSSE` were **not implemented**. See `README.md` for verified results.

## Executive Summary

This Data Science portfolio project tackles **multi-product, multi-store demand forecasting** using the M5 Walmart dataset. The goal is to build a machine learning pipeline that predicts 28 days of product-level unit sales while respecting the unique characteristics of time series data and preventing information leakage.

## Business Context

Retail demand forecasting is a critical business problem:

- **Inventory Management**: Accurate forecasts prevent stockouts and overstock situations
- **Supply Chain Optimization**: Enables efficient planning of procurement and logistics
- **Revenue Planning**: Supports financial forecasting and promotion strategy
- **Competitive Intelligence**: Understanding sales patterns provides market insights

This project addresses forecasting at the **product-store level** (granular), not aggregate sales.

## Dataset Overview

### Source
Kaggle M5 Forecasting Accuracy Competition dataset

### Structure
- **Products**: ~3,000 unique products across categories:
  - Hobby supplies
  - Household supplies
  - Food (some categories excluded in evaluation for RMSSE weighting)
  
- **Stores**: 10 Walmart stores across three states:
  - California: CA_1, CA_2, CA_3, CA_4
  - Texas: TX_1, TX_2, TX_3
  - Wisconsin: WI_1, WI_2, WI_3

- **Product-Store Combinations**: ~30,000 unique time series

- **Time Span**: 1,969 days total
  - Training period: Days 1–1,913 (5.3 years)
  - Validation period: Days 1,914–1,941 (28 days)
  - Test period: Days 1,942–1,969 (28 days)

- **Calendar Features**: Day of week, month, special events (holidays, sport events, etc.)

- **Price Information**: Weekly product-level pricing across stores

### Key Characteristics

1. **High Dimensionality**: 30,000 time series to forecast simultaneously
2. **Sparse Data**: Many products have zero sales on certain days
3. **Hierarchical Structure**: 
   - Store → Department → Category → Product
   - Enables reconciliation of hierarchical forecasts
4. **Limited Exogenous Variables**: Price changes, calendar events
5. **Short Training History**: Only ~5 years of data per product-store pair
6. **Demand Volatility**: SNAP (food assistance) effects, seasonality, promotions

## Technical Challenge

### Why This Is Hard

**Problem 1: Multiple Time Series Without Independent Modeling**
- Cannot train a separate complex model for each of 30,000 series (computational cost)
- Need to identify patterns that generalize across product-store combinations
- Must balance granularity with computational efficiency

**Problem 2: Sparsity and Zero-Demand Days**
- Many products have multiple zero-demand days
- Standard statistical methods (ARIMA) may struggle with excessive zeros
- Requires special handling and potentially separate zero-inflation modeling

**Problem 3: Time Series Validation**
- Cannot use random train-test splits (violates temporal structure)
- Must use chronological validation to avoid future information leakage
- Validation window is fixed and relatively short (28 days)

**Problem 4: Appropriate Baselines**
- Simple naive forecasts can be surprisingly effective
- Must establish baselines before attempting complex models
- Risk of overcomplicating when simple approaches suffice

## Project Goals

### Primary Goal
**Build an end-to-end, reproducible forecasting pipeline** that:
1. Processes 30,000 product-store time series efficiently
2. Prevents data leakage through proper temporal validation
3. Establishes baseline performance before advanced modeling
4. Implements multiple forecasting approaches (statistical, ML)
5. Evaluates using M5-aligned metrics
6. Delivers a user-friendly Streamlit application

### Secondary Goals
1. **Learning**: Understand time series modeling, cross-validation, and forecasting metrics
2. **Best Practices**: Implement production-quality code patterns
3. **Documentation**: Clear explanation of methodology for recruiter review
4. **Portfolio Quality**: Professional structure and presentation

## Forecasting Approach

### Stage 1: Data Understanding (EDA)
- Validate data integrity
- Analyze missing values, zeros, and anomalies
- Visualize seasonality and trends
- Examine product-store hierarchies
- Understand calendar and price effects

### Stage 2: Baseline Models
Before complex models, establish benchmarks:
- **Naive**: Forecast = previous period's value
- **Seasonal Naive**: Forecast = same day from previous year (or cycle)
- **Moving Average**: Average of recent N periods

**Purpose**: Any complex model must beat these baselines, or it's not worth using.

### Stage 3: Statistical Models
- **Exponential Smoothing**: Captures trend and seasonality
- **ARIMA/SARIMA**: Autoregressive models when stationarity can be achieved
- **State Space Models**: For products with strong seasonal patterns

### Stage 4: Machine Learning Regression
- **Features**: Lag features, rolling statistics, calendar features, price changes
- **Models**:
  - Random Forest (baseline ML)
  - XGBoost (gradient boosting)
  - LightGBM (memory-efficient boosting, if resources allow)

**Key Decision**: Train on **lagged features** (previous 1–90 days) rather than trying to capture entire history in a single model.

### Stage 5: Evaluation and Selection
- Compare all models using same validation period
- Use M5 metrics: MAE, RMSE, RMSSE, WRMSSE
- Select models based on validation performance, not training metrics
- Document why each model was or wasn't selected

### Stage 6: Deliverable
- **Pipeline Code**: Reproducible scripts for data → forecast
- **Streamlit App**: Interactive dashboard for exploration and forecasting

## Why This Approach?

### ✅ Respects Time Series Structure
- Chronological splits prevent future information leakage
- Validation is *realistic* (28 days ahead, like a true forecast scenario)

### ✅ Scalable and Memory-Efficient
- Feature-engineered ML avoids loading 30,000 series in memory
- Can process subsets and aggregate results
- Exploits efficient libraries (pandas, XGBoost, LightGBM)

### ✅ Interpretable
- Statistical models provide uncertainty estimates
- ML feature importance can be computed
- Clear baseline comparisons

### ✅ Production-Ready Pattern
- Real forecasting pipelines follow this structure
- Modular code for retraining and updates
- Logging and error handling for robustness

## Expected Outcomes

### 1. Code Artifacts
- Python modules in `src/` for reproducible processing
- Jupyter notebooks documenting exploration and experimentation
- Trained model files and feature encodings

### 2. Documentation
- Technical reports on data, methodology, and results
- Model evaluation summaries with metrics
- Decisions and trade-offs explained

### 3. Streamlit Application
- Load historical sales data
- Select store and product
- Display demand trends and patterns
- Generate 28-day forecast with uncertainty bounds
- Compare forecast to actual (where available)
- Display model performance and assumptions

### 4. Portfolio Value
- Demonstrates end-to-end DS project management
- Shows understanding of time series methodology
- Exhibits professional coding and documentation
- Provides clear learning narrative

## Limitations and Disclaimers

This project is **educational and demonstrates methodology**. It is *not* production-ready because:

1. **Limited Historical Data**: Only 5.3 years per product-store pair (may be insufficient for some patterns)
2. **Static Models**: No online learning or retraining pipeline demonstrated
3. **No A/B Testing**: Performance not validated on truly held-out test data
4. **Simplified Hierarchy**: Not implementing full hierarchical reconciliation
5. **No Uncertainty Quantification**: Point forecasts only (no confidence intervals in ML models)
6. **Limited Exogenous Features**: Real systems would include more business variables

## Success Criteria

| Criterion | Target | Status |
|-----------|--------|--------|
| Data pipeline reproducible | ✓ Working code, documented steps | — |
| Baseline models established | ✓ Naive, seasonal naive, MA | — |
| Statistical models implemented | ✓ Exponential smoothing, ARIMA | — |
| ML models implemented | ✓ XGBoost, LightGBM | — |
| Proper time series validation | ✓ Chronological splits, no leakage | — |
| M5 metrics computed | ✓ MAE, RMSE, RMSSE, WRMSSE | — |
| Streamlit app functional | ✓ Forecast display, interactivity | — |
| Code quality | ✓ Modular, documented, tested | — |
| Portfolio ready | ✓ Professional presentation | — |

---

*Document Version: 1.0*  
*Last Updated: 2026-12-27*
