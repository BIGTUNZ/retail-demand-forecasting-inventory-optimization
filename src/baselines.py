"""
Baseline forecasting utilities: Seasonal Naive, Global LightGBM, and M5 metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


CAT_COLS = ['store_id', 'item_id', 'dept_id', 'cat_id', 'state_id']
LAG_DAYS = (1, 7, 14, 28)
FEATURE_COLS = [
    'store_id',
    'item_id',
    'dept_id',
    'cat_id',
    'state_id',
    'lag_1',
    'lag_7',
    'lag_14',
    'lag_28',
    'roll_mean_7',
    'roll_mean_28',
    'roll_std_7',
    'dow',
    'day',
    'month',
    'is_weekend',
    'snap',
    'sell_price',
]


def seasonal_naive_forecast(train_matrix: np.ndarray, horizon: int = 28) -> np.ndarray:
    """
    Forecast using the corresponding weekday from the last observed training week.

    Parameters
    ----------
    train_matrix : np.ndarray
        Array of shape (n_series, n_train_days) containing training sales only.
    horizon : int
        Number of future days to forecast.

    Returns
    -------
    np.ndarray
        Forecast matrix of shape (n_series, horizon).
    """
    if train_matrix.shape[1] < 7:
        raise ValueError("Need at least 7 days of training history for weekly seasonal naive.")

    last_week = train_matrix[:, -7:]
    idx = np.arange(horizon) % 7
    return last_week[:, idx].astype(np.float64)


def prepare_calendar_lookup(calendar_df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess calendar metadata indexed by integer day number (1..1969)."""
    cal = calendar_df.copy()
    cal['day_num'] = cal['d'].str.replace('d_', '', regex=False).astype(int)
    dates = pd.to_datetime(cal['date'])
    cal['dow'] = dates.dt.dayofweek.astype(np.int8)
    cal['day'] = dates.dt.day.astype(np.int8)
    cal['month'] = dates.dt.month.astype(np.int8)
    cal['is_weekend'] = (cal['dow'] >= 5).astype(np.int8)
    return cal.set_index('day_num')


def build_price_matrix(
    sample_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    cal_lookup: pd.DataFrame,
    max_day: int,
) -> np.ndarray:
    """
    Build a (n_series, max_day) sell_price matrix aligned to day_num 1..max_day.
    Missing prices before a product's launch remain NaN; later gaps are forward-filled.
    """
    keys = sample_df[['store_id', 'item_id']].drop_duplicates()
    price_sub = prices_df.merge(keys, on=['store_id', 'item_id'], how='inner')

    wk_map = cal_lookup.loc[1:max_day, ['wm_yr_wk']].reset_index()
    price_daily = price_sub.merge(wk_map, on='wm_yr_wk', how='inner')

    n_series = len(sample_df)
    pair_to_idx = {
        (row.store_id, row.item_id): i
        for i, row in enumerate(sample_df[['store_id', 'item_id']].itertuples(index=False))
    }
    row_idx = [pair_to_idx[(s, it)] for s, it in zip(price_daily['store_id'], price_daily['item_id'])]
    col_idx = price_daily['day_num'].to_numpy() - 1

    price_mat = np.full((n_series, max_day), np.nan, dtype=np.float32)
    price_mat[row_idx, col_idx] = price_daily['sell_price'].to_numpy(dtype=np.float32)

    # Forward-fill across time only (no backward fill from future prices).
    price_df = pd.DataFrame(price_mat).ffill(axis=1)
    return price_df.to_numpy(dtype=np.float32)


def build_snap_matrix(sample_df: pd.DataFrame, cal_lookup: pd.DataFrame, max_day: int) -> np.ndarray:
    """Build a (n_series, max_day) state-specific SNAP indicator matrix."""
    n_series = len(sample_df)
    snap_mat = np.zeros((n_series, max_day), dtype=np.int8)
    states = sample_df['state_id'].to_numpy()
    cal_slice = cal_lookup.loc[1:max_day]

    for state in ('CA', 'TX', 'WI'):
        col = f'snap_{state}'
        if col in cal_slice.columns:
            mask = states == state
            if np.any(mask):
                snap_mat[mask, :] = cal_slice[col].to_numpy(dtype=np.int8)
    return snap_mat


def encode_categoricals(sample_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Encode static categorical metadata using sampled training series only."""
    encoded = pd.DataFrame(index=np.arange(len(sample_df)))
    encoders: dict[str, dict[str, int]] = {}
    for col in CAT_COLS:
        cats = sorted(sample_df[col].unique().tolist())
        mapping = {val: idx for idx, val in enumerate(cats)}
        encoded[col] = sample_df[col].map(mapping).astype(np.int32)
        encoders[col] = mapping
    return encoded, encoders


def build_training_features(
    sales_train: np.ndarray,
    cat_df: pd.DataFrame,
    cal_lookup: pd.DataFrame,
    snap_mat: np.ndarray,
    price_mat: np.ndarray,
    start_day: int = 29,
    end_day: int = 1913,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Vectorized feature matrix for 1-step-ahead training on day_num in [start_day, end_day].
    All lag and rolling features use strictly past days (< day_num).
    """
    if start_day <= max(LAG_DAYS):
        raise ValueError(f"start_day must be > {max(LAG_DAYS)} to avoid padding lags.")

    n_series = sales_train.shape[0]
    days = np.arange(start_day, end_day + 1)
    n_days = len(days)

    # Precompute shifted cumulative sums for fast rolling mean/std strictly ending at t-1
    sales_f64 = sales_train[:, :end_day].astype(np.float64)
    csum = np.concatenate([np.zeros((n_series, 1), dtype=np.float64), np.cumsum(sales_f64, axis=1)], axis=1)
    csum2 = np.concatenate([np.zeros((n_series, 1), dtype=np.float64), np.cumsum(sales_f64 ** 2, axis=1)], axis=1)

    t_idx = days - 1  # 0-based index for day_num in sales_train

    lag_1 = sales_f64[:, t_idx - 1]
    lag_7 = sales_f64[:, t_idx - 7]
    lag_14 = sales_f64[:, t_idx - 14]
    lag_28 = sales_f64[:, t_idx - 28]

    roll_sum_7 = csum[:, t_idx] - csum[:, t_idx - 7]
    roll_sum2_7 = csum2[:, t_idx] - csum2[:, t_idx - 7]
    roll_mean_7 = roll_sum_7 / 7.0
    roll_var_7 = np.maximum(roll_sum2_7 / 7.0 - roll_mean_7 ** 2, 0.0)
    roll_std_7 = np.sqrt(roll_var_7)

    roll_mean_28 = (csum[:, t_idx] - csum[:, t_idx - 28]) / 28.0

    cal_slice = cal_lookup.loc[days]
    dow = np.broadcast_to(cal_slice['dow'].to_numpy(dtype=np.int8), (n_series, n_days))
    dom = np.broadcast_to(cal_slice['day'].to_numpy(dtype=np.int8), (n_series, n_days))
    month = np.broadcast_to(cal_slice['month'].to_numpy(dtype=np.int8), (n_series, n_days))
    is_weekend = np.broadcast_to(cal_slice['is_weekend'].to_numpy(dtype=np.int8), (n_series, n_days))
    snap = snap_mat[:, t_idx]
    price = price_mat[:, t_idx]

    data = {
        'store_id': np.repeat(cat_df['store_id'].to_numpy(), n_days),
        'item_id': np.repeat(cat_df['item_id'].to_numpy(), n_days),
        'dept_id': np.repeat(cat_df['dept_id'].to_numpy(), n_days),
        'cat_id': np.repeat(cat_df['cat_id'].to_numpy(), n_days),
        'state_id': np.repeat(cat_df['state_id'].to_numpy(), n_days),
        'lag_1': lag_1.ravel().astype(np.float32),
        'lag_7': lag_7.ravel().astype(np.float32),
        'lag_14': lag_14.ravel().astype(np.float32),
        'lag_28': lag_28.ravel().astype(np.float32),
        'roll_mean_7': roll_mean_7.ravel().astype(np.float32),
        'roll_mean_28': roll_mean_28.ravel().astype(np.float32),
        'roll_std_7': roll_std_7.ravel().astype(np.float32),
        'dow': dow.ravel(),
        'day': dom.ravel(),
        'month': month.ravel(),
        'is_weekend': is_weekend.ravel(),
        'snap': snap.ravel(),
        'sell_price': price.ravel(),
    }

    X = pd.DataFrame(data, columns=FEATURE_COLS)
    y = sales_f64[:, t_idx].ravel().astype(np.float32)
    day_nums = np.tile(days, n_series)
    return X, y, day_nums


def recursive_lgbm_forecast(
    model,
    sales_train: np.ndarray,
    cat_df: pd.DataFrame,
    cal_lookup: pd.DataFrame,
    snap_mat: np.ndarray,
    price_mat: np.ndarray,
    first_forecast_day: int = 1914,
    horizon: int = 28,
) -> np.ndarray:
    """
    Generate leak-free multi-step forecasts recursively.
    At each horizon step, lag/rolling features use historical training sales plus
    only the model's own prior predictions (clipped at >= 0).
    """
    n_series = sales_train.shape[0]
    n_hist = first_forecast_day - 1
    history = np.zeros((n_series, n_hist + horizon), dtype=np.float64)
    history[:, :n_hist] = sales_train[:, :n_hist]

    preds = np.zeros((n_series, horizon), dtype=np.float64)

    for h in range(horizon):
        day_num = first_forecast_day + h
        t_idx = day_num - 1
        cal_row = cal_lookup.loc[day_num]

        win_7 = history[:, t_idx - 7:t_idx]
        win_28 = history[:, t_idx - 28:t_idx]

        step_df = pd.DataFrame(
            {
                'store_id': cat_df['store_id'].to_numpy(),
                'item_id': cat_df['item_id'].to_numpy(),
                'dept_id': cat_df['dept_id'].to_numpy(),
                'cat_id': cat_df['cat_id'].to_numpy(),
                'state_id': cat_df['state_id'].to_numpy(),
                'lag_1': history[:, t_idx - 1].astype(np.float32),
                'lag_7': history[:, t_idx - 7].astype(np.float32),
                'lag_14': history[:, t_idx - 14].astype(np.float32),
                'lag_28': history[:, t_idx - 28].astype(np.float32),
                'roll_mean_7': win_7.mean(axis=1).astype(np.float32),
                'roll_mean_28': win_28.mean(axis=1).astype(np.float32),
                'roll_std_7': win_7.std(axis=1).astype(np.float32),
                'dow': np.full(n_series, int(cal_row['dow']), dtype=np.int8),
                'day': np.full(n_series, int(cal_row['day']), dtype=np.int8),
                'month': np.full(n_series, int(cal_row['month']), dtype=np.int8),
                'is_weekend': np.full(n_series, int(cal_row['is_weekend']), dtype=np.int8),
                'snap': snap_mat[:, t_idx],
                'sell_price': price_mat[:, t_idx],
            },
            columns=FEATURE_COLS,
        )

        step_pred = np.clip(model.predict(step_df), 0.0, None)
        preds[:, h] = step_pred
        history[:, t_idx] = step_pred

    return preds


def compute_rmsse_per_series(
    y_train_matrix: np.ndarray,
    y_val_matrix: np.ndarray,
    y_pred_matrix: np.ndarray,
) -> tuple[np.ndarray, int]:
    """
    Compute per-series RMSSE using the full training history (d_1 to d_1913,
    including leading zeros) in the naive 1-step MSE denominator:

        RMSSE_i = sqrt( mean((y_val_i - y_pred_i)^2) / mean(diff(y_train_i)^2) )

    Note: Averaging these values yields unweighted mean per-series RMSSE, which
    is distinct from the official M5 WRMSSE (weighted across hierarchical levels
    by dollar sales).
    """
    n_series = y_val_matrix.shape[0]
    rmsse_vals = np.full(n_series, np.nan, dtype=np.float64)

    for i in range(n_series):
        train_i = y_train_matrix[i]
        if len(train_i) < 2:
            continue
        scale_mse = np.mean(np.diff(train_i) ** 2)
        if scale_mse <= 0:
            continue
        forecast_mse = np.mean((y_val_matrix[i] - y_pred_matrix[i]) ** 2)
        rmsse_vals[i] = np.sqrt(forecast_mse / scale_mse)

    valid_count = int(np.sum(np.isfinite(rmsse_vals)))
    return rmsse_vals, valid_count


def compute_metrics(
    y_true_matrix: np.ndarray,
    y_pred_matrix: np.ndarray,
    y_train_matrix: np.ndarray | None = None,
) -> dict[str, float | int | None]:
    """
    Compute MAE, RMSE, WAPE (%), and unweighted mean per-series RMSSE on
    (n_series, horizon) matrices. Does not compute official M5 WRMSSE.
    """
    y_true = y_true_matrix.ravel().astype(np.float64)
    y_pred = y_pred_matrix.ravel().astype(np.float64)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    denom = np.sum(np.abs(y_true))
    wape = float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0) if denom > 0 else float('nan')

    rmsse = None
    valid_rmsse_series = 0
    if y_train_matrix is not None:
        rmsse_vals, valid_rmsse_series = compute_rmsse_per_series(
            y_train_matrix, y_true_matrix, y_pred_matrix
        )
        if valid_rmsse_series > 0:
            rmsse = float(np.nanmean(rmsse_vals))

    return {
        'mae': mae,
        'rmse': rmse,
        'wape': wape,
        'rmsse': rmsse,
        'valid_rmsse_series': valid_rmsse_series,
    }
