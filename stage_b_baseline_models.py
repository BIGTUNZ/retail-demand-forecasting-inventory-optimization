"""
Stage B: Baseline Forecasting Models (Seasonal Naive vs Global LightGBM).

Executes a leak-free 28-day validation benchmark:
- Training history: d_1 to d_1913 (from sales_train_validation.csv)
- Validation actuals: d_1914 to d_1941 (from sales_train_evaluation.csv)
- Sample: configurable N product-store series (default 300), selected on training history only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

PROJ_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ_ROOT / 'src'))

from baselines import (  # noqa: E402
    CAT_COLS,
    FEATURE_COLS,
    build_price_matrix,
    build_snap_matrix,
    build_training_features,
    compute_metrics,
    encode_categoricals,
    prepare_calendar_lookup,
    recursive_lgbm_forecast,
    seasonal_naive_forecast,
)

META_COLS = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
JOIN_KEYS = ['item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
TRAIN_DAYS = [f'd_{i}' for i in range(1, 1914)]
VAL_DAYS = [f'd_{i}' for i in range(1914, 1942)]
HORIZON = 28


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run Stage B baseline forecasting pipeline.')
    parser.add_argument(
        '--sample-size',
        type=int,
        default=300,
        help='Number of product-store series sampled using training history only.',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for LightGBM reproducibility.',
    )
    return parser.parse_args()


def load_and_align_data(raw_dir: Path, sample_size: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Load CSVs, inspect samples, select series from training history only, and align validation actuals."""
    val_path = raw_dir / 'sales_train_validation.csv'
    eval_path = raw_dir / 'sales_train_evaluation.csv'

    print('--- Sample Check ---')
    val_head = pd.read_csv(val_path, nrows=3)
    eval_head = pd.read_csv(eval_path, nrows=3)
    print(f'sales_train_validation sample shape: {val_head.shape}, last 3 cols: {val_head.columns[-3:].tolist()}')
    print(f'sales_train_evaluation sample shape: {eval_head.shape}, last 3 cols: {eval_head.columns[-3:].tolist()}')

    print('\n--- Loading Full Sales & Metadata ---')
    t0 = time.perf_counter()
    calendar_df = pd.read_csv(raw_dir / 'calendar.csv')
    prices_df = pd.read_csv(raw_dir / 'sell_prices.csv')

    train_usecols = META_COLS + TRAIN_DAYS
    sales_train_df = pd.read_csv(val_path, usecols=train_usecols)
    print(f'Loaded sales_train_validation: {sales_train_df.shape}')

    # Select top-N series using TRAINING history only (d_1..d_1913)
    train_totals = sales_train_df[TRAIN_DAYS].sum(axis=1)
    top_idx = train_totals.nlargest(min(sample_size, len(sales_train_df))).index
    sample_train = sales_train_df.loc[top_idx].reset_index(drop=True)
    print(f'Selected {len(sample_train)} series by training-only total volume (d_1..d_1913).')
    print(f'Category breakdown: {sample_train["cat_id"].value_counts().to_dict()}')
    print(f'State breakdown:    {sample_train["state_id"].value_counts().to_dict()}')

    # Load only validation horizon actuals from evaluation file and align by product-store keys
    eval_usecols = JOIN_KEYS + VAL_DAYS
    sales_eval_df = pd.read_csv(eval_path, usecols=eval_usecols)
    print(f'Loaded sales_train_evaluation (validation cols): {sales_eval_df.shape}')

    aligned = sample_train[META_COLS].merge(sales_eval_df, on=JOIN_KEYS, how='left', validate='one_to_one')
    if aligned[VAL_DAYS].isna().any().any():
        raise ValueError('Missing validation actuals after aligning validation and evaluation files.')

    y_train_mat = sample_train[TRAIN_DAYS].to_numpy(dtype=np.float64)
    y_val_mat = aligned[VAL_DAYS].to_numpy(dtype=np.float64)
    sample_meta = sample_train[META_COLS].copy()

    print(f'Aligned matrices -> train: {y_train_mat.shape}, val: {y_val_mat.shape} ({time.perf_counter() - t0:.2f}s)')
    return sample_meta, y_train_mat, y_val_mat, calendar_df, prices_df


def create_comparison_chart(
    comparison_df: pd.DataFrame,
    y_val_mat: np.ndarray,
    sn_pred_mat: np.ndarray,
    lgbm_pred_mat: np.ndarray,
    val_dates: pd.Series,
    out_path: Path,
    sample_size: int,
) -> None:
    """Create one clean comparison chart: metric bars + aggregate 28-day forecast."""
    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.42, wspace=0.35)

    metrics = [
        ('MAE', 'MAE', 'Units'),
        ('RMSE', 'RMSE', 'Units'),
        ('WAPE', 'WAPE', '%'),
        ('Mean_Series_RMSSE', 'Mean Series RMSSE', 'Scaled (Full d_1–d_1913)'),
    ]
    colors = {'Seasonal Naive': '#5C7CFA', 'LightGBM': '#20C997'}

    for col_idx, (col_name, title, unit) in enumerate(metrics):
        ax = fig.add_subplot(gs[0, col_idx])
        models = comparison_df['Model'].tolist()
        vals = comparison_df[col_name].tolist()
        bars = ax.bar(models, vals, color=[colors[m] for m in models], width=0.58, edgecolor='#2B2D42', linewidth=0.6)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel(unit, fontsize=9)
        ax.tick_params(axis='x', labelsize=8.5, rotation=10)
        ax.grid(axis='y', linestyle='--', alpha=0.35)
        ymax = max(vals) if max(vals) > 0 else 1.0
        ax.set_ylim(0, ymax * 1.24)
        for bar, val in zip(bars, vals):
            if col_name == 'WAPE':
                fmt = f'{val:.2f}%'
            elif col_name == 'Mean_Series_RMSSE':
                fmt = f'{val:.6f}'
            else:
                fmt = f'{val:.3f}'
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + ymax * 0.03,
                fmt,
                ha='center',
                va='bottom',
                fontsize=8.2,
                fontweight='bold',
            )

    # Bottom row: Aggregate daily total across all sampled series
    ax_ts = fig.add_subplot(gs[1, :])
    actual_daily = y_val_mat.sum(axis=0)
    sn_daily = sn_pred_mat.sum(axis=0)
    lgbm_daily = lgbm_pred_mat.sum(axis=0)

    x_dates = pd.to_datetime(val_dates)
    ax_ts.plot(x_dates, actual_daily, marker='o', linewidth=2.2, markersize=4.5, color='#212529', label='Actual')
    ax_ts.plot(x_dates, sn_daily, marker='s', linewidth=1.8, markersize=4, linestyle='--', color='#5C7CFA', label='Seasonal Naive (Weekly)')
    ax_ts.plot(x_dates, lgbm_daily, marker='^', linewidth=1.9, markersize=4.5, color='#20C997', label='Global LightGBM (Recursive)')

    ax_ts.set_title(f'Aggregate Daily Demand Across {sample_size} Sampled Series (Validation: d_1914–d_1941)', fontsize=11.5, fontweight='bold')
    ax_ts.set_ylabel('Total Units Sold', fontsize=10)
    ax_ts.set_xlabel('Validation Date', fontsize=10)
    ax_ts.grid(True, linestyle='--', alpha=0.35)
    ax_ts.legend(frameon=True, fontsize=9.5, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.34))
    import matplotlib.dates as mdates
    ax_ts.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax_ts.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax_ts.tick_params(axis='x', labelsize=9)

    fig.suptitle(
        f'Stage B Baseline Forecast Comparison ({sample_size} Product-Store Series, d_1914–d_1941)',
        fontsize=13.5,
        fontweight='bold',
        y=0.98,
    )
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    args = parse_args()
    raw_dir = PROJ_ROOT / 'data' / 'raw'
    models_dir = PROJ_ROOT / 'models'
    metrics_dir = PROJ_ROOT / 'reports' / 'metrics'
    figures_dir = PROJ_ROOT / 'reports' / 'figures'

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    print('=' * 72)
    print('STAGE B: BASELINE FORECASTING')
    print('=' * 72)
    print(f'sys.executable: {sys.executable}')
    print(f'pandas={pd.__version__}, numpy={np.__version__}, sklearn={sklearn.__version__}, lightgbm={lgb.__version__}')
    print(f'sample_size={args.sample_size}, seed={args.seed}\n')

    # 1. Load & align data
    sample_meta, y_train_mat, y_val_mat, calendar_df, prices_df = load_and_align_data(raw_dir, args.sample_size)
    n_series = len(sample_meta)
    n_obs = n_series * HORIZON

    # 2. Seasonal Naive baseline (no leakage: repeats last observed training week d_1907..d_1913)
    print('\n--- Model 1: Seasonal Naive (Weekly, Training-Only) ---')
    t0 = time.perf_counter()
    sn_pred_mat = seasonal_naive_forecast(y_train_mat, horizon=HORIZON)
    sn_metrics = compute_metrics(y_val_mat, sn_pred_mat, y_train_mat)
    print(f'Completed in {time.perf_counter() - t0:.2f}s')
    print(
        f'MAE={sn_metrics["mae"]:.4f} | RMSE={sn_metrics["rmse"]:.4f} | '
        f'WAPE={sn_metrics["wape"]:.2f}% | Mean_Series_RMSSE={sn_metrics["rmsse"]:.6f} '
        f'(valid series={sn_metrics["valid_rmsse_series"]}/{n_series})'
    )

    # 3. Prepare leak-free features for Global LightGBM
    print('\n--- Model 2: Global LightGBM (Recursive 28-Day Forecast) ---')
    t0 = time.perf_counter()
    cal_lookup = prepare_calendar_lookup(calendar_df)
    cat_df, _ = encode_categoricals(sample_meta)
    snap_mat = build_snap_matrix(sample_meta, cal_lookup, max_day=1941)
    price_mat = build_price_matrix(sample_meta, prices_df, cal_lookup, max_day=1941)

    X_all, y_all, day_nums = build_training_features(
        sales_train=y_train_mat,
        cat_df=cat_df,
        cal_lookup=cal_lookup,
        snap_mat=snap_mat,
        price_mat=price_mat,
        start_day=29,
        end_day=1913,
    )
    print(f'Training feature matrix: {X_all.shape}, target: {y_all.shape} ({time.perf_counter() - t0:.2f}s)')

    # Internal temporal split inside d_29..d_1913 to select boosting rounds (never touching d_1914..d_1941)
    inner_val_mask = day_nums >= 1886
    inner_tr_mask = ~inner_val_mask

    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': 6,
        'min_child_samples': 50,
        'subsample': 0.8,
        'subsample_freq': 1,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'seed': args.seed,
        'n_jobs': -1,
        'verbose': -1,
    }

    t_train = time.perf_counter()
    dtrain_inner = lgb.Dataset(X_all.loc[inner_tr_mask], label=y_all[inner_tr_mask], categorical_feature=CAT_COLS)
    dval_inner = lgb.Dataset(
        X_all.loc[inner_val_mask],
        label=y_all[inner_val_mask],
        categorical_feature=CAT_COLS,
        reference=dtrain_inner,
    )
    inner_model = lgb.train(
        params,
        dtrain_inner,
        num_boost_round=1000,
        valid_sets=[dval_inner],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    best_iter = max(int(inner_model.best_iteration), 50)
    print(f'Internal temporal ES (d_1886..d_1913) best_iteration={best_iter}, inner_rmse={inner_model.best_score["valid_0"]["rmse"]:.4f}')

    # Refit final global model on full training window d_29..d_1913
    dtrain_full = lgb.Dataset(X_all, label=y_all, categorical_feature=CAT_COLS)
    lgbm_model = lgb.train(params, dtrain_full, num_boost_round=best_iter)
    train_seconds = time.perf_counter() - t_train
    print(f'Final LightGBM trained on d_29..d_1913 ({len(y_all):,} rows, {best_iter} trees) in {train_seconds:.2f}s')

    # Recursive 28-day forecast for d_1914..d_1941 (strictly no validation actuals used)
    lgbm_pred_mat = recursive_lgbm_forecast(
        model=lgbm_model,
        sales_train=y_train_mat,
        cat_df=cat_df,
        cal_lookup=cal_lookup,
        snap_mat=snap_mat,
        price_mat=price_mat,
        first_forecast_day=1914,
        horizon=HORIZON,
    )
    lgbm_metrics = compute_metrics(y_val_mat, lgbm_pred_mat, y_train_mat)
    print(
        f'MAE={lgbm_metrics["mae"]:.4f} | RMSE={lgbm_metrics["rmse"]:.4f} | '
        f'WAPE={lgbm_metrics["wape"]:.2f}% | Mean_Series_RMSSE={lgbm_metrics["rmsse"]:.6f} '
        f'(valid series={lgbm_metrics["valid_rmsse_series"]}/{n_series})'
    )

    # 4. Save artifacts
    print('\n--- Saving Artifacts ---')
    model_path = models_dir / 'baseline_lightgbm_model.txt'
    lgbm_model.save_model(str(model_path))

    val_day_nums = list(range(1914, 1942))
    val_dates = cal_lookup.loc[val_day_nums, 'date'].reset_index(drop=True)

    pred_df = pd.DataFrame(
        {
            'id': np.repeat(sample_meta['id'].to_numpy(), HORIZON),
            'item_id': np.repeat(sample_meta['item_id'].to_numpy(), HORIZON),
            'dept_id': np.repeat(sample_meta['dept_id'].to_numpy(), HORIZON),
            'cat_id': np.repeat(sample_meta['cat_id'].to_numpy(), HORIZON),
            'store_id': np.repeat(sample_meta['store_id'].to_numpy(), HORIZON),
            'state_id': np.repeat(sample_meta['state_id'].to_numpy(), HORIZON),
            'd': np.tile(VAL_DAYS, n_series),
            'horizon': np.tile(np.arange(1, HORIZON + 1), n_series),
            'date': np.tile(val_dates.to_numpy(), n_series),
            'actual': y_val_mat.ravel(),
            'seasonal_naive': sn_pred_mat.ravel(),
            'lightgbm': lgbm_pred_mat.ravel(),
        }
    )
    pred_path = metrics_dir / 'baseline_validation_predictions.csv'
    pred_df.to_csv(pred_path, index=False)

    comparison_df = pd.DataFrame(
        [
            {
                'Model': 'Seasonal Naive',
                'MAE': sn_metrics['mae'],
                'RMSE': sn_metrics['rmse'],
                'WAPE': sn_metrics['wape'],
                'Mean_Series_RMSSE': sn_metrics['rmsse'],
            },
            {
                'Model': 'LightGBM',
                'MAE': lgbm_metrics['mae'],
                'RMSE': lgbm_metrics['rmse'],
                'WAPE': lgbm_metrics['wape'],
                'Mean_Series_RMSSE': lgbm_metrics['rmsse'],
            },
        ]
    )
    comparison_path = metrics_dir / 'baseline_comparison.csv'
    comparison_df.to_csv(comparison_path, index=False)

    fig_path = figures_dir / 'baseline_model_comparison.png'
    create_comparison_chart(
        comparison_df=comparison_df,
        y_val_mat=y_val_mat,
        sn_pred_mat=sn_pred_mat,
        lgbm_pred_mat=lgbm_pred_mat,
        val_dates=val_dates,
        out_path=fig_path,
        sample_size=n_series,
    )

    summary = {
        'stage': 'B - Baseline Models',
        'python_executable': sys.executable,
        'sample_size': n_series,
        'sampling_method': 'top_total_sales_d1_to_d1913_only',
        'training_period': 'd_1 to d_1913',
        'lightgbm_train_window': 'd_29 to d_1913',
        'lightgbm_train_rows': int(len(y_all)),
        'lightgbm_best_iteration': best_iter,
        'lightgbm_forecast_mode': 'recursive_28_day',
        'lightgbm_features': FEATURE_COLS,
        'validation_period': 'd_1914 to d_1941',
        'validation_observations': int(n_obs),
        'valid_rmsse_series': sn_metrics['valid_rmsse_series'],
        'models': {
            'seasonal_naive': {
                'mae': round(sn_metrics['mae'], 6),
                'rmse': round(sn_metrics['rmse'], 6),
                'wape_pct': round(sn_metrics['wape'], 4),
                'mean_series_rmsse': round(sn_metrics['rmsse'], 6),
            },
            'lightgbm': {
                'mae': round(lgbm_metrics['mae'], 6),
                'rmse': round(lgbm_metrics['rmse'], 6),
                'wape_pct': round(lgbm_metrics['wape'], 4),
                'mean_series_rmsse': round(lgbm_metrics['rmsse'], 6),
            },
        },
        'improvement_vs_seasonal_naive_pct': {
            'mae_pct': round((sn_metrics['mae'] - lgbm_metrics['mae']) / sn_metrics['mae'] * 100.0, 2),
            'rmse_pct': round((sn_metrics['rmse'] - lgbm_metrics['rmse']) / sn_metrics['rmse'] * 100.0, 2),
            'wape_pct': round((sn_metrics['wape'] - lgbm_metrics['wape']) / sn_metrics['wape'] * 100.0, 2),
            'mean_series_rmsse_pct': round((sn_metrics['rmsse'] - lgbm_metrics['rmsse']) / sn_metrics['rmsse'] * 100.0, 2),
        },
        'artifacts': {
            'model': str(model_path.relative_to(PROJ_ROOT)),
            'predictions': str(pred_path.relative_to(PROJ_ROOT)),
            'metrics': str(comparison_path.relative_to(PROJ_ROOT)),
            'chart': str(fig_path.relative_to(PROJ_ROOT)),
        },
        'execution_status': 'completed_with_verified_training',
        'rmsse_definition': (
            'Unweighted mean per-series RMSSE using full training history (d_1 to d_1913, '
            'including leading zeros) in the naive 1-step MSE denominator. '
            'Not official M5 WRMSSE (which is hierarchically weighted by dollar sales across all series).'
        ),
        'sampling_note': (
            f'The {n_series} evaluated series are top-volume product-store series selected using '
            'd_1 to d_1913 training volume only. They are not a representative evaluation of the '
            'complete M5 dataset (30,490 product-store series, which includes many sparse/intermittent '
            'low-volume series).'
        ),
    }
    summary_path = metrics_dir / 'stage_b_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print(f'Saved model:       {model_path}')
    print(f'Saved predictions: {pred_path} ({len(pred_df):,} rows)')
    print(f'Saved metrics:     {comparison_path}')
    print(f'Saved summary:     {summary_path}')
    print(f'Saved chart:       {fig_path}')

    print('\n' + '=' * 72)
    print('MODEL COMPARISON TABLE')
    print('=' * 72)
    print(comparison_df.to_string(index=False))
    print('\nStage B complete.')


if __name__ == '__main__':
    main()
