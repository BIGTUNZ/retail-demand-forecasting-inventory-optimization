"""
Stage D: Interactive Retail Demand Forecasting & Inventory Optimization Dashboard.

Launch command:
    C:\\Users\\USER\\anaconda3\\python.exe -m streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(PROJ_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT / 'src'))

from inventory_optimization import (  # noqa: E402
    InventoryPolicyConfig,
    calculate_replenishment_qty,
    compute_series_policy,
    optimize_inventory_table,
    service_level_to_z,
    simulate_series_inventory,
    summarize_simulation,
)

# ---------------------------------------------------------------------------
# Page Config & Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title='Retail Demand & Inventory Dashboard',
    page_icon='📦',
    layout='wide',
    initial_sidebar_state='expanded',
)

COLORS = {
    'navy': '#0F172A',
    'slate': '#475569',
    'muted': '#64748B',
    'border': '#E2E8F0',
    'bg': '#F8FAFC',
    'card': '#FFFFFF',
    'teal': '#0D9488',
    'teal_soft': '#CCFBF1',
    'indigo': '#4F46E5',
    'indigo_soft': '#E0E7FF',
    'amber': '#D97706',
    'amber_soft': '#FEF3C7',
    'red': '#DC2626',
    'red_soft': '#FEE2E2',
    'green': '#059669',
    'actual': '#0F172A',
}

MODEL_LABELS = {
    'lightgbm': 'LightGBM',
    'seasonal_naive': 'Seasonal Naive',
}

st.markdown(
    """
    <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }
        .hero-card {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 65%, #0F766E 100%);
            color: #FFFFFF;
            border-radius: 14px;
            padding: 1.35rem 1.7rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 0.25rem 0;
        }
        .hero-sub {
            font-size: 0.94rem;
            color: #CBD5E1;
            margin: 0 0 0.75rem 0;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #F8FAFC;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            letter-spacing: 0.01em;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.52rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
            margin-bottom: 0.25rem;
        }
        .kpi-foot {
            font-size: 0.78rem;
            color: #475569;
            line-height: 1.3;
        }
        .kpi-accent-teal { border-top: 3px solid #0D9488; }
        .kpi-accent-indigo { border-top: 3px solid #4F46E5; }
        .kpi-accent-amber { border-top: 3px solid #D97706; }
        .kpi-accent-red { border-top: 3px solid #DC2626; }
        .kpi-accent-slate { border-top: 3px solid #0F172A; }
        .info-panel {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0D9488;
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            margin: 0.65rem 0 1rem 0;
            font-size: 0.92rem;
            color: #1E293B;
            line-height: 1.5;
        }
        .warning-panel {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-top: 0.85rem;
            font-size: 0.86rem;
            color: #78350F;
            line-height: 1.5;
        }
        .section-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0.5rem 0 0.65rem 0;
        }
        .section-note {
            font-size: 0.86rem;
            color: #475569;
            margin: -0.35rem 0 0.75rem 0;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 600;
            font-size: 0.92rem;
            padding: 0.55rem 1rem;
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: #0D9488;
            border-bottom-color: #0D9488;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data Loaders & Computation Wrappers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_artifacts() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, dict]:
    metrics_dir = PROJ_ROOT / 'reports' / 'metrics'
    preds_df = pd.read_csv(metrics_dir / 'baseline_validation_predictions.csv')
    comp_df = pd.read_csv(metrics_dir / 'baseline_comparison.csv')
    default_rec_df = pd.read_csv(metrics_dir / 'inventory_recommendations.csv')
    with open(metrics_dir / 'stage_b_summary.json', 'r', encoding='utf-8') as f:
        stage_b_summary = json.load(f)
    with open(metrics_dir / 'inventory_simulation_summary.json', 'r', encoding='utf-8') as f:
        inv_summary = json.load(f)
    return preds_df, comp_df, default_rec_df, stage_b_summary, inv_summary


@st.cache_data(show_spinner=False)
def compute_portfolio_inventory(
    _preds_df: pd.DataFrame,
    lead_time_days: int,
    service_level: float,
    review_period_days: int,
    initial_inventory_days: float,
    initial_inventory_override: float | None,
    forecast_col: str,
) -> tuple[pd.DataFrame, dict]:
    config = InventoryPolicyConfig(
        lead_time_days=lead_time_days,
        service_level=service_level,
        review_period_days=review_period_days,
        initial_inventory_days=initial_inventory_days,
        initial_inventory_override=initial_inventory_override,
        forecast_col=forecast_col,
    )
    rec_df = optimize_inventory_table(_preds_df, config)
    summary = summarize_simulation(rec_df, config)
    return rec_df, summary


def build_daily_inventory_trace(
    forecast_demand: np.ndarray,
    actual_demand: np.ndarray,
    dates: pd.Series,
    config: InventoryPolicyConfig,
) -> pd.DataFrame:
    """
    Build a day-by-day simulated inventory trace for plotting, reusing
    compute_series_policy and calculate_replenishment_qty from src/inventory_optimization.py.
    """
    policy = compute_series_policy(forecast_demand, config)
    horizon = len(actual_demand)
    on_hand = policy['initial_inventory_simulated']
    target_stock = policy['target_stock_level']
    arrivals = np.zeros(horizon, dtype=np.float64)
    on_order = 0.0

    rows = []
    for t in range(horizon):
        received_t = 0.0
        if arrivals[t] > 0.0:
            received_t = arrivals[t]
            on_hand += received_t
            on_order = max(0.0, on_order - received_t)

        order_t = 0.0
        is_review_day = True if config.review_period_days == 0 else (t % config.review_period_days == 0)
        if is_review_day:
            inv_position = on_hand + on_order
            order_t = calculate_replenishment_qty(target_stock, inv_position)
            if order_t > 0.0:
                on_order += order_t
                arrival_day = t + config.lead_time_days
                if arrival_day < horizon:
                    arrivals[arrival_day] += order_t

        demand_t = float(actual_demand[t])
        fulfilled_t = min(on_hand, demand_t)
        unfulfilled_t = demand_t - fulfilled_t
        on_hand -= fulfilled_t

        rows.append(
            {
                'date': dates.iloc[t],
                'day_index': t + 1,
                'actual_demand': demand_t,
                'forecast_demand': float(forecast_demand[t]),
                'order_placed': order_t,
                'order_received': received_t,
                'ending_on_hand': on_hand,
                'unfulfilled': unfulfilled_t,
                'reorder_point': policy['reorder_point'],
                'target_stock_level': target_stock,
            }
        )
    return pd.DataFrame(rows)


def render_kpi_card(label: str, value: str, footnote: str, accent: str = 'slate') -> str:
    return (
        f'<div class="kpi-card kpi-accent-{accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-foot">{footnote}</div>'
        f'</div>'
    )


def style_plotly_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        template='plotly_white',
        font=dict(family='Inter, Segoe UI, sans-serif', size=12, color=COLORS['navy']),
        plot_bgcolor='#FFFFFF',
        paper_bgcolor='#FFFFFF',
        margin=dict(l=48, r=24, t=54, b=46),
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1.0),
    )
    fig.update_xaxes(showgrid=True, gridcolor='#F1F5F9', zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor='#F1F5F9', zeroline=False)
    return fig


def is_default_policy(config: InventoryPolicyConfig) -> bool:
    return (
        config.lead_time_days == 7
        and abs(config.service_level - 0.95) < 1e-9
        and config.review_period_days == 7
        and abs(config.initial_inventory_days - 7.0) < 1e-9
        and config.initial_inventory_override is None
        and config.forecast_col == 'lightgbm'
    )


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    try:
        preds_df, comp_df, default_rec_df, stage_b_summary, default_inv_summary = load_artifacts()
    except FileNotFoundError as exc:
        st.error(f'Required Stage B/C artifact missing: {exc}')
        st.stop()

    # Sidebar Controls
    with st.sidebar:
        st.markdown('### Dashboard Controls')
        st.caption('Select a product-store series and configure inventory policy assumptions.')

        st.markdown('**1. Demand Forecasting Selection**')
        forecast_col = st.radio(
            'Forecast model',
            options=['lightgbm', 'seasonal_naive'],
            format_func=lambda k: MODEL_LABELS[k],
            horizontal=True,
        )

        stores = sorted(preds_df['store_id'].unique().tolist())
        selected_store = st.selectbox('Store', options=stores, index=0)

        store_items = (
            preds_df.loc[preds_df['store_id'] == selected_store, ['item_id', 'cat_id', 'dept_id', 'id']]
            .drop_duplicates()
            .sort_values('item_id')
        )
        item_options = store_items['item_id'].tolist()
        selected_item = st.selectbox('Product / Item', options=item_options, index=0)

        st.divider()
        st.markdown('**2. Inventory Policy Parameters**')
        st.caption('Adjustments recalculate safety stock, ROP, orders, and simulation live.')

        lead_time_days = st.slider('Supplier lead time (days)', min_value=1, max_value=21, value=7, step=1)
        service_level_pct = st.slider('Target service level (%)', min_value=80, max_value=99, value=95, step=1)
        review_period_days = st.slider('Review period (days)', min_value=1, max_value=14, value=7, step=1)

        inv_mode = st.radio(
            'Opening inventory assumption',
            options=['Days of forecast cover', 'Fixed units per series'],
            horizontal=False,
        )
        if inv_mode == 'Days of forecast cover':
            initial_inventory_days = float(
                st.slider('Initial cover (days of avg forecast)', min_value=0, max_value=28, value=7, step=1)
            )
            initial_inventory_override = None
        else:
            initial_inventory_days = 7.0
            initial_inventory_override = float(
                st.number_input('Fixed opening stock (units)', min_value=0, max_value=5000, value=100, step=10)
            )

        active_config = InventoryPolicyConfig(
            lead_time_days=lead_time_days,
            service_level=service_level_pct / 100.0,
            review_period_days=review_period_days,
            initial_inventory_days=initial_inventory_days,
            initial_inventory_override=initial_inventory_override,
            forecast_col=forecast_col,
        )

    # Reuse precomputed Stage C CSV/JSON when on default policy; otherwise recalculate live
    if is_default_policy(active_config):
        active_rec_df = default_rec_df
        active_summary = default_inv_summary['primary_policy_results']
        policy_source_label = 'Precomputed Stage C default policy'
    else:
        active_rec_df, active_summary = compute_portfolio_inventory(
            preds_df,
            lead_time_days=active_config.lead_time_days,
            service_level=active_config.service_level,
            review_period_days=active_config.review_period_days,
            initial_inventory_days=active_config.initial_inventory_days,
            initial_inventory_override=active_config.initial_inventory_override,
            forecast_col=active_config.forecast_col,
        )
        policy_source_label = 'Live recalculated via src/inventory_optimization.py'

    # Selected series slice
    series_df = (
        preds_df.loc[(preds_df['store_id'] == selected_store) & (preds_df['item_id'] == selected_item)]
        .sort_values('horizon')
        .reset_index(drop=True)
    )
    series_id = str(series_df['id'].iloc[0])
    series_cat = str(series_df['cat_id'].iloc[0])
    series_dept = str(series_df['dept_id'].iloc[0])
    series_state = str(series_df['state_id'].iloc[0])

    # Hero Header
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">Retail Demand Forecasting &amp; Inventory Optimization</div>
            <div class="hero-sub">
                Decision-support dashboard converting M5 validation forecasts into transparent periodic-review replenishment recommendations.
            </div>
            <div class="badge-row">
                <span class="hero-badge">Historical Validation: d_1914–d_1941 (2016-04-25 to 2016-05-22)</span>
                <span class="hero-badge">300 Top-Volume Series (M5 Sample)</span>
                <span class="hero-badge">Active Model: {MODEL_LABELS[forecast_col]}</span>
                <span class="hero-badge">Policy: R={review_period_days}d · L={lead_time_days}d · SL={service_level_pct}%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_overview, tab_forecast, tab_inventory, tab_store_cat, tab_models = st.tabs(
        [
            'Executive Overview',
            'Demand Forecasting',
            'Inventory Optimization',
            'Store & Category Analysis',
            'Model Comparison',
        ]
    )

    # -----------------------------------------------------------------------
    # A. Executive Overview
    # -----------------------------------------------------------------------
    with tab_overview:
        lgbm_wape = float(comp_df.loc[comp_df['Model'] == 'LightGBM', 'WAPE'].iloc[0])
        sn_wape = float(comp_df.loc[comp_df['Model'] == 'Seasonal Naive', 'WAPE'].iloc[0])
        kpi_cols = st.columns(6)
        kpis = [
            (
                'Total Forecast Demand',
                f'{active_summary["total_forecast_demand"]:,.0f}',
                f'28-day sum ({MODEL_LABELS[forecast_col]})',
                'teal',
            ),
            (
                'Actual Validation Demand',
                f'{active_summary["total_actual_demand"]:,.0f}',
                'd_1914–d_1941 observed units',
                'slate',
            ),
            (
                'LightGBM WAPE',
                f'{lgbm_wape:.2f}%',
                f'{sn_wape - lgbm_wape:.2f} pp vs Seasonal Naive',
                'teal',
            ),
            (
                'Inventory Fill Rate',
                f'{active_summary["portfolio_fill_rate_pct"]:.2f}%',
                f'Target SL: {service_level_pct}% (simulated)',
                'indigo',
            ),
            (
                'Unfulfilled Demand',
                f'{active_summary["total_unfulfilled_demand"]:,.0f}',
                'Lost / short units (simulated)',
                'amber',
            ),
            (
                'Stockout Days',
                f'{active_summary["total_stockout_days"]:,}',
                f'{active_summary["series_with_any_stockout"]}/300 series affected',
                'red',
            ),
        ]
        for col, (lbl, val, foot, acc) in zip(kpi_cols, kpis):
            with col:
                st.markdown(render_kpi_card(lbl, val, foot, acc), unsafe_allow_html=True)

        st.markdown(
            """
            <div class="info-panel">
                <strong>How to read these indicators:</strong>
                <strong>WAPE</strong> measures total forecast error as a percentage of actual demand (lower is better).
                <strong>Fill Rate</strong> is the share of actual validation demand fulfilled from simulated on-hand stock.
                <strong>Unfulfilled Demand</strong> and <strong>Stockout Days</strong> show shortfalls when demand exceeds available simulated stock under the selected lead time and review policy.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Aggregate 28-day demand chart
        daily_agg = (
            preds_df.groupby(['horizon', 'date'], as_index=False)[['actual', 'lightgbm', 'seasonal_naive']]
            .sum()
            .sort_values('horizon')
        )
        fig_agg = go.Figure()
        fig_agg.add_trace(
            go.Scatter(
                x=daily_agg['date'],
                y=daily_agg['actual'],
                name='Actual Validation Demand',
                mode='lines+markers',
                line=dict(color=COLORS['actual'], width=2.6),
                marker=dict(size=6),
            )
        )
        fig_agg.add_trace(
            go.Scatter(
                x=daily_agg['date'],
                y=daily_agg[forecast_col],
                name=f'{MODEL_LABELS[forecast_col]} Forecast',
                mode='lines+markers',
                line=dict(
                    color=COLORS['teal'] if forecast_col == 'lightgbm' else COLORS['indigo'],
                    width=2.3,
                    dash='solid' if forecast_col == 'lightgbm' else 'dash',
                ),
                marker=dict(size=5.5),
            )
        )
        fig_agg.update_layout(
            title=f'Aggregate Daily Demand Across 300 Sampled Series (d_1914–d_1941)',
            xaxis_title='Validation Date',
            yaxis_title='Total Units Sold',
        )
        st.plotly_chart(style_plotly_fig(fig_agg, height=360), width='stretch')

    # -----------------------------------------------------------------------
    # B. Demand Forecasting
    # -----------------------------------------------------------------------
    with tab_forecast:
        st.markdown(
            f'<div class="section-title">{selected_item} &nbsp;·&nbsp; Store {selected_store} ({series_state})</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="section-note">'
            f'Category: <strong>{series_cat}</strong> &nbsp;|&nbsp; Dept: <strong>{series_dept}</strong> &nbsp;|&nbsp; '
            f'Series ID: <code>{series_id}</code> &nbsp;|&nbsp; '
            f'<strong>Historical Validation Period d_1914–d_1941 (not a live Walmart forecast)</strong>'
            f'</div>',
            unsafe_allow_html=True,
        )

        fc_vals = series_df[forecast_col].to_numpy(dtype=np.float64)
        act_vals = series_df['actual'].to_numpy(dtype=np.float64)
        fc_total = float(np.sum(fc_vals))
        act_total = float(np.sum(act_vals))
        fc_avg = float(np.mean(fc_vals))
        series_wape = (float(np.sum(np.abs(act_vals - fc_vals))) / act_total * 100.0) if act_total > 0 else float('nan')

        fcols = st.columns(4)
        with fcols[0]:
            st.markdown(render_kpi_card('28-Day Forecast Total', f'{fc_total:,.1f}', f'Model: {MODEL_LABELS[forecast_col]}', 'teal'), unsafe_allow_html=True)
        with fcols[1]:
            st.markdown(render_kpi_card('28-Day Actual Total', f'{act_total:,.0f}', 'Observed validation demand', 'slate'), unsafe_allow_html=True)
        with fcols[2]:
            st.markdown(render_kpi_card('Avg Daily Forecast', f'{fc_avg:,.2f}', 'Units / day across 28 days', 'indigo'), unsafe_allow_html=True)
        with fcols[3]:
            wape_text = f'{series_wape:.1f}%' if np.isfinite(series_wape) else 'N/A (0 actual)'
            st.markdown(render_kpi_card('Series WAPE', wape_text, 'Absolute error / actual sum', 'amber'), unsafe_allow_html=True)

        # Forecast vs Actual chart
        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Bar(
                x=series_df['date'],
                y=act_vals,
                name='Actual Validation Demand',
                marker_color='#CBD5E1',
                opacity=0.85,
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=series_df['date'],
                y=fc_vals,
                name=f'{MODEL_LABELS[forecast_col]} Forecast',
                mode='lines+markers',
                line=dict(color=COLORS['teal'] if forecast_col == 'lightgbm' else COLORS['indigo'], width=2.8),
                marker=dict(size=6.5),
            )
        )
        fig_fc.update_layout(
            title=f'Daily 28-Day Forecast vs Actual — {selected_item} @ {selected_store} (Validation d_1914–d_1941)',
            xaxis_title='Validation Date',
            yaxis_title='Units Sold',
            barmode='overlay',
        )
        st.plotly_chart(style_plotly_fig(fig_fc, height=390), width='stretch')

        with st.expander('View Daily 28-Day Forecast Table', expanded=False):
            tbl = series_df[['horizon', 'd', 'date', 'actual', 'lightgbm', 'seasonal_naive']].copy()
            tbl['error_selected'] = tbl[forecast_col] - tbl['actual']
            tbl.columns = ['Horizon Day', 'M5 Day', 'Date', 'Actual', 'LightGBM Forecast', 'Seasonal Naive', 'Forecast − Actual']
            st.dataframe(
                tbl.style.format(
                    {
                        'Actual': '{:,.0f}',
                        'LightGBM Forecast': '{:,.2f}',
                        'Seasonal Naive': '{:,.1f}',
                        'Forecast − Actual': '{:+,.2f}',
                    }
                ),
                width='stretch',
                hide_index=True,
            )

    # -----------------------------------------------------------------------
    # C. Inventory Optimization
    # -----------------------------------------------------------------------
    with tab_inventory:
        sim_res = simulate_series_inventory(
            forecast_demand=series_df[forecast_col].to_numpy(dtype=np.float64),
            actual_demand=series_df['actual'].to_numpy(dtype=np.float64),
            config=active_config,
        )
        z_val = service_level_to_z(active_config.service_level)

        st.markdown(
            f'<div class="section-title">Replenishment Recommendation — {selected_item} @ {selected_store}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="section-note">Source: <strong>{policy_source_label}</strong> &nbsp;|&nbsp; '
            f'Policy: Periodic Review (R={review_period_days}d, L={lead_time_days}d, Target SL={service_level_pct}%, z={z_val:.3f})</div>',
            unsafe_allow_html=True,
        )

        # Plain-English Manager Guidance
        rec_qty = sim_res['recommended_order_qty']
        if sim_res['avg_daily_demand'] == 0:
            action_msg = (
                f'<strong>No order recommended.</strong> Projected demand is zero over the next 28 days, '
                f'so target stock and safety stock are set to 0 units.'
            )
        elif rec_qty > 0:
            action_msg = (
                f'<strong>Manager Action:</strong> Place a replenishment order of <strong>{rec_qty:,.0f} units</strong> '
                f'to bring inventory position from the simulated opening stock of '
                f'<strong>{sim_res["initial_inventory_simulated"]:,.0f} units</strong> up to the target level of '
                f'<strong>{sim_res["target_stock_level"]:,.0f} units</strong>. '
                f'This covers <strong>{sim_res["lead_time_demand"]:,.0f} units</strong> during the {lead_time_days}-day supplier lead time, '
                f'demand during the {review_period_days}-day review cycle, and '
                f'<strong>{sim_res["safety_stock"]:,.0f} units</strong> of safety stock.'
            )
        else:
            action_msg = (
                f'<strong>Manager Action: Hold ordering.</strong> Simulated opening stock '
                f'(<strong>{sim_res["initial_inventory_simulated"]:,.0f} units</strong>) already meets or exceeds '
                f'the target stock level (<strong>{sim_res["target_stock_level"]:,.0f} units</strong>).'
            )

        st.markdown(f'<div class="info-panel">{action_msg}</div>', unsafe_allow_html=True)

        # 7 Required Metric Cards (4 + 3 clean layout)
        r1 = st.columns(4)
        with r1[0]:
            st.markdown(render_kpi_card('Avg Daily Demand', f'{sim_res["avg_daily_demand"]:,.2f}', 'Forecast units / day', 'slate'), unsafe_allow_html=True)
        with r1[1]:
            st.markdown(render_kpi_card('Lead-Time Demand', f'{sim_res["lead_time_demand"]:,.1f}', f'Over {lead_time_days}-day lead time', 'slate'), unsafe_allow_html=True)
        with r1[2]:
            st.markdown(render_kpi_card('Safety Stock', f'{sim_res["safety_stock"]:,.1f}', f'z={z_val:.2f} × std × √(L+R)', 'indigo'), unsafe_allow_html=True)
        with r1[3]:
            st.markdown(render_kpi_card('Reorder Point (ROP)', f'{sim_res["reorder_point"]:,.1f}', 'Lead-time demand + safety stock', 'indigo'), unsafe_allow_html=True)

        st.write('')
        r2 = st.columns(3)
        with r2[0]:
            st.markdown(render_kpi_card('Target Stock Level', f'{sim_res["target_stock_level"]:,.1f}', f'Covers L+R ({lead_time_days + review_period_days}d) + SS', 'teal'), unsafe_allow_html=True)
        with r2[1]:
            st.markdown(render_kpi_card('Recommended Order Qty', f'{sim_res["recommended_order_qty"]:,.1f}', 'Day-1 order up to target', 'teal'), unsafe_allow_html=True)
        with r2[2]:
            st.markdown(
                render_kpi_card(
                    'Estimated Excess Inventory',
                    f'{sim_res["estimated_excess_inventory"]:,.1f}',
                    f'Ending on-hand ({sim_res["ending_inventory"]:,.1f}) above ROP',
                    'amber' if sim_res['estimated_excess_inventory'] > 0 else 'slate',
                ),
                unsafe_allow_html=True,
            )

        # Daily simulated inventory trajectory chart
        trace_df = build_daily_inventory_trace(
            forecast_demand=series_df[forecast_col].to_numpy(dtype=np.float64),
            actual_demand=series_df['actual'].to_numpy(dtype=np.float64),
            dates=series_df['date'],
            config=active_config,
        )
        fig_inv = go.Figure()
        fig_inv.add_trace(
            go.Bar(
                x=trace_df['date'],
                y=trace_df['actual_demand'],
                name='Actual Daily Demand',
                marker_color='#E2E8F0',
                opacity=0.9,
            )
        )
        fig_inv.add_trace(
            go.Scatter(
                x=trace_df['date'],
                y=trace_df['ending_on_hand'],
                name='Simulated Ending On-Hand',
                mode='lines+markers',
                line=dict(color=COLORS['teal'], width=2.8),
                marker=dict(size=6),
            )
        )
        fig_inv.add_hline(
            y=sim_res['reorder_point'],
            line_dash='dash',
            line_color=COLORS['amber'],
            annotation_text=f'ROP ({sim_res["reorder_point"]:.0f})',
            annotation_position='top left',
        )
        fig_inv.add_hline(
            y=sim_res['target_stock_level'],
            line_dash='dot',
            line_color=COLORS['indigo'],
            annotation_text=f'Target Stock ({sim_res["target_stock_level"]:.0f})',
            annotation_position='top right',
        )
        stockout_pts = trace_df[trace_df['unfulfilled'] > 1e-9]
        if not stockout_pts.empty:
            fig_inv.add_trace(
                go.Scatter(
                    x=stockout_pts['date'],
                    y=stockout_pts['ending_on_hand'],
                    name='Stockout Day',
                    mode='markers',
                    marker=dict(color=COLORS['red'], size=10, symbol='x'),
                )
            )
        fig_inv.update_layout(
            title=f'Simulated 28-Day Inventory Trajectory — {selected_item} @ {selected_store}',
            xaxis_title='Validation Date',
            yaxis_title='Units',
        )
        st.plotly_chart(style_plotly_fig(fig_inv, height=390), width='stretch')

        with st.expander('Portfolio Replenishment Table (All 300 Sampled Series)', expanded=False):
            disp_cols = [
                'id',
                'store_id',
                'cat_id',
                'avg_daily_demand',
                'lead_time_demand',
                'safety_stock',
                'reorder_point',
                'target_stock_level',
                'recommended_order_qty',
                'fill_rate_pct',
                'stockout_days',
                'estimated_excess_inventory',
            ]
            port_tbl = active_rec_df[disp_cols].sort_values('recommended_order_qty', ascending=False)
            st.dataframe(
                port_tbl.style.format(
                    {
                        'avg_daily_demand': '{:,.2f}',
                        'lead_time_demand': '{:,.1f}',
                        'safety_stock': '{:,.1f}',
                        'reorder_point': '{:,.1f}',
                        'target_stock_level': '{:,.1f}',
                        'recommended_order_qty': '{:,.1f}',
                        'fill_rate_pct': '{:.1f}%',
                        'estimated_excess_inventory': '{:,.1f}',
                    }
                ),
                width='stretch',
                hide_index=True,
            )

    # -----------------------------------------------------------------------
    # D. Store & Category Analysis
    # -----------------------------------------------------------------------
    with tab_store_cat:
        st.markdown('<div class="section-title">Store-Level Performance (Active Policy)</div>', unsafe_allow_html=True)

        store_agg = (
            active_rec_df.groupby(['store_id', 'state_id'], as_index=False)
            .agg(
                series_count=('id', 'count'),
                total_actual_demand=('total_actual_demand', 'sum'),
                total_forecast_demand=('total_forecast_demand', 'sum'),
                fulfilled_demand=('fulfilled_demand', 'sum'),
                unfulfilled_demand=('unfulfilled_demand', 'sum'),
                stockout_days=('stockout_days', 'sum'),
                ending_inventory=('ending_inventory', 'sum'),
                estimated_excess_inventory=('estimated_excess_inventory', 'sum'),
            )
            .sort_values('total_actual_demand', ascending=False)
        )
        store_agg['fill_rate_pct'] = np.where(
            store_agg['total_actual_demand'] > 0,
            store_agg['fulfilled_demand'] / store_agg['total_actual_demand'] * 100.0,
            100.0,
        )

        sc1, sc2 = st.columns(2)
        with sc1:
            fig_sd = go.Figure()
            fig_sd.add_trace(go.Bar(x=store_agg['store_id'], y=store_agg['total_actual_demand'], name='Actual Demand', marker_color=COLORS['navy']))
            fig_sd.add_trace(
                go.Bar(
                    x=store_agg['store_id'],
                    y=store_agg['total_forecast_demand'],
                    name=f'{MODEL_LABELS[forecast_col]} Forecast',
                    marker_color=COLORS['teal'],
                )
            )
            fig_sd.update_layout(title='Demand by Store (28-Day Validation)', xaxis_title='Store', yaxis_title='Units', barmode='group')
            st.plotly_chart(style_plotly_fig(fig_sd, height=340), width='stretch')

        with sc2:
            fig_sf = make_subplots(specs=[[{'secondary_y': True}]])
            fig_sf.add_trace(
                go.Bar(x=store_agg['store_id'], y=store_agg['stockout_days'], name='Stockout Days', marker_color=COLORS['red'], opacity=0.75),
                secondary_y=False,
            )
            fig_sf.add_trace(
                go.Scatter(
                    x=store_agg['store_id'],
                    y=store_agg['fill_rate_pct'],
                    name='Fill Rate (%)',
                    mode='lines+markers',
                    line=dict(color=COLORS['indigo'], width=2.5),
                    marker=dict(size=7),
                ),
                secondary_y=True,
            )
            fig_sf.update_layout(title='Fill Rate & Stockout Days by Store', xaxis_title='Store')
            fig_sf.update_yaxes(title_text='Total Stockout Days', secondary_y=False)
            fig_sf.update_yaxes(title_text='Fill Rate (%)', range=[80, 102], secondary_y=True)
            st.plotly_chart(style_plotly_fig(fig_sf, height=340), width='stretch')

        st.markdown('<div class="section-title">Category-Level Performance</div>', unsafe_allow_html=True)
        cat_agg = (
            active_rec_df.groupby('cat_id', as_index=False)
            .agg(
                series_count=('id', 'count'),
                total_actual_demand=('total_actual_demand', 'sum'),
                total_forecast_demand=('total_forecast_demand', 'sum'),
                fulfilled_demand=('fulfilled_demand', 'sum'),
                unfulfilled_demand=('unfulfilled_demand', 'sum'),
                stockout_days=('stockout_days', 'sum'),
                ending_inventory=('ending_inventory', 'sum'),
                estimated_excess_inventory=('estimated_excess_inventory', 'sum'),
            )
            .sort_values('total_actual_demand', ascending=False)
        )
        cat_agg['fill_rate_pct'] = np.where(
            cat_agg['total_actual_demand'] > 0,
            cat_agg['fulfilled_demand'] / cat_agg['total_actual_demand'] * 100.0,
            100.0,
        )

        cc1, cc2 = st.columns(2)
        with cc1:
            fig_ce = go.Figure()
            fig_ce.add_trace(
                go.Bar(
                    x=cat_agg['cat_id'],
                    y=cat_agg['estimated_excess_inventory'],
                    name='Excess Inventory (> ROP)',
                    marker_color=COLORS['amber'],
                )
            )
            fig_ce.add_trace(
                go.Bar(
                    x=cat_agg['cat_id'],
                    y=cat_agg['unfulfilled_demand'],
                    name='Unfulfilled Demand',
                    marker_color=COLORS['red'],
                )
            )
            fig_ce.update_layout(title='Excess Inventory vs Unfulfilled Demand by Category', xaxis_title='Category', yaxis_title='Units', barmode='group')
            st.plotly_chart(style_plotly_fig(fig_ce, height=320), width='stretch')

        with cc2:
            fig_cf = go.Figure()
            fig_cf.add_trace(
                go.Bar(
                    x=cat_agg['cat_id'],
                    y=cat_agg['fill_rate_pct'],
                    text=[f'{v:.2f}%' for v in cat_agg['fill_rate_pct']],
                    textposition='outside',
                    marker_color=[COLORS['teal'], COLORS['indigo'], '#0EA5E9'][: len(cat_agg)],
                )
            )
            fig_cf.update_layout(
                title='Portfolio Fill Rate by Category',
                xaxis_title='Category',
                yaxis_title='Fill Rate (%)',
                yaxis_range=[80, 108],
                showlegend=False,
            )
            st.plotly_chart(style_plotly_fig(fig_cf, height=320), width='stretch')

        st.dataframe(
            cat_agg[
                [
                    'cat_id',
                    'series_count',
                    'total_actual_demand',
                    'total_forecast_demand',
                    'unfulfilled_demand',
                    'fill_rate_pct',
                    'stockout_days',
                    'ending_inventory',
                    'estimated_excess_inventory',
                ]
            ].rename(
                columns={
                    'cat_id': 'Category',
                    'series_count': 'Series',
                    'total_actual_demand': 'Actual Demand',
                    'total_forecast_demand': 'Forecast Demand',
                    'unfulfilled_demand': 'Unfulfilled Units',
                    'fill_rate_pct': 'Fill Rate (%)',
                    'stockout_days': 'Stockout Days',
                    'ending_inventory': 'Ending Inventory',
                    'estimated_excess_inventory': 'Excess (> ROP)',
                }
            ).style.format(
                {
                    'Actual Demand': '{:,.0f}',
                    'Forecast Demand': '{:,.1f}',
                    'Unfulfilled Units': '{:,.1f}',
                    'Fill Rate (%)': '{:.2f}%',
                    'Ending Inventory': '{:,.1f}',
                    'Excess (> ROP)': '{:,.1f}',
                }
            ),
            width='stretch',
            hide_index=True,
        )

    # -----------------------------------------------------------------------
    # E. Model Comparison
    # -----------------------------------------------------------------------
    with tab_models:
        st.markdown('<div class="section-title">Stage B Forecast Model Comparison (d_1914–d_1941)</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">'
            'Loaded directly from <code>reports/metrics/baseline_comparison.csv</code>. '
            '<strong>Mean Series RMSSE</strong> is the unweighted average across 300 sampled series using full '
            '<code>d_1</code>–<code>d_1913</code> history (including leading zeros) — it is <strong>not</strong> official M5 WRMSSE.'
            '</div>',
            unsafe_allow_html=True,
        )

        # Build 4-panel Plotly comparison chart
        metric_specs = [
            ('MAE', 'MAE (Units)', '{:.3f}'),
            ('RMSE', 'RMSE (Units)', '{:.3f}'),
            ('WAPE', 'WAPE (%)', '{:.2f}%'),
            ('Mean_Series_RMSSE', 'Mean Series RMSSE', '{:.6f}'),
        ]
        fig_mc = make_subplots(rows=1, cols=4, subplot_titles=[s[1] for s in metric_specs], horizontal_spacing=0.07)
        bar_colors = [COLORS['indigo'], COLORS['teal']]
        models = comp_df['Model'].tolist()

        for col_idx, (col_name, _, fmt) in enumerate(metric_specs, start=1):
            vals = comp_df[col_name].tolist()
            fig_mc.add_trace(
                go.Bar(
                    x=models,
                    y=vals,
                    marker_color=bar_colors[: len(models)],
                    text=[fmt.format(v) for v in vals],
                    textposition='outside',
                    showlegend=False,
                ),
                row=1,
                col=col_idx,
            )
            ymax = max(vals) if max(vals) > 0 else 1.0
            fig_mc.update_yaxes(range=[0, ymax * 1.25], row=1, col=col_idx)

        fig_mc.update_layout(title='Baseline Forecast Error Metrics (Lower is Better)')
        st.plotly_chart(style_plotly_fig(fig_mc, height=360), width='stretch')

        # Formatted metrics table with improvement %
        sn_row = comp_df.loc[comp_df['Model'] == 'Seasonal Naive'].iloc[0]
        lgbm_row = comp_df.loc[comp_df['Model'] == 'LightGBM'].iloc[0]
        imp_row = {
            'Model': 'LightGBM Improvement (%)',
            'MAE': (sn_row['MAE'] - lgbm_row['MAE']) / sn_row['MAE'] * 100.0,
            'RMSE': (sn_row['RMSE'] - lgbm_row['RMSE']) / sn_row['RMSE'] * 100.0,
            'WAPE': (sn_row['WAPE'] - lgbm_row['WAPE']) / sn_row['WAPE'] * 100.0,
            'Mean_Series_RMSSE': (sn_row['Mean_Series_RMSSE'] - lgbm_row['Mean_Series_RMSSE']) / sn_row['Mean_Series_RMSSE'] * 100.0,
        }
        st.dataframe(
            comp_df.style.format(
                {
                    'MAE': '{:.6f}',
                    'RMSE': '{:.6f}',
                    'WAPE': '{:.4f}%',
                    'Mean_Series_RMSSE': '{:.6f}',
                }
            ),
            width='stretch',
            hide_index=True,
        )
        st.caption(
            f'LightGBM relative error reduction vs Seasonal Naive: '
            f'MAE **−{imp_row["MAE"]:.2f}%**, RMSE **−{imp_row["RMSE"]:.2f}%**, '
            f'WAPE **−{imp_row["WAPE"]:.2f}%**, Mean Series RMSSE **−{imp_row["Mean_Series_RMSSE"]:.2f}%**.'
        )

        # Side-by-side Stage C default policy impact
        if default_inv_summary.get('reference_seasonal_naive_policy_results'):
            st.markdown('<div class="section-title">Downstream Inventory Impact (Default Policy: L=7d, R=7d, SL=95%)</div>', unsafe_allow_html=True)
            lg_inv = default_inv_summary['primary_policy_results']
            sn_inv = default_inv_summary['reference_seasonal_naive_policy_results']
            impact_df = pd.DataFrame(
                [
                    {
                        'Forecast Source': 'Seasonal Naive',
                        'Portfolio Fill Rate (%)': sn_inv['portfolio_fill_rate_pct'],
                        'Unfulfilled Units': sn_inv['total_unfulfilled_demand'],
                        'Stockout Days': sn_inv['total_stockout_days'],
                        'Safety Stock Units': sn_inv['total_safety_stock'],
                        'Avg Inventory Units': sn_inv['total_average_inventory'],
                        'Excess (> ROP) Units': sn_inv['total_estimated_excess_inventory'],
                    },
                    {
                        'Forecast Source': 'LightGBM',
                        'Portfolio Fill Rate (%)': lg_inv['portfolio_fill_rate_pct'],
                        'Unfulfilled Units': lg_inv['total_unfulfilled_demand'],
                        'Stockout Days': lg_inv['total_stockout_days'],
                        'Safety Stock Units': lg_inv['total_safety_stock'],
                        'Avg Inventory Units': lg_inv['total_average_inventory'],
                        'Excess (> ROP) Units': lg_inv['total_estimated_excess_inventory'],
                    },
                ]
            )
            st.dataframe(
                impact_df.style.format(
                    {
                        'Portfolio Fill Rate (%)': '{:.2f}%',
                        'Unfulfilled Units': '{:,.1f}',
                        'Safety Stock Units': '{:,.1f}',
                        'Avg Inventory Units': '{:,.1f}',
                        'Excess (> ROP) Units': '{:,.1f}',
                    }
                ),
                width='stretch',
                hide_index=True,
            )

    # -----------------------------------------------------------------------
    # Visible Methodology & Limitations Disclosure
    # -----------------------------------------------------------------------
    st.markdown(
        """
        <div class="warning-panel">
            <strong>Methodology &amp; Limitations Disclosure</strong>
            <ul style="margin: 0.45rem 0 0 1.2rem; padding: 0;">
                <li>This analysis covers <strong>300 selected top-volume product-store series</strong>, not all 30,490 M5 series.</li>
                <li>Inventory-on-hand positions, supplier lead times, and review periods are <strong>simulated assumptions</strong>.</li>
                <li>The inventory simulation uses <strong>historical validation demand (d_1914–d_1941)</strong> rather than live demand streams.</li>
                <li>The safety-stock calculation uses <strong>forecast-profile variability as a proxy</strong>, not calibrated forecast-error uncertainty.</li>
                <li>The <strong>95% service-level setting is a policy target</strong>, not a guaranteed achieved service level.</li>
                <li>These results <strong>do not represent Walmart's actual inventory operations</strong>.</li>
                <li><strong>Mean Series RMSSE</strong> is the unweighted average across sampled series (full <code>d_1</code>–<code>d_1913</code> denominator) and is not official M5 WRMSSE.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == '__main__':
    main()
