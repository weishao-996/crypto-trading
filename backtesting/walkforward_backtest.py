"""
Rolling Walk-Forward Backtest Engine

Trains a fresh model on each in-sample window and evaluates on the
following out-of-sample window. This avoids the in-sample bias of
using one pre-trained model over the entire history.

Usage:
    python walkforward_backtest.py --model-type linear --base-timeframe 1h
    python walkforward_backtest.py --model-type xgb --base-timeframe h4 --train-bars 3000 --test-bars 500
"""
import os
import json
import pickle
import argparse
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb

from core.features import FeatureEngineer
from core.indicators import (
    get_trend_alignment,
    calculate_adx,
    compute_atr_stop_pct,
    evaluate_trend_structure,
    check_ema_pullback,
    add_trend_structure_column,
)
from core.trailing_stop import TrailingStopEngine
from config import STRATEGY_PARAMS, RISK_CONFIG, DATA_PREFIX, ASSET
from core.paths import MODEL_DIR, REPORT_DIR


# ========== Config ==========
INITIAL_CAPITAL = RISK_CONFIG['initial_capital']
FEE_RATE = RISK_CONFIG['fee_rate']
SLIPPAGE = RISK_CONFIG['slippage']
CONTRACT_SIZE = RISK_CONFIG['contract_size']
USE_TREND_FILTER = True

# Label parameters per timeframe (must match training scripts)
LABEL_CONFIG = {
    '1h':    {'forward_bars': 24, 'take_profit_pct': 0.015, 'max_drawdown_pct': 0.04},
    'h4':    {'forward_bars': 8,  'take_profit_pct': 0.04,  'max_drawdown_pct': 0.06},
    'daily': {'forward_bars': 4,  'take_profit_pct': 0.04,  'max_drawdown_pct': 0.06},
}

RANDOM_STATE = 42


# ========== Data structures ==========
@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: Optional[pd.Timestamp] = None
    side: str = ''
    entry_price: float = 0.0
    exit_price: float = 0.0
    size: float = 0.0
    pnl: float = 0.0
    pnl_pct: float = 0.0
    exit_reason: str = ''
    max_profit_pct: float = 0.0
    fold: int = 0


@dataclass
class BacktestState:
    capital: float = INITIAL_CAPITAL
    position: Optional[Dict] = None
    trades: List[Trade] = field(default_factory=list)
    equity_curve: List[Dict] = field(default_factory=list)


# ========== Data loading & feature building ==========
def load_data(base_timeframe: str = '1h') -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load weekly, daily and base-timeframe data."""
    w = pd.read_csv(f'{DATA_PREFIX}_weekly.csv', parse_dates=['timestamp'])
    d = pd.read_csv(f'{DATA_PREFIX}_daily.csv', parse_dates=['timestamp'])
    if base_timeframe == '1h':
        h = pd.read_csv(f'{DATA_PREFIX}_1h.csv', parse_dates=['timestamp'])
    else:
        h = pd.read_csv(f'{DATA_PREFIX}_4h.csv', parse_dates=['timestamp'])
    return w, d, h


def build_dataset(w: pd.DataFrame, d: pd.DataFrame, h: pd.DataFrame,
                  base_timeframe: str = '1h') -> pd.DataFrame:
    """Build features + labels aligned to base timeframe."""
    cfg = LABEL_CONFIG[base_timeframe]
    engineer = FeatureEngineer(
        ema_period=STRATEGY_PARAMS['ema_fast_period'],
        ma_period=STRATEGY_PARAMS['ma_slow_period']
    )

    features = engineer.build_features(w, d, h, base_timeframe=base_timeframe)

    # Generate labels on the base timeframe price data
    labeled = FeatureEngineer.generate_labels(
        h,
        forward_bars=cfg['forward_bars'],
        take_profit_pct=cfg['take_profit_pct'],
        max_drawdown_pct=cfg['max_drawdown_pct'],
        base_timeframe=base_timeframe
    )

    features = features.merge(
        labeled[['timestamp', 'label_long', 'label_short']],
        on='timestamp',
        how='inner'
    )

    # Merge high/low/open for backtest stop-loss checks
    base_prices = h[['timestamp', 'high', 'low', 'open']].copy()
    features = features.merge(base_prices, on='timestamp', how='left')

    features = features.sort_values('timestamp').reset_index(drop=True)
    return features


def select_feature_columns(df: pd.DataFrame) -> List[str]:
    """Exclude non-feature columns."""
    exclude = ['timestamp', 'label_long', 'label_short', 'open', 'high', 'low', 'close', 'volume']
    cols = [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.float32, np.int64, np.int32]]
    return cols


# ========== Model training ==========
def train_linear_model(train_df: pd.DataFrame, feature_cols: List[str],
                       label_col: str) -> Dict:
    """Train a strongly-regularized logistic regression with standardization."""
    X_train = train_df[feature_cols].fillna(0).values
    y_train = train_df[label_col].values

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    pos_rate = y_train.mean()
    class_weight = 'balanced' if pos_rate > 0 and pos_rate < 1 else None

    model = LogisticRegression(
        C=0.05,
        class_weight=class_weight,
        max_iter=1000,
        solver='lbfgs',
        random_state=RANDOM_STATE,
    )
    model.fit(X_train_scaled, y_train)
    return {'model': model, 'scaler': scaler}


def train_xgb_model(train_df: pd.DataFrame, feature_cols: List[str],
                    label_col: str) -> xgb.XGBClassifier:
    """Train a small XGBoost classifier."""
    X_train = train_df[feature_cols].fillna(0).values
    y_train = train_df[label_col].values

    pos_rate = y_train.mean()
    scale_pos_weight = (1 - pos_rate) / pos_rate if pos_rate > 0 else 1.0

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.7,
        colsample_bytree=0.7,
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        reg_alpha=0.5,
        reg_lambda=2.0,
        min_child_weight=10,
        gamma=0.2,
    )
    model.fit(X_train, y_train, verbose=False)
    return model


def train_models(train_df: pd.DataFrame, feature_cols: List[str],
                 model_type: str = 'linear') -> Tuple[object, object]:
    """Train long and short models for one fold."""
    print(f"  Training {model_type.upper()} models on {len(train_df)} samples...")
    if model_type == 'linear':
        long_model = train_linear_model(train_df, feature_cols, 'label_long')
        short_model = train_linear_model(train_df, feature_cols, 'label_short')
    elif model_type == 'xgb':
        long_model = train_xgb_model(train_df, feature_cols, 'label_long')
        short_model = train_xgb_model(train_df, feature_cols, 'label_short')
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    return long_model, short_model


def predict_proba(model, X: np.ndarray) -> float:
    """Predict probability of positive class."""
    if isinstance(model, dict):
        X_scaled = model['scaler'].transform(X)
        return float(model['model'].predict_proba(X_scaled)[0, 1])
    return float(model.predict_proba(X)[0, 1])


# ========== Window splitting ==========
def generate_windows(n: int, train_bars: int, test_bars: int,
                     step_bars: Optional[int] = None,
                     expanding: bool = False) -> List[Tuple[int, int, int, int]]:
    """
    Generate (train_start, train_end, test_start, test_end) windows.
    If expanding=True, train window grows from train_bars to full history.
    """
    if step_bars is None:
        step_bars = test_bars

    windows = []
    first_train_end = train_bars
    # Need at least test_bars samples after train_end
    max_test_start = n - test_bars

    test_start = first_train_end
    while test_start <= max_test_start:
        train_start = 0 if expanding else max(0, test_start - train_bars)
        train_end = test_start
        test_end = min(test_start + test_bars, n)
        windows.append((train_start, train_end, test_start, test_end))
        test_start += step_bars

    return windows


# ========== Backtest engine (per fold) ==========
def get_model_input(row: pd.Series, feature_names: List[str]) -> np.ndarray:
    values = []
    for col in feature_names:
        values.append(float(row[col]) if col in row.index else 0.0)
    return np.array(values).reshape(1, -1)


def check_exit(state: BacktestState, row: pd.Series, params: dict,
               trailing_engine: Optional[TrailingStopEngine] = None,
               bar_index: int = 0) -> Tuple[Optional[str], float]:
    if state.position is None:
        return None, 0.0

    pos = state.position
    current_price = float(row['close'])
    high = float(row['high'])
    low = float(row['low'])
    side = pos['side']
    entry = pos['entry_price']

    if side == 'long':
        floating_profit_pct = (high - entry) / entry
    else:
        floating_profit_pct = (entry - low) / entry

    if floating_profit_pct > pos.get('max_profit_pct', 0):
        pos['max_profit_pct'] = floating_profit_pct

    # Fixed stop loss, prefer position's stored stop_loss_pct
    stop_loss_pct = pos.get('stop_loss_pct', params['stop_loss_pct'])
    if side == 'long':
        if (entry - low) / entry >= stop_loss_pct:
            return 'stop_loss', 1.0
    else:
        if (high - entry) / entry >= stop_loss_pct:
            return 'stop_loss', 1.0

    # Fixed take profit, prefer position's stored take_profit_pct
    take_profit_pct = pos.get('take_profit_pct', RISK_CONFIG['take_profit_pct'])
    if side == 'long':
        if (high - entry) / entry >= take_profit_pct:
            return 'take_profit', 1.0
    else:
        if (entry - low) / entry >= take_profit_pct:
            return 'take_profit', 1.0

    # Trailing stop engine
    if trailing_engine is not None:
        atr = row.get('h4_atr', row.get('d_atr', row.get('w_atr', row.get('atr', 0))))
        candle = {'atr': atr}
        triggered, effective_sl, reason, reduce_ratio = trailing_engine.check(
            pos, current_price, high, low, candle=candle, bar_index=bar_index
        )
        if triggered:
            return reason, reduce_ratio
        return None, 0.0

    # Basic trailing stop
    max_profit = pos.get('max_profit_pct', 0)
    if max_profit >= params['trailing_activation']:
        if side == 'long':
            current_profit = (current_price - entry) / entry
            if max_profit - current_profit >= params['trailing_stop_pct']:
                return 'trailing_stop', 1.0
        else:
            current_profit = (entry - current_price) / entry
            if max_profit - current_profit >= params['trailing_stop_pct']:
                return 'trailing_stop', 1.0

    return None, 0.0


def execute_trade(state: BacktestState, row: pd.Series, side: str,
                  reason: str = 'signal', fold: int = 0):
    price = float(row['close'])
    time = row['timestamp']

    if side in ('long', 'short'):
        position_value = state.capital * RISK_CONFIG['max_position_pct'] * RISK_CONFIG['leverage']
        raw_btc = position_value / price
        lots = max(1, int(raw_btc / CONTRACT_SIZE))
        size = lots * CONTRACT_SIZE

        # 动态 ATR 初始止损
        if RISK_CONFIG.get('atr_sl_enabled', False):
            atr = row.get('atr', row.get('h4_atr', row.get('d_atr', row.get('w_atr', 0))))
            stop_pct = compute_atr_stop_pct(
                float(atr), price,
                multiplier=RISK_CONFIG.get('atr_sl_multiplier', 1.5),
                min_pct=RISK_CONFIG.get('atr_sl_min_pct', 0.01),
                max_pct=RISK_CONFIG.get('atr_sl_max_pct', 0.06),
            )
        else:
            stop_pct = RISK_CONFIG['stop_loss_pct']

        # 动态 ATR 止盈
        if RISK_CONFIG.get('atr_tp_enabled', False):
            atr = row.get('atr', row.get('h4_atr', row.get('d_atr', row.get('w_atr', 0))))
            take_profit_pct = compute_atr_stop_pct(
                float(atr), price,
                multiplier=RISK_CONFIG.get('atr_tp_multiplier', 2.5),
                min_pct=RISK_CONFIG.get('atr_tp_min_pct', 0.02),
                max_pct=RISK_CONFIG.get('atr_tp_max_pct', 0.10),
            )
        else:
            take_profit_pct = RISK_CONFIG['take_profit_pct']

        state.position = {
            'side': side,
            'size': size,
            'lots': lots,
            'entry_price': price,
            'entry_time': time,
            'max_profit_pct': 0.0,
            'stop_loss_pct': stop_pct,
            'take_profit_pct': take_profit_pct,
        }

        trade = Trade(
            entry_time=time,
            side=side,
            entry_price=price,
            size=size,
            fold=fold,
        )
        state.trades.append(trade)

    elif side == 'close':
        pos = state.position
        if pos is None:
            return

        entry_price = pos['entry_price']
        size = pos['size']

        if pos['side'] == 'long':
            pnl = (price - entry_price) * size
            pnl_pct = (price - entry_price) / entry_price
        else:
            pnl = (entry_price - price) * size
            pnl_pct = (entry_price - price) / entry_price

        position_value = size * price
        entry_value = size * entry_price
        total_cost = (entry_value + position_value) * FEE_RATE
        total_slippage = (entry_value + position_value) * SLIPPAGE
        net_pnl = pnl - total_cost - total_slippage
        state.capital += net_pnl

        trade = state.trades[-1]
        trade.exit_time = time
        trade.exit_price = price
        trade.pnl = net_pnl
        trade.pnl_pct = pnl_pct
        trade.exit_reason = reason
        trade.max_profit_pct = pos.get('max_profit_pct', 0)

        state.position = None


def run_fold_backtest(features_df: pd.DataFrame, long_model, short_model,
                      feature_names: List[str], threshold: float,
                      trailing_engine: TrailingStopEngine,
                      initial_capital: float, fold: int = 0) -> BacktestState:
    """Run backtest on a single out-of-sample fold."""
    state = BacktestState(capital=initial_capital)
    params = {
        'stop_loss_pct': RISK_CONFIG['stop_loss_pct'],
        'trailing_stop_pct': RISK_CONFIG['trailing_stop_pct'],
        'trailing_activation': RISK_CONFIG['trailing_activation'],
    }

    # 预计算趋势结构与 ADX 列（如启用）
    if RISK_CONFIG.get('trend_structure_enabled', False):
        if 'adx' not in features_df.columns:
            features_df['adx'] = calculate_adx(features_df, period=14)
        features_df['trend_structure'] = add_trend_structure_column(
            features_df,
            lookback=RISK_CONFIG.get('trend_structure_lookback', 10),
            min_bars=RISK_CONFIG.get('trend_structure_min_bars', 3),
        )

    for bar_idx, (_, row) in enumerate(features_df.iterrows()):
        mark_price = float(row['close'])
        unrealized = 0.0
        if state.position:
            pos = state.position
            if pos['side'] == 'long':
                unrealized = (mark_price - pos['entry_price']) * pos['size']
            else:
                unrealized = (pos['entry_price'] - mark_price) * pos['size']

        state.equity_curve.append({
            'timestamp': row['timestamp'],
            'equity': state.capital + unrealized,
            'price': mark_price,
            'fold': fold,
        })

        exit_reason, reduce_ratio = check_exit(state, row, params, trailing_engine, bar_index=bar_idx)
        if exit_reason:
            if 0 < reduce_ratio < 1.0:
                # Partial reduce not fully implemented in this simple engine; treat as close
                execute_trade(state, row, 'close', reason=exit_reason, fold=fold)
            else:
                execute_trade(state, row, 'close', reason=exit_reason, fold=fold)
                continue

        if state.position is None:
            long_prob = 0.0
            short_prob = 0.0
            try:
                X_long = get_model_input(row, feature_names)
                long_prob = predict_proba(long_model, X_long)
            except Exception:
                pass
            try:
                X_short = get_model_input(row, feature_names)
                short_prob = predict_proba(short_model, X_short)
            except Exception:
                pass

            trend_ok = True
            if USE_TREND_FILTER:
                h4_trend = int(row.get('trend_direction', 0))
                d_trend = int(row.get('d_trend_direction', 0))
                w_trend = int(row.get('w_trend_direction', 0))
                if long_prob > threshold:
                    trend_ok = (h4_trend == 1) and (d_trend == 1 or w_trend == 1)
                elif short_prob > threshold:
                    trend_ok = (h4_trend == -1) and (d_trend == -1 or w_trend == -1)

            # 趋势结构确认过滤
            structure_ok = True
            if RISK_CONFIG.get('trend_structure_enabled', False):
                signal_side = 'long' if long_prob > threshold else 'short'
                current_adx = float(row.get('adx', 0.0))
                window = features_df.iloc[max(0, bar_idx - RISK_CONFIG.get('trend_structure_lookback', 10) + 1):bar_idx + 1]
                allowed, structure_reason, _ = evaluate_trend_structure(
                    window, signal_side,
                    current_adx=current_adx,
                    adx_threshold=RISK_CONFIG.get('trend_structure_adx_threshold', 25.0),
                    method=RISK_CONFIG.get('trend_structure_method', 'hh_ll'),
                    lookback=RISK_CONFIG.get('trend_structure_lookback', 10),
                    min_bars=RISK_CONFIG.get('trend_structure_min_bars', 3),
                )
                if not allowed:
                    structure_ok = False
                    print(f'[回测] 趋势结构过滤阻止 {signal_side}: {structure_reason} @ {row["timestamp"]}')

            # EMA 回踩过滤
            pullback_ok = True
            if RISK_CONFIG.get('ema_pullback_enabled', False):
                signal_side = 'long' if long_prob > threshold else 'short'
                window = features_df.iloc[max(0, bar_idx - RISK_CONFIG.get('ema_pullback_lookback', 5) + 1):bar_idx + 1]
                pullback_ok, pullback_reason = check_ema_pullback(
                    window, side=signal_side,
                    threshold=RISK_CONFIG.get('ema_pullback_threshold', 0.005),
                    lookback=RISK_CONFIG.get('ema_pullback_lookback', 5),
                    max_distance_pct=RISK_CONFIG.get('ema_pullback_max_distance_pct', 0.03),
                )
                if not pullback_ok:
                    print(f'[回测] EMA回踩过滤阻止 {signal_side}: {pullback_reason} @ {row["timestamp"]}')

            if long_prob > threshold and long_prob > short_prob and trend_ok and structure_ok and pullback_ok:
                execute_trade(state, row, 'long', fold=fold)
            elif short_prob > threshold and short_prob > long_prob and trend_ok and structure_ok and pullback_ok:
                execute_trade(state, row, 'short', fold=fold)

    if state.position:
        last_row = features_df.iloc[-1]
        execute_trade(state, last_row, 'close', reason='end_of_data', fold=fold)

    return state


# ========== Aggregation & reporting ==========
def calculate_metrics(equity_df: pd.DataFrame, trades: List[Trade],
                      base_timeframe: str = '1h') -> Dict:
    closed_trades = [t for t in trades if t.exit_time is not None]
    if len(closed_trades) == 0:
        return {'error': 'No trades executed'}

    initial = equity_df['equity'].iloc[0]
    final = equity_df['equity'].iloc[-1]
    total_return = (final - initial) / initial

    win_trades = [t for t in closed_trades if t.pnl > 0]
    loss_trades = [t for t in closed_trades if t.pnl <= 0]
    win_rate = len(win_trades) / len(closed_trades)

    avg_win = np.mean([t.pnl for t in win_trades]) if win_trades else 0
    avg_loss = np.mean([t.pnl for t in loss_trades]) if loss_trades else 0
    profit_factor = abs(sum(t.pnl for t in win_trades) / sum(t.pnl for t in loss_trades)) if loss_trades and sum(t.pnl for t in loss_trades) != 0 else float('inf')

    equity = equity_df['equity'].values
    returns = np.diff(equity) / equity[:-1]
    cummax = np.maximum.accumulate(equity)
    drawdown = (equity - cummax) / cummax
    max_drawdown = drawdown.min()

    # Annualization factor based on base timeframe bars per year
    bars_per_year = {'1h': 24 * 365, 'h4': 6 * 365, 'daily': 365}.get(base_timeframe, 365)
    if len(returns) > 1 and returns.std() > 0:
        sharpe = (returns.mean() * bars_per_year) / (returns.std() * np.sqrt(bars_per_year))
    else:
        sharpe = 0.0

    avg_win_pct = np.mean([t.pnl_pct for t in win_trades]) if win_trades else 0
    avg_loss_pct = np.mean([abs(t.pnl_pct) for t in loss_trades]) if loss_trades else 0
    win_loss_ratio = avg_win_pct / avg_loss_pct if avg_loss_pct > 0 else float('inf')

    return {
        'initial_capital': initial,
        'final_capital': final,
        'total_return_pct': total_return * 100,
        'total_trades': len(closed_trades),
        'win_rate': win_rate * 100,
        'profit_factor': profit_factor,
        'max_drawdown_pct': max_drawdown * 100,
        'sharpe_ratio': sharpe,
        'avg_win_pct': avg_win_pct * 100,
        'avg_loss_pct': avg_loss_pct * 100,
        'win_loss_ratio': win_loss_ratio,
        'long_trades': len([t for t in closed_trades if t.side == 'long']),
        'short_trades': len([t for t in closed_trades if t.side == 'short']),
    }


def plot_results(equity_df: pd.DataFrame, metrics: Dict, trades: List[Trade],
                 output_path: str = None):
    if output_path is None:
        output_path = os.path.join(REPORT_DIR, 'walkforward_result.png')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1, 1]})

    # Equity curve
    ax1 = axes[0]
    ax1_twin = ax1.twinx()
    ax1.plot(equity_df['timestamp'], equity_df['equity'], label='Walk-Forward Equity', color='blue')
    ax1_twin.plot(equity_df['timestamp'], equity_df['price'], label=f'{ASSET} Price', color='gray', alpha=0.5)
    ax1.set_ylabel('Equity (USDT)', color='blue')
    ax1_twin.set_ylabel(f'{ASSET} Price', color='gray')
    ax1.set_title(f"Walk-Forward Backtest | Return: {metrics['total_return_pct']:.1f}% | MaxDD: {metrics['max_drawdown_pct']:.1f}%")
    ax1.legend(loc='upper left')
    ax1_twin.legend(loc='upper right')

    # Drawdown
    ax2 = axes[1]
    equity = equity_df['equity'].values
    cummax = np.maximum.accumulate(equity)
    drawdown = (equity - cummax) / cummax * 100
    ax2.fill_between(equity_df['timestamp'], drawdown, 0, color='red', alpha=0.3)
    ax2.set_ylabel('Drawdown (%)')
    ax2.set_title('Drawdown Curve')

    # Fold returns
    ax3 = axes[2]
    fold_returns = []
    fold_labels = []
    for fold_id in sorted(equity_df['fold'].unique()):
        fold_eq = equity_df[equity_df['fold'] == fold_id]
        if len(fold_eq) > 1:
            ret = (fold_eq['equity'].iloc[-1] - fold_eq['equity'].iloc[0]) / fold_eq['equity'].iloc[0] * 100
            fold_returns.append(ret)
            fold_labels.append(str(fold_id + 1))
    colors = ['green' if r > 0 else 'red' for r in fold_returns]
    ax3.bar(fold_labels, fold_returns, color=colors, alpha=0.7)
    ax3.axhline(y=0, color='black', linestyle='--')
    ax3.set_xlabel('Fold')
    ax3.set_ylabel('Return (%)')
    ax3.set_title('Per-Fold Return')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Plot saved: {output_path}")


def print_report(metrics: Dict, trades: List[Trade], fold_reports: List[Dict]):
    print("\n" + "=" * 60)
    print("WALK-FORWARD BACKTEST REPORT")
    print("=" * 60)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<25}: {v:>12.2f}")
        else:
            print(f"  {k:<25}: {v:>12}")
    print(f"  {'folds':<25}: {len(fold_reports):>12}")
    print("=" * 60)

    print("\nPer-Fold Summary:")
    print(f"  {'Fold':>5} | {'Start':>12} | {'End':>12} | {'Trades':>7} | {'Return%':>9} | {'FinalCap':>10}")
    print("-" * 80)
    for r in fold_reports:
        print(f"  {r['fold']:>5} | {r['start_date']:<12} | {r['end_date']:<12} | {r['trades']:>7} | {r['return_pct']:>9.2f} | {r['final_capital']:>10.2f}")

    closed = [t for t in trades if t.exit_time is not None]
    print("\nLast 5 Trades:")
    for t in closed[-5:]:
        print(f"  Fold {t.fold} | {t.side:>5} | {t.entry_time} | PnL: {t.pnl:>10.2f} | {t.exit_reason}")


def save_report(metrics: Dict, fold_reports: List[Dict], output_path: str = None):
    if output_path is None:
        output_path = os.path.join(REPORT_DIR, 'walkforward_report.json')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    report = {
        'metrics': metrics,
        'folds': fold_reports,
        'generated_at': datetime.now().isoformat(),
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Report saved: {output_path}")


# ========== Main ==========
def main():
    parser = argparse.ArgumentParser(description='Rolling Walk-Forward Backtest')
    parser.add_argument('--model-type', type=str, default='linear', choices=['linear', 'xgb'],
                        help='Model type: linear or xgb')
    parser.add_argument('--base-timeframe', type=str, default='1h', choices=['1h', 'h4', 'daily'],
                        help='Base timeframe')
    parser.add_argument('--train-bars', type=int, default=4320,
                        help='Training window size in bars (default 4320 ~ 6 months of 1h)')
    parser.add_argument('--test-bars', type=int, default=720,
                        help='Test window size in bars (default 720 ~ 1 month of 1h)')
    parser.add_argument('--step-bars', type=int, default=None,
                        help='Step size between folds (default = test-bars)')
    parser.add_argument('--expanding', action='store_true',
                        help='Use expanding training window instead of rolling')
    parser.add_argument('--threshold', type=float, default=0.6,
                        help='Signal probability threshold')
    parser.add_argument('--trailing-mode', type=str, default='basic',
                        help='Trailing stop mode')
    parser.add_argument('--no-trend-filter', action='store_true',
                        help='Disable trend filter')
    parser.add_argument('--plot', action='store_true', help='Generate plot')
    args = parser.parse_args()

    global USE_TREND_FILTER
    if args.no_trend_filter:
        USE_TREND_FILTER = False

    step_bars = args.step_bars or args.test_bars

    print("=" * 60)
    print("Rolling Walk-Forward Backtest")
    print("=" * 60)
    print(f"Model: {args.model_type.upper()} | Base TF: {args.base_timeframe}")
    print(f"Train bars: {args.train_bars} | Test bars: {args.test_bars} | Step: {step_bars}")
    print(f"Window: {'expanding' if args.expanding else 'rolling'} | Threshold: {args.threshold}")
    print("=" * 60)

    print("\n[1/5] Loading data...")
    w, d, h = load_data(args.base_timeframe)

    print("[2/5] Building features and labels...")
    dataset = build_dataset(w, d, h, base_timeframe=args.base_timeframe)
    feature_cols = select_feature_columns(dataset)
    print(f"  Dataset: {len(dataset)} rows x {len(feature_cols)} features")

    print("[3/5] Generating walk-forward windows...")
    windows = generate_windows(
        len(dataset),
        args.train_bars,
        args.test_bars,
        step_bars,
        args.expanding
    )
    print(f"  Total folds: {len(windows)}")

    trailing_engine = TrailingStopEngine(mode=args.trailing_mode)

    print("[4/5] Running folds...")
    all_equity_curves = []
    all_trades: List[Trade] = []
    fold_reports = []
    cumulative_capital = INITIAL_CAPITAL

    for i, (train_start, train_end, test_start, test_end) in enumerate(windows):
        train_df = dataset.iloc[train_start:train_end].copy()
        test_df = dataset.iloc[test_start:test_end].copy()

        print(f"\n  Fold {i+1}/{len(windows)}: train {train_start}-{train_end} ({len(train_df)}), test {test_start}-{test_end} ({len(test_df)})")

        long_model, short_model = train_models(train_df, feature_cols, args.model_type)

        state = run_fold_backtest(
            test_df,
            long_model, short_model,
            feature_cols,
            threshold=args.threshold,
            trailing_engine=trailing_engine,
            initial_capital=cumulative_capital,
            fold=i
        )

        all_equity_curves.extend(state.equity_curve)
        all_trades.extend(state.trades)

        fold_initial = cumulative_capital
        fold_final = state.equity_curve[-1]['equity'] if state.equity_curve else cumulative_capital
        cumulative_capital = fold_final

        fold_reports.append({
            'fold': i + 1,
            'start_idx': int(test_start),
            'end_idx': int(test_end),
            'start_date': str(test_df['timestamp'].iloc[0]),
            'end_date': str(test_df['timestamp'].iloc[-1]),
            'trades': len([t for t in state.trades if t.exit_time is not None]),
            'return_pct': float((fold_final - fold_initial) / fold_initial * 100),
            'final_capital': float(fold_final),
        })

    print("\n[5/5] Aggregating results...")
    equity_df = pd.DataFrame(all_equity_curves)
    metrics = calculate_metrics(equity_df, all_trades, base_timeframe=args.base_timeframe)
    metrics['model_type'] = args.model_type
    metrics['base_timeframe'] = args.base_timeframe
    metrics['train_bars'] = args.train_bars
    metrics['test_bars'] = args.test_bars
    metrics['step_bars'] = step_bars
    metrics['expanding'] = args.expanding
    metrics['threshold'] = args.threshold
    metrics['trailing_mode'] = args.trailing_mode

    print_report(metrics, all_trades, fold_reports)
    suffix = f"{args.model_type}_{args.base_timeframe}_t{args.threshold}"
    report_path = os.path.join(REPORT_DIR, f'walkforward_report_{suffix}.json')
    plot_path = os.path.join(REPORT_DIR, f'walkforward_result_{suffix}.png')
    save_report(metrics, fold_reports, output_path=report_path)

    if args.plot:
        plot_results(equity_df, metrics, all_trades, output_path=plot_path)


if __name__ == '__main__':
    main()
