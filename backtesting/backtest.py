"""
ML Strategy Backtest Engine

Walk-forward backtest using pre-trained XGBoost models.

Usage:
    python backtest.py --threshold 0.6 --plot
    python backtest.py --model-suffix h4 --threshold 0.65 --max-trades 50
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

from core.features import FeatureEngineer
from core.indicators import (
    get_trend_alignment,
    calculate_adx,
    compute_atr_stop_pct,
    evaluate_trend_structure,
    check_ema_pullback,
    add_trend_structure_column,
)
from core.grid_trader import GridTrader
from core.market_regime import detect_market_regime, calculate_dynamic_grid_range
from config import STRATEGY_PARAMS, RISK_CONFIG, ML_CONFIG, DATA_PREFIX, ASSET, GRID_CONFIG
from core.paths import MODEL_DIR, REPORT_DIR

# ========== Backtest Config ==========
INITIAL_CAPITAL = RISK_CONFIG['initial_capital']  # 初始资金 (USDT)
FEE_RATE = RISK_CONFIG['fee_rate']                # 手续费率
SLIPPAGE = RISK_CONFIG['slippage']                # 滑点
CONTRACT_SIZE = RISK_CONFIG['contract_size']      # 合约面值 (1张 = X 币)
PROB_THRESHOLD = 0.6                              # ML概率阈值（命令行可覆盖）
USE_TREND_FILTER = True                           # 是否启用多周期趋势过滤

from core.trailing_stop import TrailingStopEngine


@dataclass
class Trade:
    """单笔交易记录"""
    entry_time: pd.Timestamp
    exit_time: Optional[pd.Timestamp] = None
    side: str = ''               # 'long' / 'short'
    entry_price: float = 0.0
    exit_price: float = 0.0
    size: float = 0.0            # 仓位大小 (币的数量)
    pnl: float = 0.0             # 盈亏 (USDT)
    pnl_pct: float = 0.0         # 盈亏百分比
    exit_reason: str = ''        # 'stop_loss' / 'take_profit' / 'trailing_stop' / 'signal_flip'
    max_profit_pct: float = 0.0  # 持仓期间最大浮盈比例


@dataclass
class BacktestState:
    """回测状态"""
    capital: float = INITIAL_CAPITAL
    position: Optional[Dict] = None   # 当前持仓 {'side': 'long', 'size': x, 'entry_price': y}
    trades: List[Trade] = field(default_factory=list)
    equity_curve: List[Dict] = field(default_factory=list)
    grid_trader: Optional[GridTrader] = None
    grid_pnl: float = 0.0             # 网格策略累计已实现盈亏


def load_model_and_features(model_name: str, suffix: str = 'h4', prefix: str = 'xgb'):
    """加载训练好的模型和特征名列表"""
    model_path = os.path.join(MODEL_DIR, f'{prefix}_{model_name.lower()}_{suffix}_model.pkl')
    feat_path = os.path.join(MODEL_DIR, f'feature_names_{model_name.lower()}_{suffix}.json')

    if not os.path.exists(model_path):
        # 尝试无后缀版本（兼容旧模型）
        model_path = os.path.join(MODEL_DIR, f'{prefix}_{model_name.lower()}_model.pkl')
        feat_path = os.path.join(MODEL_DIR, f'feature_names_{model_name.lower()}.json')

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    with open(feat_path, 'r', encoding='utf-8') as f:
        feature_names = json.load(f)

    return model, feature_names


def build_backtest_features(weekly_df, daily_df, h4_df, base_timeframe='h4'):
    """构造回测用的特征矩阵（复用 features.py，确保无时序泄露）"""
    engineer = FeatureEngineer(
        ema_period=STRATEGY_PARAMS['ema_fast_period'],
        ma_period=STRATEGY_PARAMS['ma_slow_period']
    )
    features = engineer.build_features(weekly_df, daily_df, h4_df, base_timeframe=base_timeframe)

    # 确保按时间排序
    features = features.sort_values('timestamp').reset_index(drop=True)
    return features


def get_model_input(row: pd.Series, feature_names: List[str]) -> np.ndarray:
    """从行数据中提取模型输入（保持特征顺序一致）"""
    values = []
    for col in feature_names:
        if col in row.index:
            values.append(float(row[col]))
        else:
            values.append(0.0)   # 缺失特征填0
    return np.array(values).reshape(1, -1)


def _detect_regime_at_ts(h1_df: Optional[pd.DataFrame], base_df: pd.DataFrame,
                         ts, bar_idx: int, grid_config: dict) -> str:
    """在指定时间戳判断市场状态，优先使用 1H 数据"""
    if h1_df is not None and len(h1_df) > 0:
        window = h1_df[h1_df['timestamp'] <= ts]
        if len(window) >= grid_config.get('ema_period', 20) + 10:
            return detect_market_regime(window, config=grid_config)
    # 降级：使用当前 h4 窗口
    window_start = max(0, bar_idx - 49)
    window = base_df.iloc[window_start:bar_idx + 1].copy()
    if len(window) < 20:
        return 'trending'
    return detect_market_regime(window, config=grid_config)


def _h1_bars_up_to(h1_df: Optional[pd.DataFrame], ts, start_idx: int):
    """返回从 start_idx 开始、时间戳 <= ts 的 1H 数据子集及新的索引"""
    if h1_df is None or len(h1_df) == 0:
        return None, start_idx
    mask = h1_df['timestamp'] <= ts
    subset = h1_df.iloc[start_idx:][mask.iloc[start_idx:]].copy()
    new_idx = start_idx + len(subset)
    return subset, new_idx


def _create_grid_trader(current_price: float, range_pct: Optional[float] = None,
                        current_capital: Optional[float] = None) -> GridTrader:
    """根据配置创建网格交易器（回测模式）"""
    if range_pct is None:
        range_pct = GRID_CONFIG.get('range_pct', 0.02)

    # 确定网格最大保证金：固定值与资金百分比取更严格者
    max_margin_usdt = GRID_CONFIG.get('grid_max_margin_usdt')
    if current_capital is not None:
        pct_limit = current_capital * GRID_CONFIG.get('grid_max_margin_pct', 1.0)
        if max_margin_usdt is None:
            max_margin_usdt = pct_limit
        else:
            max_margin_usdt = min(max_margin_usdt, pct_limit)
    elif max_margin_usdt is None:
        max_margin_usdt = INITIAL_CAPITAL * GRID_CONFIG.get('grid_max_margin_pct', 1.0)

    upper = current_price * (1 + range_pct)
    lower = current_price * (1 - range_pct)
    return GridTrader(
        upper_price=upper,
        lower_price=lower,
        grid_count=GRID_CONFIG.get('grid_count', 5),
        lots_per_grid=GRID_CONFIG.get('lots_per_grid', 1),
        mode='paper',
        breakout_stop_pct=GRID_CONFIG.get('breakout_stop_pct', 0.01),
        max_holding_hours=GRID_CONFIG.get('max_holding_hours', 24),
        inst_id='',
        contract_size=CONTRACT_SIZE,
        td_mode='isolated',
        leverage=GRID_CONFIG.get('grid_leverage', RISK_CONFIG['leverage']),
        max_margin_usdt=max_margin_usdt,
        max_net_lots=GRID_CONFIG.get('grid_max_net_lots'),
        current_price=current_price,
    )


def _grid_trading_fees(grid_trader: GridTrader) -> float:
    """估算网格成交产生的手续费（按名义价值 * FEE_RATE）"""
    notional = sum(o['price'] * o['lots'] * grid_trader.contract_size
                   for o in grid_trader.filled_orders)
    return notional * FEE_RATE


def check_exit(state: BacktestState, row: pd.Series, params: dict,
               trailing_engine: Optional[TrailingStopEngine] = None,
               bar_index: int = 0) -> Tuple[Optional[str], float]:
    """
    检查当前持仓是否需要平仓/减仓
    Returns: (exit_reason, reduce_ratio)
    reduce_ratio: 0=不平, 1=全平, 0~1=减仓比例
    """
    if state.position is None:
        return None, 0.0

    pos = state.position
    current_price = float(row['close'])
    high = float(row['high'])
    low = float(row['low'])
    side = pos['side']
    entry = pos['entry_price']

    # 更新持仓期间最高浮盈（用于移动止盈）
    if side == 'long':
        floating_profit_pct = (high - entry) / entry
    else:
        floating_profit_pct = (entry - low) / entry

    if floating_profit_pct > pos.get('max_profit_pct', 0):
        pos['max_profit_pct'] = floating_profit_pct

    # 1. 固定止损（所有模式都保留），优先使用仓位中记录的止损百分比
    stop_loss_pct = pos.get('stop_loss_pct', params['stop_loss_pct'])
    if side == 'long':
        if (entry - low) / entry >= stop_loss_pct:
            return 'stop_loss', 1.0
    else:
        if (high - entry) / entry >= stop_loss_pct:
            return 'stop_loss', 1.0

    # 2. 固定止盈（与实盘 OKX 止盈单对齐）
    take_profit_pct = pos.get('take_profit_pct', RISK_CONFIG['take_profit_pct'])
    if side == 'long':
        if (high - entry) / entry >= take_profit_pct:
            return 'take_profit', 1.0
    else:
        if (entry - low) / entry >= take_profit_pct:
            return 'take_profit', 1.0

    # 3. 使用止盈引擎（如果已配置）
    if trailing_engine is not None:
        candle = {'atr': row.get(f'h4_atr', row.get('atr', 0))}
        triggered, effective_sl, reason, reduce_ratio = trailing_engine.check(
            pos, current_price, high, low, candle=candle, bar_index=bar_index
        )
        if triggered:
            return reason, reduce_ratio
        return None, 0.0

    # 3. 默认移动止盈（ backward compatible ）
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


def execute_trade(state: BacktestState, row: pd.Series, side: str, reason: str = 'signal'):
    """执行开平仓操作（与实盘逻辑对齐：张数、费用模型一致）"""
    price = float(row['close'])
    time = row['timestamp']

    if side in ('long', 'short'):
        # ===== 开仓 =====
        # 与实盘一致：使用"张"为单位，1张 = CONTRACT_SIZE 币
        position_value = state.capital * RISK_CONFIG['max_position_pct'] * RISK_CONFIG['leverage']
        raw_btc = position_value / price
        lots = max(1, int(raw_btc / CONTRACT_SIZE))
        size = lots * CONTRACT_SIZE  # 实际开仓的币数量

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

        # 实盘开仓时不从 capital 预扣手续费（交易所单独扣）
        # 回测也不预扣，只在平仓时统一扣除
        trade = Trade(
            entry_time=time,
            side=side,
            entry_price=price,
            size=size,
        )
        state.trades.append(trade)

    elif side == 'close':
        # ===== 平仓 =====
        pos = state.position
        if pos is None:
            return

        entry_price = pos['entry_price']
        size = pos['size']

        # 计算盈亏
        if pos['side'] == 'long':
            pnl = (price - entry_price) * size
            pnl_pct = (price - entry_price) / entry_price
        else:
            pnl = (entry_price - price) * size
            pnl_pct = (entry_price - price) / entry_price

        # 名义价值（用于计算费用和滑点）
        position_value = size * price

        # 开仓手续费 + 平仓手续费（双边）
        entry_value = size * entry_price
        total_cost = (entry_value + position_value) * FEE_RATE

        # 滑点（双边：开仓和平仓各一次）
        total_slippage = (entry_value + position_value) * SLIPPAGE

        # 最终盈亏
        net_pnl = pnl - total_cost - total_slippage
        state.capital += net_pnl

        # 更新最近一笔交易记录
        trade = state.trades[-1]
        trade.exit_time = time
        trade.exit_price = price
        trade.pnl = net_pnl
        trade.pnl_pct = pnl_pct
        trade.exit_reason = reason
        trade.max_profit_pct = pos.get('max_profit_pct', 0)

        state.position = None

    elif side == 'reduce':
        # ===== 分批止盈减仓 =====
        pos = state.position
        if pos is None:
            return

        ratio = float(reason)
        entry_price = pos['entry_price']
        total_size = pos['size']
        reduce_size = total_size * ratio

        if reduce_size <= 0:
            return

        # 计算减仓部分的盈亏
        if pos['side'] == 'long':
            pnl = (price - entry_price) * reduce_size
        else:
            pnl = (entry_price - price) * reduce_size

        position_value = reduce_size * price
        entry_value = reduce_size * entry_price
        total_cost = (entry_value + position_value) * FEE_RATE
        total_slippage = (entry_value + position_value) * SLIPPAGE
        net_pnl = pnl - total_cost - total_slippage

        state.capital += net_pnl

        # 记录一笔完整的"减仓交易"
        trade = Trade(
            entry_time=pos['entry_time'],
            exit_time=time,
            side=pos['side'],
            entry_price=entry_price,
            exit_price=price,
            size=reduce_size,
            pnl=net_pnl,
            pnl_pct=(price - entry_price) / entry_price if pos['side'] == 'long' else (entry_price - price) / entry_price,
            exit_reason=f'partial_{ratio:.0%}',
            max_profit_pct=pos.get('max_profit_pct', 0),
        )
        state.trades.append(trade)

        # 更新剩余仓位
        pos['size'] = total_size - reduce_size
        if pos['size'] <= 1e-9:
            state.position = None


def run_backtest(features_df: pd.DataFrame,
                 long_model, long_features: List[str],
                 short_model, short_features: List[str],
                 threshold: float = PROB_THRESHOLD,
                 max_trades: Optional[int] = None,
                 trailing_engine: Optional[TrailingStopEngine] = None,
                 h1_df: Optional[pd.DataFrame] = None,
                 grid_enabled: bool = False) -> BacktestState:
    """
    执行Walk-forward回测，支持趋势策略与网格策略自动切换。
    """
    state = BacktestState()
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

    print(f"Starting backtest... threshold={threshold}, samples={len(features_df)}, "
          f"trailing={trailing_engine.mode if trailing_engine else 'basic'}, grid={grid_enabled}")

    last_h1_idx = 0

    for bar_idx, (_, row) in enumerate(features_df.iterrows()):
        ts = row['timestamp']
        mark_price = float(row['close'])
        high = float(row['high']) if 'high' in row else mark_price
        low = float(row['low']) if 'low' in row else mark_price

        # 0. 若网格活跃，先用 1H 数据更新网格成交（无 1H 数据则用当前 K线）
        if grid_enabled and state.grid_trader and state.grid_trader.is_active():
            h1_bars, last_h1_idx = _h1_bars_up_to(h1_df, ts, last_h1_idx)
            if h1_bars is not None and len(h1_bars) > 0:
                for _, h1_row in h1_bars.iterrows():
                    state.grid_trader.on_price_update(
                        current_price=float(h1_row['close']),
                        high=float(h1_row['high']),
                        low=float(h1_row['low']),
                        trade=None,
                        keep_reverse_position=GRID_CONFIG.get('grid_keep_reverse_on_breakout', False)
                    )
            else:
                state.grid_trader.on_price_update(
                    current_price=mark_price,
                    high=high,
                    low=low,
                    trade=None,
                    keep_reverse_position=GRID_CONFIG.get('grid_keep_reverse_on_breakout', False)
                )

            # 0.1 若网格因“保留反向仓位”关闭且仍持有净仓位，转入趋势持仓
            if (state.grid_trader and state.grid_trader.closed
                    and state.grid_trader.net_lots != 0 and state.position is None):
                held_lots = state.grid_trader.net_lots
                avg_price = state.grid_trader.net_position_avg_price()
                state.position = {
                    'side': 'long' if held_lots > 0 else 'short',
                    'size': abs(held_lots) * CONTRACT_SIZE,
                    'lots': abs(held_lots),
                    'entry_price': avg_price if avg_price > 0 else mark_price,
                    'entry_time': ts,
                    'max_profit_pct': 0.0,
                }
                print(f"[网格] 突破反向仓位转入趋势持仓: {state.position['side']} {abs(held_lots)}张 @ {state.position['entry_price']:,.2f}")
                state.grid_trader = None

        # 记录权益
        unrealized = 0.0
        if state.position:
            pos = state.position
            if pos['side'] == 'long':
                unrealized = (mark_price - pos['entry_price']) * pos['size']
            else:
                unrealized = (pos['entry_price'] - mark_price) * pos['size']

        if state.grid_trader and state.grid_trader.is_active():
            unrealized += state.grid_trader.get_pnl(mark_price)

        state.equity_curve.append({
            'timestamp': ts,
            'equity': state.capital + unrealized,
            'price': mark_price,
        })

        # 行情状态判断与策略切换
        if grid_enabled:
            regime = _detect_regime_at_ts(h1_df, features_df, ts, bar_idx, GRID_CONFIG)

            if regime == 'ranging':
                if state.grid_trader is None or not state.grid_trader.is_active():
                    # 切换至网格模式：先平趋势仓位
                    if state.position:
                        execute_trade(state, row, 'close', reason='switch_to_grid')

                    # 动态网格区间
                    range_pct = GRID_CONFIG.get('range_pct', 0.02)
                    if GRID_CONFIG.get('use_dynamic_range', False) and h1_df is not None:
                        window = h1_df[h1_df['timestamp'] <= ts]
                        required = max(GRID_CONFIG.get('range_atr_period', 14), 20) + GRID_CONFIG.get('range_atr_lookback', 50)
                        if len(window) >= required:
                            range_pct = calculate_dynamic_grid_range(window, GRID_CONFIG)
                            print(f"[网格] 动态区间: ±{range_pct:.2%} (基准 {GRID_CONFIG.get('range_pct', 0.02):.2%})")

                    state.grid_trader = _create_grid_trader(mark_price, range_pct, current_capital=state.capital)
                    if state.grid_trader.lots_per_grid <= 0:
                        print("[网格-资金] 当前资金不足以创建网格，跳过网格模式")
                        state.grid_trader = None
                        # 不 continue，继续执行趋势策略
                    else:
                        state.grid_trader.initialize_orders(None, mark_price)
                        last_h1_idx = _h1_start_index(h1_df, ts)
                # 网格活跃时跳过趋势开平仓信号
                if state.grid_trader and state.grid_trader.is_active():
                    continue
            else:
                # 趋势行情：关闭网格并把已实现盈亏加入资金
                if state.grid_trader and state.grid_trader.is_active():
                    grid_pnl = state.grid_trader.get_pnl(mark_price) - _grid_trading_fees(state.grid_trader)
                    state.capital += grid_pnl
                    state.grid_pnl += grid_pnl
                    state.grid_trader.close_all(None)
                    state.trades.append(Trade(
                        entry_time=ts,
                        exit_time=ts,
                        side='grid',
                        entry_price=mark_price,
                        exit_price=mark_price,
                        size=0,
                        pnl=grid_pnl,
                        pnl_pct=0,
                        exit_reason='switch_to_trend',
                    ))
                    state.grid_trader = None

        # 1. 先检查是否需要平仓/减仓
        exit_reason, reduce_ratio = check_exit(state, row, params, trailing_engine, bar_index=bar_idx)
        if exit_reason:
            if 0 < reduce_ratio < 1.0:
                # 分批止盈减仓
                execute_trade(state, row, 'reduce', reason=str(reduce_ratio))
                # 减仓后继续持仓，不再开新仓
            else:
                # 全平
                execute_trade(state, row, 'close', reason=exit_reason)
                continue   # 本根K线先不平新仓（避免同根K线先平后开）

        # 2. 无持仓时，检查开仓信号
        if state.position is None:
            if max_trades and len(state.trades) >= max_trades:
                continue

            # 获取模型预测概率
            long_prob = 0.0
            short_prob = 0.0

            try:
                X_long = get_model_input(row, long_features)
                # 兼容线性模型（dict 含 scaler）和树模型
                if isinstance(long_model, dict):
                    X_long_scaled = long_model['scaler'].transform(X_long)
                    long_prob = float(long_model['model'].predict_proba(X_long_scaled)[0, 1])
                else:
                    long_prob = float(long_model.predict_proba(X_long)[0, 1])
            except Exception as e:
                pass

            try:
                X_short = get_model_input(row, short_features)
                if isinstance(short_model, dict):
                    X_short_scaled = short_model['scaler'].transform(X_short)
                    short_prob = float(short_model['model'].predict_proba(X_short_scaled)[0, 1])
                else:
                    short_prob = float(short_model.predict_proba(X_short)[0, 1])
            except Exception as e:
                pass

            # 趋势过滤（可选）
            trend_ok = True
            if USE_TREND_FILTER:
                # 从行中读取多周期趋势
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
                    print(f'[回测] 趋势结构过滤阻止 {signal_side}: {structure_reason} @ {ts}')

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
                    print(f'[回测] EMA回踩过滤阻止 {signal_side}: {pullback_reason} @ {ts}')

            # 开多条件
            if long_prob > threshold and long_prob > short_prob and trend_ok and structure_ok and pullback_ok:
                execute_trade(state, row, 'long')

            # 开空条件
            elif short_prob > threshold and short_prob > long_prob and trend_ok and structure_ok and pullback_ok:
                execute_trade(state, row, 'short')

    # 回测结束：强平剩余持仓
    if state.position:
        last_row = features_df.iloc[-1]
        execute_trade(state, last_row, 'close', reason='end_of_data')

    # 回测结束：若网格仍活跃，按最后价格结算
    if grid_enabled and state.grid_trader and state.grid_trader.is_active():
        last_price = float(features_df.iloc[-1]['close'])
        grid_pnl = state.grid_trader.get_pnl(last_price) - _grid_trading_fees(state.grid_trader)
        state.capital += grid_pnl
        state.grid_pnl += grid_pnl
        state.grid_trader.close_all(None)
        state.trades.append(Trade(
            entry_time=features_df.iloc[-1]['timestamp'],
            exit_time=features_df.iloc[-1]['timestamp'],
            side='grid',
            entry_price=last_price,
            exit_price=last_price,
            size=0,
            pnl=grid_pnl,
            pnl_pct=0,
            exit_reason='end_of_data',
        ))
        state.grid_trader = None

    return state


def _h1_start_index(h1_df: Optional[pd.DataFrame], ts) -> int:
    """返回时间戳 <= ts 的 1H 数据条数，用于新建网格时跳过历史数据"""
    if h1_df is None or len(h1_df) == 0:
        return 0
    return int((h1_df['timestamp'] <= ts).sum())


def calculate_metrics(state: BacktestState) -> Dict:
    """计算回测绩效指标"""
    equity_df = pd.DataFrame(state.equity_curve)
    trades = [t for t in state.trades if t.exit_time is not None]

    if len(trades) == 0:
        return {'error': 'No trades executed'}

    # 基础指标
    total_return = (state.capital - INITIAL_CAPITAL) / INITIAL_CAPITAL
    total_trades = len(trades)
    win_trades = [t for t in trades if t.pnl > 0]
    loss_trades = [t for t in trades if t.pnl <= 0]
    win_rate = len(win_trades) / total_trades if total_trades > 0 else 0

    avg_win = np.mean([t.pnl for t in win_trades]) if win_trades else 0
    avg_loss = np.mean([t.pnl for t in loss_trades]) if loss_trades else 0
    profit_factor = abs(sum(t.pnl for t in win_trades) / sum(t.pnl for t in loss_trades)) if loss_trades and sum(t.pnl for t in loss_trades) != 0 else float('inf')

    # 资金曲线指标
    equity = equity_df['equity'].values
    returns = np.diff(equity) / equity[:-1]

    # 最大回撤
    cummax = np.maximum.accumulate(equity)
    drawdown = (equity - cummax) / cummax
    max_drawdown = drawdown.min()

    # 夏普比率（简化版，假设无风险利率为0）
    if len(returns) > 1 and returns.std() > 0:
        sharpe = (returns.mean() * (6 * 365)) / (returns.std() * np.sqrt(6 * 365))  # 4H数据，每年约6*365根
    else:
        sharpe = 0.0

    # 盈亏比
    avg_win_pct = np.mean([t.pnl_pct for t in win_trades]) if win_trades else 0
    avg_loss_pct = np.mean([abs(t.pnl_pct) for t in loss_trades]) if loss_trades else 0
    win_loss_ratio = avg_win_pct / avg_loss_pct if avg_loss_pct > 0 else float('inf')

    return {
        'initial_capital': INITIAL_CAPITAL,
        'final_capital': state.capital,
        'total_return_pct': total_return * 100,
        'total_trades': total_trades,
        'win_rate': win_rate * 100,
        'profit_factor': profit_factor,
        'max_drawdown_pct': max_drawdown * 100,
        'sharpe_ratio': sharpe,
        'avg_win_pct': avg_win_pct * 100,
        'avg_loss_pct': avg_loss_pct * 100,
        'win_loss_ratio': win_loss_ratio,
        'long_trades': len([t for t in trades if t.side == 'long']),
        'short_trades': len([t for t in trades if t.side == 'short']),
        'grid_trades': len([t for t in trades if t.side == 'grid']),
    }


def plot_results(state: BacktestState, equity_df: pd.DataFrame, metrics: Dict, output_dir: str = REPORT_DIR):
    """绘制回测结果图表"""
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1, 1]})

    # 1. 资金曲线 + 标的价格
    ax1 = axes[0]
    ax1_twin = ax1.twinx()

    ax1.plot(equity_df['timestamp'], equity_df['equity'], label='Strategy Equity', color='blue')
    ax1_twin.plot(equity_df['timestamp'], equity_df['price'], label=f'{ASSET} Price', color='gray', alpha=0.5)

    ax1.set_ylabel('Equity (USDT)', color='blue')
    ax1_twin.set_ylabel(f'{ASSET} Price', color='gray')
    ax1.set_title(f"Backtest Result | Return: {metrics['total_return_pct']:.1f}% | MaxDD: {metrics['max_drawdown_pct']:.1f}%")
    ax1.legend(loc='upper left')
    ax1_twin.legend(loc='upper right')

    # 标注买卖点
    trades = [t for t in state.trades if t.exit_time]
    for t in trades:
        color = 'green' if t.pnl > 0 else 'red'
        ax1.axvline(x=t.entry_time, color=color, alpha=0.2, linestyle='--')

    # 2. 回撤曲线
    ax2 = axes[1]
    equity = equity_df['equity'].values
    cummax = np.maximum.accumulate(equity)
    drawdown = (equity - cummax) / cummax * 100
    ax2.fill_between(equity_df['timestamp'], drawdown, 0, color='red', alpha=0.3)
    ax2.set_ylabel('Drawdown (%)')
    ax2.set_title('Drawdown Curve')

    # 3. 每日收益分布
    ax3 = axes[2]
    equity_df['date'] = pd.to_datetime(equity_df['timestamp']).dt.date
    daily_equity = equity_df.groupby('date')['equity'].last()
    daily_returns = daily_equity.pct_change().dropna() * 100
    ax3.hist(daily_returns, bins=50, edgecolor='black', alpha=0.7)
    ax3.axvline(x=0, color='red', linestyle='--')
    ax3.set_xlabel('Daily Return (%)')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Daily Return Distribution')

    plt.tight_layout()
    path = os.path.join(output_dir, 'backtest_result.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Plot saved: {path}")


def print_report(metrics: Dict, trades: List[Trade]):
    """打印回测报告"""
    print("\n" + "=" * 50)
    print("BACKTEST REPORT")
    print("=" * 50)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<25}: {v:>12.2f}")
        else:
            print(f"  {k:<25}: {v:>12}")
    print("=" * 50)

    # 最近5笔交易明细
    print("\nLast 5 Trades:")
    for t in trades[-5:]:
        print(f"  {t.side:>5} | {t.entry_time} | Entry: {t.entry_price:>10.2f} | "
              f"Exit: {t.exit_price:>10.2f} | PnL: {t.pnl:>10.2f} | {t.exit_reason}")


def save_report(metrics: Dict, output_dir: str = REPORT_DIR):
    """保存回测报告为JSON"""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, 'backtest_report.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"Report saved: {path}")


def main():
    parser = argparse.ArgumentParser(description='ML Strategy Backtest')
    parser.add_argument('--threshold', type=float, default=PROB_THRESHOLD, help='ML probability threshold')
    parser.add_argument('--model-suffix', type=str, default='h4', help='Model suffix (h4 or daily)')
    parser.add_argument('--max-trades', type=int, default=None, help='Max trades limit')
    parser.add_argument('--plot', action='store_true', help='Generate plot')
    parser.add_argument('--no-trend-filter', action='store_true', help='Disable trend filter')
    parser.add_argument('--test-only', action='store_true', help='Only backtest on test set (last 20%% data)')
    parser.add_argument('--model-prefix', type=str, default='xgb', help='Model file prefix (xgb or lr)')
    parser.add_argument('--trailing-mode', type=str, default='basic',
                        help='止盈模式: basic/step/atr/partial/fixed_tp/time_decay/breakeven_first')
    parser.add_argument('--grid', action='store_true', help='启用网格策略自动切换')
    parser.add_argument('--no-grid', action='store_true', help='禁用网格策略自动切换')
    args = parser.parse_args()

    global USE_TREND_FILTER
    if args.no_trend_filter:
        USE_TREND_FILTER = False

    # 根据命令行与配置文件确定是否启用网格
    grid_enabled = GRID_CONFIG.get('enabled', False)
    if args.grid:
        grid_enabled = True
    if args.no_grid:
        grid_enabled = False

    # 初始化止盈引擎
    trailing_engine = TrailingStopEngine(mode=args.trailing_mode)

    # 1. 加载模型
    print("Loading models...")
    long_model, long_features = load_model_and_features('LONG', args.model_suffix, args.model_prefix)
    short_model, short_features = load_model_and_features('SHORT', args.model_suffix, args.model_prefix)
    print(f"  Long model features: {len(long_features)}")
    print(f"  Short model features: {len(short_features)}")

    # 2. 加载数据
    print("Loading data...")
    w = pd.read_csv(f'{DATA_PREFIX}_weekly.csv', parse_dates=['timestamp'])
    d = pd.read_csv(f'{DATA_PREFIX}_daily.csv', parse_dates=['timestamp'])

    # 根据基础周期选择数据文件
    if args.model_suffix == '1h':
        h = pd.read_csv(f'{DATA_PREFIX}_1h.csv', parse_dates=['timestamp'])
        price_file = f'{DATA_PREFIX}_1h.csv'
    else:
        h = pd.read_csv(f'{DATA_PREFIX}_4h.csv', parse_dates=['timestamp'])
        price_file = f'{DATA_PREFIX}_4h.csv'

    # 若启用网格，加载 1H 数据用于行情识别与网格高频更新
    h1_df = None
    if grid_enabled:
        h1_path = f'{DATA_PREFIX}_1h.csv'
        if os.path.exists(h1_path):
            h1_df = pd.read_csv(h1_path, parse_dates=['timestamp'])
            print(f"  1H grid data: {len(h1_df)} rows")
        else:
            print("  [警告] 未找到 1H 数据，网格将使用主周期 K线更新")

    # 3. 构造特征
    print("Building features...")
    features = build_backtest_features(w, d, h, base_timeframe=args.model_suffix)
    print(f"  Feature matrix: {len(features)} rows x {len(features.columns)} cols")

    # 回测需要原始 high/low 价格来检查止损止盈，合并进来
    base_prices = h[['timestamp', 'high', 'low', 'open']].copy()
    features = features.merge(base_prices, on='timestamp', how='left')

    # 如果只回测测试集（与 ml_model.py 的切分一致，后20%）
    if args.test_only:
        split_idx = int(len(features) * 0.8)
        features = features.iloc[split_idx:].reset_index(drop=True)
        if h1_df is not None:
            # 同步裁剪 1H 数据，从 features 第一个时间戳开始
            h1_df = h1_df[h1_df['timestamp'] >= features['timestamp'].iloc[0]].reset_index(drop=True)
        print(f"  [Test-Only] Using last {len(features)} rows (20% test set)")

    # 4. 执行回测
    state = run_backtest(
        features,
        long_model, long_features,
        short_model, short_features,
        threshold=args.threshold,
        max_trades=args.max_trades,
        trailing_engine=trailing_engine,
        h1_df=h1_df,
        grid_enabled=grid_enabled
    )

    # 5. 计算指标
    metrics = calculate_metrics(state)
    metrics['test_set_only'] = args.test_only
    metrics['trailing_mode'] = args.trailing_mode
    metrics['grid_enabled'] = grid_enabled
    metrics['grid_pnl'] = state.grid_pnl
    trades = [t for t in state.trades if t.exit_time]

    # 6. 输出
    print_report(metrics, trades)
    save_report(metrics)

    if args.plot:
        equity_df = pd.DataFrame(state.equity_curve)
        plot_results(state, equity_df, metrics)


if __name__ == '__main__':
    main()
