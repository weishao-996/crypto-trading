"""
市场行情状态识别模块

用于判断当前市场是趋势行情还是横盘震荡行情，
作为趋势策略与网格策略自动切换的依据。
"""
import pandas as pd
import numpy as np
from typing import Dict

from core.indicators import calculate_atr, calculate_adx, calculate_ema


def calculate_dynamic_grid_range(df: pd.DataFrame, config: Dict = None) -> float:
    """
    根据当前 ATR 相对近期中位数，动态计算网格区间半宽 range_pct。

    逻辑：
    - 以 config['range_pct'] 为基准
    - 当前 ATR ratio / 近期 ATR ratio 中位数 作为缩放因子
    - 结果限制在 [range_min_pct, range_max_pct]

    Args:
        df: OHLCV DataFrame，至少包含 range_atr_period + range_atr_lookback 根 K 线
        config: GRID_CONFIG 配置字典

    Returns:
        动态网格区间半宽（如 0.012 表示 ±1.2%）
    """
    if config is None:
        config = {}

    base_range = config.get('range_pct', 0.02)
    min_range = config.get('range_min_pct', 0.008)
    max_range = config.get('range_max_pct', 0.03)
    atr_period = config.get('range_atr_period', 14)
    atr_lookback = config.get('range_atr_lookback', 50)

    required_bars = max(atr_period, 20) + atr_lookback
    if len(df) < required_bars:
        return float(base_range)

    atr = calculate_atr(df, period=atr_period)
    atr_ratio = atr / df['close']

    current = atr_ratio.iloc[-1]
    median = atr_ratio.tail(atr_lookback).median()

    if pd.isna(current) or pd.isna(median) or median == 0:
        return float(base_range)

    dynamic_range = base_range * (current / median)
    return float(max(min_range, min(max_range, dynamic_range)))


def detect_market_regime(df: pd.DataFrame, config: Dict = None) -> Dict:
    """
    判断当前市场状态：'trending'（趋势）或 'ranging'（横盘）

    综合以下指标：
    1. ADX < threshold：趋势弱
    2. ATR ratio 处于近期低位：波动率收缩
    3. 布林带宽度处于近期低位：布林带收口
    4. 价格偏离 EMA < threshold：价格缠绕均线

    Args:
        df: 1H 周期 OHLCV DataFrame，至少包含 50 根 K 线
        config: GRID_CONFIG 配置字典

    Returns:
        {'regime': 'trending' 或 'ranging', 'adx': float, ...}
    """
    if config is None:
        config = {}

    adx_threshold = config.get('adx_threshold', 20)
    atr_lookback = config.get('atr_lookback', 20)
    bb_width_lookback = config.get('bb_width_lookback', 20)
    ema_period = config.get('ema_period', 20)
    ema_deviation_max = config.get('ema_deviation_max', 0.005)
    min_conditions = config.get('min_conditions', 3)

    # 需要足够的数据计算指标
    required_bars = max(50, ema_period + bb_width_lookback + 10)
    if len(df) < required_bars:
        return {'regime': 'trending', 'adx': 0.0, 'atr_ratio': 0.0, 'bb_width': 0.0, 'ema_deviation': 0.0}

    # 计算指标
    df = df.copy()
    df['atr'] = calculate_atr(df, period=14)
    df['adx'] = calculate_adx(df, period=14)
    df['ema'] = calculate_ema(df, period=ema_period)

    # 布林带宽度
    bb_ma = df['close'].rolling(window=20).mean()
    bb_std = df['close'].rolling(window=20).std()
    df['bb_width'] = (4 * bb_std) / bb_ma

    # ATR ratio 必须在 latest 赋值前计算
    df['atr_ratio'] = df['atr'] / df['close']

    latest = df.iloc[-1]

    # 条件1: ADX 低位
    cond_adx_low = latest['adx'] < adx_threshold

    # 条件2: ATR ratio 近期低位
    atr_low_threshold = df['atr_ratio'].tail(atr_lookback).quantile(0.3)
    cond_atr_low = latest['atr_ratio'] <= atr_low_threshold * 1.2

    # 条件3: 布林带宽度近期低位
    bb_low_threshold = df['bb_width'].tail(bb_width_lookback).quantile(0.3)
    cond_bb_squeeze = latest['bb_width'] <= bb_low_threshold * 1.3

    # 条件4: 价格贴近 EMA
    ema_deviation = (latest['close'] - latest['ema']) / latest['ema']
    cond_near_ema = abs(ema_deviation) < ema_deviation_max

    conditions_met = sum([cond_adx_low, cond_atr_low, cond_bb_squeeze, cond_near_ema])

    regime = 'ranging' if conditions_met >= min_conditions else 'trending'

    # 调试信息
    print(f"[行情识别] ADX={latest['adx']:.2f}({'弱' if cond_adx_low else '强'}), "
          f"ATRratio={latest['atr_ratio']:.4f}({'低' if cond_atr_low else '高'}), "
          f"BBwidth={latest['bb_width']:.4f}({'收口' if cond_bb_squeeze else '开口'}), "
          f"EMA偏离={ema_deviation:.4%}({'贴近' if cond_near_ema else '远离'}), "
          f"满足{conditions_met}/4 -> {regime}")

    return {
        'regime': regime,
        'adx': float(latest['adx']),
        'atr_ratio': float(latest['atr_ratio']),
        'bb_width': float(latest['bb_width']),
        'ema_deviation': float(ema_deviation),
    }
