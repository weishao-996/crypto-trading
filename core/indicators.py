"""
Technical Indicators Calculation Module
"""
import pandas as pd
import numpy as np


def calculate_ema(df: pd.DataFrame, period: int = 15, price_col: str = 'close') -> pd.Series:
    """计算指数移动平均线 (EMA)"""
    return df[price_col].ewm(span=period, adjust=False).mean()


def calculate_ma(df: pd.DataFrame, period: int = 50, price_col: str = 'close') -> pd.Series:
    """计算简单移动平均线 (SMA/MA)"""
    return df[price_col].rolling(window=period).mean()


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """计算平均真实波幅 (ATR)"""
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()


def calculate_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    计算平均趋向指数 (ADX)

    ADX < 20 通常表示趋势较弱/横盘震荡
    ADX > 25 通常表示趋势较强
    """
    df = df.copy()

    # +DM / -DM
    df['+dm'] = df['high'].diff()
    df['-dm'] = -df['low'].diff()
    df['+dm'] = np.where((df['+dm'] > df['-dm']) & (df['+dm'] > 0), df['+dm'], 0.0)
    df['-dm'] = np.where((df['-dm'] > df['+dm']) & (df['-dm'] > 0), df['-dm'], 0.0)

    # TR
    df['tr'] = pd.concat([
        df['high'] - df['low'],
        np.abs(df['high'] - df['close'].shift()),
        np.abs(df['low'] - df['close'].shift())
    ], axis=1).max(axis=1)

    # Smooth TR and DM
    atr = df['tr'].ewm(alpha=1/period, min_periods=period).mean()
    plus_di = 100 * df['+dm'].ewm(alpha=1/period, min_periods=period).mean() / atr
    minus_di = 100 * df['-dm'].ewm(alpha=1/period, min_periods=period).mean() / atr

    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9)
    adx = dx.ewm(alpha=1/period, min_periods=period).mean()

    return adx


def add_indicators(df: pd.DataFrame, ema_period: int = 15, ma_period: int = 50) -> pd.DataFrame:
    """
    为DataFrame添加技术指标

    Args:
        df: 包含OHLCV数据的DataFrame
        ema_period: EMA周期
        ma_period: MA周期

    Returns:
        添加了指标的DataFrame
    """
    df = df.copy()
    df['ema_fast'] = calculate_ema(df, ema_period)
    df['ma_slow'] = calculate_ma(df, ma_period)

    # 趋势方向: 1=多头, -1=空头, 0=无趋势
    df['trend_direction'] = np.where(
        df['ema_fast'] > df['ma_slow'], 1,
        np.where(df['ema_fast'] < df['ma_slow'], -1, 0)
    )

    # 价格与EMA的距离 (百分比)
    df['price_to_ema_pct'] = (df['close'] - df['ema_fast']) / df['ema_fast']

    # 均线交叉信号
    df['cross_up'] = (df['trend_direction'] == 1) & (df['trend_direction'].shift(1) != 1)
    df['cross_down'] = (df['trend_direction'] == -1) & (df['trend_direction'].shift(1) != -1)

    return df


def is_price_near_ema(df: pd.DataFrame, threshold: float = 0.005, lookback: int = 3) -> bool:
    """
    判断最近几根K线价格是否接近EMA（回踩/反弹）

    Args:
        df: 带指标的DataFrame
        threshold: 接近阈值 (如0.005表示0.5%)
        lookback: 回看K线数量

    Returns:
        是否接近EMA
    """
    recent = df.tail(lookback)
    # 价格从上方回踩EMA（多头）或从下方反弹至EMA（空头）
    near_ema = (abs(recent['price_to_ema_pct']) <= threshold).any()
    return near_ema


def compute_atr_stop_pct(atr_value: float, current_price: float,
                         multiplier: float = 1.5,
                         min_pct: float = 0.01,
                         max_pct: float = 0.06) -> float:
    """
    将 ATR 转换为止损百分比，并限制在 [min_pct, max_pct] 区间。

    Args:
        atr_value: ATR 值
        current_price: 当前价格
        multiplier: ATR 乘数
        min_pct: 最小止损百分比
        max_pct: 最大止损百分比

    Returns:
        止损百分比 (如 0.02 表示 2%)
    """
    if pd.isna(atr_value) or atr_value <= 0 or current_price <= 0:
        return float(min_pct)
    stop_pct = atr_value * multiplier / current_price
    return float(max(min_pct, min(max_pct, stop_pct)))


def detect_price_structure(df: pd.DataFrame, lookback: int = 10,
                           min_bars: int = 3) -> dict:
    """
    检测近期价格结构：上升趋势（更高高点+更高低点）、下降趋势（更低高点+更低低点）或震荡。

    Args:
        df: OHLCV DataFrame
        lookback: 回看 K 线数量
        min_bars: 判定趋势所需的最少连续同向高低点数量

    Returns:
        {
            'structure': 'uptrend' | 'downtrend' | 'neutral',
            'score': float,  # 结构强度 [0, 1]
            'hh': int,       # 高点上升次数
            'hl': int,       # 低点上升次数
            'lh': int,       # 高点下降次数
            'll': int,       # 低点下降次数
        }
    """
    if len(df) < lookback:
        return {'structure': 'neutral', 'score': 0.0, 'hh': 0, 'hl': 0, 'lh': 0, 'll': 0}

    window = df.tail(lookback)
    high_diff = window['high'].diff().dropna()
    low_diff = window['low'].diff().dropna()

    n = max(1, len(high_diff))
    hh = int((high_diff > 0).sum())
    hl = int((low_diff > 0).sum())
    lh = int((high_diff < 0).sum())
    ll = int((low_diff < 0).sum())

    if hh >= min_bars and hl >= min_bars:
        score = (hh + hl) / (2 * n)
        return {'structure': 'uptrend', 'score': min(1.0, score), 'hh': hh, 'hl': hl, 'lh': lh, 'll': ll}
    if lh >= min_bars and ll >= min_bars:
        score = (lh + ll) / (2 * n)
        return {'structure': 'downtrend', 'score': min(1.0, score), 'hh': hh, 'hl': hl, 'lh': lh, 'll': ll}
    return {'structure': 'neutral', 'score': 0.0, 'hh': hh, 'hl': hl, 'lh': lh, 'll': ll}


def evaluate_trend_structure(df: pd.DataFrame, signal_side: str,
                             current_adx: float,
                             adx_threshold: float = 25.0,
                             method: str = 'hh_ll',
                             lookback: int = 10,
                             min_bars: int = 3) -> tuple:
    """
    趋势结构确认过滤。仅在 ADX 较强且结构方向与信号相反时阻止开仓。

    Args:
        df: OHLCV DataFrame（至少包含 high/low）
        signal_side: 'long'/'做多' 或 'short'/'做空'
        current_adx: 当前 ADX 值
        adx_threshold: ADX 阈值，低于此值不检查结构
        method: 'hh_ll'（价格结构） | 'ema_alignment'（EMA 趋势方向） | 'combined'
        lookback: 结构回看周期
        min_bars: 判定趋势所需的最少同向 K 线数

    Returns:
        (allowed: bool, reason: str, info: dict)
    """
    info = {'adx': current_adx}
    side = 'long' if signal_side in ('long', '做多') else 'short'

    if current_adx < adx_threshold:
        return True, f'ADX={current_adx:.2f} 低于阈值 {adx_threshold}，跳过结构检查', info

    if method in ('hh_ll', 'combined'):
        structure = detect_price_structure(df, lookback=lookback, min_bars=min_bars)
        info['structure'] = structure
        if side == 'long' and structure['structure'] == 'downtrend':
            return False, (
                f'ADX 强势但价格结构为下降 (LH={structure["lh"]}, LL={structure["ll"]})'
            ), info
        if side == 'short' and structure['structure'] == 'uptrend':
            return False, (
                f'ADX 强势但价格结构为上升 (HH={structure["hh"]}, HL={structure["hl"]})'
            ), info

    if method in ('ema_alignment', 'combined') and 'trend_direction' in df.columns:
        current_trend = int(df['trend_direction'].iloc[-1])
        info['trend_direction'] = current_trend
        if side == 'long' and current_trend == -1:
            return False, 'ADX 强势但 EMA 趋势方向为空', info
        if side == 'short' and current_trend == 1:
            return False, 'ADX 强势但 EMA 趋势方向为多', info

    return True, '趋势结构确认通过', info


def check_ema_pullback(df: pd.DataFrame, side: str = 'long',
                       threshold: float = 0.005,
                       lookback: int = 5,
                       max_distance_pct: float = 0.03) -> tuple:
    """
    EMA 回踩过滤：要求价格在 EMA 同侧、不过远，且近期曾回踩 EMA 附近。

    Args:
        df: 包含 price_to_ema_pct 列的 DataFrame
        side: 'long'/'做多' 或 'short'/'做空'
        threshold: 回踩阈值（|price_to_ema_pct| <= threshold 视为回踩）
        lookback: 回看 K 线数量
        max_distance_pct: 当前价格离 EMA 最远距离，超过则拒绝

    Returns:
        (passed: bool, reason: str)
    """
    if len(df) < 1 or 'price_to_ema_pct' not in df.columns:
        return False, '数据不足或缺少 price_to_ema_pct'

    current_pct = float(df['price_to_ema_pct'].iloc[-1])
    recent = df.tail(lookback)
    is_long = side in ('long', '做多')

    if is_long:
        if current_pct < 0:
            return False, '价格位于 EMA 下方'
        if current_pct > max_distance_pct:
            return False, f'价格偏离 EMA 过远 ({current_pct:.4%} > {max_distance_pct:.4%})'
        pulled_back = ((recent['price_to_ema_pct'] >= -threshold) &
                       (recent['price_to_ema_pct'] <= threshold)).any()
        if not pulled_back:
            return False, f'最近 {lookback} 根 K 线未回踩 EMA (threshold={threshold:.4%})'
    else:
        if current_pct > 0:
            return False, '价格位于 EMA 上方'
        if current_pct < -max_distance_pct:
            return False, f'价格偏离 EMA 过远 ({current_pct:.4%} < {-max_distance_pct:.4%})'
        pulled_back = ((recent['price_to_ema_pct'] >= -threshold) &
                       (recent['price_to_ema_pct'] <= threshold)).any()
        if not pulled_back:
            return False, f'最近 {lookback} 根 K 线未回踩 EMA (threshold={threshold:.4%})'

    return True, 'EMA 回踩确认通过'


def add_trend_structure_column(df: pd.DataFrame, lookback: int = 10,
                               min_bars: int = 3) -> pd.Series:
    """
    向 DataFrame 添加趋势结构列，便于回测向量化使用。

    Returns:
        trend_structure: 1=uptrend, -1=downtrend, 0=neutral
    """
    if len(df) < lookback:
        return pd.Series(0, index=df.index)

    high_diff = df['high'].diff()
    low_diff = df['low'].diff()

    hh = (high_diff > 0).rolling(window=lookback - 1, min_periods=lookback - 1).sum() >= min_bars
    hl = (low_diff > 0).rolling(window=lookback - 1, min_periods=lookback - 1).sum() >= min_bars
    lh = (high_diff < 0).rolling(window=lookback - 1, min_periods=lookback - 1).sum() >= min_bars
    ll = (low_diff < 0).rolling(window=lookback - 1, min_periods=lookback - 1).sum() >= min_bars

    structure = pd.Series(0, index=df.index)
    structure[hh & hl] = 1
    structure[lh & ll] = -1
    return structure


def get_trend_alignment(weekly_df: pd.DataFrame, daily_df: pd.DataFrame) -> dict:
    """
    获取多周期趋势一致性

    Returns:
        dict: {
            'weekly_trend': 1/-1/0,
            'daily_trend': 1/-1/0,
            'aligned': bool,
            'direction': 1/-1/0  # 一致时的方向
        }
    """
    weekly_trend = weekly_df['trend_direction'].iloc[-1] if len(weekly_df) > 0 else 0
    daily_trend = daily_df['trend_direction'].iloc[-1] if len(daily_df) > 0 else 0

    aligned = weekly_trend == daily_trend and weekly_trend != 0
    direction = weekly_trend if aligned else 0

    return {
        'weekly_trend': int(weekly_trend),
        'daily_trend': int(daily_trend),
        'aligned': aligned,
        'direction': int(direction)
    }
