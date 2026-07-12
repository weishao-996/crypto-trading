"""
ML Feature Engineering Module

Extracts multi-timeframe features aligned to 4H axis for training
XGBoost models to predict good entry points.
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from scipy import stats

from core.indicators import add_indicators
from config import STRATEGY_PARAMS


class FeatureEngineer:
    """
    多周期特征工程器
    """

    def __init__(self, ema_period: int = 15, ma_period: int = 50):
        self.ema_period = ema_period
        self.ma_period = ma_period

    def prepare_all_timeframes(self,
                                weekly_df: pd.DataFrame,
                                daily_df: pd.DataFrame,
                                h4_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """为所有周期添加基础指标"""
        w = add_indicators(weekly_df.copy(), self.ema_period, self.ma_period)
        d = add_indicators(daily_df.copy(), self.ema_period, self.ma_period)
        h = add_indicators(h4_df.copy(), self.ema_period, self.ma_period)
        return w, d, h

    def _align_higher_tf(self, h4_df: pd.DataFrame, higher_df: pd.DataFrame, cols: list, prefix: str = 'higher') -> pd.DataFrame:
        """
        将更高周期指标对齐到基础周期时间轴
        使用 merge_asof (C实现) 替代逐行map，速度提升100倍+
        """
        result = h4_df[['timestamp']].copy()
        for col in cols:
            if col not in higher_df.columns:
                continue
            merged = pd.merge_asof(
                result[['timestamp']],
                higher_df[['timestamp', col]].sort_values('timestamp'),
                on='timestamp',
                direction='backward'
            )
            result[f'{prefix}_{col}'] = merged[col]
        return result.drop(columns=['timestamp'])

    @staticmethod
    def _get_last_value(higher_df: pd.DataFrame, timestamp: pd.Timestamp, col: str):
        """获取更高周期在时间点之前最后一个有效值（保留用于兼容性）"""
        mask = higher_df['timestamp'] <= timestamp
        if mask.any():
            return higher_df.loc[mask, col].iloc[-1]
        return np.nan

    def _calc_slope(self, series: pd.Series, window: int = 5) -> float:
        """计算最近N根K线的线性回归斜率"""
        if len(series) < window:
            return 0.0
        recent = series.tail(window).values
        x = np.arange(len(recent))
        slope, _, _, _, _ = stats.linregress(x, recent)
        return slope

    def _add_trend_features(self, df: pd.DataFrame, prefix: str) -> pd.DataFrame:
        """为单个周期DataFrame添加趋势类特征"""
        df = df.copy()

        # 价格相对EMA/MA的位置 (标准化)
        df[f'{prefix}_price_to_ema'] = (df['close'] - df['ema_fast']) / df['ema_fast']
        df[f'{prefix}_price_to_ma'] = (df['close'] - df['ma_slow']) / df['ma_slow']

        # 均线开口程度
        df[f'{prefix}_ema_ma_ratio'] = df['ema_fast'] / df['ma_slow']
        df[f'{prefix}_ema_ma_spread'] = (df['ema_fast'] - df['ma_slow']) / df['ma_slow']

        # EMA斜率 (趋势强度)
        df[f'{prefix}_ema_slope'] = df['ema_fast'].rolling(window=10).apply(
            lambda x: self._calc_slope(x, 10), raw=False
        )
        df[f'{prefix}_ma_slope'] = df['ma_slow'].rolling(window=10).apply(
            lambda x: self._calc_slope(x, 10), raw=False
        )

        # 趋势持续时长 (当前趋势已持续多少根K线)
        df[f'{prefix}_trend_duration'] = self._calc_trend_duration(df['trend_direction'])

        return df

    @staticmethod
    def _calc_trend_duration(trend_series: pd.Series) -> pd.Series:
        """计算当前趋势持续时长"""
        duration = []
        count = 0
        current = 0
        for t in trend_series:
            if pd.isna(t):
                duration.append(np.nan)
                continue
            if t == current and t != 0:
                count += 1
            else:
                count = 1 if t != 0 else 0
                current = t
            duration.append(count)
        return pd.Series(duration, index=trend_series.index)

    @staticmethod
    def _calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
        """计算RSI相对强弱指标"""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
        rs = avg_gain / (avg_loss + 1e-9)
        return 100 - (100 / (1 + rs))

    def _add_volatility_features(self, df: pd.DataFrame, prefix: str) -> pd.DataFrame:
        """添加波动率/形态类特征"""
        df = df.copy()

        # ATR (真实波幅)
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df[f'{prefix}_atr'] = tr.rolling(window=14).mean()
        df[f'{prefix}_atr_ratio'] = df[f'{prefix}_atr'] / df['close']

        # K线实体比例
        df[f'{prefix}_body_pct'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-9)

        # 上下影线比例
        upper_shadow = df['high'] - df[['close', 'open']].max(axis=1)
        lower_shadow = df[['close', 'open']].min(axis=1) - df['low']
        df[f'{prefix}_upper_shadow_pct'] = upper_shadow / (df['high'] - df['low'] + 1e-9)
        df[f'{prefix}_lower_shadow_pct'] = lower_shadow / (df['high'] - df['low'] + 1e-9)

        # 最近N根阳线比例
        df[f'{prefix}_bullish_ratio_5'] = (df['close'] > df['open']).rolling(5).mean()
        df[f'{prefix}_bullish_ratio_10'] = (df['close'] > df['open']).rolling(10).mean()

        # 成交量变化（对数变换，解决成交量随时间增长的非平稳性问题）
        volume_ma_5 = df['volume'].rolling(5).mean()
        df[f'{prefix}_volume_ma_5'] = np.log1p(volume_ma_5)
        df[f'{prefix}_volume_ratio'] = df['volume'] / (volume_ma_5 + 1e-9)

        # 波动率变化
        df[f'{prefix}_volatility_5'] = df['close'].rolling(5).std() / df['close']
        df[f'{prefix}_volatility_10'] = df['close'].rolling(10).std() / df['close']

        # RSI 相对强弱
        df[f'{prefix}_rsi'] = self._calculate_rsi(df['close'], 14)
        df[f'{prefix}_rsi_5'] = self._calculate_rsi(df['close'], 5)

        # MACD
        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        df[f'{prefix}_macd'] = ema12 - ema26
        df[f'{prefix}_macd_signal'] = df[f'{prefix}_macd'].ewm(span=9, adjust=False).mean()
        df[f'{prefix}_macd_hist'] = df[f'{prefix}_macd'] - df[f'{prefix}_macd_signal']

        # 布林带 (20周期, 2倍标准差)
        bb_ma = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df[f'{prefix}_bb_upper'] = bb_ma + 2 * bb_std
        df[f'{prefix}_bb_lower'] = bb_ma - 2 * bb_std
        df[f'{prefix}_bb_position'] = (df['close'] - df[f'{prefix}_bb_lower']) / (df[f'{prefix}_bb_upper'] - df[f'{prefix}_bb_lower'] + 1e-9)
        df[f'{prefix}_bb_width'] = (df[f'{prefix}_bb_upper'] - df[f'{prefix}_bb_lower']) / bb_ma

        return df

    def build_features(self,
                       weekly_df: pd.DataFrame,
                       daily_df: pd.DataFrame,
                       h4_df: pd.DataFrame,
                       base_timeframe: str = 'h4') -> pd.DataFrame:
        """
        构建完整的特征矩阵

        Args:
            weekly_df, daily_df, h4_df: 各周期原始数据
            base_timeframe: 主轴周期 ('h4' 或 'daily')

        Returns:
            DataFrame with features aligned to base timeframe timestamps
        """
        if base_timeframe == 'daily':
            return self._build_features_daily(weekly_df, daily_df, h4_df)
        return self._build_features_h4(weekly_df, daily_df, h4_df)

    def _build_features_h4(self,
                           weekly_df: pd.DataFrame,
                           daily_df: pd.DataFrame,
                           h4_df: pd.DataFrame) -> pd.DataFrame:
        """以4H为主轴构建特征（原始版本）"""
        # 1. 基础指标
        w, d, h = self.prepare_all_timeframes(weekly_df, daily_df, h4_df)

        # 2. 为各周期添加趋势和波动特征
        w = self._add_trend_features(w, 'w')
        w = self._add_volatility_features(w, 'w')

        d = self._add_trend_features(d, 'd')
        d = self._add_volatility_features(d, 'd')

        h = self._add_trend_features(h, 'h4')
        h = self._add_volatility_features(h, 'h4')

        # 3. 对齐更高周期到4H
        w_cols = [c for c in w.columns if c.startswith('w_') or c in ['trend_direction', 'ema_fast', 'ma_slow']]
        d_cols = [c for c in d.columns if c.startswith('d_') or c in ['trend_direction', 'ema_fast', 'ma_slow']]

        w_aligned = self._align_higher_tf(h, w, w_cols, prefix='w')
        d_aligned = self._align_higher_tf(h, d, d_cols, prefix='d')

        # 4. 合并所有特征
        feature_cols = [c for c in h.columns if c.startswith('h4_') or c in [
            'close', 'volume', 'trend_direction', 'ema_fast', 'ma_slow',
            'price_to_ema_pct', 'ema_ma_ratio', 'ema_ma_spread'
        ]]
        base = h[['timestamp'] + feature_cols].copy()

        features = pd.concat([base.reset_index(drop=True),
                              w_aligned.reset_index(drop=True),
                              d_aligned.reset_index(drop=True)], axis=1)

        # 5. 添加跨周期交互特征
        features = self._add_interaction_features(features)

        # 6. 清理无穷值和缺失值
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.ffill().dropna()

        return features.reset_index(drop=True)

    def _build_features_daily(self,
                              weekly_df: pd.DataFrame,
                              daily_df: pd.DataFrame,
                              h4_df: pd.DataFrame) -> pd.DataFrame:
        """
        以日线为主轴构建特征
        周线对齐到日线，4H聚合后对齐到日线
        """
        # 1. 基础指标
        w, d, h = self.prepare_all_timeframes(weekly_df, daily_df, h4_df)

        # 2. 为各周期添加趋势和波动特征
        w = self._add_trend_features(w, 'w')
        w = self._add_volatility_features(w, 'w')

        d = self._add_trend_features(d, 'd')
        d = self._add_volatility_features(d, 'd')

        h = self._add_trend_features(h, 'h4')
        h = self._add_volatility_features(h, 'h4')

        # 3. 4H数据聚合到日线（取每日最后一个4H的状态 + 日内统计）
        h4_daily = self._aggregate_h4_to_daily(h)

        # 4. 对齐周线到日线
        w_cols = [c for c in w.columns if c.startswith('w_') or c in ['trend_direction', 'ema_fast', 'ma_slow']]
        w_aligned = self._align_higher_tf(d, w, w_cols, prefix='w')

        # 5. 合并所有特征
        d_feature_cols = [c for c in d.columns if c.startswith('d_') or c in [
            'close', 'volume', 'trend_direction', 'ema_fast', 'ma_slow',
            'price_to_ema_pct', 'ema_ma_ratio', 'ema_ma_spread'
        ]]
        base = d[['timestamp'] + d_feature_cols].copy()

        # 避免重复的timestamp列
        h4_daily_merge = h4_daily.drop(columns=['timestamp']) if 'timestamp' in h4_daily.columns else h4_daily

        features = pd.concat([base.reset_index(drop=True),
                              w_aligned.reset_index(drop=True),
                              h4_daily_merge.reset_index(drop=True)], axis=1)

        # 6. 添加跨周期交互特征（日线版本）
        features = self._add_interaction_features_daily(features)

        # 7. 清理
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.ffill().dropna()

        return features.reset_index(drop=True)

    def _aggregate_h4_to_daily(self, h4_df: pd.DataFrame) -> pd.DataFrame:
        """
        将4H特征聚合到日线级别
        取每日最后一根4H的趋势状态 + 日内波动统计
        """
        h4 = h4_df.copy()
        h4['date'] = h4['timestamp'].dt.date

        agg = h4.groupby('date').agg({
            'trend_direction': 'last',
            'ema_fast': 'last',
            'ma_slow': 'last',
            'close': 'last',
            'high': 'max',
            'low': 'min',
            'volume': 'sum',
            'h4_atr': 'mean',
            'h4_atr_ratio': 'mean',
            'h4_body_pct': 'mean',
            'h4_bullish_ratio_5': 'last',
            'h4_volume_ratio': 'mean',
            'h4_volatility_5': 'mean',
        }).reset_index()

        agg['date'] = pd.to_datetime(agg['date'])
        agg = agg.rename(columns={
            'trend_direction': 'h4_trend_direction',
            'ema_fast': 'h4_ema_fast',
            'ma_slow': 'h4_ma_slow',
            'close': 'h4_close',
            'high': 'h4_high',
            'low': 'h4_low',
            'volume': 'h4_volume',
            'atr': 'h4_atr',
            'atr_ratio': 'h4_atr_ratio',
        })

        # 重命名timestamp以便对齐
        agg = agg.rename(columns={'date': 'timestamp'})

        # 计算4H相对日线的位置
        agg['h4_price_to_daily'] = (agg['h4_close'] - agg['h4_ema_fast']) / agg['h4_ema_fast']

        # 日内波动率
        agg['h4_daily_range'] = (agg['h4_high'] - agg['h4_low']) / agg['h4_close']

        # 只保留需要合并的列
        keep_cols = [c for c in agg.columns if c.startswith('h4_')]
        return agg[['timestamp'] + keep_cols]

    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加跨周期交互特征"""
        df = df.copy()

        # 多周期趋势一致性
        h4_trend = df['trend_direction'] if 'trend_direction' in df.columns else pd.Series(0, index=df.index)
        d_trend = df['w_trend_direction'] if 'w_trend_direction' in df.columns else pd.Series(0, index=df.index)
        w_trend = df['d_trend_direction'] if 'd_trend_direction' in df.columns else pd.Series(0, index=df.index)

        df['trend_alignment'] = (h4_trend == d_trend).astype(int) * (d_trend == w_trend).astype(int)
        df['all_long'] = ((h4_trend == 1) & (d_trend == 1) & (w_trend == 1)).astype(int)
        df['all_short'] = ((h4_trend == -1) & (d_trend == -1) & (w_trend == -1)).astype(int)

        # 大周期支撑/压力距离（周线EMA）
        if 'w_ema_fast' in df.columns:
            df['w_ema_distance'] = (df['close'] - df['w_ema_fast']) / df['w_ema_fast']

        # 价格与多周期EMA的相对位置综合得分
        ema_distances = []
        if 'h4_price_to_ema' in df.columns:
            ema_distances.append(df['h4_price_to_ema'])
        if 'w_price_to_ema' in df.columns:
            ema_distances.append(df['w_price_to_ema'])
        if 'd_price_to_ema' in df.columns:
            ema_distances.append(df['d_price_to_ema'])

        if len(ema_distances) >= 2:
            df['avg_ema_distance'] = pd.concat(ema_distances, axis=1).mean(axis=1)

        # 波动率对比 (4H vs 日线)
        if 'h4_atr_ratio' in df.columns and 'd_atr_ratio' in df.columns:
            df['volatility_ratio_h4_d'] = df['h4_atr_ratio'] / (df['d_atr_ratio'] + 1e-9)

        return df

    def _add_interaction_features_daily(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加跨周期交互特征（日线版本）"""
        df = df.copy()

        # 多周期趋势一致性
        daily_trend = df['trend_direction'] if 'trend_direction' in df.columns else pd.Series(0, index=df.index)
        w_trend = df['w_trend_direction'] if 'w_trend_direction' in df.columns else pd.Series(0, index=df.index)
        h4_trend = df['h4_trend_direction'] if 'h4_trend_direction' in df.columns else pd.Series(0, index=df.index)

        df['trend_alignment'] = (daily_trend == h4_trend).astype(int) * (daily_trend == w_trend).astype(int)
        df['all_long'] = ((daily_trend == 1) & (h4_trend == 1) & (w_trend == 1)).astype(int)
        df['all_short'] = ((daily_trend == -1) & (h4_trend == -1) & (w_trend == -1)).astype(int)

        # 大周期支撑/压力距离（周线EMA）
        if 'w_ema_fast' in df.columns:
            df['w_ema_distance'] = (df['close'] - df['w_ema_fast']) / df['w_ema_fast']

        # 价格与多周期EMA的相对位置综合得分
        ema_distances = []
        if 'd_price_to_ema' in df.columns:
            ema_distances.append(df['d_price_to_ema'])
        if 'w_price_to_ema' in df.columns:
            ema_distances.append(df['w_price_to_ema'])

        if len(ema_distances) >= 2:
            df['avg_ema_distance'] = pd.concat(ema_distances, axis=1).mean(axis=1)

        # 波动率对比 (日线 vs 周线)
        if 'd_atr_ratio' in df.columns and 'w_atr_ratio' in df.columns:
            df['volatility_ratio_d_w'] = df['d_atr_ratio'] / (df['w_atr_ratio'] + 1e-9)

        return df

    @staticmethod
    def generate_labels(h4_df: pd.DataFrame,
                        forward_bars: int = 8,
                        take_profit_pct: float = 0.02,
                        stop_loss_pct: float = 0.02,
                        trailing_activation: float = 0.01,
                        trailing_stop_pct: float = 0.03,
                        use_trailing_stop: bool = True,
                        base_timeframe: str = 'h4') -> pd.DataFrame:
        """
        生成分类标签

        当 use_trailing_stop=True 时，逐根 K 线模拟回测的 check_exit() 逻辑：
          1. 固定止损（优先）
          2. 固定止盈
          3. 移动止盈：浮盈 >= trailing_activation 后，从极端价回撤 >= trailing_stop_pct 触发
        只有"先触及止盈"的样本才标记为 1。

        当 use_trailing_stop=False 时，使用原来的向量化极值检查（向后兼容）。

        Args:
            h4_df: 价格数据 (可以是4H、1H或日线)
            forward_bars: 未来观察窗口
            take_profit_pct: 固定止盈百分比
            stop_loss_pct: 固定止损百分比（回测 check_exit 中的 stop_loss_pct）
            trailing_activation: 移动止盈激活阈值
            trailing_stop_pct: 移动止盈回撤百分比
            use_trailing_stop: 是否模拟移动止盈逻辑
            base_timeframe: 主轴周期 ('1h' / 'h4' / 'daily')

        Returns:
            DataFrame with 'label_long' and 'label_short' columns
        """
        df = h4_df.copy()
        n = len(df)

        labels_long = np.zeros(n)
        labels_short = np.zeros(n)

        if not use_trailing_stop:
            # 向后兼容：基于未来窗口极值的简单标签
            # 这里用 stop_loss_pct 作为原 max_drawdown_pct 的语义
            for i in range(n - forward_bars):
                entry_price = df['close'].iloc[i]
                future = df.iloc[i + 1:i + 1 + forward_bars]

                max_high = future['high'].max()
                min_low = future['low'].min()

                long_profit = (max_high - entry_price) / entry_price
                long_drawdown = (entry_price - min_low) / entry_price
                if long_profit >= take_profit_pct and long_drawdown <= stop_loss_pct:
                    labels_long[i] = 1

                short_profit = (entry_price - min_low) / entry_price
                short_drawdown = (max_high - entry_price) / entry_price
                if short_profit >= take_profit_pct and short_drawdown <= stop_loss_pct:
                    labels_short[i] = 1
        else:
            # 完全模拟回测 exit 逻辑：SL -> TP -> trailing stop
            prices = df['close'].values
            highs = df['high'].values
            lows = df['low'].values

            for i in range(n - forward_bars):
                entry_price = prices[i]
                if entry_price <= 0:
                    continue

                # 多头模拟
                max_profit_pct_long = 0.0
                label_long = 0
                for j in range(i + 1, min(i + 1 + forward_bars, n)):
                    high = highs[j]
                    low = lows[j]
                    close = prices[j]

                    # 1. 固定止损优先
                    if (entry_price - low) / entry_price >= stop_loss_pct:
                        break

                    # 2. 固定止盈
                    if (high - entry_price) / entry_price >= take_profit_pct:
                        label_long = 1
                        break

                    # 3. 移动止盈
                    profit_pct = (high - entry_price) / entry_price
                    if profit_pct > max_profit_pct_long:
                        max_profit_pct_long = profit_pct

                    if max_profit_pct_long >= trailing_activation:
                        current_profit = (close - entry_price) / entry_price
                        if max_profit_pct_long - current_profit >= trailing_stop_pct:
                            break
                labels_long[i] = label_long

                # 空头模拟
                max_profit_pct_short = 0.0
                label_short = 0
                for j in range(i + 1, min(i + 1 + forward_bars, n)):
                    high = highs[j]
                    low = lows[j]
                    close = prices[j]

                    # 1. 固定止损优先
                    if (high - entry_price) / entry_price >= stop_loss_pct:
                        break

                    # 2. 固定止盈
                    if (entry_price - low) / entry_price >= take_profit_pct:
                        label_short = 1
                        break

                    # 3. 移动止盈
                    profit_pct = (entry_price - low) / entry_price
                    if profit_pct > max_profit_pct_short:
                        max_profit_pct_short = profit_pct

                    if max_profit_pct_short >= trailing_activation:
                        current_profit = (entry_price - close) / entry_price
                        if max_profit_pct_short - current_profit >= trailing_stop_pct:
                            break
                labels_short[i] = label_short

        df['label_long'] = labels_long
        df['label_short'] = labels_short

        return df
