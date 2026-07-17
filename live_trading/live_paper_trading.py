"""
实盘交易信号机器人 (OKX python-okx SDK)

使用欧易官方 Python SDK，支持模拟盘/实盘自动交易。

用法:
    # 干跑模式（拉数据、出信号、不下单）
    python live_paper_trading.py --proxy http://127.0.0.1:7892 --dry-run

    # 模拟盘自动交易（从 .env 读取 API 凭证）
    python live_paper_trading.py --proxy http://127.0.0.1:7892 --live

    # 每小时循环
    python live_paper_trading.py --loop --proxy http://127.0.0.1:7892 --live

.env 文件示例:
    OKX_API_KEY=你的Key
    OKX_SECRET=你的Secret
    OKX_PASSPHRASE=你的Passphrase
    OKX_PROXY=http://127.0.0.1:7892  # 不需要代理可省略
"""
import os
import sys
import json
import pickle
import time
import argparse
import threading
import asyncio
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from dotenv import load_dotenv

try:
    import httpx
    _HAS_HTTPX = True
except ImportError:
    _HAS_HTTPX = False

try:
    from okx.websocket.WsPublicAsync import WsPublicAsync
    WEBSOCKET_AVAILABLE = True
except ImportError:
    WEBSOCKET_AVAILABLE = False

from okx.MarketData import MarketAPI
from okx.Account import AccountAPI
from okx.Trade import TradeAPI
from core.trailing_stop import TrailingStopEngine
from core.market_regime import detect_market_regime, calculate_dynamic_grid_range
from core.grid_trader import GridTrader
from core.trade_recorder import TradeRecorder
from core.indicators import (
    add_indicators,
    calculate_atr,
    compute_atr_stop_pct,
    evaluate_trend_structure,
    check_ema_pullback,
)
from exchange.okx_private_ws import OKXPrivateWSFeed
from config import RISK_CONFIG as RC, GRID_CONFIG, OKX_INST_ID, DATA_PREFIX, ASSET
from core.paths import MODEL_DIR, STATE_FILE, GRID_STATE_FILE, TRADE_HISTORY_FILE

# 从项目根目录的 .env 文件加载环境变量
load_dotenv()

# 配置 ---------------------------------------------------------------------
INST_ID = OKX_INST_ID
BASE_TF = '1H'
MAX_POS_PCT = RC['max_position_pct']
LEVERAGE = RC['leverage']
STOP_LOSS_PCT = RC['stop_loss_pct']
TAKE_PROFIT_PCT = RC.get('take_profit_pct', 0.02)
TRAILING_ACTIVATION = RC['trailing_activation']
TRAILING_STOP_PCT = RC['trailing_stop_pct']
POS_MODE = RC.get('pos_mode', 'auto')
TREND_ADX_THRESHOLD = RC.get('trend_adx_threshold', 25.0)
TREND_PROB_THRESHOLD = RC.get('trend_prob_threshold', 0.85)
REVERSE_CLOSE_PROB_THRESHOLD = RC.get('reverse_close_prob_threshold', 0.90)
MIN_HOLD_MINUTES = RC.get('min_hold_minutes', 30)
EMA_FILTER_ENABLED = RC.get('ema_filter_enabled', True)
EMA_FILTER_PCT = RC.get('ema_filter_pct', 0.0)  # 'auto' | 'net_mode' | 'long_short_mode'
PROB_THRESHOLD = 0.65
DRY_RUN_DEFAULT = True
MAX_POSITION_USDT: Optional[float] = None  # 单笔最大仓位名义价值（由命令行设置）
MIN_BALANCE = 50.0  # 账户最小可用余额

# 模型选择（由命令行设置，默认 lr/1h 保持向后兼容）
MODEL_PREFIX: str = 'lr'
MODEL_SUFFIX: str = '1h'

# 网格交易全局状态
_grid_trader: Optional[GridTrader] = None
_current_regime: str = 'trending'
_grid_lock = threading.Lock()

# WebSocket 实时价格共享状态（线程安全）
_ws_price_state = {
    'latest_price': None,
    'latest_candle': None,
    'last_update_ts': None,
    'connected': False,
}
_ws_lock = threading.Lock()
_state_lock = threading.Lock()

# OKX 账户持仓模式：'net_mode'（单向）或 'long_short_mode'（双向）
_account_pos_mode: Optional[str] = None

# 交易记录器（全局单例）
_trade_recorder: Optional[TradeRecorder] = None

# Dashboard 共享数据（线程安全）
_dashboard_data: Dict = {
    'price': None,
    'candle': None,
    'position': None,
    'trailing_state': None,
    'trades': [],
    'ws_connected': False,
    'last_update': None,
    'errors': [],
}
_dashboard_lock = threading.Lock()

def _update_dashboard(**kwargs):
    """线程安全地更新 dashboard 数据"""
    with _dashboard_lock:
        _dashboard_data.update(kwargs)
        _dashboard_data['last_update'] = datetime.now().isoformat()

def _record_trade(side: str, price: float, lots: int, prob: float):
    """记录开单/平仓到 dashboard"""
    with _dashboard_lock:
        _dashboard_data['trades'].append({
            'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'side': side,
            'price': float(price),
            'lots': int(lots),
            'prob': float(prob),
        })
        # 只保留最近 50 条
        if len(_dashboard_data['trades']) > 50:
            _dashboard_data['trades'] = _dashboard_data['trades'][-50:]

def _record_error(msg: str):
    """记录错误到 dashboard"""
    with _dashboard_lock:
        _dashboard_data['errors'].append({
            'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'msg': str(msg),
        })
        if len(_dashboard_data['errors']) > 20:
            _dashboard_data['errors'] = _dashboard_data['errors'][-20:]


# 工具函数 -----------------------------------------------------------------
def parse_okx_candles(data: List[List]) -> pd.DataFrame:
    """解析 OKX K线数据为 DataFrame"""
    if not data:
        return pd.DataFrame()
    df = pd.DataFrame(data, columns=['ts', 'o', 'h', 'l', 'c', 'vol', '_1', '_2', '_3'])
    df['timestamp'] = pd.to_datetime(df['ts'].astype(float), unit='ms')
    df[['open', 'high', 'low', 'close', 'volume']] = df[['o', 'h', 'l', 'c', 'vol']].astype(float)
    return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]


def fetch_okx_candles(market: MarketAPI, bar: str, limit: int = 100) -> pd.DataFrame:
    """通过 OKX 官方 SDK 获取 K线（使用 history 接口，只返回已收盘 K 线）"""
    resp = market.get_history_candlesticks(instId=INST_ID, bar=bar, limit=str(limit))
    if resp.get('code') != '0':
        raise Exception(f"OKX API error: {resp}")
    return parse_okx_candles(resp.get('data', []))


# 数据管理 -----------------------------------------------------------------
def update_local_data(market: MarketAPI, offline: bool = False):
    if offline:
        print("[数据] 离线模式：仅读取本地CSV...")
    else:
        print("[数据] 正在从OKX获取最新行情...")

    configs = [
        {'bar': '1W', 'csv': f'{DATA_PREFIX}_weekly.csv'},
        {'bar': '1D', 'csv': f'{DATA_PREFIX}_daily.csv'},
        {'bar': '4H', 'csv': f'{DATA_PREFIX}_4h.csv'},
        {'bar': '1H', 'csv': f'{DATA_PREFIX}_1h.csv'},
    ]

    results = {}
    for cfg in configs:
        bar, csv_path = cfg['bar'], cfg['csv']
        if not os.path.exists(csv_path):
            print(f"[数据] 致命错误：找不到 {csv_path}")
            sys.exit(1)

        df_local = pd.read_csv(csv_path, parse_dates=['timestamp'])

        if not offline and market:
            try:
                df_new = fetch_okx_candles(market, bar, limit=100)
                if len(df_new) > 0:
                    local_latest = df_local['timestamp'].max()
                    new_latest = df_new['timestamp'].max()
                    df_combined = pd.concat([df_local, df_new]).drop_duplicates('timestamp', keep='last')
                    df_combined = df_combined.sort_values('timestamp').reset_index(drop=True)
                    df_combined.to_csv(csv_path, index=False)
                    results[bar] = df_combined
                    added = len(df_combined) - len(df_local)
                    print(f"[数据] {bar}: {len(df_combined)} 行 (已更新，新增 {added} 行 | 本地最新: {local_latest} | OKX最新: {new_latest})")
                else:
                    results[bar] = df_local
                    print(f"[数据] {bar}: {len(df_local)} 行 (无更新)")
            except Exception as e:
                print(f"[数据] {bar} 获取失败: {e}，使用本地数据")
                results[bar] = df_local
        else:
            results[bar] = df_local
            print(f"[数据] {bar}: {len(df_local)} 行 (离线)")

    return results['1W'], results['1D'], results['4H'], results['1H']


# 特征与预测 ---------------------------------------------------------------
def load_model_and_features(name: str, suffix: str = '1h', prefix: str = 'lr'):
    model_path = os.path.join(MODEL_DIR, f'{prefix}_{name.lower()}_{suffix}_model.pkl')
    feat_path = os.path.join(MODEL_DIR, f'feature_names_{name.lower()}_{suffix}.json')
    if not os.path.exists(model_path):
        print(f"[致命错误] 找不到模型: {model_path}"); sys.exit(1)
    if not os.path.exists(feat_path):
        print(f"[致命错误] 找不到特征名: {feat_path}"); sys.exit(1)

    with open(model_path, 'rb') as f:
        artifact = pickle.load(f)
    with open(feat_path, 'r', encoding='utf-8') as f:
        feature_names = json.load(f)
    return artifact, feature_names


def build_latest_features(weekly_df, daily_df, h4_df, h1_df):
    from core.features import FeatureEngineer
    from config import STRATEGY_PARAMS
    engineer = FeatureEngineer(
        ema_period=STRATEGY_PARAMS['ema_fast_period'],
        ma_period=STRATEGY_PARAMS['ma_slow_period']
    )
    features = engineer.build_features(weekly_df, daily_df, h1_df, base_timeframe='1h')
    prices = h1_df[['timestamp', 'high', 'low', 'open']].copy()
    features = features.merge(prices, on='timestamp', how='left')
    return features.iloc[-1]


def predict_probabilities(row, long_artifact, long_features, short_artifact, short_features):
    def get_input(row, names):
        vals = []
        for col in names:
            vals.append(float(row[col]) if col in row.index else 0.0)
        return np.array(vals).reshape(1, -1)

    X_long = get_input(row, long_features)
    if isinstance(long_artifact, dict):
        X_long = long_artifact['scaler'].transform(X_long)
        long_prob = float(long_artifact['model'].predict_proba(X_long)[0, 1])
    else:
        long_prob = float(long_artifact.predict_proba(X_long)[0, 1])

    X_short = get_input(row, short_features)
    if isinstance(short_artifact, dict):
        X_short = short_artifact['scaler'].transform(X_short)
        short_prob = float(short_artifact['model'].predict_proba(X_short)[0, 1])
    else:
        short_prob = float(short_artifact.predict_proba(X_short)[0, 1])

    return long_prob, short_prob


# 状态管理 -----------------------------------------------------------------
def load_state() -> Dict:
    """加载交易状态（移动止盈追踪）"""
    with _state_lock:
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                pass
    return {}


def save_state(state: Dict):
    """保存交易状态"""
    with _state_lock:
        with open(STATE_FILE, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=2)


def clear_state():
    """清除交易状态"""
    with _state_lock:
        if os.path.exists(STATE_FILE):
            os.remove(STATE_FILE)


def get_position_side(pos: Dict) -> str:
    """
    判断 OKX 持仓方向。
    双向持仓模式下 posSide 字段才可靠（'long'/'short'），pos 字段可能始终为正；
    单向持仓模式下 pos 正负表示方向，作为降级兼容。
    """
    pos_side = (pos.get('posSide') or '').lower()
    if pos_side in ('long', 'short'):
        return pos_side
    return 'long' if float(pos.get('pos', 0)) > 0 else 'short'


def is_long_position(pos: Dict) -> bool:
    return get_position_side(pos) == 'long'


def ensure_grid_active(trade: Optional[TradeAPI], current_price: float, dry_run: bool = True,
                       h1_df: Optional[pd.DataFrame] = None, current_capital: Optional[float] = None):
    """确保网格交易器处于活跃状态，不存在则创建或加载"""
    global _grid_trader
    with _grid_lock:
        if _grid_trader is None:
            # 尝试加载已有网格状态
            if os.path.exists(GRID_STATE_FILE):
                print("[网格] 加载已有网格状态...")
                _grid_trader = GridTrader.load_state(GRID_STATE_FILE)
                if _grid_trader:
                    _grid_trader.trade_recorder = _trade_recorder
                    print(f"[网格] 已恢复网格 | ID:{_grid_trader.grid_id}")

        if _grid_trader is None or not _grid_trader.is_active():
            range_pct = GRID_CONFIG.get('range_pct', 0.02)
            if GRID_CONFIG.get('use_dynamic_range', False) and h1_df is not None and len(h1_df) > 0:
                required = max(GRID_CONFIG.get('range_atr_period', 14), 20) + GRID_CONFIG.get('range_atr_lookback', 50)
                if len(h1_df) >= required:
                    range_pct = calculate_dynamic_grid_range(h1_df, GRID_CONFIG)
                    print(f"[网格] 动态区间: ±{range_pct:.2%} (基准 {GRID_CONFIG.get('range_pct', 0.02):.2%})")

            # 确定网格最大保证金：固定值与资金百分比取更严格者
            max_margin_usdt = GRID_CONFIG.get('grid_max_margin_usdt')
            if current_capital is not None:
                pct_limit = current_capital * GRID_CONFIG.get('grid_max_margin_pct', 1.0)
                if max_margin_usdt is None:
                    max_margin_usdt = pct_limit
                else:
                    max_margin_usdt = min(max_margin_usdt, pct_limit)
            elif max_margin_usdt is None:
                max_margin_usdt = RC['initial_capital'] * GRID_CONFIG.get('grid_max_margin_pct', 1.0)

            upper = current_price * (1 + range_pct)
            lower = current_price * (1 - range_pct)
            _grid_trader = GridTrader(
                upper_price=upper,
                lower_price=lower,
                grid_count=GRID_CONFIG.get('grid_count', 5),
                lots_per_grid=GRID_CONFIG.get('lots_per_grid', 1),
                mode='paper' if dry_run else 'live',
                breakout_stop_pct=GRID_CONFIG.get('breakout_stop_pct', 0.01),
                max_holding_hours=GRID_CONFIG.get('max_holding_hours', 24),
                inst_id=INST_ID,
                contract_size=RC['contract_size'],
                td_mode=RC['td_mode'],
                leverage=GRID_CONFIG.get('grid_leverage', RC['leverage']),
                max_margin_usdt=max_margin_usdt,
                max_net_lots=GRID_CONFIG.get('grid_max_net_lots'),
                current_price=current_price,
                pos_mode=_account_pos_mode or 'long_short_mode',
                trade_recorder=_trade_recorder,
            )
            _grid_trader.initialize_orders(trade, current_price)
            if _grid_trader.lots_per_grid <= 0:
                print("[网格-资金] 当前资金不足以创建网格，跳过网格模式")
                _grid_trader = None
                return
        else:
            # 已有活跃网格，检查是否需要重建（价格漂移出区间中心过多）
            center = (_grid_trader.upper_price + _grid_trader.lower_price) / 2
            drift = abs(current_price - center) / center
            if drift > 0.01:  # 偏离中心 1% 以上则重建
                print(f"[网格] 价格偏离网格中心 {drift:.2%}，重建网格")
                _grid_trader.close_all(trade if not dry_run else None, close_position=False)
                _grid_trader = None
                ensure_grid_active(trade, current_price, dry_run, h1_df, current_capital)


def save_grid_state():
    """保存网格状态"""
    with _grid_lock:
        if _grid_trader:
            _grid_trader.save_state(GRID_STATE_FILE)


def clear_grid_state():
    """清除网格状态"""
    with _grid_lock:
        if _grid_trader:
            _grid_trader.close_all()
            _grid_trader = None
        if os.path.exists(GRID_STATE_FILE):
            os.remove(GRID_STATE_FILE)


# 全局止盈引擎实例（由 main 函数初始化）
_trailing_engine: Optional[TrailingStopEngine] = None

# 全局私有 WebSocket（由 main 初始化）
_private_ws_feed: Optional[OKXPrivateWSFeed] = None


def set_trailing_engine(mode: str, config: Optional[Dict] = None):
    """设置全局止盈引擎模式"""
    global _trailing_engine
    _trailing_engine = TrailingStopEngine(mode=mode, config=config)
    print(f"[止盈引擎] 模式: {mode}, 配置: {config or 'default'}")


def _on_order_fill(summary: Dict, fills: List[Dict]):
    """
    私有 WebSocket orders 频道成交回调。
    用 OKX 实际成交价、手续费、pnl 修正 trade_history.csv，保证与模拟盘一致。
    """
    global _trade_recorder
    if not _trade_recorder:
        return

    ord_id = summary.get('ordId')
    avg_px = summary.get('avgPx')
    fee = summary.get('fee')
    pnl = summary.get('pnl')

    if not ord_id or avg_px is None:
        return

    state = load_state()
    open_order_id = state.get('order_id') if state else None
    close_order_id = state.get('close_order_id') if state else None
    trade_id = state.get('trade_id') if state else None

    # 1) 开仓成交：更新实际开仓价
    if ord_id == open_order_id and trade_id:
        _trade_recorder.update_open_fill(
            trade_id=trade_id,
            avg_px=avg_px,
            fee=fee,
            open_order_id=ord_id,
        )
        # 同步 state 中的入场价，保证移动止盈基于真实成本
        state['entry_price'] = avg_px
        save_state(state)
        return

    # 2) 平仓成交：用实际成交均价、手续费、pnl 记录平仓
    if ord_id == close_order_id and trade_id:
        close_reason = state.get('close_reason', 'trend + ws_fill')
        _trade_recorder.record_close_fill(
            trade_id=trade_id,
            close_price=avg_px,
            close_reason=close_reason,
            pnl=pnl,
            fee=fee,
            close_order_id=ord_id,
        )
        # 标记已由 WebSocket 记录，避免 REST 兜底重复覆盖
        state['ws_close_recorded'] = True
        save_state(state)
        return

    # 3) 兜底：未匹配到 state 中的订单ID（如程序重启、网格单等），
    #    尝试按方向查找最近的趋势记录并补充实际成交价。
    side = summary.get('side', '')
    pos_side = summary.get('posSide', '')
    direction = pos_side if pos_side in ('long', 'short') else ('long' if side == 'buy' else 'short')

    open_trade = _trade_recorder.find_open_trade(strategy='trend', direction=direction)
    if open_trade and not open_trade.get('open_order_id'):
        _trade_recorder.update_open_fill(
            trade_id=open_trade.get('trade_id'),
            avg_px=avg_px,
            fee=fee,
            open_order_id=ord_id,
        )
        return

    # 若该订单是平仓且未匹配，尝试更新最近已平仓记录的 close_price/fee/pnl
    recent = _trade_recorder.get_recent_trades(limit=20)
    for row in reversed(recent):
        if (row.get('strategy') == 'trend' and
                row.get('direction') == direction and
                row.get('status') == 'closed' and
                not row.get('close_order_id')):
            _trade_recorder.record_close_fill(
                trade_id=row.get('trade_id'),
                close_price=avg_px,
                close_reason=row.get('close_reason', 'trend + ws_fill'),
                pnl=pnl,
                fee=fee,
                close_order_id=ord_id,
            )
            return


def check_trailing_stop(
    trade: TradeAPI,
    position: Optional[Dict],
    current_price: float,
    dry_run: bool = True,
    candle: Optional[Dict] = None
) -> bool:
    """
    检查并执行止盈/止损（与回测共用同一套引擎逻辑）
    Returns: True 表示已触发平仓（或减仓后无剩余仓位），False 表示持仓中
    """
    global _trailing_engine
    if _trailing_engine is None:
        _trailing_engine = TrailingStopEngine('basic')

    if not position:
        # 如果之前有趋势仓位但现在没有了，可能是固定止盈/止损已触发
        state = load_state()
        trade_id = state.get('trade_id') if state else None
        if _trade_recorder:
            if not trade_id:
                # 尝试查找最近的未平仓趋势记录
                open_trade = _trade_recorder.find_open_trade(strategy='trend')
                if open_trade:
                    trade_id = open_trade.get('trade_id')
            if trade_id:
                _trade_recorder.record_close(trade_id, current_price, 'trend + fixed_sl_or_tp')
        clear_state()
        return False

    state = load_state()
    if not state:
        return False

    pos_amt = abs(float(position.get('pos', 0)))
    pos_side = get_position_side(position)
    avg_px = float(position.get('avgPx', 0))

    if pos_amt == 0 or avg_px == 0:
        clear_state()
        return False

    entry_price = state.get('entry_price', 0)
    if entry_price == 0 or abs(avg_px - entry_price) / entry_price > 0.005:
        print(f"[止盈] 持仓非本策略开立，跳过 (avgPx: {avg_px}, state: {entry_price})")
        clear_state()
        return False

    # 构建与回测一致的 position_state
    position_state = {
        'side': pos_side,
        'entry_price': entry_price,
        'size': pos_amt,
        'extreme_price': state.get('extreme_price', entry_price),
        'trailing_activated': state.get('trailing_activated', False),
        'partial_triggered': state.get('partial_triggered', []),
        'entry_bar_index': 0,
        'entry_time': state.get('entry_time', state.get('last_check_time')),
    }

    # 从 candle 获取 high/low，没有则用 current_price
    high = float(candle.get('h', current_price)) if candle else current_price
    low = float(candle.get('l', current_price)) if candle else current_price

    triggered, effective_sl, reason, reduce_ratio = _trailing_engine.check(
        position_state, current_price, high, low, candle=candle
    )

    # 将引擎更新后的状态同步回持久化 state
    state['extreme_price'] = position_state.get('extreme_price', entry_price)
    state['trailing_activated'] = position_state.get('trailing_activated', False)
    state['trailing_step'] = position_state.get('trailing_step')
    state['partial_triggered'] = position_state.get('partial_triggered', [])
    if position_state.get('partial_reduce_ratio'):
        state['partial_reduce_ratio'] = position_state['partial_reduce_ratio']

    # 打印激活/档位信息
    if _trailing_engine.mode == 'step' and state.get('trailing_step'):
        print(f"[止盈] 当前档位: {state['trailing_step']:.0%}, 浮盈: {(current_price - entry_price) / entry_price:.2%}")
    elif _trailing_engine.mode == 'atr' and state.get('trailing_activated'):
        print(f"[止盈] ATR模式已激活, 浮盈: {(current_price - entry_price) / entry_price:.2%}")

    save_state(state)

    if triggered:
        print(f"[止盈] 触发！原因: {reason}, 止损价: {effective_sl:,.2f}, 当前: {current_price:,.2f}")

        # 处理分批止盈减仓
        if reason.startswith('partial_tp_') and reduce_ratio > 0:
            reduce_lots = max(1, int(pos_amt * reduce_ratio))
            if not dry_run and trade:
                reduce_okx_position(trade, position, reduce_lots, dry_run=False)
            else:
                side_label = '做多' if pos_side == 'long' else '做空'
                print(f"[模拟盘] 分批止盈: {side_label} 减仓 {reduce_lots} 张 ({reduce_ratio:.0%})")
            # 减仓后检查是否还有剩余仓位
            remaining_ratio = 1.0 - sum(
                tp['ratio'] for tp in _trailing_engine.config.get('tps', [])
                if f"tp_{tp['profit']}" in state.get('partial_triggered', [])
            )
            if remaining_ratio <= 0.01:
                _cancel_algo_and_clear(state, trade, dry_run)
                return True
            return False

        # 全平
        trade_id = state.get('trade_id')
        if _trade_recorder and not trade_id:
            open_trade = _trade_recorder.find_open_trade(strategy='trend')
            if open_trade:
                trade_id = open_trade.get('trade_id')
        close_reason = f"trend + {reason}"
        _cancel_algo_and_clear(state, trade, dry_run)
        if not dry_run and trade:
            close_okx_position(trade, position, dry_run=False,
                               close_reason=close_reason, trade_id=trade_id,
                               exit_price=current_price)
        else:
            side_label = '做多' if pos_side == 'long' else '做空'
            print(f"[模拟盘] 止盈触发，将平掉{side_label}持仓")
            if _trade_recorder and trade_id:
                _trade_recorder.record_close(trade_id, current_price, close_reason)
        clear_state()
        return True

    return False


def _cancel_algo_and_clear(state: Dict, trade: Optional[TradeAPI], dry_run: bool):
    """取消原止损单和止盈单。优先使用 amend 接口将止盈止损触发价设为0删除，失败则 fallback 到 cancel_algo_order。"""
    sl_algo_id = state.get('attach_algo_id')
    tp_algo_id = state.get('tp_algo_id')
    order_id = state.get('order_id')

    if dry_run or not trade:
        return

    # 方案1: 使用 amend_multiple_orders 将止盈止损触发价设为0（删除）
    if order_id and (sl_algo_id or tp_algo_id):
        try:
            attach_algo_ords = []
            if sl_algo_id:
                attach_algo_ords.append({
                    'attachAlgoId': sl_algo_id,
                    'newSlTriggerPx': '0',
                    'newSlOrdPx': '0',
                })
            if tp_algo_id:
                attach_algo_ords.append({
                    'attachAlgoId': tp_algo_id,
                    'newTpTriggerPx': '0',
                    'newTpOrdPx': '0',
                })

            resp = trade.amend_multiple_orders([
                {
                    'instId': INST_ID,
                    'ordId': order_id,
                    'attachAlgoOrds': attach_algo_ords,
                }
            ])
            if resp.get('code') == '0':
                data = resp.get('data', [{}])[0]
                s_code = data.get('sCode', '0')
                if s_code == '0':
                    print(f"[止盈] 已通过 amend 删除止盈止损单 | 主单: {order_id}, 止损: {sl_algo_id}, 止盈: {tp_algo_id}")
                    return
                print(f"[止盈] amend 删除止盈止损单返回错误: {data.get('sMsg', data)}")
            else:
                print(f"[止盈] amend 删除止盈止损单失败: {resp}")
        except Exception as e:
            print(f"[止盈] amend 删除止盈止损单异常: {e}")

    # 方案2: fallback 到 cancel_algo_order
    algo_orders = []
    if sl_algo_id:
        algo_orders.append({'instId': INST_ID, 'algoId': sl_algo_id})
    if tp_algo_id:
        algo_orders.append({'instId': INST_ID, 'algoId': tp_algo_id})

    if algo_orders:
        try:
            trade.cancel_algo_order(algo_orders)
            if sl_algo_id:
                print(f"[止盈] 已取消原止损单: {sl_algo_id}")
            if tp_algo_id:
                print(f"[止盈] 已取消原止盈单: {tp_algo_id}")
        except Exception as e:
            print(f"[止盈] 取消原止损/止盈单失败: {e}")


def reduce_okx_position(trade: TradeAPI, pos: Dict, lots: int, dry_run: bool = True):
    """减仓（用于分批止盈）"""
    pos_val = abs(float(pos.get('pos', 0)))
    if pos_val == 0 or lots <= 0:
        return True
    pos_side = get_position_side(pos)
    side = 'sell' if pos_side == 'long' else 'buy'
    reduce_lots = min(lots, int(pos_val))
    if reduce_lots <= 0:
        return True
    if dry_run:
        action = '卖出' if pos_side == 'long' else '买入'
        print(f"[模拟盘] 减仓: {action} {reduce_lots} 张")
        return True

    def _place_reduce(td_mode: str):
        order_kwargs = {
            'instId': INST_ID,
            'tdMode': td_mode,
            'side': side,
            'ordType': 'market',
            'sz': str(reduce_lots),
        }
        if _account_pos_mode == 'long_short_mode':
            order_kwargs['posSide'] = pos_side
        return trade.place_order(**order_kwargs)

    global _account_pos_mode
    for attempt in range(2):
        try:
            resp = _place_reduce(RC['td_mode'])
            data = resp.get('data', [{}])[0]
            if resp.get('code') == '0' and data.get('sCode', '0') == '0':
                print(f"[交易] 已减仓: {reduce_lots} 张")
                return True

            err_msg = str(data.get('sMsg', resp))
            # posSide 错误时自动切换到 net_mode 重试
            if 'posSide' in err_msg and _account_pos_mode != 'net_mode' and attempt == 0:
                print(f"[交易] 检测到 posSide 错误，自动切换为 net_mode 重试减仓...")
                _account_pos_mode = 'net_mode'
                continue

            if '51169' in err_msg or "don't have any positions" in err_msg:
                fallback_mode = 'cross' if RC['td_mode'] == 'isolated' else 'isolated'
                print(f"[交易] 当前模式减仓失败，尝试 {fallback_mode} 模式...")
                resp2 = _place_reduce(fallback_mode)
                data2 = resp2.get('data', [{}])[0]
                if resp2.get('code') == '0' and data2.get('sCode', '0') == '0':
                    print(f"[交易] 已减仓 ({fallback_mode}): {reduce_lots} 张")
                    return True
                raise Exception(f"减仓失败: {data2.get('sMsg', resp2)}")
            raise Exception(f"减仓失败: {err_msg}")
        except Exception as e:
            err_msg = str(e)
            if 'posSide' in err_msg and _account_pos_mode != 'net_mode' and attempt == 0:
                print(f"[交易] 检测到 posSide 错误，自动切换为 net_mode 重试减仓...")
                _account_pos_mode = 'net_mode'
                continue
            print(f"[交易] 减仓失败: {e}")
            return False
    return False


# WebSocket 实时监控 --------------------------------------------------------
class OKXOfficialWSFeed:
    """
    OKX 官方 SDK WsPublicAsync 封装
    在独立线程中运行 asyncio 事件循环，保持主程序同步架构
    """

    def __init__(self, inst_id: str, channel: str = 'candle1m', simulated: bool = True):
        self.inst_id = inst_id
        self.channel = channel
        self.simulated = simulated
        self.ws: Optional[WsPublicAsync] = None
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._running = False

    def _on_message(self, message):
        """WsPublicAsync 回调：处理推送消息"""
        try:
            data = message if isinstance(message, dict) else json.loads(message)
            # 订阅响应 / 错误事件
            if 'event' in data:
                event = data.get('event')
                if event == 'subscribe':
                    arg = data.get('arg', {})
                    print(f"[WS] 订阅成功: {arg.get('channel')} {arg.get('instId')}")
                elif event == 'error':
                    print(f"[WS] 错误: {data.get('msg')}, code: {data.get('code')}")
                elif event == 'unsubscribe':
                    print(f"[WS] 已取消订阅: {data.get('arg', {})}")
                return

            # K线数据推送
            if 'data' in data and isinstance(data['data'], list):
                candle = data['data'][0]  # [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
                if len(candle) >= 5:
                    with _ws_lock:
                        _ws_price_state['latest_candle'] = {
                            'ts': candle[0],
                            'o': float(candle[1]),
                            'h': float(candle[2]),
                            'l': float(candle[3]),
                            'c': float(candle[4]),
                            'vol': float(candle[5]) if len(candle) > 5 else 0,
                            'confirm': candle[8] if len(candle) > 8 else '0',
                        }
                        _ws_price_state['latest_price'] = float(candle[4])
                        _ws_price_state['last_update_ts'] = time.time()
                        _ws_price_state['connected'] = True
        except Exception as e:
            print(f"[WS] 回调处理错误: {e}")

    async def _run_ws(self):
        """协程：启动 SDK 连接并订阅，带自动重连"""
        url = (
            "wss://wspap.okx.com:8443/ws/v5/business?brokerId=9999"
            if self.simulated else
            "wss://ws.okx.com:8443/ws/v5/business"
        )

        reconnect_delay = 1.0
        max_reconnect_delay = 30.0

        while self._running:
            try:
                self.ws = WsPublicAsync(url=url)
                await self.ws.start()

                args = [{"channel": self.channel, "instId": self.inst_id}]
                await self.ws.subscribe(args, callback=self._on_message)
                print(f"[WS] 已订阅 {self.channel} {self.inst_id}")

                # 连接成功后重置退避
                reconnect_delay = 1.0

                # 保持连接，直到外部请求停止或连接异常
                while self._running:
                    # 检查连接活性：如果超过 10 秒没有收到任何消息，尝试 ping/探测
                    with _ws_lock:
                        last_update = _ws_price_state.get('last_update_ts', 0)
                    if time.time() - last_update > 15:
                        # 没有新数据超过 15 秒，可能已静默断开
                        print("[WS] 超过15秒无数据推送，准备重连...")
                        break
                    await asyncio.sleep(5)

                try:
                    await self.ws.stop()
                except Exception as e:
                    print(f"[WS] 关闭连接时出错: {e}")

            except Exception as e:
                print(f"[WS] 连接异常，{reconnect_delay:.0f}秒后重连: {e}")

            if not self._running:
                break

            with _ws_lock:
                _ws_price_state['connected'] = False

            await asyncio.sleep(reconnect_delay)
            reconnect_delay = min(reconnect_delay * 2, max_reconnect_delay)
            print(f"[WS] 正在重新连接...")

    def _start_loop(self):
        """线程入口：创建并运行事件循环"""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._run_ws())
        except Exception as e:
            print(f"[WS] 事件循环异常: {e}")
        finally:
            with _ws_lock:
                _ws_price_state['connected'] = False
            # 取消所有剩余任务，避免 pending task 警告
            try:
                pending = asyncio.all_tasks(self._loop)
                for task in pending:
                    task.cancel()
                if pending:
                    self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            try:
                self._loop.close()
            except Exception:
                pass

    def start(self) -> bool:
        if not WEBSOCKET_AVAILABLE:
            print("[WS] okx WsPublicAsync 不可用，无法启动 WebSocket")
            return False

        self._running = True
        self._thread = threading.Thread(
            target=self._start_loop,
            daemon=True,
            name="OKX-Official-WS"
        )
        self._thread.start()
        print(f"[WS] 正在连接 OKX 官方 WebSocket (频道: {self.channel})...")
        return True

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        print("[WS] 已断开连接")

    def wait_for_price(self, timeout: int = 30) -> bool:
        """等待首次价格推送"""
        for i in range(timeout):
            with _ws_lock:
                if _ws_price_state['latest_price'] is not None:
                    return True
            time.sleep(1)
        return False


def get_realtime_price(market: Optional[MarketAPI]) -> Optional[float]:
    """获取实时价格，优先使用 WebSocket，降级到 REST API"""
    with _ws_lock:
        price = _ws_price_state.get('latest_price')
        last_update = _ws_price_state.get('last_update_ts')
        # 如果 WebSocket 价格超过60秒未更新，视为过期
        if price and last_update and (time.time() - last_update) < 60:
            return price

    # 降级到 REST
    if market:
        try:
            resp = market.get_ticker(instId=INST_ID)
            if resp.get('code') == '0':
                return float(resp['data'][0]['last'])
        except Exception as e:
            _throttled_warning(f"[价格] REST 降级获取失败: {e}")
    return None


# 交易执行 -----------------------------------------------------------------
# WebSocket 持仓缓存最大有效期（秒）。positions 频道在持仓存在时通常定期推送快照，
# 若超过此时间未更新，则视为缓存可能过期，使用 REST 兜底验证。
_WS_POSITION_CACHE_TTL = 60.0


def _fetch_position_from_rest(account: AccountAPI) -> Optional[Dict]:
    """通过 OKX REST API 获取当前非零持仓"""
    try:
        resp = account.get_positions(instId=INST_ID)
        if resp.get('code') != '0':
            _throttled_warning(f"[交易] 获取持仓失败: {resp}")
            return None
        for pos in resp.get('data', []):
            if float(pos.get('pos', 0)) != 0:
                return pos
        return None
    except Exception as e:
        _throttled_warning(f"[交易] 警告：无法获取持仓: {e}")
        return None


def get_okx_position(account: AccountAPI) -> Optional[Dict]:
    """获取当前持仓，优先从私有 WebSocket 缓存读取，缓存过期则 REST 兜底并修正缓存。"""
    global _private_ws_feed
    now = time.time()

    # 1. 优先从私有 WebSocket 缓存读取（positions 频道已订阅）
    if _private_ws_feed and _private_ws_feed.is_connected():
        cached = _private_ws_feed.get_latest_position()
        if cached is not None:
            pos_amt = float(cached.get('pos', 0))
            cache_age = now - float(cached.get('_ts', 0))

            # 缓存仍新鲜：直接返回/判定无持仓
            if cache_age <= _WS_POSITION_CACHE_TTL:
                return cached if pos_amt != 0 else None

            # 缓存过期：用 REST 验证，若 REST 已无持仓则清空 WebSocket 脏缓存
            rest_pos = _fetch_position_from_rest(account)
            if rest_pos is None and pos_amt != 0:
                _private_ws_feed.clear_position_cache()
                print("[持仓] WebSocket 缓存过期，REST 验证当前无持仓，已清空脏缓存")
            elif rest_pos is not None:
                print(f"[持仓] WebSocket 缓存过期，REST 验证当前持仓: {rest_pos.get('pos')} @ {rest_pos.get('avgPx')}")
            return rest_pos

    # 2. WebSocket 未连接或暂无缓存时，REST 兜底
    return _fetch_position_from_rest(account)


# 用于抑制高频重复警告
_last_warning_msg: Optional[str] = None
_last_warning_time: float = 0.0
_warning_count: int = 0
_WARNING_COOLDOWN_SECONDS = 60.0


def _throttled_warning(msg: str):
    """抑制高频重复警告，同一消息 60 秒内只打印一次，并显示累计次数"""
    global _last_warning_msg, _last_warning_time, _warning_count
    now = time.time()
    if msg == _last_warning_msg and now - _last_warning_time < _WARNING_COOLDOWN_SECONDS:
        _warning_count += 1
        return
    if _warning_count > 0 and _last_warning_msg:
        print(f"[交易] 上述警告在过去 {int(now - _last_warning_time)} 秒内累计 {_warning_count} 次")
    print(msg)
    _last_warning_msg = msg
    _last_warning_time = now
    _warning_count = 1


def detect_account_position_mode(account: AccountAPI) -> Optional[str]:
    """
    检测 OKX 账户持仓模式。
    返回 'net_mode'（单向持仓）或 'long_short_mode'（双向持仓）。
    若 config 中 pos_mode 已手动指定，则优先使用配置值。
    """
    global _account_pos_mode

    # 优先使用手动配置
    if POS_MODE in ('net_mode', 'long_short_mode'):
        _account_pos_mode = POS_MODE
        print(f"[初始化] 使用配置持仓模式: {POS_MODE} ({'单向持仓' if POS_MODE == 'net_mode' else '双向持仓'})")
        return _account_pos_mode

    # 自动检测
    if POS_MODE != 'auto':
        print(f"[初始化] 未知 pos_mode 配置: {POS_MODE}，尝试自动检测")

    try:
        resp = account.get_account_config()
        if resp.get('code') == '0':
            cfg = resp.get('data', [{}])[0]
            mode = cfg.get('posMode')
            if mode in ('net_mode', 'long_short_mode'):
                _account_pos_mode = mode
                print(f"[初始化] 账户持仓模式: {mode} ({'单向持仓' if mode == 'net_mode' else '双向持仓'})")
                return mode
            print(f"[初始化] 未知持仓模式: {mode}，默认使用双向持仓")
    except Exception as e:
        print(f"[初始化] 检测账户持仓模式失败: {e}")
    _account_pos_mode = 'long_short_mode'
    print("[初始化] 默认使用双向持仓模式 (long_short_mode)")
    return _account_pos_mode


def get_okx_balance(account: AccountAPI) -> float:
    try:
        resp = account.get_account_balance()
        if resp.get('code') != '0':
            return RC['initial_capital']
        for detail in resp.get('data', [{}])[0].get('details', []):
            if detail.get('ccy') == 'USDT':
                return float(detail.get('availEq', 0))
        return RC['initial_capital']
    except Exception:
        return RC['initial_capital']


def init_trade_recorder() -> TradeRecorder:
    """初始化交易记录器"""
    global _trade_recorder
    if _trade_recorder is None:
        _trade_recorder = TradeRecorder(
            csv_path=TRADE_HISTORY_FILE,
            contract_size=RC['contract_size'],
            symbol=INST_ID,
        )
    return _trade_recorder


def init_okx_leverage(account: AccountAPI, td_mode: str = 'isolated') -> bool:
    """初始化合约杠杆，下单前必须设置。取趋势策略与网格策略杠杆的较大值。"""
    grid_lever = int(GRID_CONFIG.get('grid_leverage', RC['leverage']))
    trend_lever = int(RC['leverage'])
    lever = str(max(grid_lever, trend_lever))
    try:
        # 双向持仓模式下，逐仓需要分别设置多空杠杆
        if td_mode == 'isolated' and _account_pos_mode == 'long_short_mode':
            for pos_side in ['long', 'short']:
                resp = account.set_leverage(
                    lever=lever, mgnMode=td_mode, instId=INST_ID, posSide=pos_side
                )
                if resp.get('code') != '0':
                    # 杠杆已设置或重复设置通常不是致命错误
                    print(f"[初始化] 设置{pos_side}杠杆返回: {resp.get('msg', resp)}")
        else:
            # 单向持仓或全仓模式，不需要 posSide
            resp = account.set_leverage(lever=lever, mgnMode=td_mode, instId=INST_ID)
            if resp.get('code') != '0':
                print(f"[初始化] 设置杠杆返回: {resp.get('msg', resp)}")
        print(f"[初始化] 杠杆已设置为 {lever}x，模式: {td_mode}")
        return True
    except Exception as e:
        print(f"[初始化] 设置杠杆失败: {e}")
        return False


def get_max_avail_size(account: AccountAPI, td_mode: str) -> Optional[Dict]:
    """查询当前可开的最大数量（诊断用）"""
    try:
        resp = account.get_max_avail_size(instId=INST_ID, tdMode=td_mode, ccy='USDT')
        if resp.get('code') == '0':
            return resp.get('data', [{}])[0]
        return None
    except Exception as e:
        print(f"[诊断] 查询最大可开数量失败: {e}")
        return None


def place_okx_order(trade: TradeAPI, side: str, lots: int, pos_side: str,
                    stop_loss_price: float, take_profit_price: float,
                    dry_run: bool = True) -> Optional[Tuple[str, str, str]]:
    """
    下单并返回 (主单ID, 止损单ID, 止盈单ID)
    Returns: (ordId, sl_attachAlgoId, tp_attachAlgoId) 或 None
    """
    if dry_run:
        action = '买入' if side == 'buy' else '卖出'
        print(f"[模拟盘] 干跑：将{action} {lots} 张 (≈{lots * 0.01} {ASSET}, 止损: {stop_loss_price:,.2f}, 止盈: {take_profit_price:,.2f})")
        return 'dry-run-ord-id', 'dry-run-sl-id', 'dry-run-tp-id'

    global _account_pos_mode
    for attempt in range(2):
        try:
            attach_algo = [
                {
                    'attachAlgoId': '',
                    'slTriggerPx': str(stop_loss_price),
                    'slOrdPx': '-1',
                },
                {
                    'attachAlgoId': '',
                    'tpTriggerPx': str(take_profit_price),
                    'tpOrdPx': '-1',
                },
            ]
            order_kwargs = {
                'instId': INST_ID,
                'tdMode': RC['td_mode'],
                'side': side,
                'ordType': 'market',
                'sz': str(lots),
                'attachAlgoOrds': attach_algo,
            }
            # 双向持仓模式才需要传 posSide
            if _account_pos_mode == 'long_short_mode':
                order_kwargs['posSide'] = pos_side

            resp = trade.place_order(**order_kwargs)
            if resp.get('code') != '0':
                raise Exception(f"下单失败: {resp}")
            order = resp.get('data', [{}])[0]
            if order.get('sCode') and order.get('sCode') != '0':
                err_msg = str(order.get('sMsg', ''))
                # 如果报 posSide 错误且还没切换过，自动切换到 net_mode 重试
                if 'posSide' in err_msg and _account_pos_mode != 'net_mode' and attempt == 0:
                    print(f"[交易] 检测到 posSide 错误，自动切换为 net_mode 重试...")
                    _account_pos_mode = 'net_mode'
                    continue
                raise Exception(f"下单失败 [{order.get('sCode')}]: {err_msg}")
            ord_id = order.get('ordId', '')
            # 从返回的_algo订单中找到止损单ID和止盈单ID
            sl_algo_id = ''
            tp_algo_id = ''
            for algo in order.get('attachAlgoOrds', []):
                if algo.get('slTriggerPx') and not sl_algo_id:
                    sl_algo_id = algo.get('attachAlgoId', '')
                if algo.get('tpTriggerPx') and not tp_algo_id:
                    tp_algo_id = algo.get('attachAlgoId', '')
            print(f"[交易] 订单已提交: {ord_id}, 止损单: {sl_algo_id}, 止盈单: {tp_algo_id}, 止损价: {stop_loss_price:,.2f}, 止盈价: {take_profit_price:,.2f}")
            return ord_id, sl_algo_id, tp_algo_id
        except Exception as e:
            err_msg = str(e)
            if 'posSide' in err_msg and _account_pos_mode != 'net_mode' and attempt == 0:
                print(f"[交易] 检测到 posSide 错误，自动切换为 net_mode 重试...")
                _account_pos_mode = 'net_mode'
                continue
            print(f"[交易] 下单失败: {e}")
            return None
    return None


def close_okx_position(trade: TradeAPI, pos: Dict, dry_run: bool = True,
                       clear_trailing: bool = True,
                       close_reason: str = 'trend + close',
                       trade_id: Optional[str] = None,
                       exit_price: Optional[float] = None):
    pos_val = abs(float(pos.get('pos', 0)))
    if pos_val == 0:
        if clear_trailing:
            clear_state()
        return True

    pos_side = get_position_side(pos)
    contract_size = RC['contract_size']
    # OKX 返回的 pos 通常是张数；兼容币数量格式
    if pos_val < 1:
        lots = max(1, int(pos_val / contract_size))
    else:
        lots = max(1, int(pos_val))

    side = 'sell' if pos_side == 'long' else 'buy'

    if dry_run:
        action = '卖出' if pos_side == 'long' else '买入'
        print(f"[模拟盘] 干跑：将平仓 ({action} {lots} 张)")
        if clear_trailing:
            clear_state()
        return True

    def _place_close(td_mode: str):
        order_kwargs = {
            'instId': INST_ID,
            'tdMode': td_mode,
            'side': side,
            'ordType': 'market',
            'sz': str(lots),
        }
        if _account_pos_mode == 'long_short_mode':
            order_kwargs['posSide'] = pos_side
        return trade.place_order(**order_kwargs)

    # 先用当前配置的保证金模式平仓
    global _account_pos_mode
    close_success = False
    close_ord_id = None
    actual_exit_price = exit_price
    for attempt in range(2):
        try:
            resp = _place_close(RC['td_mode'])
            data = resp.get('data', [{}])[0]
            if resp.get('code') == '0' and data.get('sCode', '0') == '0':
                close_ord_id = data.get('ordId')
                print(f"[交易] 持仓已平: {close_ord_id}")
                close_success = True
                break

            err_msg = str(data.get('sMsg', resp))
            # posSide 错误时自动切换到 net_mode 重试
            if 'posSide' in err_msg and _account_pos_mode != 'net_mode' and attempt == 0:
                print(f"[交易] 检测到 posSide 错误，自动切换为 net_mode 重试平仓...")
                _account_pos_mode = 'net_mode'
                continue

            # 51169: 该方向没有可平仓位，可能是现有持仓模式不一致，尝试另一种模式
            if '51169' in err_msg or "don't have any positions" in err_msg:
                fallback_mode = 'cross' if RC['td_mode'] == 'isolated' else 'isolated'
                print(f"[交易] 当前模式平仓失败，尝试 {fallback_mode} 模式...")
                resp2 = _place_close(fallback_mode)
                data2 = resp2.get('data', [{}])[0]
                if resp2.get('code') == '0' and data2.get('sCode', '0') == '0':
                    close_ord_id = data2.get('ordId')
                    print(f"[交易] 持仓已平 ({fallback_mode}): {close_ord_id}")
                    close_success = True
                    break
                raise Exception(f"平仓失败: {data2.get('sMsg', resp2)}")
            raise Exception(f"平仓失败: {err_msg}")
        except Exception as e:
            err_msg = str(e)
            if 'posSide' in err_msg and _account_pos_mode != 'net_mode' and attempt == 0:
                print(f"[交易] 检测到 posSide 错误，自动切换为 net_mode 重试平仓...")
                _account_pos_mode = 'net_mode'
                continue
            print(f"[交易] 平仓失败: {e}")
            return False

    if close_success:
        # 把平仓订单ID持久化，便于 WebSocket 成交回调精确匹配/修正
        state = load_state()
        if state:
            state['close_order_id'] = close_ord_id or ''
            state['close_reason'] = close_reason
            save_state(state)

        # 如果 trade_id 为空，尝试查找最近的未平仓趋势记录
        actual_trade_id = trade_id
        if _trade_recorder and not actual_trade_id:
            open_trade = _trade_recorder.find_open_trade(strategy='trend', direction=pos_side)
            if open_trade:
                actual_trade_id = open_trade.get('trade_id')

        # 记录平仓（优先用 WebSocket 回调补充实际成交价/手续费/pnl）
        if _trade_recorder and actual_trade_id:
            state = load_state()
            if state and state.get('ws_close_recorded'):
                print(f"[交易] WebSocket 已记录平仓，跳过 REST 覆盖: {actual_trade_id}")
            else:
                if actual_exit_price is None:
                    # 优先查询平仓订单的成交均价
                    query_ord_id = close_ord_id
                    if not query_ord_id:
                        query_ord_id = state.get('order_id') if state else None
                    if query_ord_id and trade:
                        try:
                            resp = trade.get_order(instId=INST_ID, ordId=query_ord_id)
                            if resp.get('code') == '0':
                                order_data = resp.get('data', [{}])[0]
                                avg_px = order_data.get('avgPx')
                                if avg_px:
                                    actual_exit_price = float(avg_px)
                                    print(f"[交易] 平仓订单成交均价: {actual_exit_price:,.2f}")
                        except Exception as e:
                            print(f"[交易] 查询平仓订单价格失败: {e}")
                if actual_exit_price is None:
                    actual_exit_price = get_realtime_price(None)
                if actual_exit_price is None:
                    actual_exit_price = float(pos.get('avgPx', 0))
                _trade_recorder.record_close(
                    actual_trade_id, actual_exit_price, close_reason,
                    close_order_id=close_ord_id,
                )
        if clear_trailing:
            clear_state()
        return True
    return False


def reconcile_trend_trades(account: Optional[AccountAPI], current_price: float):
    """
    兜底：扫描交易记录中未平仓的趋势仓位，如果当前账户没有对应持仓，则补全平仓记录。
    用于处理固定止盈/止损触发、程序重启等场景导致的平仓记录缺失。
    """
    if not _trade_recorder or not account:
        return

    try:
        open_trades = _trade_recorder.get_open_trades()
        if not open_trades:
            return

        trend_open = [t for t in open_trades if t.get('strategy') == 'trend']
        if not trend_open:
            return

        position = get_okx_position(account)
        pos_side = None
        if position:
            pos_side = get_position_side(position)
            pos_amt = abs(float(position.get('pos', 0)))
            if pos_amt == 0:
                pos_side = None

        for trade in trend_open:
            trade_direction = trade.get('direction', '')
            trade_id = trade.get('trade_id', '')
            if not trade_id:
                continue

            # 如果当前没有持仓，或者持仓方向与 open trade 不一致，认为已平仓
            should_close = False
            close_reason = 'trend + fixed_sl_or_tp'
            if pos_side is None:
                should_close = True
            elif pos_side != trade_direction:
                should_close = True
                close_reason = 'trend + reversed_or_closed'

            if should_close:
                _trade_recorder.record_close(trade_id, current_price, close_reason)
                print(f"[交易记录-兜底] 补全平仓: {trade_id} | {close_reason} | 价格: {current_price:,.2f}")
    except Exception as e:
        print(f"[交易记录-兜底] 异常: {e}")


# 主循环 -------------------------------------------------------------------
def run_once(market: MarketAPI, account: Optional[AccountAPI], trade: Optional[TradeAPI],
             dry_run: bool = True, threshold: float = 0.65, offline: bool = False):
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"\n{'='*60}")
    print(f"[ {now} ] 实时信号检测")
    print(f"{'='*60}")

    try:
        w, d, h4, h1 = update_local_data(market, offline=offline)
    except Exception as e:
        print(f"[致命错误] 数据更新失败: {e}")
        return

    # 若启用新过滤/止损，确保 1h DataFrame 带 EMA/ATR 指标
    if (RC.get('ema_pullback_enabled', False)
            or RC.get('trend_structure_enabled', False)
            or RC.get('atr_sl_enabled', False)):
        h1 = add_indicators(h1)

    try:
        long_artifact, long_features = load_model_and_features('LONG', MODEL_SUFFIX, MODEL_PREFIX)
        short_artifact, short_features = load_model_and_features('SHORT', MODEL_SUFFIX, MODEL_PREFIX)
    except Exception as e:
        print(f"[致命错误] 模型加载失败: {e}")
        return

    try:
        latest = build_latest_features(w, d, h4, h1)
    except Exception as e:
        print(f"[致命错误] 特征工程失败: {e}")
        return

    long_prob, short_prob = predict_probabilities(
        latest, long_artifact, long_features, short_artifact, short_features
    )
    # 优先使用 WebSocket 实时价格，降级到 K线收盘价
    ws_price = get_realtime_price(market)
    current_price = ws_price if ws_price is not None else float(latest['close'])

    print(f"[信号] 当前价格: {current_price:,.2f}")
    print(f"[信号] 做多概率: {long_prob:.3f}")
    print(f"[信号] 做空概率: {short_prob:.3f}")

    # 兜底：补全已平仓但缺失记录的趋势仓位
    reconcile_trend_trades(account, current_price)

    # 计算网格资金管理的本金（用于动态计算每格张数）
    grid_capital = RC['initial_capital']
    if account:
        try:
            grid_capital = get_okx_balance(account)
            max_capital = RC.get('max_capital_usdt')
            if max_capital is not None and grid_capital > max_capital:
                grid_capital = max_capital
        except Exception as e:
            print(f"[网格-资金] 获取余额失败: {e}，使用默认 {grid_capital} USDT")

    # 更新 dashboard（单次模式也更新）
    _update_dashboard(
        price=current_price,
        candle=_ws_price_state.get('latest_candle'),
        ws_connected=_ws_price_state.get('connected', False),
    )

    # ========== 行情状态判断与模式切换 ==========
    global _grid_trader, _current_regime
    grid_enabled = GRID_CONFIG.get('enabled', False)
    regime = 'trending'
    regime_info = {'regime': 'trending', 'adx': 0.0}
    if grid_enabled:
        try:
            regime_info = detect_market_regime(h1, config=GRID_CONFIG)
            regime = regime_info.get('regime', 'trending')
        except Exception as e:
            print(f"[行情识别] 判断失败: {e}")

    previous_regime = _current_regime
    _current_regime = regime

    if regime == 'ranging':
        print("[模式] 当前为横盘震荡行情，切换至网格交易")
        # 仅在刚从趋势行情切换过来时平掉趋势仓位
        # 避免连续 ranging 判定时把网格自身的持仓也平掉
        if previous_regime != 'ranging':
            if account:
                position = get_okx_position(account)
                if position:
                    print("[模式] 平掉趋势持仓...")
                    state = load_state()
                    if state:
                        _cancel_algo_and_clear(state, trade, dry_run)
                    close_okx_position(
                        trade, position, dry_run=dry_run,
                        close_reason='trend + regime_switch_to_ranging',
                        trade_id=state.get('trade_id') if state else None,
                        exit_price=current_price
                    )
                    clear_state()
        # 启动/加载网格
        ensure_grid_active(trade, current_price, dry_run=dry_run, h1_df=h1, current_capital=grid_capital)
        if _grid_trader:
            _update_dashboard(
                price=current_price,
                regime='ranging',
                grid_state=_grid_trader.summary(),
                ws_connected=_ws_price_state.get('connected', False),
            )
            print(f"{'='*60}\n")
            return
        else:
            print("[模式] 网格无法启动，fallback 到趋势策略")
    else:
        # 趋势行情：关闭活跃网格
        if _grid_trader and _grid_trader.is_active():
            print("[模式] 趋势恢复，关闭网格并切换回趋势策略")
            with _grid_lock:
                _grid_trader.close_all(
                    trade if not dry_run else None,
                    current_price=current_price,
                    close_reason='ranging + grid regime switch'
                )
                _grid_trader = None
                if os.path.exists(GRID_STATE_FILE):
                    os.remove(GRID_STATE_FILE)

    # 查询持仓
    position = None
    if account:
        position = get_okx_position(account)
        if position:
            pos_amt = abs(float(position.get('pos', 0)))
            pos_side = get_position_side(position)
            avg_px = float(position.get('avgPx', 0))
            print(f"[持仓] 当前{'做多' if pos_side == 'long' else '做空'}持仓 | 仓位: {pos_amt} | 均价: {avg_px:,.2f}")

            # 检查移动止盈
            candle = _ws_price_state.get('latest_candle')
            if check_trailing_stop(trade, position, current_price, dry_run=dry_run, candle=candle):
                # 移动止盈已触发，跳过本轮开仓
                print(f"{'='*60}\n")
                return

    # 生成信号
    signal = None
    if long_prob > threshold and long_prob > short_prob:
        signal = '做多'
    elif short_prob > threshold and short_prob > long_prob:
        signal = '做空'

    if signal:
        prob = max(long_prob, short_prob)
        current_adx = regime_info.get('adx', 0.0)

        # 趋势强度过滤：ADX > 阈值 或 信号概率 > 阈值，满足其一才开仓
        if not (current_adx > TREND_ADX_THRESHOLD or prob > TREND_PROB_THRESHOLD):
            print(f"\n[交易] 趋势强度不足，跳过开仓 (ADX: {current_adx:.2f} <= {TREND_ADX_THRESHOLD}, 概率: {prob:.3f} <= {TREND_PROB_THRESHOLD})")
            print(f"{'='*60}\n")
            return

        # EMA 趋势过滤：禁止逆势开仓
        if EMA_FILTER_ENABLED:
            ema_deviation = regime_info.get('ema_deviation', 0.0)
            if signal == '做多' and ema_deviation < -EMA_FILTER_PCT:
                print(f"\n[交易] EMA 趋势过滤：价格低于均线 {ema_deviation:.4%}，禁止做多")
                print(f"{'='*60}\n")
                return
            if signal == '做空' and ema_deviation > EMA_FILTER_PCT:
                print(f"\n[交易] EMA 趋势过滤：价格高于均线 {ema_deviation:.4%}，禁止做空")
                print(f"{'='*60}\n")
                return

        # 趋势结构确认过滤：ADX 强势时，禁止与价格结构反向开仓
        if RC.get('trend_structure_enabled', False):
            signal_side = 'long' if signal == '做多' else 'short'
            allowed, ts_reason, _ = evaluate_trend_structure(
                h1, signal_side,
                current_adx=current_adx,
                adx_threshold=RC.get('trend_structure_adx_threshold', 25.0),
                method=RC.get('trend_structure_method', 'hh_ll'),
                lookback=RC.get('trend_structure_lookback', 10),
                min_bars=RC.get('trend_structure_min_bars', 3),
            )
            if not allowed:
                print(f"\n[交易] 趋势结构过滤阻止{signal}: {ts_reason}")
                print(f"{'='*60}\n")
                return

        # EMA 回踩过滤：禁止追涨杀跌，要求近期曾回踩 EMA
        if RC.get('ema_pullback_enabled', False):
            signal_side = 'long' if signal == '做多' else 'short'
            passed, pb_reason = check_ema_pullback(
                h1, side=signal_side,
                threshold=RC.get('ema_pullback_threshold', 0.005),
                lookback=RC.get('ema_pullback_lookback', 5),
                max_distance_pct=RC.get('ema_pullback_max_distance_pct', 0.03),
            )
            if not passed:
                print(f"\n[交易] EMA回踩过滤阻止{signal}: {pb_reason}")
                print(f"{'='*60}\n")
                return

        # ATR 动态初始止损与止盈
        if RC.get('atr_sl_enabled', False) and len(h1) >= RC.get('atr_sl_period', 14) + 1:
            current_atr_sl = float(calculate_atr(h1, period=RC.get('atr_sl_period', 14)).iloc[-1])
            stop_pct = compute_atr_stop_pct(
                current_atr_sl, current_price,
                multiplier=RC.get('atr_sl_multiplier', 1.5),
                min_pct=RC.get('atr_sl_min_pct', 0.01),
                max_pct=RC.get('atr_sl_max_pct', 0.06),
            )
        else:
            current_atr_sl = 0.0
            stop_pct = STOP_LOSS_PCT

        if RC.get('atr_tp_enabled', False) and len(h1) >= RC.get('atr_tp_period', 14) + 1:
            current_atr_tp = float(calculate_atr(h1, period=RC.get('atr_tp_period', 14)).iloc[-1])
            take_profit_pct = compute_atr_stop_pct(
                current_atr_tp, current_price,
                multiplier=RC.get('atr_tp_multiplier', 2.5),
                min_pct=RC.get('atr_tp_min_pct', 0.02),
                max_pct=RC.get('atr_tp_max_pct', 0.10),
            )
        else:
            current_atr_tp = 0.0
            take_profit_pct = TAKE_PROFIT_PCT

        sl_long = current_price * (1 - stop_pct)
        sl_short = current_price * (1 + stop_pct)
        tp_long = current_price * (1 + take_profit_pct)
        tp_short = current_price * (1 - take_profit_pct)

        print(f"\n*** 交易信号: {signal} ***")
        print(f"    信号概率: {prob:.3f}")
        print(f"    ADX: {current_adx:.2f}")
        print(f"    EMA偏离: {ema_deviation:.4%}")
        print(f"    入场价格: {current_price:,.2f}")
        print(f"    止损价格: {sl_long:,.2f} (做多) 或 {sl_short:,.2f} (做空)")
        print(f"    止损幅度: {stop_pct:.2%} (ATR={current_atr_sl:.2f})")
        print(f"    止盈价格: {tp_long:,.2f} (做多) 或 {tp_short:,.2f} (做空)")
        print(f"    止盈幅度: {take_profit_pct:.2%} (ATR={current_atr_tp:.2f})")

        # 反向持仓先平
        if position and trade and not dry_run:
            pos_side = get_position_side(position)
            current_side = '做多' if pos_side == 'long' else '做空'
            if current_side != signal:
                # 反向信号过滤：概率和时间门槛
                if prob < REVERSE_CLOSE_PROB_THRESHOLD:
                    print(f"[交易] 反向信号概率 {prob:.3f} 低于 {REVERSE_CLOSE_PROB_THRESHOLD}，不平仓")
                    return

                state = load_state()
                if state:
                    entry_time = state.get('entry_time')
                    if entry_time and MIN_HOLD_MINUTES > 0:
                        elapsed = datetime.now() - datetime.fromisoformat(entry_time)
                        elapsed_minutes = elapsed.total_seconds() / 60
                        if elapsed_minutes < MIN_HOLD_MINUTES:
                            print(f"[交易] 持仓时间 {elapsed_minutes:.1f} 分钟，低于 {MIN_HOLD_MINUTES} 分钟，忽略反向信号")
                            return
                    _cancel_algo_and_clear(state, trade, dry_run)
                if not close_okx_position(
                    trade, position, dry_run,
                    close_reason=f'trend + reverse_signal_to_{signal}',
                    trade_id=state.get('trade_id') if state else None,
                    exit_price=current_price
                ):
                    return
            else:
                print(f"[交易] 已处于{current_side}持仓，跳过")
                return

        # 计算仓位（OKX sz 单位是"张"，1张=0.01 币）
        equity = RC['initial_capital']
        if account:
            try:
                equity = get_okx_balance(account)
                # 如果配置了本金上限，按上限计算仓位（防止账户余额过大导致满仓）
                max_capital = RC.get('max_capital_usdt')
                if max_capital is not None and equity > max_capital:
                    print(f"[交易] 账户余额 {equity:,.2f} USDT，按配置上限 {max_capital:,.2f} USDT 计算仓位")
                    equity = max_capital
            except Exception as e:
                print(f"[交易] 获取余额失败: {e}，使用默认 {RC['initial_capital']} USDT")
        else:
            print(f"[交易] 无法获取余额，使用默认 {RC['initial_capital']} USDT")

        print(f"[交易] 当前用于仓位计算的资金: {equity:,.2f} USDT")

        if equity < MIN_BALANCE:
            print(f"[交易] 余额 {equity:.2f} USDT 低于安全下限 {MIN_BALANCE} USDT，跳过下单")
            print(f"{'='*60}\n")
            return

        contract_size = RC['contract_size']
        position_value = equity * MAX_POS_PCT * LEVERAGE

        # 安全上限：单笔仓位名义价值不超过 max-position-usdt
        if MAX_POSITION_USDT is not None and position_value > MAX_POSITION_USDT:
            position_value = MAX_POSITION_USDT
            print(f"[交易] 仓位已被限制在 {MAX_POSITION_USDT:,.2f} USDT（由 --max-position-usdt 设置）")

        raw_btc = position_value / current_price
        lots = max(1, int(raw_btc / contract_size))
        actual_btc = lots * contract_size
        actual_position_value = actual_btc * current_price
        required_margin = actual_position_value / LEVERAGE
        print(f"[交易] 建议仓位: {lots} 张 (≈{actual_btc:.4f} {ASSET}, ≈{actual_position_value:,.2f} USDT, 保证金≈{required_margin:,.2f} USDT)")

        if required_margin > equity * 0.9:
            print(f"[交易] 警告：所需保证金 {required_margin:.2f} 超过余额 90%，跳过下单")
            print(f"{'='*60}\n")
            return

        if trade:
            side = 'buy' if signal == '做多' else 'sell'
            pos_side = 'long' if signal == '做多' else 'short'
            sl_price = sl_long if signal == '做多' else sl_short
            tp_price = tp_long if signal == '做多' else tp_short
            algo_ids = place_okx_order(trade, side, lots, pos_side, sl_price, tp_price, dry_run=dry_run)
            # 保存状态（用于移动止盈追踪）
            if algo_ids:
                ord_id, sl_algo_id, tp_algo_id = algo_ids
                current_adx = regime_info.get('adx', 0.0)
                open_reason = f"trend + {signal} prob {prob:.3f} (ADX {current_adx:.1f})"
                trade_id = None
                if _trade_recorder:
                    trade_id = _trade_recorder.record_open(
                        strategy='trend',
                        direction=pos_side,
                        open_price=current_price,
                        position_size_lots=lots,
                        open_reason=open_reason,
                        open_order_id=ord_id or '',
                    )
                save_state({
                    'entry_price': current_price,
                    'extreme_price': current_price,
                    'trailing_activated': False,
                    'order_id': ord_id or '',
                    'attach_algo_id': sl_algo_id or '',
                    'tp_algo_id': tp_algo_id or '',
                    'pos_side': pos_side,
                    'trade_id': trade_id or '',
                    'stop_loss_pct': stop_pct,
                    'take_profit_pct': take_profit_pct,
                    'entry_time': datetime.now().isoformat(),
                    'last_check_time': datetime.now().isoformat()
                })
                # 记录到 dashboard
                _record_trade(side=signal, price=current_price, lots=lots, prob=prob)
        else:
            print("[交易] 未初始化交易API，跳过下单")
    else:
        print("\n[信号] 本周期无信号（概率低于阈值）")

    print(f"{'='*60}\n")


def get_next_aligned_time(interval_seconds: int, now: Optional[datetime] = None) -> datetime:
    """
    计算下一个与 interval_seconds 对齐的整点时刻。
    例如 interval_seconds=3600，当前 18:24:40 -> 返回 19:00:00。
    """
    if now is None:
        now = datetime.now()
    if interval_seconds <= 0:
        return now

    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    seconds_since_midnight = int((now - midnight).total_seconds())
    next_aligned_seconds = ((seconds_since_midnight // interval_seconds) + 1) * interval_seconds
    return midnight + timedelta(seconds=next_aligned_seconds)


def run_monitor_loop(market: MarketAPI, account: Optional[AccountAPI], trade: Optional[TradeAPI],
                     dry_run: bool, threshold: float, offline: bool,
                     strategy_interval: int, monitor_interval: int, ws_feed: Optional[OKXOfficialWSFeed]):
    """
    持续监控循环：
    - 高频检查移动止盈（基于 WebSocket 实时价格，最快每秒）
    - 定时执行策略信号检测
    """
    print(f"\n[监控] 启动持续监控循环")
    print(f"       策略检测间隔: {strategy_interval}秒 ({strategy_interval/60:.0f}分钟)")
    print(f"       止盈检查间隔: {monitor_interval}秒")
    print(f"       移动止盈激活: {TRAILING_ACTIVATION:.1%} | 回撤触发: {TRAILING_STOP_PCT:.1%}")
    print("       按 Ctrl+C 停止\n")

    # 启动时立即执行一次策略检测，之后按整点对齐
    next_strategy_time = datetime.now()
    print(f"[监控] 启动时立即执行一次策略检测，之后下次策略检测时间: {get_next_aligned_time(strategy_interval).strftime('%Y-%m-%d %H:%M:%S')}")
    ws_health_check_counter = 0

    try:
        while True:
            loop_start = time.time()

            # 1. 获取实时价格（优先 WebSocket）
            current_price = get_realtime_price(market)
            if current_price is None:
                print("[监控] 无法获取当前价格，跳过本轮")
                time.sleep(monitor_interval)
                continue

            # 2. 网格模式高频执行
            if _grid_trader and _grid_trader.is_active():
                try:
                    candle = _ws_price_state.get('latest_candle')
                    _grid_trader.on_price_update(
                        current_price,
                        high=float(candle['h']) if candle else None,
                        low=float(candle['l']) if candle else None,
                        trade=trade if not dry_run else None,
                        keep_reverse_position=GRID_CONFIG.get('grid_keep_reverse_on_breakout', False)
                    )
                    save_grid_state()
                    _update_dashboard(
                        price=current_price,
                        candle=candle,
                        regime=_current_regime,
                        grid_state=_grid_trader.summary(),
                        ws_connected=_ws_price_state.get('connected', False),
                    )
                except Exception as e:
                    print(f"[监控] 网格执行异常: {e}")
                    _record_error(str(e))
                # 网格模式下跳过趋势移动止盈检查
            else:
                # 高频检查移动止盈（只要有持仓就检查）
                position = None
                if account:
                    try:
                        position = get_okx_position(account)
                        if position:
                            candle = _ws_price_state.get('latest_candle')
                            triggered = check_trailing_stop(trade, position, current_price, dry_run=dry_run, candle=candle)
                            if triggered:
                                # 记录平仓到 dashboard
                                pos_side = get_position_side(position)
                                side_str = '做多平仓' if pos_side == 'long' else '做空平仓'
                                _record_trade(side=side_str, price=current_price, lots=0, prob=0)
                    except Exception as e:
                        print(f"[监控] 移动止盈检查异常: {e}")
                        _record_error(str(e))

                # 更新 dashboard 实时数据
                _update_dashboard(
                    price=current_price,
                    candle=_ws_price_state.get('latest_candle'),
                    position=position,
                    trailing_state=load_state(),
                    regime=_current_regime,
                    ws_connected=_ws_price_state.get('connected', False),
                )

            # 3. 按整点/对齐时刻执行策略信号检测
            if datetime.now() >= next_strategy_time:
                try:
                    run_once(market, account, trade, dry_run, threshold, offline)
                    next_strategy_time = get_next_aligned_time(strategy_interval)
                    print(f"[监控] 下次策略检测时间: {next_strategy_time.strftime('%Y-%m-%d %H:%M:%S')}")
                except Exception as e:
                    print(f"[监控] 策略执行异常: {e}")
                    _record_error(str(e))

            # 4. WebSocket 健康检查（每10秒）
            ws_health_check_counter += monitor_interval
            if ws_feed and ws_health_check_counter >= 10:
                ws_health_check_counter = 0
                with _ws_lock:
                    connected = _ws_price_state['connected']
                    last_update = _ws_price_state['last_update_ts']
                now_ts = time.time()
                # 无更新超过30秒认为异常；内部 _run_ws 已会自动重连，这里作为兜底
                if not connected or (last_update and now_ts - last_update > 30):
                    stale_secs = int(now_ts - last_update) if last_update else 'N/A'
                    print(f"[监控] WebSocket 价格 stale {stale_secs}s，尝试外部重连...")
                    try:
                        ws_feed.stop()
                        time.sleep(1)
                        ws_feed.start()
                        if ws_feed.wait_for_price(timeout=15):
                            print("[监控] WebSocket 外部重连成功")
                        else:
                            print("[监控] WebSocket 外部重连未就绪，依赖内部自动重连")
                    except Exception as e:
                        print(f"[监控] WebSocket 外部重连异常: {e}")
                    else:
                        print("[监控] WebSocket 重连失败，继续使用 REST 降级")

            # 计算剩余睡眠时间
            elapsed = time.time() - loop_start
            sleep_time = max(0.1, monitor_interval - elapsed)
            time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n[监控] 收到停止信号，正在退出...")
    finally:
        if ws_feed:
            ws_feed.stop()
        print("[监控] 已停止")


# Dashboard HTTP 服务 -------------------------------------------------------
DASHBOARD_HTML = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>OKX 交易监控面板</title>
<style>
:root{--bg:#0b0e11;--card:#151a21;--border:#2a2f36;--text:#e6edf3;--text-dim:#7d8590;--green:#3fb950;--red:#f85149;--blue:#58a6ff;--orange:#f0883e;--yellow:#d29922;}
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',monospace;background:var(--bg);color:var(--text);line-height:1.6;min-height:100vh}
.container{max-width:1200px;margin:0 auto;padding:24px}
header{display:flex;justify-content:space-between;align-items:center;padding-bottom:20px;border-bottom:1px solid var(--border);margin-bottom:24px;flex-wrap:wrap;gap:12px}
h1{font-size:26px;font-weight:700;letter-spacing:-0.5px}
.status-badge{display:inline-flex;align-items:center;gap:6px;padding:5px 14px;border-radius:20px;font-size:12px;font-weight:700;border:1px solid transparent}
.status-online{background:rgba(63,185,80,0.12);color:var(--green);border-color:rgba(63,185,80,0.25)}
.status-offline{background:rgba(248,81,73,0.12);color:var(--red);border-color:rgba(248,81,73,0.25)}
.status-warn{background:rgba(242,136,62,0.12);color:var(--orange);border-color:rgba(242,136,62,0.25)}
.pulse{width:8px;height:8px;border-radius:50%;background:var(--green);animation:pulse 2s infinite}
@keyframes pulse{0%{opacity:1;box-shadow:0 0 0 0 rgba(63,185,80,0.4)}70%{opacity:0.7;box-shadow:0 0 0 10px rgba(63,185,80,0)}100%{opacity:1;box-shadow:0 0 0 0 rgba(63,185,80,0)}}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px;margin-bottom:24px}
.card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:22px;transition:transform .15s}
.card:hover{transform:translateY(-2px)}
.card-title{font-size:11px;text-transform:uppercase;letter-spacing:0.8px;color:var(--text-dim);margin-bottom:14px;font-weight:600}
.price-value{font-size:52px;font-weight:800;font-family:'SF Mono',SFMono-Regular,Consolas,monospace;letter-spacing:-1.5px;line-height:1}
.price-change{font-size:14px;margin-top:6px;font-weight:600}
.price-up{color:var(--green)}.price-down{color:var(--red)}
.detail-row{display:flex;justify-content:space-between;align-items:center;padding:10px 0;border-bottom:1px solid var(--border);font-size:14px}
.detail-row:last-child{border-bottom:none}
.detail-label{color:var(--text-dim);font-weight:500}
.detail-value{font-weight:700;font-family:'SF Mono',monospace}
.pos-long{color:var(--green)}.pos-short{color:var(--red)}
.fullwidth{grid-column:1 / -1}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:12px 10px;border-bottom:1px solid var(--border)}
th{color:var(--text-dim);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:0.5px}
tr:hover{background:rgba(255,255,255,0.02)}
.empty{color:var(--text-dim);text-align:center;padding:40px;font-size:14px}
.timestamp{font-size:12px;color:var(--text-dim);text-align:right;margin-top:16px}
.badge{display:inline-block;padding:2px 10px;border-radius:6px;font-size:12px;font-weight:700}
.badge-long{background:rgba(63,185,80,0.15);color:var(--green)}
.badge-short{background:rgba(248,81,73,0.15);color:var(--red)}
.badge-close{background:rgba(88,166,255,0.15);color:var(--blue)}
@media(max-width:600px){.price-value{font-size:36px}.grid{grid-template-columns:1fr}header{flex-direction:column;align-items:flex-start}}
</style>
</head>
<body>
<div class="container">
<header>
<h1>📊 OKX 交易监控面板</h1>
<div style="display:flex;gap:10px;flex-wrap:wrap">
<span class="status-badge status-online" id="wsStatus"><span class="pulse"></span> WS 在线</span>
<span class="status-badge" id="posStatus" style="background:rgba(88,166,255,0.12);color:var(--blue);border-color:rgba(88,166,255,0.25)">无持仓</span>
</div>
</header>

<div class="grid">
<div class="card">
<div class="card-title">实时价格 ({OKX_INST_ID})</div>
<div class="price-value" id="price">--</div>
<div class="price-change" id="priceChange"></div>
<div class="detail-row" style="margin-top:14px">
<span class="detail-label">24h 最高</span>
<span class="detail-value" id="high">--</span>
</div>
<div class="detail-row">
<span class="detail-label">24h 最低</span>
<span class="detail-value" id="low">--</span>
</div>
<div class="detail-row">
<span class="detail-label">成交量</span>
<span class="detail-value" id="vol">--</span>
</div>
<div class="detail-row">
<span class="detail-label">K线状态</span>
<span class="detail-value" id="confirm">--</span>
</div>
</div>

<div class="card">
<div class="card-title">当前持仓</div>
<div id="positionContent"><div class="empty">暂无持仓</div></div>
</div>

<div class="card">
<div class="card-title">移动止盈状态</div>
<div id="trailingContent"><div class="empty">未激活</div></div>
</div>

<div class="card">
<div class="card-title">网格状态</div>
<div id="gridContent"><div class="empty">未启用</div></div>
</div>
</div>

<div class="card fullwidth">
<div class="card-title">开单记录</div>
<table>
<thead>
<tr><th>时间</th><th>方向</th><th>价格</th><th>数量(张)</th><th>信号概率</th></tr>
</thead>
<tbody id="tradesTable"><tr><td colspan="5" class="empty">暂无记录</td></tr></tbody>
</table>
</div>

<div class="card fullwidth" id="errorCard" style="display:none;border-color:rgba(248,81,73,0.3)">
<div class="card-title" style="color:var(--red)">最近错误</div>
<div id="errorList"></div>
</div>

<div class="timestamp" id="lastUpdate">最后更新: --</div>
</div>

<script>
let lastPrice=null;
async function fetchData(){
try{
const res=await fetch('/api/data');
const d=await res.json();
updateUI(d);
}catch(e){
console.error(e);
document.getElementById('wsStatus').className='status-badge status-offline';
document.getElementById('wsStatus').innerHTML='● 离线';
}
}
function fmt(n){return n?parseFloat(n).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}):'--';}
function updateUI(d){
const pEl=document.getElementById('price');
if(d.price){
const p=parseFloat(d.price);
pEl.textContent=fmt(p);
if(lastPrice!==null){
const chg=((p-lastPrice)/lastPrice)*100;
const chgEl=document.getElementById('priceChange');
chgEl.textContent=(chg>=0?'+':'')+chg.toFixed(3)+'%';
chgEl.className='price-change '+(p>=lastPrice?'price-up':'price-down');
}
lastPrice=p;
}
if(d.candle){
document.getElementById('high').textContent=fmt(d.candle.h);
document.getElementById('low').textContent=fmt(d.candle.l);
document.getElementById('vol').textContent=parseFloat(d.candle.vol).toLocaleString('en-US',{maximumFractionDigits:4});
document.getElementById('confirm').textContent=d.candle.confirm==='1'?'已完结':'未完结';
}
const posEl=document.getElementById('positionContent');
const posBadge=document.getElementById('posStatus');
if(d.position&&d.position.pos&&parseFloat(d.position.pos)!==0){
const pos=d.position,amt=parseFloat(pos.pos);
const posSide=(pos.posSide||'').toLowerCase();
const isLong=posSide==='long'||(posSide!=='short'&&amt>0);
const side=isLong?'做多':'做空',cls=isLong?'pos-long':'pos-short';
const upl=parseFloat(pos.upl||0);
posEl.innerHTML='<div class="detail-row"><span class="detail-label">方向</span><span class="detail-value '+cls+'">'+side+'</span></div><div class="detail-row"><span class="detail-label">数量</span><span class="detail-value">'+Math.abs(amt)+'</span></div><div class="detail-row"><span class="detail-label">开仓均价</span><span class="detail-value">'+fmt(pos.avgPx)+'</span></div><div class="detail-row"><span class="detail-label">未实现盈亏</span><span class="detail-value '+(upl>=0?'pos-long':'pos-short')+'">'+(upl>=0?'+':'')+upl.toFixed(2)+' USDT</span></div>';
posBadge.className='status-badge status-online';posBadge.innerHTML=(isLong?'📈 做多 ':'📉 做空 ')+Math.abs(amt)+' 张';
}else{
posEl.innerHTML='<div class="empty">暂无持仓</div>';
posBadge.className='status-badge';posBadge.innerHTML='无持仓';posBadge.style.cssText='background:rgba(88,166,255,0.12);color:var(--blue);border-color:rgba(88,166,255,0.25)';
}
const trailEl=document.getElementById('trailingContent');
if(d.trailing_state&&d.trailing_state.trailing_activated){
const ts=d.trailing_state,ep=parseFloat(ts.entry_price||0),ex=parseFloat(ts.extreme_price||ep);
trailEl.innerHTML='<div class="detail-row"><span class="detail-label">状态</span><span class="detail-value pos-long">● 已激活</span></div><div class="detail-row"><span class="detail-label">入场价</span><span class="detail-value">'+fmt(ep)+'</span></div><div class="detail-row"><span class="detail-label">极值价</span><span class="detail-value">'+fmt(ex)+'</span></div>';
}else if(d.trailing_state&&d.trailing_state.entry_price){
trailEl.innerHTML='<div class="detail-row"><span class="detail-label">状态</span><span class="detail-value" style="color:var(--orange)">○ 监控中</span></div><div class="detail-row"><span class="detail-label">入场价</span><span class="detail-value">'+fmt(d.trailing_state.entry_price)+'</span></div>';
}else{
trailEl.innerHTML='<div class="empty">未激活</div>';
}
const gridEl=document.getElementById('gridContent');
if(d.grid_state&&d.grid_state.active_orders!==undefined){
const gs=d.grid_state;
const statusCls=gs.closed?'status-offline':'status-online';
const statusText=gs.closed?'已关闭':'运行中';
gridEl.innerHTML='<div class="detail-row"><span class="detail-label">状态</span><span class="detail-value '+statusCls+'">'+statusText+'</span></div>'+
'<div class="detail-row"><span class="detail-label">区间</span><span class="detail-value">'+fmt(gs.lower_price)+' - '+fmt(gs.upper_price)+'</span></div>'+
'<div class="detail-row"><span class="detail-label">每格张数</span><span class="detail-value">'+gs.lots_per_grid+'</span></div>'+
'<div class="detail-row"><span class="detail-label">净仓位</span><span class="detail-value" style="color:'+(gs.net_lots>0?'var(--green)':(gs.net_lots<0?'var(--red)':'var(--text)'))+'">'+(gs.net_lots>0?'+':'')+gs.net_lots+' 张</span></div>'+
'<div class="detail-row"><span class="detail-label">挂单数</span><span class="detail-value">'+gs.active_orders+'</span></div>'+
'<div class="detail-row"><span class="detail-label">成交配对</span><span class="detail-value">'+gs.filled_pairs+'</span></div>'+
'<div class="detail-row"><span class="detail-label">占用保证金</span><span class="detail-value">'+(gs.estimated_margin?gs.estimated_margin.toFixed(2):'--')+' USDT</span></div>';
}else{
gridEl.innerHTML='<div class="empty">未启用</div>';
}
const tbl=document.getElementById('tradesTable');
if(d.trades&&d.trades.length>0){
tbl.innerHTML=d.trades.slice(-30).reverse().map(t=>{
let badgeClass='badge-close',dir=t.side;
if(t.side==='做多'){badgeClass='badge-long';dir='做多';}
else if(t.side==='做空'){badgeClass='badge-short';dir='做空';}
return '<tr><td>'+t.time+'</td><td><span class="badge '+badgeClass+'">'+dir+'</span></td><td>'+fmt(t.price)+'</td><td>'+t.lots+'</td><td>'+(t.prob*100).toFixed(1)+'%</td></tr>';
}).join('');
}else{
tbl.innerHTML='<tr><td colspan="5" class="empty">暂无记录</td></tr>';
}
const errCard=document.getElementById('errorCard');
if(d.errors&&d.errors.length>0){
errCard.style.display='block';
document.getElementById('errorList').innerHTML=d.errors.slice(-5).reverse().map(e=>'<div class="detail-row" style="font-size:13px"><span class="detail-label" style="color:var(--red)">'+e.time+'</span><span class="detail-value" style="font-weight:500">'+e.msg+'</span></div>').join('');
}else{
errCard.style.display='none';
}
const ws=document.getElementById('wsStatus');
if(d.ws_connected){ws.className='status-badge status-online';ws.innerHTML='<span class="pulse"></span> WS 在线';}
else{ws.className='status-badge status-offline';ws.innerHTML='● WS 离线';}
document.getElementById('lastUpdate').textContent='最后更新: '+(d.last_update||'--');
}
fetchData();
setInterval(fetchData,1000);
</script>
</body>
</html>'''


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path == '/':
            self._send_html(200, DASHBOARD_HTML)
        elif path == '/api/data':
            with _dashboard_lock:
                data = _dashboard_data.copy()
            self._send_json(200, data)
        else:
            self.send_error(404)

    def _send_json(self, code, data):
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False, default=str).encode('utf-8'))

    def _send_html(self, code, content):
        self.send_response(code)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(content.encode('utf-8'))


def start_dashboard_server(port: int = 8080):
    try:
        server = HTTPServer(('0.0.0.0', port), DashboardHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True, name="Dashboard-HTTP")
        thread.start()
        print(f"[Dashboard] 监控面板已启动: http://localhost:{port}")
        return server
    except Exception as e:
        print(f"[Dashboard] 启动失败: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description='实盘交易信号机器人 (OKX SDK + WebSocket)')
    parser.add_argument('--loop', action='store_true', help='持续监控循环（启用WebSocket实时价格）')
    parser.add_argument('--interval', type=int, default=3600, help='策略检测间隔秒数（默认3600=1小时）')
    parser.add_argument('--monitor-interval', type=int, default=1, help='移动止盈检查间隔秒数（默认1秒）')
    parser.add_argument('--threshold', type=float, default=PROB_THRESHOLD, help='信号概率阈值')
    parser.add_argument('--dry-run', action='store_true', help='强制干跑模式（仅输出信号，不下单）')
    parser.add_argument('--live', action='store_true', help='实盘环境自动交易（使用实盘 API Key）')
    parser.add_argument('--demo', action='store_true', help='演示环境自动交易（使用模拟盘 API Key，会真实下单到演示环境）')
    parser.add_argument('--offline', action='store_true', help='离线模式')
    parser.add_argument('--proxy', type=str, default=None, help='HTTP代理，如 http://127.0.0.1:7892')
    parser.add_argument('--ws-channel', type=str, default='candle1m', help='WebSocket K线频道 (candle1m/candle1s/candle5m)')
    parser.add_argument('--dashboard-port', type=int, default=8080, help='监控面板端口 (0=不启动)')
    parser.add_argument('--trailing-mode', type=str, default='basic',
                        help='止盈模式: basic/step/atr/partial/fixed_tp/time_decay/breakeven_first')
    parser.add_argument('--model-prefix', type=str, default='lr',
                        help='模型文件前缀 (xgb 或 lr)')
    parser.add_argument('--model-suffix', type=str, default='1h',
                        help='模型文件后缀 / 周期 (1h 或 h4 或 daily)')
    parser.add_argument('--no-private-ws', action='store_true',
                        help='禁用私有 WebSocket（orders/positions），改用 REST 兜底获取成交信息')
    parser.add_argument('--max-position-usdt', type=float, default=None,
                        help='单笔最大仓位名义价值（USDT），防止大账户开仓过大')
    parser.add_argument('--min-balance', type=float, default=50.0,
                        help='账户最小可用余额，低于此值跳过下单（默认50 USDT）')
    args = parser.parse_args()

    global MAX_POSITION_USDT, MIN_BALANCE, MODEL_PREFIX, MODEL_SUFFIX
    MAX_POSITION_USDT = args.max_position_usdt
    MIN_BALANCE = args.min_balance
    MODEL_PREFIX = args.model_prefix
    MODEL_SUFFIX = args.model_suffix

    print(f"[配置] 使用模型: {MODEL_PREFIX}_*_{MODEL_SUFFIX}_model.pkl")
    print(f"[配置] 信号阈值: {args.threshold}")

    threshold = args.threshold
    offline = args.offline

    # 环境选择：--live=实盘，--demo=演示环境真实下单，默认/--dry-run=演示环境干跑
    use_demo = not args.live
    dry_run = not (args.live or args.demo)
    flag = '1' if use_demo else '0'
    env_name = '演示/模拟盘' if use_demo else '实盘'

    if args.live and args.demo:
        print("[警告] 同时指定 --live 和 --demo，以 --live（实盘）为准")
        use_demo = False
        dry_run = False
        flag = '0'
        env_name = '实盘'

    if dry_run:
        print(f"[配置] 运行模式: {env_name} 干跑（仅输出信号，不下单）")
    else:
        print("\n" + "!"*60)
        print(f"!!! {env_name}自动交易已启用 !!!")
        print("!!! 订单将被发送至交易所 !!!")
        print("!"*60 + "\n")

    # 读取API凭证
    api_key = os.getenv('OKX_API_KEY', '')
    api_secret = os.getenv('OKX_SECRET', '')
    passphrase = os.getenv('OKX_PASSPHRASE', '')
    proxy = args.proxy or os.getenv('OKX_PROXY') or os.getenv('HTTP_PROXY') or os.getenv('http_proxy')

    # 初始化 OKX SDK
    market = MarketAPI(flag=flag, proxy=proxy) if not offline else None
    account = None
    trade = None

    def _set_client_timeout(client, timeout_seconds: float = 30.0):
        """设置 OKX SDK 底层 httpx 客户端超时"""
        if not _HAS_HTTPX:
            return
        try:
            client.timeout = httpx.Timeout(timeout_seconds, connect=10.0)
        except Exception as e:
            print(f"[初始化] 设置超时失败: {e}")

    if api_key and api_secret and passphrase:
        account = AccountAPI(api_key, api_secret, passphrase, flag=flag, proxy=proxy)
        trade = TradeAPI(api_key, api_secret, passphrase, flag=flag, proxy=proxy)
        # 增加读写超时，避免大订单或网络波动时超时
        _set_client_timeout(account, 30.0)
        _set_client_timeout(trade, 30.0)
        if market:
            _set_client_timeout(market, 15.0)
        print(f"[初始化] OKX API 凭证已加载 ({env_name})")
        # 检测账户持仓模式（单向/双向），决定下单是否传 posSide
        detect_account_position_mode(account)
        # 初始化杠杆（逐仓/全仓），否则下单可能报 51008 保证金不足
        init_okx_leverage(account, td_mode=RC['td_mode'])
        # 初始化交易记录器
        init_trade_recorder()
        # 启动私有 WebSocket，用实际成交价/手续费修正交易记录
        global _private_ws_feed
        if not offline and not dry_run and not args.no_private_ws:
            _private_ws_feed = OKXPrivateWSFeed(
                api_key=api_key,
                secret=api_secret,
                passphrase=passphrase,
                inst_id=INST_ID,
                simulated=use_demo,
                proxy=proxy,
                on_order_fill=_on_order_fill,
            )
            if _private_ws_feed.start():
                if _private_ws_feed.wait_for_connection(timeout=15):
                    print("[初始化] 私有 WebSocket (orders/positions) 已连接")
                else:
                    print("[警告] 私有 WebSocket 未能在15秒内连接，成交数据将通过 REST 兜底")
        elif dry_run:
            print("[初始化] 干跑模式：跳过私有 WebSocket（无真实订单）")
        elif args.no_private_ws:
            print("[初始化] 已禁用私有 WebSocket，成交数据通过 REST 兜底")
        # 诊断输出：当前可开最大数量
        max_avail = get_max_avail_size(account, RC['td_mode'])
        if max_avail:
            print(f"[诊断] 当前可开最大: {max_avail}")
    else:
        print("[初始化] 未找到API凭证，仅以公共数据模式运行")

    if not offline and market:
        print("[初始化] 正在测试行情数据连接...")
        try:
            resp = market.get_ticker(instId=INST_ID)
            if resp.get('code') != '0':
                raise Exception(resp.get('msg', 'Unknown'))
            price = resp['data'][0]['last']
            print(f"[初始化] OKX REST连接正常，最新价格: {float(price):,.2f}")
        except Exception as e:
            print(f"[致命错误] 无法获取行情数据: {e}")
            print("[提示] 1. 确认代理软件已开启")
            print("[提示] 2. 确认代理端口正确")
            print("[提示] 3. 如果在中国大陆且代理无效，使用 --offline 模式")
            sys.exit(1)
    elif offline:
        print("[初始化] 离线模式：无网络连接")
        for f in [f'{DATA_PREFIX}_weekly.csv', f'{DATA_PREFIX}_daily.csv', f'{DATA_PREFIX}_4h.csv', f'{DATA_PREFIX}_1h.csv']:
            if not os.path.exists(f):
                print(f"[致命错误] 找不到本地文件: {f}")
                sys.exit(1)

    # 启动 WebSocket 实时价格监控
    ws_feed = None
    if not offline and WEBSOCKET_AVAILABLE:
        ws_feed = OKXOfficialWSFeed(
            inst_id=INST_ID,
            channel=args.ws_channel,
            simulated=use_demo  # demo/live 环境一致
        )
        ws_feed.start()
        print(f"[初始化] 等待 WebSocket 价格推送 (频道: {args.ws_channel})...")
        if ws_feed.wait_for_price(timeout=30):
            with _ws_lock:
                p = _ws_price_state['latest_price']
            print(f"[初始化] WebSocket 价格就绪: {p:,.2f}")
        else:
            print("[警告] WebSocket 未能在30秒内推送价格，将使用 REST API 降级")
    elif not WEBSOCKET_AVAILABLE and not offline:
        print("[初始化] okx SDK 的 websocket 模块不可用，跳过 WebSocket 实时推送")
        print("         请升级 python-okx: pip install --upgrade python-okx")

    # 初始化止盈引擎
    set_trailing_engine(args.trailing_mode)

    # 启动 Dashboard HTTP 服务（必须在阻塞循环之前）
    dashboard_server = None
    if args.dashboard_port > 0:
        dashboard_server = start_dashboard_server(args.dashboard_port)

    if args.loop:
        run_monitor_loop(
            market=market,
            account=account,
            trade=trade,
            dry_run=dry_run,
            threshold=threshold,
            offline=offline,
            strategy_interval=args.interval,
            monitor_interval=args.monitor_interval,
            ws_feed=ws_feed
        )
    else:
        run_once(market, account, trade, dry_run=dry_run, threshold=threshold, offline=offline)

    # 清理
    if ws_feed:
        ws_feed.stop()
    if _private_ws_feed:
        _private_ws_feed.stop()
    if dashboard_server:
        dashboard_server.shutdown()


if __name__ == '__main__':
    main()
