"""
统一止盈引擎模块
实盘与回测共用，确保开平仓逻辑一致
"""
from typing import Dict, Optional, Tuple
from datetime import datetime


class TrailingStopEngine:
    """
    统一止盈引擎
    支持模式: basic, step, atr, partial, fixed_tp, time_decay, breakeven_first
    """

    MODES = ['basic', 'step', 'atr', 'partial', 'fixed_tp', 'time_decay', 'breakeven_first']

    def __init__(self, mode: str = 'basic', config: Optional[Dict] = None):
        if mode not in self.MODES:
            raise ValueError(f"Unknown trailing mode: {mode}. Available: {self.MODES}")
        self.mode = mode
        self.config = config or self._default_config(mode)

    @staticmethod
    def _default_config(mode: str) -> Dict:
        configs = {
            'basic': {'activation': 0.01, 'stop_pct': 0.03, 'min_profit_pct': 0.01},
            'step': {
                'steps': [
                    {'profit': 0.02, 'drawdown': 0.00},
                    {'profit': 0.05, 'drawdown': 0.025},
                    {'profit': 0.10, 'drawdown': 0.015},
                    {'profit': 0.20, 'drawdown': 0.010},
                ],
                'min_profit_pct': 0.01,
            },
            'atr': {
                'atr_period': 14, 'activation_mult': 1.0, 'stop_mult': 1.5,
                'min_stop_pct': 0.015, 'min_profit_pct': 0.01,
            },
            'partial': {
                'tps': [
                    {'profit': 0.02, 'ratio': 0.3},
                    {'profit': 0.04, 'ratio': 0.3},
                    {'profit': 0.06, 'ratio': 0.2},
                ],
                'final_mode': 'step',
            },
            'fixed_tp': {
                'take_profit_pct': 0.08,
                'trailing_config': {'activation': 0.01, 'stop_pct': 0.03, 'min_profit_pct': 0.01},
            },
            'time_decay': {
                'base_mode': 'step', 'decay_bars': 24, 'decay_rate': 0.05,
            },
            'breakeven_first': {
                'breakeven_profit': 0.02,
                'trailing_config': {'activation': 0.01, 'stop_pct': 0.03, 'min_profit_pct': 0.01},
            },
        }
        return configs.get(mode, {})

    def check(self, position_state: Dict, current_price: float,
              high: float, low: float, candle: Optional[Dict] = None,
              bar_index: int = 0) -> Tuple[bool, float, str, float]:
        """
        检查止盈条件（与框架无关，实盘/回测共用）

        Args:
            position_state: 持仓状态 dict，需包含:
                - side: 'long' / 'short'
                - entry_price: float
                - size: float
                - extreme_price: float (可选，首次调用时会初始化)
                - trailing_activated: bool (可选)
                - partial_triggered: list (可选)
                - entry_bar_index: int (可选，用于time_decay)
                - entry_time: str ISO format (可选，用于time_decay)
            current_price: 当前价格
            high: 当前K线最高价
            low: 当前K线最低价
            candle: K线数据 dict，用于ATR模式
            bar_index: 当前K线索引，用于time_decay

        Returns:
            (triggered, effective_sl, reason, reduce_ratio)
            triggered: bool - 是否触发
            effective_sl: float - 有效止损价
            reason: str - 触发原因
            reduce_ratio: float - 0=全平, >0且<1=减仓比例
        """
        side = position_state.get('side', '')
        entry_price = float(position_state.get('entry_price', 0))
        if side not in ('long', 'short') or entry_price == 0:
            return False, 0.0, '', 0.0

        # 更新极值价
        if side == 'long':
            profit_pct = (current_price - entry_price) / entry_price
            extreme_price = max(position_state.get('extreme_price', entry_price), high)
        else:
            profit_pct = (entry_price - current_price) / entry_price
            extreme_price = min(position_state.get('extreme_price', entry_price), low)

        position_state['extreme_price'] = extreme_price

        if self.mode == 'basic':
            triggered, sl, reason = self._check_basic(position_state, side, entry_price, extreme_price, current_price, profit_pct)
        elif self.mode == 'step':
            triggered, sl, reason = self._check_step(position_state, side, entry_price, extreme_price, current_price, profit_pct)
        elif self.mode == 'atr':
            triggered, sl, reason = self._check_atr(position_state, side, entry_price, extreme_price, current_price, profit_pct, candle)
        elif self.mode == 'partial':
            triggered, sl, reason = self._check_partial(position_state, side, entry_price, extreme_price, current_price, profit_pct)
        elif self.mode == 'fixed_tp':
            triggered, sl, reason = self._check_fixed_tp(position_state, side, entry_price, extreme_price, current_price, profit_pct)
        elif self.mode == 'time_decay':
            triggered, sl, reason = self._check_time_decay(position_state, side, entry_price, extreme_price, current_price, profit_pct, bar_index)
        elif self.mode == 'breakeven_first':
            triggered, sl, reason = self._check_breakeven_first(position_state, side, entry_price, extreme_price, current_price, profit_pct)
        else:
            return False, 0.0, '', 0.0

        # partial 模式返回减仓比例
        reduce_ratio = 0.0
        if reason.startswith('partial_tp_'):
            reduce_ratio = position_state.get('partial_reduce_ratio', 0.0)

        return triggered, sl, reason, reduce_ratio

    def _sl_long(self, extreme: float, drawdown: float, entry: float, min_profit: float) -> float:
        return max(extreme * (1 - drawdown), entry * (1 + min_profit))

    def _sl_short(self, extreme: float, drawdown: float, entry: float, min_profit: float) -> float:
        return min(extreme * (1 + drawdown), entry * (1 - min_profit))

    def _check_basic(self, state, side, entry_price, extreme_price, current_price, profit_pct):
        cfg = self.config
        activated = state.get('trailing_activated', False)
        if not activated and profit_pct >= cfg['activation']:
            activated = True
            state['trailing_activated'] = True
        if activated:
            dd = cfg['stop_pct']
            mp = cfg.get('min_profit_pct', 0.01)
            sl = self._sl_long(extreme_price, dd, entry_price, mp) if side == 'long' else self._sl_short(extreme_price, dd, entry_price, mp)
            triggered = (current_price <= sl) if side == 'long' else (current_price >= sl)
            if triggered:
                return True, sl, 'trailing_stop'
        return False, 0.0, ''

    def _check_step(self, state, side, entry_price, extreme_price, current_price, profit_pct):
        cfg = self.config
        steps = cfg['steps']
        effective_drawdown = cfg.get('default_drawdown', 0.03)
        current_step = None
        for step in steps:
            if profit_pct >= step['profit']:
                effective_drawdown = step['drawdown']
                current_step = step
        if current_step:
            state['trailing_step'] = current_step['profit']
        if profit_pct < steps[0]['profit']:
            return False, 0.0, ''
        mp = cfg.get('min_profit_pct', 0.01)
        sl = self._sl_long(extreme_price, effective_drawdown, entry_price, mp) if side == 'long' else self._sl_short(extreme_price, effective_drawdown, entry_price, mp)
        triggered = (current_price <= sl) if side == 'long' else (current_price >= sl)
        if triggered:
            step_label = current_step['profit'] if current_step else 'unknown'
            return True, sl, f'step_stop_{step_label}'
        return False, 0.0, ''

    def _check_atr(self, state, side, entry_price, extreme_price, current_price, profit_pct, candle):
        cfg = self.config
        atr = float(candle.get('atr', 0)) if candle else 0
        if atr <= 0:
            return self._check_basic(state, side, entry_price, extreme_price, current_price, profit_pct)
        activation_pct = max(atr * cfg['activation_mult'] / entry_price, 0.005)
        stop_pct = max(atr * cfg['stop_mult'] / entry_price, cfg['min_stop_pct'])
        activated = state.get('trailing_activated', False)
        if not activated and profit_pct >= activation_pct:
            activated = True
            state['trailing_activated'] = True
        if activated:
            mp = cfg.get('min_profit_pct', 0.01)
            sl = self._sl_long(extreme_price, stop_pct, entry_price, mp) if side == 'long' else self._sl_short(extreme_price, stop_pct, entry_price, mp)
            triggered = (current_price <= sl) if side == 'long' else (current_price >= sl)
            if triggered:
                return True, sl, 'atr_trailing_stop'
        return False, 0.0, ''

    def _check_partial(self, state, side, entry_price, extreme_price, current_price, profit_pct):
        cfg = self.config
        tps = cfg['tps']
        triggered_levels = state.get('partial_triggered', [])
        for tp in tps:
            level_id = f"tp_{tp['profit']}"
            if level_id not in triggered_levels and profit_pct >= tp['profit']:
                triggered_levels.append(level_id)
                state['partial_triggered'] = triggered_levels
                state['partial_reduce_ratio'] = tp['ratio']
                return True, current_price, f'partial_tp_{tp["profit"]}'
        remaining = 1.0
        for triggered in triggered_levels:
            for tp in tps:
                if triggered == f"tp_{tp['profit']}":
                    remaining -= tp['ratio']
        if remaining <= 0.01:
            return False, 0.0, ''
        final_mode = cfg.get('final_mode', 'step')
        old = self.config
        self.config = self._default_config(final_mode)
        if final_mode == 'step':
            triggered, sl, reason = self._check_step(state, side, entry_price, extreme_price, current_price, profit_pct)
        else:
            triggered, sl, reason = self._check_basic(state, side, entry_price, extreme_price, current_price, profit_pct)
        self.config = old
        if triggered:
            return True, sl, reason
        return False, 0.0, ''

    def _check_fixed_tp(self, state, side, entry_price, extreme_price, current_price, profit_pct):
        cfg = self.config
        if profit_pct >= cfg['take_profit_pct']:
            sl = entry_price * (1 + cfg['take_profit_pct']) if side == 'long' else entry_price * (1 - cfg['take_profit_pct'])
            return True, sl, 'take_profit'
        old = self.config
        self.config = cfg['trailing_config']
        result = self._check_basic(state, side, entry_price, extreme_price, current_price, profit_pct)
        self.config = old
        return result

    def _check_time_decay(self, state, side, entry_price, extreme_price, current_price, profit_pct, bar_index):
        cfg = self.config
        entry_bar = state.get('entry_bar_index', 0)
        holding_bars = bar_index - entry_bar
        base_mode = cfg.get('base_mode', 'step')
        old = self.config
        self.config = self._default_config(base_mode)
        if base_mode == 'step':
            decayed = dict(self.config)
            if 'steps' in decayed:
                decayed['steps'] = [dict(s) for s in decayed['steps']]
            if holding_bars > cfg['decay_bars']:
                extra = holding_bars - cfg['decay_bars']
                reduction = min(0.5, extra * cfg['decay_rate'])
                for step in decayed['steps']:
                    if step['drawdown'] > 0:
                        step['drawdown'] *= (1 - reduction)
            self.config = decayed
            triggered, sl, reason = self._check_step(state, side, entry_price, extreme_price, current_price, profit_pct)
        else:
            triggered, sl, reason = self._check_basic(state, side, entry_price, extreme_price, current_price, profit_pct)
        self.config = old
        if triggered:
            return True, sl, f'time_decay_{reason}'
        return False, 0.0, ''

    def _check_breakeven_first(self, state, side, entry_price, extreme_price, current_price, profit_pct):
        cfg = self.config
        if profit_pct >= cfg['breakeven_profit']:
            if side == 'long':
                if current_price <= entry_price * 1.001:
                    return True, entry_price * 1.001, 'breakeven_stop'
            else:
                if current_price >= entry_price * 0.999:
                    return True, entry_price * 0.999, 'breakeven_stop'
        old = self.config
        self.config = cfg['trailing_config']
        result = self._check_basic(state, side, entry_price, extreme_price, current_price, profit_pct)
        self.config = old
        return result
