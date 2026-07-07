"""
网格交易引擎

在横盘震荡行情中，按价格区间挂限价单，低买高卖赚取波动收益。
支持模拟模式（paper）和 OKX 模拟盘/实盘模式（live）。
"""
import math
import os
import json
import time
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple


class GridTrader:
    """
    双向网格交易器

    在当前价格上下建立等差网格：
    - 当前价下方挂买单（posSide=long）
    - 当前价上方挂卖单（posSide=short）
    - 买单成交后，在上方相邻网格补卖单
    - 卖单成交后，在下方相邻网格补买单

    当价格突破区间时，触发止损：取消所有挂单，市价平掉净仓位。
    """

    def __init__(self,
                 upper_price: float,
                 lower_price: float,
                 grid_count: int,
                 lots_per_grid: int,
                 mode: str = 'paper',
                 breakout_stop_pct: float = 0.01,
                 max_holding_hours: float = 24,
                 inst_id: str = 'ETH-USDT-SWAP',
                 contract_size: float = 0.1,
                 td_mode: str = 'isolated',
                 leverage: float = 3.0,
                 max_margin_usdt: Optional[float] = None,
                 max_net_lots: Optional[int] = None,
                 current_price: Optional[float] = None,
                 pos_mode: str = 'long_short_mode',
                 trade_recorder=None):
        if grid_count < 3:
            raise ValueError("grid_count 至少为 3")
        if upper_price <= lower_price:
            raise ValueError("upper_price 必须大于 lower_price")

        self.upper_price = float(upper_price)
        self.lower_price = float(lower_price)
        self.grid_count = int(grid_count)
        self.mode = mode
        self.breakout_stop_pct = float(breakout_stop_pct)
        self.max_holding_hours = float(max_holding_hours)
        self.inst_id = inst_id
        self.contract_size = float(contract_size)
        self.td_mode = td_mode
        self.leverage = float(leverage)
        self.max_margin_usdt = max_margin_usdt
        self.max_net_lots = max_net_lots
        self.pos_mode = pos_mode
        self.trade_recorder = trade_recorder
        self._open_trade_id: Optional[str] = None

        self.grid_spacing = (self.upper_price - self.lower_price) / self.grid_count
        self.grid_prices = [
            round(self.lower_price + i * self.grid_spacing, 2)
            for i in range(self.grid_count + 1)
        ]

        # 根据资金约束计算实际每格张数
        self.lots_per_grid = self._calculate_constrained_lots(
            int(lots_per_grid), current_price
        )

        self.active_orders: Dict[str, Dict] = {}   # order_id -> {side, price, grid_idx}
        self.filled_orders: List[Dict] = []        # 成交记录
        self.net_lots = 0                          # 净持仓张数（正=多，负=空）
        self.total_filled_pairs = 0                # 完整低买高卖循环次数
        self.created_at = datetime.now()
        self.last_reset_time = datetime.now()
        self.closed = False
        self.grid_id = str(uuid.uuid4())[:8]

    def _calculate_constrained_lots(self, desired_lots: int, current_price: Optional[float]) -> int:
        """根据保证金和净仓位约束，计算实际每格张数"""
        desired_lots = max(1, int(desired_lots))
        center = float(current_price) if current_price is not None else (self.upper_price + self.lower_price) / 2
        constraints = [desired_lots]

        # 1. 保证金约束：假设所有网格订单都可能成交
        if self.max_margin_usdt is not None and self.max_margin_usdt > 0 and self.leverage > 0:
            avg_price = sum(self.grid_prices) / len(self.grid_prices)
            max_lots_margin = int(self.max_margin_usdt * self.leverage /
                                  (avg_price * self.contract_size * self.grid_count))
            if max_lots_margin < desired_lots:
                constraints.append(max(0, max_lots_margin))
                required = avg_price * desired_lots * self.contract_size * self.grid_count / self.leverage
                print(f"[网格-资金] 保证金约束: 目标{desired_lots}张需约{required:.2f}USDT，"
                      f"上限{self.max_margin_usdt:.2f}USDT，最大允许{max_lots_margin}张/格")

        # 2. 净仓位约束：价格打到一边边缘时最大净持仓
        if self.max_net_lots is not None and self.max_net_lots > 0:
            max_lots_net = int(self.max_net_lots / math.ceil(self.grid_count / 2))
            if max_lots_net < desired_lots:
                constraints.append(max(0, max_lots_net))
                edge_lots = math.ceil(self.grid_count / 2) * desired_lots
                print(f"[网格-资金] 净仓位约束: 边缘持仓{edge_lots}张，"
                      f"上限{self.max_net_lots}张，最大允许{max_lots_net}张/格")

        actual = min(constraints)
        if actual < desired_lots:
            print(f"[网格-资金] 每格张数由 {desired_lots} 调整为 {actual}")
        if actual <= 0:
            print(f"[网格-资金] 警告: 资金/仓位约束下无法创建网格 (每格张数={actual})")
        return int(actual)

    def initialize_orders(self, trade=None, current_price: Optional[float] = None):
        """根据当前价格，在下方挂买单、上方挂卖单"""
        if self.lots_per_grid <= 0:
            print("[网格-资金] 每格张数为 0，跳过挂单")
            self.closed = True
            return
        if current_price is None:
            current_price = self.grid_prices[len(self.grid_prices) // 2]

        # 清理已有挂单
        self.close_all(trade, close_position=False)
        self.closed = False
        self.last_reset_time = datetime.now()

        print(f"\n[网格] 初始化网格 | ID:{self.grid_id} | 区间:[{self.lower_price:,.2f}, {self.upper_price:,.2f}] | "
              f"格数:{self.grid_count} | 间距:{self.grid_spacing:,.2f} | 每格:{self.lots_per_grid}张 | 当前价:{current_price:,.2f}")

        for idx, price in enumerate(self.grid_prices):
            if price < current_price:
                self._place_limit(trade, 'buy', price, idx)
            elif price > current_price:
                self._place_limit(trade, 'sell', price, idx)

    def _reset_grid(self, trade=None, current_price: Optional[float] = None):
        """按最新价格重建网格"""
        print("[网格] 重建网格...")
        self.net_lots = 0
        self.filled_orders.clear()
        self.total_filled_pairs = 0
        self.initialize_orders(trade, current_price)

    # ------------------------------------------------------------------
    # 挂单
    # ------------------------------------------------------------------
    def _place_limit(self, trade, side: str, price: float, grid_idx: int) -> Optional[str]:
        """挂一个限价单，返回 order_id"""
        # 避免同一价位重复挂单
        for o in self.active_orders.values():
            if abs(o['price'] - price) < 1e-6 and o['side'] == side:
                return None

        if self.mode == 'paper':
            order_id = f"paper-{self.grid_id}-{side}-{grid_idx}-{int(time.time()*1000)}"
            print(f"[网格-模拟] 挂单: {side} {self.lots_per_grid}张 @ {price:,.2f}")
        else:
            if trade is None:
                print("[网格-错误] live 模式必须传入 trade API")
                return None
            pos_side = 'long' if side == 'buy' else 'short'
            try:
                order_kwargs = {
                    'instId': self.inst_id,
                    'tdMode': self.td_mode,
                    'side': side,
                    'ordType': 'limit',
                    'sz': str(self.lots_per_grid),
                    'px': str(price),
                }
                if self.pos_mode == 'long_short_mode':
                    order_kwargs['posSide'] = pos_side
                resp = trade.place_order(**order_kwargs)
                if resp.get('code') != '0':
                    print(f"[网格-交易] 挂单失败: {resp}")
                    return None
                data = resp.get('data', [{}])[0]
                if data.get('sCode') and data.get('sCode') != '0':
                    print(f"[网格-交易] 挂单失败 [{data.get('sCode')}]: {data.get('sMsg', data)}")
                    return None
                order_id = data.get('ordId')
                if not order_id:
                    print(f"[网格-交易] 挂单返回异常: {resp}")
                    return None
                print(f"[网格-交易] 挂单: {side} {self.lots_per_grid}张 @ {price:,.2f}, ID:{order_id}")
            except Exception as e:
                print(f"[网格-交易] 挂单异常: {e}")
                return None

        self.active_orders[order_id] = {
            'side': side,
            'price': float(price),
            'grid_idx': grid_idx,
            'placed_at': datetime.now().isoformat(),
        }
        return order_id

    # ------------------------------------------------------------------
    # 价格更新 / 成交检测
    # ------------------------------------------------------------------
    def on_price_update(self,
                        current_price: float,
                        high: Optional[float] = None,
                        low: Optional[float] = None,
                        trade=None,
                        keep_reverse_position: bool = False):
        """每次价格更新时调用，检查成交、止损、超时"""
        if self.closed:
            return

        # 1. 突破止损
        if self._check_breakout(current_price):
            print(f"[网格] 价格突破区间 {self._breakout_side(current_price)}，触发止损")
            self.close_all(trade, current_price=current_price,
                           keep_reverse_position=keep_reverse_position,
                           close_reason='ranging + grid breakout stop')
            return

        # 2. 运行超时重建
        if self._is_expired():
            print("[网格] 运行时间超过限制，按最新价重建网格")
            self._reset_grid(trade, current_price)
            return

        high = high if high is not None else current_price
        low = low if low is not None else current_price

        # 3. 检测哪些限价单被触发
        filled_ids = []
        for order_id, order in list(self.active_orders.items()):
            price = order['price']
            side = order['side']

            triggered = False
            if side == 'buy' and low <= price:
                triggered = True
            elif side == 'sell' and high >= price:
                triggered = True

            if triggered:
                self._on_fill(trade, order_id, order, current_price)
                filled_ids.append(order_id)

        for oid in filled_ids:
            self.active_orders.pop(oid, None)

    def _on_fill(self, trade, order_id: str, order: Dict, current_price: float):
        """处理单个网格成交"""
        side = order['side']
        price = order['price']
        grid_idx = order['grid_idx']

        prev_net_lots = self.net_lots

        self.filled_orders.append({
            'side': side,
            'price': price,
            'lots': self.lots_per_grid,
            'time': datetime.now().isoformat(),
        })

        if side == 'buy':
            self.net_lots += self.lots_per_grid
        else:
            self.net_lots -= self.lots_per_grid

        print(f"[网格] 成交: {side} {self.lots_per_grid}张 @ {price:,.2f}, 净仓位:{self.net_lots}张")

        # 记录网格仓位变化
        if self.trade_recorder:
            if prev_net_lots == 0 and self.net_lots != 0:
                # 新建网格净仓位
                direction = 'long' if self.net_lots > 0 else 'short'
                open_reason = f"ranging + grid limit {side} triggered"
                self._open_trade_id = self.trade_recorder.record_open(
                    strategy='grid',
                    direction=direction,
                    open_price=price,
                    position_size_lots=abs(self.net_lots),
                    open_reason=open_reason,
                    grid_id=self.grid_id,
                )
            elif self.net_lots == 0 and prev_net_lots != 0 and self._open_trade_id:
                # 网格净仓位完全平仓（配对完成）
                pnl = self.get_pnl(price)
                close_reason = "ranging + grid pair closed"
                self.trade_recorder.record_close(self._open_trade_id, price, close_reason, pnl=pnl)
                self._open_trade_id = None

        # 在对侧相邻网格补单
        if side == 'buy':
            sell_idx = grid_idx + 1
            if sell_idx <= self.grid_count:
                self._place_limit(trade, 'sell', self.grid_prices[sell_idx], sell_idx)
        else:
            buy_idx = grid_idx - 1
            if buy_idx >= 0:
                self._place_limit(trade, 'buy', self.grid_prices[buy_idx], buy_idx)

        # 统计完整配对（相邻网格一买一卖）
        self._count_filled_pairs()

    def _count_filled_pairs(self):
        """统计完成的低买高卖循环次数（简化估算）"""
        # 找到相邻 grid 上 buy 和 sell 都成交的次数
        buy_prices = set(o['price'] for o in self.filled_orders if o['side'] == 'buy')
        sell_prices = set(o['price'] for o in self.filled_orders if o['side'] == 'sell')
        pairs = 0
        for i in range(self.grid_count):
            lower = self.grid_prices[i]
            upper = self.grid_prices[i + 1]
            if lower in buy_prices and upper in sell_prices:
                pairs += 1
        self.total_filled_pairs = pairs

    # ------------------------------------------------------------------
    # 止损 / 平仓
    # ------------------------------------------------------------------
    def _check_breakout(self, current_price: float) -> bool:
        upper_stop = self.upper_price * (1 + self.breakout_stop_pct)
        lower_stop = self.lower_price * (1 - self.breakout_stop_pct)
        return current_price > upper_stop or current_price < lower_stop

    def _breakout_side(self, current_price: float) -> str:
        if current_price > self.upper_price * (1 + self.breakout_stop_pct):
            return '向上突破'
        return '向下突破'

    def _is_expired(self) -> bool:
        return datetime.now() - self.last_reset_time > timedelta(hours=self.max_holding_hours)

    def close_all(self, trade=None, close_position: bool = True,
                  current_price: Optional[float] = None,
                  keep_reverse_position: bool = False,
                  close_reason: str = 'ranging + grid close'):
        """取消所有挂单，可选市价平掉净仓位"""
        if self.mode == 'live' and trade:
            for order_id in list(self.active_orders.keys()):
                try:
                    trade.cancel_order(instId=self.inst_id, ordId=order_id)
                    print(f"[网格-交易] 已取消挂单: {order_id}")
                except Exception as e:
                    print(f"[网格-交易] 取消挂单失败 {order_id}: {e}")
        else:
            if self.active_orders:
                print(f"[网格-模拟] 取消 {len(self.active_orders)} 个挂单")

        self.active_orders.clear()

        # 决定是否保留反向仓位
        actual_close_position = close_position
        if keep_reverse_position and current_price is not None and self.net_lots != 0:
            upper_stop = self.upper_price * (1 + self.breakout_stop_pct)
            lower_stop = self.lower_price * (1 - self.breakout_stop_pct)
            breakout_up = current_price > upper_stop
            breakout_down = current_price < lower_stop
            # 保留与突破方向相反的仓位：向上突破保留空头，向下突破保留多头
            if (breakout_up and self.net_lots < 0) or (breakout_down and self.net_lots > 0):
                actual_close_position = False
                side_str = '空头' if self.net_lots < 0 else '多头'
                print(f"[网格] 保留反向{side_str}仓位 {abs(self.net_lots)} 张，不市价平仓")

        if actual_close_position and self.net_lots != 0:
            close_price = current_price
            if trade and self.mode == 'live':
                side = 'sell' if self.net_lots > 0 else 'buy'
                pos_side = 'long' if self.net_lots > 0 else 'short'
                try:
                    order_kwargs = {
                        'instId': self.inst_id,
                        'tdMode': self.td_mode,
                        'side': side,
                        'ordType': 'market',
                        'sz': str(abs(self.net_lots)),
                    }
                    if self.pos_mode == 'long_short_mode':
                        order_kwargs['posSide'] = pos_side
                    resp = trade.place_order(**order_kwargs)
                    if resp.get('code') != '0':
                        print(f"[网格-交易] 市价平仓失败: {resp}")
                    else:
                        data = resp.get('data', [{}])[0]
                        if data.get('sCode') and data.get('sCode') != '0':
                            print(f"[网格-交易] 市价平仓失败 [{data.get('sCode')}]: {data.get('sMsg', data)}")
                        else:
                            print(f"[网格-交易] 已市价平仓: {side} {abs(self.net_lots)}张")
                except Exception as e:
                    print(f"[网格-交易] 市价平仓异常: {e}")
            else:
                side_label = '多头' if self.net_lots > 0 else '空头'
                print(f"[网格-模拟] 平仓{side_label}持仓: {abs(self.net_lots)}张")
                if close_price is None:
                    close_price = (self.upper_price + self.lower_price) / 2

            # 记录网格平仓
            if self.trade_recorder and self._open_trade_id:
                pnl = self.get_pnl(close_price) if close_price else 0.0
                self.trade_recorder.record_close(self._open_trade_id, close_price, close_reason, pnl=pnl)
                self._open_trade_id = None

            self.net_lots = 0

        self.closed = True
        print(f"[网格] 网格已关闭 | 总成交配对:{self.total_filled_pairs} | 净仓位:{self.net_lots}张")

    # ------------------------------------------------------------------
    # 状态查询 / 持久化
    # ------------------------------------------------------------------
    def is_active(self) -> bool:
        return not self.closed

    def get_pnl(self, current_price: float) -> float:
        """
        估算网格策略累计盈亏（含已实现现金流 + 净仓位市值）。

        计算逻辑：
        - 每次买入视为现金流出：-price * lots * contract_size
        - 每次卖出视为现金流入：+price * lots * contract_size
        - 剩余净仓位按 current_price 估值：net_lots * current_price * contract_size
        """
        if current_price is None:
            return 0.0
        cash_flow = 0.0
        for o in self.filled_orders:
            signed = -1.0 if o['side'] == 'buy' else 1.0
            cash_flow += signed * o['price'] * o['lots'] * self.contract_size
        position_value = self.net_lots * current_price * self.contract_size
        return cash_flow + position_value

    def estimated_margin(self) -> float:
        """估算当前网格已占用保证金"""
        notional = sum(o['price'] * o['lots'] * self.contract_size for o in self.filled_orders)
        return notional / self.leverage if self.leverage > 0 else 0.0

    def net_position_avg_price(self) -> float:
        """计算当前净持仓的平均成交价"""
        if self.net_lots == 0:
            return 0.0
        if self.net_lots > 0:
            fills = [o for o in self.filled_orders if o['side'] == 'buy']
        else:
            fills = [o for o in self.filled_orders if o['side'] == 'sell']
        total_lots = sum(o['lots'] for o in fills)
        if total_lots == 0:
            return 0.0
        return sum(o['price'] * o['lots'] for o in fills) / total_lots

    def summary(self) -> Dict:
        return {
            'grid_id': self.grid_id,
            'mode': self.mode,
            'upper_price': self.upper_price,
            'lower_price': self.lower_price,
            'grid_count': self.grid_count,
            'lots_per_grid': self.lots_per_grid,
            'net_lots': self.net_lots,
            'active_orders': len(self.active_orders),
            'filled_orders': len(self.filled_orders),
            'filled_pairs': self.total_filled_pairs,
            'estimated_margin': self.estimated_margin(),
            'max_margin_usdt': self.max_margin_usdt,
            'max_net_lots': self.max_net_lots,
            'created_at': self.created_at.isoformat(),
            'closed': self.closed,
        }

    def to_dict(self) -> Dict:
        """序列化状态到字典"""
        return {
            'grid_id': self.grid_id,
            'upper_price': self.upper_price,
            'lower_price': self.lower_price,
            'grid_count': self.grid_count,
            'lots_per_grid': self.lots_per_grid,
            'mode': self.mode,
            'breakout_stop_pct': self.breakout_stop_pct,
            'max_holding_hours': self.max_holding_hours,
            'inst_id': self.inst_id,
            'contract_size': self.contract_size,
            'td_mode': self.td_mode,
            'leverage': self.leverage,
            'max_margin_usdt': self.max_margin_usdt,
            'max_net_lots': self.max_net_lots,
            'pos_mode': self.pos_mode,
            'active_orders': self.active_orders,
            'filled_orders': self.filled_orders,
            'net_lots': self.net_lots,
            'total_filled_pairs': self.total_filled_pairs,
            'created_at': self.created_at.isoformat(),
            'last_reset_time': self.last_reset_time.isoformat(),
            'closed': self.closed,
            'open_trade_id': self._open_trade_id or '',
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'GridTrader':
        """从字典恢复状态"""
        trader = cls(
            upper_price=data['upper_price'],
            lower_price=data['lower_price'],
            grid_count=data['grid_count'],
            lots_per_grid=data['lots_per_grid'],
            mode=data.get('mode', 'paper'),
            breakout_stop_pct=data.get('breakout_stop_pct', 0.01),
            max_holding_hours=data.get('max_holding_hours', 24),
            inst_id=data.get('inst_id', 'ETH-USDT-SWAP'),
            contract_size=data.get('contract_size', 0.1),
            td_mode=data.get('td_mode', 'isolated'),
            leverage=data.get('leverage', 3.0),
            max_margin_usdt=data.get('max_margin_usdt'),
            max_net_lots=data.get('max_net_lots'),
            pos_mode=data.get('pos_mode', 'long_short_mode'),
        )
        trader.grid_id = data.get('grid_id', trader.grid_id)
        trader.active_orders = data.get('active_orders', {})
        trader.filled_orders = data.get('filled_orders', [])
        trader.net_lots = data.get('net_lots', 0)
        trader.total_filled_pairs = data.get('total_filled_pairs', 0)
        trader.created_at = datetime.fromisoformat(data['created_at'])
        trader.last_reset_time = datetime.fromisoformat(data.get('last_reset_time', data['created_at']))
        trader.closed = data.get('closed', False)
        trader._open_trade_id = data.get('open_trade_id') or None
        return trader

    def save_state(self, filepath: str):
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[网格] 保存状态失败: {e}")

    @classmethod
    def load_state(cls, filepath: str) -> Optional['GridTrader']:
        if not os.path.exists(filepath):
            return None
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return cls.from_dict(data)
        except Exception as e:
            print(f"[网格] 加载状态失败: {e}")
            return None
