"""
CCXT Exchange Client Wrapper
Handles data fetching and order execution for Binance Futures
"""
import ccxt
import pandas as pd
from typing import Optional, Dict, List
import logging

from config import EXCHANGE_CONFIG, SYMBOL, TIMEFRAMES, RISK_CONFIG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExchangeClient:
    """
    交易所客户端封装
    """

    def __init__(self):
        self.config = EXCHANGE_CONFIG.copy()
        self.exchange = self._init_exchange()
        self.symbol = SYMBOL
        self.leverage_set = False

    def _init_exchange(self) -> ccxt.Exchange:
        """初始化CCXT交易所实例"""
        exchange_id = self.config['exchange_id']
        exchange_class = getattr(ccxt, exchange_id)

        exchange = exchange_class({
            'apiKey': self.config['api_key'],
            'secret': self.config['api_secret'],
            'enableRateLimit': True,
            'options': self.config.get('options', {}),
            'sandbox': self.config.get('sandbox', True),
        })

        if self.config.get('sandbox', True):
            exchange.set_sandbox_mode(True)
            logger.info("已启用模拟盘模式")

        return exchange

    def load_markets(self):
        """加载市场数据"""
        self.exchange.load_markets()
        logger.info(f"市场数据已加载，交易对: {self.symbol}")

    def set_leverage(self):
        """设置合约杠杆"""
        try:
            self.exchange.set_leverage(RISK_CONFIG['leverage'], self.symbol)
            logger.info(f"杠杆已设置为 {RISK_CONFIG['leverage']}x")
            self.leverage_set = True
        except Exception as e:
            logger.warning(f"设置杠杆失败: {e}")

    def fetch_ohlcv(self, timeframe: str, limit: int = 100) -> pd.DataFrame:
        """
        获取K线数据

        Args:
            timeframe: K线周期 ('1w', '1d', '4h')
            limit: 获取条数

        Returns:
            DataFrame with columns: [timestamp, open, high, low, close, volume]
        """
        try:
            ohlcv = self.exchange.fetch_ohlcv(self.symbol, timeframe, limit=limit)
            df = pd.DataFrame(
                ohlcv,
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df
        except Exception as e:
            logger.error(f"获取K线数据失败 [{timeframe}]: {e}")
            raise

    def fetch_all_timeframes(self) -> Dict[str, pd.DataFrame]:
        """
        获取所有周期的K线数据
        """
        data = {}
        for name, tf in TIMEFRAMES.items():
            logger.info(f"获取 {name} ({tf}) 数据...")
            data[name] = self.fetch_ohlcv(tf, limit=150)  # 足够计算50周期均线
        return data

    def fetch_balance(self) -> Dict:
        """获取账户余额"""
        try:
            balance = self.exchange.fetch_balance()
            return balance
        except Exception as e:
            logger.error(f"获取余额失败: {e}")
            raise

    def get_free_usdt(self) -> float:
        """获取可用USDT余额"""
        balance = self.fetch_balance()
        return balance.get('USDT', {}).get('free', 0)

    def fetch_positions(self) -> List[Dict]:
        """
        获取当前持仓

        Returns:
            持仓列表
        """
        try:
            positions = self.exchange.fetch_positions([self.symbol])
            # 过滤有持仓的
            active = [p for p in positions if float(p.get('contracts', 0)) != 0]
            return active
        except Exception as e:
            logger.error(f"获取持仓失败: {e}")
            return []

    def has_position(self) -> Optional[Dict]:
        """
        检查是否有当前交易对的持仓

        Returns:
            持仓信息或None
        """
        positions = self.fetch_positions()
        for pos in positions:
            if pos['symbol'] == self.symbol:
                return pos
        return None

    def create_market_order(self, side: str, amount: float, params: dict = None) -> Dict:
        """
        下市价单

        Args:
            side: 'buy' or 'sell'
            amount: 数量 (币的数量)
            params: 额外参数

        Returns:
            订单信息
        """
        try:
            order = self.exchange.create_market_buy_order(
                self.symbol, amount, params or {}
            ) if side == 'buy' else self.exchange.create_market_sell_order(
                self.symbol, amount, params or {}
            )
            logger.info(f"市价{side}单已提交: {order['id']}, 数量: {amount}")
            return order
        except Exception as e:
            logger.error(f"下单失败 [{side} {amount}]: {e}")
            raise

    def close_position(self, position: Dict) -> Dict:
        """
        平仓

        Args:
            position: 持仓信息

        Returns:
            平仓订单
        """
        contracts = abs(float(position['contracts']))
        side = 'sell' if float(position['contracts']) > 0 else 'buy'

        logger.info(f"平仓: {side} {contracts} {self.symbol}")
        return self.create_market_order(side, contracts)

    def fetch_ticker(self) -> Dict:
        """获取最新行情"""
        return self.exchange.fetch_ticker(self.symbol)

    def get_current_price(self) -> float:
        """获取当前价格"""
        ticker = self.fetch_ticker()
        return float(ticker['last'])
