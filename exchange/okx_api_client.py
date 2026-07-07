"""
OKX v5 API 客户端（直连，无CCXT）
支持模拟盘（Demo Trading）和实盘
"""
import os
import json
import hmac
import hashlib
import base64
from datetime import datetime, timezone
from typing import Optional, Dict, List

import requests

from config import OKX_INST_ID


class OKXClient:
    """OKX v5 API 客户端"""

    BASE_URL = "https://www.okx.com"

    def __init__(self, api_key: str = '', api_secret: str = '', passphrase: str = '',
                 simulated: bool = True, proxy: Optional[str] = None):
        self.api_key = api_key
        self.api_secret = api_secret
        self.passphrase = passphrase
        self.simulated = simulated  # True=模拟盘, False=实盘

        self.proxies = {'http': proxy, 'https': proxy} if proxy else None
        self.session = requests.Session()
        if self.proxies:
            self.session.proxies.update(self.proxies)

    def _get_timestamp(self) -> str:
        """ISO 8601 格式时间戳"""
        return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z'

    def _sign(self, timestamp: str, method: str, request_path: str, body: str = '') -> str:
        """HMAC-SHA256 Base64 签名"""
        message = timestamp + method.upper() + request_path + body
        mac = hmac.new(self.api_secret.encode('utf-8'), message.encode('utf-8'), hashlib.sha256)
        return base64.b64encode(mac.digest()).decode('utf-8')

    def _headers(self, method: str, request_path: str, body: str = '') -> Dict:
        """生成请求头"""
        timestamp = self._get_timestamp()
        headers = {
            'OK-ACCESS-KEY': self.api_key,
            'OK-ACCESS-SIGN': self._sign(timestamp, method, request_path, body),
            'OK-ACCESS-TIMESTAMP': timestamp,
            'OK-ACCESS-PASSPHRASE': self.passphrase,
            'Content-Type': 'application/json',
        }
        if self.simulated:
            headers['x-simulated-trading'] = '1'
        return headers

    def _request(self, method: str, path: str, params: Optional[Dict] = None,
                 body: Optional[Dict] = None) -> Dict:
        """发送请求"""
        url = self.BASE_URL + path
        body_str = json.dumps(body) if body else ''
        headers = self._headers(method, path, body_str)

        try:
            if method.upper() == 'GET':
                r = self.session.get(url, headers=headers, params=params, timeout=15)
            else:
                r = self.session.post(url, headers=headers, json=body, timeout=15)
            r.raise_for_status()
            return r.json()
        except requests.exceptions.ProxyError as e:
            raise Exception(f"代理错误: {e}")
        except requests.exceptions.SSLError as e:
            raise Exception(f"SSL错误: {e}")
        except requests.exceptions.RequestException as e:
            raise Exception(f"请求错误: {e}")

    # ------------------------------------------------------------------
    # 公开接口（无需签名也能访问，但带签名更好）
    # ------------------------------------------------------------------
    def get_candles(self, inst_id: str = None, bar: str = '1H',
                    limit: int = 100) -> List[List]:
        """获取K线数据"""
        if inst_id is None:
            inst_id = OKX_INST_ID
        url = f"{self.BASE_URL}/api/v5/market/history-candles"
        params = {'instId': inst_id, 'bar': bar, 'limit': str(limit)}
        try:
            r = self.session.get(url, params=params, proxies=self.proxies, timeout=15)
            r.raise_for_status()
            data = r.json()
            if data.get('code') != '0':
                raise Exception(data.get('msg', 'Unknown error'))
            return data.get('data', [])
        except Exception as e:
            raise Exception(f"获取K线失败: {e}")

    def get_mark_price_candles(self, inst_id: str = None, bar: str = '1H',
                                limit: int = 100, before: str = None,
                                after: str = None) -> List[List]:
        """获取标记价格K线数据（近期）"""
        if inst_id is None:
            inst_id = OKX_INST_ID
        url = f"{self.BASE_URL}/api/v5/market/mark-price-candles"
        params = {'instId': inst_id, 'bar': bar, 'limit': str(limit)}
        if before:
            params['before'] = str(before)
        if after:
            params['after'] = str(after)
        try:
            r = self.session.get(url, params=params, proxies=self.proxies, timeout=15)
            r.raise_for_status()
            data = r.json()
            if data.get('code') != '0':
                raise Exception(data.get('msg', 'Unknown error'))
            return data.get('data', [])
        except Exception as e:
            raise Exception(f"获取标记价格K线失败: {e}")

    def get_history_mark_price_candles(self, inst_id: str = None, bar: str = '1H',
                                        limit: int = 100, before: str = None,
                                        after: str = None) -> List[List]:
        """获取历史标记价格K线数据"""
        if inst_id is None:
            inst_id = OKX_INST_ID
        url = f"{self.BASE_URL}/api/v5/market/history-mark-price-candles"
        params = {'instId': inst_id, 'bar': bar, 'limit': str(limit)}
        if before:
            params['before'] = str(before)
        if after:
            params['after'] = str(after)
        try:
            r = self.session.get(url, params=params, proxies=self.proxies, timeout=15)
            r.raise_for_status()
            data = r.json()
            if data.get('code') != '0':
                raise Exception(data.get('msg', 'Unknown error'))
            return data.get('data', [])
        except Exception as e:
            raise Exception(f"获取历史标记价格K线失败: {e}")

    # ------------------------------------------------------------------
    # 私有接口（需要签名）
    # ------------------------------------------------------------------
    def get_balance(self) -> Optional[float]:
        """获取USDT余额"""
        if not self.api_key:
            return None
        data = self._request('GET', '/api/v5/account/balance')
        if data.get('code') != '0':
            print(f"[OKX] 获取余额失败: {data}")
            return None
        for detail in data.get('data', [{}])[0].get('details', []):
            if detail.get('ccy') == 'USDT':
                return float(detail.get('availEq', 0))
        return 0.0

    def get_positions(self, inst_id: str = None) -> Optional[Dict]:
        """获取持仓"""
        if inst_id is None:
            inst_id = OKX_INST_ID
        if not self.api_key:
            return None
        data = self._request('GET', '/api/v5/account/positions', {'instId': inst_id})
        if data.get('code') != '0':
            print(f"[OKX] 获取持仓失败: {data}")
            return None
        positions = data.get('data', [])
        for pos in positions:
            if float(pos.get('pos', 0)) != 0:
                return pos
        return None

    def place_order(self, inst_id: str = None, side: str = 'buy',
                    sz: str = '0.01', ord_type: str = 'market',
                    pos_side: Optional[str] = None) -> Optional[Dict]:
        """
        下单
        side: buy/sell
        pos_side: long/short (合约双向持仓模式下需要)
        """
        if inst_id is None:
            inst_id = OKX_INST_ID
        if not self.api_key:
            return None
        body = {
            'instId': inst_id,
            'tdMode': 'cross',      # 全仓模式
            'side': side,
            'ordType': ord_type,
            'sz': sz,
        }
        if pos_side:
            body['posSide'] = pos_side

        data = self._request('POST', '/api/v5/trade/order', body=body)
        if data.get('code') != '0':
            raise Exception(f"下单失败: {data}")
        return data.get('data', [{}])[0]

    def close_all_positions(self, inst_id: str = None) -> bool:
        """平仓所有持仓"""
        if inst_id is None:
            inst_id = OKX_INST_ID
        pos = self.get_positions(inst_id)
        if not pos:
            return True

        pos_amt = float(pos.get('pos', 0))
        if pos_amt == 0:
            return True

        # 判断方向
        if pos_amt > 0:
            side = 'sell'
            pos_side = 'long'
        else:
            side = 'buy'
            pos_side = 'short'

        self.place_order(inst_id, side, sz=str(abs(pos_amt)), pos_side=pos_side)
        return True
