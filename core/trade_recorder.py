"""
交易记录模块

记录每个仓位的开仓和平仓信息，包括：
- 交易品种、策略类型、方向
- 开仓/平仓时间、价格
- 仓位大小、名义价值
- 盈亏（USDT 和百分比）
- 开仓原因、平仓原因

数据持久化为 CSV 文件，便于后续分析。
"""
import os
import csv
import uuid
import threading
from datetime import datetime
from typing import Optional, Dict, List, Any


class TradeRecorder:
    """交易记录器，CSV 持久化"""

    CSV_HEADER = [
        'trade_id', 'symbol', 'strategy', 'direction',
        'open_time', 'close_time',
        'open_price', 'close_price',
        'position_size_lots', 'position_size_coin', 'notional_usdt',
        'profit_loss', 'profit_loss_pct',
        'open_reason', 'close_reason',
        'status', 'grid_id',
    ]

    def __init__(self, csv_path: str, contract_size: float, symbol: str):
        self.csv_path = csv_path
        self.contract_size = float(contract_size)
        self.symbol = symbol
        self._lock = threading.Lock()
        self._ensure_file()

    def _ensure_file(self):
        """确保 CSV 文件存在且有表头"""
        if not os.path.exists(self.csv_path):
            os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
            with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=self.CSV_HEADER)
                writer.writeheader()

    def _read_rows(self) -> List[Dict[str, Any]]:
        """读取所有行"""
        if not os.path.exists(self.csv_path):
            return []
        try:
            with open(self.csv_path, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = []
                for row in reader:
                    rows.append(row)
                return rows
        except Exception as e:
            print(f"[交易记录] 读取文件失败: {e}")
            return []

    def _write_rows(self, rows: List[Dict[str, Any]]):
        """写入所有行"""
        try:
            tmp_path = self.csv_path + '.tmp'
            with open(tmp_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=self.CSV_HEADER)
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)
            os.replace(tmp_path, self.csv_path)
        except Exception as e:
            print(f"[交易记录] 写入文件失败: {e}")

    def _next_id(self) -> str:
        """生成唯一交易 ID"""
        return str(uuid.uuid4())[:10]

    def record_open(self,
                    strategy: str,
                    direction: str,
                    open_price: float,
                    position_size_lots: int,
                    open_reason: str,
                    grid_id: Optional[str] = None) -> Optional[str]:
        """
        记录一次开仓，返回 trade_id
        """
        try:
            position_size_lots = int(position_size_lots)
            if position_size_lots <= 0:
                return None

            position_size_coin = position_size_lots * self.contract_size
            notional_usdt = position_size_coin * float(open_price)
            trade_id = self._next_id()

            row = {
                'trade_id': trade_id,
                'symbol': self.symbol,
                'strategy': strategy,
                'direction': direction,
                'open_time': datetime.now().isoformat(),
                'close_time': '',
                'open_price': f"{float(open_price):.6f}",
                'close_price': '',
                'position_size_lots': str(position_size_lots),
                'position_size_coin': f"{position_size_coin:.6f}",
                'notional_usdt': f"{notional_usdt:.6f}",
                'profit_loss': '',
                'profit_loss_pct': '',
                'open_reason': open_reason,
                'close_reason': '',
                'status': 'open',
                'grid_id': grid_id or '',
            }

            with self._lock:
                self._ensure_file()
                with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=self.CSV_HEADER)
                    writer.writerow(row)

            print(f"[交易记录] 开仓记录: {trade_id} | {strategy} {direction} | {position_size_lots}张 @ {open_price:,.2f}")
            return trade_id
        except Exception as e:
            print(f"[交易记录] 记录开仓失败: {e}")
            return None

    def record_close(self,
                     trade_id: str,
                     close_price: float,
                     close_reason: str,
                     pnl: Optional[float] = None) -> bool:
        """
        记录一次平仓。如果传入 pnl 则直接使用，否则根据 open/close 价格自动计算。
        """
        try:
            with self._lock:
                rows = self._read_rows()
                for row in rows:
                    if row.get('trade_id') == trade_id and row.get('status') == 'open':
                        direction = row.get('direction', 'long')
                        lots = int(row.get('position_size_lots', 0))
                        open_price = float(row.get('open_price', 0))
                        close_price_val = float(close_price)

                        if pnl is None:
                            multiplier = 1.0 if direction == 'long' else -1.0
                            pnl_val = (close_price_val - open_price) * lots * self.contract_size * multiplier
                        else:
                            pnl_val = float(pnl)

                        notional = lots * self.contract_size * open_price
                        pnl_pct = pnl_val / notional if notional != 0 else 0.0

                        row['close_time'] = datetime.now().isoformat()
                        row['close_price'] = f"{close_price_val:.6f}"
                        row['profit_loss'] = f"{pnl_val:.6f}"
                        row['profit_loss_pct'] = f"{pnl_pct:.6f}"
                        row['close_reason'] = close_reason
                        row['status'] = 'closed'

                        self._write_rows(rows)
                        print(f"[交易记录] 平仓记录: {trade_id} | {close_reason} | PnL: {pnl_val:.2f} USDT ({pnl_pct:.2%})")
                        return True

                print(f"[交易记录] 未找到待平仓记录: {trade_id}")
                return False
        except Exception as e:
            print(f"[交易记录] 记录平仓失败: {e}")
            return False

    def find_open_trade(self,
                        strategy: Optional[str] = None,
                        direction: Optional[str] = None,
                        grid_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        查找最近的未平仓记录
        """
        try:
            with self._lock:
                rows = self._read_rows()
                for row in reversed(rows):
                    if row.get('status') != 'open':
                        continue
                    if strategy and row.get('strategy') != strategy:
                        continue
                    if direction and row.get('direction') != direction:
                        continue
                    if grid_id and row.get('grid_id') != grid_id:
                        continue
                    return row
                return None
        except Exception as e:
            print(f"[交易记录] 查找未平仓记录失败: {e}")
            return None

    def get_recent_trades(self, limit: int = 50) -> List[Dict[str, Any]]:
        """获取最近的交易记录"""
        try:
            with self._lock:
                rows = self._read_rows()
                return rows[-limit:] if rows else []
        except Exception as e:
            print(f"[交易记录] 读取最近记录失败: {e}")
            return []

    def get_open_trades(self) -> List[Dict[str, Any]]:
        """获取所有未平仓记录"""
        try:
            with self._lock:
                rows = self._read_rows()
                return [r for r in rows if r.get('status') == 'open']
        except Exception as e:
            print(f"[交易记录] 读取未平仓记录失败: {e}")
            return []

    def close_all_open(self,
                       close_price: float,
                       close_reason: str,
                       pnl: Optional[float] = None) -> int:
        """关闭所有未平仓记录（程序退出等场景使用）"""
        count = 0
        try:
            with self._lock:
                rows = self._read_rows()
                for row in rows:
                    if row.get('status') == 'open':
                        self.record_close(row['trade_id'], close_price, close_reason, pnl)
                        count += 1
                return count
        except Exception as e:
            print(f"[交易记录] 关闭所有未平仓记录失败: {e}")
            return count
