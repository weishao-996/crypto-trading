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
        'profit_loss', 'profit_loss_pct', 'realized_pnl',
        'fee', 'funding_fee',
        'open_reason', 'close_reason',
        'status', 'grid_id',
        'open_order_id', 'close_order_id',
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
                    grid_id: Optional[str] = None,
                    open_order_id: Optional[str] = None) -> Optional[str]:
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
                'realized_pnl': '',
                'fee': '',
                'funding_fee': '',
                'open_reason': open_reason,
                'close_reason': '',
                'status': 'open',
                'grid_id': grid_id or '',
                'open_order_id': open_order_id or '',
                'close_order_id': '',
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
                     pnl: Optional[float] = None,
                     fee: Optional[float] = None,
                     funding_fee: Optional[float] = None,
                     realized_pnl: Optional[float] = None,
                     close_order_id: Optional[str] = None) -> bool:
        """
        记录一次平仓。如果传入 pnl 则直接使用，否则根据 open/close 价格自动计算。
        """
        try:
            with self._lock:
                rows = self._read_rows()
                for row in rows:
                    if row.get('trade_id') != trade_id:
                        continue

                    # 已平仓：补充 fee / realized_pnl / close_order_id，避免重复覆盖已有价格
                    if row.get('status') == 'closed':
                        if close_order_id and not row.get('close_order_id'):
                            row['close_order_id'] = close_order_id
                        updated = False
                        if fee is not None and not row.get('fee'):
                            row['fee'] = f"{float(fee):.6f}"
                            updated = True
                        if funding_fee is not None and not row.get('funding_fee'):
                            row['funding_fee'] = f"{float(funding_fee):.6f}"
                            updated = True
                        if realized_pnl is not None and not row.get('realized_pnl'):
                            row['realized_pnl'] = f"{float(realized_pnl):.6f}"
                            updated = True
                        if updated or close_order_id:
                            self._write_rows(rows)
                            print(f"[交易记录] 补充平仓记录: {trade_id} | Fee: {fee} | Realized: {realized_pnl}")
                        return True

                    if row.get('status') != 'open':
                        continue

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

                    # 如果提供了 OKX 推送的已实现盈亏，优先记录
                    realized_val = float(realized_pnl) if realized_pnl is not None else pnl_val
                    fee_val = float(fee) if fee is not None else None
                    funding_val = float(funding_fee) if funding_fee is not None else None

                    row['close_time'] = datetime.now().isoformat()
                    row['close_price'] = f"{close_price_val:.6f}"
                    row['profit_loss'] = f"{pnl_val:.6f}"
                    row['profit_loss_pct'] = f"{pnl_pct:.6f}"
                    row['realized_pnl'] = f"{realized_val:.6f}"
                    if fee_val is not None:
                        row['fee'] = f"{fee_val:.6f}"
                    if funding_val is not None:
                        row['funding_fee'] = f"{funding_val:.6f}"
                    row['close_reason'] = close_reason
                    row['status'] = 'closed'
                    if close_order_id:
                        row['close_order_id'] = close_order_id

                    self._write_rows(rows)
                    print(f"[交易记录] 平仓记录: {trade_id} | {close_reason} | PnL: {pnl_val:.2f} USDT ({pnl_pct:.2%}) | Fee: {fee_val if fee_val is not None else '-'} USDT")
                    return True

                print(f"[交易记录] 未找到待平仓记录: {trade_id}")
                return False
        except Exception as e:
            print(f"[交易记录] 记录平仓失败: {e}")
            return False

    def update_open_fill(self,
                         trade_id: str,
                         avg_px: Optional[float] = None,
                         fee: Optional[float] = None,
                         funding_fee: Optional[float] = None,
                         open_order_id: Optional[str] = None) -> bool:
        """
        根据 WebSocket 成交推送更新开仓记录的实际成交价、手续费、订单ID。
        """
        try:
            with self._lock:
                rows = self._read_rows()
                for row in rows:
                    if row.get('trade_id') == trade_id and row.get('status') == 'open':
                        if avg_px is not None:
                            row['open_price'] = f"{float(avg_px):.6f}"
                            # 同步更新名义价值和仓位币数，保证 notional 与实际成交一致
                            lots = int(row.get('position_size_lots', 0))
                            contract_size = self.contract_size
                            row['position_size_coin'] = f"{lots * contract_size:.6f}"
                            row['notional_usdt'] = f"{lots * contract_size * float(avg_px):.6f}"
                        if fee is not None:
                            row['fee'] = f"{float(fee):.6f}"
                        if funding_fee is not None:
                            row['funding_fee'] = f"{float(funding_fee):.6f}"
                        if open_order_id:
                            row['open_order_id'] = open_order_id
                        self._write_rows(rows)
                        print(f"[交易记录] 更新开仓成交: {trade_id} | 均价: {avg_px} | Fee: {fee}")
                        return True
                print(f"[交易记录] 未找到待更新开仓记录: {trade_id}")
                return False
        except Exception as e:
            print(f"[交易记录] 更新开仓成交失败: {e}")
            return False

    def record_close_fill(self,
                          trade_id: str,
                          close_price: float,
                          close_reason: str,
                          pnl: Optional[float] = None,
                          fee: Optional[float] = None,
                          funding_fee: Optional[float] = None,
                          realized_pnl: Optional[float] = None,
                          close_order_id: Optional[str] = None) -> bool:
        """
        根据 WebSocket 平仓成交推送记录平仓（兼容 record_close 的增强版）。
        """
        return self.record_close(
            trade_id=trade_id,
            close_price=close_price,
            close_reason=close_reason,
            pnl=pnl,
            fee=fee,
            funding_fee=funding_fee,
            realized_pnl=realized_pnl,
            close_order_id=close_order_id,
        )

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
