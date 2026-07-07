"""
补全交易记录中缺失的平仓信息

通过 OKX get_orders_history 接口查询历史订单，自动匹配 trade_history.csv 中
status=open 的记录，补全：
- close_time
- close_price
- profit_loss
- profit_loss_pct
- close_reason
- status -> closed

用法:
    python scripts/reconcile_trades.py

运行前建议备份 live_trading/trade_history.csv
"""
import os
import sys
import csv
from datetime import datetime
from typing import List, Dict, Optional

from dotenv import load_dotenv
from okx.Trade import TradeAPI

# 加载项目根目录 .env
load_dotenv()

# 添加项目根目录到 sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from config import OKX_INST_ID, RISK_CONFIG as RC
from core.paths import TRADE_HISTORY_FILE

INST_ID = OKX_INST_ID
CONTRACT_SIZE = float(RC['contract_size'])


def load_trade_history() -> List[Dict[str, str]]:
    """读取交易记录 CSV"""
    if not os.path.exists(TRADE_HISTORY_FILE):
        print(f"[错误] 找不到交易记录文件: {TRADE_HISTORY_FILE}")
        return []

    rows = []
    with open(TRADE_HISTORY_FILE, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def save_trade_history(rows: List[Dict[str, str]]):
    """保存交易记录 CSV"""
    if not rows:
        return

    header = list(rows[0].keys())
    tmp_path = TRADE_HISTORY_FILE + '.tmp'
    with open(tmp_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, TRADE_HISTORY_FILE)
    print(f"[完成] 已保存到: {TRADE_HISTORY_FILE}")


def get_orders_history(trade_api: TradeAPI, inst_id: str, limit: str = '100') -> List[Dict]:
    """获取 OKX 历史订单（market 订单）"""
    try:
        resp = trade_api.get_orders_history(
            instType='SWAP',
            instId=inst_id,
            ordType='market',
            limit=limit,
        )
        if resp.get('code') != '0':
            print(f"[错误] 查询历史订单失败: {resp}")
            return []
        return resp.get('data', [])
    except Exception as e:
        print(f"[错误] 查询历史订单异常: {e}")
        return []


def parse_order_time(order: Dict) -> datetime:
    """解析订单创建时间"""
    return datetime.fromtimestamp(int(order['cTime']) / 1000)


def get_close_side(direction: str) -> str:
    """根据持仓方向获取平仓方向"""
    return 'sell' if direction == 'long' else 'buy'


def reconcile_open_trades(rows: List[Dict[str, str]], orders: List[Dict]) -> int:
    """
    用历史订单补全 open 记录的平仓信息。
    返回成功补全的条数。
    """
    open_rows = [r for r in rows if r.get('status') == 'open']
    if not open_rows:
        print("[信息] 没有需要补全的 open 记录")
        return 0

    # 按时间排序历史订单
    orders_sorted = sorted(orders, key=lambda o: int(o.get('cTime', 0)))

    fixed_count = 0
    for row in open_rows:
        trade_id = row.get('trade_id', '')
        direction = row.get('direction', '')
        open_time_str = row.get('open_time', '')
        open_price = float(row.get('open_price', 0) or 0)
        lots = int(row.get('position_size_lots', 0) or 0)

        if not open_time_str or not open_price or lots <= 0:
            print(f"[跳过] {trade_id}: 数据不完整")
            continue

        open_time = datetime.fromisoformat(open_time_str)
        close_side = get_close_side(direction)
        expected_coin = lots * CONTRACT_SIZE

        # 找 open_time 之后最近的、方向相反的、已成交的 market 订单
        candidates = []
        for order in orders_sorted:
            order_time = parse_order_time(order)
            if order_time <= open_time:
                continue
            if order.get('side') != close_side:
                continue
            if order.get('state') != 'filled':
                continue

            fill_sz = abs(float(order.get('accFillSz', 0) or 0))
            # accFillSz 单位是币数量，需要与 expected_coin 比较
            if fill_sz >= expected_coin * 0.8:  # 允许 20% 差异（部分成交/减仓场景）
                candidates.append(order)

        if not candidates:
            print(f"[未找到] {trade_id}: {direction} {lots}张 开仓于 {open_time_str}")
            continue

        # 取最近的匹配订单
        close_order = candidates[0]
        close_time = parse_order_time(close_order)
        close_price = float(close_order.get('avgPx', 0) or 0)

        if close_price <= 0:
            print(f"[跳过] {trade_id}: 平仓订单成交均价无效")
            continue

        # 计算盈亏
        multiplier = 1.0 if direction == 'long' else -1.0
        pnl = (close_price - open_price) * lots * CONTRACT_SIZE * multiplier
        notional = open_price * lots * CONTRACT_SIZE
        pnl_pct = pnl / notional if notional != 0 else 0.0

        # 判断平仓原因
        source = close_order.get('source', '')
        if source == '7':
            close_reason = 'trend + fixed_sl_or_tp'
        elif source == '25':
            close_reason = 'trend + trailing_stop'
        else:
            close_reason = 'reconciled from orders_history'

        # 更新记录
        row['close_time'] = close_time.isoformat()
        row['close_price'] = f"{close_price:.6f}"
        row['profit_loss'] = f"{pnl:.6f}"
        row['profit_loss_pct'] = f"{pnl_pct:.6f}"
        row['close_reason'] = close_reason
        row['status'] = 'closed'

        print(f"[补全] {trade_id}: {direction} {lots}张 | "
              f"开仓 {open_price:.2f} -> 平仓 {close_price:.2f} | "
              f"PnL {pnl:.2f} ({pnl_pct:.2%}) | {close_reason}")
        fixed_count += 1

    return fixed_count


def main():
    api_key = os.getenv('OKX_API_KEY', '')
    secret = os.getenv('OKX_SECRET', '')
    passphrase = os.getenv('OKX_PASSPHRASE', '')
    proxy = os.getenv('OKX_PROXY') or os.getenv('HTTP_PROXY') or os.getenv('http_proxy')

    if not api_key or not secret or not passphrase:
        print("[错误] 请先设置 OKX_API_KEY / OKX_SECRET / OKX_PASSPHRASE")
        sys.exit(1)

    print(f"[信息] 读取交易记录: {TRADE_HISTORY_FILE}")
    rows = load_trade_history()
    if not rows:
        sys.exit(1)

    open_count = sum(1 for r in rows if r.get('status') == 'open')
    print(f"[信息] 共 {len(rows)} 条记录，其中 {open_count} 条待补全")

    if open_count == 0:
        return

    print("[信息] 正在查询 OKX 历史订单...")
    trade_api = TradeAPI(api_key, secret, passphrase, flag='1', proxy=proxy)
    orders = get_orders_history(trade_api, INST_ID, limit='100')
    print(f"[信息] 获取到 {len(orders)} 条历史 market 订单")

    fixed = reconcile_open_trades(rows, orders)
    print(f"[信息] 成功补全 {fixed} 条记录")

    save_trade_history(rows)

    # 再次统计
    remaining_open = sum(1 for r in rows if r.get('status') == 'open')
    print(f"[信息] 剩余 {remaining_open} 条 open 记录")


if __name__ == '__main__':
    main()
