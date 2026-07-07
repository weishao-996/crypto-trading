"""
OKX 标记价格历史 K 线数据下载器

使用 OKX /api/v5/market/history-mark-price-candles 接口，
按粒度下载最近最多 1440 根标记价格 K 线，保存为 CSV。

注意：OKX 每个粒度最多只能获取最近 1440 条历史标记价格 K 线。
      1H ≈ 60 天, 4H ≈ 240 天, 1D ≈ 4 年, 1W ≈ 27 年

Usage:
    python download_okx_mark_price.py
    python download_okx_mark_price.py --inst-id BTC-USDT-SWAP
    python download_okx_mark_price.py --timeframes 1H 4H
"""
import argparse
import time
from datetime import datetime
from typing import List

import pandas as pd

from exchange.okx_api_client import OKXClient
from config import OKX_INST_ID

# OKX 接口限制
OKX_MAX_LIMIT = 100
OKX_MAX_BARS_PER_GRANULARITY = 1440
RATE_LIMIT_SLEEP = 0.15  # 20 次/2s，留点余量

TIMEFRAME_CONFIG = {
    '1H': {'bar': '1H', 'output_suffix': '1h', 'max_bars': OKX_MAX_BARS_PER_GRANULARITY},
    '4H': {'bar': '4H', 'output_suffix': '4h', 'max_bars': OKX_MAX_BARS_PER_GRANULARITY},
    '1D': {'bar': '1D', 'output_suffix': 'daily', 'max_bars': OKX_MAX_BARS_PER_GRANULARITY},
    '1W': {'bar': '1W', 'output_suffix': 'weekly', 'max_bars': OKX_MAX_BARS_PER_GRANULARITY},
}


def fetch_all_history_mark_price(client: OKXClient, inst_id: str, bar: str,
                                  max_bars: int = OKX_MAX_BARS_PER_GRANULARITY) -> pd.DataFrame:
    """
    分页获取 OKX 历史标记价格 K 线

    OKX 分页规则：
      - after: 请求此时间戳之前（更旧）的数据
      - before: 请求此时间戳之后（更新）的数据
    """
    all_data: List[List] = []
    after = None
    limit = OKX_MAX_LIMIT

    print(f"Fetching {bar} mark-price candles (max {max_bars} bars)...")

    while len(all_data) < max_bars:
        try:
            batch = client.get_history_mark_price_candles(
                inst_id=inst_id,
                bar=bar,
                limit=limit,
                after=str(after) if after else None
            )

            if not batch or len(batch) == 0:
                break

            all_data.extend(batch)
            print(f"  Fetched {len(batch)} bars, total: {len(all_data)}")

            # 用最后一条的时间戳继续往前翻
            after = int(batch[-1][0])

            # 返回数量不足 limit 说明没有更早的数据了
            if len(batch) < limit:
                break

            time.sleep(RATE_LIMIT_SLEEP)

        except Exception as e:
            print(f"  Error fetching {bar}: {e}")
            break

    if not all_data:
        return pd.DataFrame(columns=['timestamp', 'open', 'high', 'low', 'close', 'confirm'])

    df = pd.DataFrame(all_data, columns=['timestamp', 'open', 'high', 'low', 'close', 'confirm'])
    df['timestamp'] = pd.to_datetime(df['timestamp'].astype('int64'), unit='ms')

    # 类型转换
    for col in ['open', 'high', 'low', 'close']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['confirm'] = pd.to_numeric(df['confirm'], errors='coerce').astype('int')

    # 去重、排序、过滤未确认 K 线（可选）
    df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)

    return df


def download_timeframe(client: OKXClient, inst_id: str, cfg: dict, output_prefix: str):
    """下载单个时间周期并保存"""
    bar = cfg['bar']
    suffix = cfg['output_suffix']
    max_bars = cfg['max_bars']

    output = f"{output_prefix}_okx_mark_{suffix}.csv"

    print(f"\n{'='*60}")
    print(f"Downloading {bar} -> {output}")
    print(f"{'='*60}")

    df = fetch_all_history_mark_price(client, inst_id, bar, max_bars)

    if len(df) == 0:
        print(f"No data fetched for {bar}")
        return

    df.to_csv(output, index=False)
    print(f"Saved: {output}")
    print(f"  Rows: {len(df)}")
    print(f"  Range: {df['timestamp'].min()} ~ {df['timestamp'].max()}")
    print(f"  Confirmed rows: {(df['confirm'] == 1).sum()}")


def main():
    parser = argparse.ArgumentParser(description='Download OKX mark-price historical candles')
    parser.add_argument('--inst-id', type=str, default=OKX_INST_ID,
                        help='OKX instrument ID, e.g. ETH-USDT-SWAP')
    parser.add_argument('--timeframes', nargs='+', default=['1H', '4H', '1D', '1W'],
                        choices=list(TIMEFRAME_CONFIG.keys()),
                        help='Timeframes to download')
    parser.add_argument('--output-prefix', type=str, default=None,
                        help='Output filename prefix (default: lowercased base asset from inst-id)')

    args = parser.parse_args()

    inst_id = args.inst_id
    if args.output_prefix is None:
        args.output_prefix = inst_id.split('-')[0].lower()

    client = OKXClient()  # 公开接口，不需要 API Key

    for tf in args.timeframes:
        if tf not in TIMEFRAME_CONFIG:
            print(f"Unknown timeframe: {tf}, skipping")
            continue
        download_timeframe(client, inst_id, TIMEFRAME_CONFIG[tf], args.output_prefix)

    print("\nDone!")


if __name__ == '__main__':
    main()
