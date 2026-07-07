"""
History Data Downloader for Backtesting

Downloads OHLCV data from Binance with pagination support for large history.

Usage:
    python download_data.py --timeframe 4h --output eth_4h.csv
    python download_data.py --timeframe 1d --output eth_daily.csv
    python download_data.py --timeframe 1w --output eth_weekly.csv
"""
import argparse
import pandas as pd
from exchange.exchange_client import ExchangeClient
from config import DATA_PREFIX


def fetch_all_ohlcv(exchange, symbol: str, timeframe: str, max_bars: int = 5000) -> pd.DataFrame:
    """
    分页获取大量历史K线数据

    Args:
        exchange: CCXT exchange instance
        symbol: 交易对
        timeframe: K线周期
        max_bars: 最大获取条数

    Returns:
        DataFrame with OHLCV data
    """
    all_ohlcv = []
    limit = 1000  # Binance单次最大返回1000条
    since = None

    print(f"Fetching {timeframe} data (target: ~{max_bars} bars)...")

    while len(all_ohlcv) < max_bars:
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
            if not ohlcv or len(ohlcv) == 0:
                break

            all_ohlcv.extend(ohlcv)
            print(f"  Fetched {len(ohlcv)} bars, total: {len(all_ohlcv)}")

            # 下一页从最后一条的时间开始
            since = ohlcv[-1][0] + 1  # +1ms避免重复

            # 如果返回数量不足limit，说明已经没有更多历史数据
            if len(ohlcv) < limit:
                break

        except Exception as e:
            print(f"Error fetching data: {e}")
            break

    if not all_ohlcv:
        return pd.DataFrame(columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

    # 去重并排序
    df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)

    return df


def download_all():
    """下载所有周期的数据"""
    client = ExchangeClient()
    client.load_markets()

    configs = [
        {'timeframe': '4h', 'max_bars': 5000, 'output': f'{DATA_PREFIX}_4h.csv'},
        {'timeframe': '1d', 'max_bars': 2000, 'output': f'{DATA_PREFIX}_daily.csv'},
        {'timeframe': '1w', 'max_bars': 800, 'output': f'{DATA_PREFIX}_weekly.csv'},
    ]

    for cfg in configs:
        print(f"\n{'='*50}")
        print(f"Downloading {cfg['timeframe']} -> {cfg['output']}")
        print(f"{'='*50}")

        df = fetch_all_ohlcv(client.exchange, client.symbol, cfg['timeframe'], cfg['max_bars'])

        if len(df) == 0:
            print(f"No data fetched for {cfg['timeframe']}")
            continue

        df.to_csv(cfg['output'], index=False)
        print(f"Saved: {cfg['output']}")
        print(f"Rows: {len(df)}")
        print(f"Range: {df['timestamp'].min()} ~ {df['timestamp'].max()}")


def download_single(timeframe: str, max_bars: int, output: str):
    """下载单个周期数据"""
    client = ExchangeClient()
    client.load_markets()

    df = fetch_all_ohlcv(client.exchange, client.symbol, timeframe, max_bars)

    if len(df) == 0:
        print("No data fetched")
        return

    df.to_csv(output, index=False)
    print(f"\nSaved: {output}")
    print(f"Rows: {len(df)}")
    print(f"Range: {df['timestamp'].min()} ~ {df['timestamp'].max()}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download historical OHLCV data from Binance')
    parser.add_argument('--timeframe', type=str, default=None, help='Kline timeframe (1w, 1d, 4h, 1h)')
    parser.add_argument('--max-bars', type=int, default=5000, help='Max bars to fetch')
    parser.add_argument('--output', type=str, default=None, help='Output CSV filename')
    parser.add_argument('--all', action='store_true', help='Download all timeframes')

    args = parser.parse_args()

    if args.all or (args.timeframe is None and args.output is None):
        download_all()
    else:
        if not args.output:
            args.output = f"{DATA_PREFIX}_{args.timeframe}.csv"
        download_single(args.timeframe, args.max_bars, args.output)
