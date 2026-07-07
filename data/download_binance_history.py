"""
Binance Historical Kline Data Downloader

Downloads official Binance futures (UM) historical data from:
https://data.binance.vision/

Supports monthly aggregated ZIP files for efficient batch downloading.

Usage:
    python download_binance_history.py --timeframe 4h --start 2023-01-01 --end 2026-06-17
    python download_binance_history.py --timeframe 1d --start 2023-01-01 --end 2026-06-17
    python download_binance_history.py --all
"""
import os
import sys
import argparse
import zipfile
import io
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from urllib.request import urlopen
from urllib.error import HTTPError
import pandas as pd

from config import BINANCE_SYMBOL, DATA_PREFIX

BASE_URL = "https://data.binance.vision/data/futures/um"
TEMP_DIR = ".binance_temp"


def get_monthly_url(timeframe: str, year: int, month: int) -> str:
    """生成月度数据文件的URL"""
    month_str = f"{year:04d}-{month:02d}"
    return f"{BASE_URL}/monthly/klines/{BINANCE_SYMBOL}/{timeframe}/{BINANCE_SYMBOL}-{timeframe}-{month_str}.zip"


def get_daily_url(timeframe: str, date: datetime) -> str:
    """生成日度数据文件的URL"""
    date_str = date.strftime("%Y-%m-%d")
    return f"{BASE_URL}/daily/klines/{BINANCE_SYMBOL}/{timeframe}/{BINANCE_SYMBOL}-{timeframe}-{date_str}.zip"


def download_zip(url: str) -> bytes:
    """下载ZIP文件并返回二进制内容"""
    try:
        with urlopen(url, timeout=30) as response:
            if response.status == 200:
                return response.read()
    except HTTPError as e:
        if e.code == 404:
            return None
    except Exception as e:
        print(f"  Error downloading {url}: {e}")
    return None


def parse_csv_from_zip(zip_bytes: bytes) -> pd.DataFrame:
    """从ZIP字节中提取CSV并解析为DataFrame"""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        csv_name = z.namelist()[0]
        with z.open(csv_name) as f:
            # Binance官方CSV第一行是header，需要跳过
            df = pd.read_csv(f, skiprows=1, header=None, names=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_volume', 'count', 'taker_buy_volume',
                'taker_buy_quote_volume', 'ignore'
            ])
    return df


def download_monthly_range(timeframe: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
    """
    下载指定时间范围内的月度聚合数据
    """
    os.makedirs(TEMP_DIR, exist_ok=True)
    all_dfs = []

    current = datetime(start_date.year, start_date.month, 1)
    end_month = datetime(end_date.year, end_date.month, 1)

    print(f"Downloading {timeframe} monthly data from {start_date.date()} to {end_date.date()}...")

    while current <= end_month:
        url = get_monthly_url(timeframe, current.year, current.month)
        print(f"  [{current.strftime('%Y-%m')}] {url}", end=" ")

        zip_bytes = download_zip(url)
        if zip_bytes:
            df = parse_csv_from_zip(zip_bytes)
            all_dfs.append(df)
            print(f"-> {len(df)} rows")
        else:
            print("-> NOT FOUND (will try daily files for this month)")
            #  fallback: try daily files for this month
            daily_df = download_daily_range(timeframe, current, current + relativedelta(months=1) - timedelta(days=1))
            if daily_df is not None and len(daily_df) > 0:
                all_dfs.append(daily_df)

        current += relativedelta(months=1)

    if not all_dfs:
        print("No data downloaded!")
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)
    return combined


def download_daily_range(timeframe: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
    """
    下载指定时间范围内的日度数据（用于补充月度缺失的部分）
    """
    all_dfs = []
    current = start_date

    while current <= end_date:
        url = get_daily_url(timeframe, current)
        zip_bytes = download_zip(url)
        if zip_bytes:
            df = parse_csv_from_zip(zip_bytes)
            all_dfs.append(df)
        current += timedelta(days=1)

    if not all_dfs:
        return pd.DataFrame()

    return pd.concat(all_dfs, ignore_index=True)


def process_and_save(df: pd.DataFrame, timeframe: str, output: str):
    """
    处理原始数据并保存为标准CSV格式
    """
    if len(df) == 0:
        print(f"No data to save for {timeframe}")
        return

    # 转换timestamp为datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

    # 去重并排序
    df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)

    # 选择需要的列并重命名
    df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

    # 数据类型转换
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # 过滤无效数据
    df = df.dropna()

    df.to_csv(output, index=False)
    print(f"\nSaved: {output}")
    print(f"  Rows: {len(df)}")
    print(f"  Range: {df['timestamp'].min()} ~ {df['timestamp'].max()}")


def download_timeframe(timeframe: str, start_str: str, end_str: str, output: str):
    """下载单个周期的历史数据"""
    start_date = datetime.strptime(start_str, "%Y-%m-%d")
    end_date = datetime.strptime(end_str, "%Y-%m-%d")

    df = download_monthly_range(timeframe, start_date, end_date)
    process_and_save(df, timeframe, output)


def main():
    parser = argparse.ArgumentParser(description='Download Binance historical kline data')
    parser.add_argument('--timeframe', type=str, default=None, help='Timeframe (4h, 1d, 1w)')
    parser.add_argument('--start', type=str, default='2023-01-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default=datetime.now().strftime('%Y-%m-%d'), help='End date (YYYY-MM-DD)')
    parser.add_argument('--output', type=str, default=None, help='Output CSV filename')
    parser.add_argument('--all', action='store_true', help='Download all standard timeframes')

    args = parser.parse_args()

    if args.all or (args.timeframe is None and args.output is None):
        configs = [
            {'timeframe': '4h', 'start': '2020-01-01', 'output': f'{DATA_PREFIX}_4h.csv'},
            {'timeframe': '1d', 'start': '2020-01-01', 'output': f'{DATA_PREFIX}_daily.csv'},
            {'timeframe': '1w', 'start': '2020-01-01', 'output': f'{DATA_PREFIX}_weekly.csv'},
        ]
        for cfg in configs:
            print(f"\n{'='*60}")
            download_timeframe(cfg['timeframe'], cfg['start'], args.end, cfg['output'])
    else:
        if not args.output:
            args.output = f"{DATA_PREFIX}_{args.timeframe}.csv"
        download_timeframe(args.timeframe, args.start, args.end, args.output)

    # 清理临时文件
    import shutil
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)

    print("\nDone!")


if __name__ == '__main__':
    main()
