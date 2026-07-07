"""
Threshold Grid Search for Backtest

Scans multiple probability thresholds and reports metrics on test set only.

Usage:
    python scan_threshold.py
"""
import os
import json
import pickle
import subprocess
import sys
from typing import List, Dict
import pandas as pd

from core.paths import REPORT_DIR


def run_backtest(threshold: float, model_prefix: str = 'xgb', model_suffix: str = 'h4') -> Dict:
    """Run backtest with given threshold and parse report"""
    cmd = [sys.executable, '-m', 'backtesting.backtest', '--test-only', '--threshold', str(threshold), '--model-prefix', model_prefix, '--model-suffix', model_suffix]
    result = subprocess.run(cmd, capture_output=True, text=True)
    # Load the saved JSON report
    report_path = os.path.join(REPORT_DIR, 'backtest_report.json')
    if os.path.exists(report_path):
        with open(report_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Threshold Scan')
    parser.add_argument('--model-prefix', type=str, default='xgb', help='Model prefix (xgb or lr)')
    parser.add_argument('--model-suffix', type=str, default='h4', help='Model suffix (h4 or 1h or daily)')
    args = parser.parse_args()

    thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    results = []

    print("=" * 80)
    print(f"Threshold Scan Results (Test Set Only) | Model: {args.model_prefix}_{args.model_suffix}")
    print("=" * 80)
    print(f"{'Threshold':>10} | {'Return%':>8} | {'Trades':>6} | {'Win%':>6} | {'MaxDD%':>7} | {'Sharpe':>6} | {'Eval':>10}")
    print("-" * 80)

    for t in thresholds:
        metrics = run_backtest(t, args.model_prefix, args.model_suffix)
        if not metrics:
            continue

        ret = metrics.get('total_return_pct', 0)
        trades = metrics.get('total_trades', 0)
        win = metrics.get('win_rate', 0)
        dd = metrics.get('max_drawdown_pct', 0)
        sharpe = metrics.get('sharpe_ratio', 0)

        # 简单评价：交易次数>10 + 夏普>0.5 + 回撤<20%
        if trades >= 10 and sharpe >= 0.5 and dd > -25:
            eval_str = "OK"
        elif trades >= 5 and sharpe >= 0.3:
            eval_str = "Marginal"
        else:
            eval_str = "Poor"

        print(f"{t:>10.2f} | {ret:>8.2f} | {trades:>6} | {win:>6.1f} | {dd:>7.2f} | {sharpe:>6.2f} | {eval_str:>10}")

        results.append({
            'threshold': t,
            'return_pct': ret,
            'trades': trades,
            'win_rate': win,
            'max_drawdown': dd,
            'sharpe': sharpe,
        })

    # 保存扫描结果
    df = pd.DataFrame(results)
    out_name = os.path.join(REPORT_DIR, f'threshold_scan_{args.model_prefix}.csv')
    df.to_csv(out_name, index=False)
    print(f"\nScan saved: {out_name}")

    # 推荐最优阈值（综合评分）
    if len(df) > 0:
        # 综合评分：收益高、回撤小、交易次数适中、夏普高
        df['score'] = (
            df['return_pct'] * 0.3 +
            (df['max_drawdown'].abs() * -1) * 0.3 +  # 回撤负分
            df['sharpe'] * 10 * 0.2 +
            df['trades'].clip(10, 100) * 0.1
        )
        best = df.loc[df['score'].idxmax()]
        print(f"\nRecommended threshold: {best['threshold']:.2f} (score={best['score']:.2f})")


if __name__ == '__main__':
    main()
