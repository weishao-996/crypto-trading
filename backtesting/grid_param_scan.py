"""
网格参数扫描对比工具

对比不同 range_pct / grid_count 组合在回测中的表现。
用法:
    PYTHONPATH=. python backtesting/grid_param_scan.py
"""
import os
import sys
import json
import copy
from typing import Dict, List

import pandas as pd

# 先把项目根目录加入路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import backtesting.backtest as bt
from config import GRID_CONFIG, DATA_PREFIX
from core.paths import MODEL_DIR


PROB_THRESHOLD = 0.65
MODEL_SUFFIX = 'h4'
MODEL_PREFIX = 'xgb'
TEST_ONLY = True


def load_data():
    print("Loading data...")
    w = pd.read_csv(f'{DATA_PREFIX}_weekly.csv', parse_dates=['timestamp'])
    d = pd.read_csv(f'{DATA_PREFIX}_daily.csv', parse_dates=['timestamp'])
    h = pd.read_csv(f'{DATA_PREFIX}_4h.csv', parse_dates=['timestamp'])
    h1 = pd.read_csv(f'{DATA_PREFIX}_1h.csv', parse_dates=['timestamp'])
    return w, d, h, h1


def build_features(w, d, h):
    features = bt.build_backtest_features(w, d, h, base_timeframe=MODEL_SUFFIX)
    base_prices = h[['timestamp', 'high', 'low', 'open']].copy()
    features = features.merge(base_prices, on='timestamp', how='left')
    return features


def run_with_config(features, h1, long_model, long_features, short_model, short_features,
                    grid_cfg: Dict) -> Dict:
    """使用指定网格配置跑一次回测，返回关键指标"""
    # 原地更新 GRID_CONFIG（backtest.py 导入的是同一个 dict 引用）
    GRID_CONFIG.update(grid_cfg)

    trailing_engine = bt.TrailingStopEngine(mode='basic')
    state = bt.run_backtest(
        features,
        long_model, long_features,
        short_model, short_features,
        threshold=PROB_THRESHOLD,
        max_trades=None,
        trailing_engine=trailing_engine,
        h1_df=h1,
        grid_enabled=True
    )
    metrics = bt.calculate_metrics(state)
    metrics['grid_pnl'] = state.grid_pnl
    metrics['grid_trades'] = len([t for t in state.trades if t.side == 'grid'])
    metrics['long_trades'] = len([t for t in state.trades if t.side == 'long'])
    metrics['short_trades'] = len([t for t in state.trades if t.side == 'short'])
    return metrics, state


def main():
    # 保存原始配置
    original_grid_config = copy.deepcopy(GRID_CONFIG)

    w, d, h, h1 = load_data()
    features = build_features(w, d, h)

    if TEST_ONLY:
        split_idx = int(len(features) * 0.8)
        features = features.iloc[split_idx:].reset_index(drop=True)
        h1 = h1[h1['timestamp'] >= features['timestamp'].iloc[0]].reset_index(drop=True)
        print(f"Test-only mode: {len(features)} rows\n")

    print("Loading models...")
    long_model, long_features = bt.load_model_and_features('LONG', MODEL_SUFFIX, MODEL_PREFIX)
    short_model, short_features = bt.load_model_and_features('SHORT', MODEL_SUFFIX, MODEL_PREFIX)

    param_grid = [
        {'range_pct': 0.02, 'grid_count': 5, 'use_dynamic_range': False, 'label': 'fixed ±2% 5格'},
        {'range_pct': 0.015, 'grid_count': 5, 'use_dynamic_range': False, 'label': 'fixed ±1.5% 5格'},
        {'range_pct': 0.012, 'grid_count': 7, 'use_dynamic_range': False, 'label': 'fixed ±1.2% 7格'},
        {'range_pct': 0.02, 'grid_count': 5, 'use_dynamic_range': True, 'label': 'dynamic ±2% 5格'},
        {'range_pct': 0.015, 'grid_count': 5, 'use_dynamic_range': True, 'label': 'dynamic ±1.5% 5格'},
        {'range_pct': 0.012, 'grid_count': 7, 'use_dynamic_range': True, 'label': 'dynamic ±1.2% 7格'},
    ]

    results = []
    for params in param_grid:
        label = params.pop('label')
        print(f"\n{'='*60}")
        print(f"[扫描] {label} | range_pct={params['range_pct']}, grid_count={params['grid_count']}")
        print('='*60)

        # 恢复原始配置后再应用当前参数
        GRID_CONFIG.clear()
        GRID_CONFIG.update(copy.deepcopy(original_grid_config))
        GRID_CONFIG.update(params)

        metrics, state = run_with_config(
            features, h1,
            long_model, long_features,
            short_model, short_features,
            params
        )
        results.append({
            'label': label,
            'range_pct': params['range_pct'],
            'grid_count': params['grid_count'],
            'final_capital': metrics['final_capital'],
            'total_return_pct': metrics['total_return_pct'],
            'total_trades': metrics['total_trades'],
            'grid_trades': metrics['grid_trades'],
            'long_trades': metrics['long_trades'],
            'short_trades': metrics['short_trades'],
            'grid_pnl': metrics['grid_pnl'],
            'win_rate': metrics['win_rate'],
            'max_drawdown_pct': metrics['max_drawdown_pct'],
            'sharpe_ratio': metrics['sharpe_ratio'],
        })

    # 恢复原始配置
    GRID_CONFIG.clear()
    GRID_CONFIG.update(original_grid_config)

    # 输出对比表
    print("\n" + "="*100)
    print("网格参数对比结果")
    print("="*100)
    header = (f"{'参数':<18} {'总收益%':>10} {'最终资金':>10} {'总交易':>8} "
              f"{'网格交易':>8} {'网格PnL':>10} {'胜率%':>8} {'最大回撤%':>10} {'夏普':>8}")
    print(header)
    print("-"*100)
    for r in results:
        print(f"{r['label']:<18} {r['total_return_pct']:>10.2f} {r['final_capital']:>10.2f} "
              f"{r['total_trades']:>8} {r['grid_trades']:>8} {r['grid_pnl']:>10.2f} "
              f"{r['win_rate']:>8.2f} {r['max_drawdown_pct']:>10.2f} {r['sharpe_ratio']:>8.2f}")
    print("="*100)

    # 保存 JSON
    out_path = 'reports/grid_param_scan.json'
    os.makedirs('reports', exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n详细结果已保存: {out_path}")


if __name__ == '__main__':
    main()
