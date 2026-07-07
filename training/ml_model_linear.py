"""
Linear Model Training Pipeline (Logistic Regression)

Replaces XGBoost with strong-regularized Logistic Regression
to test whether the strategy has real linear alpha or just non-linear overfitting.

Usage:
    python ml_model_linear.py

Outputs:
    - models/lr_long_model.pkl
    - models/lr_short_model.pkl
    - models/feature_names_long.json
    - models/feature_names_short.json
    - reports/training_report_linear.json
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from core.features import FeatureEngineer
from config import STRATEGY_PARAMS, DATA_PREFIX, ASSET
from core.paths import MODEL_DIR, REPORT_DIR

FORWARD_BARS_1H = 24        # 24根1H = 24小时（更宽窗口）
FORWARD_BARS_H4 = 8         # 8根4H = 32小时
FORWARD_BARS_DAILY = 4      # 4个交易日

TAKE_PROFIT_PCT_1H = 0.015  # 1H级别止盈1.5%（更低目标）
MAX_DRAWDOWN_PCT_1H = 0.04  # 1H级别回撤容忍4%（更宽松）

TAKE_PROFIT_PCT_H4 = 0.04   # 4H级别止盈4%
MAX_DRAWDOWN_PCT_H4 = 0.06  # 4H级别回撤容忍6%

TEST_SIZE = 0.2
RANDOM_STATE = 42
BASE_TIMEFRAME = '1h'  # 可改为 '1h'


def ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)


def load_data(weekly_path=None, daily_path=None, h4_path=None):
    if weekly_path is None:
        weekly_path = f'{DATA_PREFIX}_weekly.csv'
    if daily_path is None:
        daily_path = f'{DATA_PREFIX}_daily.csv'
    if h4_path is None:
        h4_path = f'{DATA_PREFIX}_4h.csv'
    w = pd.read_csv(weekly_path, parse_dates=['timestamp'])
    d = pd.read_csv(daily_path, parse_dates=['timestamp'])
    h = pd.read_csv(h4_path, parse_dates=['timestamp'])
    return w, d, h


def load_data_for_timeframe(base_timeframe='h4'):
    """根据基础周期加载对应数据"""
    w = pd.read_csv(f'{DATA_PREFIX}_weekly.csv', parse_dates=['timestamp'])
    d = pd.read_csv(f'{DATA_PREFIX}_daily.csv', parse_dates=['timestamp'])
    if base_timeframe == '1h':
        h = pd.read_csv(f'{DATA_PREFIX}_1h.csv', parse_dates=['timestamp'])
    else:
        h = pd.read_csv(f'{DATA_PREFIX}_4h.csv', parse_dates=['timestamp'])
    return w, d, h


def build_dataset(weekly_df, daily_df, h4_df, base_timeframe=BASE_TIMEFRAME):
    print(f"[1/4] 构建特征 (主轴: {base_timeframe})...")
    engineer = FeatureEngineer(
        ema_period=STRATEGY_PARAMS['ema_fast_period'],
        ma_period=STRATEGY_PARAMS['ma_slow_period']
    )

    # 根据基础周期传入正确的数据
    if base_timeframe == '1h':
        base_df = h4_df  # 参数名是h4_df但传入的是1H数据
    else:
        base_df = h4_df

    features = engineer.build_features(weekly_df, daily_df, base_df, base_timeframe=base_timeframe)

    print("[2/4] 生成标签...")
    if base_timeframe == '1h':
        forward_bars = FORWARD_BARS_1H
        take_profit = TAKE_PROFIT_PCT_1H
        max_drawdown = MAX_DRAWDOWN_PCT_1H
        label_df = h4_df  # 1H数据
    elif base_timeframe == 'daily':
        forward_bars = FORWARD_BARS_DAILY
        take_profit = TAKE_PROFIT_PCT_H4  # 日线用更宽松的参数
        max_drawdown = MAX_DRAWDOWN_PCT_H4
        label_df = daily_df
    else:
        forward_bars = FORWARD_BARS_H4
        take_profit = TAKE_PROFIT_PCT_H4
        max_drawdown = MAX_DRAWDOWN_PCT_H4
        label_df = h4_df

    labeled = FeatureEngineer.generate_labels(
        label_df,
        forward_bars=forward_bars,
        take_profit_pct=take_profit,
        max_drawdown_pct=max_drawdown,
        base_timeframe=base_timeframe
    )

    features = features.merge(
        labeled[['timestamp', 'label_long', 'label_short']],
        on='timestamp', how='inner'
    )

    print(f"[Dataset] Total samples: {len(features)}")
    print(f"[Dataset] Long positive rate: {features['label_long'].mean():.3f}")
    print(f"[Dataset] Short positive rate: {features['label_short'].mean():.3f}")
    return features


def select_feature_columns(df):
    exclude = ['timestamp', 'label_long', 'label_short', 'open', 'high', 'low', 'close', 'volume']
    cols = [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.float32, np.int64, np.int32]]
    return cols


def time_series_split(df, test_size=0.2):
    split_idx = int(len(df) * (1 - test_size))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test


def train_linear_model(train_df, test_df, feature_cols, label_col, model_name):
    """训练逻辑回归模型（带标准化）"""
    X_train = train_df[feature_cols].values
    y_train = train_df[label_col].values
    X_test = test_df[feature_cols].values
    y_test = test_df[label_col].values

    # 标准化（线性模型必需）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 强正则化逻辑回归
    model = LogisticRegression(
        penalty='l2',
        C=0.05,                  # 非常强的正则化（默认1.0）
        class_weight='balanced',  # 自动处理类别不平衡
        max_iter=1000,
        solver='lbfgs',
        random_state=RANDOM_STATE,
    )

    model.fit(X_train_scaled, y_train)

    # 预测
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_test, y_prob)),
        'pos_rate_train': float(y_train.mean()),
        'pos_rate_test': float(y_test.mean()),
    }

    print(f"[{model_name}] Accuracy: {metrics['accuracy']:.3f}")
    print(f"[{model_name}] Precision: {metrics['precision']:.3f}")
    print(f"[{model_name}] Recall: {metrics['recall']:.3f}")
    print(f"[{model_name}] F1: {metrics['f1']:.3f}")
    print(f"[{model_name}] ROC-AUC: {metrics['roc_auc']:.3f}")

    # 查看Top10正/负权重特征（线性模型可解释）
    coef = pd.Series(model.coef_[0], index=feature_cols)
    print(f"\n[{model_name}] Top 5 positive features:")
    print(coef.nlargest(5).to_string())
    print(f"\n[{model_name}] Top 5 negative features:")
    print(coef.nsmallest(5).to_string())

    return {'model': model, 'scaler': scaler}, metrics


def save_model(artifact, feature_cols, model_name, base_tf=BASE_TIMEFRAME):
    suffix = f"_{base_tf}"
    model_path = os.path.join(MODEL_DIR, f'lr_{model_name.lower()}{suffix}_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(artifact, f)

    feat_path = os.path.join(MODEL_DIR, f'feature_names_{model_name.lower()}{suffix}.json')
    with open(feat_path, 'w', encoding='utf-8') as f:
        json.dump(feature_cols, f, indent=2)

    print(f"[{model_name}] Model saved to {model_path}")


def train_both_models():
    ensure_dirs()

    print("=" * 50)
    print(f"{ASSET} Linear Model Training Pipeline")
    print("=" * 50)

    print("[0/4] 加载数据...")
    w, d, h = load_data_for_timeframe(BASE_TIMEFRAME)

    dataset = build_dataset(w, d, h, base_timeframe=BASE_TIMEFRAME)
    feature_cols = select_feature_columns(dataset)
    print(f"[3/4] 选中 {len(feature_cols)} 个特征")

    train_df, test_df = time_series_split(dataset, test_size=TEST_SIZE)
    print(f"[Split] Train: {len(train_df)}, Test: {len(test_df)}")

    if BASE_TIMEFRAME == '1h':
        fwd = FORWARD_BARS_1H
        tp = TAKE_PROFIT_PCT_1H
        dd = MAX_DRAWDOWN_PCT_1H
    elif BASE_TIMEFRAME == 'daily':
        fwd = FORWARD_BARS_DAILY
        tp = TAKE_PROFIT_PCT_H4
        dd = MAX_DRAWDOWN_PCT_H4
    else:
        fwd = FORWARD_BARS_H4
        tp = TAKE_PROFIT_PCT_H4
        dd = MAX_DRAWDOWN_PCT_H4

    report = {
        'training_time': datetime.now().isoformat(),
        'base_timeframe': BASE_TIMEFRAME,
        'forward_bars': fwd,
        'take_profit_pct': tp,
        'max_drawdown_pct': dd,
        'feature_count': len(feature_cols),
        'features': feature_cols,
        'model_type': 'LogisticRegression(C=0.05, L2)',
    }

    # 训练做多模型
    print("\n" + "-" * 50)
    print("Training LONG Model")
    print("-" * 50)
    long_artifact, long_metrics = train_linear_model(
        train_df, test_df, feature_cols, 'label_long', 'LONG'
    )
    save_model(long_artifact, feature_cols, 'LONG', BASE_TIMEFRAME)
    report['long'] = long_metrics

    # 训练做空模型
    print("\n" + "-" * 50)
    print("Training SHORT Model")
    print("-" * 50)
    short_artifact, short_metrics = train_linear_model(
        train_df, test_df, feature_cols, 'label_short', 'SHORT'
    )
    save_model(short_artifact, feature_cols, 'SHORT', BASE_TIMEFRAME)
    report['short'] = short_metrics

    # 保存报告
    report_path = os.path.join(REPORT_DIR, 'training_report_linear.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("Training Complete")
    print("=" * 50)
    print(f"Models saved to ./{MODEL_DIR}/")
    print(f"Report: {report_path}")


if __name__ == '__main__':
    train_both_models()
