"""
ML Model Training Pipeline

Trains separate XGBoost models for LONG and SHORT entry prediction.

Usage:
    python ml_model.py

Outputs:
    - models/xgb_long_model.pkl
    - models/xgb_short_model.pkl
    - models/feature_names.json
    - reports/feature_importance_long.png
    - reports/feature_importance_short.png
    - reports/training_report.json
"""
import os
import json
import pickle
import argparse
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report

import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core.features import FeatureEngineer
from config import STRATEGY_PARAMS, DATA_PREFIX, ASSET, ML_CONFIG
from core.paths import MODEL_DIR, REPORT_DIR

TEST_SIZE = 0.2
RANDOM_STATE = 42

# 默认训练配置
BASE_TIMEFRAME = 'h4'  # 'h4' / '1h' / 'daily'


def ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)


def load_data(weekly_path: str = None,
              daily_path: str = None,
              h4_path: str = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """加载历史数据（默认4H）"""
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


def load_data_for_timeframe(base_timeframe: str = 'h4') -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """根据基础周期加载对应数据"""
    w = pd.read_csv(f'{DATA_PREFIX}_weekly.csv', parse_dates=['timestamp'])
    d = pd.read_csv(f'{DATA_PREFIX}_daily.csv', parse_dates=['timestamp'])
    if base_timeframe == '1h':
        h = pd.read_csv(f'{DATA_PREFIX}_1h.csv', parse_dates=['timestamp'])
    else:
        h = pd.read_csv(f'{DATA_PREFIX}_4h.csv', parse_dates=['timestamp'])
    return w, d, h


def build_dataset(weekly_df: pd.DataFrame,
                  daily_df: pd.DataFrame,
                  base_df: pd.DataFrame,
                  base_timeframe: str = BASE_TIMEFRAME) -> pd.DataFrame:
    """
    构建完整的数据集（特征 + 标签）
    """
    print(f"[1/4] 构建特征 (主轴: {base_timeframe})...")
    engineer = FeatureEngineer(
        ema_period=STRATEGY_PARAMS['ema_fast_period'],
        ma_period=STRATEGY_PARAMS['ma_slow_period']
    )
    features = engineer.build_features(weekly_df, daily_df, base_df, base_timeframe=base_timeframe)

    print("[2/4] 生成标签...")
    if base_timeframe == 'daily':
        label_df = daily_df
    else:
        label_df = base_df

    forward_bars = ML_CONFIG['forward_bars'][base_timeframe]
    labeled = FeatureEngineer.generate_labels(
        label_df,
        forward_bars=forward_bars,
        take_profit_pct=ML_CONFIG['take_profit_pct'],
        stop_loss_pct=ML_CONFIG['stop_loss_pct'],
        trailing_activation=ML_CONFIG['trailing_activation'],
        trailing_stop_pct=ML_CONFIG['trailing_stop_pct'],
        use_trailing_stop=ML_CONFIG['use_trailing_stop_in_labels'],
        base_timeframe=base_timeframe
    )

    # 将标签合并到特征（按timestamp对齐）
    features = features.merge(
        labeled[['timestamp', 'label_long', 'label_short']],
        on='timestamp',
        how='inner'
    )

    print(f"[Dataset] Total samples: {len(features)}")
    print(f"[Dataset] Long positive rate: {features['label_long'].mean():.3f}")
    print(f"[Dataset] Short positive rate: {features['label_short'].mean():.3f}")

    return features


def select_feature_columns(df: pd.DataFrame) -> List[str]:
    """选择用于训练的特征列（排除timestamp、标签、非数值列）"""
    exclude = ['timestamp', 'label_long', 'label_short', 'open', 'high', 'low', 'close', 'volume']
    cols = [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.float32, np.int64, np.int32]]
    return cols


def time_series_split(df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """按时间顺序切分训练集和测试集"""
    split_idx = int(len(df) * (1 - test_size))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test


def train_model(train_df: pd.DataFrame,
                test_df: pd.DataFrame,
                feature_cols: List[str],
                label_col: str,
                model_name: str) -> Tuple[xgb.XGBClassifier, Dict]:
    """
    训练XGBoost分类模型
    """
    X_train = train_df[feature_cols]
    y_train = train_df[label_col]
    X_test = test_df[feature_cols]
    y_test = test_df[label_col]

    # 计算类别权重（处理不平衡）
    pos_ratio = y_train.mean()
    scale_pos_weight = (1 - pos_ratio) / pos_ratio if pos_ratio > 0 else 1.0
    print(f"[{model_name}] scale_pos_weight: {scale_pos_weight:.2f}")

    model = xgb.XGBClassifier(
        n_estimators=200,         # 减少树的数量，降低过拟合
        max_depth=3,              # 深度降到3，模型更简单，泛化更好
        learning_rate=0.08,       # 稍微提高学习率，补偿树减少
        subsample=0.7,            # 降低采样率，增加随机性
        colsample_bytree=0.7,     # 降低列采样率
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        reg_alpha=0.5,            # 加强L1正则化
        reg_lambda=2.0,           # 加强L2正则化
        min_child_weight=10,      # 提高最小叶子权重，抑制细碎分裂
        gamma=0.2,                # 增加分裂惩罚
    )

    # 早停
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    # 预测
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # 评估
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

    return model, metrics


def plot_feature_importance(model: xgb.XGBClassifier,
                            feature_cols: List[str],
                            model_name: str) -> str:
    """绘制特征重要性图"""
    importance = model.feature_importances_
    feat_imp = pd.DataFrame({
        'feature': feature_cols,
        'importance': importance
    }).sort_values('importance', ascending=True).tail(20)

    plt.figure(figsize=(10, 8))
    plt.barh(feat_imp['feature'], feat_imp['importance'])
    plt.title(f'{model_name} - Top 20 Feature Importance')
    plt.xlabel('Importance')
    plt.tight_layout()

    path = os.path.join(REPORT_DIR, f'feature_importance_{model_name.lower()}.png')
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def save_model(model: xgb.XGBClassifier, feature_cols: List[str], model_name: str, base_tf: str = BASE_TIMEFRAME):
    """保存模型和特征名"""
    suffix = f"_{base_tf}"
    model_path = os.path.join(MODEL_DIR, f'xgb_{model_name.lower()}{suffix}_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    feat_path = os.path.join(MODEL_DIR, f'feature_names_{model_name.lower()}{suffix}.json')
    with open(feat_path, 'w', encoding='utf-8') as f:
        json.dump(feature_cols, f, indent=2)

    print(f"[{model_name}] Model saved to {model_path}")


def train_both_models(base_timeframe: str = BASE_TIMEFRAME):
    """训练做多和做空两个模型"""
    ensure_dirs()

    print("=" * 50)
    print(f"{ASSET} ML Model Training Pipeline ({base_timeframe})")
    print("=" * 50)

    # 加载数据
    print("[0/4] 加载数据...")
    w, d, h = load_data_for_timeframe(base_timeframe)

    # 构建数据集
    dataset = build_dataset(w, d, h, base_timeframe=base_timeframe)

    # 选择特征
    feature_cols = select_feature_columns(dataset)
    print(f"[3/4] 选中 {len(feature_cols)} 个特征")

    # 时间序列切分
    train_df, test_df = time_series_split(dataset, test_size=TEST_SIZE)
    print(f"[Split] Train: {len(train_df)}, Test: {len(test_df)}")

    report = {
        'training_time': datetime.now().isoformat(),
        'base_timeframe': base_timeframe,
        'forward_bars': ML_CONFIG['forward_bars'][base_timeframe],
        'take_profit_pct': ML_CONFIG['take_profit_pct'],
        'stop_loss_pct': ML_CONFIG['stop_loss_pct'],
        'trailing_activation': ML_CONFIG['trailing_activation'],
        'trailing_stop_pct': ML_CONFIG['trailing_stop_pct'],
        'use_trailing_stop_in_labels': ML_CONFIG['use_trailing_stop_in_labels'],
        'feature_count': len(feature_cols),
        'features': feature_cols,
    }

    # 训练做多模型
    print("\n" + "-" * 50)
    print("Training LONG Model")
    print("-" * 50)
    long_model, long_metrics = train_model(
        train_df, test_df, feature_cols, 'label_long', 'LONG'
    )
    long_imp_path = plot_feature_importance(long_model, feature_cols, 'LONG')
    save_model(long_model, feature_cols, 'LONG', base_timeframe)
    report['long'] = long_metrics
    report['long']['feature_importance_plot'] = long_imp_path

    # 训练做空模型
    print("\n" + "-" * 50)
    print("Training SHORT Model")
    print("-" * 50)
    short_model, short_metrics = train_model(
        train_df, test_df, feature_cols, 'label_short', 'SHORT'
    )
    short_imp_path = plot_feature_importance(short_model, feature_cols, 'SHORT')
    save_model(short_model, feature_cols, 'SHORT', base_timeframe)
    report['short'] = short_metrics
    report['short']['feature_importance_plot'] = short_imp_path

    # 保存报告
    report_path = os.path.join(REPORT_DIR, 'training_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("Training Complete")
    print("=" * 50)
    print(f"Models saved to ./{MODEL_DIR}/")
    print(f"Reports saved to ./{REPORT_DIR}/")
    print(f"Report: {report_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train XGBoost LONG/SHORT models')
    parser.add_argument('--base-timeframe', type=str, default=BASE_TIMEFRAME,
                        choices=['1h', 'h4', 'daily'],
                        help='Base timeframe for training (1h/h4/daily)')
    args = parser.parse_args()
    train_both_models(base_timeframe=args.base_timeframe)
