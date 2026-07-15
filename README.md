# ETH/BTC 量化交易策略

基于多周期特征和机器学习（XGBoost / Logistic Regression）的加密货币量化交易系统，支持回测、模拟盘和 OKX 模拟盘自动交易。

## 项目结构

```
.
├── config.py                    # 全局配置（标的、周期、风控、ML 参数）
├── core/                        # 核心共享模块
│   ├── features.py              # 多周期特征工程
│   ├── indicators.py            # 技术指标（EMA/MA/RSI/MACD/BB）
│   ├── trailing_stop.py         # 统一止盈引擎
│   └── paths.py                 # 项目路径管理
├── exchange/                    # 交易所 API 封装
│   ├── exchange_client.py       # CCXT / Binance 封装
│   └── okx_api_client.py        # OKX v5 REST 客户端
├── data/                        # 数据下载
│   ├── download_data.py
│   ├── download_binance_history.py
│   └── download_okx_mark_price.py
├── data_assets/                 # 历史行情 CSV
│   ├── btc/
│   └── eth/
├── training/                    # 模型训练
│   ├── ml_model.py              # XGBoost 训练
│   └── ml_model_linear.py       # 逻辑回归训练
├── backtesting/                 # 回测
│   ├── backtest.py              # 单模型回测
│   ├── walkforward_backtest.py  # 滚动前向回测
│   └── scan_threshold.py        # 阈值扫描
├── live_trading/                # 实盘/模拟盘
│   ├── live_paper_trading.py    # OKX 模拟盘自动交易机器人
│   └── trading_state.json       # 运行时状态（自动生成）
├── scripts/                     # 工具/诊断脚本
│   ├── check_okx.py
│   ├── test_exchange_api.py
│   ├── test_okx.py
│   └── test_proxy.py
├── models/                      # 序列化模型和特征名
├── reports/                     # 回测/训练报告和图表
├── .env                         # API 密钥（勿提交）
├── requirements.txt
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API 密钥

复制 `.env` 模板并填写你的 OKX 模拟盘 API 密钥：

```env
OKX_API_KEY=你的Key
OKX_SECRET=你的Secret
OKX_PASSPHRASE=你的Passphrase
OKX_PROXY=http://127.0.0.1:7892  # 可选
```

### 3. 训练模型

```bash
python -m training.ml_model_linear
```

### 4. 回测

```bash
python -m backtesting.backtest --threshold 0.65 --plot
```

### 5. 模拟盘交易

```bash
# 干跑模式（出信号、不下单）
python -m live_trading.live_paper_trading --proxy http://127.0.0.1:7892 --dry-run

# OKX 模拟盘自动交易
python -m live_trading.live_paper_trading --proxy http://127.0.0.1:7892 --live

# 持续循环监控
python -m live_trading.live_paper_trading --loop --proxy http://127.0.0.1:7892 --live
```

启动后打开 `http://localhost:8080` 可查看监控面板。

## Mac 一键部署

项目已提供 `setup.sh` 和 `start.sh`，在 MacBook 上打开终端即可一键安装并运行。

### 方式一：本地压缩包部署（推荐，包含预训练模型和数据）

在当前机器生成部署包：

```bash
./package.sh
```

会在 `dist/` 目录生成类似 `crypto-trading-mac-20260715_010501.tar.gz` 的文件。

将压缩包复制到目标 Mac，然后在目标 Mac 上解压并部署：

```bash
tar -xzf crypto-trading-mac-20260715_010501.tar.gz
cd crypto-trading
./setup.sh
```

配置 API 密钥：

```bash
nano .env
```

运行：

```bash
./start.sh              # 干跑模式（默认， safest，只出信号不下单）
./start.sh demo         # OKX 演示环境自动交易
./start.sh live         # OKX 实盘自动交易（谨慎）
./start.sh loop         # 演示环境持续循环监控
./start.sh loop-live    # 实盘持续循环监控（谨慎）
./start.sh backtest     # 回测
./start.sh train        # 重新训练模型
```

### 方式二：从 GitHub 拉取

```bash
curl -fsSL https://raw.githubusercontent.com/weishao-996/crypto-trading/main/setup.sh | bash
```

或手动执行：

```bash
git clone git@github.com:weishao-996/crypto-trading.git ~/workspace/crypto-trading
cd ~/workspace/crypto-trading
./setup.sh
```

### 模型选择

通过环境变量选择模型：

```bash
MODEL_PREFIX=xgb MODEL_SUFFIX=1h ./start.sh demo
```

| 环境变量 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `MODEL_PREFIX` | `xgb`, `lr` | `xgb` | 模型类型 |
| `MODEL_SUFFIX` | `1h`, `h4`, `daily` | `1h` | 模型周期 |
| `THRESHOLD` | 0~1 | `0.65` | 信号概率阈值 |

### 运行模式

| 命令 | 说明 |
|---|---|
| `./start.sh` | 干跑，输出信号，不下单 |
| `./start.sh demo` | 演示环境真实下单 |
| `./start.sh live` | 实盘真实下单 |
| `./start.sh loop` | 演示环境循环监控 |
| `./start.sh loop-live` | 实盘循环监控 |
| `./start.sh backtest` | 回测 |
| `./start.sh train` | 训练模型 |

## 配置说明

主要配置在 `config.py`：

| 参数 | 说明 |
|---|---|
| `ASSET` | 交易标的，如 `'ETH'`、`'BTC'` |
| `RISK_CONFIG['max_position_pct']` | 单笔仓位占本金比例 |
| `RISK_CONFIG['leverage']` | 合约杠杆倍数 |
| `RISK_CONFIG['stop_loss_pct']` | 固定止损百分比 |
| `RISK_CONFIG['trailing_activation']` | 移动止盈激活阈值 |
| `RISK_CONFIG['trailing_stop_pct']` | 移动止盈回撤阈值 |

## 注意事项

- `.env` 包含 API 密钥，已加入 `.gitignore`，请勿提交到版本库。
- `models/*.pkl` 和 `reports/*` 是生成文件，可根据需要加入 `.gitignore`。
- `live_trading/trading_state.json` 是运行时状态文件，断线重连后会自动恢复移动止盈追踪。
