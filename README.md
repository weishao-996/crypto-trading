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

项目已提供 `setup.sh` 和 `start.sh`，在 MacBook 上打开终端即可一键拉取并运行。

### 1. 一键安装

```bash
curl -fsSL https://raw.githubusercontent.com/weishao-996/crypto-trading/main/setup.sh | bash
```

或手动执行：

```bash
git clone git@github.com:weishao-996/crypto-trading.git ~/workspace/crypto-trading
cd ~/workspace/crypto-trading
./setup.sh
```

`setup.sh` 会自动完成：
- 克隆仓库到 `~/workspace/crypto-trading`
- 创建 Python 虚拟环境 `.venv`
- 安装 `requirements.txt` 依赖
- 生成 `.env` 模板文件

### 2. 配置 OKX 模拟盘 API

`setup.sh` 已经自动从 `.env.example` 复制了一份 `.env` 文件。`.env` 是隐藏文件，在 Finder 中默认看不到，建议用终端编辑：

```bash
cd ~/workspace/crypto-trading
nano .env
```

填入你的 OKX 模拟盘 API 密钥：

```env
OKX_API_KEY=你的Key
OKX_SECRET=你的Secret
OKX_PASSPHRASE=你的Passphrase
OKX_PROXY=http://127.0.0.1:7890  # 如果需要代理
```

保存：`Ctrl+O` 回车，退出：`Ctrl+X`。

> 如果 `setup.sh` 没有生成 `.env`，手动复制：
> ```bash
> cp .env.example .env
> nano .env
> ```

### 3. 一键运行

```bash
cd ~/workspace/crypto-trading

# 干跑模式（默认， safest，只出信号不下单）
./start.sh

# OKX 模拟盘自动交易
./start.sh paper

# 持续循环监控
./start.sh loop

# 回测
./start.sh backtest
```

## 配置说明

主要配置在 `config.py`：

| 参数 | 说明 |
|------|------|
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
