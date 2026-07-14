"""
Multi-Timeframe Quantitative Strategy Configuration
"""

# ========== Asset Configuration ==========
ASSET = 'ETH'                          # 核心交易标的，可切换为 BTC、SOL 等

# 派生标识（修改 ASSET 后自动生效）
SYMBOL = f'{ASSET}/USDT'               # CCXT 格式
BINANCE_SYMBOL = f'{ASSET}USDT'        # Binance Futures 格式
OKX_INST_ID = f'{ASSET}-USDT-SWAP'     # OKX 合约格式
DATA_PREFIX = f'data_assets/{ASSET.lower()}/{ASSET.lower()}'  # 本地数据文件名前缀（按币种分文件夹）

# OKX 合约面值（1张 = ? 币），不同币种不同
OKX_CONTRACT_SIZE = {
    'BTC': 0.01,
    'ETH': 0.1,
    'SOL': 1.0,
}.get(ASSET, 0.01)

# ========== Exchange Configuration ==========
EXCHANGE_CONFIG = {
    'exchange_id': 'binance',      # 交易所ID
    'api_key': '',                 # API Key
    'api_secret': '',              # API Secret
    'sandbox': True,               # 是否使用模拟盘
    'options': {
        'defaultType': 'future',   # 使用合约市场 (spot/contract)
    }
}

# ========== Timeframes ==========
TIMEFRAMES = {
    'weekly': '1w',
    'daily': '1d',
    'h4': '4h'
}

# ========== Strategy Parameters ==========
STRATEGY_PARAMS = {
    # 均线周期
    'ema_fast_period': 15,         # EMA快线周期
    'ma_slow_period': 50,          # MA慢线周期

    # 回踩确认参数
    'pullback_threshold': 0.005,   # 价格接近EMA15的阈值 (0.5%)
    'confirmation_bars': 2,        # 4小时确认K线数量

    # 趋势过滤
    'trend_align_required': True,  # 是否要求多周期趋势一致
}

# ========== Risk Management ==========
RISK_CONFIG = {
    'max_position_pct': 0.1,       # 单笔最大仓位 (10%)
    'stop_loss_pct': 0.02,         # 固定止损百分比 (2%)
    'take_profit_pct': 0.02,       # 固定止盈百分比 (2%)
    'trailing_stop_pct': 0.03,     # 移动止盈回撤百分比 (3%)
    'trailing_activation': 0.01,   # 移动止盈激活阈值 (1%盈利后激活)

    # ---------- 趋势结构确认过滤（默认关闭） ----------
    'trend_structure_enabled': False,      # 是否启用价格结构过滤
    'trend_structure_adx_threshold': 25.0, # ADX 达到此值才启用结构过滤
    'trend_structure_method': 'hh_ll',     # 'hh_ll' | 'ema_alignment' | 'combined'
    'trend_structure_lookback': 10,        # 结构回看 K 线数
    'trend_structure_min_bars': 3,         # 判定趋势结构所需最少同向高低点数量

    # ---------- EMA 回踩过滤（默认关闭） ----------
    'ema_pullback_enabled': False,         # 是否要求价格曾回踩 EMA
    'ema_pullback_threshold': 0.005,       # 回踩阈值：|price_to_ema_pct| <= 0.5%
    'ema_pullback_lookback': 5,            # 回看最近几根 K 线
    'ema_pullback_max_distance_pct': 0.03, # 当前价格离 EMA 最远距离

    # ---------- ATR 动态初始止损（默认关闭） ----------
    'atr_sl_enabled': False,               # 是否使用 ATR 动态初始止损
    'atr_sl_period': 14,                   # ATR 周期
    'atr_sl_multiplier': 1.5,              # 止损距离 = ATR * multiplier
    'atr_sl_min_pct': 0.01,                # 最小止损百分比
    'atr_sl_max_pct': 0.06,                # 最大止损百分比

    # ---------- ATR 动态止盈（默认关闭） ----------
    'atr_tp_enabled': False,               # 是否使用 ATR 动态止盈
    'atr_tp_period': 14,                   # ATR 周期
    'atr_tp_multiplier': 2.5,              # 止盈距离 = ATR * multiplier
    'atr_tp_min_pct': 0.02,                # 最小止盈百分比
    'atr_tp_max_pct': 0.10,                # 最大止盈百分比

    'leverage': 3,                 # 合约杠杆倍数
    'td_mode': 'isolated',         # 保证金模式：isolated(逐仓) / cross(全仓)
                                   # 注意：acctLv=2 仅支持 isolated，acctLv>=3 才支持 cross
    'pos_mode': 'net_mode',        # 持仓模式：'auto' 自动检测 | 'net_mode' 单向 | 'long_short_mode' 双向
    'trend_adx_threshold': -1.0,   # 趋势开仓最小 ADX（与概率条件满足其一即可）；-1 表示关闭该条件
    'trend_prob_threshold': 2.0,   # 趋势开仓最小信号概率（与 ADX 条件满足其一即可）；2.0 表示关闭该条件
    'reverse_close_prob_threshold': 0.90,  # 反向信号平仓的最小概率（避免频繁反向平仓）
    'min_hold_minutes': 30,        # 最小持仓时间（分钟），低于此时间忽略反向信号平仓
    'ema_filter_enabled': True,    # 是否启用 EMA 趋势过滤
    'ema_filter_pct': 0.0,         # EMA 过滤阈值（0 表示价格必须在 EMA 同侧，不额外偏移）
    'min_order_usdt': 10,          # 最小下单金额
    'fee_rate': 0.0005,            # 手续费率 (0.05%)
    'slippage': 0.0001,            # 滑点 (0.01%)
    'contract_size': OKX_CONTRACT_SIZE,  # 合约面值（OKX 不同币种不同）
    'initial_capital': 200.0,      # 初始资金 (USDT)
    'max_capital_usdt': 200.0,     # 仓位计算时本金上限（防止按账户总额满仓）
                                   # 设为 None 则使用账户实际余额
}

# ========== Grid Trading Configuration ==========
GRID_CONFIG = {
    'enabled': False,              # 是否启用网格切换
    'range_pct': 0.02,             # 网格区间半宽（±2%），动态模式下作为基准值
    'use_dynamic_range': True,     # 是否根据ATR动态调整区间
    'range_min_pct': 0.008,        # 动态区间下限（±0.8%）
    'range_max_pct': 0.03,         # 动态区间上限（±3%）
    'range_atr_period': 14,        # 动态区间ATR周期
    'range_atr_lookback': 50,      # ATR近期中位数观察窗口
    'grid_count': 5,               # 网格数量
    'lots_per_grid': 1,            # 每格目标张数（实际受资金约束限制）
    'grid_max_margin_usdt': None,  # 网格最大占用保证金（USDT），None 则按下面百分比
    'grid_max_margin_pct': 0.85,   # 网格最大保证金占当前资金比例
    'grid_leverage': 5,            # 网格专用杠杆（可与趋势策略不同）
    'grid_keep_reverse_on_breakout': False,  # 突破区间时是否保留反向净仓位
    'breakout_stop_pct': 0.01,     # 区间突破止损偏移（超出区间±1%平仓）
    'max_holding_hours': 24,       # 网格最大运行时间，超时按最新价重建
    'adx_threshold': 20,           # ADX 低于此值视为趋势弱
    'atr_lookback': 20,            # ATR 近期低位观察窗口
    'bb_width_lookback': 20,       # 布林带宽度观察窗口
    'ema_period': 20,              # 横盘判断用的 EMA 周期
    'ema_deviation_max': 0.005,    # 价格偏离 EMA 最大阈值（0.5%）
    'min_conditions': 4,           # 满足几个条件判定为横盘（共4个）
}

# ========== ML Configuration ==========
# 标签生成参数：必须与回测执行逻辑（RISK_CONFIG）保持一致
ML_CONFIG = {
    'forward_bars': {              # 按周期区分的未来观察窗口
        '1h': 24,                  # 1H：约1个交易日
        'h4': 8,                   # 4H：约32小时
        'daily': 4,                # 日线：约4个交易日
    },
    # 与回测执行参数一致，避免标签与执行错配
    'take_profit_pct': RISK_CONFIG['take_profit_pct'],          # 0.02
    'stop_loss_pct': RISK_CONFIG['stop_loss_pct'],              # 0.02
    'trailing_activation': RISK_CONFIG['trailing_activation'],  # 0.01
    'trailing_stop_pct': RISK_CONFIG['trailing_stop_pct'],      # 0.03
    # 是否在标签生成中模拟移动止盈（True=完全对齐 check_exit + basic trailing）
    'use_trailing_stop_in_labels': True,
    'prob_threshold': 0.6,         # ML开仓概率阈值
    'model_dir': 'models',         # 模型保存目录
}

# ========== Execution Settings ==========
EXECUTION_CONFIG = {
    'check_interval_seconds': 300, # 检查间隔 (5分钟)
    'max_open_orders': 1,          # 最大同时持仓数
    'use_market_order': True,      # 是否使用市价单
}
