"""
Centralized path utilities.

All project-wide directories are resolved relative to the repository root
so that scripts continue to work regardless of which directory they are
executed from.
"""
import os

# Repository root (parent of this file's directory)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Asset data (OHLCV CSVs organized by symbol/timeframe)
DATA_ASSETS_DIR = os.path.join(ROOT_DIR, 'data_assets')

# Serialized ML models and feature name lists
MODEL_DIR = os.path.join(ROOT_DIR, 'models')

# Backtest / training reports and charts
REPORT_DIR = os.path.join(ROOT_DIR, 'reports')

# Live trading runtime state
STATE_FILE = os.path.join(ROOT_DIR, 'live_trading', 'trading_state.json')

# Grid trading runtime state
GRID_STATE_FILE = os.path.join(ROOT_DIR, 'live_trading', 'grid_state.json')

# Trade history CSV
TRADE_HISTORY_FILE = os.path.join(ROOT_DIR, 'live_trading', 'trade_history.csv')
