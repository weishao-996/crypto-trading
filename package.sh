#!/bin/bash
set -e

cd "$(dirname "$0")"

VERSION="$(date +%Y%m%d_%H%M%S)"
PACKAGE_NAME="crypto-trading-mac-${VERSION}.tar.gz"
OUTPUT_DIR="${OUTPUT_DIR:-./dist}"

mkdir -p "$OUTPUT_DIR"

echo "==> Packaging project for Mac deployment..."
echo "    Version: $VERSION"
echo "    Output: $OUTPUT_DIR/$PACKAGE_NAME"

# 创建压缩包，排除不需要的文件
tar -czf "$OUTPUT_DIR/$PACKAGE_NAME" \
    --exclude='.git' \
    --exclude='.venv' \
    --exclude='.env' \
    --exclude='.claude' \
    --exclude='.idea' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='*.pyo' \
    --exclude='.DS_Store' \
    --exclude='reports/*.png' \
    --exclude='reports/*.json' \
    --exclude='reports/*.csv' \
    --exclude='live_trading/trading_state.json' \
    --exclude='live_trading/trade_history.csv' \
    --exclude='live_trading/trade_history.csv.bak*' \
    --exclude='.binance_temp' \
    --exclude='*.log' \
    --exclude='dist' \
    .

echo ""
echo "==> Package created: $OUTPUT_DIR/$PACKAGE_NAME"
echo ""
echo "Deployment instructions:"
echo "  1. Copy $OUTPUT_DIR/$PACKAGE_NAME to the target Mac"
echo "  2. Extract: tar -xzf $PACKAGE_NAME"
echo "  3. Enter directory: cd crypto-trading"
echo "  4. Run setup: ./setup.sh"
echo "  5. Edit .env with OKX API credentials"
echo "  6. Run: ./start.sh"
echo ""
echo "Included: source code, pre-trained models, historical data, setup/start scripts"
echo "Excluded: .env (secrets), .venv (will be recreated), .git, generated reports"
