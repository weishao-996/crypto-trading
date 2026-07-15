#!/bin/bash
set -e

# Mac 一键部署脚本
# 支持两种用法：
#   1. 从 GitHub 拉取：curl -fsSL ... | bash
#   2. 本地压缩包解压后运行：./setup.sh

PROJECT_DIR="${PROJECT_DIR:-$HOME/workspace/crypto-trading}"
REPO_URL="${REPO_URL:-git@github.com:weishao-996/crypto-trading.git}"

# 检测当前脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 如果当前目录就是项目目录（本地压缩包解压），则不再 git clone
if [ -f "$SCRIPT_DIR/config.py" ] && [ -f "$SCRIPT_DIR/requirements.txt" ]; then
    PROJECT_DIR="$SCRIPT_DIR"
    echo "==> Detected local project directory: $PROJECT_DIR"
else
    echo "==> Cloning repository..."
    if [ -d "$PROJECT_DIR" ]; then
        echo "Directory $PROJECT_DIR already exists. Pulling latest changes..."
        cd "$PROJECT_DIR"
        git pull origin main || true
    else
        git clone "$REPO_URL" "$PROJECT_DIR"
        cd "$PROJECT_DIR"
    fi
fi

cd "$PROJECT_DIR"

echo "==> Checking Python version..."
PYTHON_CMD=""
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
else
    echo "ERROR: Python is not installed. Please install Python 3.10+ first."
    echo "  brew install python@3.11"
    exit 1
fi

PY_VERSION=$($PYTHON_CMD --version 2>&1 | awk '{print $2}')
echo "Found Python $PY_VERSION"

# 检查 Python 版本 >= 3.10
PY_MAJOR=$($PYTHON_CMD -c 'import sys; print(sys.version_info.major)')
PY_MINOR=$($PYTHON_CMD -c 'import sys; print(sys.version_info.minor)')
if [ "$PY_MAJOR" -lt 3 ] || ([ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]); then
    echo "ERROR: Python 3.10+ is required. Current: $PY_VERSION"
    exit 1
fi

echo "==> Creating Python virtual environment..."
if [ ! -d ".venv" ]; then
    $PYTHON_CMD -m venv .venv
fi

echo "==> Activating virtual environment..."
source .venv/bin/activate

echo "==> Upgrading pip..."
pip install --upgrade pip

echo "==> Installing dependencies..."
pip install -r requirements.txt

echo "==> Creating .env from template..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env from .env.example"
    echo "IMPORTANT: Please edit .env with your OKX API credentials before running."
fi

echo ""
echo "==> Setup complete!"
echo "Project directory: $PROJECT_DIR"
echo ""
echo "Next steps:"
echo "  1. Edit .env with your OKX API credentials:"
echo "     nano $PROJECT_DIR/.env"
echo "  2. Run: cd $PROJECT_DIR && ./start.sh"
echo ""
echo "Usage:"
echo "  ./start.sh              # Dry run mode (default, no orders)"
echo "  ./start.sh demo         # OKX demo trading mode"
echo "  ./start.sh live         # OKX live trading mode (REAL orders)"
echo "  ./start.sh loop         # Demo trading with continuous monitoring"
echo "  ./start.sh loop-live    # Live trading with continuous monitoring"
echo "  ./start.sh backtest     # Run backtest"
echo "  ./start.sh train        # Train models"
echo ""
echo "Environment variables:"
echo "  MODEL_PREFIX=xgb|lr     # Model prefix (default: xgb)"
echo "  MODEL_SUFFIX=1h|h4|daily # Model timeframe (default: 1h)"
echo "  THRESHOLD=0.65          # Signal threshold"
