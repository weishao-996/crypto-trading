#!/bin/bash
set -e

PROJECT_DIR="$HOME/workspace/crypto-trading"
REPO_URL="git@github.com:weishao-996/crypto-trading.git"

echo "==> Cloning repository..."
if [ -d "$PROJECT_DIR" ]; then
    echo "Directory $PROJECT_DIR already exists. Pulling latest changes..."
    cd "$PROJECT_DIR"
    git pull origin main
else
    git clone "$REPO_URL" "$PROJECT_DIR"
    cd "$PROJECT_DIR"
fi

echo "==> Creating Python virtual environment..."
python3 -m venv .venv

echo "==> Activating virtual environment..."
source .venv/bin/activate

echo "==> Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo "==> Creating .env from template..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env from .env.example"
    echo "IMPORTANT: Please edit .env with your OKX demo API credentials before running."
fi

echo ""
echo "==> Setup complete!"
echo "Next steps:"
echo "  1. Edit .env with your OKX demo API credentials:"
echo "     nano $PROJECT_DIR/.env"
echo "  2. Run: cd $PROJECT_DIR && ./start.sh"
echo ""
echo "Usage:"
echo "  ./start.sh dry-run   # Dry run mode (default, no orders)"
echo "  ./start.sh paper     # OKX paper trading mode"
echo "  ./start.sh loop      # OKX paper trading with continuous monitoring"
echo "  ./start.sh backtest  # Run backtest"
