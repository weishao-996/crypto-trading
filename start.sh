#!/bin/bash
set -e

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
    echo "Virtual environment not found. Please run ./setup.sh first."
    exit 1
fi

source .venv/bin/activate

# Check if .env exists
if [ ! -f .env ]; then
    echo ".env file not found. Please create it with your OKX API credentials."
    echo "You can copy the template created by ./setup.sh."
    exit 1
fi

MODE=${1:-dry-run}

case $MODE in
    dry-run)
        echo "Running in dry-run mode (signals only, no orders)..."
        python -m live_trading.live_paper_trading --dry-run --offline
        ;;
    paper)
        echo "Running in OKX paper trading mode..."
        python -m live_trading.live_paper_trading --live
        ;;
    loop)
        echo "Running in OKX paper trading loop mode..."
        python -m live_trading.live_paper_trading --loop --live
        ;;
    backtest)
        echo "Running backtest..."
        python -m backtesting.backtest --threshold 0.65 --model-prefix lr --model-suffix 1h
        ;;
    *)
        echo "Usage: ./start.sh [dry-run|paper|loop|backtest]"
        echo ""
        echo "Modes:"
        echo "  dry-run  Print signals without placing orders (default, safest)"
        echo "  paper    OKX paper trading mode (one execution)"
        echo "  loop     OKX paper trading with continuous hourly monitoring"
        echo "  backtest Run backtest on historical data"
        exit 1
        ;;
esac
