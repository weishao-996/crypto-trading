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
    echo "You can copy the template: cp .env.example .env"
    exit 1
fi

# Default model selection
MODEL_PREFIX="${MODEL_PREFIX:-xgb}"
MODEL_SUFFIX="${MODEL_SUFFIX:-1h}"
THRESHOLD="${THRESHOLD:-0.65}"

MODE="${1:-dry-run}"

show_usage() {
    echo "Usage: ./start.sh [MODE] [OPTIONS]"
    echo ""
    echo "Modes:"
    echo "  dry-run   Print signals without placing orders (default, safest)"
    echo "  demo      OKX demo/simulated trading with real orders in demo env"
    echo "  live      OKX live trading with real orders"
    echo "  loop      Continuous monitoring in demo env"
    echo "  loop-live Continuous monitoring in live env"
    echo "  backtest  Run backtest on historical data"
    echo "  train     Train models"
    echo ""
    echo "Environment variables:"
    echo "  MODEL_PREFIX   Model prefix: xgb or lr (default: xgb)"
    echo "  MODEL_SUFFIX   Model suffix/timeframe: 1h, h4, daily (default: 1h)"
    echo "  THRESHOLD      Signal probability threshold (default: 0.65)"
    echo ""
    echo "Examples:"
    echo "  ./start.sh demo"
    echo "  MODEL_PREFIX=lr MODEL_SUFFIX=1h ./start.sh dry-run"
    echo "  THRESHOLD=0.70 ./start.sh loop"
    echo "  ./start.sh backtest"
    echo "  ./start.sh train"
}

case "$MODE" in
    dry-run)
        echo "Running in dry-run mode (signals only, no orders)..."
        python -m live_trading.live_paper_trading \
            --model-prefix "$MODEL_PREFIX" \
            --model-suffix "$MODEL_SUFFIX" \
            --threshold "$THRESHOLD" \
            --dry-run
        ;;
    demo)
        echo "Running in OKX demo trading mode (orders go to demo environment)..."
        python -m live_trading.live_paper_trading \
            --model-prefix "$MODEL_PREFIX" \
            --model-suffix "$MODEL_SUFFIX" \
            --threshold "$THRESHOLD" \
            --demo
        ;;
    live)
        echo "Running in OKX LIVE trading mode (REAL orders)..."
        read -p "Are you sure? This will place REAL orders. Type 'yes' to continue: " confirm
        if [ "$confirm" != "yes" ]; then
            echo "Aborted."
            exit 1
        fi
        python -m live_trading.live_paper_trading \
            --model-prefix "$MODEL_PREFIX" \
            --model-suffix "$MODEL_SUFFIX" \
            --threshold "$THRESHOLD" \
            --live
        ;;
    loop)
        echo "Running in OKX demo trading loop mode..."
        python -m live_trading.live_paper_trading \
            --model-prefix "$MODEL_PREFIX" \
            --model-suffix "$MODEL_SUFFIX" \
            --threshold "$THRESHOLD" \
            --demo \
            --loop \
            --interval 3600
        ;;
    loop-live)
        echo "Running in OKX LIVE trading loop mode (REAL orders)..."
        read -p "Are you sure? This will place REAL orders. Type 'yes' to continue: " confirm
        if [ "$confirm" != "yes" ]; then
            echo "Aborted."
            exit 1
        fi
        python -m live_trading.live_paper_trading \
            --model-prefix "$MODEL_PREFIX" \
            --model-suffix "$MODEL_SUFFIX" \
            --threshold "$THRESHOLD" \
            --live \
            --loop \
            --interval 3600
        ;;
    backtest)
        echo "Running backtest..."
        python -m backtesting.backtest \
            --model-prefix "$MODEL_PREFIX" \
            --model-suffix "$MODEL_SUFFIX" \
            --threshold "$THRESHOLD" \
            --plot
        ;;
    train)
        echo "Training XGBoost model ($MODEL_SUFFIX)..."
        python -m training.ml_model --base-timeframe "$MODEL_SUFFIX"
        echo "Training linear model ($MODEL_SUFFIX)..."
        python -m training.ml_model_linear
        ;;
    help|--help|-h)
        show_usage
        ;;
    *)
        echo "Unknown mode: $MODE"
        show_usage
        exit 1
        ;;
esac
