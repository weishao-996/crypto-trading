"""
Minimal OKX connectivity test
"""
import ccxt
from config import SYMBOL

print("Testing OKX public API...")

try:
    exchange = ccxt.okx({'enableRateLimit': True})

    # Test 1: Load markets (public)
    print("[Test 1] Loading markets...")
    exchange.load_markets()
    print(f"  OK: Loaded {len(exchange.markets)} markets")

    # Test 2: Fetch recent 1H candles (public)
    print("[Test 2] Fetching 1h OHLCV...")
    ohlcv = exchange.fetch_ohlcv(SYMBOL.replace('/', '/USDT:'), '1h', limit=5)
    print(f"  OK: Got {len(ohlcv)} candles")
    print(f"  Latest close: {ohlcv[-1][4]}")

    print("\nPublic API works! If live_paper_trading.py fails, the issue is likely:")
    print("  1. Your OKX_PASSPHRASE is wrong")
    print("  2. Your API Key has been revoked/deleted")
    print("  3. IP whitelist restriction")
    print("  4. You are in a region where OKX API is blocked (try VPN/proxy)")

except Exception as e:
    print(f"FAILED: {e}")
    print("\nPossible causes:")
    print("  - Network blocked (OKX API may be inaccessible from your region)")
    print("  - CCXT version too old: pip install -U ccxt")
    print("  - Firewall/antivirus blocking HTTPS")
