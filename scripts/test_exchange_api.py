import requests
from config import OKX_INST_ID, BINANCE_SYMBOL

proxy = "http://127.0.0.1:7892"
proxies = {"http": proxy, "https": proxy}

print("="*50)
print("测试 OKX 公开API")
print("="*50)
try:
    r = requests.get(f"https://www.okx.com/api/v5/market/ticker?instId={OKX_INST_ID}",
                     proxies=proxies, timeout=10)
    print(f"状态码: {r.status_code}")
    if r.status_code == 200:
        data = r.json()
        price = data['data'][0]['last']
        print(f"[成功] OKX 连接正常! {OKX_INST_ID} 价格: {price}")
    else:
        print(f"[失败] 响应: {r.text[:200]}")
except Exception as e:
    print(f"[失败] {e}")

print("\n" + "="*50)
print("测试 Binance 公开API")
print("="*50)
try:
    r = requests.get(f"https://api.binance.com/api/v3/ticker/price?symbol={BINANCE_SYMBOL}",
                     proxies=proxies, timeout=10)
    print(f"状态码: {r.status_code}")
    if r.status_code == 200:
        data = r.json()
        print(f"[成功] Binance 连接正常! {BINANCE_SYMBOL} 价格: {data['price']}")
    else:
        print(f"[失败] 响应: {r.text[:200]}")
except Exception as e:
    print(f"[失败] {e}")
