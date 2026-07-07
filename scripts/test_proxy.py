"""
代理连通性测试 - 直接测试你的 Clash 代理是否正常工作
"""
import os
import sys

def test_requests_proxy():
    try:
        import requests
    except ImportError:
        print("请先安装 requests: pip install requests")
        sys.exit(1)

    proxy = "http://127.0.0.1:7892"
    proxies = {"http": proxy, "https": proxy}

    # 测试 1: 访问 httpbin.org (一个测试网站，会返回你的出口IP)
    print("="*50)
    print("测试 1: 通过代理访问 httpbin.org/ip")
    print(f"代理: {proxy}")
    print("="*50)
    try:
        r = requests.get("http://httpbin.org/ip", proxies=proxies, timeout=10)
        print(f"✅ 成功! 出口IP: {r.json().get('origin', 'unknown')}")
        if '中国' not in r.text and 'CN' not in r.text:
            print("   提示: 出口IP不是中国IP，代理生效了")
    except Exception as e:
        print(f"❌ 失败: {e}")
        print("   代理可能没开启，或端口不对")
        return False

    # 测试 2: 访问 OKX 公开API
    print("\n" + "="*50)
    print("测试 2: 通过代理访问 OKX 公开API")
    print("="*50)
    try:
        r = requests.get("https://www.okx.com/api/v5/public/instruments?instType=SPOT",
                         proxies=proxies, timeout=10)
        print(f"状态码: {r.status_code}")
        if r.status_code == 200:
            data = r.json()
            print(f"✅ OKX API 访问成功! 返回 {len(data.get('data', []))} 条数据")
            return True
        elif r.status_code == 451:
            print("❌ 返回 451: 代理没生效，请求仍从本地发出")
            return False
        else:
            print(f"⚠️ 返回其他状态码: {r.status_code}")
            return False
    except Exception as e:
        print(f"❌ 失败: {e}")
        return False


def test_socket_proxy():
    """测试代理端口是否真的在监听"""
    import socket
    print("\n" + "="*50)
    print("测试 3: 测试本地代理端口是否监听")
    print("="*50)
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2)
        result = sock.connect_ex(('127.0.0.1', 7892))
        if result == 0:
            print("✅ 127.0.0.1:7892 端口正在监听")
        else:
            print(f"❌ 127.0.0.1:7892 端口未监听 (错误码: {result})")
            print("   请检查 Clash 是否已启动，HTTP 端口是否设为 7892")
        sock.close()
    except Exception as e:
        print(f"❌ 测试失败: {e}")


if __name__ == '__main__':
    test_socket_proxy()
    ok = test_requests_proxy()

    print("\n" + "="*50)
    if ok:
        print("结论: 代理正常工作! 问题出在 CCXT 库上。")
        print("方案: 用 requests 直接获取数据，绕过 CCXT 的网络请求。")
    else:
        print("结论: 代理本身有问题，或 Clash 配置不正确。")
        print("检查清单:")
        print("  1. Clash 客户端是否已启动?")
        print("  2. Clash -> 设置 -> 端口设置 -> HTTP 端口是否为 7892?")
        print("  3. Clash 是否开启了 'System Proxy' (系统代理)?")
        print("  4. 如果以上都对，尝试重启 Clash 客户端")
    print("="*50)
